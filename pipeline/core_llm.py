"""Verdict provider adapters, pacing, bounded retries and usage accounting.

The scheduled worker prefers Groq and reserves Gemini for its secondary
pass. Legacy callers may supply Cerebras and Groq in alternating order.
"""
import os
import re
import time
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field

from pipeline.logging_setup import get_logger
from pipeline.learning_cost import require_model_access
from pipeline.core_llm_usage import get_tracker, extract_tokens

logger = get_logger(__name__)


_usage_record_warned = False


def _record_usage(provider, model, response, headers=None):
    """Tally a successful call into the in-memory usage tracker. Best-effort —
    usage tracking must never break a verdict, so failures are swallowed. But we
    log the FIRST failure (once) instead of silently doing nothing forever, so a
    broken tracker is diagnosable rather than invisible."""
    global _usage_record_warned
    try:
        get_tracker().record(
            provider, model, ok=True, tokens=extract_tokens(response), headers=headers
        )
    except Exception as e:
        if not _usage_record_warned:
            _usage_record_warned = True
            logger.warning("LLM usage record failed (first occurrence): %s", str(e)[:200])


# Model selection is independent of billing. Credential count does not
# establish renewable capacity or organization-level headroom.
_CEREBRAS_MODEL = os.environ.get("CEREBRAS_MODEL", "gpt-oss-120b")
_GROQ_MODEL = os.environ.get("GROQ_MODEL", "openai/gpt-oss-120b")

# gpt-oss reasoning needs headroom beyond the ~500-token JSON answer, so the
# Cerebras call gets a larger budget than the non-reasoning Gemini path.
_CEREBRAS_MAX_OUTPUT_TOKENS = 8192

# Groq's gpt-oss-120b shares the 8K TPM free-tier ceiling — the tightest budget in
# the fleet — and Groq PRE-COUNTS (prompt + max_tokens) against it, rejecting the
# request with an HTTP 413 "rate_limit_exceeded" BEFORE running (0 tokens billed)
# if the sum exceeds 8K. The verdict prompt is ~2.9K tokens of fixed structure
# (CV capped at 3K chars + description at 5K chars + the instructions) PLUS a
# VARIABLE learned-preferences block: for a heavy-feedback user the RAG/digest
# profile can add another 1-3K tokens. So a 4096 output budget pushed real
# requests past 8K and 413'd. 2000 keeps (prompt + output) under the ceiling for
# realistic prompts while still fitting low-effort hidden reasoning + the
# ~500-token JSON verdict; a prompt still too big falls through to Cerebras (which
# has a far larger TPM), handled in the fallback loop below.
_GROQ_MAX_OUTPUT_TOKENS = 2000

# Gemini Flash Lite handles the cheaper second-pass verdict for "Also Found"
# lower-ranked jobs. 15 RPM / 500 RPD free-tier budget — plenty for ~25 calls
# per run. Same JSON-output behavior as Cerebras/Groq, just smaller model.
_GEMINI_VERDICT_MODEL = "gemini-3.1-flash-lite"

# Short backoff between fallback attempts. The user wants "immediate" switching
# between providers — long exponential backoff would defeat the point of having
# a fallback. 1.5s gives the failing provider a moment to settle without
# blocking the pipeline for minutes.
_INTER_ATTEMPT_BACKOFF_SECONDS = 1.5
# A single token-window reset can be worth waiting for. A stalled account
# must not turn every candidate into a new unbounded delay.
_MAX_GROQ_WAIT_SECONDS = 20.0
_GROQ_WAIT_BUDGET_SECONDS = 60.0

# Retry markers that justify trying the OTHER provider. Includes 5xx server
# errors, rate limits, timeouts, and connection drops — all of which are
# typically per-provider transient conditions.
_RETRYABLE_MARKERS = (
    "500", "502", "503", "504",
    "UNAVAILABLE", "INTERNAL", "BAD_GATEWAY", "GATEWAY_TIMEOUT",
    "timeout", "Timeout", "TIMEOUT",
    "ConnectionError", "ConnectError", "connection error",
    "rate limit", "Rate limit", "rate_limit", "RATE_LIMIT", "429",
    "overloaded", "Overloaded", "OVERLOADED",
    "service unavailable", "Service Unavailable",
)


@dataclass
class _VerdictRun:
    blocked: set = field(default_factory=set, repr=False)
    errors: dict = field(default_factory=dict)
    skipped_attempts: int = 0
    skipped_backoff: float = 0.0
    groq_ready_at: dict = field(default_factory=dict, repr=False)
    groq_waited: float = 0.0
    groq_deferred: int = 0
    shared_ready_at: float = 0.0
    next_verdict_at: float = 0.0

    def skip(self, provider, key, backoff):
        if (provider, key) not in self.blocked:
            return False
        self.skipped_attempts += 1
        self.skipped_backoff += backoff
        return True

    def failure(self, provider, exc):
        if _is_hard_quota_error(exc):
            kind = "billing_or_quota"
        elif _groq_retry_delay(exc) or "429" in str(exc):
            kind = "rate_limit"
        else:
            kind = "other"
        label = f"{provider}.{kind}"
        self.errors[label] = self.errors.get(label, 0) + 1

    def block(self, provider, key):
        self.blocked.add((provider, key))
        logger.warning("[LLM %s] billing or hard quota rejected an account; skipping it for this run", provider)

    def groq_wait(self, key, remaining):
        """Return seconds to wait, or None to defer this throttled account."""
        now = time.monotonic()
        # Keep one maximum retry window available for explicit 429s even
        # after the queue's pacing budget is exhausted. A soft hint cannot
        # by itself disqualify a request.
        remaining_wait = _GROQ_WAIT_BUDGET_SECONDS - self.groq_waited
        soft = min(8.0, max(0.0, remaining_wait - _MAX_GROQ_WAIT_SECONDS),
                   max(0.0, self.shared_ready_at - now))
        delay = max(soft, self.groq_ready_at.get(key, 0) - now)
        if delay <= 0:
            return 0.0
        # Prefer a ready account in the existing plan. Never add attempts.
        alternative = any(
            (name, other) not in self.blocked and
            (name != "Groq" or max(self.shared_ready_at, self.groq_ready_at.get(other, 0)) <= now)
            for name, _, other in remaining
        )
        if alternative or delay > min(_MAX_GROQ_WAIT_SECONDS, remaining_wait):
            self.groq_deferred += 1
            return None
        self.groq_waited += delay
        return delay


_VERDICT_RUN = ContextVar("verdict_run", default=None)


@contextmanager
def verdict_provider_run():
    """Share verdict quota failures across jobs within a single user run."""
    scope = _VerdictRun()
    token = _VERDICT_RUN.set(scope)
    started = time.monotonic()
    try:
        yield scope
    finally:
        _VERDICT_RUN.reset(token)
        if scope.errors:
            from pipeline.logging_setup import get_logger
            get_logger("pipeline.provider_health").warning(
                "Verdict attempt failures %s; %d hard-blocked accounts; %d skipped attempts",
                scope.errors, len(scope.blocked), scope.skipped_attempts,
            )
        if scope.groq_ready_at:
            logger.info("Groq rate limits: %.1fs waited, %d planned calls deferred.",
                        scope.groq_waited, scope.groq_deferred)
        if scope.blocked:
            logger.info(
                "Verdict provider cooldown: %d blocked account(s), %d planned attempts skipped, "
                "%.1fs of planned retry backoff bypassed, %.1fs run elapsed",
                len(scope.blocked), scope.skipped_attempts, scope.skipped_backoff,
                time.monotonic() - started,
            )


def _is_hard_quota_error(exc):
    response = getattr(exc, "response", None)
    statuses = (getattr(exc, "status_code", None), getattr(response, "status_code", None),
                getattr(exc, "code", None))
    message = str(exc).lower()
    if any(str(status) == "402" for status in statuses) or re.search(r"\b402\b.*payment required", message):
        return True
    return any(marker in message for marker in (
        "insufficient_quota", "billing_hard_limit_reached", "billing_not_active",
        "requests per day", "tokens per day", "requests_per_day", "tokens_per_day",
        "daily quota", "daily limit", "daily rate limit", "monthly quota", "monthly limit",
        "_per_day", "perday",
    )) and (429 in statuses or bool(re.search(r"\b429\b|quota|exhausted", message)))


def _groq_retry_delay(exc):
    """Read a transient 429's explicit delay without treating token counts as seconds."""
    response = getattr(exc, "response", None)
    status = getattr(exc, "status_code", None) or getattr(response, "status_code", None)
    message = str(exc).lower()
    if str(status) != "429" and (status is not None or not re.search(r"(?:^|error code: |http )429\b", message)):
        return 0.0
    headers = getattr(response, "headers", None) or {}
    header = str(headers.get("retry-after") or headers.get("Retry-After") or "").strip()
    delay = float(header) if re.fullmatch(r"\d+(?:\.\d+)?", header) else 0.0
    match = re.search(r"try again in (?:(\d+)m)?(\d+(?:\.\d+)?)(ms|s|m)\b", message)
    if match:
        seconds = float(match[1] or 0) * 60 + float(match[2]) * {"ms": .001, "s": 1, "m": 60}[match[3]]
        delay = max(delay, seconds)
    return delay


def _is_retryable_error(exc):
    """Decide whether the exception is a transient condition worth retrying.

    True for 5xx-class server errors, rate limits, timeouts, and connection
    failures. False for 4xx auth errors and other non-recoverable cases.
    """
    msg = str(exc)
    return any(marker in msg for marker in _RETRYABLE_MARKERS)


def _is_request_too_large(exc):
    """A Groq HTTP 413 (labeled `rate_limit_exceeded`) means the single request's
    (prompt + max_tokens) exceeds the per-minute TPM ceiling — a STRUCTURAL limit,
    not a transient one. Retrying the same request always 413s again, so the
    fallback stops trying that provider for this job and lets the other provider
    (with a far larger TPM) take it. Distinct from a plain 429, which does clear
    with time and stays retryable."""
    msg = str(exc).lower()
    # A minute throttle also mentions TPM. An unrelated token count or
    # organization identifier may contain the digits 413.
    status = getattr(exc, "status_code", None) or getattr(getattr(exc, "response", None), "status_code", None)
    if status is None:
        code = re.search(r"(?:^|error code: |http )(413|429)\b", msg)
        status = code.group(1) if code else None
    if status is not None:
        return str(status) == "413"
    return "request too large" in msg or "reduce your message" in msg


# Output budget: 2048 tokens. The actual JSON verdict is ~500 tokens (200-token
# "verdict" string + ~8 numeric/short fields), but we keep headroom so the model
# can preface with a brief preamble before the JSON without truncating it.
_MAX_OUTPUT_TOKENS = 2048


# ---------------------------------------------------------------------------
# Adaptive per-account rate limiting.
# ---------------------------------------------------------------------------
# Process-local pacing across users. Group Groq keys by default in the
# scheduled workflow, since an organization can share one request limit.
import threading

_RPM_PER_ACCOUNT = {"Cerebras": 5, "Groq": 10, "Gemini": 15}
_RATE_SAFETY = {"Cerebras": 1.10, "Groq": 1.10, "Gemini": 1.30}
_DEFAULT_RATE_SAFETY = 1.10
_RATE_STATE = {}     # (provider, api_key) -> next-allowed monotonic timestamp
_RATE_LOCK = threading.Lock()


def _min_interval(provider):
    """Minimum seconds between calls on ONE account for this provider. The
    interval is 60/RPM widened by the provider's safety factor, so the effective
    rate stays strictly under the published per-account RPM even in the worst
    60-second sliding window."""
    rpm = _RPM_PER_ACCOUNT.get(provider, 5)
    safety = _RATE_SAFETY.get(provider, _DEFAULT_RATE_SAFETY)
    return (60.0 / rpm) * safety


def _reserve(now, next_allowed, interval):
    """Pure core of the limiter: given the clock and an account's next-allowed
    time, return (wait_seconds, new_next_allowed). Reserves this call's slot so
    concurrent callers serialize. Kept pure so it's unit-testable without sleeping."""
    wait = max(0.0, next_allowed - now)
    new_next = max(now, next_allowed) + interval
    return wait, new_next


def _throttle(provider, api_key, *, sleeper=time.sleep, clock=time.monotonic):
    """Block until this (provider, account) may make another call under its
    free-tier RPM. No-op when api_key is falsy (nothing to bill)."""
    if not api_key:
        return
    interval = _min_interval(provider)
    shared = provider == "Groq" and os.getenv("GROQ_SHARED_LIMITS") == "true"
    key = (provider, None if shared else api_key)
    with _RATE_LOCK:
        wait, new_next = _reserve(clock(), _RATE_STATE.get(key, 0.0), interval)
        _RATE_STATE[key] = new_next
    if wait > 0:
        sleeper(wait)


def throttle_gemini(api_key, **kw):
    """Public pacing entry for Flash Lite calls made OUTSIDE this module — namely
    the careers-page structuring in core_ats. Routing those through the SAME
    per-account bucket as the verdict calls is what stops the two paths from
    each independently filling the shared 15-RPM budget and bursting past it."""
    _throttle("Gemini", api_key, **kw)


class VerdictText(str):
    """String-compatible response carrying only attribution from the SDK."""

    def __new__(cls, content, provider, requested, response):
        value = super().__new__(cls, content or "")
        value.provider = provider
        reported = getattr(response, "model_version", None) or getattr(response, "model", None)
        if isinstance(reported, str) and re.fullmatch(r"[a-zA-Z0-9._:/-]{1,120}", reported):
            value.model, value.model_source = reported, "reported"
        else:
            value.model, value.model_source = requested, "requested"
        return value


def _call_cerebras(prompt, api_key):
    """Single Cerebras call. Raises on any error (caller decides retry policy)."""
    require_model_access()
    _throttle("Cerebras", api_key)
    from cerebras.cloud.sdk import Cerebras
    client = Cerebras(api_key=api_key, max_retries=0)
    kwargs = dict(
        model=_CEREBRAS_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.3,
        max_completion_tokens=_CEREBRAS_MAX_OUTPUT_TOKENS,
    )
    # gpt-oss is a reasoning model — keep hidden reasoning minimal so the budget
    # goes to the JSON answer. Guarded: if the installed SDK doesn't accept the
    # kwarg, fall back to a plain call (a larger token budget still covers it).
    try:
        response = client.chat.completions.create(reasoning_effort="low", **kwargs)
    except TypeError:
        response = client.chat.completions.create(**kwargs)
    content = response.choices[0].message.content
    _record_usage("Cerebras", _CEREBRAS_MODEL, response)
    return VerdictText(content, "Cerebras", _CEREBRAS_MODEL, response)


def primary_delay(cerebras_key, groq_key):
    """Seconds until the next usable Groq account, or zero for other routes.

    The full refill estimate is only a soft pacing hint. Explicit retry
    windows remain enforced at the provider boundary as well.
    """
    scope = _VERDICT_RUN.get()
    if scope is None or cerebras_key or not groq_key:
        return 0.0
    available = [key for key in _parse_keys(groq_key) if ("Groq", key) not in scope.blocked]
    if not available:
        return 0.0
    now = time.monotonic()
    ready = min(scope.groq_ready_at.get(key, 0) for key in available)
    return max(0.0, ready - now, scope.next_verdict_at - now)


def _observe_groq_capacity(headers, last_tokens=0):
    """Respect exhausted minute buckets before issuing another request."""
    scope = _VERDICT_RUN.get()
    if not scope or not headers or os.getenv("GROQ_SHARED_LIMITS") != "true":
        return
    remaining = str(headers.get("x-ratelimit-remaining-tokens", ""))
    reset = str(headers.get("x-ratelimit-reset-tokens", ""))
    duration = re.fullmatch(r"(?:(\d+)m)?(\d+(?:\.\d+)?)(ms|s)", reset)
    if not duration or len(reset) > 24 or not re.fullmatch(r"[0-9]{1,9}", remaining):
        return
    seconds = int(duration[1] or 0) * 60 + float(duration[2]) / (1000 if duration[3] == "ms" else 1)
    now = time.monotonic()
    available = int(remaining)
    # A verdict consumes input as well as output. Estimate when a similar
    # request fits, rather than waiting for the entire bucket to refill.
    capacity = str(headers.get("x-ratelimit-limit-tokens", ""))
    target = max(_GROQ_MAX_OUTPUT_TOKENS, int(last_tokens * 1.1))
    if re.fullmatch(r"[0-9]{1,9}", capacity) and int(capacity) > available:
        gap = max(0, target - available)
        delay = min(30, seconds * min(1, gap / (int(capacity) - available)))
    else:
        delay = min(10, seconds) if available < target else 0
    scope.next_verdict_at = now + delay
    # Both the queue and provider boundary must target the same partial
    # refill. A second wait toward a full bucket wastes the retry allowance.
    # Explicit Retry-After deadlines live separately in groq_ready_at.
    scope.shared_ready_at = scope.next_verdict_at if available < _GROQ_MAX_OUTPUT_TOKENS else 0.0


def _call_groq(prompt, api_key):
    """Single Groq call. Raises on any error (caller decides retry policy)."""
    require_model_access()
    _throttle("Groq", api_key)
    from groq import Groq
    client = Groq(api_key=api_key, max_retries=0)
    kwargs = dict(
        model=_GROQ_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.3,
        max_tokens=_GROQ_MAX_OUTPUT_TOKENS,
    )
    # gpt-oss is a reasoning model. By default Groq returns its chain-of-thought
    # INSIDE message.content (wrapped in <think> tags), which pollutes the JSON
    # answer with stray prose/braces and eats the token budget — the cause of
    # the "truncated/emptied JSON" this model is known for. So:
    #   * reasoning_effort="low"    — minimise the hidden reasoning.
    #   * reasoning_format="hidden" — keep it OUT of content; content is only
    #                                 the final answer (clean JSON).
    # Guarded: an older groq SDK (or a non-reasoning GROQ_MODEL override) that
    # rejects the kwargs falls back to a plain call; core_ai._parse_ai_response
    # still brace-extracts the JSON if a reasoning preamble sneaks through.
    endpoint = client.chat.completions
    raw = getattr(endpoint, "with_raw_response", None)
    create = raw.create if raw is not None else endpoint.create
    try:
        response = create(
            reasoning_effort="low", reasoning_format="hidden", **kwargs
        )
    except TypeError:
        response = create(**kwargs)
    headers = response.headers if raw is not None else None
    response = response.parse() if raw is not None else response
    content = response.choices[0].message.content
    _record_usage("Groq", _GROQ_MODEL, response, headers)
    _observe_groq_capacity(headers, extract_tokens(response))
    return VerdictText(content, "Groq", _GROQ_MODEL, response)


def _call_gemini(prompt, api_key):
    """Single Gemini Flash Lite call. Raises on any error (caller decides retry policy)."""
    require_model_access()
    _throttle("Gemini", api_key)
    from google import genai
    from google.genai import types
    client = genai.Client(api_key=api_key)
    response = client.models.generate_content(
        model=_GEMINI_VERDICT_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            temperature=0.3,
            max_output_tokens=_MAX_OUTPUT_TOKENS,
        ),
    )
    content = response.text
    _record_usage("Gemini", _GEMINI_VERDICT_MODEL, response)
    return VerdictText(content, "Gemini", _GEMINI_VERDICT_MODEL, response)


def call_gemini_verdict(prompt, api_key, max_attempts=3, label=""):
    """Run a Gemini Flash Lite verdict call with simple retry on transient errors.

    Used for the lower-ranked "Also Found" section verdicts. `api_key` may be a
    single key or a comma-separated list of accounts. Multiple accounts are
    round-robined the same way Cerebras/Groq are: consecutive calls start on the
    next account (spreading the steady load), and a retry within a call advances
    to a different account than the one that just failed. Per-account RPM is then
    enforced in _call_gemini via _throttle.
    """
    keys = _parse_keys(api_key)
    if not keys:
        raise ValueError("GEMINI_API_KEY is not set")

    scope = _VERDICT_RUN.get() or _VerdictRun()
    start = _take_start("GeminiVerdict", len(keys))
    last_exc = None
    needs_backoff = False
    for idx in range(max_attempts):
        key = keys[(start + idx) % len(keys)]
        backoff = _INTER_ATTEMPT_BACKOFF_SECONDS * (2 ** (idx - 1)) if idx else 0
        if scope.skip("Gemini", key, backoff):
            continue
        try:
            if needs_backoff:
                logger.warning("[LLM Gemini RETRY %d/%d] backing off %.1fs for %s",
                               idx + 1, max_attempts, backoff, label[:55])
                time.sleep(backoff)
            else:
                scope.skipped_backoff += backoff
            return _call_gemini(prompt, key)
        except Exception as e:
            last_exc = e
            try:
                get_tracker().record("Gemini", _GEMINI_VERDICT_MODEL, ok=False)
            except Exception:
                pass
            err_str = type(e).__name__
            needs_backoff = True
            scope.failure("Gemini", e)
            if _is_hard_quota_error(e):
                scope.block("Gemini", key)
                needs_backoff = False
            elif _is_retryable_error(e):
                logger.warning("[LLM Gemini] retryable error attempt %d: %s", idx + 1, err_str)
            else:
                logger.warning("[LLM Gemini] non-retryable error: %s", err_str)
                break

    raise last_exc if last_exc else RuntimeError("Gemini verdict accounts are unavailable for this run")


# Round-robin cursors so multiple keys per provider (multiple accounts) are
# spread evenly across calls — this is what makes a 2nd Cerebras/Groq account
# actually carry load instead of sitting idle. Module-level so rotation persists
# across the many calls in a run.
_KEY_CURSOR = {"Cerebras": 0, "Groq": 0}


def _parse_keys(raw):
    """Normalize a key input into a list of non-empty keys.

    Accepts a single string, a comma-separated string ("k1,k2" for multiple
    accounts), or a list. Empty / None → []. So a caller can pass one key (works
    as before) or several (rotation kicks in)."""
    if not raw:
        return []
    if isinstance(raw, (list, tuple)):
        items = raw
    else:
        items = str(raw).split(",")
    return [k.strip() for k in items if k and k.strip()]


def _take_start(provider, n):
    """Return the round-robin START index for THIS call and advance the cursor by
    exactly ONE, so consecutive calls begin on the next account.

    Why per-call (not per-attempt): a single call_llm_with_fallback builds a
    multi-attempt plan that may include the same provider twice (Cerebras on
    attempts 0 and 2). The old _next_key advanced once PER attempt, so with two
    accounts the cursor moved by 2 each call and always landed back on account A
    for attempt 0 — meaning the happy path (no retry) used account A every time
    and account B only ever saw retries. Advancing by one per CALL instead makes
    attempt-0 alternate A, B, A, B… so both accounts truly share the steady load
    (which is what lets us halve the pacing). Within a call, extra attempts on the
    same provider rotate onward from this start, so a retry hits a DIFFERENT
    account than the one that just failed."""
    if n <= 0:
        return 0
    start = _KEY_CURSOR.get(provider, 0) % n
    _KEY_CURSOR[provider] = (start + 1) % n
    return start


def call_llm_with_fallback(prompt, cerebras_key, groq_key, max_attempts=4, label=""):
    """Run an LLM completion with Cerebras<->Groq ping-pong fallback.

    Sequence (when both providers have keys): Cerebras, Groq, Cerebras, Groq...
    Keys rotate across calls. Credentials in the same organization share
    limits, so the scheduled workflow groups Groq pacing and cooldowns.

    Args:
        prompt: full prompt string (the existing verdict prompt from core_ai.py).
        cerebras_key: CEREBRAS_API_KEY — one key, or comma-separated for multiple
            accounts (may be empty/None to skip Cerebras).
        groq_key: GROQ_API_KEY — same (one or comma-separated).
        max_attempts: maximum planned attempts across both providers (default 4).
        label: short tag for log lines, usually the job title.

    Returns:
        Response text content on success.

    Raises:
        ValueError: if both keys are empty.
        Exception: re-raises the LAST exception after all attempts fail.
    """
    cerebras_keys = _parse_keys(cerebras_key)
    groq_keys = _parse_keys(groq_key)
    if not cerebras_keys and not groq_keys:
        raise ValueError("Neither CEREBRAS_API_KEY nor GROQ_API_KEY is set")

    # Each provider gets ONE round-robin start index for this whole call, so
    # consecutive calls begin on the next account (balancing the happy-path load
    # across accounts). Within this call, repeated attempts on a provider rotate
    # onward from its start, so a retry lands on a different account than the one
    # that just failed.
    cer_start = _take_start("Cerebras", len(cerebras_keys))
    groq_start = _take_start("Groq", len(groq_keys))

    # Build the alternating provider sequence (Cerebras, Groq, Cerebras, Groq…),
    # falling back to whichever provider has keys when only one is configured.
    providers = []
    cer_used = 0
    groq_used = 0
    for i in range(max_attempts):
        if cerebras_keys and (i % 2 == 0 or not groq_keys):
            key = cerebras_keys[(cer_start + cer_used) % len(cerebras_keys)]
            cer_used += 1
            providers.append(("Cerebras", _call_cerebras, key))
        elif groq_keys:
            key = groq_keys[(groq_start + groq_used) % len(groq_keys)]
            groq_used += 1
            providers.append(("Groq", _call_groq, key))

    scope = _VERDICT_RUN.get() or _VerdictRun()
    last_exc = None
    needs_backoff = False
    groq_too_large = False  # a Groq 413 means this prompt structurally can't fit
    for idx, (name, fn, key) in enumerate(providers):
        # A prior Groq attempt already 413'd on request size — retrying Groq with
        # the SAME prompt will 413 again, so skip it and let Cerebras take the job.
        if name == "Groq" and groq_too_large:
            continue
        backoff = _INTER_ATTEMPT_BACKOFF_SECONDS if idx else 0
        if scope.skip(name, key, backoff):
            continue
        cooldown = scope.groq_wait(key, providers[idx + 1:]) if name == "Groq" else 0.0
        if cooldown is None:
            continue
        wait = max(cooldown, backoff if needs_backoff else 0)
        try:
            if wait:
                logger.warning(
                    "[LLM RETRY %d/%d] using %s after %.1fs for %s",
                    idx + 1, max_attempts, name, wait,
                    label[:55],
                )
                time.sleep(wait)
            else:
                scope.skipped_backoff += backoff
            return fn(prompt, key)
        except Exception as e:
            last_exc = e
            # Record the failed attempt against this provider (best-effort).
            try:
                model = _CEREBRAS_MODEL if name == "Cerebras" else _GROQ_MODEL
                get_tracker().record(name, model, ok=False)
            except Exception:
                pass
            err_str = type(e).__name__
            needs_backoff = True
            scope.failure(name, e)
            if _is_hard_quota_error(e):
                shared = name == "Groq" and os.getenv("GROQ_SHARED_LIMITS") == "true"
                for affected in groq_keys if shared else [key]:
                    scope.block(name, affected)
                needs_backoff = False
            elif name == "Groq" and _is_request_too_large(e):
                # Structural, not transient — stop trying Groq for this job.
                groq_too_large = True
                logger.warning(
                    "[LLM Groq] request too large for the free-tier TPM (413) — "
                    "skipping Groq for this job; Cerebras will handle it: %s",
                    err_str,
                )
            elif name == "Groq" and (delay := _groq_retry_delay(e)):
                # Two keys can share a single organization-level token budget.
                shared = os.getenv("GROQ_SHARED_LIMITS") == "true"
                for affected in groq_keys if shared else [key]:
                    scope.groq_ready_at[affected] = time.monotonic() + delay
                needs_backoff = False
                logger.warning("[LLM Groq] HTTP 429 on attempt %d, account cooldown %.2fs", idx + 1, delay)
            elif _is_retryable_error(e):
                logger.warning("[LLM %s] retryable error attempt %d: %s", name, idx + 1, err_str)
            else:
                logger.warning(
                    "[LLM %s] non-retryable error: %s (will still try the other provider)",
                    name, err_str,
                )

    # All attempts exhausted.
    raise last_exc if last_exc else RuntimeError("Cerebras and Groq verdict accounts are unavailable for this run")
