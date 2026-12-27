"""Opt-in, service-role coordinated full verdicts. Zero changes to legacy dispatch when off."""
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
import logging
import os
import random
import re
import time
from types import SimpleNamespace
from uuid import uuid4

import requests

from pipeline.core_llm import VerdictText
from pipeline.core_llm_usage import get_tracker, extract_tokens

LOG = logging.getLogger(__name__)
LARGE = "openai/gpt-oss-120b"
SMALL = "openai/gpt-oss-20b"
PRICES = {LARGE: (31818, 68182), SMALL: (18182, 27273)}
POLICY = "individual-v1"


def active():
    from pipeline.run_mode import preview
    return os.getenv("REVIEW_DISPATCH") == "managed" and not preview.get()


def now():
    return datetime.now(timezone.utc)


def digest(value):
    return sha256(json.dumps(value, sort_keys=True, default=str, ensure_ascii=False).encode()).hexdigest()


def units(scope, model, sent, received):
    if scope == "workers":
        a, b = PRICES[model]
        return a * sent + b * received  # millionths of a neuron
    return sent + received


class Deferred(Exception):
    def __init__(self, delay=60, reason="unavailable"):
        self.delay = max(1, int(delay))
        self.reason = reason
        super().__init__("Review unavailable: " + reason)


def reserve(db, scope, model, estimate):
    key = str(uuid4())
    try:
        result = db.rpc("reserve_review_call", dict(p_id=key, p_scope=scope, p_model=model,
                                                     p_units=estimate)).execute().data
    except Exception:
        raise Deferred() from None
    if not isinstance(result, dict) or result.get("allowed") is not True:
        result = result if isinstance(result, dict) else {}
        raise Deferred(result.get("wait", 60), result.get("reason", "unavailable"))
    return key


def settle(db, key, actual, outcome, delay=0):
    try:
        ok = db.rpc("finish_review_call", dict(p_id=key, p_units=actual, p_outcome=outcome,
                                                p_delay=int(delay))).execute().data
        if ok is True:
            return
    except Exception:
        pass
    LOG.warning("Review settlement unconfirmed; reservation retained.")


def failure(status, headers, attempt=0):
    if status in (400, 401, 402, 403, 404, 422):
        return "disabled", 3600
    if status == 429:
        from email.utils import parsedate_to_datetime
        raw = headers.get("retry-after", "")
        try:
            delay = int(float(raw)) + 1
        except (ValueError, TypeError, OverflowError):
            try:
                delay = int((parsedate_to_datetime(raw) - now()).total_seconds()) + 1
            except (ValueError, TypeError, OverflowError):
                delay = min(900, 60 * 2 ** min(attempt, 4))
        for name in ("requests", "tokens"):
            if headers.get("x-ratelimit-remaining-" + name) != "0":
                continue
            resets = headers.get("x-ratelimit-reset-" + name, "")
            duration = sum(float(n) * {"ms": .001, "s": 1, "m": 60, "h": 3600, "d": 86400}[u]
                           for n, u in re.findall(r"(\d+(?:\.\d+)?)(ms|[smhd])", resets))
            delay = max(delay, int(duration) + 1)
        return "quota", max(1, delay) + random.randint(1, 3)
    return "transient", (2 if attempt == 0 else 8) + random.randint(0, 2)


def public_call(scope, model, text, send):
    """Public extraction/embedding only. No blind SDK retry on a denied reservation."""
    from pipeline.learning_cost import require_model_access
    require_model_access()
    if not active():
        return send()
    if os.getenv("REVIEW_PUBLIC_GEMINI") != "approved":
        raise Deferred(3600, "public_input_review_required")
    from pipeline.core_supabase import get_service_client
    db = get_service_client()
    key = reserve(db, scope, model, len(text.encode()) // 3 + 65)
    try:
        result = send()
    except Exception as exc:
        outcome, wait = failure(getattr(exc, "code", None), {})
        settle(db, key, None, outcome, wait)
        raise Deferred(wait, outcome) from None
    settle(db, key, extract_tokens(result) or None, "ok")
    return result


def approved_pair(uid):
    """A profile can be assigned to exactly one approved free scope. Never hop on failure."""
    if os.getenv("WORKERS_AI_FREE_BACKUP") != "true" or not uid:
        return None
    try:
        profiles = json.loads(os.getenv("REVIEW_CF_PROFILES") or "{}")
        pair = profiles.get(str(uid), profiles.get("*"))
    except (ValueError, AttributeError):
        return None
    if pair == "auto":
        # Stable across restarts and shard changes. A missing token or 429 never
        # reshuffles profiles or multiplies the shared Workers reservation.
        pair = 1 + int(digest(["workers", str(uid)]), 16) % 4
    elif str(uid) not in profiles:
        return None
    if type(pair) is not int or pair not in (1, 2, 3, 4):
        return None
    suffix = "" if pair == 1 else "_" + str(pair)
    acc = os.getenv("CLOUDFLARE_ACCOUNT_ID" + suffix, "").strip()
    key = os.getenv("CLOUDFLARE_API_TOKEN" + suffix, "").strip()
    if re.fullmatch("[0-9a-fA-F]{32}", acc) and key:
        return acc, key
    return None


def contact_free(text):
    text = re.sub(r"\b[\w.+-]+@[\w.-]+\.\w+\b", "[email]", text)
    return re.sub(r"(?<!\w)\+?\d[\d ()-]{8,}\d(?!\w)", "[phone]", text)


def validated(content, provider, model):
    from pipeline.core_ai import _parse_ai_response
    data = json.loads(content)
    if (not isinstance(data, dict)
            or any(type(data.get(k)) is not bool for k in ("is_valid", "suspicious"))
            or any(type(data.get(k)) is not int or not 0 <= data[k] <= 100
                   for k in ("tech_fit", "experience_fit"))
            or any(type(data.get(k)) is not str for k in ("cv_evidence", "role_evidence", "gap_evidence", "verdict"))
            or not data["verdict"].strip()):
        raise ValueError("schema")
    normalized = _parse_ai_response(content)
    reported = ("@cf/" if provider == "Cloudflare" else "") + model
    return VerdictText(json.dumps(normalized), provider, reported, SimpleNamespace(model=reported))


def daily_backup(client, uid, cerebras_key, groq_key, *, dry_run):
    """Keep the normal primary path and use one metered Workers fallback before Gemini."""
    from pipeline.run_mode import preview
    if dry_run or preview.get() or active() or os.getenv("REVIEW_SHADOW") in ("120b", "20b"):
        return None
    workers = Router(client, uid, "")
    if not workers.pair:
        return None
    # Daily runs have no managed resume turn. Allow short spacing waits
    # before spending a Gemini slot, bounded across the entire profile.
    workers.spacing_budget = 60

    def review(prompt, job):
        from pipeline.core_llm import call_llm_with_fallback
        if cerebras_key or groq_key:
            try:
                return call_llm_with_fallback(prompt, cerebras_key, groq_key)
            except Exception:
                # Same failure boundary as the queue's Gemini retry. Never log the prompt.
                LOG.info("Primary verdict unavailable. Checking assigned Workers backup.")
        return workers.review(prompt, job)

    return SimpleNamespace(review=review)


class Router:
    def __init__(self, client, uid, groq, *, clock=now):
        self.db, self.uid, self.clock = client, uid, clock
        self.groq = tuple(dict.fromkeys(k.strip() for k in (groq or "").split(",") if k.strip()))
        self.groq_index = 0
        self.pair = approved_pair(uid)
        self.wait = 0
        self.hits = 0
        self.attempts = 0
        self.spacing_budget = 0
        self.failures = {}
        self.cooldown = {}
        self.escalate = set()
        self.shadow_left = 6 if os.getenv("REVIEW_SHADOW") in ("120b", "20b") else 0

    def _shadow(self, prompt, baseline):
        """Record only comparisons. The shadow can never supply a user verdict."""
        if not self.shadow_left or not self.pair:
            return
        self.shadow_left -= 1
        model = SMALL if os.getenv("REVIEW_SHADOW") == "20b" else LARGE
        try:
            alternate = json.loads(self._send("workers", model, contact_free(prompt)))
            LOG.info("Shadow %s: same flag=%s, technical delta=%d, experience delta=%d, same gap=%s",
                     model, alternate["is_valid"] == baseline["is_valid"],
                     alternate["tech_fit"] - baseline["tech_fit"],
                     alternate["experience_fit"] - baseline["experience_fit"],
                     alternate.get("gap_evidence") == baseline.get("gap_evidence"))
        except Deferred:
            self.shadow_left = 0

    def _send(self, scope, model, prompt, *, summary=False):
        from pipeline.learning_cost import require_model_access
        require_model_access()
        cf = scope == "workers"
        if cf:
            acc, token = self.pair
            url = f"https://api.cloudflare.com/client/v4/accounts/{acc}/ai/v1/chat/completions"
        else:
            token = self.groq[self.groq_index]
            url = "https://api.groq.com/openai/v1/chat/completions"
        provider = "Cloudflare" if cf else "Groq"
        remote = ("@cf/" if cf else "") + model
        limit = 1600 if cf else 2000
        body = dict(model=remote, temperature=0 if cf else 0.3, max_tokens=limit, stream=False,
                    messages=[dict(role="user", content=prompt)])
        if not cf:
            body.update(reasoning_effort="low", reasoning_format="hidden")
        estimate = units(scope, model, len(prompt.encode()) // 3 + 65, limit)
        try:
            key = reserve(self.db, scope, model, estimate)
        except Deferred as exc:
            # A denied reservation sent no prompt. Recheck the same meter once,
            # never retry a provider failure, daily exhaustion or long reset.
            if not cf or exc.reason != "minute" or exc.delay > min(5, self.spacing_budget):
                raise
            self.spacing_budget -= exc.delay
            time.sleep(exc.delay)
            key = reserve(self.db, scope, model, estimate)
        if not cf:
            # Rotate admitted calls only. All keys keep the same reservation and cooldown scope.
            self.groq_index = (self.groq_index + 1) % len(self.groq)
        self.attempts += 1
        actual = None
        outcome, delay = "invalid", 60
        tokens, headers = 0, {}
        try:
            r = requests.post(url, headers={"Authorization": "Bearer " + token}, json=body,
                              timeout=(5, 55), allow_redirects=False)
            headers = r.headers
            if r.status_code != 200:
                outcome, delay = failure(r.status_code, headers, self.failures.get(scope, 0))
                raise Deferred(delay, outcome)
            result = r.json()
            usage = result["usage"]
            a, b = usage["prompt_tokens"], usage["completion_tokens"]
            if type(a) is not int or type(b) is not int or min(a, b) <= 0:
                raise ValueError()
            actual, tokens = units(scope, model, a, b), a+b
            if result.get("model", remote) not in (remote, model, model.split("/")[-1]):
                raise ValueError()
            choice = result["choices"][0]
            if choice.get("finish_reason") == "content_filter" or choice["message"].get("refusal"):
                outcome = "refused"
                raise Deferred(3600, outcome)
            if choice.get("finish_reason") != "stop":
                raise ValueError()
            content = choice["message"]["content"]
            if not isinstance(content, str) or not content.strip():
                raise ValueError()
            answer = content if summary else validated(content, provider, model)
            outcome, delay = "ok", 0
            return answer
        except requests.RequestException:
            outcome, delay = failure(503, {}, self.failures.get(scope, 0))
            raise Deferred(delay, outcome) from None
        except (TypeError, KeyError, ValueError, IndexError, AttributeError):
            raise Deferred(delay, outcome) from None
        finally:
            self.failures[scope] = 0 if outcome == "ok" else self.failures.get(scope, 0) + 1
            settle(self.db, key, actual, outcome, delay)
            get_tracker().record(provider, remote, ok=outcome == "ok", tokens=tokens, headers=headers)

    def review(self, prompt, job):
        self.wait = 0
        routes = []
        if self.groq:
            routes.append(("groq", LARGE))
        if self.pair and os.getenv("REVIEW_SHADOW") not in ("120b", "20b"):
            sensitive = re.search(r"\b(?:visa|sponsor\w*|relocation|authori[sz]ation|graduates?|citizen\w*|clearance)\b",
                                  prompt.partition("\nJOB:")[2], re.I)
            if os.getenv("REVIEW_20B_VALIDATED") == "true" and not sensitive:
                routes.append(("workers", SMALL))
            routes.append(("workers", LARGE))
        delays = []
        keys = {}
        for scope, model in routes:
            fingerprint = digest([POLICY, self.uid, job, prompt, scope, model])
            keys[scope, model] = fingerprint
            try:
                rows = (self.db.table("review_decisions").select("decision")
                        .eq("user_id", self.uid).eq("fingerprint", fingerprint)
                        .gt("expires", self.clock().isoformat()).limit(1).execute().data)
                if rows:
                    if model == SMALL and rows[0]["decision"] == {"escalate": True}:
                        self.escalate.add(fingerprint)
                        continue
                    answer = validated(json.dumps(rows[0]["decision"]), "Groq" if scope=="groq" else "Cloudflare", model)
                    self.hits += 1
                    return answer
            except Exception:
                LOG.warning("Review cache unavailable.")
        for scope, model in routes:
            fingerprint = keys[scope, model]
            if fingerprint in self.escalate:
                continue
            if self.cooldown.get(scope, 0) > time.monotonic():
                delays.append(max(1, int(self.cooldown[scope]-time.monotonic())+1))
                continue
            try:
                answer = self._send(scope, model, contact_free(prompt))
            except Deferred as exc:
                if exc.reason == "refused":
                    self.wait = exc.delay
                    raise
                if exc.reason != "oversize":
                    self.cooldown[scope] = time.monotonic()+exc.delay
                delays.append(exc.delay)
                continue
            data = json.loads(answer)
            if scope == "groq" and self.shadow_left:
                self._shadow(prompt, data)
            if model == SMALL:
                from pipeline.cv_evidence import direct_support
                cv = job[2] if isinstance(job, list) else prompt
                body = job[1] if isinstance(job, list) else prompt
                if (not data["is_valid"] or data["suspicious"] or data.get("gap_evidence")
                        or min(data["tech_fit"], data["experience_fit"]) < 70
                        or not direct_support(data["cv_evidence"], data["role_evidence"], cv, body)):
                    self.escalate.add(fingerprint)
                    data = {"escalate": True}
            try:
                self.db.table("review_decisions").upsert(dict(user_id=self.uid, fingerprint=fingerprint,
                    decision=data, expires=(self.clock()+timedelta(hours=24)).isoformat())).execute()
            except Exception:
                LOG.warning("Review cache write unavailable.")
            if fingerprint not in self.escalate:
                return answer
        self.wait = min(delays, default=3600)
        raise Deferred(self.wait)
