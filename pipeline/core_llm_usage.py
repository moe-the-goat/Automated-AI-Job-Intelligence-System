"""
LLM USAGE TRACKER
-----------------
Lightweight, in-memory tally of LLM/embedding API calls, flushed to Supabase
once per user-run. Keeps the hot path cheap: the verdict loop makes dozens of
calls per run, so we count in memory and write a single upsert at the end
instead of a DB round-trip per call.

What it records, per (provider, model):
  - requests        total calls
  - requests_failed calls that raised
  - tokens          summed token usage where the provider reports it (best effort)
  - peak_rpm        max calls observed in any rolling 60s window (a rate proxy —
                    a dashboard can't show a live RPM, so we surface the peak)

Usage:
    from pipeline.core_llm_usage import get_tracker
    t = get_tracker()                       # process-wide singleton
    t.record("Cerebras", "gpt-oss-120b", ok=True, tokens=812)
    ...
    rows = t.snapshot_and_reset()           # at end of a user-run
    # caller writes rows to Supabase keyed by (user_id, provider, model, day)

The tracker is provider-agnostic and has NO Supabase dependency — the runner
owns persistence, so core_llm / core_embedding can import this without dragging
the DB client into them.
"""

import time
from datetime import datetime, timezone
from zoneinfo import ZoneInfo
from collections import defaultdict
from threading import Lock
from pipeline.learning_cost import record_model_usage


class _UsageTracker:
    def __init__(self):
        self._lock = Lock()
        # key: (provider, model) -> dict of counters
        self._counts = defaultdict(
            lambda: {"requests": 0, "requests_failed": 0, "tokens": 0, "peak_rpm": 0, "token_reports": 0,
                     "remaining_requests": None, "remaining_tokens": None, "observed_at": None}
        )
        # key: (provider, model) -> list of recent call timestamps (for peak RPM)
        self._timestamps = defaultdict(list)

    def record(self, provider, model, *, ok=True, tokens=0, headers=None):
        """Record one call. `tokens` is best-effort (0 when unknown)."""
        if not provider or not model:
            return
        record_model_usage(tokens)
        now = time.time()
        instant = datetime.fromtimestamp(now, timezone.utc)
        key = (provider, model, instant.astimezone(ZoneInfo("Asia/Jerusalem")).date().isoformat())
        with self._lock:
            c = self._counts[key]
            c["requests"] += 1
            if not ok:
                c["requests_failed"] += 1
            if tokens:
                c["tokens"] += int(tokens)
                c["token_reports"] += 1
            if headers:
                for name in ("requests", "tokens"):
                    value = headers.get("x-ratelimit-remaining-" + name)
                    if isinstance(value, str) and value.isdecimal() and len(value) <= 9:
                        if c["observed_at"] != instant.isoformat():
                            c["remaining_requests"] = c["remaining_tokens"] = None
                        c["observed_at"] = instant.isoformat()
                        c["remaining_" + name] = int(value)
            # Rolling 60s window for peak-RPM: keep only the last minute of
            # timestamps, then the window length is the current RPM; track its max.
            ts = self._timestamps[key]
            ts.append(now)
            cutoff = now - 60
            while ts and ts[0] <= cutoff:
                ts.pop(0)
            if len(ts) > c["peak_rpm"]:
                c["peak_rpm"] = len(ts)

    def snapshot_and_reset(self):
        """Return a list of per-(provider, model) usage dicts and clear state.

        Each row: {provider, model, requests, requests_failed, tokens, peak_rpm}.
        Called once at the end of a user-run; the caller persists + resets for the
        next user so counts are attributed to the right user_id.
        """
        with self._lock:
            rows = [
                {"provider": p, "model": m, "day": day, **vals}
                for (p, m, day), vals in self._counts.items()
            ]
            self._counts.clear()
            self._timestamps.clear()
            return rows


_TRACKER = _UsageTracker()


def get_tracker():
    return _TRACKER


def extract_tokens(response):
    """Best-effort total-token count from a provider response. 0 when absent.

    Handles the shapes we use:
      - OpenAI-style (Cerebras, Groq): response.usage.total_tokens
      - Gemini: response.usage_metadata.total_token_count
    """
    try:
        usage = getattr(response, "usage", None)
        if usage is not None:
            tot = getattr(usage, "total_tokens", None)
            if isinstance(tot, int):
                return tot
        meta = getattr(response, "usage_metadata", None)
        if meta is not None:
            tot = getattr(meta, "total_token_count", None)
            if isinstance(tot, int):
                return tot
        # Gemini embedding responses expose per-embedding statistics.
        embeddings = getattr(response, "embeddings", None) or []
        counts = [getattr(getattr(e, "statistics", None), "token_count", None) for e in embeddings]
        if counts and all(isinstance(n, (int, float)) and n >= 0 for n in counts):
            return int(sum(counts))
    except Exception:
        pass
    return 0
