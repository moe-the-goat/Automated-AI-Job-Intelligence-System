"""Schedule a bounded number of verdicts while providers cool down."""
from collections import deque
import time

import pandas as pd

from pipeline.core_llm import primary_delay

SECONDARY_SLOT_LIMIT = 25


def evaluate_queue(primary, reserve, evaluate, audit, *, secondary_limit, groq_key,
                   cerebras_key, gemini_key, wait_budget=480, defer_discovery=False):
    """Run discovery during transient Groq delays, without spending extra calls.

    Gemini retries known failures first. Protect one slot per unresolved
    primary while possible, releasing spare capacity for discovery as we go.
    When a shared allowance can shrink during the run, defer discovery until
    all primaries have finished and all available retries have been made.
    """
    audit.stage(primary, "primary")
    audit.stage(reserve, "reserve")
    fallback = deque()
    results = {}
    limit = min(secondary_limit, SECONDARY_SLOT_LIMIT) if gemini_key else 0
    used = cursor = 0

    def secondary():
        nonlocal used, cursor
        retry = bool(fallback)
        if retry:
            idx = fallback.popleft()
            frame = primary.iloc[[idx]]
            audit.stage(frame, "retry")
        else:
            idx = len(primary) + cursor
            frame = reserve.iloc[[cursor]]
            cursor += 1
            audit.stage(frame, "discovery")
        result = evaluate(frame, provider="gemini", gemini_key=gemini_key)
        results[idx] = result
        used += 1
        if result["evaluation_failed"].iat[0]:
            audit.stage(frame, "secondary_failed")
        elif retry and "verdict_received" in result:
            audit.stage(frame, "retry_recovered" if result["verdict_received"].iat[0] else "retry_skipped")

    for idx in range(len(primary)):
        frame = primary.iloc[[idx]]
        delay = primary_delay(cerebras_key, groq_key)
        # Use otherwise idle time for a different job. A permanent outage
        # or very long reset must leave Gemini available for the top jobs.
        if 0 < delay <= 60:
            audit.stage(frame, "paced")
            # Include this job: its primary outcome is still unknown.
            unresolved = len(primary) - idx
            can_discover = not defer_discovery and cursor < len(reserve) and limit - used > unresolved
            if used < limit and (fallback or can_discover):
                secondary()
                delay = primary_delay(cerebras_key, groq_key)
            if 0 < delay <= min(60, wait_budget):
                time.sleep(delay)
                wait_budget -= delay
        result = evaluate(frame, provider="cerebras_groq", cerebras_key=cerebras_key,
                          groq_key=groq_key)
        results[idx] = result
        if result["evaluation_failed"].iat[0]:
            audit.stage(frame, "primary_failed")
            fallback.append(idx)

    while used < limit and (fallback or cursor < len(reserve)):
        secondary()
    remaining = reserve.iloc[cursor:]
    audit.stage(remaining, "unscored_reserve")
    if not remaining.empty:
        audit.stage(remaining[remaining["path_fit"]], "unscored_on_path")
        audit.stage(remaining[remaining["path_fit"] & remaining["_no_known_gap"]
                              & remaining["has_location_evidence"]], "unscored_eligible_path")
    for idx in fallback:
        audit.stage(primary.iloc[[idx]], "retry_unavailable")
    return pd.concat([results[i] for i in sorted(results)], ignore_index=True)
