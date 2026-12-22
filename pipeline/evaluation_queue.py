"""Schedule a bounded number of verdicts while providers cool down."""
from collections import deque
import time

import pandas as pd

from pipeline.core_llm import primary_delay


def evaluate_queue(primary, reserve, evaluate, audit, *, secondary_limit, groq_key,
                   cerebras_key, gemini_key, wait_budget=480):
    """Run discovery during transient Groq delays, without spending extra calls.

    One primary slot per shortlisted job. Gemini slots cover real failures
    first, then the best remaining jobs. Waiting never consumes a slot.
    """
    audit.stage(primary, "primary")
    audit.stage(reserve, "reserve")
    fallback = deque()
    results = {}
    limit = secondary_limit if gemini_key else 0
    used = cursor = 0

    def secondary():
        nonlocal used, cursor
        if fallback:
            idx = fallback.popleft()
            frame = primary.iloc[[idx]]
            audit.stage(frame, "retry")
        else:
            idx = len(primary) + cursor
            frame = reserve.iloc[[cursor]]
            cursor += 1
            audit.stage(frame, "discovery")
        results[idx] = evaluate(frame, provider="gemini", gemini_key=gemini_key)
        used += 1

    for idx in range(len(primary)):
        frame = primary.iloc[[idx]]
        delay = primary_delay(cerebras_key, groq_key)
        # Use otherwise idle time for a different job. A permanent outage
        # or very long reset must leave Gemini available for the top jobs.
        if 0 < delay <= 60:
            audit.stage(frame, "paced")
            if used < limit and (fallback or cursor < len(reserve)):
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
