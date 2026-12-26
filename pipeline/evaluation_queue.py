"""Schedule a bounded number of verdicts while providers cool down."""
from collections import Counter, deque
import time

import pandas as pd

from pipeline.core_llm import primary_delay

SECONDARY_SLOT_LIMIT = 25
_PRE_CALL_SKIPS = {"pre_screen", "closed", "missing", "mandatory", "language", "seniority", "location"}


def _unused_slot(result):
    row = result.iloc[0]
    return (row.get("skip_category") in _PRE_CALL_SKIPS
            and not row["evaluation_failed"] and not row.get("verdict_received", True))


def _reserve_order(reserve):
    """Protect strong matches and spread speculative calls across employers."""
    flags = ["path_fit", "_no_known_gap", "has_location_evidence", "type_fit", "_complete_source"]
    if reserve.empty or not set(flags + ["company"]) <= set(reserve):
        return reserve
    fit = reserve[flags].eq(True).fillna(False)
    turns = Counter()
    priorities = []
    for pos, (employer, criteria) in enumerate(zip(
            reserve.company.fillna("").astype(str), fit.itertuples(index=False, name=None))):
        key = employer.strip().casefold()
        turn = 0
        if key and not all(criteria):
            turn = turns[criteria, key]
            turns[criteria, key] += 1
        priorities.append((tuple(not flag for flag in criteria), turn, pos))
    return reserve.iloc[[pos for _, _, pos in sorted(priorities)]]


def evaluate_queue(primary, reserve, evaluate, audit, *, secondary_limit, groq_key,
                   cerebras_key, gemini_key, wait_budget=480, defer_discovery=False):
    """Run discovery during transient Groq delays, without spending extra calls.

    Gemini retries known failures first. Protect one slot per unresolved
    primary while possible, releasing spare capacity for discovery as we go.
    When a shared allowance can shrink during the run, defer discovery until
    all primaries have finished and all available retries have been made.
    """
    reserve = _reserve_order(reserve)
    audit.stage(primary, "primary")
    audit.stage(reserve, "reserve")
    fallback = deque()
    unused = deque()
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
        elif _unused_slot(result):
            unused.append("gemini")
            if retry:
                audit.stage(frame, "retry_skipped")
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
        elif _unused_slot(result):
            unused.append("cerebras_groq")

    while used < limit and (fallback or cursor < len(reserve)):
        secondary()
    # A local rejection made no request. Reuse its provider once, only for
    # complete, eligible reserves. Never recycle a failed call or a verdict.
    required = ["path_fit", "type_fit", "_complete_source", "_no_known_gap", "has_location_evidence"]
    if unused and not fallback and not defer_discovery and set(required) <= set(reserve):
        for pos in range(cursor, len(reserve)):
            if not unused:
                break
            frame = reserve.iloc[[pos]]
            if not frame[required].eq(True).fillna(False).all(axis=None):
                continue
            if frame.get("pre_flagged_low_quality", pd.Series([False])).eq(True).any():
                continue
            provider = unused.popleft()
            if provider == "cerebras_groq":
                delay = primary_delay(cerebras_key, groq_key)
                if delay and "gemini" in unused:
                    unused.remove("gemini")
                    unused.append(provider)
                    provider = "gemini"
                elif delay > min(60, wait_budget):
                    break
                elif delay:
                    time.sleep(delay)
                    wait_budget -= delay
            keys = (dict(gemini_key=gemini_key) if provider == "gemini"
                    else dict(cerebras_key=cerebras_key, groq_key=groq_key))
            audit.stage(frame, "refill")
            result = evaluate(frame, provider=provider, **keys)
            results[len(primary) + pos] = result
            if result["evaluation_failed"].iat[0]:
                audit.stage(frame, "refill_failed")
    remaining = reserve.iloc[[pos for pos in range(cursor, len(reserve)) if len(primary) + pos not in results]]
    audit.stage(remaining, "unscored_reserve")
    if not remaining.empty:
        audit.stage(remaining[remaining["path_fit"]], "unscored_on_path")
        audit.stage(remaining[remaining["path_fit"] & remaining["_no_known_gap"]
                              & remaining["has_location_evidence"]], "unscored_eligible_path")
    for idx in fallback:
        audit.stage(primary.iloc[[idx]], "retry_unavailable")
    return pd.concat([results[i] for i in sorted(results)], ignore_index=True)
