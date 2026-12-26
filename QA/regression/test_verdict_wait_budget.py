"""Bounded pacing and retry allocation under a simulated shared token bucket."""
from unittest.mock import patch

import pandas as pd

from pipeline import core_llm as llm
from pipeline.evaluation_queue import evaluate_queue
from pipeline.funnel import Funnel


def test_waiting_for_partial_refill_does_not_pay_for_full_reset_again():
    with patch.dict("os.environ", GROQ_SHARED_LIMITS="true"), llm.verdict_provider_run() as scope, \
            patch.object(llm.time, "monotonic", return_value=0) as clock:
        llm._observe_groq_capacity({"x-ratelimit-limit-tokens": "8000",
                                    "x-ratelimit-remaining-tokens": "1000",
                                    "x-ratelimit-reset-tokens": "52.5s"}, 3200)
        clock.return_value = llm.primary_delay("", "shared")
        assert 18 < clock.return_value < 19
        assert scope.groq_wait("shared", []) == 0
        assert scope.groq_waited == 0


def test_short_throttles_can_recover_after_pacing_without_more_secondary_slots():
    now = [0.0]
    throttles = {27: 3.06, 31: 4, 34: 1.5975}
    ready = {}

    def advance(delay):
        now[0] += delay

    def groq(index, key):
        if index in throttles and index not in ready:
            ready[index] = now[0] + throttles[index]
            raise RuntimeError(f"429 try again in {throttles[index]}s")
        assert now[0] >= ready.get(index, 0)
        llm._observe_groq_capacity({"x-ratelimit-limit-tokens": "8000",
                                    "x-ratelimit-remaining-tokens": "100",
                                    "x-ratelimit-reset-tokens": "59s"}, 3800)
        return "malformed" if index == 16 else "ok"

    def evaluate(frame, provider, **keys):
        failed = False
        if provider != "gemini":
            try:
                failed = llm.call_llm_with_fallback(frame.index[0], "", "shared") != "ok"
            except RuntimeError:
                failed = True
        return frame.assign(evaluation_failed=failed, verdict_received=not failed)

    rows = pd.DataFrame([dict(source="fixture", path_fit=i < 56, has_location_evidence=True,
                              _no_known_gap=True) for i in range(68)])
    audit = Funnel()
    with patch.dict("os.environ", GROQ_SHARED_LIMITS="true"), llm.verdict_provider_run() as scope, \
            patch.object(llm.time, "monotonic", side_effect=lambda: now[0]), \
            patch.object(llm.time, "sleep", side_effect=advance), patch.object(llm, "get_tracker"), \
            patch.object(llm, "_call_groq", side_effect=groq) as calls:
        scored = evaluate_queue(rows[:35], rows[35:], evaluate, audit, secondary_limit=25,
                                groq_key="shared", cerebras_key="", gemini_key="secondary")
    counts = audit.counts["fixture"]
    assert counts["retry_recovered"] == counts["retry"] == 1
    assert counts["discovery"] == 24 and counts["unscored_reserve"] == 9
    assert len(scored) == 59 and scored.verdict_received.all()
    assert calls.call_count == 38 and 0 < scope.groq_waited <= 60
    assert now[0] <= 480 + 60
