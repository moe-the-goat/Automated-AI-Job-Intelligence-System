"""Reproduce both production slot budgets without making model requests."""
from unittest.mock import patch

import pandas as pd

from pipeline.evaluation_queue import evaluate_queue
from pipeline.funnel import Funnel


def test_reserve_coverage_keeps_retries_and_spreads_unresolved_jobs():
    for count, failures in [(69, 4), (70, 3)]:
        rows = pd.DataFrame([
            dict(number=i, company="Repeated" if i < 53 else f"Employer {i}", source="fixture",
                 path_fit=i < 55, type_fit=True, _complete_source=True, _no_known_gap=True,
                 has_location_evidence=i < 35 or i in (54, count - 1))
            for i in range(count)
        ])
        calls = []
        audit = Funnel()

        def evaluate(frame, provider, **kwargs):
            number = frame.number.iat[0]
            calls.append((number, provider))
            failed = provider != "gemini" and number < failures
            return frame.assign(evaluation_failed=failed, verdict_received=not failed)

        with patch("pipeline.evaluation_queue.primary_delay", return_value=0):
            scored = evaluate_queue(rows[:35], rows[35:], evaluate, audit, secondary_limit=25,
                                    groq_key="primary", cerebras_key="", gemini_key="secondary")
        assert len(calls) == 60 and len(scored) == 60 - failures
        assert not scored.evaluation_failed.any()
        assert [i for i, _ in calls[35:35 + failures]] == list(range(failures))
        assert [i for i, _ in calls[35 + failures:38 + failures]] == [54, 35, 53]
        assert audit.counts["fixture"]["unscored_reserve"] == 13
        assert scored.number.is_unique
