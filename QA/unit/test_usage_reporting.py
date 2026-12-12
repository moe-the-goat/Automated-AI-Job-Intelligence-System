from unittest.mock import Mock, patch
from types import SimpleNamespace
from datetime import datetime

from pipeline.core_llm_usage import _UsageTracker, extract_tokens
from pipeline.usage_store import flush_usage
from pipeline import core_llm


def test_midnight_counts_and_groq_snapshot():
    tracker = _UsageTracker()
    with patch("time.time", return_value=datetime.fromisoformat("2026-12-11T21:59:59+00:00").timestamp()):
        tracker.record("Groq", "m", tokens=17, headers={"x-ratelimit-remaining-requests": "0"})
    with patch("time.time", return_value=datetime.fromisoformat("2026-12-11T22:00:01+00:00").timestamp()):
        tracker.record("Groq", "m", ok=False)
    first, second = tracker.snapshot_and_reset()
    assert first["day"] == "2026-12-11" and second["day"] == "2026-12-12"
    assert first["remaining_requests"] == 0 and first["token_reports"] == 1
    assert second["remaining_requests"] is None and second["requests_failed"] == 1


def test_embedding_statistics_and_quota_failure():
    item = SimpleNamespace(statistics=SimpleNamespace(token_count=8))
    assert extract_tokens(SimpleNamespace(embeddings=[item, item])) == 16
    tracker = _UsageTracker()
    with patch.object(core_llm, "get_tracker", return_value=tracker), patch.object(
        core_llm, "_call_gemini", side_effect=RuntimeError("quota")):
        try:
            core_llm.call_gemini_verdict("prompt", "fake", max_attempts=1)
        except RuntimeError:
            pass
    row, = tracker.snapshot_and_reset()
    assert row["requests_failed"] == row["requests"] == 1


def test_shared_collection_and_uncertain_write_are_never_billed_twice():
    tracker, client = _UsageTracker(), Mock()
    tracker.record("Gemini", "m", tokens=100)
    with patch("pipeline.usage_store.get_tracker", return_value=tracker):
        flush_usage(client, None, "Local collection")
        row, = client.table.return_value.insert.call_args.args[0]
        assert row["user_id"] is None and row["requests"] == 1
        tracker.record("Groq", "m")
        client.table.return_value.insert.return_value.execute.side_effect = TimeoutError()
        flush_usage(client, "user", "Job search")
        client.rpc.assert_not_called()


def test_malformed_embedding_is_only_one_failed_attempt():
    from pipeline.core_embedding import _embed_text

    tracker, client = _UsageTracker(), Mock()
    client.models.embed_content.return_value = SimpleNamespace(embeddings=[])
    with patch("pipeline.core_llm_usage.get_tracker", return_value=tracker):
        assert _embed_text(client, "sample") is None
    row, = tracker.snapshot_and_reset()
    assert row["requests"] == row["requests_failed"] == 1
