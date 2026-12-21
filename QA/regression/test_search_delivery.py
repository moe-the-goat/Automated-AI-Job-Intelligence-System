"""Offline regression cases for decision quality and bounded search."""
from unittest.mock import patch
import pandas as pd

import multi_user_runner as worker
from pipeline import core_llm as llm
from pipeline.core_match import posting_eligibility
from pipeline.core_notify import format_match_digest
from pipeline.core_shortlist import refill_missing
from pipeline.core_posting import PostingDescription


def test_location_conflicts_have_an_actionable_warning():
    for excerpt, expected in (
        ("Work from anywhere within the United States.", "United States"),
        ("You will be in the office three days a week.", "Office attendance"),
        ("We cannot sponsor or facilitate immigration processes.", "work authorization"),
    ):
        state, note = posting_eligibility({"location": "Remote"}, excerpt, "Palestine")
        assert state == "unknown" and expected in note


def test_primary_refill_reuses_verified_bodies_and_preserves_route():
    def job(i, ready, route=""):
        return dict(title="Developer", posting_key=str(i), _complete_source=ready, path_fit=True,
                    hiring_route=route, has_location_evidence=bool(route), description="")
    chosen = pd.DataFrame([job(1, False, "local"), job(2, False), job(3, False)])
    spare = pd.DataFrame([job(4, True), job(5, True, "local"), job(6, False)], index=[7, 8, 9])
    answers = [PostingDescription("", "missing"), PostingDescription("body", "verified")]
    with patch("pipeline.core_shortlist.resolve_posting_description", side_effect=answers) as fetch:
        selected, remaining = refill_missing(chosen, spare, {}, limit=2)
    assert fetch.call_count == 2 and fetch.call_args.kwargs["find_employer"]
    assert list(selected.posting_key) == ["5", "2", "3"]
    assert list(remaining.posting_key) == ["4", "6"]


def test_pre_screen_does_not_publish_titles_or_reasons():
    frame = pd.DataFrame([dict(title="sensitive-title", location="test", job_url="https://example.org")])
    with patch.object(worker, "quick_viability_check", return_value=(False, "sensitive-reason")), \
            patch.object(worker, "logger") as log:
        scored = worker._run_ai_loop(frame, "", provider="groq")
    assert "sensitive-" not in str(log.mock_calls)
    assert "sensitive-reason" in str(scored.iloc[0].blockers)


def test_digest_prioritizes_workplace_evidence_over_raw_scores():
    uncertain = dict(title="High score", logistics_fit=0, match_percentage=98)
    known = dict(title="Local listing", logistics_fit=100, match_percentage=62)
    html, plain, subject = format_match_digest([], [uncertain, known])
    assert "2 job leads" in subject
    for body in (html, plain):
        assert body.index("Local listing") < body.index("High score")
        assert body.index("Location unconfirmed") < body.index("98%")


def test_shared_groq_keys_respect_one_cooldown():
    with patch.dict("os.environ", GROQ_SHARED_LIMITS="true"), llm.verdict_provider_run() as scope, \
            patch.object(llm.time, "monotonic", return_value=10):
        llm._observe_groq_capacity({"x-ratelimit-remaining-tokens": "100", "x-ratelimit-reset-tokens": "2.5s"})
        assert scope.groq_wait("a", [("Groq", None, "b")]) == 2.5
        with patch.object(llm, "_call_groq", side_effect=Exception("429 try again in 90s")) as provider, \
                patch.object(llm.time, "sleep"):
            try:
                llm.call_llm_with_fallback("test", "", "a,b")
            except Exception as exc:
                assert "429" in str(exc)
            assert provider.call_count == 1
            assert scope.groq_ready_at == {"a": 100, "b": 100}


def test_geographic_title_conflict_blocks_automatic_workplace_confirmation():
    job = dict(title="Technical Support Engineer - Europe", hiring_scope="Palestine, France",
               location="Remote", is_remote=True)
    state, reason = posting_eligibility(job, "", "Palestine")
    assert state == "unknown" and "conflict" in reason


def test_shared_request_bucket_and_independent_gemini():
    sleeps = []
    with patch.dict("os.environ", GROQ_SHARED_LIMITS="true"), patch.object(llm, "_RATE_STATE", {}):
        for provider, key in (("Groq", "a"), ("Groq", "b"), ("Gemini", "a")):
            llm._throttle(provider, key, sleeper=sleeps.append, clock=lambda: 0)
    assert sleeps == [llm._min_interval("Groq")]


def test_hosted_output_drops_private_logs_and_preserves_preview():
    from pipeline.preview_log import public_lines
    payload = "JOB_PREVIEW_V1 0/1 QUJD"
    summary = "Primary missing descriptions replaced: 5"
    lines = ["00:00:00 INFO  __main__: " + summary, "User secret-id failed for secret-query",
             "traceback: secret-body", payload, payload + " secret", "https://example.org/secret",
             "Preview usage Groq/openai/gpt-oss-120b: 4 attempts, 2 failed, 100 reported tokens (2 reports), secret"]
    result = list(public_lines(lines))
    assert result[:2] == [summary, payload]
    assert len(result) == 3 and "secret" not in str(result)


def test_full_refill_estimate_cannot_disable_available_groq():
    with patch.dict("os.environ", GROQ_SHARED_LIMITS="true"), llm.verdict_provider_run() as scope, \
            patch.object(llm.time, "monotonic", return_value=10), patch.object(llm.time, "sleep"), \
            patch.object(llm, "_call_groq", return_value="ok") as groq:
        llm._observe_groq_capacity({"x-ratelimit-remaining-tokens": "1500", "x-ratelimit-reset-tokens": "45s"})
        for budget in (0, llm._GROQ_WAIT_BUDGET_SECONDS):
            scope.groq_waited = budget
            assert llm.call_llm_with_fallback("test", "", "a,b") == "ok"
        assert groq.call_count == 2


def test_title_region_conflict_with_worldwide_location():
    row = dict(title="Engineer - Europe", location="Remote Worldwide")
    assert posting_eligibility(row, "Remote worldwide", "Palestine")[0] == "unknown"
