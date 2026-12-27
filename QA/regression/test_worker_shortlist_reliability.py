"""Reproduce failures between discovery, matching, feedback and delivery."""
import json
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import pandas as pd

import multi_user_runner as worker
from pipeline.core_ai import _senior_experience_reason, evaluate_job_with_gemini
from pipeline.core_filter import filter_api_jobs
from pipeline.core_local_sources import _local_company_matches
from pipeline.core_match import assess_match, posting_eligibility, posting_key
from pipeline.core_posting import PostingDescription


URL = "https://www.linkedin.com/jobs/view/101"
ROW = {"title": "Backend Engineer", "company": "Sample", "location": "Nablus", "job_url": URL}
BODY = "Build and test Python APIs and maintain PostgreSQL pipelines used by the product engineering team."
CV = "Built and tested Python APIs for a capstone project."
VERDICT = {
    "is_valid": True, "tech_fit": 90, "experience_fit": 85,
    "role_evidence": "test Python APIs", "cv_evidence": "tested Python APIs",
    "suspicious": False, "scam": False,
}


def test_local_shard_artifact_preserves_dates_and_nulls():
    with TemporaryDirectory() as folder:
        artifact = str(Path(folder) / "local_jobs.json")
        worker._dump_local_jobs(artifact, [
            {**ROW, "date_posted": date(2026, 12, 10), "is_remote": float("nan")},
            {**ROW, "title": "Firmware Intern", "date_posted": pd.Timestamp("2026-12-10T10:00:00Z")},
        ])
        rows = worker._load_local_jobs(artifact)
    assert len(rows) == 2 and rows[0]["date_posted"].startswith("2026-12-10")
    assert rows[0]["is_remote"] is None and rows[1]["title"] == "Firmware Intern"


def test_local_collector_rejects_blank_company_and_partial_words():
    assert _local_company_matches("ASAL Technologies", "Asal")
    assert _local_company_matches("ASAL-Technologies", "Asal Technologies")
    for company in ("", None, float("nan"), "Asalsoft"):
        assert not _local_company_matches("ASAL", company)


def test_feed_cutoff_respects_date_only_iso_and_epoch_milliseconds():
    now = datetime.now(timezone.utc)
    old = now - timedelta(days=20)
    rows = [
        {**ROW, "company": "ISO", "date_posted": now.isoformat()},
        {**ROW, "company": "Old date-only", "date_posted": old.date().isoformat()},
        {**ROW, "company": "Old milliseconds", "date_posted": int(old.timestamp() * 1000)},
        {**ROW, "company": "Fresh seconds", "date_posted": str(int(now.timestamp()))},
        {**ROW, "company": "Undated", "date_posted": None},
    ]
    surviving = filter_api_jobs(pd.DataFrame(rows), hours_old=72)
    assert surviving["company"].tolist() == ["ISO", "Fresh seconds", "Undated"]


def test_feed_cutoff_keeps_nulls_and_overflow_values_out_of_epoch_conversion():
    now = datetime.now(timezone.utc)
    rows = [
        {**ROW, "company": "Employer ATS", "date_posted": now.isoformat()},
        {**ROW, "company": "Recent milliseconds", "date_posted": int(now.timestamp() * 1000)},
        {**ROW, "company": "Ancient seconds", "date_posted": "1"},
        {**ROW, "company": "Overflow", "date_posted": "1e308"},
        {**ROW, "company": "Infinite", "date_posted": "inf"},
        {**ROW, "company": "Undated", "date_posted": None},
    ]
    convert = pd.to_datetime

    def reject_unsafe_epoch_inputs(values, **kwargs):
        if "unit" in kwargs:
            assert values.notna().all()
            assert values.abs().lt(10**13).all()
        return convert(values, **kwargs)

    feed = pd.DataFrame(rows, index=[0, 0, 1, 1, 2, 2])
    with patch.object(pd, "to_datetime", side_effect=reject_unsafe_epoch_inputs):
        surviving = filter_api_jobs(feed, hours_old=72)
    assert surviving["company"].tolist() == [
        "Employer ATS", "Recent milliseconds", "Overflow", "Infinite", "Undated",
    ]


def test_seniority_requires_the_role_itself_and_the_lower_end_of_a_range():
    for body in (
        "2-5 years of experience.",
        "3 to 6 years in backend engineering.",
        "5 years of experience preferred.",
        "Preferred: 5 years of relevant experience.",
        "You'll work with a Staff Engineer who mentors junior developers.",
    ):
        assert _senior_experience_reason(body) is None, body
    assert _senior_experience_reason("5-8 years of experience required.")
    assert _senior_experience_reason("You will act as a staff engineer.")


def test_company_wide_remote_language_does_not_override_role_location():
    row = {**ROW, "location": "Remote", "hiring_scope": "Worldwide"}
    cases = (
        "This role is based in California. Our team works remotely worldwide.",
        "This position is not remote worldwide.",
        "The job is located in Canada. Work from anywhere in the world is a company benefit.",
    )
    for body in cases:
        assert posting_eligibility(row, body)[0] in {"unknown", "excluded"}
    assert posting_eligibility({**row, "hiring_scope": ""}, "We are a worldwide remote company.")[0] == "unknown"
    assert posting_eligibility(row, "Work remotely from any country.")[0] == "eligible"


def test_grounded_missing_requirement_keeps_role_as_a_review_lead():
    gap = "An active professional engineering licence is required."
    result = assess_match(ROW, {**VERDICT, "gap_evidence": gap}, CV, BODY + " " + gap, "entry")
    assert not result["is_valid"] and result["review_lead"]
    assert gap in result["gap_note"]


def test_generic_overlap_does_not_verify_cv_fit():
    result = {**VERDICT, "role_evidence": "experience with COBOL", "cv_evidence": "experience with Go"}
    scored = assess_match(ROW, result, "I have experience with Go.", "This role requires experience with COBOL.", "entry")
    assert not scored["has_cv_evidence"] and not scored["is_valid"]


def test_posting_ids_shared_by_the_reader_and_seen_job_tracker():
    assert posting_key("https://www.indeed.com/jobs?q=python&vjk=abc123") == posting_key(
        "https://www.indeed.com/viewjob?jk=abc123&from=search"
    )
    assert posting_key("https://www.indeed.com/viewjob?jk=abc123") != posting_key(
        "https://www.indeed.com/viewjob?jk=abc124"
    )
    url = "https://sample.wd1.myworkdayjobs.com"
    assert posting_key(f"{url}/en-US/Site/job/Home/Backend_JR10?source=JobBoard") == posting_key(
        f"{url}/Site/job/Home/Backend_JR10?source=Careers"
    )
    assert posting_key(f"{url}/Site/job/Home/Backend_JR10") != posting_key(
        f"{url}/Site/job/Home/Backend_JR11"
    )


def test_feedback_lookup_uses_the_checked_posting_and_skips_unreadable_jobs():
    preferences = Mock(return_value="Interested in APIs.")
    posting = PostingDescription(BODY, "verified", URL)
    with patch("pipeline.core_posting.fetch_posting_description", return_value=posting):
        with patch("pipeline.core_llm.call_gemini_verdict", return_value=json.dumps(VERDICT)):
            evaluate_job_with_gemini({**ROW, "description": "unrelated preview"}, CV, "fake",
                                     preferences_for=preferences)
    assert preferences.call_args.args[0]["description"] == BODY
    preferences.reset_mock()
    with patch("pipeline.core_posting.fetch_posting_description", return_value=None):
        evaluate_job_with_gemini(ROW, CV, "fake", preferences_for=preferences)
    preferences.assert_not_called()


def run_worker_with_model_outage(recovery, *, dry_run=False, location=ROW["location"], persisted=7, learning=False,
                                 embed=None, history=None, trigger="scheduled", used=0, empty=False, count=7,
                                 minimum=0, top_n=55, db=None, template=None, primary_ok=False,
                                 profile=None, adapters=None):
    jobs = pd.DataFrame([
        {**ROW, "title": f"Backend Engineer {index}", "job_url": f"https://example.org/jobs/{index}",
         "location": location, "description": BODY, "description_completeness": "full"}
        for index in range(count)
    ])
    tracker = Mock()
    tracker.is_seen.return_value = False
    preferences = Mock(return_value="")
    config = {
        "_runs_used_today": Mock(return_value=used),
        "_insert_run": Mock(return_value=1),
        "_set_next_run": Mock(),
        "_build_preferences_provider": Mock(return_value=(preferences, "digest")),
        "_scrape_for_user": Mock(return_value=jobs.iloc[:0] if empty else jobs),
        "load_blocked_companies": Mock(return_value=set()),
        "attach_similarity": Mock(side_effect=embed or (lambda frame, *_, **__: (frame, {}))),
        "load_job_embedding_history": Mock(return_value=history or {}),
        "save_job_embedding_history": Mock(),
        "_persist_job_results": Mock(return_value=persisted),
        "_finalize_run": Mock(),
        "_flush_llm_usage": Mock(),
        "create_feedback_token": Mock(return_value="test-token"),
        "send_email_transport": Mock(return_value=(True, None)),
        "SupabaseJobTracker": Mock(return_value=tracker),
    }
    user = {"user_id": "test", "notification_email": "candidate@example.org", "cv_text": CV,
            "frequency_hours": 24, "next_run_at": "2026-12-20T07:00:00Z"}
    user.update(search_learning_enabled=learning, learning_revision="rev", learning_changed_at="now",
                learning_window_days=30, min_match_percentage=minimum, ai_eval_top_n=top_n)
    if template:
        user["search_queries"] = [template]
        config["_persist_job_results"].side_effect = lambda db, run, uid, top, leads: len(top)+len(leads)
        def collected(profile, cache):
            worker.search_learning.capture(profile, template, "indeed", jobs)
            return jobs
        config["_scrape_for_user"].side_effect = collected
    if profile:
        user.update(profile)
    if adapters:
        config.update(adapters)
    with patch.multiple(worker, **config):
        with patch.dict("os.environ", {
            "CEREBRAS_API_KEY": "fake", "GEMINI_API_KEY": "fake", "APP_BASE_URL": "https://app.example.org",
        }):
            primary_result = recovery if primary_ok else RuntimeError("quota exhausted")
            with patch("pipeline.core_llm.call_llm_with_fallback", side_effect=primary_result) as primary:
                with patch("pipeline.core_llm.call_gemini_verdict", side_effect=recovery) as gemini:
                    worker._run_for_user(user, db or Mock(), worker._ApiCache(), dry_run=dry_run, trigger=trigger)
                    config["provider_inputs"] = (primary.call_args_list, gemini.call_args_list)
    return config, gemini.call_count, preferences.call_count


def test_learning_is_optional_and_only_records_completed_runs():
    verdict = lambda *_, **__: json.dumps(VERDICT)
    with patch("pipeline.search_learning.prepare", side_effect=lambda db, user, jobs, reserve, **kw: (reserve, session)) as prepare:
        session = Mock(uid="test",revision="rev",enabled=True,history=[],signals={"hits":[1]})
        baseline, _, before = run_worker_with_model_outage(verdict)
        run_worker_with_model_outage(verdict, learning=True, dry_run=True)
        prepare.assert_not_called()
        run_worker_with_model_outage(verdict, learning=True, persisted=0)
        session.save.assert_not_called()
        prepare.side_effect = lambda db, user, jobs, matches, **kw: (matches.iloc[::-1], session)
        learned, _, after = run_worker_with_model_outage(verdict, learning=True)
        assert baseline["provider_inputs"] == learned["provider_inputs"]
        assert all(baseline["provider_inputs"])
        assert baseline["attach_similarity"].call_args.args[0].equals(learned["attach_similarity"].call_args.args[0])
        session.save.assert_called_once()
        assert before == after and before > 0
        from pipeline.search_learning import Learning
        _, user, candidates, matches = prepare.call_args.args
        assert matches["is_valid"].all() and len(matches) == 7
        observer = Learning(user)
        observer.observe(candidates)
        assert len(observer.signals["hits"]) == 7


def test_new_discovery_competes_and_reaches_the_normal_digest_only_when_approved():
    url = "https://www.indeed.com/viewjob?jk=learned"
    def expand(db, user, run_id, ordinary, *args, **kwargs):
        extra = dict(ordinary.iloc[0], job_url=url, posting_key=url, company="New Employer",
                     title="Backend Engineer Discovery")
        return pd.concat([ordinary, pd.DataFrame([extra])], ignore_index=True), None
    with patch("pipeline.search_learning.expand", side_effect=expand) as experiment:
        verdict = lambda *a, **kw: json.dumps(VERDICT)
        run_worker_with_model_outage(verdict, learning=False)
        run_worker_with_model_outage(verdict, learning=True, dry_run=True)
        experiment.assert_not_called()
        config, _, _ = run_worker_with_model_outage(verdict, learning=True, persisted=8)
        assert url in config["attach_similarity"].call_args.args[0].job_url.tolist()
        assert url in config["_persist_job_results"].call_args.args[3].job_url.tolist()
        assert url in str(config["send_email_transport"].call_args)
        config["SupabaseJobTracker"].return_value.mark_seen.assert_any_call(url)
        high, _, _ = run_worker_with_model_outage(verdict, learning=True, persisted=8, minimum=100)
        assert url in high["_persist_job_results"].call_args.args[3].job_url.tolist()
        high["send_email_transport"].assert_not_called()
        capped, _, _ = run_worker_with_model_outage(verdict, learning=True, count=35, top_n=5, persisted=25)
        normal, _, _ = run_worker_with_model_outage(verdict, learning=False, count=35, top_n=5, persisted=25)
        assert list(map(len,capped["provider_inputs"])) == list(map(len,normal["provider_inputs"])) == [10,25]


def _assert_no_writes(config):
    for name in ("_insert_run", "_set_next_run", "_persist_job_results", "_finalize_run",
                 "save_job_embedding_history", "_flush_llm_usage", "create_feedback_token",
                 "send_email_transport"):
        config[name].assert_not_called()
    tracker = config["SupabaseJobTracker"].return_value
    tracker.mark_seen.assert_not_called()
    tracker.save.assert_not_called()


def test_dry_run_reaches_real_scoring_without_writing_or_sending():
    for trigger in ("scheduled", "manual"):
        config, recovered, _ = run_worker_with_model_outage(
            lambda *_, **__: json.dumps(VERDICT), dry_run=True, trigger=trigger,
            embed=lambda frame, *_, **__: (frame, dict.fromkeys(frame["job_url"], [1.0, 0.0])),
        )
        assert recovered == 7
        _assert_no_writes(config)


def test_dry_run_preserves_state_on_empty_or_failed_search():
    for empty in (True, False):
        config, attempted, _ = run_worker_with_model_outage(
            RuntimeError("Gemini unavailable"), dry_run=True, empty=empty,
        )
        assert attempted == (0 if empty else 7)
        _assert_no_writes(config)


def test_manual_run_records_quota_and_delivery_but_preserves_schedule_even_on_failure():
    for failed in (False, True):
        recovery = RuntimeError("Gemini unavailable") if failed else lambda *_, **__: json.dumps(VERDICT)
        config, attempted, _ = run_worker_with_model_outage(recovery, trigger="manual", used=1)
        assert attempted == 7
        config["_runs_used_today"].assert_called_once()
        config["_insert_run"].assert_called_once()
        assert config["_insert_run"].call_args.kwargs["trigger"] == "manual"
        final = config["_finalize_run"].call_args.kwargs
        assert final["status"] == ("failed" if failed else "success")
        assert config["send_email_transport"].call_count == (0 if failed else 1)
        config["_set_next_run"].assert_not_called()


def test_exhausted_manual_and_preview_runs_neither_consume_slots_nor_change_due_time():
    for trigger, dry_run in (("manual", False), ("manual", True), ("scheduled", True)):
        config, _, _ = run_worker_with_model_outage(
            None, trigger=trigger, dry_run=dry_run, used=worker.MAX_RUNS_PER_DAY,
        )
        config["_runs_used_today"].assert_called_once()
        config["_scrape_for_user"].assert_not_called()
        _assert_no_writes(config)


def test_gemini_can_use_its_existing_budget_to_recover_the_best_failed_jobs():
    config, recovered, preference_reads = run_worker_with_model_outage(lambda *_, **__: json.dumps(VERDICT))
    assert recovered == preference_reads == 7
    assert config["_finalize_run"].call_args.kwargs["ai_evaluated"] == 7
    assert config["_finalize_run"].call_args.kwargs["status"] == "success"
    assert len(config["_persist_job_results"].call_args.args[3]) == 7


def test_total_provider_outage_is_recorded_as_a_failed_run_for_retry():
    config, attempted, _ = run_worker_with_model_outage(RuntimeError("Gemini unavailable"))
    assert attempted == 7
    final = config["_finalize_run"].call_args.kwargs
    assert final["status"] == "failed" and final["ai_evaluated"] == 0
    assert "No AI provider returned a verdict" in final["error"]
    assert config["_set_next_run"].call_count == 2
    config["_persist_job_results"].assert_not_called()


def test_empty_ranking_ends_cleanly_before_provider_dispatch():
    def low_scores(frame, *args, **kwargs):
        return frame.assign(similarity=0.01), {url: [1] for url in frame.job_url}

    with patch.object(worker, "_apply_similarity_floor", side_effect=lambda frame, *_: frame.iloc[:0]), \
            patch.object(worker, "SIMILARITY_FLOOR", 0.3), patch.object(worker, "evaluate_queue") as queue:
        config, _, _ = run_worker_with_model_outage(AssertionError("no jobs"), embed=low_scores)
    queue.assert_not_called()
    assert config["_finalize_run"].call_args.kwargs["status"] == "success"
    config["send_email_transport"].assert_not_called()


def test_leads_only_email_links_back_to_feedback_for_that_run():
    config, _, _ = run_worker_with_model_outage(
        lambda *_, **__: json.dumps(VERDICT), dry_run=False, location="Remote, EMEA",
    )
    assert config["_persist_job_results"].call_args.args[3].empty
    config["create_feedback_token"].assert_called_once()
    assert config["create_feedback_token"].call_args.args == ("test", 1)
    config["send_email_transport"].assert_called_once()
    email = config["send_email_transport"].call_args
    assert "job leads to check" in email.args[1]
    for part in (email.args[2], email.kwargs["text"]):
        assert "Rate these leads" in part
        assert "https://app.example.org/f/test-token" in part


def test_write_failure_cannot_report_saved_matches_or_send_their_email():
    config, _, _ = run_worker_with_model_outage(
        lambda *_, **__: json.dumps(VERDICT), dry_run=False, persisted=0,
    )
    status = config["_finalize_run"].call_args.kwargs
    assert status["status"] == "failed"
    assert status["approved"] == status["lower_ranked"] == 0
    assert config["_set_next_run"].call_count == 2
    config["create_feedback_token"].assert_not_called()
    config["send_email_transport"].assert_not_called()


def test_matching_text_at_another_requisition_does_not_erase_candidates():
    config, _, _ = run_worker_with_model_outage(
        lambda *_, **__: json.dumps(VERDICT),
        embed=lambda frame, *_, **__: (frame, dict.fromkeys(frame["job_url"], [1.0, 0.0])),
        history={"https://example.org/jobs/previous-requisition": [1.0, 0.0]},
    )
    assert config["_finalize_run"].call_args.kwargs["ai_evaluated"] == 7
    assert config["_finalize_run"].call_args.kwargs["approved"] == 7


def test_embedding_cache_key_starts_with_its_shards_restore_prefix():
    from pathlib import Path

    workflow = Path(worker.__file__).parent / ".github" / "workflows" / "multi_user.yml"
    cache_config = workflow.read_text(encoding="utf-8").split("- name: Restore embedding caches", 1)[1]
    key = cache_config.split("key: ", 1)[1].splitlines()[0]
    prefix = cache_config.split("restore-keys: |", 1)[1].splitlines()[1].strip()
    assert key.startswith(prefix)

def test_small_preview_caps_embedding_pool_and_retries_without_writes():
    with patch.dict("os.environ", {"JOB_PREVIEW_SAMPLE": "true"}):
        config, recovered, reads = run_worker_with_model_outage(
            lambda *_, **__: json.dumps(VERDICT), dry_run=True, count=25)
    _assert_no_writes(config)
    assert len(config["attach_similarity"].call_args.args[0]) == 12
    assert recovered == reads == 12


def test_unverified_workplace_stays_on_dashboard_even_after_provider_recovery():
    config, _, _ = run_worker_with_model_outage(
        lambda *_, **__: json.dumps(VERDICT), dry_run=False, location="Singapore",
    )
    assert len(config["_persist_job_results"].call_args.args[4]) == 7
    config["create_feedback_token"].assert_not_called()
    config["send_email_transport"].assert_not_called()
