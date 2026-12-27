"""Every completed verdict consumes one evaluation across daily runs."""
from unittest.mock import Mock, patch

import pandas as pd

import multi_user_runner as worker
from pipeline.core_posting import PostingDescription
from pipeline.core_supabase import SupabaseJobTracker
from pipeline.funnel import Funnel, before_ranking
from QA.unit.test_supabase_tracker import _FakeClient
from QA.regression.test_quality_funnel import BODY, job


def test_rejected_verdict_is_seen_but_an_unanswered_call_remains_retryable():
    import json
    from QA.regression.test_worker_shortlist_reliability import VERDICT, run_worker_with_model_outage
    rejected = json.dumps(dict(VERDICT, is_valid=False, tech_fit=10, experience_fit=10))
    config, attempted, _ = run_worker_with_model_outage(
        [rejected, RuntimeError("provider unavailable")], count=2, persisted=0)
    assert attempted == 2
    final = config["_finalize_run"].call_args.kwargs
    assert final["status"] == "success" and final["ai_evaluated"] == 1
    tracker = config["SupabaseJobTracker"].return_value
    tracker.mark_seen.assert_called_once()
    tracker.save.assert_called_once()


def test_seen_still_hiring_lead_never_reaches_probe_ranking_or_delivery():
    old = dict(job(123, True), source="ats_greenhouse", still_hiring=True)
    db = _FakeClient()
    db.store["job_results"] = [dict(old, user_id="u", ai_evaluated=False)]
    user = dict(user_id="u", cv_text="New evidence of Python services.", frequency_hours=24)
    config = dict(_insert_run=Mock(return_value=7), _runs_used_today=Mock(return_value=0),
                  _build_preferences_provider=Mock(return_value=(None, "digest")),
                  _scrape_for_user=Mock(return_value=pd.DataFrame([old])),
                  _flush_llm_usage=Mock(), _finalize_run=Mock(), _set_next_run=Mock(),
                  before_ranking=Mock(), attach_similarity=Mock(), evaluate_queue=Mock(),
                  _persist_job_results=Mock(), send_email_transport=Mock())
    with patch.multiple(worker, **config):
        worker._run_for_user(user, db, worker._ApiCache(), dry_run=False)
    assert config["_finalize_run"].call_args.kwargs["status"] == "success"
    for name in ("before_ranking", "attach_similarity", "evaluate_queue", "_persist_job_results",
                 "send_email_transport"):
        config[name].assert_not_called()


@patch("pipeline.source_access.permitted", new=lambda site: True)  # Mock adapter only
def test_known_direct_alias_skips_probe_and_newly_resolved_alias_skips_embedding():
    direct = "https://boards.greenhouse.io/acme/jobs/123"
    tracker = SupabaseJobTracker("u", _FakeClient())
    tracker.mark_seen(direct)
    jobs = [dict(job(22), job_url_direct=direct + "?gh_src=feed"), job(33), job(44, True)]
    rows = worker._prepare_candidates(pd.DataFrame(jobs), {"paths": ["backend"]}, "entry")
    with patch("pipeline.core_posting.fetch_posting_description",
               return_value=PostingDescription(BODY, "verified", direct)) as fetch:
        pool = before_ranking(rows, ["backend"], BODY, "entry", {}, Funnel(), tracker=tracker)
    assert fetch.call_count == 1
    assert list(pool.company) == ["Company 44"]


def test_linkedin_reposts_require_matching_location_and_substantial_text():
    db = _FakeClient()
    body = BODY * 14
    row = dict(job(11, True), location="", description=body)
    db.store["job_results"] = [dict(user_id="u", company=row["company"], title=row["title"],
                                    job_url=row["job_url"], description_excerpt=body[:1000])]
    tracker = SupabaseJobTracker("u", db)
    copies = [dict(row, job_url=job(i)["job_url"], location=loc)
              for i, loc in enumerate(["", "London", "London", "Berlin"], 12)]
    assert tracker.is_repost(copies[0])
    assert not tracker.is_repost(dict(copies[0], description="Different role. " + body))
    assert not tracker.is_repost(dict(copies[0], company="Other employer"))
    rows = worker._prepare_candidates(pd.DataFrame(copies), {"paths": ["backend"]}, "entry")
    pool = before_ranking(rows, ["backend"], BODY, "entry", {}, Funnel(), tracker=tracker)
    assert sorted(pool.location) == ["Berlin", "London"]
