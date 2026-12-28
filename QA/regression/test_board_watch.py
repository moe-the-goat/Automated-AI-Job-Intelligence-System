"""Offline checks for employer handoff, direct coverage and user isolation."""
from datetime import datetime, timezone, timedelta
from unittest.mock import Mock, patch
import json

import pandas as pd

from multi_user_runner import _ApiCache, _prepare_candidates
from pipeline import board_watch as watch
from pipeline.core_match import assess_match
from pipeline.core_search import board_openings
from pipeline.retrieval import employer_windows
from QA.regression.test_quality_funnel import BODY

NOW = datetime(2026, 12, 26, 12, tzinfo=timezone.utc)
KEY = "12345678-1234-1234-1234-123456789abc"
URL = "https://jobs.ashbyhq.com/acme/" + KEY


def test_personal_watches_share_only_public_payloads_and_respect_windows():
    cache = _ApiCache()
    job = dict(jobUrl=URL, title="Backend Engineer", location="Canada",
               descriptionPlain=BODY, publishedAt=(NOW-timedelta(hours=36)).isoformat())
    rows = [job, job, dict(job, jobUrl=URL.replace("acme", "other")),
            dict(job, jobUrl=URL[:-1]+"a", isListed=False)]
    user = dict(followed_boards=["ashby:acme"])
    with patch("pipeline.board_watch.requests.get") as read:
        response = read.return_value.__enter__.return_value
        response.status_code = 200
        response.iter_content.return_value = [json.dumps(dict(jobs=rows)).encode()]
        assert watch.watched_jobs(dict(user, api_hours_old=24), cache, set(), now=NOW).empty
        results = watch.watched_jobs(user, cache, set(), now=NOW)
        assert list(results.job_url) == [URL]
        assert watch.watched_jobs({}, cache, set(), now=NOW).empty
        assert watch.watched_jobs(user, cache, {(watch.VENDORS["ashby"], "acme")}, now=NOW).empty
        assert read.call_count == 1 and read.call_args.kwargs["allow_redirects"] is False
        assert read.call_args.args[0].startswith("https://api.ashbyhq.com/posting-api/job-board/acme?")
        assert _prepare_candidates(results, {}, "entry", {"acme"}).empty


def test_no_forwarding_or_retries_after_denial():
    cache = _ApiCache()
    with patch("pipeline.board_watch.requests.get") as read:
        for bad in ("ashby:../foo", "https://linkedin.com/jobs/view/123", "lever:x?token=123", "other:x"):
            assert watch.watched_jobs(dict(followed_boards=[bad]), cache, set()).empty
        read.assert_not_called()
        response = read.return_value.__enter__.return_value
        response.status_code = 429
        response.headers = {"Retry-After": "300"}
        assert watch.watched_jobs(dict(followed_boards=["ashby:one","ashby:two"]), cache, set()).empty
        assert read.call_count == 1
    for url in (URL.replace("acme","other"), URL+"?secret=ab", URL.replace("com/", "com.fake/")):
        assert not watch.identity("ashby", "acme", url)
    assert not watch.identity("greenhouse","a","https://boards.greenhouse.io/a/jobs/10?gh_jid=11")


def test_direct_domestic_opening_survives_only_in_its_market_and_time_window():
    row = dict(job_url=URL.replace("acme","baseten"), company="Baseten", title="Backend Engineer",
               location="Canada", description=BODY, description_completeness="full",
               date_posted=datetime.now(timezone.utc).isoformat())
    rows = board_openings("baseten", [row, dict(row, job_url=URL)])
    assert len(rows) == 1 and rows[0]["source"] == "ats_discovery_baseten"
    fresh = employer_windows(pd.DataFrame(rows), 72, lambda raw, **_:raw)
    assert len(_prepare_candidates(fresh, {"home_country":"Canada"}, "entry")) == 1
    assert _prepare_candidates(fresh, {"home_country":"Palestine"}, "entry").empty
    fresh["date_posted"] = (datetime.now(timezone.utc) - timedelta(days=5)).isoformat()
    assert employer_windows(fresh, 72, lambda raw, **_:raw).empty


def test_recruiter_never_becomes_a_confirmation_or_overrides_a_block():
    role = dict(source="ats_discovery_clera", title="Backend Engineer", job_url=URL, location="Canada",
                description=BODY, description_completeness="full", home_country="Canada")
    raw = dict(is_valid=True, suspicious=False, scam=False, tech_fit=95, experience_fit=90)
    result = assess_match(role, raw, "Built Python APIs and PostgreSQL services.", BODY, "entry")
    assert not result["is_valid"] and result["logistics_fit"] == 0
    assert "agency" in result["eligibility_note"]
    assert _prepare_candidates(pd.DataFrame([role]), {}, "entry", {"other"}).empty


def test_discovery_never_bumps_direct_opportunities_for_unverified_clients():
    frame = pd.DataFrame({"source": ["ats_discovery_clera"] * 8 + ["other", None, "ats_company"]})
    for capacity, expected in [(1, 3), (3, 3), (4, 4), (35, 5)]:
        kept = watch.protect_direct_roles(frame, capacity)
        assert len(kept) == expected
        assert list(kept.source[:3]) == ["other", None, "ats_company"]
    row = dict(source="ats_discovery_clera", title="Backend Engineer", job_url=URL, location="Canada",
               description=BODY + " You must have 4 years of professional experience.",
               description_completeness="full")
    assert _prepare_candidates(pd.DataFrame([row]), {"home_country": "Canada"}, "entry").empty
