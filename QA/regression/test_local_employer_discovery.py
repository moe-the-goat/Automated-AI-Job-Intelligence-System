"""Source-backed local discovery when job boards or search engines fail."""
from datetime import datetime, timedelta, timezone
from unittest.mock import Mock, patch

from pipeline import core_local_sources as local, core_websearch as search
from pipeline.core_posting import source_description


PATH = "/job/Palestine-Rawabi/Software-QA-Engineer_JR2001"
URL = "https://nvidia.wd5.myworkdayjobs.com/NVIDIAExternalCareerSite" + PATH


def _info(**fields):
    return {
        "title": "Software QA Engineer", "jobReqId": "JR2001", "externalUrl": URL,
        "location": "Palestine, Rawabi", "country": {"descriptor": "Palestine"},
        "canApply": True, "posted": True, "timeType": "Full time",
        "startDate": datetime.now(timezone.utc).date().isoformat(),
        "jobDescription": "<p>Develop automated integration tests for our networking products in Python and maintain continuous integration pipelines.</p>",
        **fields,
    }


def _response(payload):
    result = Mock(status_code=200)
    result.json.return_value = payload
    return result


def test_public_employer_feed_verifies_requisition_and_workplace():
    with patch.object(local.requests, "post", return_value=_response({"jobPostings": [
        {"externalPath": path} for path in [PATH, PATH, "/job/../bogus", "//other.test/path"]
    ]})), patch.object(local.requests, "get", return_value=_response({"jobPostingInfo": _info()})) as detail:
        jobs = local._nvidia_palestine_jobs()
    assert detail.call_count == 1
    assert detail.call_args.args[0] == "https://nvidia.wd5.myworkdayjobs.com/wday/cxs/nvidia/NVIDIAExternalCareerSite" + PATH
    assert len(jobs) == 1
    assert jobs[0]["job_url"] == URL
    assert jobs[0]["location"] == "Palestine, Rawabi"
    assert source_description(jobs[0]).quality == "source"


def test_employer_does_not_treat_search_text_as_eligibility_or_return_dead_roles():
    stale = datetime.now(timezone.utc) - timedelta(days=80)
    for fields in [
        {"location": "Palestine, TX", "country": {"descriptor": "United States"}},
        {"canApply": False}, {"posted": False}, {"startDate": stale.date().isoformat()},
        {"externalUrl": URL + "-different"}, {"jobReqId": "JR9001"}, {"jobDescription": ""},
    ]:
        with patch.object(local.requests, "post", return_value=_response({"jobPostings": [{"externalPath": PATH}]})), \
             patch.object(local.requests, "get", return_value=_response({"jobPostingInfo": _info(**fields)})):
            assert not local._nvidia_palestine_jobs()


def test_employer_preserves_results_and_stops_on_rate_limit():
    paths = [PATH, PATH + "-1", PATH + "-2"]
    with patch.object(local.requests, "post", return_value=_response({"jobPostings": [
        {"externalPath": path} for path in paths
    ]})), patch.object(local.requests, "get", side_effect=[
        _response({"jobPostingInfo": _info()}), Mock(status_code=429)
    ]) as detail:
        assert len(local._nvidia_palestine_jobs()) == 1
        assert detail.call_count == 2


@patch("pipeline.source_access.permitted", new=lambda site: True)  # Mock adapter only
def test_public_search_targets_individual_posts_and_verifies_employer():
    activity = int(datetime.now(timezone.utc).timestamp() * 1000) << 22
    hit = f"https://www.linkedin.com/posts/actual-company_hiring-activity-{activity}"
    with patch("pipeline.core_websearch.web_search", return_value=[
        {"href": hit}, {"href": hit.replace("actual-company", "unrelated-company")},
        {"href": hit.replace("www.linkedin.com", "notlinkedin.com")},
    ]) as query, patch("time.sleep"):
        rows = local.ddg_search_for_jobs("Actual Company", "", linkedin_handle="actual-company")
    assert "site:linkedin.com/posts" in query.call_args.args[0]
    assert [r["job_url"] for r in rows] == [hit]


def test_failed_recovery_probe_backs_off_without_sleeping_through_more_company_searches():
    engine = Mock()
    engine.text.side_effect = [TimeoutError(), [{"title": "back"}]]
    with patch.object(search, "_ddg_failures", 5), patch.object(search, "_ddg_resume_at", 0), \
         patch.object(search, "google_search_configured", return_value=False), \
         patch.dict("sys.modules", {"ddgs": Mock(DDGS=lambda: engine)}), \
         patch("time.monotonic", return_value=100) as now, patch("time.sleep") as sleep:
        assert not search.web_search("probe")
        now.return_value = 161
        assert not local.ddg_search_for_jobs("Example", "example.com")
        assert engine.text.call_count == 1
        sleep.assert_not_called()
        now.return_value = 221
        assert search.web_search("second probe")[0]["title"] == "back"
        assert search._ddg_failures == 0
