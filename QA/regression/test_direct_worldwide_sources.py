"""Regression cases from live Greenhouse, Ashby, WWR and Himalayas payloads."""
from unittest.mock import Mock, patch

from pipeline.core_ats import parse_ashby_payload, parse_greenhouse_payload
from pipeline.core_match import classify_posting_location
from pipeline.core_search import (
    fetch_himalayas_jobs, fetch_international_employer_jobs, parse_himalayas_payload, parse_wwr_feed,
)


def test_palestine_search_preserves_general_feed_and_deduplicates_without_inventing_scope():
    common = {"title": "Software Engineer", "applicationLink": "https://himalayas.app/jobs/1?utm_source=api"}

    def get(url, **kwargs):
        assert kwargs["timeout"] <= 10
        response = Mock()
        if "/search?" in url:
            assert "country=PS" in url
            jobs = [common, {"applicationLink": "https://himalayas.app/jobs/2", "expiryDate": 1}]
        else:
            jobs = [common, {"applicationLink": "https://himalayas.app/jobs/3"}]
        response.json.return_value = {"jobs": jobs}
        return response

    with patch("pipeline.core_search.requests.get", side_effect=get) as read:
        rows = fetch_himalayas_jobs().to_dict("records")
    assert read.call_count == 9
    for query in ("q=developer", "q=data", "q=junior"):
        assert any(query in call.args[0] for call in read.call_args_list)
    assert any("seniority=Entry-level" in call.args[0] for call in read.call_args_list)
    assert [r["job_url"] for r in rows] == [common["applicationLink"], "https://himalayas.app/jobs/3"]
    assert all(classify_posting_location(r)[0] == "unknown" for r in rows)


def test_supplemental_searches_require_full_technical_openings_and_respect_scope():
    body = "Build Python services and maintain databases for the engineering team. " * 4
    def page(url):
        jobs = []
        if any(q in url for q in ("associate%20engineer", "backend", "machine%20learning")):
            jobs = [dict(companyName="Example", title=t, description=desc,
                         locationRestrictions=scope, applicationLink=f"https://example.org/jobs/{i}")
                    for i, (t, desc, scope) in enumerate([
                        ("Associate Backend Engineer", body, []),
                        ("Backend Engineer", body, ["Canada"]),
                        ("Senior Backend Engineer", body, []),
                        ("Sales Representative", body, []),
                        ("Backend Engineer", "", []),
                        ("Research Intern", "Contribute to research in machine learning. " + body, ["Palestine"])])]
        return parse_himalayas_payload({"jobs": jobs})

    with patch("pipeline.core_search._himalayas_page", side_effect=page):
        rows = fetch_himalayas_jobs().to_dict("records")
    assert [row["title"] for row in rows] == ["Associate Backend Engineer", "Research Intern"]
    assert classify_posting_location(rows[0])[0] == "unknown"


def test_himalayas_retains_explicit_country_list_and_respects_contradiction():
    countries = ["Argentina", "Spain", "Egypt", "Italy", "Canada", "United Kingdom", "Jordan",
                 "New Zealand", "Germany", "Sweden", "Portugal", "Palestine, State of"]
    row = parse_himalayas_payload({"jobs": [{
        "locationRestrictions": countries, "employmentType": "Contractor",
        "applicationLink": "https://himalayas.app/jobs/test",
    }]}).iloc[0]
    assert row["source"] == "himalayas" and row["job_type"] == "contract"
    assert len(row["location"]) < 40
    assert classify_posting_location(row)[0] == "eligible"
    assert classify_posting_location(row, "Applicants must reside in Canada.")[0] == "excluded"


def test_wwr_preserves_restrictions_without_treating_default_region_as_verified():
    restricted, default = parse_wwr_feed({"entries": [
        {"region": "USA Only"}, {"region": "Anywhere in the World"},
    ]}).to_dict("records")
    assert classify_posting_location(restricted)[0] == "excluded"
    assert classify_posting_location(default)[0] == "unknown"


def test_direct_boards_use_requisition_level_evidence_and_isolate_outages():
    url = "https://job-boards.greenhouse.io/canonical/jobs/1234"

    def greenhouse(token, company):
        if token == "gitlab":
            raise ValueError("malformed feed")
        if token != "canonical":
            return []
        return parse_greenhouse_payload({"jobs": [
            {"location": {"name": "Home based - Worldwide"}, "absolute_url": url,
             "metadata": [{"name": "Employment Length", "value": "Full-time"}]},
            {"location": {"name": "Home based - EMEA"}},
        ]}, company)

    ashby = parse_ashby_payload({"jobs": [
        {"location": "Remote, Global", "employmentType": "PartTime"},
        {"location": "Remote, Global", "isListed": False},
    ]}, "Supabase")
    with patch("pipeline.international_careers.fetch_careers_jobs", return_value=[]), \
            patch("pipeline.core_ats.fetch_lever_jobs", return_value=[]), \
            patch("pipeline.core_ats.fetch_greenhouse_jobs", side_effect=greenhouse), \
            patch("pipeline.core_ats.fetch_ashby_jobs", return_value=ashby):
        world, emea, global_job = fetch_international_employer_jobs().to_dict("records")
    assert world["job_url"] == url and world["source"] == "ats_canonical"
    assert world["job_type"] == "fulltime" and not world["job_type_is_inferred"]
    assert classify_posting_location(world)[0] == "eligible"
    assert classify_posting_location(world, "This role is based in Canada.")[0] == "excluded"
    assert classify_posting_location(emea)[0] == "unknown" and emea["job_type_is_inferred"]
    assert global_job["job_type"] == "parttime" and global_job["source"] == "ats_supabase"
    assert classify_posting_location(global_job)[0] == "eligible"


def test_extra_pages_keep_observability_but_not_unrelated_sales():
    def get(url, **kwargs):
        jobs = [
            {"title": "Junior Software Developer - Observability", "applicationLink": "https://example.org/jobs/1"},
            {"title": "Business Development Representative", "applicationLink": "https://example.org/jobs/2"},
        ] if "q=developer" in url else []
        response = Mock()
        response.json.return_value = {"jobs": jobs}
        return response

    with patch("pipeline.core_search.requests.get", side_effect=get):
        frame = fetch_himalayas_jobs()
    assert list(frame.job_url) == ["https://example.org/jobs/1"]
