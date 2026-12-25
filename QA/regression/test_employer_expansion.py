"""Offline checks for employer profiles and cross-border public boards."""
from datetime import datetime, timezone
import json
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd

from QA.analysis import international_coverage, local_coverage
from pipeline import core_ats, core_jobsps as board, core_search
from pipeline.core_filter import technical_roles
from pipeline.core_match import classify_posting_location
from pipeline.local_registry import BOARDS, HOSTED

BODY = "Build and test production software in Python and SQL and own deployment and maintenance. "


def test_unavailable_direct_sites_keep_independent_hosted_routes():
    names = ("IConnect Technologies", "Fratello Software House")
    companies = [{"company name": n, "jobs website": BOARDS[n]} for n in names]
    assert board.employer_profiles(companies) == {HOSTED[n]: n for n in names}
    companies[0]["jobs website"] = "https://example.org/new"
    assert board.employer_profiles(companies) == {HOSTED[names[1]]: names[1]}


def test_profiles_are_bounded_rotating_and_respect_workbook_edits():
    companies = [{"company name": company} for company in HOSTED]
    companies += [{"company name": "Example", "jobs website": url} for url in (
        "https://other.example/employers/example", "https://www.jobs.ps/jobs/example-3",
        "https://www.jobs.ps/employers/%2fexample", "https://www.jobs.ps/employers/a?next=x",
        "https://www.jobs.ps/employers/%D8%B9%D9%86%D8%A8/jobs/")]
    companies[0]["jobs website"] = "https://careers.example/jobs"
    profiles = {}
    for day in range(len(companies)):
        batch = board.employer_profiles(companies, day)
        assert len(batch) == 3
        profiles.update(batch)
    assert set(profiles) == set(list(HOSTED.values())[1:]) | {companies[-1]["jobs website"]}


def test_profile_rotation_covers_every_first_slot_even_for_multiples_of_three():
    assert local_coverage.profile_rotation([{}]) == {"scheduled": 0, "first_slot": 0, "days_to_cover": 0}
    for size in (1, 2, 3, 6, 23, 30, 31):
        rows = [{"company name": str(i), "jobs website": f"https://www.jobs.ps/employers/name-{i}"}
                for i in range(size)]
        batches = [board.employer_profiles(rows, day) for day in range(73, 73 + size)]
        assert len({next(iter(batch)) for batch in batches}) == size
        assert all(len(batch) == min(3, size) for batch in batches)
        assert len(set().union(*batches[:(size + 2) // 3])) == size
        assert local_coverage.profile_rotation(rows + rows) == {
            "scheduled": size, "first_slot": size, "days_to_cover": (size + 2) // 3,
        }


def _response(markup="", status=200):
    return SimpleNamespace(status_code=status, text=markup)


def _detail(company):
    record = {"@type": "JobPosting", "title": "Software Engineer", "description": BODY,
              "datePosted": datetime.now(timezone.utc).isoformat(),
              "hiringOrganization": {"name": company}}
    return _response('<script type="application/ld+json">' + json.dumps(record) + '</script>')


def test_arabic_and_english_profiles_share_ids_and_check_employers():
    urls = []
    company = "Quartz Technologies (QTZ)"
    profile = HOSTED[company]

    def get(url, **kwargs):
        assert not kwargs["allow_redirects"]
        urls.append(url)
        if url in (board.LISTINGS_URL, board.LATEST_URL):
            return _response('<a href="/en/jobs/software-engineer-12">one</a>')
        if url == profile:
            return _response('<a href="/jobs/software-developer-12">repeat</a>'
                             '<a href="/jobs/مطور-برمجيات-23">two</a>'
                             '<a href="/jobs/engineer-software-24">sidebar</a>')
        return _detail("شركة كوارتز تكنولوجيز" if url.endswith("-23") else "Other")

    health = {}
    with patch.object(board.requests, "get", side_effect=get):
        rows = board.fetch_jobsps_jobs(profiles={profile: company}, health=health)
    assert [row["job_url"].split("-")[-1] for row in rows] == ["12", "23"]
    assert len(urls) == 6 and health["profile_jobs"] == 1 and health["unsupported"] == 1
    assert health["profiles_ok"] == 1 and health["attempted"] == 3


def test_profile_denial_or_exhausted_budget_preserves_prior_results():
    responses = [_response('<a href="/en/jobs/software-engineer-12">a</a>'),
                 _response("No jobs available"), _detail("Other"), _response(status=403)]
    profiles = board.employer_profiles([{"company name": name} for name in HOSTED])
    for limit, attempts, state in [(40, 4, "blocked"), (1, 3, "ok")]:
        health = {}
        with patch.object(board.requests, "get", side_effect=responses) as get:
            jobs = board.fetch_jobsps_jobs(profiles=profiles, max_jobs=limit, health=health)
        assert len(jobs) == 1 and get.call_count == attempts and health["status"] == state
    with patch.object(board.requests, "get", return_value=_response(status=429)) as get:
        assert not board.fetch_jobsps_jobs(profiles=profiles)
        assert get.call_count == 1


def test_present_tense_sponsorship_and_explicit_benefits_need_positive_evidence():
    row = {"location": "London", "title": "Software Engineer"}
    for offer in ("We sponsor visas.", "We sponsor work visas and help you navigate the process.",
                  "We sponsor visas to help exceptional talent.",
                  "COMPENSATION & BENEFITS\n\n - Equity\n\n - Visa sponsorships\n - Health insurance"):
        assert classify_posting_location(row, BODY + "\n" + offer)[0] == "international"
    for offer in ("We sponsor visas on a case-by-case basis.", "Ask if we sponsor visas.",
                  "Do we sponsor visas?", "We sponsor visas for existing staff.",
                  "We can sponsor visas to Germany; for any other country, you need existing rights.",
                  "We sponsor visas. This position is not eligible for new visa sponsorship.",
                  "Questions\n - Visa sponsorships", "Benefits\n - Visa sponsorships only for transfers",
                  "We sponsor work visas only in the US.", "We sponsor visas for other positions."):
        assert classify_posting_location(row, BODY + "\n" + offer)[0] != "international"


def test_encoded_tenant_keeps_exact_links_and_never_invents_dates():
    job = {"title": "Member of Technical Staff, Infrastructure", "location": "London",
           "descriptionPlain": BODY + "We sponsor visas.",
           "jobUrl": "https://jobs.ashbyhq.com/Applied%20Compute/abc"}
    jobs = [job, dict(job, jobUrl="https://jobs.ashbyhq.com/Applied%2FCompute/abc"),
            dict(job, jobUrl="https://jobs.ashbyhq.com/Other/abc")]
    rows = core_search.board_openings("Applied Compute", core_ats.parse_ashby_payload({"jobs": jobs}, "Example"))
    assert len(technical_roles(pd.DataFrame(rows))) == len(rows) == 1
    assert not rows[0]["date_posted"] and rows[0]["source"] == "ats_applied-compute"
    assert not rows[0].get("is_remote") and rows[0]["job_url"] == job["jobUrl"]


def test_remote_opening_is_not_displaced_by_conditional_office_roles():
    url = "https://jobs.ashbyhq.com/inferact/"
    remote = {"title": "Member of Technical Staff, Cloud", "location": "Remote", "isRemote": True,
              "descriptionPlain": BODY + "Location: Fully remote, worldwide.", "jobUrl": url + "remote"}
    jobs = [dict(remote, jobUrl=url + str(i), title="Software Engineer", location="London",
                 isRemote=False, descriptionPlain=BODY + "We sponsor visas on a case-by-case basis.")
            for i in range(15)]
    jobs += [remote, dict(remote, jobUrl=url + "narrow", secondaryLocations=["US"])]
    rows = core_search.board_openings("inferact", core_ats.parse_ashby_payload({"jobs": jobs}, "Inferact"))
    assert len(rows) == 12 and rows[0]["job_url"] == remote["jobUrl"]
    assert classify_posting_location(rows[0])[2] == "remote"
    assert all(row["job_url"] != url + "narrow" for row in rows)


def test_board_audit_uses_registered_feeds_only_and_counts_evidence_separately():
    with patch.object(international_coverage, "observe") as read:
        assert international_coverage.report(["parallel"]) == {"parallel": "Parallel"}
        try:
            international_coverage.report(["https://other.example"], live=True)
        except ValueError:
            pass
        else:
            raise AssertionError("Unregistered feed accepted")
        read.assert_not_called()
        row = dict(title="Software Engineer", location="London", date_posted="2020-06-24T00:00:00Z",
                   description=BODY + "We sponsor visas.", description_completeness="full")
        read.return_value = {"p_status": "ok", "p_rows": [row, dict(row, date_posted="", description="")]}
        result = international_coverage.report(["parallel"], live=True)["parallel"]
        assert result["age"] == {"older": 1, "unknown": 1, "fresh": 0}
        assert result["location_evidence"] == {"international": 1, "incomplete": 1}
        assert BODY not in str(result)
        assert read.call_count == 1
