"""Public-only fixtures for junior, sponsored and genuinely worldwide jobs."""
from datetime import datetime, timezone
import json
from unittest.mock import patch

import pandas as pd
import requests

from QA.analysis import international_coverage
from pipeline import core_ats, core_search, employer_inventory, international_careers as careers
from pipeline import palestine_employers as local
from pipeline.core_filter import apply_pipeline_filters, filter_api_jobs
from pipeline.core_match import classify_posting_location
from pipeline.local_registry import BOARDS, WATCH
from pipeline.retrieval import employer_windows

BODY = "Develop Python services, test backend APIs and work with engineers on the full software lifecycle."
NOW = datetime.now(timezone.utc)


def response(markup, status=200):
    result = requests.Response()
    result.status_code = status
    result._content = markup.encode()
    return result


def test_greenhouse_graduate_job_family_does_not_override_seniority():
    titles = ["Member of Technical Staff, ML (New Grad)", "Member of Technical Staff, New Graduates",
              "Staff Software Engineer (New Grad)", "Senior Member of Technical Staff (New Grad)",
              "Member of Technical Staff, Experienced", "Member of Technical Staff, New Grad L5"]
    raw = [{"absolute_url": f"https://job-boards.greenhouse.io/nuancelabs/jobs/{n}",
            "title": title, "location": {"name": "Seattle"},
            "content": BODY + " We sponsor visas."} for n, title in enumerate(titles)]
    rows = core_ats.parse_greenhouse_payload({"jobs": raw}, "Nuance Labs")
    candidates = core_search.board_openings("nuancelabs", rows)
    assert len(candidates) == len(titles)
    assert not core_search.board_openings("monzo", rows)
    assert not core_search.board_openings("tavi", rows)
    tagged = employer_windows(pd.DataFrame(candidates), 72, filter_api_jobs)
    selected = apply_pipeline_filters(tagged, preserve_postings=True, experience_level="entry")
    assert selected.title.tolist() == titles[:2]
    assert selected.still_hiring.all()


def test_lever_remote_needs_a_global_label_and_no_secondary_restrictions():
    job = dict(text="Software Developer", descriptionPlain=BODY, workplaceType="remote",
               categories={"location": "Anywhere", "allLocations": ["Anywhere"]},
               hostedUrl="https://jobs.lever.co/vrchat/abc")
    jobs = [job, dict(job, categories={"location": "Anywhere", "allLocations": ["Anywhere", "Canada"]}),
            dict(job, categories={"location": "Anywhere", "allLocations": [{"name": "Canada"}]}),
            dict(job, workplaceType="hybrid"), dict(job, categories={"location": "Remote"}),
            dict(job, hostedUrl="https://jobs.lever.co/vrchat-other/xyz")]
    for i, item in enumerate(jobs):
        item["hostedUrl"] += str(i)
    rows = core_ats.parse_lever_payload(jobs, "VRChat")
    assert rows[1]["secondary_locations"] == ["Canada"]
    result = core_search.board_openings("vrchat", rows)
    assert len(result) == 1 and result[0]["job_url"].endswith("abc0")
    assert classify_posting_location(result[0])[2] == "remote"


def test_internship_benefits_and_residency_are_checked_separately():
    row = {"location": "Tokyo", "title": "Software Engineer (Internship)"}
    support = "International students: Air tickets, visa support, and temporary housing will be provided."
    experience = "Work experience (excluding internships, research and/or teaching assistant roles)."
    for extra in (support, "COMP AND BENEFITS\n - Housing\n - Visa sponsorship for eligible candidates",
                  "Internship Benefits:\n\n - Paid leave\n\n - Visa Sponsorship",
                  "Visa sponsorship & relocation support available.", "Japan Relocation Support\nVisa sponsorship",
                  "Based in our New York office (we provide the VISA)", "We sponsor visas for the right candidates."):
        assert classify_posting_location(row, experience + "\n" + extra)[0] == "international"
    for extra in ("We are not able to provide visa sponsorship.", "Applicants must reside in Japan.",
                  "US citizenship required.", "Open worldwide excluding Palestine."):
        assert classify_posting_location(row, support + " " + extra)[0] != "international"
    for uncertain in ("Internship benefits:\n - Visa sponsorship only for other jobs",
                      "Visa sponsorship & relocation support available only to current employees.",
                      "Questions\n - Visa sponsorship for eligible candidates",
                      "We sponsor visas for full-time positions.", "Visa sponsorship: If exceptional, we will sponsor."):
        assert classify_posting_location(row, uncertain)[0] != "international"


def test_html_boards_read_only_exact_worldwide_role_details_without_guessing_dates():
    index = "https://www.guanta.ai/en/careers/"
    link = index + "developer/"
    board = f"""<link rel="canonical" href="{index}"><main><section class="openings">
      <a href="/en/careers/developer/"><h3>Junior Software Engineer</h3> Worldwide</a>
      <a href="https://wrong.example/en/careers/developer/"><h3>Software Engineer</h3> Worldwide</a>
      <a href="/en/careers/other/"><h3>Software Engineer</h3> US and EU</a></section></main>"""
    detail = f"""<link rel="canonical" href="{link}"><main><h1>Junior Software Engineer</h1>
      <div class="metadata"><span class="fact">Worldwide</span></div>
      <section class="description"><article><h2>Requirements</h2>{BODY} Remote work.</article></section>
      <form id="careers-form">Private form</form></main>"""
    spec = (careers.fetch_careers_jobs, "guanta", "Guanta")
    for html, status in [(detail, "ok"), (detail.replace("Remote work", "Office"), "filtered"),
                         (detail.replace("Worldwide", "Canada"), "filtered"),
                         (detail.replace("careers-form", "general"), "unsupported"),
                         (detail.replace("Junior Software", "Senior Software"), "unsupported"),
                         (detail.replace("www.guanta.ai", "wrong.example"), "unsupported")]:
        with patch("requests.get", side_effect=[response(board), response(html)]) as get:
            record = employer_inventory.observe(spec, {}, "test", NOW)
        assert record["p_status"] == status
        assert [req.args[0] for req in get.call_args_list] == [index, link]
        assert all(not req.kwargs["allow_redirects"] for req in get.call_args_list)
        if status == "ok":
            row, = record["p_rows"]
            assert not row["date_posted"] and row["hiring_scope"] == "Worldwide"
            assert "Private form" not in row["description"] and BODY in row["description"]
        else:
            assert not record["p_rows"]
    with patch("requests.get", side_effect=[response(board), response("", 429)]) as get:
        result = employer_inventory.observe(spec, {}, "test", NOW)
    assert get.call_count == 2 and result["p_status"] == "limited" and result["p_retry"]


def test_contract_and_internship_pages_cannot_borrow_an_application():
    from bs4 import BeautifulSoup

    def parse(token, path, body):
        page = BeautifulSoup(f"<main><h1>Software Developer Intern</h1><h2>Role</h2>{body}</main>", "html.parser")
        return careers._detail(token, path, "Software Developer Intern", page.main)

    nex = (f"<dt>Location</dt><dd>Fully remote — worldwide</dd><h2>Requirements</h2>{BODY}"
           '<section id="apply"><form>private</form></section>')
    url = "https://www.nexorlio.com/careers/developer"
    row = parse("nexorlio", url, nex)
    assert row["job_type"] == "internship" and "private" not in row["description"]
    assert not parse("nexorlio", url, nex.replace("worldwide", "USA"))
    sol = (f"<article><h2>Responsibilities</h2>{BODY}</article><li>Remote</li>"
           '<dt>Eligibility</dt><dd>Open worldwide</dd><a href="/careers/developer/apply/">Apply</a>')
    url = "https://solentradigital.com/careers/developer/"
    assert parse("solentradigital", url, sol)["is_remote"]
    try:
        parse("solentradigital", url, sol.replace("developer", "wrong"))
    except ValueError:
        pass
    else:
        raise AssertionError("Mismatched application accepted")


def test_vita_directory_is_not_a_listing_and_dormant_domains_are_not_boards():
    company = "AIPilot Software, Inc."
    board = BOARDS[company]
    assert not set(WATCH).intersection(BOARDS)
    for markup, state in [("<main>شبكة فيتا الطبية</main>", "unsupported"),
                          ("<h2>No Open Positions</h2>", "empty")]:
        health = {}
        with patch("requests.get", return_value=response(markup)):
            assert not local.monitor(board, company, health)
        assert health["status"] == state
    url = board + "/developer-100"
    posting = {"@type": "JobPosting", "title": "Software Developer", "url": url,
               "description": BODY, "datePosted": NOW.isoformat(), "hiringOrganization": {"name": "AiPilot LLC"}}
    html = '<script type="application/ld+json">' + json.dumps(posting) + '</script>'
    assert local._indexed_role(html, url, company)
    assert not local._indexed_role(html.replace("AiPilot LLC", "Other"), url, company)
    assert not local._indexed_role(html.replace("www.vita.ps", "example.com"),
                                   url.replace("www.vita.ps", "example.com"), company)


def test_coverage_counts_early_career_evidence_without_relabeling_unknown_dates():
    rows = [dict(title=title, location="London", description=BODY + " We sponsor visas.",
                 description_completeness="full", date_posted="") for title in
            ("Member of Technical Staff (New Grad)", "Software Engineer, New Graduates",
             "Senior Software Engineer", "Software Engineer Internship")]
    with patch.object(international_coverage, "observe", return_value={"p_rows": rows, "p_status": "ok"}):
        report = international_coverage.report(["nuancelabs"], live=True)["nuancelabs"]
    assert report["early_career_by_location"] == {"international": 3}
    assert report["age"] == {"unknown": 4, "older": 0, "fresh": 0}
    assert report["location_evidence"] == {"international": 4}


def test_sponsorship_for_japan_does_not_apply_to_an_unrelated_office():
    body = "For international candidates, Example's Japan office provides visa sponsorship to ensure a smooth transition to Japan."
    assert classify_posting_location({"location": "Tokyo, Japan"}, body)[0] == "international"
    assert classify_posting_location({"location": "Taipei"}, body)[0] != "international"
    assert classify_posting_location({"location": "Tokyo, Japan"}, body + " No sponsorship.")[0] != "international"
