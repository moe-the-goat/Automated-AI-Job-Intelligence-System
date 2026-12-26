"""First-party sources stay independent of private profiles and model calls."""
from datetime import datetime, timezone
from unittest.mock import Mock, patch

import pandas as pd

from pipeline import core_ats, core_local_sources, core_search


def _row(index, title="Software Engineer", offer="We offer visa sponsorship.", **fields):
    return {
        "title": title,
        "location": "London",
        "jobUrl": f"https://jobs.ashbyhq.com/wayve/{index}",
        "descriptionPlain": "Build tested Python APIs and own uptime and deployment across teams. " + offer,
        "publishedAt": "2026-01-01T12:00:00Z",
        **fields,
    }


def _select(jobs):
    return core_search.board_openings("wayve", core_ats.parse_ashby_payload({"jobs": jobs}, "Wayve"))


def test_registry_has_unique_namespaces_and_keeps_employer_identity():
    boards = core_search.employer_boards()
    assert len({token.casefold() for _, token, _ in boards}) == len(boards)
    employers = {token: name for _, token, name in boards}
    assert employers["goaly"] == "Goaly" and employers["wayve"] == "Wayve"
    assert employers["Agave"] == "Agave"


def test_verkada_requires_a_role_specific_offer_and_exact_employer_link():
    from pipeline.core_match import classify_posting_location
    offer = "We do sponsor and take over sponsorship of employment visas for this role"
    row = dict(job_url="https://job-boards.greenhouse.io/verkada/jobs/123",
               title="Backend Software Engineer - University Graduate", location="San Mateo, CA",
               description_completeness="full",
               description="Develop backend services in Python and Go. " + offer + ".")
    jobs = core_search.board_openings("verkada", [row])
    assert len(jobs) == 1 and classify_posting_location(jobs[0])[0] == "international"
    assert not core_search.board_openings("verkada", [dict(row, job_url=row["job_url"].replace("verkada", "other"))])
    for text in (offer + " if approved.", "Do " + offer + "?", offer + ". No visa sponsorship.",
                 offer.replace("do sponsor", "do not sponsor"), offer.replace("this role", "other roles")):
        assert classify_posting_location(row, text)[0] != "international"


def test_snapshot_counts_only_fresh_technical_routes_and_keeps_missing_dates_unknown():
    now = datetime(2026, 1, 4, 12, tzinfo=timezone.utc)
    rows = _select([_row(1), _row(2, publishedAt=""), _row(3, publishedAt="2026-01-01T11:59:00Z"),
                    _row(4, location="Worldwide", isRemote=True), _row(5, publishedAt="2027-01-01T00:00:00Z")])
    assert core_search._board_counts(rows, now) == {
        "fresh": 2, "older": 1, "unknown": 2, "fresh_tech_worldwide": 1, "fresh_tech_international": 1}


def test_calendar_dates_use_the_same_utc_midnight_as_the_search_window():
    now = datetime(2026, 1, 4, tzinfo=timezone.utc)
    rows = [{"date_posted": day} for day in
            ("2026-01-01", "2025-12-31", "2026-01-05", "2026-02-30", "")]
    assert core_search._board_counts(rows, now) == {"fresh": 1, "older": 1, "unknown": 3}


def test_negative_sponsorship_is_not_a_route_but_global_remote_can_stand_alone():
    negative = "We do not offer visa sponsorship."
    rows = _select([
        _row(1, offer=negative),
        _row(2, offer="This role is not eligible for visa sponsorship."),
        _row(3, offer="We are unable to provide visa sponsorship."),
        _row(4, offer=negative, location="Remote, Global", isRemote=True),
        _row(5, offer=negative, location="Remote, Global", isRemote=True, secondaryLocations=["US"]),
    ])
    assert [(r["job_url"], r["hiring_scope"]) for r in rows] == [
        ("https://jobs.ashbyhq.com/wayve/4", "Worldwide")]


def test_multidisciplinary_board_prioritizes_early_career_and_recent_software():
    jobs = [_row(n, "Mechanical Engineer") for n in range(20)]
    jobs += [_row(n) for n in range(20, 35)]
    jobs += [_row(35, "AI Research Scientist Intern"), _row(36, "Applied AI Engineer — Early Career"),
             _row(37, publishedAt="2026-10-04T00:00:00Z")]
    rows = _select(jobs)
    assert len(rows) == 12
    assert [r["job_url"].split("/")[-1] for r in rows[:3]] == ["35", "36", "37"]
    assert all(r["source"] == "ats_wayve" and not r.get("hiring_scope") for r in rows)


def test_workbook_corrections_preserve_new_addresses_and_avoid_duplicate_companies():
    sheet = pd.DataFrame({
        "Company Name": ["AppiaTech", "Kiitos", " Klinico ", "New"],
        "Jobs Website": ["http://www.appiatech.com/jobs/", "https://join-us.kiitos-tech.com/",
                         "https://www.klinico.co/careers", "https://example.com/jobs"],
    })
    with patch.object(core_local_sources, "LOCAL_COMPANY_FILES", [__file__]), \
            patch.object(pd, "read_excel", return_value=sheet):
        frame = core_local_sources.load_local_companies()
    assert list(frame["jobs website"][:4]) == [
        "", "https://www.kiitos.tech/careers", "https://www.klinico.co/careers", "https://example.com/jobs"]
    assert set(frame["company name"][4:]) == set(core_local_sources.ADDITIONS) - {"Klinico"}
    assert len(frame) == 3 + len(core_local_sources.ADDITIONS)


def test_klinico_pairs_exact_posting_and_preserves_waived_requirements_without_forms():
    base = "https://www.klinico.co/careers"
    board = """<a href="/careers/fullstack-intern"><h2>Full-stack intern</h2></a>
        <a href="//example.org/careers/fake"><h2>Wrong</h2></a>"""
    detail = """<link rel="canonical" href="https://klinico.co/careers/fullstack-intern">
        <main><article><h1>Full-stack intern</h1><span>Ramallah or remote</span>
        <section><h2>You probably fit if</h2><p>You write readable JavaScript, know browser APIs,
        and understand how to test UI changes with teammates.</p></section>
        <section><h2>What we do not expect</h2><p>Professional experience.</p></section>
        <section><form>Application fields</form></section></article></main>"""
    for html in [detail, detail.replace("fullstack-intern", "wrong"), detail.replace("intern</h1>", "lead</h1>")]:
        with patch("requests.get", side_effect=[Mock(text=s, status_code=200) for s in (board, html)]) as get:
            jobs = core_ats.get_jobs_for_company("Klinico", base)
        assert get.call_count == 2
        if html != detail:
            assert not jobs
            continue
        job, = jobs
        assert job["job_url"] == base + "/fullstack-intern"
        assert job["job_type"] == "internship" and not job["date_posted"]
        assert "Application fields" not in job["description"]
        assert "What we do not expect\nProfessional experience." in job["description"]
