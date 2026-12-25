"""Exercise local collection against frozen board and geocoder responses."""
import json
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd
from pipeline import core_jobsps as board, core_local_sources as local


def test_jobsps_arabic_links_are_canonical_and_host_scoped():
    slug = "مطور-برمجيات-88"
    html = f"""
        <a href='/en/jobs/{slug}?ref=home'>role</a>
        <a href="https://www.jobs.ps/en/jobs/another-slug-88">duplicate</a>
        <a href="https://wrong.example/en/jobs/dev-97">wrong</a>
        <a href="/en/jobs/latest">index</a>
        <a href="/en/jobs/a%2Fb-89">path</a>
    """
    assert board.extract_detail_urls(html) == [board.BASE + "/en/jobs/" + slug]


def test_jobsps_it_and_recent_board_share_one_detail_budget():
    requested = []

    def fetch(url, **kwargs):
        requested.append(url)
        if url.endswith("/it-jobs"):
            html = "<a href='/en/jobs/junior-software-developer-1'>a</a>"
        elif url.endswith("/latest"):
            html = ("<a href='/en/jobs/accountant-3'>accountant</a>"
                    "<a href='/en/jobs/same-1'>dup</a>"
                    "<a href='/en/jobs/data-engineer-2'>Data Engineer</a>"
                    "<a href='/en/jobs/backend-engineer-4'>Backend Engineer</a>")
        else:
            data = {"@type": "JobPosting", "title": "Developer"}
            html = f'<script type="application/ld+json">{json.dumps(data)}</script>'
        return SimpleNamespace(status_code=200, text=html)

    with patch.object(board.requests, "get", side_effect=fetch):
        jobs = board.fetch_jobsps_jobs(max_jobs=2)
    assert [j["job_url"].split("-")[-1] for j in jobs] == ["1", "2"]
    assert len(requested) == 4


def test_jobsps_stops_at_access_denial():
    with patch.object(board.requests, "get", return_value=SimpleNamespace(status_code=403)) as get:
        assert not board.fetch_jobsps_jobs()
    assert get.call_count == 1


def test_jobsps_remote_category_is_not_local_eligibility_evidence():
    data = {"@type": "JobPosting", "title": "Data Engineer", "jobLocation": [{
        "address": {"addressLocality": "Remote Jobs", "addressCountry": "Palestine"},
    }]}
    html = f'<script type="application/ld+json">{json.dumps(data)}</script>'
    job = board.parse_jobposting_ld(html, board.BASE + "/en/jobs/data-engineer-1", 7)
    assert job["location"] == "Remote"
    assert job["location_is_inferred"]


def test_regional_jobspy_outage_does_not_discard_other_results():
    def search(**kwargs):
        if kwargs["location"] == "Ramallah":
            raise TimeoutError()
        return pd.DataFrame([dict(location="Gaza Strip", job_url="https://www.linkedin.com/jobs/view/1")])
    assert len(local._regional_linkedin_jobs(search, 7)) == 1


def test_linkedin_region_search_requires_real_local_evidence_and_deduplicates():
    queries = set()

    def search(**kwargs):
        queries.add((kwargs["location"], kwargs["search_term"]))
        return pd.DataFrame([
            dict(title="Software Engineer", company="Example", location=loc,
                 job_url=f"https://www.linkedin.com/jobs/view/{idx}")
            for idx, loc in enumerate(["Des Moines, IA", "Palestine, TX", "", "Ramallah, West Bank",
                                       "Rawabi, West Bank", "Gaza Strip", "Bethlehem, PA"])
        ])
    rows = local._regional_linkedin_jobs(search, 7)
    assert {("Nablus", "software"), ("Ramallah", "internship"), ("Ramallah", "machine learning")} <= queries
    assert [r["location"] for r in rows] == ["Ramallah, West Bank", "Rawabi, West Bank", "Gaza Strip"]
