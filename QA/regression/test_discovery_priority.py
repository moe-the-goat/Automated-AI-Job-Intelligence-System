"""Prioritize early career leads without converting discovery into eligibility."""
from types import SimpleNamespace
from unittest.mock import patch

from pipeline import core_jobsps as board, core_search


def test_jobsps_bilingual_tech_internships_get_limited_detail_slots():
    fetched = []

    def get(url, **kwargs):
        if url == board.LATEST_URL:
            slugs = ["senior-backend-developer-5", "sales-intern-6", "تدريب-الذكاء-الاصطناعي-7",
                     "junior-software-developer-8"]
            body = "".join(f'<a href="/en/jobs/{slug}">Listing</a>' for slug in slugs)
        elif url == board.LISTINGS_URL:
            body = ""
        else:
            fetched.append(url)
            body = ""
        return SimpleNamespace(status_code=200, text=body)

    with patch.object(board.requests, "get", side_effect=get):
        assert not board.fetch_jobsps_jobs(max_jobs=2)
    assert [url.rsplit("-", 1)[1] for url in fetched] == ["7", "8"]


def _fetch(first, extra, limit):
    def page(url):
        jobs = first if "q=engineer&seniority=" in url else extra if "q=junior" in url else []
        return core_search.parse_himalayas_payload({"jobs": jobs})

    with patch.object(core_search, "_himalayas_page", side_effect=page):
        return core_search.fetch_himalayas_jobs(limit).to_dict("records")


def test_late_junior_page_can_contribute_even_at_capacity():
    roles = [
        dict(title="Junior Python Developer", companyName="Example",
             applicationLink=f"https://example.org/jobs/{i}", locationRestrictions=scope)
        for i, scope in enumerate([["Germany"], [], ["Palestine, State of"]])
    ]
    rows = _fetch(roles[:1], roles[1:], 2)
    assert [r["hiring_scope"] for r in rows] == ["Palestine", ""]


def test_full_listing_replaces_duplicate_excerpt_only_for_identical_scope_and_date():
    snippet = dict(title="Junior Python Developer", applicationLink="https://example.org/jobs/1",
                   companyName="Example", excerpt="Developer opening", pubDate=1000)
    body = "Build Python services for analytics and write automated tests and deploy data processing jobs."
    full = dict(snippet, description=body)
    for overrides in [{}, {"locationRestrictions": ["Germany"]}, {"pubDate": 2000}]:
        rows = _fetch([snippet], [{**full, **overrides}], 10)
        assert len(rows) == 1
        assert rows[0]["description"] == (snippet["excerpt"] if overrides else body)
