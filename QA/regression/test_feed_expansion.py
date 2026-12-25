"""Discovery is separate from verification and application eligibility."""
from types import SimpleNamespace
from unittest.mock import patch

from pipeline import core_ats, core_jobsps as board, core_search


def _rss(*urls):
    items = "".join(f"<item><link>{url}</link></item>" for url in urls)
    return f"<rss><channel>{items}</channel></rss>"


def test_jobsps_rss_checks_host_and_decodes_arabic():
    xml = _rss("https://jobs.ps/en/jobs/مطور-برمجيات-21", "/en/jobs/copy-21",
               "https://other.example/en/jobs/dev-32", "/en/jobs/a%2Fb-85")
    assert board.extract_feed_urls(xml) == [board.BASE + "/en/jobs/مطور-برمجيات-21"]
    assert not board.extract_feed_urls("<rss>")
    assert not board.extract_feed_urls("<!DOCTYPE rss>" + xml)


def test_jobsps_rss_checks_detail_not_snippet_and_deduplicates():
    detail_urls = []

    def get(url, **kw):
        assert not kw["allow_redirects"]
        if url in board.RSS_FEEDS:
            body = _rss("/en/jobs/backend-developer-5", "/en/jobs/sales-8", "/en/jobs/data-engineer-9")
        elif url in (board.LISTINGS_URL, board.LATEST_URL):
            body = "<a href='/en/jobs/backend-engineer-5'>Same listing</a>"
        else:
            detail_urls.append(url)
            date = ', "datePosted": "2015-01-01"' if url.endswith("-9") else ""
            body = '<script type="application/ld+json">{"@type":"JobPosting","title":"Developer"' + date + '}</script>'
        return SimpleNamespace(status_code=200, text=body)

    with patch.object(board.requests, "get", side_effect=get):
        rows = board.fetch_jobsps_jobs(lookback_days=3, include_rss=True)
    assert len(rows) == 1 and rows[0]["job_url"].endswith("backend-developer-5")
    assert len(detail_urls) == 2


def test_jobsps_rss_denial_stops_the_board():
    with patch.object(board.requests, "get", return_value=SimpleNamespace(status_code=429)) as get:
        assert not board.fetch_jobsps_jobs(include_rss=True)
        assert get.call_count == 1


def test_ashby_remote_and_regional_discovery_preserves_limits():
    def ashby(token, name):
        if token not in {"ElevenLabs", "cohere"}:
            return []
        job = dict(location="Remote" if token == "ElevenLabs" else "Middle East",
                   title="Backend Engineer", isRemote=True, workplaceType="Remote",
                   secondaryLocations=[{"location": "Dubai"}],
                   jobUrl=f"https://jobs.ashbyhq.com/{token}/1234")
        return core_ats.parse_ashby_payload({"jobs": [
            job, dict(job, location="United States"), dict(job, workplaceType="Hybrid"),
            dict(job, title="Join our talent network"), dict(job, isListed=False),
        ]}, name)

    with patch("pipeline.international_careers.fetch_careers_jobs", return_value=[]), \
            patch.object(core_ats, "fetch_greenhouse_jobs", return_value=[]), \
            patch.object(core_ats, "fetch_lever_jobs", return_value=[]), \
            patch.object(core_ats, "fetch_ashby_jobs", side_effect=ashby):
        rows = core_search.fetch_international_employer_jobs().to_dict("records")
    assert [row["source"] for row in rows] == ["ats_elevenlabs", "ats_cohere"]
    assert [row["location"] for row in rows] == ["Remote", "Middle East"]
    assert all(row["secondary_locations"] == ["Dubai"] for row in rows)
    assert all(row.get("hiring_scope") != "Worldwide" for row in rows)
