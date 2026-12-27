from datetime import datetime, timedelta, timezone
from email.utils import format_datetime
from unittest.mock import Mock, patch

from pipeline import public_feeds as feeds
from pipeline.core_filter import filter_api_jobs
from pipeline.core_match import posting_key


BODY = "Build and test production APIs with our engineering team using Python and PostgreSQL for distributed services."
NOW = datetime.now(timezone.utc) - timedelta(minutes=1)


def test_hiring_thread_uses_original_comment_dates_and_not_replies():
    thread = dict(author="whoishiring", title="Ask HN: Who is hiring? (December 2026)", objectID="22")
    def post(i, title, ago=0):
        return dict(id=i, type="comment", created_at=(NOW - timedelta(days=ago)).isoformat(),
                    text=f"Example | {title} | Remote (Canada) | Full-time<p>{BODY}")
    story = dict(thread, children=[
        dict(post(1, "Junior Android Engineer"), children=[post(2, "Data Scientist")]),
        post(3, "Senior Firmware Engineer", 5), post(4, "Multiple engineers"),
        dict(post(5, "Backend Developer"), deleted=True), post(6, "AI Engineer | ML Engineer"),
        dict(post(7, "Platform Engineer"), created_at="bad"),
    ])
    with patch.object(feeds, "_get", side_effect=[
        Mock(**{"json.return_value": {"hits": [dict(thread, title="Who wants to be hired?"), thread]}}),
        Mock(**{"json.return_value": story}),
    ]):
        jobs = feeds.fetch_hn_jobs()
    assert list(jobs.title) == ["Junior Android Engineer", "Senior Firmware Engineer"]
    assert jobs.job_url.map(posting_key).nunique() == 2
    assert list(filter_api_jobs(jobs, 72).location) == ["Remote (Canada)"]
    assert set(jobs.job_type) == {"fulltime"}


def test_rss_preserves_scope_and_rejects_foreign_or_undated_links():
    url = "https://www.realworkfromanywhere.com/jobs/systems-engineer-test-1"
    entry = dict(title="Systems Engineer at Test", author="Test", link=url,
                 summary=BODY + " US residents only.", published=format_datetime(NOW))
    with patch.object(feeds, "_get"), patch.object(feeds.feedparser, "parse", return_value=Mock(
        entries=[entry, entry, dict(entry, link=url+"2", published=""),
                 dict(entry, link=url.replace(".com/", ".com.example.org/"))])):
        jobs = feeds.fetch_anywhere_jobs()
    assert list(jobs.title) == ["Systems Engineer"]
    assert jobs.iloc[0].location == "Remote" and "US residents" in jobs.iloc[0].description
    assert "hiring_scope" not in jobs


def test_python_rss_matches_index_by_url_and_preserves_commas():
    page = f"""<ol class="list-recent-jobs"><li><span class="listing-company-name">
        <a href="/jobs/15/">Engineer, Computer Vision</a><br/>Examples, Inc.</span>
        <span class="listing-posted"><time datetime="{NOW.isoformat()}"></time></span>
        <span class="listing-location">Berlin</span></li></ol>"""
    with patch.object(feeds, "_get", return_value=Mock(content=page)), patch.object(
        feeds.feedparser, "parse", return_value=Mock(entries=[
            dict(link="https://www.python.org/jobs/14/", summary="Different role"),
            dict(link="https://www.python.org/jobs/15/", summary=BODY)])):
        jobs = feeds.fetch_python_jobs()
    assert list(jobs.company) == ["Examples, Inc."]
    assert jobs.iloc[0].title == "Engineer, Computer Vision" and jobs.iloc[0].description == BODY
