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


def test_truncated_tracking_label_does_not_hide_complete_contract():
    thread = dict(author="whoishiring", title="Ask HN: Who is hiring? (December 2026)", objectID="22")
    start = f"Example | Agentic QA Engineer | Remote (worldwide) | Contract, hourly, 10-20 h/week<p>{BODY}"
    endings = ['<a href="https://example.org/jobs/?utm_source=hn">https://example.org/jobs/?ut...</a>',
               " The applicant must...", '<a href="https://other.org/">https://example.org/jobs/...</a>']
    story = dict(thread, children=[dict(id=i, type="comment", created_at=NOW.isoformat(),
                                        text=start + "<p>" + end) for i, end in enumerate(endings)])
    with patch.object(feeds, "_get", side_effect=[
        Mock(**{"json.return_value": {"hits": [thread]}}), Mock(**{"json.return_value": story}),
    ]):
        job, = feeds.fetch_hn_jobs().to_dict("records")
    assert job["job_type"] == "contract" and job["location"] == "Remote (worldwide)"
    assert job["description"].endswith("https://example.org/jobs/")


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


def test_remote_first_jobs_handles_category_outages_duplicates_and_scope():
    from pipeline.core_match import posting_eligibility
    from pipeline.core_notify import format_match_digest
    from multi_user_runner import _ApiCache

    link = "https://remotefirstjobs.com/companies/example/jobs/embedded-123"
    job = dict(title="Firmware Engineer", company_name="Example", url=link,
               locations=["United States"], published_at=NOW.replace(tzinfo=None).isoformat(),
               description=BODY, seniority="senior")

    def get(url, **params):
        if params.get("category") == "devops":
            raise feeds.requests.Timeout()
        return Mock(**{"json.return_value": {"jobs": [
            job, None, dict(job, url="https://remotefirstjobs.com.evil/jobs/other"),
            dict(job, url=link+"1", published_at="yesterday"),
            dict(job, url=link+"2", locations="Worldwide"),
            dict(job, url=link+"3", locations=[], title="Android Developer Intern", seniority="intern"),
        ]}})

    cache = _ApiCache()
    with patch.object(feeds, "_get", side_effect=get) as http:
        raw = cache.get("Remote First Jobs", feeds.fetch_remote_first_jobs)
        assert cache.get("Remote First Jobs", feeds.fetch_remote_first_jobs) is raw
        assert http.call_count == len(feeds._CATEGORIES) + len(feeds._SPECIALTIES)
    assert list(raw.job_url) == [link, link+"3"]
    assert posting_eligibility(raw.iloc[0], BODY)[0] == "excluded"
    assert raw.iloc[1].job_type == "internship" and not raw.iloc[1].hiring_scope
    assert posting_eligibility(raw.iloc[1], BODY)[0] == "unknown"
    html, plain, _ = format_match_digest([], [raw.iloc[1].to_dict()])
    for content in (html, plain):
        assert "Remote First Jobs" in content and link+"3" in content


def test_remote_first_jobs_keeps_specialists_and_levels_without_relaxing_profile_filters():
    from pipeline.core_filter import apply_pipeline_filters
    titles = ["Android Developer Intern", "Computer Vision Engineer", "Senior Firmware Engineer",
              "QA Engineer", "Senior Security Engineer", "Game Developer", "Data Scientist"]
    jobs = [dict(title=t, company_name="Example", description=BODY, locations=["France"],
                 published_at=NOW.isoformat(), url=f"https://remotefirstjobs.com/jobs/test-{i}")
            for i, t in enumerate(titles)]
    with patch.object(feeds, "_get", return_value=Mock(**{"json.return_value": {"jobs": jobs}})):
        raw = feeds.fetch_remote_first_jobs()
    recent = filter_api_jobs(raw, 72)
    assert set(recent.title) == set(titles)
    entry = apply_pipeline_filters(recent.copy(), experience_level="entry", preserve_postings=True)
    senior = apply_pipeline_filters(recent.copy(), experience_level="senior", preserve_postings=True)
    assert "Senior Firmware Engineer" not in set(entry.title)
    assert set(senior.title) == set(titles)


def test_specialist_boards_require_exact_requisitions_and_obey_each_profile_window():
    from pipeline.core_search import board_openings, employer_boards, SPECIALIST_BOARDS
    from pipeline.retrieval import employer_windows
    from pandas import DataFrame

    registered = {key for _, key, _ in employer_boards()}
    assert set(SPECIALIST_BOARDS) <= registered
    role = dict(title="Junior Firmware Engineer", location="London", company="Example",
                description=BODY, description_completeness="full",
                date_posted=(NOW - timedelta(hours=48)).isoformat())
    base = "https://job-boards.greenhouse.io/graphcore/jobs/123"
    rows = board_openings("graphcore", [
        dict(role, job_url=base), dict(role, job_url=base+"?gh_jid=456"),
        dict(role, job_url=base.replace("graphcore", "unrelated")),
        dict(role, job_url=base+"1", date_posted="bad")])
    game = "https://job-boards.eu.greenhouse.io/tripledotstudios/jobs/12"
    rows.extend(board_openings("tripledotstudios", [
        dict(role, title="Unity Game Developer", job_url=game, date_posted=NOW.isoformat())]))
    rows.append(dict(role, source="ats_canonical", job_url="https://example.org/jobs/1"))
    raw = DataFrame(rows)
    short = employer_windows(raw, 24, filter_api_jobs)
    long = employer_windows(raw, 72, filter_api_jobs)
    assert list(short.job_url) == [game, "https://example.org/jobs/1"]
    assert list(short.still_hiring) == [False, True]
    assert list(long.job_url) == [base, game, "https://example.org/jobs/1"]
    assert "still_hiring" not in raw and "hiring_scope" not in raw
