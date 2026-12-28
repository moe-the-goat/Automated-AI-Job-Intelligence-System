from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
import json
from unittest.mock import patch

import pandas as pd

from multi_user_runner import _ApiCache, _prepare_candidates, _scrape_for_user
from pipeline import employer_discovery as discovery
from pipeline.core_match import classify_posting_location
from pipeline.employer_inventory import prefer_requisitions
from QA.regression.test_board_watch import NOW, URL, BODY


def test_only_top_level_public_board_links_and_no_submitted_requests():
    assert discovery.board_link(URL + "/application", listing=True) == ("ashby", "acme")
    assert discovery.board_link("https://job-boards.eu.greenhouse.io/team/jobs/9") == ("greenhouse", "team")
    post = dict(id=9, parent_id=42, type="comment",
                text=f'<a href="{URL}?utm_source=example">All jobs</a>')
    story = dict(id=42, children=[post, post, dict(post, dead=True),
                 dict(post, parent_id=4, text='<a href="https://jobs.lever.co/reply">x</a>'),
                 dict(post, deleted=True, text='<a href="https://jobs.ashbyhq.com/deleted">x</a>')])
    assert discovery.hiring_boards(story) == (("ashby", "acme"),)
    assert discovery.board_link("https://job-boards.greenhouse.io/team/jobs/12") == ("greenhouse", "team")
    assert discovery.board_link("https://jobs.lever.co/team") == ("lever", "team")
    for url in (URL.replace("com/", "com.example/"), URL.replace("acme", ".."), URL.replace("acme", "x%2fy"),
                URL.replace("https:", "http:"), URL.replace("com/", "com@other/"), URL + "/extra",
                "https://127.0.0.1/admin"):
        assert not discovery.board_link(url)


def test_directory_requires_exact_detail_and_unambiguous_apply_link():
    url = "https://www.realworkfromanywhere.com/jobs/backend-example"
    row = dict(title="Backend Engineer", job_url=url, source="realworkfromanywhere", company="Example")
    frame = pd.DataFrame([row, dict(row, company="Other", job_url="https://example.net")])
    html = f'<link rel="canonical" href="{url}"><h1>Backend Engineer</h1><a href="{URL}">Apply</a>'
    for markup, expected in [(html, [("ashby", "acme")]), (html.replace("Backend", "Other"), []),
                             (html + '<a href="https://example.net">Apply</a>', [])]:
        with patch.object(discovery, "_read_public", return_value=(markup, url)) as read:
            assert discovery._directory_boards(frame, 1, None, float("inf")) == expected
            read.assert_called_once_with(url)


def _frame(*seeds):
    frame = pd.DataFrame()
    frame.attrs["public_boards"] = seeds
    return frame


def test_employer_owns_dates_urls_and_scope_and_is_fetched_once():
    cache = _ApiCache()
    opening = dict(title="Junior Backend Engineer", jobUrl=URL, publishedAt=NOW.isoformat(),
                   descriptionPlain=BODY, location="Global (Remote)", isRemote=True)
    rows = [opening, dict(opening, jobUrl=URL[:-1]+"d", isListed=False),
            dict(opening, jobUrl=URL.replace("acme", "other"))]
    for n, delta in enumerate([73, -1]):
        rows.append(dict(opening, jobUrl=URL[:-1]+str(n),
                         publishedAt=(NOW-timedelta(hours=delta)).isoformat()))
    frame = _frame(("ashby", "acme"), ("ashby", "supabase"))
    with patch("pipeline.board_watch.requests.get") as read:
        response = read.return_value.__enter__.return_value
        response.status_code = 200
        response.iter_content.return_value = [json.dumps(dict(jobs=rows)).encode()]
        found = discovery.discover(frame, pd.DataFrame(), cache, now=NOW)
        discovery.discover(frame, pd.DataFrame(), cache, now=NOW)
        assert read.call_count == 1 and not read.call_args.kwargs["allow_redirects"]
        assert read.call_args.args[0].startswith("https://api.ashbyhq.com/posting-api/job-board/acme?")
    assert list(found.job_url) == [URL]
    for country in ("Palestine", "India", "Canada"):
        user = dict(home_country=country, paths=["backend"], search_queries=[dict(is_remote=True)])
        assert len(_prepare_candidates(found, user, "entry")) == 1
        assert _prepare_candidates(found, user, "entry", {"acme"}).empty
        assert _prepare_candidates(found, dict(user, paths=["mobile"]), "entry").empty


def test_location_list_beats_global_and_openings_require_unconditional_scope():
    row = dict(title="Junior Backend Engineer", job_url=URL, description=BODY, is_remote=True, location="Global")
    def allowed(r, country="Palestine", body=BODY):
        return classify_posting_location(discovery._opening(r), body, country)[0] == "eligible"
    assert allowed(row)
    assert not allowed(dict(row, location="Remote"))
    assert not allowed(dict(row, location="EMEA"))
    assert not allowed(row, body=BODY + " We hire almost anywhere in the world.")
    assert not allowed(row, body=BODY + " We cannot hire in Palestine.")
    limited = dict(row, secondary_locations=["Canada (Remote)", "United Kingdom"])
    assert not allowed(limited, body=BODY + " Remote worldwide.")
    assert allowed(limited, "Canada")
    assert allowed(dict(row, secondary_locations=["Palestinian Territories", "India"]))
    assert discovery._opening(dict(row, secondary_locations=["EMEA"])) is None


def test_foreign_limits_beat_worldwide_labels_before_and_after_normalization():
    row = dict(source="ats_discovery_public", location="Home based - Worldwide",
               is_remote=True, secondary_locations=["Germany"])
    for item in [row, discovery._opening(row), dict(row, hiring_scope="Worldwide")]:
        assert classify_posting_location(item, BODY, "Palestine")[0] != "eligible"
        assert classify_posting_location(item, BODY, "Germany")[0] == "eligible"
    remote = dict(location="Remote", hiring_scope="Worldwide")
    for home in ("Canada", "Germany", "Palestine"):
        assert classify_posting_location(remote, "US residents only.", home)[0] == "excluded"
    assert classify_posting_location(remote, "US residents only.", "United States")[0] == "eligible"


def test_deferred_board_retains_location_evidence_and_rechecks_company_blocks():
    from unittest.mock import Mock
    from pipeline import review_work
    tracker = Mock()
    tracker.is_seen.return_value = tracker.is_repost.return_value = False
    row = dict(title="Junior Backend Engineer", company="Sample-Co LLC", location="Remote",
               secondary_locations=["Canada"], source="followed_board", job_url=URL,
               description="Work from anywhere in the world.", cv_text="private")
    saved = review_work.records(pd.DataFrame([row]))
    assert "cv_text" not in saved[0]
    assert saved[0]["secondary_locations"] == ["Canada"]
    state = dict(primary=saved, reserve=saved)
    for frame in review_work.restore(state, tracker, set())[:2]:
        assert classify_posting_location(frame.iloc[0])[0] != "eligible"
    for frame in review_work.restore(state, tracker, {"sample co"})[:2]:
        assert frame.empty


def test_followed_local_roles_need_one_compatible_search():
    row = dict(title="Junior Backend Engineer", company="Sample", location="Canada",
               source="followed_board", job_url=URL, description=BODY, job_type="fulltime",
               description_completeness="full", is_remote=False)
    queries = [dict(is_remote=True, job_type="fulltime"), dict(is_remote=False, job_type="internship")]
    user = dict(home_country="Canada", search_queries=queries)
    frame = pd.DataFrame([row])
    assert _prepare_candidates(frame, user, "entry").empty
    queries[0]["is_remote"] = False
    assert len(_prepare_candidates(frame, user, "entry")) == 1
    assert _prepare_candidates(frame, dict(user, needs_visa_sponsorship=True), "entry").empty


def test_worldwide_secops_requires_dated_first_party_evidence():
    from pipeline.board_watch import technical_listings
    from pipeline.core_ats import parse_ashby_payload
    payload = dict(title="Senior SecOps Engineer", jobUrl=URL.replace("acme", "Acme"),
                   location="Worldwide", publishedAt=NOW.isoformat(),
                   descriptionPlain=BODY + "\n- Contribute from anywhere in the world.")

    def posting(**changes):
        rows = parse_ashby_payload({"jobs": [dict(payload, **changes)]}, "Acme")
        role, = technical_listings("ashby", "acme", rows)
        return discovery._opening(role)

    assert classify_posting_location(posting())[0] == "eligible"
    assert posting(workplaceType="Hybrid") is None
    assert classify_posting_location(posting(descriptionPlain=BODY))[0] != "eligible"


def test_rotation_bounds_isolates_failure_and_respects_host_cooldown():
    seeds = [("ashby", f"sample{i}") for i in range(17)]
    assert set().union(*(set(discovery._rotate(seeds, tick, 6)) for tick in range(3))) == set(seeds)
    assert set().union(*(set(discovery._rotate(seeds[:12], tick, 6)) for tick in (3, 7))) == set(seeds[:12])
    with patch("pipeline.board_watch.requests.get") as read:
        response = read.return_value.__enter__.return_value
        response.status_code = 429
        response.headers = {"Retry-After": "180"}
        assert discovery.discover(_frame(*seeds), pd.DataFrame(), _ApiCache(), now=NOW).empty
        assert read.call_count == 1
    with patch.object(discovery.watch, "_read", side_effect=ValueError) as read:
        assert discovery.discover(_frame(*seeds), pd.DataFrame(), _ApiCache(), now=NOW).empty
        assert read.call_count == 6


def test_reposted_copy_keeps_original_date_only_for_unique_matching_opening():
    body = (BODY + " ") * 8
    role = dict(company="Acme", title="Backend Engineer", source="ats_acme", job_url=URL,
                location="Remote, Global", is_remote=True, description=body + " https://example.org/docs",
                description_completeness="full", date_posted="2025-12-01")
    lead = dict(role, source="remote_first_jobs", location="Remote", description=body,
                job_url="https://remotefirstjobs.com/jobs/backend-1", date_posted="2026-12-26")
    def kept(*rows):
        return prefer_requisitions(pd.DataFrame(rows)).date_posted.tolist()
    assert kept(role, lead) == ["2025-12-01"]
    assert len(kept(role, dict(lead, description=body+"Canada only."))) == 2
    assert len(kept(role, dict(lead, company="Other"))) == 2
    assert len(kept(role, dict(role, job_url=URL[:-1]+"1"), lead)) == 3


def test_worker_fetches_once_and_applies_each_users_own_window():
    class Cache(_ApiCache):
        def get(self, name, fetch_fn):
            if name == "HN Hiring":
                return _frame(("ashby", "acme"))
            if name == "Discovered employers":
                return super().get(name, fetch_fn)
            return pd.DataFrame()

    cache = Cache()
    role = dict(title="Junior Backend Engineer", company="acme", location="Remote, Global",
                is_remote=True, job_url=URL, description=BODY, description_completeness="full",
                date_posted=(datetime.now(timezone.utc) - timedelta(hours=36)).isoformat())
    with patch.dict("sys.modules", jobspy=SimpleNamespace(scrape_jobs=None)), \
            patch.dict("os.environ", GEMINI_API_KEY=""), \
            patch.object(discovery.watch, "_read", return_value=[role]) as read:
        assert _scrape_for_user({"api_hours_old":24}, cache).empty
        jobs = _scrape_for_user({"api_hours_old":48}, cache)
        assert list(jobs.job_url) == [URL] and read.call_count == 1
        assert not jobs.iloc[0].still_hiring
        assert _scrape_for_user({"api_hours_old":12}, cache).empty
