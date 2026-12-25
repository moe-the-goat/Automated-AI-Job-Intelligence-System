"""Reduced employer fixtures. Only exact roles with original bodies count."""
import json
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import Mock, patch

from pipeline import core_ats as ats, core_jobsps as jobsps


BODY = "Build reliable web services and maintain the production database working with our engineering team."
BOARD = "https://innotech.factorial.com/"
ROLE = BOARD + "job_posting/backend-18"
DETAIL = f"""<h1>Backend Engineer</h1>
<ul><li class="flex">Full time</li><li class="flex">Ramallah, Palestine</li></ul>
<div class="styledText"><p>{BODY}</p></div><a href="/apply/backend-18">Apply</a>"""


def _response(text="", code=200):
    return SimpleNamespace(text=text, status_code=code)


def test_denied_careers_page_never_retried_through_proxy_or_cached_as_empty():
    for cached in (None, {"ats": None, "token": None}):
        cache = Mock()
        cache.get.return_value = cached
        health = {}
        with patch("requests.get", return_value=_response(code=403)) as fetch, \
                patch.object(ats, "_CAREERS_CACHE", {}), patch.object(ats, "fetch_jina_markdown") as proxy:
            assert not ats.get_jobs_for_company("Co", "https://example.org/jobs", cache,
                                                "test-key", True, health=health)
            assert not ats._CAREERS_CACHE
            assert health["status"] == "blocked"
            assert fetch.call_count == 1
            proxy.assert_not_called()
            cache.set.assert_not_called()


def test_known_employer_page_can_supply_specific_links_without_gemini():
    cache = Mock()
    cache.get.return_value = None
    board = '<a href="/careers/elixir-engineer">Elixir Engineer</a>'
    with patch("requests.get", return_value=_response(board)), patch.object(ats, "_CAREERS_CACHE", {}):
        rows = ats.get_jobs_for_company("Vatrin", "https://vatrin.app/en/careers", cache)
    assert rows[0]["job_url"] == "https://vatrin.app/careers/elixir-engineer"


def test_factorial_prefers_workbook_tenant_over_assets_redirects_and_old_cache():
    board = f"""<script src="https://assets.factorialhr.com/app.js"></script>
        <a href="{ROLE}">Apply</a><a href="/job_posting/backend-18">Again</a>
        <a href="https://elsewhere.test/job_posting/backend-18">Wrong host</a>"""
    assert ats.detect_ats_from_html(board) == ("factorialhr", "innotech")
    assert ats.detect_ats_from_html('<a href="https://assets.factorialhr.com/">') == (None, None)
    cache = Mock()
    cache.get.return_value = {"ats": "factorialhr", "token": "assets"}
    health = {}
    with patch("requests.get", side_effect=[_response(board), _response(DETAIL)]) as fetch:
        rows = ats.get_jobs_for_company("Innotech", "https://innotech.factorialhr.com/#jobs",
                                        cache=cache, health=health)
    assert [call.args[0] for call in fetch.call_args_list] == [BOARD, ROLE]
    assert all(not call.kwargs["allow_redirects"] for call in fetch.call_args_list)
    cache.set.assert_called_once_with("Innotech", "factorialhr", "innotech")
    assert health == {"status": "ok", "discovered": 1, "jobs": 1, "full": 1}
    assert rows[0]["job_url"] == ROLE and rows[0]["description"] == BODY
    assert rows[0]["location"] == "Ramallah, Palestine" and not rows[0]["date_posted"]


def test_factorial_rejects_wrong_apply_link_and_never_follows_dead_or_redirected_pages():
    for page, status in [(_response(DETAIL.replace("/apply/backend", "/apply/dev")), "unsupported"),
                         (_response(code=302), "failed"), (_response(code=404), "failed"),
                         (_response(code=429), "rate_limited"), (_response(code=403), "blocked")]:
        health = {}
        with patch("requests.get", side_effect=[_response(f'<a href="{ROLE}">Apply</a>'), page]):
            assert not ats.fetch_factorialhr_jobs("innotech", "Innotech", health=health)
        assert health["status"] == status and health["full"] == 0
    with patch("requests.get", return_value=_response("<p>No open positions right now</p>")):
        assert not ats.fetch_factorialhr_jobs("innotech", "Innotech", health=health)
    assert health["status"] == "empty"


def test_birdie_only_open_matching_cards_and_details():
    base = "https://www.birdie-mena.com/careers"
    board = """<a href="/careers/filled"><b>JOB FILLED</b>Developer</a>
               <a href="/careers/design"><b>OPEN</b>Junior Designer</a>"""
    detail = f"""<link rel="canonical" href="{base}/design"><main><div class="career">
              <b>OPEN</b><h1>Junior Designer</h1><h2>Responsibilities</h2>{BODY}
              <h2>Qualifications</h2>Recent graduate</div></main>"""
    for html, count in [(detail, 1), (detail.replace("OPEN", "JOB FILLED"), 0),
                        (detail.replace("Junior Designer", "Backend Engineer"), 0)]:
        with patch("requests.get", side_effect=[_response(board), _response(html)]) as fetch:
            assert len(ats.get_jobs_for_company("Birdie", base)) == count
        assert [call.args[0] for call in fetch.call_args_list] == [base, base + "/design"]


def test_harri_requires_exact_identifier_and_company_and_preserves_experience():
    base = "https://harri.com/careers_palestine"
    url = base + "/job/42-developer"
    board = f'<a href="{url}">View</a><a href="{url}/apply/42">Apply</a>'
    record = {"@type": "JobPosting", "identifier": {"value": "42"}, "title": "Developer",
              "datePosted": datetime.now(timezone.utc).date().isoformat(),
              "hiringOrganization": {"name": "Harri", "sameAs": base},
              "description": BODY, "experienceRequirements": "Minimum 3 years"}
    for change, count in [({}, 1), ({"identifier": {"value": "99"}}, 0),
                          ({"hiringOrganization": {"sameAs": "https://harri.com/other"}}, 0)]:
        detail = (f'<link rel="canonical" href="{url}"><script type="application/ld+json">'
                  f'{json.dumps(dict(record, **change))}</script>')
        with patch("requests.get", side_effect=[_response(board), _response(detail)]):
            rows = ats.get_jobs_for_company("Harri", base)
        assert len(rows) == count
        if count:
            assert "Minimum 3 years" in rows[0]["description"]


def test_jobsps_access_denied_after_rss_is_not_empty_and_stops_all_details():
    rss = "<rss><channel><item><link>/en/jobs/backend-developer-4</link></item></channel></rss>"
    health = {}
    with patch.object(jobsps.requests, "get", side_effect=[_response(rss)] * 3 + [_response(code=403)]) as fetch:
        assert not jobsps.fetch_jobsps_jobs(include_rss=True, health=health)
    assert fetch.call_count == 4
    assert health["status"] == "blocked" and health["rss_ok"] == 3 and health["discovered"] == 1


def test_jobsps_empty_failure_unsupported_and_partial_sweep_are_distinct():
    for response, status in [(_response("No jobs available"), "empty"),
                             (_response("Unknown markup"), "unsupported"), (_response(code=500), "failed")]:
        health = {}
        with patch.object(jobsps.requests, "get", return_value=response):
            assert not jobsps.fetch_jobsps_jobs(health=health)
        assert health["status"] == status
    index = _response(''.join(f'<a href="/en/jobs/backend-developer-{n}">job</a>' for n in range(3)))
    record = {"@type": "JobPosting", "title": "Developer", "description": BODY}
    def detail(data):
        return _response(f'<script type="application/ld+json">{json.dumps(data)}</script>')
    replies = [index, index, detail(record), detail(dict(record, datePosted="2015-01-01")), _response(code=429)]
    with patch.object(jobsps.requests, "get", side_effect=replies):
        assert len(jobsps.fetch_jobsps_jobs(health=health)) == 1
    assert health["status"] == "rate_limited" and health["full"] == health["stale"] == 1
