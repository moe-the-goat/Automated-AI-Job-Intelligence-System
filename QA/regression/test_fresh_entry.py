from unittest.mock import patch

import pandas as pd

from multi_user_runner import _prepare_candidates
from pipeline import core_search as search
from pipeline.core_shortlist import candidate_path_matches
from QA.regression.test_quality_funnel import BODY


def _job(**changes):
    return dict(dict(title="Software Engineer Intern", company_name="Example", remote=False,
                     url="https://www.arbeitnow.co.uk/jobs/companies/example/engineer-london-1",
                     location="London", created_at=1798386012, job_types=["Intern"],
                     description=BODY + '<p>Find <a href="https://www.arbeitnow.co.uk">Jobs in United Kingdom</a> on Arbeitnow</a>'),
                **changes)


@patch.object(search.time, "time", lambda: 1798386012)
def test_edition_and_location_must_agree_before_admitting_a_local_opening():
    assert search._arbeitnow_local(_job()) == "London, United Kingdom"
    for change in [dict(remote=True), dict(title="Senior Developer"), dict(location="Paris"),
                   dict(description=BODY), dict(created_at=None), dict(created_at=1798386013), dict(location="Remote"),
                   dict(url="https://www.arbeitnow.co.uk.example/jobs/companies/example/engineer-london-1")]:
        assert search._arbeitnow_local(_job(**change)) is None


@patch.object(search.time, "time", lambda: 1798386012)
def test_shared_office_rows_only_reach_compatible_searches():
    with patch.object(search.requests, "get") as request:
        request.return_value.json.return_value = {"data": [_job(), _job(remote=True, title="Backend Developer")]}
        frame = search.fetch_arbeitnow_jobs()
    assert frame.source.tolist() == ["arbeitnow_local", "arbeitnow"]
    assert frame.is_remote.tolist() == [False, True]
    frame = frame.iloc[:1]
    user = dict(home_country="United Kingdom", paths=["backend"], search_queries=[{"is_remote":False}])
    assert len(_prepare_candidates(frame, user, "entry")) == 1
    for change in [dict(home_country="Palestine"), dict(home_country="Unspecified"), dict(paths=["mobile"]),
                   dict(needs_visa_sponsorship=True), dict(search_queries=[]),
                   dict(search_queries=[dict(is_remote=True, job_type="internship"),
                                        dict(is_remote=False, job_type="fulltime")])]:
        assert _prepare_candidates(frame, dict(user, **change), "entry").empty


def _remote(**changes):
    return dict(dict(title="Junior Backend Engineer", company="Example", job_url="https://example.org/job",
                     location="Canada", hiring_scope="Canada", is_remote=True, source="himalayas",
                     date_posted=1798386012, description=BODY, description_completeness="full"), **changes)


def test_fresh_supplement_rechecks_every_user_and_ignores_invalid_age():
    rows = [_remote(), _remote(date_posted=1), _remote(date_posted=""), _remote(date_posted=1798386013),
            _remote(description="excerpt"), _remote(hiring_scope="France", location="France")]
    found = list(search._fresh_entry_rows([rows], ["Canada"], 1798386012))
    assert len(found) == 1
    frame = pd.DataFrame(found)
    assert len(_prepare_candidates(frame, dict(home_country="Canada", paths=["backend"]), "entry")) == 1
    for country in ("Palestine", "Unspecified", "United Kingdom"):
        assert _prepare_candidates(frame, dict(home_country=country), "entry").empty


def test_crowded_entry_shard_keeps_each_country_search_and_caps_shared_requests():
    profiles = [dict(country_code=c, experience_level="entry") for c in "CA DE FR GB IN NL PS US".split()]
    def page(url):
        if "q=junior" in url or "q=intern" in url:
            return pd.DataFrame([_remote()])
        return pd.DataFrame([_remote(job_url=url, date_posted=1)])
    with patch.object(search, "_himalayas_page", side_effect=page) as fetch, \
            patch.object(search.time, "time", return_value=1798386012):
        frame = search.fetch_himalayas_jobs(limit=5, segments=search.search_segments(profiles, 0))
    assert fetch.call_count == 12
    assert len(frame) == frame.job_url.nunique() == 5
    assert sum(frame.job_url == _remote()["job_url"]) == 1
    assert sum("country=" in call.args[0] for call in fetch.call_args_list) == 8


def test_seasonal_development_intern_uses_real_stack_duties():
    title = "Software Development Intern- Summer 2027"
    paths = ["fullstack", "ai_ml"]
    duty = "Design and test features using Angular on the front end and ASP.NET on the back end."
    assert candidate_path_matches(title, duty, paths) == ("fullstack",)
    assert not candidate_path_matches(title, "Optional skills include front end and back end tools.", paths)
    assert not candidate_path_matches(title, "", paths)
    assert not candidate_path_matches("Sales Intern", duty, paths)
