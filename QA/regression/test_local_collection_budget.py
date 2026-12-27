"""Offline local discovery under starvation, partial failure and time limits."""
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pandas as pd
from pipeline import core_local_sources as source


def _firms(count):
    return pd.DataFrame([{"company name": f"Co{i}", "jobs website": f"https://example{i}.org/jobs"}
                         for i in range(count)])


def _collect(frame, clock, employer, linkedin, web, seconds=1260):
    rows = []
    checkpoints = []
    counts = dict(ats_jobs=0, ddg_jobs=0, jobspy_jobs=0)
    with patch("pipeline.source_access.permitted", return_value=True), \
            patch.object(source, "AtsCache") as cache, patch.object(source, "save_careers_cache") as save, \
            patch.object(source, "get_ats_jobs", side_effect=employer), \
            patch("time.monotonic", side_effect=lambda: clock[0]), \
            patch.dict("sys.modules", {"jobspy": SimpleNamespace(scrape_jobs=linkedin)}), \
            patch.object(source, "ddg_search_for_jobs", side_effect=web), \
            patch("pipeline.core_websearch.search_paused", return_value=False), \
            patch.object(source, "preview") as preview:
        preview.get.return_value = True
        source._collect_companies(frame, "", 7, seconds, rows, counts,
                                  lambda: checkpoints.append(list(rows)))
        cache.return_value.save.assert_not_called()
        save.assert_not_called()
    return rows, checkpoints, counts


def test_daily_rotation_and_independent_source_budgets():
    pool = list(range(114))
    assert set().union(*(set(source._rotate(pool, i)[:8]) for i in range(40))) == set(pool)
    assert source._rotate([], 0) == []
    clock = [0]
    def slow(*args, **kwargs):
        clock[0] += source._EMPLOYER_SECONDS
        return [dict(job_url="https://employer.org/jobs/2")]
    def linked(**kwargs):
        clock[0] += source._COMPANY_SEARCH_SECONDS
        return pd.DataFrame([dict(job_url="https://www.linkedin.com/jobs/view/32",
                                  company=kwargs["search_term"])])
    web = Mock(return_value=[
        dict(source="ddg_website", job_url="https://example.org/jobs/1"),
        dict(source="ddg_website", job_url="https://example.org/jobs/dead"),
    ])
    with patch.object(source.requests, "head", side_effect=lambda url, **kw: SimpleNamespace(
            status_code=200 if url.endswith("/1") else 403)):
        rows, snapshots, counts = _collect(_firms(3), clock, slow, linked, web)
    assert counts == dict(ats_jobs=1, jobspy_jobs=1, ddg_jobs=1)
    assert len(rows) == 3 and [len(s) for s in snapshots] == [1, 2, 3]
    assert snapshots[-1][-1]["job_url"] == "https://example.org/jobs/1"


def test_empty_search_breakers_cannot_suppress_direct_employers():
    direct = Mock(return_value=[])
    linked = Mock(return_value=pd.DataFrame())
    web = Mock(return_value=[])
    firms = _firms(20)
    firms.loc[2, "jobs website"] = "https://www.jobs.ps/company/3"
    _collect(firms, [0], direct, linked, web)
    assert direct.call_count == 19 and linked.call_count == 8 and web.call_count == 6
    assert all("jobs.ps" not in call.args[1] for call in direct.call_args_list + web.call_args_list)


def test_deadline_stops_new_requests_even_if_provider_repeatedly_fails():
    linked, web = Mock(), Mock()
    def fail(*args, **kwargs):
        clock[0] += 3
        raise TimeoutError()
    clock = [0]
    direct = Mock(side_effect=fail)
    rows, snapshots, _ = _collect(_firms(4), clock, direct, linked, web, seconds=5)
    assert not rows and not snapshots and direct.call_count == 2
    linked.assert_not_called()
    web.assert_not_called()
