from unittest.mock import Mock, patch

import pandas as pd
from pipeline import core_local_sources, core_posting, employer_inventory
from multi_user_runner import _guarded_board
from QA.regression.test_quality_funnel import BODY


def test_no_network_for_restricted_boards_or_regional_aliases():
    spy = Mock()
    with patch("requests.get") as read, patch("requests.head") as head:
        assert _guarded_board(spy, {}, site_name=["linkedin"]).empty
        url = "https://de.linkedin.com/jobs/view/123"
        assert not core_local_sources._live_search_hit(dict(job_url=url))
        assert not core_posting.fetch_posting_description(url, {})
        spy.assert_not_called()
        read.assert_not_called()
        head.assert_not_called()


def test_remote_suffix_requires_consistent_requisition_and_location():
    url = "https://boards.greenhouse.io/acme/jobs/12"
    role = dict(source="ats_acme", company="Acme", title="Engineer", location="Remote",
                job_url=url, description=BODY, description_completeness="full")
    lead = dict(role, source="linkedin", job_url="https://www.linkedin.com/jobs/view/345",
                job_url_direct=url, title="Engineer (Remote)", description="")
    def size(item):
        return len(employer_inventory.prefer_requisitions(pd.DataFrame([item, role])))
    assert size(lead) == 1
    for conflict in (dict(company="Other"), dict(location="Berlin"), dict(title="Senior Engineer"),
                     dict(job_url_direct=url+"2")):
        assert size(dict(lead, **conflict)) == 2


def test_retry_window_cannot_shorten_an_existing_pause():
    budget = core_posting.ProbeBudget()
    with patch("pipeline.core_posting.monotonic", return_value=10):
        budget.pause("https://indeed.com", "600")
        budget.pause("https://www.indeed.com", "10")
        assert budget.delay("https://indeed.com") == 600


def test_remote_pause_and_failed_ledger_prevent_external_requests():
    client = Mock()
    budget = core_posting.ProbeBudget(client)
    client.rpc.return_value.execute.return_value.data = 120
    from collections import Counter
    counts = Counter()
    with patch("requests.get") as read, core_posting.observe_fetches(counts, budget):
        assert not core_posting._read_public("https://indeed.com/jobs")[0]
        client.rpc.side_effect = TimeoutError()
        assert not core_posting._read_public("https://jobs.lever.co/test")[0]
        read.assert_not_called()
    assert counts["ledger_unavailable"] == 1
    assert counts["cooldown_skipped"] == 2


def test_discovery_and_detail_share_provider_pause_without_search_terms():
    client = Mock()
    budget = core_posting.ProbeBudget(client)
    client.rpc.return_value.execute.return_value.data = 120
    spy = Mock()
    retry = {}
    assert _guarded_board(spy, retry, budget=budget, site_name=["indeed"], search_term="private").empty
    spy.assert_not_called()
    client.rpc.assert_called_once_with("source_permit", {"p_host": "indeed.com"})
    assert retry["indeed"] > 0


def test_access_denial_requires_review_across_saved_searches_and_details():
    client = Mock()
    budget = core_posting.ProbeBudget(client)
    client.rpc.return_value.execute.return_value.data = 0
    error = RuntimeError("denied")
    error.response = Mock(status_code=403, headers={})
    board = Mock(side_effect=error)
    try:
        _guarded_board(board, {}, budget=budget, site_name=["indeed"])
    except RuntimeError:
        pass
    assert budget.delay("https://indeed.com") == float("inf")
    client.rpc.assert_called_with("source_permit", {"p_host":"indeed.com", "p_wait":-1})
    assert _guarded_board(board, {}, budget=budget, site_name=["indeed"]).empty
    board.assert_called_once()


def test_incomplete_restricted_rows_take_no_probe_time_or_budget():
    from QA.regression.test_quality_funnel import job
    from multi_user_runner import _prepare_candidates
    from pipeline.funnel import Funnel, before_ranking
    frame = _prepare_candidates(pd.DataFrame([job(1), job(2), job(3, True)]),
                                {"paths": ["backend"]}, "entry")
    audit = Funnel()
    with patch("pipeline.funnel.resolve_posting_description") as probe, patch("pipeline.funnel.sleep") as wait:
        selected = before_ranking(frame, ["backend"], BODY, "entry", {}, audit, limit=1)
    assert list(selected.company) == ["Company 3"]
    assert audit.counts["linkedin"]["restricted"] == 2
    probe.assert_not_called()
    wait.assert_not_called()
