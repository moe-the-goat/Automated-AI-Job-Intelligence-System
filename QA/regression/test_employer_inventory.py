"""Contract between the shared collector, the two readers and private selection."""
from datetime import datetime, timedelta, timezone
import json
from unittest.mock import Mock, patch

import pandas as pd
import requests

from multi_user_runner import _ApiCache, _prepare_candidates
from pipeline import core_ats, employer_inventory as inventory
from pipeline.core_filter import filter_api_jobs
from pipeline.funnel import Funnel, before_ranking
from pipeline.retrieval import employer_windows
from pipeline.run_mode import preview
from QA.regression.test_quality_funnel import BODY, job


SPEC = (core_ats.fetch_greenhouse_jobs, "example", "Example")


def test_merge_only_unique_direct_pointer_for_identical_linkedin_id():
    lead = job(12345)
    linked = dict(lead, job_url_direct=LINK)
    resolved = inventory.prefer_requisitions(pd.DataFrame([lead, linked]))
    assert resolved.job_url_direct.tolist() == [LINK, LINK]
    other = dict(linked, job_url_direct=LINK + "4")
    ambiguous = inventory.prefer_requisitions(pd.DataFrame([lead, linked, other]))
    assert pd.isna(ambiguous.job_url_direct.iloc[0])


def test_independent_employer_copy_needs_unique_long_excerpt_and_same_place():
    lead = dict(job(12345), description=BODY * 4)
    role = dict(lead, job_url=LINK, source="ats_example", site="greenhouse",
                description_completeness="full", description=BODY * 5)
    def remaining(*roles):
        return len(inventory.prefer_requisitions(pd.DataFrame([lead]), pd.DataFrame(roles)))
    assert remaining(role) == 0
    assert remaining(role, dict(role, job_url=LINK + "4")) == 1
    assert remaining(dict(role, location="London")) == 1
    assert remaining(dict(role, company="Other")) == 1

LINK = "https://job-boards.greenhouse.io/example/jobs/123"
ITEM = {"title": "Junior Backend Engineer", "absolute_url": LINK,
        "content": BODY, "location": {"name": "Remote, Global"}}


def feed(payload, code=200):
    result = requests.Response()
    result.status_code = code
    result._content = json.dumps(payload).encode()
    return result


def test_two_shards_nine_profiles_collect_once_and_reuse_unchanged():
    now = datetime.now(timezone.utc)
    payload = {"jobs": [dict(ITEM, first_published=(now - timedelta(hours=42)).isoformat())]}
    client = Mock()
    query = client.table.return_value.select.return_value
    query.execute.return_value.data = []
    with patch.object(inventory, "employer_boards", return_value=[SPEC]), \
            patch.object(inventory, "batch_id", return_value="one"), \
            patch("requests.get", return_value=feed(payload)) as get, \
            patch.object(core_ats, "parse_greenhouse_payload", wraps=core_ats.parse_greenhouse_payload) as parse:
        inventory.collect(client, "one")
        rpc, record = client.rpc.call_args.args
        assert rpc == "observe_employer_board" and record["p_status"] == "ok"
        board = dict(board="example", status="ok", listings=record["p_rows"], digest=record["p_digest"])
        query.eq.return_value.execute.return_value.data = [board]
        shards = [_ApiCache(client), _ApiCache(client)]
        for i in range(9):
            raw = shards[i % 2].get("Employer ATS", Mock())
            view = employer_windows(raw, 24 if i % 3 else 72, filter_api_jobs)
            assert bool(view.iloc[0]["still_hiring"]) == bool(i % 3)
            view["cv_text"] = f"private-{i}"
            assert "cv_text" not in raw and "still_hiring" not in raw
        assert query.eq.call_count == 2 and get.call_count == 1
        query.execute.return_value.data = [board]
        inventory.collect(client, "two")
        assert client.rpc.call_args.args[1]["p_rows"] is None
        assert get.call_count == 2 and parse.call_count == 1
        get.return_value = feed({"jobs": [dict(ITEM, content=BODY + " More SQL.")]})
        inventory.collect(client, "three")
        changed = client.rpc.call_args.args[1]["p_rows"][0]
        assert changed["description_hash"] != board["listings"][0]["description_hash"]
        assert "private" not in str(client.rpc.call_args_list)


def test_retries_and_bad_boards_never_become_empty_successes():
    now = datetime.now(timezone.utc)
    for response, status in [(feed({}, 429), "limited"), (feed({}, 403), "blocked"),
                             (feed({}, 500), "failed"), (feed({}), "unsupported"),
                             (feed({"jobs": [{}]}), "unsupported"), (feed({"jobs": []}), "empty")]:
        with patch("requests.get", return_value=response):
            result = inventory.observe(SPEC, {}, "a", now)
            assert result["p_status"] == status
    with patch("requests.get") as get:
        limited = {"retry_at": (now + timedelta(hours=1)).isoformat()}
        assert inventory.observe(SPEC, limited, "b", now)["p_status"] == "deferred"
        get.assert_not_called()
        client = Mock()
        client.table.return_value.select.return_value.eq.return_value.execute.return_value.data = [
            {"board": "example", "status": "limited", "listings": [ITEM]}]
        with patch.object(inventory, "employer_boards", return_value=[SPEC]):
            assert inventory.shared_jobs(client, "b").empty
            get.assert_not_called()


def test_no_private_data_or_invented_publication_dates():
    row = core_ats.parse_greenhouse_payload({"jobs": [dict(ITEM, updated_at="2026-12-23")]}, "A")[0]
    row.update(user_id="secret", cv_text="secret", is_valid=True, paths=["backend"], match_percentage=99)
    exported = inventory.public_listings([row, dict(row, job_url=LINK+"?utm_source=x")])
    assert len(exported) == 1 and not exported[0]["date_posted"]
    assert not {"user_id", "cv_text", "is_valid", "paths", "match_percentage"} & exported[0].keys()
    assert not core_ats.parse_ashby_payload({"jobs": [{"updatedAt":"2026-12-23"}]}, "A")[0]["date_posted"]


def test_preview_never_touches_persistent_inventory():
    token = preview.set(True)
    client = Mock()
    try:
        with patch.object(inventory, "fetch_international_employer_jobs", return_value=pd.DataFrame()):
            assert inventory.shared_jobs(client, "a").empty
        try:
            inventory.collect(client, "a")
            assert False
        except ValueError:
            pass
        assert not client.mock_calls
    finally:
        preview.reset(token)


def test_exact_requisition_wins_without_transplanting_or_refreshing_text():
    role = dict(job(1, True), source="ats_example", job_url=LINK, still_hiring=True)
    lead = dict(job(1), job_url_direct=LINK + "?utm_medium=discovery")
    other = dict(job(1), job_url_direct=LINK + "4")
    different = dict(lead, company="Other company")
    result = inventory.prefer_requisitions(pd.DataFrame([lead, role, other, different]))
    assert len(result) == 3 and result.iloc[0]["job_url"] == LINK
    assert result.iloc[0]["still_hiring"] and not result.iloc[1]["description"]


def test_independent_host_gets_a_turn_during_linkedin_outage_or_tiny_budget():
    jobs = [job(i) for i in range(8)] + [dict(job(9), site="greenhouse", job_url=LINK)]
    frame = _prepare_candidates(pd.DataFrame(jobs), {"paths": ["backend"]}, "entry")
    from pipeline.core_posting import PostingDescription

    def recover(url, row, **kwargs):
        if url == LINK:
            return PostingDescription(BODY, "verified", url)
        return None

    for limit in (1, 2):
        with patch("pipeline.core_posting.fetch_posting_description", side_effect=recover):
            out = before_ranking(frame, ["backend"], BODY, "entry", {}, Funnel(), limit=limit)
            assert list(out.job_url) == [LINK]


def test_local_index_excludes_discovery_and_description_text():
    client = Mock()
    role = dict(job(1, True), source="ats_asal", job_url="https://careers.asaltech.com/o/engineer")
    inventory.record_local(client, "batch", [dict(role, source="ddg_linkedin"), role, role])
    client.rpc.assert_called_once()
    details = client.rpc.call_args.args[1]
    assert details["p_board"] == "local:company 1" and len(details["p_rows"]) == 1
    assert "description" not in details["p_rows"][0] and BODY not in str(details)
    assert details["p_rows"][0]["evidence"]["quality"] == "source"


def test_supercode_index_preserves_distinct_application_ids():
    client = Mock()
    roles = [dict(job(1, True), company="Super Code", source="ats_supercode",
                  job_url=f"https://www.supercode.ps/en/job/apply/new?id={i}") for i in (4, 5)]
    inventory.record_local(client, "batch", roles)
    client.rpc.assert_called_once()
    details = client.rpc.call_args.args[1]
    assert details["p_board"] == "local:super code"
    assert len(details["p_rows"]) == 2
    assert BODY not in str(details)


def test_linkedin_throttle_or_outage_does_not_erase_indeed():
    from types import SimpleNamespace
    from multi_user_runner import _scrape_for_user
    searches = [{"sites": ["linkedin", "indeed"]}] * 2
    for error, calls in [(requests.HTTPError(response=feed({}, 429)), 3), (TimeoutError(), 4)]:
        def scrape(**options):
            if options["site_name"] == ["linkedin"]:
                raise error
            return pd.DataFrame([dict(job(2), site="indeed")])
        spy = Mock(side_effect=scrape)
        with patch("pipeline.source_access.permitted", return_value=True), \
                patch.dict("sys.modules", jobspy=SimpleNamespace(scrape_jobs=spy)), \
                patch.object(_ApiCache, "get", return_value=pd.DataFrame()):
            out = _scrape_for_user({"search_queries": searches}, _ApiCache())
        assert spy.call_count == calls and out.site.tolist() == ["indeed", "indeed"]
