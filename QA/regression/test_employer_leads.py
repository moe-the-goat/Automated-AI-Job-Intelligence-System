"""End-to-end public enrollment with an isolated queue and frozen employer responses."""
from datetime import datetime, timedelta, timezone
from io import BytesIO
import json
from unittest.mock import Mock, patch

import requests

from pipeline import employer_inventory as inventory, employer_leads as leads
from pipeline.core_jobsps import parse_jobposting_ld
from pipeline.core_posting import ProbeBudget
from pipeline.run_mode import preview

NOW = datetime(2026, 12, 28, 4, tzinfo=timezone.utc)
JOB = "https://job-boards.greenhouse.io/sampleco/jobs/123"
BODY = "Build Python APIs, test our customer software, and maintain deployment pipelines for our production applications."
CARD = dict(company_name="Sample Co", title="Junior Backend Engineer", content=BODY, absolute_url=JOB,
            first_published=NOW.isoformat(), location={"name": "Home based - Worldwide"})
LEAD = dict(company="Sample Co", site="indeed", job_url="https://uk.indeed.com/viewjob?jk=abcd")


def test_every_daily_window_visits_all_boards_within_two_days():
    client = Mock()
    pending = client.table.return_value.select.return_value.lte.return_value
    pending.order.return_value.order.return_value.limit.return_value.execute.return_value.data = []
    prior = {f"auto:greenhouse:sample{i}:Sample {i}": {} for i in range(20)}
    previous = set()
    for day in range(6):
        with patch.object(leads, "qualifying", return_value=[]) as check:
            leads.monitor(client, str(day), prior, now=NOW + timedelta(days=day))
        current = {call.args[0] for call in check.call_args_list}
        assert len(current) == check.call_count == 12
        if day:
            assert len(previous | current) == 20
        previous = current


def test_trial_and_saved_board_share_public_capture_without_search_fields():
    import pandas as pd
    from types import SimpleNamespace
    from multi_user_runner import _guarded_board
    found = {}
    board = Mock(return_value=pd.DataFrame([LEAD]))
    with patch.dict("sys.modules", {"jobspy": SimpleNamespace(scrape_jobs=board)}):
        for provider in (None, board):
            found.clear()
            _guarded_board(provider, {}, leads=found, site_name=["indeed"], search_term="private")
            assert found["sampleco"]["company"] == "Sample Co"
            assert "private" not in str(found)
    with patch.object(leads, "capture", side_effect=ValueError):
        assert _guarded_board(board, {}, leads={}, site_name=["indeed"]) is board.return_value


def feed(rows, code=200):
    r = requests.Response()
    r.status_code = code
    r.raw = BytesIO(json.dumps({"jobs": rows}).encode())
    return r


def test_public_names_only_and_repeated_leads_upgrade_to_validated_tenant():
    found = {}
    leads.capture(found, [dict(LEAD, cv_text="secret", user_id="hidden", search="private"),
                          dict(LEAD, company="A&B" * 30),
                          dict(LEAD, site="linkedin", job_url="https://www.linkedin.com/jobs/view/123",
                               job_url_direct=JOB + "?ref=private"),
                          dict(LEAD, company="Confidential"), dict(LEAD, company="Other", site="telegram"),
                          dict(LEAD, company="Private", job_url="https://indeed.com.fake.test/viewjob?jk=1")])
    assert found == {"sampleco": dict(slug="sampleco", company="Sample Co", hint="greenhouse:sampleco")}
    client = Mock()
    leads.enqueue(client, found)
    assert client.table.call_args.args == ("employer_leads",)
    assert client.table.return_value.upsert.call_args.args[0] == list(found.values())
    client.reset_mock()
    token = preview.set(True)
    try:
        leads.enqueue(client, found)
        leads.monitor(client, "batch", {})
        assert not client.mock_calls
    finally:
        preview.reset(token)


def test_jobs_ps_only_keeps_safe_tenant_from_public_metadata():
    url = "https://www.jobs.ps/en/jobs/software-engineer-123"
    record = {"@type": "JobPosting", "title": "Software Engineer", "url": url,
              "description": BODY, "datePosted": NOW.isoformat(),
              "hiringOrganization": {"name": "Sample Co", "sameAs": JOB + "?token=never-store"}}
    page = '<script type="application/ld+json">' + json.dumps(record) + '</script>'
    row = parse_jobposting_ld(page, url, 7, NOW)
    found = {}
    leads.capture(found, [row])
    assert found["sampleco"]["hint"] == "greenhouse:sampleco"
    assert "never-store" not in str(row)


def test_only_current_verified_work_open_to_palestine_qualifies():
    card = lambda location: dict(CARD, location={"name": location})
    for item in [card("Remote"), card("Remote - United States"), card("EMEA"), card("London"),
                 dict(CARD, first_published=(NOW-timedelta(days=31)).isoformat()),
                 dict(CARD, first_published=(NOW+timedelta(days=1)).isoformat()),
                 dict(CARD, company_name="Different"), dict(CARD, content="Brief"),
                 dict(CARD, content=BODY + " Applications are now closed."),
                 dict(CARD, title="Sales Manager"), dict(CARD, isListed=False),
                 dict(CARD, absolute_url=JOB.replace("sampleco", "not-us"))]:
        with patch.object(requests, "get", return_value=feed([item])):
            assert not leads.qualifying("Sample Co", ("greenhouse", "sampleco"), ProbeBudget(), NOW)
    for item in [CARD, card("Ramallah, Palestine")]:
        with patch.object(requests, "get", return_value=feed([item])):
            assert len(leads.qualifying("Sample Co", ("greenhouse", "sampleco"), ProbeBudget(), NOW)) == 1


def test_name_lookup_accepts_no_untrusted_host_and_no_paid_fallback():
    hits = [{"href": url} for url in ("https://127.0.0.1/jobs", "https://jobs.lever.co.evil.test/sampleco",
                                      "https://jobs.ashbyhq.com/../", JOB, JOB)]
    with patch.object(leads.core_websearch, "_ddg_search", return_value=hits), \
            patch.object(leads.core_websearch, "web_search", side_effect=AssertionError):
        assert list(leads._resolve("Sample Co", None)) == [("greenhouse", "sampleco"), ("ashby", "sampleco")]
    assert not leads._proof("Sample Co", "lever", "other", dict(descriptionPlain="Sample Co"))
    assert not leads._proof("Sample Co", "ashby", "sampleco", dict(descriptionPlain="Other"))
    assert leads._proof("Sample Co", "ashby", "sampleco", dict(descriptionPlain="At Sample Co we build APIs."))


def test_qualify_once_refresh_without_lead_and_never_replay_failed_batch():
    client = Mock()
    client.rpc.return_value.execute.return_value.data = 0
    table = client.table.return_value
    pending = table.select.return_value.lte.return_value.order.return_value.order.return_value.limit.return_value
    pending.execute.return_value.data = [dict(slug="sampleco", company="Sample Co", hint="greenhouse:sampleco")]
    with patch.object(requests, "get", side_effect=[feed([CARD]), feed([dict(CARD, absolute_url=JOB+"4")]),
                                                   feed([], 429), feed([])]) as get, \
            patch.object(leads.core_websearch, "_ddg_search", side_effect=AssertionError):
        leads.monitor(client, "first", {}, now=NOW)
        record = client.rpc.call_args.args[1]
        assert record["p_board"] == "auto:greenhouse:sampleco:Sample Co"
        assert record["p_rows"][0]["company"] == "Sample Co"
        table.delete.return_value.eq.assert_called_with("slug", "sampleco")
        pending.execute.return_value.data = []
        prior = {record["p_board"]: {}}
        leads.monitor(client, "second", prior, now=NOW)
        record = client.rpc.call_args.args[1]
        assert record["p_batch"] == "second" and record["p_rows"][0]["job_url"] == JOB+"4"
        table.select.return_value.eq.return_value.execute.return_value.data = [
            dict(board=record["p_board"], listings=record["p_rows"], status="ok")]
        with patch.object(inventory, "employer_boards", return_value=[]):
            for _ in range(2):
                assert inventory.shared_jobs(client, "second").iloc[0]["job_url"] == JOB+"4"
        leads.monitor(client, "third", prior, now=NOW)
        leads.monitor(client, "fourth", prior, now=NOW)
        assert get.call_count == 4
        assert sum(c.args[0] == "observe_employer_board" for c in client.rpc.call_args_list) == 2
        assert all(c.kwargs["allow_redirects"] is False for c in get.call_args_list)
