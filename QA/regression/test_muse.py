from datetime import datetime, timedelta, timezone
import json
from unittest.mock import Mock, patch

import requests

from pipeline.core_search import fetch_themuse_jobs
from pipeline.muse import ENDPOINT, _listing


KEY = "abcde123-0000-4444-bbbb-1234567890ab"
TODAY = datetime.now(timezone.utc).date()
JOB = dict(id=KEY, status="open", title="Software Engineer", company={"name": "Example"},
           locations=["Berlin, Germany", "Remote"], posted_date=TODAY.isoformat(),
           url="https://www.themuse.com/jobs/example/software-engineer?src=assistant",
           apply_url="https://www.themuse.com/apply/session", description_truncated=False,
           description_text="Build software for a team of engineers in Germany working with Java and Python.")


def test_connector_preserves_locations_and_stops_on_rate_limit_without_losing_results():
    def reply(number, payload):
        r = Mock(is_redirect=False, headers={})
        r.json.return_value = dict(id=number, result=payload)
        return r

    init = reply(1, dict(protocolVersion="2025-06-18"))
    init.headers["Mcp-Session-Id"] = "sample"
    search = reply(2, dict(structuredContent={"jobs": [
        {"id": KEY, "ref": "test"}, {"id": KEY}, {"id": "b"+KEY[1:]}]}))
    detail = Mock(is_redirect=False, headers={"Content-Type": "text/event-stream"})
    detail.text = "event: message\ndata: " + json.dumps(
        {"id": 3, "result": {"structuredContent": JOB}}) + "\n\n"
    with patch("requests.Session.post", side_effect=[
        init, Mock(is_redirect=False), search, detail, requests.HTTPError("429")
    ]) as post:
        df = fetch_themuse_jobs()
    assert list(df.location) == ["Berlin, Germany, Remote"]
    assert list(df.job_url) == [JOB["url"]]
    assert list(df.description) == [JOB["description_text"]]
    assert list(df.date_posted) == [TODAY.isoformat()]
    assert post.call_count == 5 and all(c.args == (ENDPOINT,) for c in post.call_args_list)
    args = post.call_args_list[2].kwargs["json"]["params"]["arguments"]
    assert args == dict(page=1, category="software-engineering", remote=True, limit=4)
    assert post.call_args_list[3].kwargs["json"]["params"]["arguments"] == {"id": KEY, "ref": "test"}


def test_muse_rejects_closed_mismatched_or_incomplete_listings():
    for updates in ({"status": "closed"}, {"id": "other"}, {"description_truncated": True},
                    {"url": "https://www.themuse.com.example/jobs/a/b"},
                    {"posted_date": (TODAY + timedelta(days=1)).isoformat()},
                    {"closes_date": (TODAY - timedelta(days=1)).isoformat()}):
        assert _listing(KEY, dict(JOB, **updates)) is None


def test_muse_connection_failure_stays_local_to_the_feed():
    with patch("requests.Session.post", side_effect=requests.Timeout()):
        assert fetch_themuse_jobs().empty
