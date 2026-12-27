"""Read-only job tools documented at https://www.themuse.com/connector."""
from datetime import datetime, timezone, date
from itertools import count
import json
import re
from time import monotonic

import requests

from pipeline.logging_setup import get_logger

logger = get_logger(__name__)
ENDPOINT = "https://www.themuse.com/mcp"
CATEGORIES = ("software-engineering", "data-science", "science-engineering")


def _connector(session):
    """Negotiate once per shared fetch. Only send fixed public discovery inputs."""
    deadline = monotonic() + 20
    ids = count(1)
    session.headers.update({"Accept": "application/json, text/event-stream"})

    def rpc(method, params):
        remaining = deadline - monotonic()
        if remaining <= 0:
            raise requests.Timeout()
        message = dict(jsonrpc="2.0", method=method, params=params)
        if method != "notifications/initialized":
            message["id"] = next(ids)
        response = session.post(ENDPOINT, json=message, timeout=min(6, remaining), allow_redirects=False)
        response.raise_for_status()
        if response.is_redirect:
            raise ValueError("Unexpected connector redirect")
        if "id" not in message:
            return
        if method == "initialize" and response.headers.get("Mcp-Session-Id"):
            session.headers["Mcp-Session-Id"] = response.headers["Mcp-Session-Id"]
        if "text/event-stream" in response.headers.get("Content-Type", ""):
            replies = (json.loads(line[5:]) for line in response.text.splitlines() if line.startswith("data:"))
        else:
            replies = [response.json()]
        for reply in replies:
            if isinstance(reply, dict) and reply.get("id") == message["id"] and "result" in reply:
                return reply["result"]
        raise ValueError("Missing connector reply")

    server = rpc("initialize", dict(protocolVersion="2025-06-18", capabilities={},
                                    clientInfo=dict(name="JobAlerts", version="1.0")))
    session.headers["MCP-Protocol-Version"] = server["protocolVersion"]
    rpc("notifications/initialized", {})

    def call(name, **arguments):
        result = rpc("tools/call", dict(name=name, arguments=arguments))
        return {} if result.get("isError") else result.get("structuredContent") or {}
    return call


def _listing(job_id, job):
    if (job.get("id") != job_id or job.get("status") != "open"
            or job.get("description_truncated") is not False or not job.get("description_text")
            or not job.get("title") or not (job.get("company") or {}).get("name")
            or not re.fullmatch(r"https://www\.themuse\.com/jobs/[\w-]+/[\w-]+/?(?:\?[^\s]*)?", job.get("url") or "")):
        return None
    today = datetime.now(timezone.utc).date()
    if date.fromisoformat(job["posted_date"]) > today or (
            job.get("closes_date") and date.fromisoformat(job["closes_date"]) < today):
        return None
    # Retain the public listing, never the session-specific apply link.
    return dict(name=job["title"], company=job["company"], publication_date=job["posted_date"],
                locations=[{"name": loc} for loc in job.get("locations") or [] if isinstance(loc, str)],
                refs={"landing_page": job["url"]}, contents=job["description_text"])


def public_jobs(page, category):
    rows, seen = [], set()
    try:
        with requests.Session() as session:
            call = _connector(session)
            for group in ([category] if category else CATEGORIES):
                result = call("search_jobs", page=page, category=group, remote=True, limit=4)
                for hit in (result.get("jobs") or [])[:4]:
                    try:
                        key = hit["id"]
                        if key in seen or not re.fullmatch(r"[a-f0-9-]{36}", key):
                            continue
                        seen.add(key)
                        args = {"id": key}
                        if hit.get("ref"):
                            args["ref"] = hit["ref"]
                        row = _listing(key, call("get_job", **args))
                        if row:
                            rows.append(row)
                    except (KeyError, TypeError, AttributeError, ValueError):
                        continue
    except (requests.RequestException, KeyError, ValueError, TypeError, AttributeError) as exc:
        logger.warning("Muse connector stopped after %d listings (%s)", len(rows), type(exc).__name__)
    return rows
