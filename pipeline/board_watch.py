"""Public employer board subscriptions. Never fetch a submitted URL."""
from datetime import datetime, timezone
import json
import re
from time import monotonic
from urllib.parse import urlsplit

import pandas as pd
import requests

from pipeline.core_ats import (HTTP_TIMEOUT, USER_AGENT, fetch_ashby_jobs,
                               fetch_greenhouse_jobs, fetch_lever_jobs)
from pipeline.core_match import posting_key, text
from pipeline.core_posting import source_description
from pipeline.core_shortlist import candidate_path_matches
from pipeline.region_weighting import PATH_LABELS

VENDORS = {"ashby": fetch_ashby_jobs, "greenhouse": fetch_greenhouse_jobs, "lever": fetch_lever_jobs}
_TENANT = re.compile(r"(ashby|greenhouse|lever):([a-zA-Z0-9][a-zA-Z0-9_.-]{0,79})")
_UUID = r"[a-fA-F0-9]{8}(?:-[a-fA-F0-9]{4}){3}-[a-fA-F0-9]{12}"
_ROLE = re.compile(r"\b(?:engineer(?:ing)?|developer|programmer|scientist|analyst|researcher|"
                   r"software|devops|sre|security|qa|frontend|backend|full[- ]?stack)\b", re.I)
_UNRELATED = re.compile(r"\b(?:talent|community|sales|recruiter|manager|director|head|marketing|"
                        r"public relations|account executive|compliance|pool)\b", re.I)


def identity(vendor, token, url):
    """An exact listed requisition on the subscribed tenant. Drop attribution parameters."""
    try:
        parts = urlsplit(url)
    except ValueError:
        return ""
    if parts.scheme != "https" or not parts.netloc or "\\" in url:
        return ""
    host = parts.netloc.lower()
    if vendor == "greenhouse":
        if token == "towerresearchcapital" and re.fullmatch(
                r"https://www\.tower-research\.com/open-positions/\?gh_jid=[0-9]+", url):
            return posting_key(url)
        if host not in {"boards.greenhouse.io", "job-boards.greenhouse.io", "job-boards.eu.greenhouse.io"}:
            return ""
        match = re.fullmatch(rf"/{re.escape(token)}/jobs/([0-9]+)/?", parts.path)
        if not match or (parts.query and parts.query != "gh_jid=" + match[1]):
            return ""
    elif vendor in ("lever", "ashby"):
        if host != {"lever": "jobs.lever.co", "ashby": "jobs.ashbyhq.com"}[vendor]:
            return ""
        # Ashby returns a canonical tenant spelling even for a lower-case board link.
        flags = re.ASCII | re.I if vendor == "ashby" else 0
        if parts.query or not re.fullmatch(rf"/{re.escape(token)}/{_UUID}/?", parts.path, flags):
            return ""
    else:
        return ""
    return posting_key(url)


def technical_listings(vendor, token, rows, *, limit=30):
    """Keep a bounded newest-first pool independent of any user's country or CV."""
    seen = {}
    for row in rows:
        title = text(row.get("title"))
        if not _ROLE.search(title) or _UNRELATED.search(title):
            continue
        key = identity(vendor, token, text(row.get("job_url")))
        if not key or key in seen:
            continue
        try:
            when = datetime.fromisoformat(text(row.get("date_posted")).replace("Z", "+00:00"))
        except ValueError:
            continue
        if when.tzinfo is None:
            continue
        posting = source_description(row)
        if posting.quality != "source" or not candidate_path_matches(title, posting.body, PATH_LABELS):
            continue
        seen[key] = (when, dict(row, job_url=key))
    return [r for _, r in sorted(seen.values(), key=lambda pair: pair[0], reverse=True)[:limit]]


def _read(vendor, token, budget, *, verify=None):
    def reader(url, parse, name, kind):
        if kind != vendor or budget.delay(url):
            return []
        ticket = budget.permit(url)
        if ticket > 0:
            return []
        deadline = monotonic() + HTTP_TIMEOUT
        with requests.get(url, timeout=HTTP_TIMEOUT, headers={"User-Agent": USER_AGENT},
                          allow_redirects=False, stream=True) as response:
            if response.status_code in (401, 403, 429, 503):
                budget.pause(url, response.headers.get("Retry-After") or 300,
                             denied=response.status_code in (401, 403))
                return []
            if response.status_code != 200:
                return []
            content = bytearray()
            for chunk in response.iter_content(65536):
                content.extend(chunk)
                if len(content) > 8_000_000 or monotonic() > deadline:
                    return []
            payload = json.loads(content)
            listings = payload if kind == "lever" else payload.get("jobs")
            if not isinstance(listings, list):
                return []
            if verify is not None:
                listings = [item for item in listings if isinstance(item, dict) and verify(item)]
                payload = listings if kind == "lever" else dict(payload, jobs=listings)
            rows = parse(payload, name)
            if listings and not rows:
                return []
            budget.recovered(url, ticket)
            # Screen hiring scope before capping automatically discovered boards.
            return technical_listings(vendor, token, rows, limit=len(rows) if verify else 30)

    # The public API endpoint comes from our connector, never from a user.
    return VENDORS[vendor](token, token, reader=reader)


def watched_jobs(user, cache, registered, *, now=None):
    """Per-user list, public responses shared in memory for this tick only."""
    choices = user.get("followed_boards")
    if not isinstance(choices, list) or not choices or len(choices) > 3:
        return pd.DataFrame()
    now = now or datetime.now(timezone.utc)
    start = now - pd.Timedelta(hours=int(user.get("api_hours_old", 72)))
    results = {}
    for choice in choices:
        match = _TENANT.fullmatch(choice) if isinstance(choice, str) else None
        if not match or ".." in choice:
            continue
        vendor, token = match.groups()
        if (VENDORS[vendor], token.casefold()) in registered:
            continue
        if choice not in cache.watch:
            try:
                cache.watch[choice] = _read(vendor, token, cache.probe_budget)
            except Exception:
                # No private watch terms in the worker log. Leave other boards available.
                cache.watch[choice] = []
        for row in cache.watch[choice]:
            date = datetime.fromisoformat(row["date_posted"].replace("Z", "+00:00"))
            if start <= date <= now:
                results[row["job_url"]] = dict(row, source="followed_board", still_hiring=False)
    return pd.DataFrame(results.values())


def protect_direct_roles(frame, slots):
    """Only consider two anonymous-client leads when they displace no direct job."""
    if frame.empty or "source" not in frame:
        return frame
    agency = frame["source"].eq("ats_discovery_clera").fillna(False)
    if not agency.any():
        return frame
    direct = frame.loc[~agency]
    spare = max(0, min(2, slots - len(direct)))
    return pd.concat([direct, frame.loc[agency].head(spare)], ignore_index=True)
