"""Collect public employer boards once before sharding. No user data or model calls."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import logging
import os
import re

import pandas as pd
import requests

from pipeline.core_ats import HTTP_TIMEOUT, USER_AGENT
from pipeline.core_filter import technical_roles
from pipeline.core_match import posting_key, text
from pipeline.core_posting import (
    _retry_seconds, _same_company, _same_title, clean_description, source_description, supported_posting,
)
from pipeline.core_search import board_openings, employer_boards, fetch_international_employer_jobs
from pipeline.run_mode import preview

logger = logging.getLogger(__name__)
# Bump on parser, registry policy or evidence changes.
VERSION = "10"
PUBLIC_FIELDS = (
    "source", "title", "company", "location", "secondary_locations", "job_url",
    "description", "description_completeness", "job_type", "job_type_is_inferred",
    "date_posted", "is_remote", "hiring_scope",
)


def batch_id():
    run = os.getenv("GITHUB_RUN_ID")
    return f"{run}-{os.getenv('GITHUB_RUN_ATTEMPT', '1')}" if run else ""


def _identity(value):
    # Preserve C++, C# and other meaningful punctuation ignored by token matching.
    return " ".join(text(value).casefold().split())


def _same_opening(lead, role):
    """A syndicated excerpt can identify one current listing, never confer eligibility."""
    if not _same_company(role.get("company"), lead.get("company")):
        return False
    place = _identity(lead.get("location"))
    if place and place != _identity(role.get("location")):
        return False
    body = _identity(clean_description(lead.get("description"))).rstrip(".…").strip()
    return len(body) >= 240 and body in _identity(clean_description(role.get("description")))


def _pointer_title(row):
    """Ignore a display suffix only for an independently verified remote location."""
    title = _identity(row.get("title"))
    location = _identity(row.get("location"))
    if (re.search(r"\b(?:remote|home based)\b", location)
            and not re.search(r"\b(?:hybrid|on.?site|not remote)\b", location)):
        return re.sub(r"\s+(?:\(remote\)|[-–—] remote)$", "", title)
    return title


def _same_remote_copy(lead, role):
    """Some directories remove hyperlinks and publish the copy as new."""
    if (text(lead.get("source")) != "remote_first_jobs" or text(lead.get("hiring_scope"))
            or _identity(lead.get("location")) != "remote"
            or _identity(role.get("location")) not in {"remote", "remote, global", "remote, worldwide"}
            or text(role.get("secondary_locations")) not in {"", "[]"}
            or text(role.get("is_remote")).lower() != "true"
            or not _same_company(role.get("company"), lead.get("company"))):
        return False

    def words(row):
        body = re.sub(r"https?://[^\s)]+", "", source_description(row).body)
        return re.findall(r"[\w+#]+", body.casefold())

    body = words(lead)
    return len(body) >= 100 and body == words(role)


def prefer_requisitions(frame, other=None):
    """Keep the independently listed role, including its original date and scope.

    Never graft text or eligibility onto a lead based on a similar title.
    """
    if frame.empty:
        return frame
    rows = frame.to_dict("records")
    boards, links, pointers = {}, {}, {}
    for row in rows + (other.to_dict("records") if other is not None else []):
        key = posting_key(row.get("job_url"))
        title = _identity(row.get("title"))
        if not key or not title:
            continue
        if text(row.get("source")).startswith("ats_") and source_description(row).quality == "source":
            boards.setdefault(title, {})[key] = row
            pointers.setdefault(key, []).append(row)
        if key.startswith("https://www.linkedin.com/jobs/view/"):
            direct = text(row.get("job_url_direct"))
            if supported_posting(direct, alternate=True):
                links.setdefault((key, title, _identity(row.get("company"))), set()).add(posting_key(direct))

    keep = []
    updated = False
    for index, lead in enumerate(rows):
        key = posting_key(lead.get("job_url"))
        title = _identity(lead.get("title"))
        direct = posting_key(lead.get("job_url_direct"))
        linkedin = key.startswith("https://www.linkedin.com/jobs/view/")
        if linkedin and not supported_posting(text(lead.get("job_url_direct")), alternate=True):
            direct = ""
            # Different queries can return the same LinkedIn ID. Retain its
            # unique ATS pointer even if a longer snippet wins URL dedup.
            targets = links.get((key, title, _identity(lead.get("company"))), set())
            if len(targets) == 1:
                direct = next(iter(targets))
                if not updated:
                    frame = frame.copy()
                    updated = True
                    if "job_url_direct" not in frame:
                        frame["job_url_direct"] = ""
                    frame["job_url_direct"] = frame["job_url_direct"].astype(object)
                frame.iat[index, frame.columns.get_loc("job_url_direct")] = direct
        candidates = boards.get(title, {})
        if len(candidates) == 1 and _same_remote_copy(lead, next(iter(candidates.values()))):
            continue
        if linkedin and direct and len(pointers.get(direct, [])) == 1:
            target = pointers[direct][0]
            if (_identity(lead.get("location")) == _identity(target.get("location"))
                    and _pointer_title(lead) == _pointer_title(target)
                    and _same_company(target.get("company"), lead.get("company"))):
                continue
        role = candidates.get(direct)
        if role and direct != key and _same_company(role.get("company"), lead.get("company")):
            continue
        if linkedin and not direct and sum(_same_opening(lead, r) for r in candidates.values()) == 1:
            continue
        keep.append(index)
    return frame.iloc[keep].reset_index(drop=True) if len(keep) != len(rows) else frame


def public_listings(rows):
    """Only canonical, public board rows cross this boundary."""
    listings = {}
    for row in rows:
        key = posting_key(row.get("job_url"))
        if not key.startswith("https://") or not row.get("title"):
            continue
        item = {k: row[k] for k in PUBLIC_FIELDS if k in row}
        item["canonical_url"] = key
        posting = source_description(item)
        item["description_hash"] = sha256(posting.body.encode()).hexdigest()
        item["evidence"] = {"quality": posting.quality, "scope": item.get("hiring_scope"),
                            "locations": item.get("secondary_locations", [])}
        listings.setdefault(key, item)
    return list(listings.values())


def observe(spec, previous, batch, now):
    fetch, token, company = spec
    record = dict(p_board=token, p_batch=batch, p_at=now.isoformat(), p_status="failed",
                  p_retry=None, p_digest=None, p_rows=[])

    def read(url, parse, name, vendor):
        if vendor == "careers":
            # HTML indexes do not contain the full listings. Revalidate all
            # selected details on each refresh before replacing the snapshot.
            try:
                rows = parse(token, name)
            except requests.HTTPError as exc:
                response = exc.response
            except ValueError:
                record["p_status"] = "unsupported"
                return
            else:
                listings = public_listings(board_openings(token, rows))
                record.update(p_rows=listings, p_status="ok" if listings else "filtered")
                return
        else:
            response = requests.get(url, timeout=HTTP_TIMEOUT, headers={"User-Agent": USER_AGENT})
        if response.status_code in (401, 403, 429, 503):
            record["p_status"] = {401: "blocked", 403: "blocked", 429: "limited", 503: "failed"}[response.status_code]
            delay = _retry_seconds(response.headers.get("Retry-After") or 300)
            record["p_retry"] = (now + timedelta(seconds=delay)).isoformat()
            return
        response.raise_for_status()
        digest = sha256(f"{VERSION}:{url}:{name}:".encode() + response.content).hexdigest()
        if digest == previous.get("digest"):
            # SQL reuses only a snapshot whose digest still matches under lock.
            record.update(p_rows=None, p_digest=digest, p_status=previous["status"])
            return
        record["p_status"] = "unsupported"
        payload = response.json()
        raw = payload if vendor == "lever" else payload.get("jobs")
        if not isinstance(raw, list) or not all(isinstance(j, dict) for j in raw):
            return
        parsed = parse(payload, name)
        if raw and not any(j.get("title") and posting_key(j.get("job_url")) for j in parsed):
            return
        # Don't store or transfer job bodies that no search can use.
        candidates = board_openings(token, parsed)
        titles = pd.DataFrame({"title": [r.get("title") for r in candidates]}, dtype=str)
        rows = public_listings(candidates[i] for i in technical_roles(titles).index)
        status = "ok" if rows else ("filtered" if raw else "empty")
        record.update(p_rows=rows, p_digest=digest, p_status=status)

    try:
        retry = previous.get("retry_at")
        if retry and datetime.fromisoformat(retry.replace("Z", "+00:00")) > now:
            record.update(p_status="deferred", p_retry=retry)
        else:
            # Revalidate after an outage, even if bytes are unchanged.
            if previous.get("status") not in ("ok", "empty", "filtered"):
                previous = {}
            fetch(token, company, reader=read)
    except Exception as exc:
        logger.warning("Employer %s unavailable (%s)", token, type(exc).__name__)
    return record


def collect(client, batch):
    if preview.get() or not batch:
        raise ValueError("Shared collection requires a live batch")
    saved = client.table("employer_boards").select("board,status,retry_at,digest").execute().data
    prior = {r["board"]: r for r in saved}

    def process(spec):
        token = spec[1]
        record = observe(spec, prior.get(token, {}), batch, datetime.now(timezone.utc))
        try:
            client.rpc("observe_employer_board", record).execute()
            rows = record["p_rows"]
            logger.info("Employer %s: %s (%s)", token, record["p_status"],
                        "unchanged" if rows is None else len(rows))
        except Exception as exc:
            logger.warning("Employer %s snapshot unavailable (%s)", token, type(exc).__name__)

    from pipeline.employer_leads import monitor
    with ThreadPoolExecutor(max_workers=4) as pool:
        discovery = pool.submit(monitor, client, batch, prior)
        list(pool.map(process, employer_boards()))
        discovery.result()


def record_local(client, batch, jobs):
    """Index public employer metadata from the existing shared local collection.

    Leave description delivery to the current local handoff. Ignore discovery
    sites, summaries and messages. A partial sweep says nothing about absence.
    """
    if preview.get() or not batch:
        return
    from pipeline.employer_leads import capture, enqueue
    leads = {}
    capture(leads, jobs)
    enqueue(client, leads)
    groups = {}
    for job in jobs:
        if job.get("source") in {
            "ats_factorial", "ats_birdie", "ats_harri", "ats_klinico", "ats_asal",
            "ats_krioza", "ats_homyt", "ats_astra", "ats_ooredoo", "ats_palaid", "ats_erpmax",
            "ats_employer_site", "ats_supercode",
        }:
            key = "local:" + text(job.get("company")).casefold()
            if key != "local:":
                groups.setdefault(key, []).append(job)
    for key, group in groups.items():
        try:
            rows = public_listings(group)
            for row in rows:
                row.pop("description", None)
            if rows:
                client.rpc("observe_employer_board", dict(
                    p_board=key, p_batch=batch, p_at=datetime.now(timezone.utc).isoformat(),
                    p_status="ok", p_retry=None, p_digest=None, p_rows=rows,
                )).execute()
        except Exception as exc:
            logger.warning("Local inventory write unavailable (%s)", type(exc).__name__)


def shared_jobs(client, batch):
    """Read only this tick. Fall back per missing board, never retry a known failure."""
    if preview.get() or not batch:
        return fetch_international_employer_jobs()
    boards = employer_boards()
    try:
        records = (client.table("employer_boards").select("board,status,listings")
                   .eq("batch", batch).execute().data)
        current = {r["board"]: r for r in records}
        rows = [{k: row[k] for k in PUBLIC_FIELDS if k in row}
                for _, key, _ in boards if current.get(key, {}).get("status") == "ok"
                for row in current[key]["listings"]]
        rows.extend({k: row[k] for k in PUBLIC_FIELDS if k in row}
                    for key, record in current.items() if key.startswith("auto:") and record["status"] == "ok"
                    for row in record["listings"] if row.get("source") == "ats_discovery_public")
    except Exception as exc:
        logger.warning("Shared inventory unavailable (%s)", type(exc).__name__)
        return fetch_international_employer_jobs()
    missing = [spec for spec in boards if spec[1] not in current]
    if missing:
        rows.extend(fetch_international_employer_jobs(missing).to_dict("records"))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    from pipeline.core_supabase import get_service_client
    logging.basicConfig(level=logging.INFO)
    collect(get_service_client(), batch_id())
