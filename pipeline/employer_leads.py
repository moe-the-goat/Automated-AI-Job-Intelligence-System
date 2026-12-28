"""Qualify public employer boards independently of search learning and user profiles."""
from datetime import datetime, timedelta, timezone
import logging
import re
from time import monotonic
from itertools import islice

from pipeline import board_watch, core_websearch
from pipeline.core_match import EARLY_CAREER, classify_posting_location, posting_key, text
from pipeline.core_match import employer_slug as _slug
from pipeline.core_posting import ProbeBudget, _same_company, source_description
from pipeline.employer_discovery import _opening, board_link
from pipeline.run_mode import preview

log = logging.getLogger(__name__)
_NAME = re.compile(r"[\w][\w &.'’()+,-]{2,99}")
_UNKNOWN = {"unknown", "confidential", "company", "anonymous", "confidentialcompany", "nan", "none"}


def _hint(value):
    match = board_watch._TENANT.fullmatch(text(value))
    if match and ".." not in value:
        return match.groups()


def capture(leads, rows):
    """Allowlist the source, employer display name and optionally a public tenant ID."""
    for row in rows:
        site = (text(row.get("site")) or text(row.get("source"))).casefold()
        url = posting_key(row.get("job_url"))
        if not ((site in {"linkedin", "linkedin_regional"}
                 and re.fullmatch(r"https://www\.linkedin\.com/jobs/view/\d+", url))
                or (site == "indeed" and re.fullmatch(r"https://www\.indeed\.com/viewjob\?jk=\w+", url))
                or (site == "jobs_ps" and re.fullmatch(r"https://www\.jobs\.ps/(?:en/)?jobs/[\w-]+-\d+", url))):
            continue
        name = " ".join(text(row.get("company")).split())
        slug = _slug(name)
        # Expanding '&' to 'and' can overflow the database limit even for
        # valid display names. A single invalid key rejects the entire batch.
        if (not _NAME.fullmatch(name) or not 3 <= len(slug) <= 100
                or slug in _UNKNOWN or not any(c.isalpha() for c in slug)):
            continue
        seed = (board_link(row.get("job_url_direct")) or board_link(row.get("company_url_direct"))
                or _hint(row.get("employer_board_hint")))
        if slug not in leads or seed:
            leads[slug] = dict(slug=slug, company=name, hint=":".join(seed) if seed else None)


def _registered():
    from pipeline.core_search import employer_boards
    from pipeline.local_registry import BOARDS, ADDITIONS
    names = {_slug(value) for _, token, company in employer_boards() for value in (token, company)}
    names.update(_slug(value) for value in (*BOARDS, *ADDITIONS, "NVIDIA", "Deloitte", "DoorDash",
                                             "Sony Interactive Entertainment", "Next Dynamic"))
    return names


def enqueue(client, leads):
    if not leads or preview.get() or client is None:
        return
    try:
        known = _registered()
        items = [item for slug, item in leads.items() if slug not in known]
        for start in range(0, len(items), 100):
            group = items[start:start+100]
            client.table("employer_leads").upsert(group, on_conflict="slug", ignore_duplicates=True).execute()
            # A later posting can supply a tenant that an earlier one lacked.
            for item in group:
                if item["hint"]:
                    client.table("employer_leads").update({"hint": item["hint"]}).eq(
                        "slug", item["slug"]).is_("hint", "null").execute()
    except Exception as exc:
        log.warning("Employer lead collection unavailable (%s)", type(exc).__name__)


def _resolve(name, hint):
    seed = _hint(hint)
    if seed:
        yield seed
    # Use only the free provider. Search results identify possible boards.
    # Never follow a result URL, a redirect or an arbitrary employer domain.
    hits = core_websearch._ddg_search(
        f'"{name}" careers (site:job-boards.greenhouse.io OR site:jobs.ashbyhq.com OR site:jobs.lever.co)',
        max_results=6, timelimit=None)
    seen = {seed}
    for hit in hits:
        found = board_link(hit.get("href"))
        if found and found not in seen:
            seen.add(found)
            yield found
    # A name-only lead may have no indexed result. Use the public board
    # slug only as a candidate, never as proof of the organization.
    slug = _slug(name)
    if re.fullmatch("[a-z0-9]{3,80}", slug):
        for vendor in ("greenhouse", "ashby"):
            if (vendor, slug) not in seen:
                yield vendor, slug


def _proof(company, vendor, token, item):
    if item.get("isListed") is False:
        return False
    if vendor == "greenhouse":
        return _same_company(text(item.get("company_name")), company)
    # Ashby and Lever lack an organization field. Require both the exact
    # tenant and a statement naming the employer in its own listing.
    if _slug(token) != _slug(company):
        return False
    body = text(item.get("descriptionPlain")) or text(item.get("description"))
    return bool(re.search(r"(?<!\w)" + re.escape(company) + r"(?!\w)", body, re.I))


def qualifying(company, seed, budget, now):
    """A company earns monitoring from current posting evidence only."""
    vendor, token = seed
    if vendor != "greenhouse" and _slug(token) != _slug(company):
        return []
    rows = board_watch._read(vendor, token, budget,
                             verify=lambda item: _proof(company, vendor, token, item))
    accepted = []
    for row in rows:
        when = datetime.fromisoformat(row["date_posted"].replace("Z", "+00:00"))
        if not now - timedelta(days=30) <= when <= now:
            continue
        role = _opening(dict(row, company=company))
        if not role:
            continue
        body = source_description(role).body
        state, _, route = classify_posting_location(role, body, "Palestine")
        if route == "remote" and row.get("is_remote") is False:
            continue
        if state == "eligible" and route in {"local", "remote"}:
            accepted.append(role)
    accepted.sort(key=lambda r: (now - datetime.fromisoformat(r["date_posted"].replace("Z", "+00:00"))
                                 > timedelta(hours=72), not EARLY_CAREER.search(r["title"])))
    return accepted[:12]


def _publish(client, batch, now, key, roles):
    from pipeline.employer_inventory import public_listings
    client.rpc("observe_employer_board", dict(
        p_board=key, p_batch=batch, p_at=now.isoformat(), p_status="ok",
        p_retry=None, p_digest=None, p_rows=public_listings(roles))).execute()


def monitor(client, batch, prior, *, now=None):
    """Refresh existing subscriptions and verify a bounded set of candidates once per batch."""
    if preview.get() or not batch:
        return
    now = now or datetime.now(timezone.utc)
    deadline = monotonic() + 28
    budget = ProbeBudget(client)
    known = _registered()
    active = []
    for key in sorted(prior):
        parts = key.split(":", 3)
        if len(parts) != 4 or parts[0] != "auto":
            continue
        name = parts[3]
        seed = _hint(":".join(parts[1:3]))
        if seed and _NAME.fullmatch(name) and _slug(name) not in known:
            active.append((key, seed, name))
    # Cover a full page per day even for users on a fixed schedule.
    # Shift the starting board each sweep in case the deadline truncates a page.
    page = 12
    sweep, start = divmod((now.toordinal() + now.hour // 6) * page, max(1, len(active)))
    window = (active[start:] + active[:start])[:page]
    offset = sweep % max(1, len(window))
    for key, seed, name in window[offset:] + window[:offset]:
        if monotonic() >= deadline - 10:
            break
        try:
            roles = qualifying(name, seed, budget, now)
            # Never copy an old batch on outage or closure. A board without
            # evidence ages out under the shared inventory retention policy.
            if roles:
                _publish(client, batch, now, key, roles)
        except Exception as exc:
            log.warning("Employer refresh unavailable (%s)", type(exc).__name__)
    try:
        table = client.table("employer_leads")
        table.delete().lt("created_at", (now - timedelta(days=7)).isoformat()).execute()
        pending = table.select("slug,company,hint").lte("retry_at", now.isoformat()).order(
            "retry_at").order("slug").limit(6).execute().data
        known.update(_slug(name) for _, _, name in active)
        for lead in pending:
            if monotonic() >= deadline:
                break
            slug, name = lead["slug"], lead["company"]
            if not _NAME.fullmatch(name) or _slug(name) != slug or slug in known:
                table.delete().eq("slug", slug).execute()
                continue
            try:
                for seed in islice(_resolve(name, lead.get("hint")), 2):
                    if monotonic() >= deadline:
                        break
                    roles = qualifying(name, seed, budget, now)
                    if roles:
                        _publish(client, batch, now, "auto:" + ":".join(seed) + ":" + name, roles)
                        known.add(slug)
                        break
            except Exception as exc:
                log.info("Employer proof unavailable (%s)", type(exc).__name__)
            if slug in known:
                table.delete().eq("slug", slug).execute()
            else:
                table.update({"retry_at": (now + timedelta(days=1)).isoformat()}).eq("slug", slug).execute()
    except Exception as exc:
        log.warning("Temporary employer queue unavailable (%s)", type(exc).__name__)
