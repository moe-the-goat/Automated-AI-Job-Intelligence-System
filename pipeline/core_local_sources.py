"""
CORE LOCAL SOURCES MODULE
-------------------------
Reusable collection of the Palestinian local-market job sources, extracted so
BOTH the single-user `local_companies.py` and the multi-user `multi_user_runner.py`
can pull local jobs from one shared implementation (no duplication, fixes apply
to both at once).

`collect_local_raw_jobs()` runs every local source and returns a flat list of
raw job dicts (un-filtered, un-AI'd) tagged with `source`:
    * Per-company ATS  (Greenhouse/Lever/Ashby/Workable/Workday + Jina fallback)
    * Per-company DDG  (LinkedIn posts + careers pages, via core_websearch)
    * Regional and per-company JobSpy (LinkedIn)
    * Public Telegram channels  (t.me/s web preview)
    * jobs.ps  (JSON-LD JobPosting)
Search links are checked before each partial snapshot.

The CALLER is responsible for: pipeline filtering (apply_pipeline_filters with
local=True), AI evaluation, dedup tracker, and delivery. This module only
GATHERS the raw local jobs.
"""

import os
import re
from pipeline import source_access
import time
from datetime import datetime, timezone, timedelta
from urllib.parse import urlparse

import pandas as pd
import requests

from pipeline.logging_setup import get_logger
from pipeline.local_registry import ADDITIONS, BOARDS, DISCOVERY, WATCH
from pipeline.run_mode import preview
from pipeline.core_match import posting_key, text
from pipeline.core_posting import clean_description, source_description
from pipeline.core_ats import (
    extract_linkedin_handle,
    get_jobs_for_company as get_ats_jobs,
    AtsCache,
    save_careers_cache,
)
from pipeline.url_validation import probe_urls_alive_batch, is_specific_job_url_like

logger = get_logger(__name__)


# Local lookback window (days) — wide on purpose; local postings are sparse, and
# the seen-jobs tracker prevents the overlap from producing duplicate emails.
LOCAL_LOOKBACK_DAYS = 7

# ATS APIs (Greenhouse/Lever/…) return EVERY open posting, including ones a
# company forgot to close — these still answer 200 so the dead-URL probe can't
# catch them. Drop ATS jobs whose date_posted is older than this so a stale
# listing (e.g. an Innotic role left up for months) never reaches the AI/email.
# A real local role rarely stays genuinely open past two months.
ATS_MAX_AGE_DAYS = 60

# Public Telegram job channels (read via t.me/s/<handle> — no login/token).
TELEGRAM_JOB_CHANNELS = [
    "fromcodetocareer",
]

# The Excel company lists at the repo root.
LOCAL_COMPANY_FILES = [
    "IT Companies - Nablus.xlsx",
    "IT Companies - Ramallah.xlsx",
]

# Correct only the audited workbook values. A newly supplied address wins.
# The old AppiaTech domain is parked. A shortened link and a general intake
# form are unsuitable for unattended extraction. Keep the firms searchable.
_CAREER_ADDRESSES = {
    "http://www.appiatech.com/jobs/": "",
    "shorturl.at/ECrpK": "https://homyt.com/en/join_show/11",
    "https://provision.ps/jobs/en": "https://provision.ps/en/careers",
    "https://www.adham.ps/jobs": "https://www.adham.ps/career",
    "https://www.iscosoft.com/1575160415781608159216101601.html": "https://iscosoft.com/careers",
    "https://join-us.kiitos-tech.com/": "https://www.kiitos.tech/careers",
    "https://www.freightos.com/departments": "https://www.freightos.com/careers/",
}


def extract_domain(url):
    """Extract the base domain from a URL (https://www.company.com/jobs -> company.com)."""
    if pd.isna(url) or not str(url).strip():
        return ""
    try:
        domain = urlparse(str(url)).netloc
        return domain.replace("www.", "")
    except Exception:
        return ""


# LinkedIn activity IDs are snowflake-like: the top ~41 bits encode a UNIX
# timestamp in MILLISECONDS. Right-shifting the 64-bit ID by 22 strips the low
# sequence bits and yields a millisecond timestamp.
# Verified: 7397959444342575104 >> 22 = 1763830509824 ms -> 2025-11-22 UTC.
_LINKEDIN_ACTIVITY_RE = re.compile(r"activity-(\d+)")
_LINKEDIN_HANDLE_RE = re.compile(r"^https://(?:[a-z0-9-]+\.)*linkedin\.com/posts/([a-z0-9-]+)(?:_|/)")


def linkedin_post_date(url):
    """Decode the post date from a LinkedIn activity URL. None if undecodable.

    BUG HISTORY: an earlier version treated the shifted value as seconds, which
    overflowed fromtimestamp() and made this always return None — so the date
    filter never fired and months-old posts slipped through. Fixed by /1000.
    """
    match = _LINKEDIN_ACTIVITY_RE.search(url or "")
    if not match:
        return None
    try:
        activity_id = int(match.group(1))
        ts_milliseconds = activity_id >> 22
        return datetime.fromtimestamp(ts_milliseconds / 1000, tz=timezone.utc)
    except (ValueError, OverflowError, OSError):
        return None


def linkedin_handle_matches(url, company_name):
    """True if the post URL's handle contains a meaningful chunk of the company
    name. Prevents DDG false positives where a generic first word (e.g.
    'Future') matches a totally unrelated post.
    """
    match = _LINKEDIN_HANDLE_RE.search((url or "").lower())
    if not match:
        return False
    handle = match.group(1)
    name_tokens = re.findall(r"[a-z]+", company_name.lower())
    return any(len(tok) >= 3 and tok in handle for tok in name_tokens)


def employer_search_hit(company, domain, url, title, body):
    """Do not assign every listing on a shared board to the searched company."""
    host = extract_domain(url).lower()
    domain = domain.lower().removeprefix("www.")
    if not domain or not (host == domain or host.endswith("." + domain)):
        return False
    if domain not in {"jobs.ps", "linkedin.com", "indeed.com", "bayt.com"}:
        return True
    words = re.findall(r"\w+", text(company).casefold())
    snippet = " ".join(re.findall(r"\w+", f"{title} {body}".casefold()))
    return bool(words and f" {' '.join(words)} " in f" {snippet} ")


def ddg_search_for_jobs(company_name, domain, linkedin_handle=None):
    """Search for recent job posts on LinkedIn and the company website.

    Uses `web_search` (Google Programmable Search when configured, else
    DuckDuckGo) so the local pipeline isn't reliant on IP-blockable scraping.
    Search individual posts, then check their author against the known handle.

    Moved here from local_companies.py (2026-06-14 cleanup) so the multi-user
    path no longer reaches into the legacy single-user entry point.
    """
    from pipeline.core_websearch import web_search, search_paused
    jobs_found = []
    if search_paused():
        return jobs_found

    short_name = company_name.split()[0] if len(company_name.split()) > 0 else company_name

    # 1. LinkedIn Posts (handle-precise when available, else name search).
    try:
        if linkedin_handle:
            q1 = f'site:linkedin.com/posts "{company_name}" (hiring OR vacancy OR "looking for" OR job)'
            logger.info("Searching LinkedIn Posts (handle '%s') for: %s...", linkedin_handle, company_name)
        else:
            q1 = f'site:linkedin.com/posts {short_name} (hiring OR vacancy OR "looking for" OR job)'
            logger.info("Searching LinkedIn Posts for: %s (using '%s')...", company_name, short_name)
        res1 = web_search(q1, max_results=3, timelimit="w") if source_access.permitted("linkedin") else []
        cutoff = datetime.now(timezone.utc) - timedelta(days=LOCAL_LOOKBACK_DAYS)
        for r in res1:
            title = r.get("title", "")
            body = r.get("body", "")
            link = r.get("href", "")

            # Require a REAL, DATEABLE post: no activity id -> not a post (skip);
            # older than the lookback -> skip.
            post_date = linkedin_post_date(link)
            if post_date is None:
                logger.info("Skipping non-post LinkedIn URL for %s: %s", company_name, link[:80])
                continue
            if post_date < cutoff:
                logger.info("Skipping old post for %s: posted %s", company_name, post_date.date())
                continue
            author = _LINKEDIN_HANDLE_RE.match(link.lower())
            matches = (author and author[1] == linkedin_handle.lower()) if linkedin_handle else (
                linkedin_handle_matches(link, company_name)
            )
            if not matches:
                logger.info("Skipping unrelated post for %s: handle mismatch (%s)", company_name, link[:80])
                continue

            jobs_found.append({
                "title": title[:120] if title else f"{company_name} — LinkedIn hiring post",
                "company": company_name,
                "location": "Local/Remote",
                "job_url": link,
                "description": body,
                "job_type": "fulltime",
                "source": "ddg_linkedin",
            })
    except Exception as e:
        logger.warning("DDG LinkedIn search failed for %s: %s", company_name, e)

    # 2. Company Website (require a SPECIFIC job-detail URL, not a landing page).
    if domain and not search_paused():
        try:
            qualifier = f'"{company_name}" ' if domain in {"jobs.ps", "linkedin.com", "indeed.com", "bayt.com"} else ""
            q2 = f"site:{domain} {qualifier}(hiring OR careers OR jobs OR vacancy)"
            logger.info("Searching Website (%s) for: %s...", domain, company_name)
            res2 = web_search(q2, max_results=3, timelimit="w")
            for r in res2:
                title = r.get("title", "")
                body = r.get("body", "")
                link = r.get("href", "")
                if not employer_search_hit(company_name, domain, link, title, body):
                    continue
                if not is_specific_job_url_like(link):
                    logger.info("Skipping non-specific URL for %s: %s", company_name, link[:80])
                    continue
                jobs_found.append({
                    "title": title[:120] if title else f"{company_name} — careers page listing",
                    "company": company_name,
                    "location": "Local/Remote",
                    "job_url": link,
                    "description": body,
                    "job_type": "fulltime",
                    "source": "ddg_website",
                })
        except Exception as e:
            logger.warning("DDG Website search failed for %s: %s", company_name, e)

    time.sleep(1)  # be nice to the search API
    return jobs_found


def is_linkedin_only_website(url):
    """True when a company's 'jobs website' is just a LinkedIn URL, not a real
    careers page.

    Entries like "Aurora Technologies" list a linkedin.com/company/... URL as
    their jobs website and have no scrapeable careers page. ATS detection fails,
    and the per-company DDG/website dance can then only ever return old or
    non-specific LinkedIn URLs — pure search noise (and captcha/429 hits) with
    zero usable jobs. Regional and company searches still cover these firms.
    """
    s = str(url or "").strip().lower()
    if not s or s == "nan":
        return False
    return "linkedin.com" in extract_domain(s)


def _parse_job_date(raw):
    """Best-effort parse of an ATS date_posted into an aware UTC datetime.

    ATS fetchers emit a mix of ISO-8601 (Greenhouse updated_at, Ashby,
    Workable) and date-only strings. Returns None when unparseable — the
    caller treats None as "unknown, keep" so a missing/odd date never silently
    drops a real job.
    """
    s = str(raw or "").strip()
    if not s:
        return None
    # Normalize a trailing Z to +00:00 for fromisoformat.
    iso = s.replace("Z", "+00:00")
    try:
        dt = datetime.fromisoformat(iso)
    except ValueError:
        # Fall back to a plain date (YYYY-MM-DD) prefix.
        try:
            dt = datetime.fromisoformat(s[:10])
        except ValueError:
            return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt


def drop_stale_ats_jobs(raw_jobs, max_age_days=ATS_MAX_AGE_DAYS):
    """Drop ATS-sourced jobs older than max_age_days by their date_posted.

    Only ATS rows (source startswith 'ats_') are aged out — they come from APIs
    that return every open posting including forgotten ones. A row with no
    parseable date is kept. An employer-verified, unexpired application
    deadline takes precedence over the age heuristic. Other sources
    (ddg/jobspy/telegram/jobs.ps) are recency-filtered upstream and untouched.
    """
    cutoff = datetime.now(timezone.utc).timestamp() - max_age_days * 86400
    before = len(raw_jobs)
    kept = []
    dropped = 0
    for j in raw_jobs:
        if str(j.get("source", "")).startswith("ats_"):
            if j.get("source") == "ats_employer_site" and j.get("valid_through"):
                from zoneinfo import ZoneInfo
                today = datetime.now(ZoneInfo("Asia/Jerusalem")).date()
                close = _parse_job_date(j["valid_through"])
                if close and close.date() >= today:
                    kept.append(j)
                else:
                    dropped += 1
                continue
            dt = _parse_job_date(j.get("date_posted"))
            if dt is not None and dt.timestamp() < cutoff:
                dropped += 1
                continue
        kept.append(j)
    if dropped:
        logger.info(
            "Stale-ATS filter: dropped %d expired or older job(s), age limit %d days (of %d).",
            dropped, max_age_days, before,
        )
    return kept


def load_local_companies():
    """Load all companies from the Excel files, normalizing column casing.

    The two sheets differ in casing (`LinkedIn Profile` vs `LinkedIn profile`,
    `Jobs Website` vs `Jobs website`), so we lower-case the headers.
    """
    dfs = []
    for f in LOCAL_COMPANY_FILES:
        if os.path.exists(f):
            try:
                df = pd.read_excel(f)
                df.columns = [str(c).strip().lower() for c in df.columns]
                dfs.append(df)
            except Exception as e:
                logger.warning("Error loading %s: %s", f, e)
    frame = pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame()
    if "jobs website" in frame:
        addresses = frame["jobs website"].fillna("").astype(str).str.strip()
        frame["jobs website"] = addresses.replace(_CAREER_ADDRESSES).mask(
            addresses.str.startswith("https://forms.monday.com/forms/"), "")
        replacements = {name.casefold(): url for name, url in BOARDS.items()}
        defaults = frame["company name"].map(lambda name: replacements.get(text(name).casefold(), ""))
        frame["jobs website"] = frame["jobs website"].mask(addresses.eq(""), defaults)
    names = {text(name).casefold() for name in frame.get("company name", [])}
    extra = [{"company name": name, "jobs website": url}
             for name, url in ADDITIONS.items() if name.casefold() not in names]
    return pd.concat([frame, pd.DataFrame(extra)], ignore_index=True)


def _local_company_matches(expected, actual):
    expected = " ".join(re.findall(r"\w+", text(expected).casefold()))
    actual = " ".join(re.findall(r"\w+", text(actual).casefold()))
    if not expected or not actual:
        return False
    shorter, longer = sorted((expected, actual), key=len)
    return shorter == longer or (len(shorter) >= 4 and longer.startswith(shorter + " "))


_NVIDIA_HOST = "https://nvidia.wd5.myworkdayjobs.com"
_NVIDIA_SITE = "NVIDIAExternalCareerSite"
_NVIDIA_API = f"{_NVIDIA_HOST}/wday/cxs/nvidia/{_NVIDIA_SITE}"


def _nvidia_posting(info, path):
    """Workday summaries can say '3 Locations'. Trust only verified details."""
    url = f"{_NVIDIA_HOST}/{_NVIDIA_SITE}{path}"
    if not isinstance(info, dict) or info.get("posted") is not True or info.get("canApply") is not True:
        return None
    req = text(info.get("jobReqId"))
    if (not re.fullmatch(r"JR[0-9]+", req) or not re.search(rf"_{req}(?:-[0-9]+)?$", path)
            or posting_key(info.get("externalUrl")) != url):
        return None
    country = info.get("country")
    location = text(info.get("location"))
    if (not isinstance(country, dict) or country.get("descriptor") != "Palestine"
            or not location.startswith("Palestine, ")):
        return None
    # Workday has one application per requisition, even when a syndicated
    # board lists Rawabi, Nablus and Hebron as separate jobs.
    alternatives = info.get("additionalLocations")
    if isinstance(alternatives, list):
        location = " / ".join(dict.fromkeys([location] + [
            place for place in alternatives if isinstance(place, str)
            and re.fullmatch(r"Palestine, [\w .'-]{2,60}", place)
        ]))
    date = _parse_job_date(info.get("startDate"))
    now = datetime.now(timezone.utc)
    if not date or not now - timedelta(days=ATS_MAX_AGE_DAYS) <= date <= now:
        return None
    row = {
        "company": "NVIDIA", "title": text(info.get("title")), "job_url": url,
        "location": location, "source": "ats_nvidia", "date_posted": date.isoformat(),
        "description": clean_description(info.get("jobDescription")), "description_completeness": "full",
        "job_type": {"Full time": "fulltime", "Part time": "parttime"}.get(info.get("timeType"), ""),
    }
    return row if row["title"] and source_description(row).quality == "source" else None


def _nvidia_palestine_jobs():
    """One public country search and at most ten first-party requisitions."""
    deadline = time.monotonic() + 20
    try:
        response = requests.post(
            _NVIDIA_API + "/jobs", timeout=(3, 5), allow_redirects=False,
            json={"appliedFacets": {}, "offset": 0, "limit": 20, "searchText": "Palestine"},
        )
        if response.status_code != 200:
            logger.warning("NVIDIA listings: HTTP %d", response.status_code)
            return []
        data = response.json()
    except (requests.RequestException, ValueError) as exc:
        logger.warning("NVIDIA search failed: %s", type(exc).__name__)
        return []
    if not isinstance(data, dict) or not isinstance(data.get("jobPostings"), list):
        return []
    jobs, seen = [], set()
    from pipeline.core_match import EARLY_CAREER
    listings = [item for item in data["jobPostings"][:20] if isinstance(item, dict)]
    # Reserve up to three checks for early career openings hidden behind the cap.
    priority = [item for item in listings if EARLY_CAREER.search(text(item.get("title")))
                and re.search(r"\b(?:software|data|developer|engineer|firmware|security|automation|qa|ai|ml)\b",
                              text(item.get("title")), re.I)][:3]
    for listing in priority + listings:
        if len(seen) >= 10:
            break
        if time.monotonic() >= deadline:
            break
        path = text(listing.get("externalPath")) if isinstance(listing, dict) else ""
        if path in seen or not re.fullmatch(r"/job/[\w-]+/[\w-]+_JR[0-9]+(?:-[0-9]+)?", path):
            continue
        seen.add(path)
        try:
            detail = requests.get(_NVIDIA_API + path, timeout=(3, 5), allow_redirects=False)
            if detail.status_code in {401, 403, 429}:
                logger.warning("NVIDIA detail: HTTP %d, stopping.", detail.status_code)
                break
            if detail.status_code != 200:
                continue
            payload = detail.json()
            row = _nvidia_posting(payload.get("jobPostingInfo"), path) if isinstance(payload, dict) else None
            if row:
                jobs.append(row)
        except (requests.RequestException, ValueError, TypeError) as exc:
            logger.warning("NVIDIA detail failed: %s", type(exc).__name__)
    return jobs


_LOCAL_AREA = re.compile(
    r"(?:^|,\s*)(?:west bank|gaza strip|palestinian territories|state of palestine|palestine)$"
    r"|^(?:ramallah|nablus|rawabi|gaza city)$", re.I,
)


def _regional_linkedin_jobs(search, lookback_days, *, nvidia_fallback=False, deadline=None):
    """Discover employers outside the spreadsheets. LinkedIn sometimes resolves
    'State of Palestine' to Iowa, so always verify the result's actual area."""
    jobs = {}
    queries = [("Ramallah", "software"), ("Ramallah", "data"), ("Gaza Strip", "software"),
               ("Nablus", "software"), ("Ramallah", "internship"), ("Ramallah", "machine learning")]
    if nvidia_fallback:
        queries.append(("Ramallah", "NVIDIA"))
    for location, term in queries:
        if deadline is not None and time.monotonic() >= deadline:
            break
        try:
            results = search(
                site_name=["linkedin"], search_term=term, location=location,
                distance=100, results_wanted=10, hours_old=(30 if term == "NVIDIA" else lookback_days) * 24,
            )
            for row in results.to_dict("records"):
                if term == "NVIDIA" and text(row.get("company")).casefold() != "nvidia":
                    continue
                url = text(row.get("job_url"))
                if url and _LOCAL_AREA.search(text(row.get("location"))):
                    jobs.setdefault(url, {**row, "source": "linkedin_regional"})
        except Exception as exc:
            logger.warning("Regional LinkedIn search failed for %s: %s", location, type(exc).__name__)
    return list(jobs.values())


# Separate launch budgets. A slow third-party search cannot starve the
# first-party sweep. The outer deadline still applies across all three passes.
_EMPLOYER_SECONDS = 660
_COMPANY_SEARCH_SECONDS = 135
_WEB_SECONDS = 100


def _rotate(rows, day):
    """Move the starting point daily, including when a run times out."""
    if not rows:
        return []
    # A fractional stride spreads consecutive days across either spreadsheet
    # without requiring shared mutable state or a persistent preview cache.
    start = int((day * 0.61803398875 % 1) * len(rows))
    return rows[start:] + rows[:start]


def _live_search_hit(job):
    """Keep only a positive response for the exact link, not a login redirect."""
    url = text(job.get("job_url"))
    if not url.startswith("https://") or not posting_key(url) or not source_access.can_read(url):
        return False
    try:
        return 200 <= requests.head(url, timeout=4, allow_redirects=False).status_code < 300
    except requests.RequestException:
        return False


def _collect_companies(frame, gemini_key, lookback_days, deadline, raw_jobs, stats, save_progress):
    from pipeline.core_websearch import search_paused

    day = datetime.now(timezone.utc).date().toordinal()
    companies = []
    sites = {}
    domains = []
    pending = []
    for item in frame.to_dict("records"):
        name = text(item.get("company name"))
        if not name:
            continue
        website = text(item.get("jobs website"))
        domain = extract_domain(website).casefold()
        # Shared boards are handled at source level. Don't send a blocked
        # jobs.ps page back through alternate per-company fetch paths.
        hosted = domain == "jobs.ps" or domain.endswith(".jobs.ps")
        if hosted:
            domain = ""
        companies.append((name, domain, text(item.get("linkedin profile"))))
        if name in DISCOVERY and (hosted or not website or website == BOARDS.get(name)):
            domains.append((name, DISCOVERY[name]))
        elif not website and name in WATCH:
            pending.append((name, WATCH[name]))
        if domain and not is_linkedin_only_website(website):
            sites.setdefault(website, name)

    tried = searches = web = verified = stops = 0
    ats_cache = AtsCache()
    stage_end = min(deadline, time.monotonic() + _EMPLOYER_SECONDS)
    from pipeline.palestine_employers import DIRECT, MONITORS
    ordered_sites = _rotate(list(sites.items()), day)
    # Protect deterministic boards against slow general-purpose extraction.
    ordered_sites.sort(key=lambda item: item[0] not in DIRECT and item[0] not in MONITORS)
    for website, name in ordered_sites:
        if time.monotonic() >= stage_end:
            stops += 1
            break
        tried += 1
        health = {}
        try:
            jobs = get_ats_jobs(name, website, cache=ats_cache, gemini_api_key=gemini_key,
                                jina_fallback=bool(gemini_key), health=health)
        except Exception as exc:
            logger.warning("Employer listing failure: %s", type(exc).__name__)
            continue
        if health:
            stats.setdefault("board_health", {})[extract_domain(website)] = health
        if jobs and any(job.get("source") in {"careers_summary", "careers_page"} for job in jobs):
            from pipeline.core_posting import source_description, supported_posting
            full = sum(source_description(job).quality == "source" for job in jobs)
            unresolved = sum(source_description(job).quality != "source" and (
                job.get("source") == "careers_page" or not supported_posting(job.get("job_url") or ""))
                for job in jobs)
            logger.info("Careers coverage %s: %d listings, %d full, %d unsupported.",
                        extract_domain(website), len(jobs), full, unresolved)
        if jobs:
            for job in jobs:
                job.setdefault("source", "ats_api")
            raw_jobs.extend(jobs)
            stats["ats_jobs"] += len(jobs)
            save_progress()
    if not preview.get():
        ats_cache.save()
        save_careers_cache()

    known = {posting_key(job.get("job_url")) for job in raw_jobs}
    # Reserve a bounded portion of existing web time for sites without
    # a board. Give employer domains first use before aggregator searches.
    web_start = time.monotonic()
    if domains or pending:
        from pipeline.palestine_employers import discover
        try:
            # Use spare time for one dormant host, keeping the same search
            # budget and giving established employer sites first priority.
            sites_to_search = _rotate(domains, day)[:6] + _rotate(pending, day)[:1]
            direct = discover(sites_to_search, min(deadline, web_start + 40), known)
        except Exception as exc:
            logger.warning("Domain discovery unavailable (%s)", type(exc).__name__)
            direct = []
        if direct:
            raw_jobs.extend(direct)
            stats["ddg_jobs"] += len(direct)
            save_progress()
    remaining_web = max(0, _WEB_SECONDS - (time.monotonic() - web_start))
    stage_end = min(deadline, time.monotonic() + _COMPANY_SEARCH_SECONDS)
    # Stop after repeated empty queries, even when the search library
    # masks provider errors. Every company gets a turn over time.
    empty = 0
    ordered = _rotate(companies, day)
    for name, _, _ in ordered:
        if not source_access.permitted("linkedin"):
            break
        if time.monotonic() >= stage_end or empty >= 8:
            stops += 1
            break
        searches += 1
        try:
            from jobspy import scrape_jobs
            results = scrape_jobs(site_name=["linkedin"], search_term=name, location="Ramallah",
                                  distance=100, results_wanted=5, hours_old=lookback_days * 24)
            additions = []
            for row in results.to_dict("records"):
                url = posting_key(row.get("job_url"))
                if url and url not in known and _local_company_matches(name, row.get("company")):
                    additions.append(row)
                    known.add(url)
        except Exception as exc:
            logger.warning("Company search failure: %s", type(exc).__name__)
            empty += 1
            continue
        if additions:
            empty = 0
            raw_jobs.extend(additions)
            stats["jobspy_jobs"] += len(additions)
            save_progress()
        else:
            empty += 1

    stage_end = min(deadline, time.monotonic() + remaining_web)
    empty = 0
    for name, domain, linkedin in ordered:
        if domain == "linkedin.com" or domain.endswith(".linkedin.com"):
            continue
        if time.monotonic() >= stage_end or empty >= 6 or search_paused():
            stops += 1
            break
        web += 1
        try:
            results = ddg_search_for_jobs(name, domain, linkedin_handle=extract_linkedin_handle(linkedin))
        except Exception as exc:
            logger.warning("Company web search failure: %s", type(exc).__name__)
            empty += 1
            continue
        additions = []
        for job in results:
            if time.monotonic() >= stage_end:
                break
            url = posting_key(job.get("job_url"))
            if url and url not in known and _live_search_hit(job):
                additions.append(job)
                known.add(url)
        if additions:
            empty = 0
            verified += len(additions)
            raw_jobs.extend(additions)
            stats["ddg_jobs"] += len(additions)
            save_progress()
        else:
            empty += 1

    logger.info("Local coverage: %d/%d employer sites, %d company searches, %d web searches, "
                "%d verified links, %d budget stops.", tried, len(sites), searches, web, verified, stops)


def collect_local_raw_jobs(*, gemini_key=None, lookback_days=LOCAL_LOOKBACK_DAYS, checkpoint=None):
    """Gather raw local-market jobs from every local source. Returns a list of dicts.

    Pure gathering — no filtering, AI, or delivery. Never raises: each source is
    individually try/except'd so one dead source can't stop the rest. `gemini_key`
    enables the ATS Jina-extraction fallback (optional).

    Returns (raw_jobs, stats) where stats has per-source counts for logging.
    """
    # The shared workflow has a 25-minute hard stop. Leave time for an
    # in-flight HTTP request, cache writes and the final snapshot.
    deadline = time.monotonic() + 21 * 60
    raw_jobs = []
    stats = {"ats_jobs": 0, "ddg_jobs": 0, "jobspy_jobs": 0, "telegram_jobs": 0, "jobsps_jobs": 0}

    def save_progress():
        if checkpoint is not None:
            # Search hits enter raw_jobs only after their own live-link check.
            checkpoint(drop_stale_ats_jobs(raw_jobs))

    # Public Telegram channels.
    if TELEGRAM_JOB_CHANNELS:
        try:
            from pipeline.core_telegram import fetch_telegram_jobs
            tg_jobs = fetch_telegram_jobs(TELEGRAM_JOB_CHANNELS, lookback_days=lookback_days)
            if tg_jobs:
                logger.info("Telegram channels contributed %d post(s).", len(tg_jobs))
                stats["telegram_jobs"] = len(tg_jobs)
                raw_jobs.extend(tg_jobs)
                save_progress()
        except Exception as e:
            logger.warning("Telegram sweep failed: %s", e)

    companies_df = load_local_companies()
    # All Jobs.ps routes share a single JSON-LD detail budget and denial state.
    try:
        from pipeline.core_jobsps import employer_profiles, fetch_jobsps_jobs
        health = {}
        profiles = employer_profiles(companies_df.to_dict("records"))
        jobsps = fetch_jobsps_jobs(lookback_days=lookback_days, include_rss=True,
                                   profiles=profiles, health=health)
        stats.setdefault("board_health", {})["jobs.ps"] = health
        if jobsps:
            logger.info("jobs.ps contributed %d job(s).", len(jobsps))
            stats["jobsps_jobs"] = len(jobsps)
            raw_jobs.extend(jobsps)
            save_progress()
    except Exception as e:
        logger.warning("jobs.ps sweep failed: %s", e)

    # Independent technology boards can still work when Jobs.ps denies access.
    try:
        from pipeline.core_palestine_boards import fetch_palestine_board_jobs
        board_jobs = fetch_palestine_board_jobs(lookback_days)
        if board_jobs:
            stats["other_boards"] = len(board_jobs)
            raw_jobs.extend(board_jobs)
            save_progress()
    except Exception as exc:
        logger.warning("Palestinian board sweep unavailable: %s", type(exc).__name__)

    try:
        from pipeline.dooz import fetch_dooz
        bulletins = fetch_dooz(lookback_days)
        if bulletins:
            stats["dooz"] = len(bulletins)
            raw_jobs.extend(bulletins)
            save_progress()
    except Exception as exc:
        logger.warning("Dooz unavailable: %s", type(exc).__name__)

    # Independent employer coverage remains available during board outages.
    direct = []
    try:
        direct = _nvidia_palestine_jobs()
        logger.info("NVIDIA contributed %d verified Palestinian posting(s).", len(direct))
        if direct:
            stats["ats_jobs"] += len(direct)
            raw_jobs.extend(direct)
            save_progress()
    except Exception as exc:
        logger.warning("NVIDIA feed unavailable: %s", type(exc).__name__)

    try:
        from jobspy import scrape_jobs
        regional = _regional_linkedin_jobs(
            scrape_jobs, lookback_days, nvidia_fallback=not direct,
            deadline=min(deadline, time.monotonic() + 120),
        ) if source_access.permitted("linkedin") else []
        logger.info("Regional LinkedIn contributed %d distinct listing(s).", len(regional))
        if regional:
            stats["jobspy_jobs"] += len(regional)
            raw_jobs.extend(regional)
            save_progress()
    except Exception as exc:
        logger.warning("Regional LinkedIn unavailable: %s", type(exc).__name__)

    if companies_df.empty:
        logger.warning("No local companies loaded — skipping per-company sources.")
    else:
        _collect_companies(companies_df, gemini_key, lookback_days, deadline, raw_jobs, stats, save_progress)

    raw_jobs = drop_stale_ats_jobs(raw_jobs)
    return raw_jobs, stats


def drop_dead_ddg_urls(raw_jobs):
    """HEAD-probe DDG-sourced URLs and drop the dead ones. Returns filtered list.

    Only DDG rows (source startswith 'ddg_') are probed — ATS/JobSpy/Telegram/
    jobs.ps come from live endpoints or are already recency-filtered. Unprobed
    entries default to kept.
    """
    def _is_ddg(j):
        return str(j.get("source", "")).startswith("ddg_")

    ddg_urls = [j.get("job_url") for j in raw_jobs if _is_ddg(j) and source_access.can_read(j.get("job_url"))]
    if not ddg_urls:
        return raw_jobs

    unique_urls = list(set(ddg_urls))
    logger.info("Verifying %d DDG-sourced URL(s) via HEAD probe...", len(unique_urls))
    alive_map = probe_urls_alive_batch(unique_urls)
    before = len(raw_jobs)
    kept = [
        j for j in raw_jobs
        if not _is_ddg(j) or alive_map.get(j.get("job_url"), True)
    ]
    dropped = before - len(kept)
    if dropped:
        logger.info("Ghost-listing filter: dropped %d dead URL(s).", dropped)
    return kept
