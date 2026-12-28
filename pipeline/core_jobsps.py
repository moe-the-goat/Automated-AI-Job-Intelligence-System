"""
CORE JOBS.PS MODULE
-------------------
Reads jobs from jobs.ps — the main general Palestinian job board — using the
JSON-LD `JobPosting` structured data each detail page embeds (the same schema
Google Jobs consumes). That's the gold-standard source: stable, machine-readable
title/company/location/description/dates, no fragile HTML scraping.

Flow:
  1. Read the IT category and recent jobs, deduplicating by listing ID.
  2. Fetch each detail page, parse its <script type="application/ld+json">
     JobPosting block into a normalized job dict.

jobs.ps is a GENERAL board (heavy on NGO/admin/finance, some tech), so we pull a
healthy batch and let the existing filters + AI verdict separate tech from the
rest. Runs through the LOCAL filter path (Arabic-safe) like the other local
sources.

Output schema (matches the pipeline):
    {title, company, location, job_url, description, job_type, source, date_posted}

Never raises into the pipeline — a dead page or a malformed JSON-LD block is
logged and skipped so one bad listing can't stop the run.
"""

import re
import time
import xml.etree.ElementTree as ET
from urllib.parse import unquote, urlsplit
from datetime import datetime, timezone, timedelta
from typing import List, Dict, Optional

import requests
from bs4 import BeautifulSoup
from pipeline.board_health import BoardHealth
from pipeline.core_match import is_internship, text
from pipeline.local_registry import BOARDS, HOSTED, PROFILE_NAMES
from pipeline.region_weighting import matches_career_path
from pipeline.core_posting import (
    _same_company, clean_description, job_postings, posting_expired, posting_records_for_url, source_description,
)

from pipeline.logging_setup import get_logger

logger = get_logger(__name__)


BASE = "https://www.jobs.ps"
LISTINGS_URL = f"{BASE}/en/categories/it-jobs"
LATEST_URL = f"{BASE}/en/jobs/latest"
RSS_FEEDS = tuple(f"{BASE}/en/rss/jobs/{slug}-jobs" for slug in ("ramallah", "nablus", "AI-Big-Data"))
USER_AGENT = "JobAlerts/1.0"
HTTP_TIMEOUT = 8
BOARD_SECONDS = 60

_DETAIL_RE = re.compile(r"/(?:en/)?jobs/[\w-]+-([0-9]+)/?")


def _detail_links(links):
    seen = {}
    for link in links:
        try:
            parts = urlsplit(link)
        except ValueError:
            continue
        if parts.scheme not in {"", "http", "https"} or parts.netloc.lower() not in {"", "www.jobs.ps", "jobs.ps"}:
            continue
        path = unquote(parts.path)
        match = _DETAIL_RE.fullmatch(path)
        if match:
            seen.setdefault(match[1], BASE + path.rstrip("/"))
    return list(seen.values())


def extract_detail_urls(listings_html: str) -> List[str]:
    anchors = BeautifulSoup(listings_html or "", "html.parser").select("a[href]")
    return _detail_links(link["href"] for link in anchors)


def extract_feed_urls(xml):
    """RSS snippets are discovery only. Detail pages establish dates and fit."""
    return _feed_links(xml) or []


def _feed_links(xml):
    """A valid empty channel differs from an unknown or changed feed layout."""
    if len(xml) > 2_000_000 or "<!DOCTYPE" in xml:
        return None
    try:
        root = ET.fromstring(xml)
    except ET.ParseError:
        return None
    if root.tag != "rss" or root.find("channel") is None:
        return None
    items = root.findall("./channel/item")
    urls = _detail_links((item.findtext("link") or "").strip() for item in items)
    return None if items and not urls else urls


def _slug_title(url):
    return url.rsplit("/", 1)[-1].rsplit("-", 1)[0].replace("-", " ")


def _tech_slug(url):
    title = _slug_title(url)
    return matches_career_path(title) or re.search(
        r"\b(?:ict|cybersecurity|it support|software|devops|مطور|مبرمج|برمجيات|تكنولوجيا معلومات|علم البيانات|تحليل البيانات|تعلم الآلة|الذكاء الاصطناعي|هندسة البرمجيات)\b",
        title, re.I,
    ) is not None


def _detail_priority(url):
    """Spend scarce detail requests on early-career tech first, never sales internships."""
    if not _tech_slug(url):
        return 2
    early = re.search(
        r"\b(?:junior|entry level|intern(?:ship)?|graduate|trainee|متدرب(?:ة)?|تدريب|مبتدئ|حديث التخرج)\b",
        _slug_title(url), re.I,
    )
    return 0 if early else 1


def _location_str(job_location) -> str:
    """Flatten the JSON-LD jobLocation (list/dict) into a readable string."""
    loc = job_location
    if isinstance(loc, list):
        loc = loc[0] if loc else None
    if isinstance(loc, dict):
        addr = loc.get("address")
        if isinstance(addr, dict):
            parts = [addr.get("addressLocality"), addr.get("addressRegion"),
                     addr.get("addressCountry")]
            # Jobs.ps puts the telephone code in the region field and adds
            # its country to the generic "Remote Jobs" category. Neither
            # identifies where an employer accepts remote applicants.
            if parts[1] == "00970":
                parts[1] = ""
            if str(parts[0]).strip().casefold() == "remote jobs":
                return "Remote"
            joined = ", ".join(p for p in parts if p and isinstance(p, str))
            if joined:
                return joined
        if loc.get("name"):
            return str(loc["name"])
    return "Palestine"


def parse_jobposting_ld(detail_html: str, url: str, lookback_days: int,
                        now: Optional[datetime] = None, *, expected_id=None, source="jobs_ps",
                        counts=None) -> Optional[Dict]:
    """Parse one detail page's JSON-LD JobPosting into a job dict, or None.

    Returns None when there's no JobPosting block, it's malformed, or the post
    is older than the lookback window.
    """
    now = now or datetime.now(timezone.utc)
    cutoff = now - timedelta(days=lookback_days)

    def skip(reason):
        if counts is not None:
            counts[reason] += 1
        return None

    page = BeautifulSoup(detail_html or "", "html.parser")
    records = list(job_postings(page))
    matches = posting_records_for_url(records, url)
    if len(matches) != 1:
        return skip("unsupported")
    posting = matches[0]
    if expected_id is not None:
        identifier = posting.get("identifier")
        if not isinstance(identifier, dict) or str(identifier.get("value")) != str(expected_id):
            return None
    if posting_expired(posting.get("validThrough"), now):
        return skip("expired")

    # Recency from datePosted (date-only or full ISO).
    date_posted = posting.get("datePosted") or ""
    post_dt = None
    if date_posted:
        try:
            post_dt = datetime.fromisoformat(str(date_posted).replace("Z", "+00:00"))
            if post_dt.tzinfo is None:
                post_dt = post_dt.replace(tzinfo=timezone.utc)
        except ValueError:
            post_dt = None
    if post_dt and post_dt < cutoff:
        return skip("stale")
    if expected_id is not None and (post_dt is None or post_dt > now):
        return None

    title = str(posting.get("title") or "").strip()
    if not title:
        return skip("unsupported")
    company = ""
    org = posting.get("hiringOrganization")
    if isinstance(org, dict):
        company = str(org.get("name", "")).strip()

    description = clean_description(posting.get("description"))
    emp = posting.get("employmentType")
    employment = emp if isinstance(emp, list) else [emp]
    employment = " ".join(str(entry or "") for entry in employment).lower()
    if is_internship({"title": title, "job_type": employment}):
        job_type = "internship"
    elif "part" in employment:
        job_type = "parttime"
    elif "contract" in employment or "temporary" in employment:
        job_type = "contract"
    else:
        job_type = "fulltime"

    location = _location_str(posting.get("jobLocation"))
    job = {
        "title": title,
        "company": company,
        "location": location,
        "location_is_inferred": location.casefold() in {"palestine", "remote"},
        "job_url": url,
        "description": description,
        "description_completeness": "full",
        "job_type": job_type,
        "job_type_is_inferred": not employment.strip() and job_type == "fulltime",
        "source": source,
        "date_posted": post_dt.isoformat() if post_dt else str(date_posted),
    }
    if source == "jobs_ps":
        from pipeline.employer_discovery import board_link
        targets = {a["href"] for a in page.select("a[href]")
                   if a.get_text(" ", strip=True).casefold() in {"apply now", "تقدم الآن", "قدم الآن"}}
        for value in (posting.get("applicationUrl"), next(iter(targets)) if len(targets) == 1 else None,
                      org.get("sameAs") if isinstance(org, dict) else None):
            seed = board_link(value)
            if seed:
                job["employer_board_hint"] = ":".join(seed)
                break
    if expected_id is not None:
        job["valid_through"] = str(posting.get("validThrough") or "")[:10]
    return job


def _profile_url(url):
    # Validate the original authority and only decode the slug (Arabic names).
    match = re.fullmatch(r"https://www\.jobs\.ps/(?:en/)?employers/([^/?#]+)(?:/jobs)?/?", url)
    return bool(match and re.fullmatch(r"[\w-]+", unquote(match[1])))


def employer_profiles(companies, day=None):
    """Rotate three Jobs.ps profiles per day. Workbook changes override defaults."""
    profiles = {}
    for row in companies:
        company = text(row.get("company name"))
        url = text(row.get("jobs website"))
        # An automatically filled direct board can coexist with a hosted
        # profile. A different workbook address still takes precedence.
        if not url or url == BOARDS.get(company):
            url = HOSTED.get(company, "")
        if company and _profile_url(url):
            profiles.setdefault(url, company)
    if not profiles:
        return {}
    if day is None:
        day = datetime.now(timezone.utc).date().toordinal()
    pairs = list(profiles.items())
    # Spread slots evenly so every profile gets a first turn even if slow
    # requests consistently exhaust the budget after one successful fetch.
    size = len(pairs)
    slots = min(3, size)
    return dict(pairs[(day + i * size // slots) % size] for i in range(slots))


def fetch_jobsps_jobs(lookback_days: int = 7, max_jobs: int = 40, *, include_rss=False,
                      health=None, profiles=None) -> List[Dict]:
    """Fetch recent jobs from jobs.ps. Never raises — returns [] on failure.

    The IT category misses some engineering roles listed on Latest Jobs.
    Prioritize tech slugs from both, retaining ambiguous IT-category posts.
    Stop starting new requests after the board budget or an access denial.
    """
    headers = {"User-Agent": USER_AGENT}
    deadline = time.monotonic() + BOARD_SECONDS
    report = BoardHealth("jobs_ps", health)
    counts = report.counts
    listings = {}
    indexes = (*RSS_FEEDS, LISTINGS_URL, LATEST_URL) if include_rss else (LISTINGS_URL, LATEST_URL)
    for index in indexes:
        if time.monotonic() >= deadline:
            counts["limited"] += 1
            break
        try:
            resp = requests.get(index, headers=headers, timeout=HTTP_TIMEOUT, allow_redirects=False)
        except requests.RequestException as e:
            counts["failed"] += 1
            logger.warning("jobs.ps listings fetch failed: %s", e)
            continue
        if not report.accepted(resp):
            logger.warning("jobs.ps %s: HTTP %d", index.rsplit("/", 1)[-1], resp.status_code)
            if report.stop:
                counts["discovered"] = len(listings)
                return report.finish([])
            continue
        if index in RSS_FEEDS:
            urls = _feed_links(resp.text)
            if urls is None:
                counts["unsupported"] += 1
                continue
            counts["rss_ok"] += 1
            logger.info("jobs.ps RSS %s: %d listing links.", index.rsplit("/", 1)[-1], len(urls))
        else:
            urls = extract_detail_urls(resp.text)
            if not urls and not re.search(r"\bno jobs (?:found|available)\b", resp.text, re.I):
                counts["unsupported"] += 1
                continue
            counts["indexes_ok"] += 1
        for url in urls:
            if index == LISTINGS_URL or _tech_slug(url):
                listings.setdefault(url.rsplit("-", 1)[1], url)

    jobs: List[Dict] = []

    def details(urls, company=None):
        for index, url in enumerate(urls):
            if report.stop or counts["attempted"] >= max_jobs or time.monotonic() >= deadline:
                counts["limited"] += len(urls) - index
                break
            counts["attempted"] += 1
            try:
                d = requests.get(url, headers=headers, timeout=HTTP_TIMEOUT, allow_redirects=False)
            except requests.RequestException as e:
                counts["failed"] += 1
                logger.warning("jobs.ps detail fetch failed: %s", type(e).__name__)
                continue
            if not report.accepted(d):
                continue
            job = parse_jobposting_ld(d.text, url, lookback_days, counts=counts)
            if not job:
                continue
            if company:
                # A sidebar can contain other employers' postings.
                names = (company, *PROFILE_NAMES.get(company, ()))
                if (not any(_same_company(job["company"], name) for name in names)
                        or source_description(job).quality != "source"):
                    counts["unsupported"] += 1
                    continue
                counts["profile_jobs"] += 1
            jobs.append(job)

    # Protect normal results if a profile is slow or returns an access denial.
    details(sorted(listings.values(), key=_detail_priority))
    for profile, company in (profiles or {}).items():
        if report.stop or counts["attempted"] >= max_jobs or time.monotonic() >= deadline:
            break
        if not company or not _profile_url(profile):
            continue
        try:
            response = requests.get(profile, headers=headers, timeout=HTTP_TIMEOUT, allow_redirects=False)
        except requests.RequestException:
            counts["failed"] += 1
            continue
        if not report.accepted(response):
            continue
        links = extract_detail_urls(response.text)
        if not links and not re.search(r"no job posts available|لا يوجد وظائف متوفرة", response.text, re.I):
            counts["unsupported"] += 1
            continue
        counts["profiles_ok"] += 1
        new = []
        for url in links:
            key = url.rsplit("-", 1)[1]
            if key not in listings and _tech_slug(url):
                listings[key] = url
                new.append(url)
        details(sorted(new, key=_detail_priority), company)

    counts["discovered"] = len(listings)
    logger.info("jobs.ps: %d job(s) parsed within %dd.", len(jobs), lookback_days)
    return report.finish(jobs)
