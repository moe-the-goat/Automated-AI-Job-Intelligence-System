from concurrent.futures import ThreadPoolExecutor
import re
import time

import requests
import pandas as pd

from pipeline.core_ats import advertised_job_type
from pipeline.logging_setup import get_logger

logger = get_logger(__name__)

"""
CORE SEARCH MODULE
------------------
This module is responsible for hunting down jobs across the internet.
It talks directly to JobSpy (for LinkedIn + Indeed; Glassdoor removed because
JobSpy's connector errors on every call) and to several free public APIs:
Remotive, Arbeitnow, Jobicy, RemoteOK, Himalayas, The Muse, WeWorkRemotely.
The fetchers each return a pandas DataFrame with the same shape so the rest
of the pipeline can concat them without per-source casing.

Common output schema:
    title, company, location, job_url, description (optional), date_posted

Pure functions — pure transformations of HTTP/RSS responses. Each fetcher
is wrapped in try/except so a single dead source can never block the rest
of the pipeline.
"""

USER_AGENT = "Mozilla/5.0 (compatible; JobAlertsBot/1.0)"
HTTP_TIMEOUT = 10

def fetch_remotive_jobs():
    """Fetches purely remote software development jobs from Remotive's public API."""
    try:
        url = "https://remotive.com/api/remote-jobs?category=software-dev"
        response = requests.get(url, timeout=10)
        response.raise_for_status()
        jobs = response.json().get("jobs", [])
        
        parsed_jobs = []
        for j in jobs:
            parsed_jobs.append({
                "title": j.get("title", ""),
                "company": j.get("company_name", ""),
                "source": "remotive",
                "job_type": advertised_job_type(j.get("job_type")),
                "location": j.get("candidate_required_location", "Remote"),
                "hiring_scope": j.get("candidate_required_location", ""),
                "description": j.get("description", ""),
                "description_completeness": "full",
                "job_url": j.get("url", ""),
                "date_posted": j.get("publication_date", "")
            })
        return pd.DataFrame(parsed_jobs)
    except Exception as e:
        logger.warning("Failed to fetch Remotive jobs: %s", e)
        return pd.DataFrame()

def fetch_arbeitnow_jobs():
    """Fetches jobs from Arbeitnow, strictly filtering for those marked as remote."""
    try:
        url = "https://www.arbeitnow.com/api/job-board-api"
        response = requests.get(url, timeout=10)
        response.raise_for_status()
        jobs = response.json().get("data", [])
        
        parsed_jobs = []
        for j in jobs:
            if j.get("remote"):
                parsed_jobs.append({
                    "title": j.get("title", ""),
                    "company": j.get("company_name", ""),
                    "source": "arbeitnow",
                    "job_type": advertised_job_type(j.get("job_types")),
                    "location": j.get("location", "") or "Remote",
                    "is_remote": True,
                    "description": j.get("description", ""),
                    "description_completeness": "full",
                    "job_url": j.get("url", ""),
                    "date_posted": str(j.get("created_at", ""))
                })
        return pd.DataFrame(parsed_jobs)
    except Exception as e:
        logger.warning("Failed to fetch Arbeitnow jobs: %s", e)
        return pd.DataFrame()

def fetch_jobicy_jobs():
    """Fetches remote jobs from the Jobicy API and filters down to tech industries.

    Jobicy's v2 API does NOT accept a `tag` query parameter (returns 0 results),
    so we pull the unfiltered feed and filter by `jobIndustry` client-side.
    """
    try:
        url = "https://jobicy.com/api/v2/remote-jobs?count=100"
        response = requests.get(url, timeout=10)
        response.raise_for_status()
        jobs = response.json().get("jobs", [])

        tech_industry_keywords = ("tech", "engineer", "software", "data", "ai", "develop", "it ", "information")
        parsed_jobs = []
        for j in jobs:
            industries = " ".join(j.get("jobIndustry", []) if isinstance(j.get("jobIndustry"), list) else []).lower()
            if industries and not any(k in industries for k in tech_industry_keywords):
                continue
            parsed_jobs.append({
                "title": j.get("jobTitle", ""),
                "company": j.get("companyName", ""),
                "source": "jobicy",
                "job_type": advertised_job_type(j.get("jobType")),
                "location": j.get("jobGeo", "Remote"),
                "hiring_scope": j.get("jobGeo", ""),
                "job_url": j.get("url", ""),
                "description": j.get("jobDescription", ""),
                "description_completeness": "full",
                "date_posted": j.get("pubDate", "")
            })
        return pd.DataFrame(parsed_jobs)
    except Exception as e:
        logger.warning("Failed to fetch Jobicy jobs: %s", e)
        return pd.DataFrame()

def fetch_remoteok_jobs():
    """Fetches tech jobs from RemoteOK. Bypasses their legal notice header."""
    try:
        url = "https://remoteok.com/api"
        headers = {'User-Agent': 'Mozilla/5.0'}
        response = requests.get(url, headers=headers, timeout=10)
        response.raise_for_status()
        jobs = response.json()

        parsed_jobs = []
        for j in jobs:
            if "legal" in j:
                continue
            parsed_jobs.append({
                "title": j.get("position", ""),
                "company": j.get("company", ""),
                "source": "remoteok",
                "location": j.get("location", "Remote"),
                "hiring_scope": j.get("location", ""),
                "job_url": j.get("url", ""),
                "description": j.get("description", ""),
                "description_completeness": "full",
                "date_posted": j.get("date", "")
            })
        return pd.DataFrame(parsed_jobs)
    except Exception as e:
        logger.warning("Failed to fetch RemoteOK jobs: %s", e)
        return pd.DataFrame()


# ---------------------------------------------------------------------------
# Wave 1 additions — Himalayas, The Muse, WeWorkRemotely
# ---------------------------------------------------------------------------

def _himalayas_page(url):
    try:
        response = requests.get(url, timeout=HTTP_TIMEOUT, headers={"User-Agent": USER_AGENT})
        response.raise_for_status()
        payload = response.json()
        return parse_himalayas_payload(payload)
    except Exception as e:
        logger.warning("Failed to fetch Himalayas jobs: %s", e)
        return pd.DataFrame()


def _palestine_hiring_signals(rows):
    """An explicit PS listing by the same board tenant can support a lead only."""
    def tenant(row):
        match = re.match(r"https://himalayas\.app/companies/([a-z0-9-]+)/jobs/[^/?]+", str(row.get("job_url")))
        return (match[1], str(row["company"]).strip().casefold()) if match and row.get("company") else None

    published = {}
    for row in rows:
        key = tenant(row)
        if key and "Palestine" in {x.strip() for x in str(row.get("hiring_scope")).split(",")}:
            published[key] = row["job_url"]
    for row in rows:
        other = published.get(tenant(row))
        if other and not row["hiring_scope"] and other.split("?")[0] != row["job_url"].split("?")[0]:
            row["palestine_board_reference"] = other
    return pd.DataFrame(rows)


def fetch_himalayas_jobs(limit=100):
    """Keep the general feed and add a Palestine + worldwide engineering search.

    Each page caps at 20. A dedicated junior page avoids a senior-heavy first
    page crowding out early-career roles. A search hit is discovery only.
    Every user still needs independent evidence of workplace eligibility.
    """
    base = "https://himalayas.app/jobs/api"
    with ThreadPoolExecutor(max_workers=3) as pool:
        pages = list(pool.map(_himalayas_page, [
            f"{base}/search?country=PS&sort=recent&q=engineer&seniority=Entry-level",
            f"{base}/search?country=PS&q=engineer&sort=recent",
            f"{base}?limit={min(limit, 20)}",
            f"{base}/search?country=PS&q=developer&sort=recent&seniority=Entry-level",
            f"{base}/search?country=PS&q=data&sort=recent&seniority=Entry-level",
            f"{base}/search?country=PS&q=junior&sort=recent",
        ]))
    # Preserve the original feed order. Supplemental keyword searches return
    # unrelated sales and operations jobs, so screen them before embedding.
    from pipeline.core_posting import source_description
    from pipeline.core_shortlist import candidate_path_matches
    from pipeline.region_weighting import PATH_LABELS

    def relevant(row):
        description = source_description(row)
        body = description.body if description.quality == "source" else ""
        return bool(candidate_path_matches(row.get("title"), body, PATH_LABELS))

    expanded = [row for page in pages[3:] for row in page.to_dict("records") if relevant(row)]
    merged = pd.concat([*pages[:3], pd.DataFrame(expanded)], ignore_index=True)
    if merged.empty:
        return merged
    # An exact listing can appear as an excerpt on the search page and as
    # full text on the general feed. Never borrow text across hiring scopes.
    by_url = {}
    for row in merged.to_dict("records"):
        key = row["job_url"]
        first = by_url.setdefault(key, row)
        if first is row or not key:
            continue
        if all(first[field] == row[field] for field in ("title", "company", "hiring_scope", "date_posted")):
            if source_description(first).quality != "source" and source_description(row).quality == "source":
                first.update(description=row["description"], description_completeness="full")

    rows = list(by_url.values())
    if len(rows) > limit:
        # Supplemental junior results come last. Rescue relevant entry roles
        # under the cap, keeping the normal order when all candidates fit.
        def priority(row):
            if not re.search(r"\b(?:junior|entry[- ]level|graduate|intern(?:ship)?|trainee)\b",
                             row.get("title") or "", re.I) or not relevant(row):
                return 2
            scope = {country.strip().casefold() for country in row["hiring_scope"].split(",")}
            if scope & {"palestine", "worldwide", "global"}:
                return 0
            return 1 if not row["hiring_scope"] else 2

        rows.sort(key=priority)
    return _palestine_hiring_signals(rows[:limit])


def parse_himalayas_payload(payload):
    """Pure parser. Separate from network so QA can pin it down."""
    parsed = []
    for j in (payload or {}).get("jobs", []) or []:
        if not isinstance(j, dict):
            continue
        expiry = j.get("expiryDate")
        if str(expiry).isdigit() and int(expiry) <= time.time():
            continue
        locations = j.get("locationRestrictions") or []
        if isinstance(locations, list):
            scope = ", ".join("Palestine" if x == "Palestine, State of" else str(x) for x in locations)
            location = f"Remote ({len(locations)} countries)" if len(scope) > 100 else scope or "Remote"
        else:
            scope = str(locations)
            location = scope or "Remote"
        parsed.append({
            "title": j.get("title", ""),
            "company": j.get("companyName", ""),
            "source": "himalayas",
            "is_remote": True,
            "job_type": advertised_job_type(j.get("employmentType")),
            "location": location,
            "hiring_scope": scope,
            "job_url": j.get("applicationLink", "") or j.get("guid", ""),
            "description": j.get("description", "") or j.get("excerpt", ""),
            "description_completeness": "full" if j.get("description") else "partial",
            "date_posted": j.get("pubDate", ""),
        })
    return pd.DataFrame(parsed)


# Public Ashby boards with explicit cross-border hiring on individual roles.
# One board request per shared collection, no detail scraping or extra model calls.
_INTERNATIONAL_BOARDS = {
    "Resonance": "Resonance",
    "stratos": "STRATOS Technologies",
    "refractal": "Refractal",
    "seamflow": "Seamflow",
    "railway": "Railway",
}


def _international_openings(token, rows):
    """Only admit listed, complete postings with a plausible international route.

    Do not convert office locations into remote labels. Sponsorship and workplace
    eligibility still go through the normal per-candidate checks downstream.
    """
    from pipeline.core_match import posting_key
    from pipeline.core_posting import source_description

    openings = {}
    for row in rows:
        url = posting_key(row.get("job_url"))
        if (not url or not re.fullmatch(rf"https://jobs\.ashbyhq\.com/{re.escape(token)}/[\w-]+/?",
                                       row.get("job_url") or "", re.I)
                or not re.search(r"\b(?:engineer|engineering|developer|data scientist|programmer)\b",
                                 row.get("title") or "", re.I)
                or re.search(r"\b(?:talent|sales|recruiter|manager|director|head|community)\b",
                             row["title"], re.I)):
            continue
        posting = source_description(row)
        if posting.quality != "source":
            continue
        worldwide = (
            row.get("is_remote") is True and not row.get("secondary_locations")
            and re.fullmatch(r"(?:Remote - )?(?:Global|Worldwide)", row.get("location") or "", re.I)
        )
        if worldwide:
            row = dict(row, hiring_scope="Worldwide")
        elif not re.search(r"\b(?:visas? (?:sponsorship|and relocation support)|sponsor (?:work )?visas?)\b",
                           posting.body, re.I):
            continue
        openings.setdefault(url, row)

    def priority(row):
        title = row["title"]
        if re.search(r"\b(?:junior|graduate|entry[- ]level|intern(?:ship)?|new grad)\b", title, re.I):
            return 0
        return 2 if re.search(r"\b(?:senior|staff|lead|principal|sr)\b", title, re.I) else 1

    # Limit the contribution of any one board without losing graduate postings
    # solely because they are listed after a block of experienced positions.
    return sorted(openings.values(), key=priority)[:12]


def fetch_international_employer_jobs():
    """Direct employer boards add coverage independently of scraped aggregators."""
    from pipeline.core_ats import fetch_ashby_jobs, fetch_greenhouse_jobs, fetch_lever_jobs

    boards = [
        (fetch_greenhouse_jobs, "gitlab", "GitLab"),
        (fetch_greenhouse_jobs, "wikimedia", "Wikimedia Foundation"),
        (fetch_greenhouse_jobs, "mozilla", "Mozilla"),
        (fetch_greenhouse_jobs, "canonical", "Canonical"),
        (fetch_ashby_jobs, "supabase", "Supabase"),
        (fetch_ashby_jobs, "trust-wallet", "Trust Wallet"),
        (fetch_lever_jobs, "coinmarketcap", "CoinMarketCap"),
        (fetch_ashby_jobs, "ElevenLabs", "ElevenLabs"),
        (fetch_ashby_jobs, "cohere", "Cohere"),
        *((fetch_ashby_jobs, token, name) for token, name in _INTERNATIONAL_BOARDS.items()),
    ]

    def read_board(spec):
        fetch, token, company = spec
        try:
            rows = fetch(token, company)
            if token in _INTERNATIONAL_BOARDS:
                rows = _international_openings(token, rows)
            elif token in {"ElevenLabs", "cohere"}:
                # Ashby uses primary "Remote" or "Middle East" labels alongside
                # narrower secondary locations. Preserve both for eligibility.
                rows = [
                    row for row in rows
                    if row.get("is_remote") is True
                    and re.fullmatch(r"Remote|Middle East|MENA|EMEA|Palestine|Worldwide",
                                     (row.get("location") or "").strip(), re.I)
                    and row.get("title") and row.get("job_url")
                    and not re.search(r"\btalent (?:network|pool|community)\b", row["title"], re.I)
                ]
            global_remote_only = token in {"trust-wallet", "coinmarketcap"}
            if global_remote_only:
                # Require both a global location and a remote work mode on
                # the actual posting. Ignore generic talent network forms.
                rows = [
                    row for row in rows
                    if row.get("is_remote") is True
                    and re.fullmatch(r"(?:Remote - )?Global", row.get("location") or "", re.I)
                    and not re.search(r"\btalent (?:network|pool|community)\b", row.get("title") or "", re.I)
                ]
            for row in rows:
                row["source"] = f"ats_{token.lower()}"
                # Only exact requisition labels count. EMEA or company-wide
                # distributed work policies never imply worldwide eligibility.
                if token in _INTERNATIONAL_BOARDS:
                    continue
                if global_remote_only or re.fullmatch(
                    r"Home based - Worldwide|Remote, Global", row.get("location") or "", re.I,
                ):
                    row.update(is_remote=True, hiring_scope="Worldwide")
            logger.info("Employer ATS %s: %d postings.", company, len(rows))
            return rows
        except Exception as exc:
            logger.warning("Unable to parse %s board: %s", company, exc)
            return []

    # Bound simultaneous requests and preserve source order.
    with ThreadPoolExecutor(max_workers=4) as pool:
        jobs = [job for rows in pool.map(read_board, boards) for job in rows]
    return pd.DataFrame(jobs)


def fetch_themuse_jobs(page=0, category=None):
    """https://www.themuse.com/api/public/jobs — 500 req/hour without API key.

    Response shape:
      {"page": 0, "page_count": N, "items_per_page": 20, "total": N, "results": [
        {"name": "...", "company": {"name": "..."}, "locations": [{"name": "Remote"}],
         "refs": {"landing_page": "..."}, "publication_date": "ISO8601", ...}
      ]}
    """
    try:
        params = {"page": page}
        if category:
            params["category"] = category
        url = "https://www.themuse.com/api/public/jobs"
        response = requests.get(url, params=params, timeout=HTTP_TIMEOUT, headers={"User-Agent": USER_AGENT})
        response.raise_for_status()
        payload = response.json()
        return parse_themuse_payload(payload)
    except Exception as e:
        logger.warning("Failed to fetch The Muse jobs: %s", e)
        return pd.DataFrame()


def parse_themuse_payload(payload):
    parsed = []
    for j in (payload or {}).get("results", []) or []:
        company = (j.get("company") or {}).get("name", "") or ""
        locs = j.get("locations") or []
        if isinstance(locs, list) and locs:
            location = ", ".join(str((x or {}).get("name", "")) for x in locs if isinstance(x, dict))
        else:
            location = "Remote/Unspecified"
        refs = j.get("refs") or {}
        parsed.append({
            "title": j.get("name", ""),
            "company": company,
            "source": "themuse",
            "location": location or "Remote/Unspecified",
            "job_url": refs.get("landing_page", "") if isinstance(refs, dict) else "",
            "description": j.get("contents", "") or "",
            "description_completeness": "full",
            "date_posted": j.get("publication_date", ""),
        })
    return pd.DataFrame(parsed)


def fetch_wwr_jobs():
    """WeWorkRemotely programming-jobs RSS feed.

    No REST API — they publish per-category RSS that we parse via the
    `feedparser` library. Largest remote-work board globally.

    Each entry encodes Company in the title (format "Company: Title") and
    metadata (region, headquarters) inside the description HTML.
    """
    try:
        import feedparser  # lazy import — keeps QA imports cheap
    except ImportError:
        logger.warning("Failed to fetch WWR jobs: feedparser not installed")
        return pd.DataFrame()
    try:
        url = "https://weworkremotely.com/categories/remote-programming-jobs.rss"
        response = requests.get(url, timeout=HTTP_TIMEOUT, headers={"User-Agent": USER_AGENT})
        response.raise_for_status()
        feed = feedparser.parse(response.content)
        return parse_wwr_feed(feed)
    except Exception as e:
        logger.warning("Failed to fetch WWR jobs: %s", e)
        return pd.DataFrame()


def _wwr_countries(value):
    """WWR publishes flag-prefixed countries even on 'Anywhere' listings."""
    value = re.sub(r"(?:\band\s+)?[\U0001f1e6-\U0001f1ff]{2}", ",", value)
    names = value.split(",")
    aliases = {
        "United Kingdom of Great Britain and Northern Ireland": "United Kingdom",
        "United States of America": "United States",
    }
    return ", ".join(aliases.get(name.strip(), name.strip()) for name in names if name.strip())


def parse_wwr_feed(feed):
    """Pure parser. Accepts either a feedparser FeedParserDict or a stub dict."""
    parsed = []
    entries = getattr(feed, "entries", None)
    if entries is None and isinstance(feed, dict):
        entries = feed.get("entries", []) or []
    for entry in (entries or []):
        # Title in WWR's RSS is often "CompanyName: Job Title" — split on first colon.
        raw_title = (entry.get("title", "") if isinstance(entry, dict) else getattr(entry, "title", "")) or ""
        company, title = _split_wwr_title(raw_title)
        link = (entry.get("link", "") if isinstance(entry, dict) else getattr(entry, "link", "")) or ""
        summary = (entry.get("summary", "") if isinstance(entry, dict) else getattr(entry, "summary", "")) or ""
        pub = (entry.get("published", "") if isinstance(entry, dict) else getattr(entry, "published", "")) or ""
        region = (entry.get("region") if isinstance(entry, dict) else getattr(entry, "region", "")) or ""
        # The broad default is also attached to geographically restricted ads.
        # Keep explicit restrictions and require independent positive evidence.
        if region.casefold().strip() in {"anywhere in the world", "anywhere", "worldwide", "global"}:
            region = ""
        countries = (entry.get("country") if isinstance(entry, dict) else getattr(entry, "country", "")) or ""
        scope = _wwr_countries(countries) or region
        parsed.append({
            "title": title,
            "company": company,
            "source": "wwr",
            "location": "Remote" if not scope else f"Remote - {scope}",
            "hiring_scope": scope,
            "is_remote": True,
            "job_url": link,
            "description": summary,
            "date_posted": pub,
        })
    return pd.DataFrame(parsed)


def _split_wwr_title(raw):
    """WWR's <title> usually formats as 'Company: Job Title'. Split conservatively."""
    if not raw or ":" not in raw:
        return ("", raw or "")
    company, _, title = raw.partition(":")
    return (company.strip(), title.strip())


# ---------------------------------------------------------------------------
# Wave 4 — Y Combinator's Work at a Startup
# ---------------------------------------------------------------------------

# Work at a Startup (YC's job board) doesn't expose a clean public REST API.
# Instead we use the same BS4-before-Jina tiered extraction we use for ATS-
# less Palestinian companies — fetch the listings page, let BeautifulSoup pull
# the visible text, then feed it to Gemini for structuring. This gives us
# fresh YC-backed remote roles without parsing brittle HTML directly.

YC_WAAS_BASE_URL = "https://www.workatastartup.com/jobs"


def fetch_yc_workatastartup_jobs(query="software engineer", remote=True, gemini_api_key=None):
    """Fetch YC-funded startup jobs via Work at a Startup.

    Uses the existing tiered (BS4 -> Jina -> Gemini) extractor from core_ats so
    we don't duplicate scraping logic. Returns an empty DataFrame on any
    failure — same contract as the other fetchers.

    Args:
        query: search term (default "software engineer"). YC's UI filters by
               role title; we pass it through to the URL.
        remote: when True, filters to remote-friendly listings.
        gemini_api_key: required for the Gemini extraction step. If absent,
               the function short-circuits to an empty DataFrame (so QA
               imports stay cheap and CI without a key still passes).
    """
    import os
    api_key = gemini_api_key or os.environ.get("GEMINI_API_KEY", "")
    if not api_key:
        logger.info("YC Work at a Startup: GEMINI_API_KEY missing, skipping.")
        return pd.DataFrame()
    try:
        from urllib.parse import urlencode
        from pipeline.core_ats import extract_jobs_from_careers_page
        params = {"query": query}
        if remote:
            params["remote"] = "yes"
        url = f"{YC_WAAS_BASE_URL}?{urlencode(params)}"
        logger.info("Fetching YC Work at a Startup: %s", url)
        jobs = extract_jobs_from_careers_page(url, "YC Startup Network", api_key)
        if not jobs:
            logger.info("YC Work at a Startup: no jobs extracted.")
            return pd.DataFrame()
        # Normalize the field set so the rest of the pipeline can concat
        # without surprises. The extractor returns dicts with title/company/
        # location/job_url/description/job_type/date_posted already.
        out = []
        for j in jobs:
            out.append({
                "title": j.get("title", ""),
                "company": j.get("company", "") or "YC Startup",
                "source": j.get("source") or "yc",
                "location": j.get("location", "") or "Remote",
                "job_url": j.get("job_url", ""),
                "description": j.get("description", ""),
                "date_posted": j.get("date_posted", ""),
            })
        return pd.DataFrame(out)
    except Exception as e:
        logger.warning("Failed to fetch YC Work at a Startup jobs: %s", str(e)[:200])
        return pd.DataFrame()
