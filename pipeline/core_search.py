from concurrent.futures import ThreadPoolExecutor
import re
import time
from urllib.parse import quote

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

def _arbeitnow_local(job):
    """Require matching country edition, publisher footer and workplace."""
    from pipeline.core_match import EARLY_CAREER
    title = job.get("title")
    if job.get("remote") is not False or not isinstance(title, str) or not EARLY_CAREER.search(title):
        return None
    match = re.fullmatch(r"https://www\.arbeitnow\.(co\.uk|fr|com|nl|ch)/jobs/companies/[\w-]+/[\w-]+",
                         str(job.get("url")))
    if not match or not re.fullmatch(r"[0-9]{10}", str(job.get("created_at"))):
        return None
    if int(job["created_at"]) > time.time():
        return None
    country, cities = {
        "co.uk": ("United Kingdom", {"London", "Manchester", "Edinburgh", "Bristol"}),
        "fr": ("France", {"Paris", "Lyon", "Toulouse", "Lille"}),
        "com": ("Germany", {"Berlin", "Hamburg", "Munich", "Frankfurt"}),
        "nl": ("Netherlands", {"Amsterdam", "Utrecht", "Rotterdam", "Eindhoven"}),
        "ch": ("Switzerland", {"Zürich", "Zurich", "Bern", "Geneva", "Basel"}),
    }[match[1]]
    location = str(job.get("location") or "").strip()
    footer = (rf'<a href="https://www\.arbeitnow\.{re.escape(match[1])}(?:/english-speaking-jobs)?">'
              rf'(?:English Speaking )?Jobs in {country}</a> on Arbeitnow(?:</a>)?\s*$')
    if not re.search(footer, str(job.get("description"))) or re.search(r"\bremote\b", location + " " + title, re.I):
        return None
    if location in cities:
        return f"{location}, {country}"
    if location.endswith(", " + country):
        return location
    return None


def fetch_arbeitnow_jobs():
    """Collect remote listings and verified domestic early-career workplaces."""
    try:
        url = "https://www.arbeitnow.com/api/job-board-api"
        response = requests.get(url, timeout=10)
        response.raise_for_status()
        jobs = response.json().get("data", [])
        
        parsed_jobs = []
        for j in jobs:
            if not isinstance(j, dict):
                continue
            workplace = _arbeitnow_local(j)
            if j.get("remote") is True or workplace:
                parsed_jobs.append({
                    "title": j.get("title", ""),
                    "company": j.get("company_name", ""),
                    "source": "arbeitnow_local" if workplace else "arbeitnow",
                    "job_type": advertised_job_type(j.get("job_types")),
                    "location": workplace or j.get("location", "") or "Remote",
                    "is_remote": not workplace,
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
    """Keep technical titles even when Jobicy assigns a non-software industry."""
    from pipeline.region_weighting import matches_career_path
    try:
        url = "https://jobicy.com/api/v2/remote-jobs?count=100"
        response = requests.get(url, timeout=10)
        response.raise_for_status()
        jobs = response.json().get("jobs", [])

        tech_industry = re.compile(r"tech|engineer|software|data|\b(?:ai|it)\b|develop|information")
        parsed_jobs = []
        for j in jobs:
            if not isinstance(j, dict):
                continue
            tags = j.get("jobIndustry")
            industries = " ".join(map(str, tags)).lower() if isinstance(tags, list) else ""
            if (industries and not tech_industry.search(industries)
                    and not matches_career_path(j.get("jobTitle") or "")):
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


_FEED_TERMS = {
    "backend": "backend", "frontend": "frontend", "fullstack": "full stack",
    "ai_ml": "machine learning", "data_science": "data scientist",
    "data_analysis": "data analyst", "data_engineering": "data engineer",
    "embedded": "firmware", "game": "game developer", "mobile": "mobile",
    "qa": "quality assurance", "security": "security", "devops": "devops",
}


def search_segments(users, day=None):
    """Eight shared, rotating search slots plus one general page per shard."""
    from pipeline.countries import COUNTRIES
    day = int(time.time() // 86400) if day is None else day
    groups = set()
    for user in users:
        country = user.get("country_code")
        level = {"entry": "Entry-level", "mid": "Mid-level", "senior": "Senior"}.get(
            user.get("experience_level"), "")
        terms = sorted({_FEED_TERMS[p] for p in user.get("paths") or () if p in _FEED_TERMS})
        groups.add((country if country in COUNTRIES else "", level, tuple(terms or ["engineer"])))
    ordered = sorted(groups)
    if not ordered:
        return ()
    offset = day % len(ordered)
    ordered = ordered[offset:] + ordered[:offset]
    queries = []
    for turn in range(max(len(terms) for _, _, terms in ordered) + 2):
        for country, level, terms in ordered:
            if turn < len(terms):
                term = terms[(day + turn) % len(terms)]
                query = (country, level, term)
            elif turn == len(terms):
                query = (country, level, "")
            else:
                query = (country, "", terms[day % len(terms)])
            if query not in queries:
                queries.append(query)
            if len(queries) == 8:
                return tuple(queries)
    # Some publishers omit seniority tags. Use only unallocated public feed
    # slots for early-career wording, rotating across countries and days.
    extra = ("graduate", "intern", "junior", "trainee", "engineer", "developer")
    for step in range(len(extra)):
        for country, level, _ in ordered:
            if level != "Entry-level":
                continue
            query = (country, "", extra[(day + step) % len(extra)])
            if query not in queries:
                queries.append(query)
            if len(queries) == 8:
                return tuple(queries)
    return tuple(queries)


def _recent_feed_row(row, now):
    try:
        return 0 <= now - int(row["date_posted"]) <= 72 * 3600
    except (KeyError, TypeError, ValueError, OverflowError):
        return False


def _fresh_entry_rows(pages, countries, now):
    """Extra public searches never imply eligibility for the requesting users."""
    from pipeline.core_match import EARLY_CAREER, classify_posting_location
    from pipeline.core_posting import source_description
    for page in pages:
        for row in page:
            title = row.get("title") or ""
            if (not isinstance(title, str) or not EARLY_CAREER.search(title)
                    or not row.get("job_url") or not row.get("company")
                    or not re.search(r"\b(?:engineer(?:ing)?|developer|software|data|cybersecurity|qa|devops)\b",
                                     title, re.I)):
                continue
            if not _recent_feed_row(row, now):
                continue
            posting = source_description(row)
            if posting.quality == "source" and any(
                    classify_posting_location(row, posting.body, country)[0] == "eligible"
                    for country in countries):
                yield dict(row, source="himalayas_entry")


def _balanced_pages(base, segments, limit):
    from itertools import zip_longest
    from urllib.parse import urlencode
    from pipeline.core_posting import source_description
    from pipeline.countries import COUNTRIES
    urls = [base + "?limit=20"]
    for code, level, term in segments[:8]:
        params = {"sort": "recent", "country": code, "seniority": level, "q": term}
        urls.append(base + "/search?" + urlencode({k:v for k,v in params.items() if v}))
    regular = len(urls)
    countries = sorted({COUNTRIES.get(code, "Unspecified") for code, level, _ in segments[:8]
                        if level == "Entry-level"})
    if countries:
        for term in ("junior", "intern", "engineer"):
            url = base + "/search?sort=recent&q=" + term
            if url not in urls:
                urls.append(url)
    with ThreadPoolExecutor(max_workers=3) as pool:
        pages = [frame.to_dict("records") for frame in pool.map(_himalayas_page, urls)]
    # Preserve a fair prefix for each query instead of truncating later pages.
    merged = {}
    for batch in zip_longest(*pages[:regular]):
        for row in batch:
            if not row or not row.get("job_url"):
                continue
            first = merged.setdefault(row["job_url"], row)
            if (first is not row and all(first.get(k) == row.get(k)
                    for k in ("company", "title", "date_posted", "hiring_scope"))
                    and source_description(first).quality != "source"
                    and source_description(row).quality == "source"):
                first.update(description=row["description"], description_completeness="full")
    now = time.time()
    for row in _fresh_entry_rows(pages[regular:], countries, now):
        merged.setdefault(row["job_url"], row)
    rows = list(merged.values())
    if countries and len(rows) > limit:
        # A stale row should never crowd out a fresh one. Stable ordering
        # preserves the round-robin order within each age group.
        rows.sort(key=lambda row: not _recent_feed_row(row, now))
    return _palestine_hiring_signals(rows[:limit])


def fetch_himalayas_jobs(limit=100, *, segments=()):
    """Keep the general feed and add a Palestine + worldwide engineering search.

    Each page caps at 20. A dedicated junior page avoids a senior-heavy first
    page crowding out early-career roles. A search hit is discovery only.
    Every user still needs independent evidence of workplace eligibility.
    """
    base = "https://himalayas.app/jobs/api"
    if segments:
        return _balanced_pages(base, segments, limit)
    with ThreadPoolExecutor(max_workers=3) as pool:
        pages = list(pool.map(_himalayas_page, [
            f"{base}/search?country=PS&sort=recent&q=engineer&seniority=Entry-level",
            f"{base}/search?country=PS&q=engineer&sort=recent",
            f"{base}?limit={min(limit, 20)}",
            f"{base}/search?country=PS&q=developer&sort=recent&seniority=Entry-level",
            f"{base}/search?country=PS&q=data&sort=recent&seniority=Entry-level",
            f"{base}/search?country=PS&q=junior&sort=recent",
            f"{base}/search?country=PS&q=associate%20engineer&sort=recent",
            f"{base}/search?country=PS&q=backend&sort=recent",
            f"{base}/search?country=PS&q=machine%20learning&sort=recent&seniority=Entry-level",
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

    expanded = [row for page in pages[3:6] for row in page.to_dict("records") if relevant(row)]
    from pipeline.core_filter import _is_english_description
    from pipeline.core_match import classify_posting_location
    for page in pages[6:]:
        for row in page.to_dict("records"):
            title = row.get("title") or ""
            if (not row.get("job_url") or not row.get("company")
                    or re.search(r"\b(?:senior|sr|staff|lead|principal|architect|sales|manager|director|head)\b",
                                 title, re.I)):
                continue
            posting = source_description(row)
            if (posting.quality == "source" and _is_english_description(posting.body)
                    and relevant(row) and classify_posting_location(row, posting.body)[0] != "excluded"):
                expanded.append(row)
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


# Public ATS boards with cross-border hiring on individual roles.
# One board request per shared collection, no detail scraping or extra model calls.
_INTERNATIONAL_BOARDS = {
    "exa": "Exa",
    "Resonance": "Resonance",
    "stratos": "STRATOS Technologies",
    "refractal": "Refractal",
    "seamflow": "Seamflow",
    "railway": "Railway",
    "goaly": "Goaly",
    "cartesia": "Cartesia",
    "andromedasurgical": "Andromeda Surgical",
    "fal-ai": "fal",
    "superpower": "Superpower",
    "wayve": "Wayve",
    "frontier-health": "Frontier Health",
    "dulo-technologies": "Dulo Technologies",
    "Agave": "Agave",
    "riplo": "Riplo",
    "sequence": "Sequence",
    "callosum": "Callosum",
    "conduct": "Conduct",
    "reflectionai": "Reflection AI",
    "periodic-labs": "Periodic Labs",
    "simplestudy": "SimpleStudy",
    "sim": "Sim",
    "ThinkingMachines": "Thinking Machines Lab",
    "Applied Compute": "Applied Compute",
    "dedalus-labs": "Dedalus Labs",
    "merciv": "Merciv",
    "Gray Swan AI": "Gray Swan AI",
    "makermaker.ai": "MakerMaker",
    "parallel": "Parallel",
    "inferact": "Inferact",
    "sonder": "Sonder",
    "cotidal": "Cotidal",
    "elorian-ai-inc": "Elorian AI",
    "metaview": "Metaview",
    "openart": "OpenArt",
    "Preference-Model": "Preference Model",
    "kos.ai": "KOS AI",
    "NewOrbit": "NewOrbit Space",
    "Fab2": "fab2",
    "tavi": "Tavi",
    "thundercompute": "Thunder Compute",
    "reactor": "Reactor",
    "PrimeIntellect": "Prime Intellect",
    "bespokelabs": "Bespoke Labs",
    "orpex": "Orpex",
    "scoreplay": "ScorePlay",
    "ankar": "Ankar",
    "tryroam": "Roam",
    "enactintelligence": "Enact Intelligence",
    "plumerai": "Plumerai",
    "wafer": "Wafer",
}

_GREENHOUSE_BOARDS = {
    "optiverus": "Optiver",
    "verkada": "Verkada",
    "nuancelabs": "Nuance Labs",
    "thealleninstitute": "Allen Institute for AI",
    "cobblestoneenergy": "Cobblestone Energy",
    "riverai": "River AI",
    "flexport": "Flexport",
    "monzo": "Monzo",
    "chowbus": "Chowbus",
    "integratedbiosciencesinc": "Integrated Biosciences",
    "zeals": "ZEALS",
    "appier": "Appier",
    "paypay": "PayPay",
    "verve": "Verve",
    "gsacapital": "GSA Capital",
    "haizelabs": "Haize Labs",
    "wheely": "Wheely",
}

_LEVER_BOARDS = {
    "woven-by-toyota": "Woven by Toyota",
    "collabora": "Collabora",
    "vrchat": "VRChat",
    "futureof-life": "Future of Life Institute",
    "mujininc": "Mujin",
}

# Preserve region-specific listings for profiles that can work there. These
# boards share the employer collector but use the normal per-user age cutoff.
SPECIALIST_BOARDS = {
    "graphcore": "Graphcore",
    "densityai": "DensityAI",
    "tenstorrent": "Tenstorrent",
    "scopely": "Scopely",
    "escapevelocityentertainmentinc": "Escape Velocity Entertainment",
    "tripledotstudios": "Tripledot Studios",
}


def _specialist_openings(token, rows):
    from pipeline.core_posting import source_description
    from pipeline.region_weighting import matches_career_path

    host = "job-boards.eu.greenhouse.io" if token == "tripledotstudios" else "job-boards.greenhouse.io"
    link = re.compile(rf"https://{re.escape(host)}/{re.escape(token)}/jobs/(\d+)/?(?:\?gh_jid=\1)?")
    return [row for row in rows if link.fullmatch(row.get("job_url") or "")
            and row.get("date_posted")
            and (matches_career_path(row.get("title")) or re.search(
                r"\b(?:engineer|developer|programmer|scientist|verification|FPGA|ASIC|silicon)\b",
                row.get("title") or "", re.I))
            and source_description(row).quality == "source"]


def _international_url(token):
    board = re.escape(quote(token, safe=""))
    if token == "optiverus":
        return re.compile(r"https://www\.optiver\.com/join-us/jobs/(\d+)/\?gh_jid=\1")
    if token == "wheely":
        # The live API still returns legacy links that redirect to job-boards.
        # A second requisition ID must identify the same application.
        return re.compile(rf"https://(?:job-)?boards\.greenhouse\.io/{board}/jobs/([0-9]+)/?(?:\?gh_jid=\1)?", re.I)
    if token in _GREENHOUSE_BOARDS:
        return re.compile(rf"https://job-boards\.greenhouse\.io/{board}/jobs/[0-9]+/?", re.I)
    if token in _LEVER_BOARDS:
        return re.compile(rf"https://jobs\.lever\.co/{board}/[\w-]+/?", re.I)
    return re.compile(rf"https://jobs\.ashbyhq\.com/{board}/[\w-]+/?", re.I)


def _international_openings(token, rows):
    """Only admit listed, complete postings with a plausible international route.

    Do not convert office locations into remote labels. Sponsorship and workplace
    eligibility still go through the normal per-candidate checks downstream.
    """
    from pipeline.core_match import (
        EARLY_CAREER, _NO_GLOBAL_REMOTE, _NO_SPONSOR, _WORLDWIDE, _sponsor_evidence, graduate_sponsorship, posting_key,
    )
    from pipeline.core_posting import source_description

    matches_url = _international_url(token).fullmatch
    explicit = set()
    openings = {}
    for row in rows:
        url = posting_key(row.get("job_url"))
        if token == "optiverus" and not EARLY_CAREER.search(row.get("title") or ""):
            continue
        research_intern = (token == "thealleninstitute"
                           and re.match(r"Research Internship, (?:Open Ecosystem|Robotics)\b", row.get("title") or "", re.I))
        if re.search(r"\b(?:mechanical|electrical|packaging|process|industrial) engineer(?:ing)? intern",
                     row.get("title") or "", re.I):
            continue
        if (not url or not matches_url(row.get("job_url") or "")
                or not (research_intern or re.search(
                    r"\b(?:engineer|engineering|developer|(?:data|research) scientist|member of technical staff|programmer)\b",
                    row.get("title") or "", re.I))
                or re.search(r"\b(?:talent|sales|recruiter|manager|director|head|community)\b",
                             row["title"], re.I)):
            continue
        posting = source_description(row)
        if posting.quality != "source":
            continue
        location = row.get("location") or ""
        remote = row.get("is_remote") is True and not row.get("secondary_locations")
        global_label = re.fullmatch(
            r"(?:Remote(?: - |, ))?(?:Global|Worldwide|Anywhere(?: \(Open Globally\))?)", location, re.I)
        global_title = (token in _LEVER_BOARDS and location.casefold() == "remote"
                        and re.search(r"\(Remote/Anywhere\)$", row["title"], re.I))
        greenhouse_world = (token in _GREENHOUSE_BOARDS and not row.get("secondary_locations")
                            and re.fullmatch(r"Worldwide [-–] Remote", location, re.I))
        if greenhouse_world or (remote and (global_label or global_title)):
            row = dict(row, is_remote=True, hiring_scope="Worldwide")
            explicit.add(url)
        elif (remote and location.casefold() == "remote" and _WORLDWIDE.search(posting.body)
              and not _NO_GLOBAL_REMOTE.search(posting.body)):
            # Preserve the original label. Country and office restrictions
            # in the description still need the normal eligibility checks.
            explicit.add(url)
        elif _NO_SPONSOR.search(posting.body):
            continue
        elif _sponsor_evidence(posting.body) or graduate_sponsorship(row, posting.body):
            explicit.add(url)
        elif not re.search(r"\b(?:visas? (?:sponsorships?|and relocation support)|sponsor (?:work )?visas?)\b",
                           posting.body, re.I):
            continue
        openings.setdefault(url, row)

    def priority(row):
        title = row["title"]
        if EARLY_CAREER.search(title):
            return 0
        if re.search(r"\b(?:senior|staff|lead|principal|sr)\b", title, re.I):
            return 3
        # Multidisciplinary employers also list large numbers of mechanical,
        # electrical and field roles. Reserve room for software before capping.
        return 1 if re.search(r"\b(?:software|backend|frontend|full[- ]?stack|platform|data|cloud|"
                              r"security|devops|machine learning|AI|ML|research)\b", title, re.I) else 2

    # Limit the contribution of any one board without losing graduate postings
    # solely because they are listed after a block of experienced positions.
    # Prefer the newest within each tier, irrespective of vendor sort order.
    ordered = sorted(openings.values(), key=lambda row: str(row.get("date_posted") or ""), reverse=True)
    # Leave ambiguous offers available for review without letting them
    # crowd out an explicit route for the same employer.
    return sorted(ordered, key=lambda r: (posting_key(r["job_url"]) not in explicit, priority(r)))[:12]


REMOTE_BOARDS = {
    "harvey": "Harvey", "langchain": "LangChain", "baseten": "Baseten",
    "PostHog": "PostHog", "polygon-labs": "Polygon Labs",
}

# These boards also publish region-specific roles without visa sponsorship.
# Keep their original restrictions for the per-user eligibility check.
ADDITIONAL_BOARDS = {
    # Verified employer feeds for companies seen in historical search results.
    # Only the employer's current listings participate, never archived ads.
    "openai": "OpenAI", "cerebras": "Cerebras", "Toku": "Toku",
    "Clera": "Clera (recruiting agency)", "legora": "Legora", "weave": "Weave",
    "openrouter": "OpenRouter", "runpod": "Runpod", "weaviate": "Weaviate",
}
ADDITIONAL_GREENHOUSE = {
    "point72": "Point72", "deliveroo": "Deliveroo", "okta": "Okta",
    "quberesearchandtechnologies": "Qube Research & Technologies",
    "careem": "Careem", "sonyinteractiveentertainmentglobal": "PlayStation Global",
    "towerresearchcapital": "Tower Research Capital", "doordashusa": "DoorDash USA",
    "practicebetter": "Practice Better",
}


def _remote_openings(token, rows):
    from pipeline.core_posting import source_description
    from pipeline.core_shortlist import candidate_path_matches
    from pipeline.region_weighting import PATH_LABELS
    link = re.compile(rf"https://jobs\.ashbyhq\.com/{re.escape(token)}/[a-f0-9-]{{36}}/?")
    for row in rows:
        if (row.get("is_remote") is not True or not row.get("date_posted")
                or not link.fullmatch(row.get("job_url") or "")):
            continue
        posting = source_description(row)
        if posting.quality == "source" and candidate_path_matches(row.get("title"), posting.body, PATH_LABELS):
            yield row


def employer_boards():
    """Direct employer boards add coverage independently of scraped aggregators."""
    from pipeline.core_ats import fetch_ashby_jobs, fetch_greenhouse_jobs, fetch_lever_jobs
    from pipeline.international_careers import CAREERS, fetch_careers_jobs

    return [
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
        *((fetch_ashby_jobs, token, name) for token, name in REMOTE_BOARDS.items()),
        *((fetch_ashby_jobs, token, name) for token, name in ADDITIONAL_BOARDS.items()),
        *((fetch_greenhouse_jobs, token, name) for token, name in ADDITIONAL_GREENHOUSE.items()),
        *((fetch_greenhouse_jobs, token, name) for token, name in _GREENHOUSE_BOARDS.items()),
        *((fetch_greenhouse_jobs, token, name) for token, name in SPECIALIST_BOARDS.items()),
        *((fetch_lever_jobs, token, name) for token, name in _LEVER_BOARDS.items()),
        *((fetch_careers_jobs, token, name) for token, (name, _) in CAREERS.items()),
    ]


def _board_counts(rows, now):
    """Aggregate new feed snapshots without recording descriptions or user data."""
    from collections import Counter
    from datetime import datetime, timedelta, timezone
    from pipeline.core_match import classify_posting_location

    counts = Counter()
    for row in rows:
        try:
            published = datetime.fromisoformat(row["date_posted"].replace("Z", "+00:00"))
            if published.tzinfo is None and len(row["date_posted"]) == 10:
                # Match employer_windows for day-only JobPosting dates.
                published = published.replace(tzinfo=timezone.utc)
            age = now - published
            label = "unknown" if age < timedelta() else "fresh" if age <= timedelta(hours=72) else "older"
        except (KeyError, AttributeError, TypeError, ValueError, OverflowError):
            label = "unknown"
        counts[label] += 1
        if label == "fresh" and re.search(r"\b(?:engineer|engineering|developer|scientist|member of technical staff|programmer)\b",
                                         row.get("title") or "", re.I):
            if row.get("hiring_scope") == "Worldwide":
                counts["fresh_tech_worldwide"] += 1
            else:
                counts["fresh_tech_" + classify_posting_location(row)[0]] += 1
    return dict(counts)


def board_openings(token, rows):
    """Apply only public, profile-independent rules before sharing a board."""
    from datetime import datetime, timezone
    from pipeline.board_watch import technical_listings
    if token in ADDITIONAL_BOARDS or token in ADDITIONAL_GREENHOUSE:
        vendor = "ashby" if token in ADDITIONAL_BOARDS else "greenhouse"
        return [dict(row, source="ats_discovery_" + token.lower())
                for row in technical_listings(vendor, token, rows)]
    raw = rows
    scoped = token in _INTERNATIONAL_BOARDS or token in _GREENHOUSE_BOARDS or token in _LEVER_BOARDS
    if scoped:
        rows = _international_openings(token, rows)
    elif token in REMOTE_BOARDS:
        rows = list(_remote_openings(token, rows))
    elif token in SPECIALIST_BOARDS:
        rows = _specialist_openings(token, rows)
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
            if row.get("is_remote") is True and not row.get("secondary_locations")
            and re.fullmatch(r"(?:Remote - )?Global", row.get("location") or "", re.I)
            and not re.search(r"\btalent (?:network|pool|community)\b", row.get("title") or "", re.I)
        ]
    for row in rows:
        row["source"] = "ats_" + token.lower().replace(" ", "-")
        # Only exact requisition labels count. EMEA or company-wide
        # distributed work policies never imply worldwide eligibility.
        if scoped or token in REMOTE_BOARDS:
            continue
        if global_remote_only or re.fullmatch(
            r"Home based - Worldwide|Remote, Global", row.get("location") or "", re.I,
        ):
            row.update(is_remote=True, hiring_scope="Worldwide")
    # The international pass can discard domestic openings before the worker
    # knows who is looking. Reuse the same response for fresh domestic roles.
    if (scoped or token in REMOTE_BOARDS or token in {"ElevenLabs", "cohere"}) and token != "optiverus":
        from pipeline.core_match import posting_key
        vendor = "greenhouse" if token in _GREENHOUSE_BOARDS else "lever" if token in _LEVER_BOARDS else "ashby"
        kept = {posting_key(r["job_url"]) for r in rows}
        rows = rows + [dict(r, source="ats_discovery_" + token.lower().replace(" ", "-"))
                       for r in technical_listings(vendor, token, raw, limit=12)
                       if r["job_url"] not in kept]
    logger.info("Employer snapshot %s: %s", token, _board_counts(rows, datetime.now(timezone.utc)))
    return rows


def fetch_international_employer_jobs(boards=None):
    """Direct fallback for previews and unavailable shared snapshots."""
    if boards is None:
        boards = employer_boards()

    def read_board(spec):
        fetch, token, company = spec
        try:
            rows = board_openings(token, fetch(token, company))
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
    """Keep the worker's zero-based page convention for the public connector."""
    from pipeline.muse import public_jobs
    return parse_themuse_payload({"results": public_jobs(page + 1, category)})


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
