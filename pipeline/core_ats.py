"""
CORE ATS MODULE — boost local-jobs discovery by hitting structured hiring APIs.

Background:
Palestinian IT companies were producing ~0 real jobs via the old DDG-based
local pipeline. The problem isn't our code — it's that DDG/Bing don't reliably
index small-company career pages. The fix is to bypass DDG entirely and talk
to the actual hiring platforms these companies use.

How:
1. Most companies don't write their own careers page. They use a SaaS ATS:
   Greenhouse, Lever, Workable, BambooHR, SmartRecruiters, etc.
2. Each of these has a free public JSON API.
3. We fetch the company's /careers page ONCE, detect the ATS, cache the token.
4. From then on we hit the ATS API directly — clean structured JSON, no HTML.

Public API endpoints used:
  Greenhouse:  GET https://boards-api.greenhouse.io/v1/boards/{token}/jobs?content=true
  Lever:       GET https://api.lever.co/v0/postings/{token}?mode=json
  Workable:    GET https://apply.workable.com/api/v3/accounts/{token}/jobs
  Ashby:       GET https://api.ashbyhq.com/posting-api/job-board/{token}?includeCompensation=true
  Workday:     POST https://{tenant}.{cluster}.myworkdayjobs.com/wday/cxs/{tenant}/{site}/jobs
               (token is encoded as "tenant|cluster|site" — see _parse_workday_token)
  FactorialHR: public tenant board at https://{token}.factorial.com/
               (used by many EU SMBs incl. Palestinian Innotech)

Jina Reader fallback (Wave 2):
  When ATS detection fails on a careers page, the caller can route to Jina
  Reader (https://r.jina.ai/{url}) which extracts clean markdown from ANY
  webpage — including JS-rendered sites. The markdown is then fed to Gemini
  to produce structured job listings. Used as last resort for the Palestinian
  companies pipeline where most career pages aren't on a known ATS.

Cache file:  data/ats_cache.json  (gitignored, regenerated as needed)

Network calls are wrapped in try/except + short timeouts so a slow/down
ATS never blocks the rest of the pipeline.
"""
from __future__ import annotations
import json
import os
import re
import time
from datetime import datetime, timezone

from pipeline.logging_setup import get_logger
from pipeline.run_mode import preview

logger = get_logger(__name__)


ATS_CACHE_FILE = "data/ats_cache.json"
HTTP_TIMEOUT = 8                          # seconds per network call
CACHE_TTL_DAYS = 30                       # re-detect a company's ATS after this many days
USER_AGENT = "Mozilla/5.0 (compatible; JobAlertsBot/1.0)"


# ---------------------------------------------------------------------------
# 1. LinkedIn handle extraction (option C from our plan)
# ---------------------------------------------------------------------------

_LI_HANDLE_RE = re.compile(
    r"linkedin\.com/(?:company|in|school)/([a-zA-Z0-9\-_.]+?)(?:/|$)",
    re.IGNORECASE,
)


def extract_linkedin_handle(url):
    """Pull the company handle out of a LinkedIn URL.

    Accepts any of:
      https://www.linkedin.com/company/adham-inc./
      https://linkedin.com/company/adham-inc
      https://www.linkedin.com/company/alameen-technologies/about/
      linkedin.com/company/foo/posts
    Returns the bare handle (`adham-inc.`, `alameen-technologies`, `foo`),
    or None if no recognizable pattern is found.
    """
    if not url or not isinstance(url, str):
        return None
    match = _LI_HANDLE_RE.search(url)
    if not match:
        return None
    return match.group(1).strip()


# ---------------------------------------------------------------------------
# 2. ATS detection (option A — the smart version)
# ---------------------------------------------------------------------------

# Order matters: more specific patterns first. Each regex captures the ATS token.
# Workday is special: its token is composite (tenant|cluster|site) — see _detect_workday.
_ATS_DETECTORS = [
    ("greenhouse", re.compile(r"boards\.greenhouse\.io/(?:embed/job_board\?for=)?([a-zA-Z0-9\-_]+)", re.IGNORECASE)),
    ("lever",      re.compile(r"jobs\.lever\.co/([a-zA-Z0-9\-_]+)",                                   re.IGNORECASE)),
    ("ashby",      re.compile(r"jobs\.ashbyhq\.com/([a-zA-Z0-9\-_]+)",                                re.IGNORECASE)),
    ("ashby",      re.compile(r"ashbyhq\.com/(?:embed/)?([a-zA-Z0-9\-_]+)",                            re.IGNORECASE)),
    ("workable",   re.compile(r"apply\.workable\.com/([a-zA-Z0-9\-_]+)",                              re.IGNORECASE)),
    ("workable",   re.compile(r"workable\.com/(?:n/)?([a-zA-Z0-9\-_]+)/jobs",                          re.IGNORECASE)),
    ("bamboohr",   re.compile(r"([a-zA-Z0-9\-_]+)\.bamboohr\.com",                                     re.IGNORECASE)),
    ("smartrecruiters", re.compile(r"careers\.smartrecruiters\.com/([a-zA-Z0-9\-_]+)",                 re.IGNORECASE)),
]


def _factorial_tenant(url):
    """Only tenant board links, never asset URLs or a platform-wide hostname."""
    match = re.fullmatch(
        r"https://([a-z0-9][a-z0-9-]{0,62})\.factorial(?:hr)?\.com"
        r"(?:/|/job_posting/[\w-]+/?)?(?:[?#].*)?", str(url), re.I,
    )
    if match:
        token = match[1].lower()
        if token not in {"www", "api", "cdn", "app", "static", "assets", "help", "support"}:
            return token
    return None

# Workday URLs look like `{tenant}.wd{N}.myworkdayjobs.com/{lang}/{site}` (optional
# lang segment). We need all three pieces — tenant, cluster, site — so we handle
# it outside the generic detector and pack them into a single token string.
_WORKDAY_RE = re.compile(
    r"([a-z0-9\-]+)\.(wd\d+)\.myworkdayjobs\.com/(?:[a-zA-Z\-]+/)?([a-zA-Z0-9_\-]+)",
    re.IGNORECASE,
)


def _detect_workday(html):
    """Return ('workday', 'tenant|cluster|site') or (None, None)."""
    if not html:
        return (None, None)
    m = _WORKDAY_RE.search(html)
    if not m:
        return (None, None)
    tenant, cluster, site = m.group(1), m.group(2), m.group(3)
    return ("workday", f"{tenant.lower()}|{cluster.lower()}|{site}")


def _parse_workday_token(token):
    """Unpack 'tenant|cluster|site' back into a tuple. Returns (None, None, None) on garbage."""
    if not token or "|" not in token:
        return (None, None, None)
    parts = token.split("|", 2)
    if len(parts) != 3:
        return (None, None, None)
    return (parts[0], parts[1], parts[2])


def detect_ats_from_html(html):
    """Scan a careers-page HTML body for a known ATS signature.

    Returns (ats_name, token) on first match, (None, None) if no ATS detected.
    Pure-function — easy to unit test without network.

    Workday is checked FIRST because its multi-piece URL is more specific than
    the generic detectors and we don't want a stray 'myworkdayjobs.com' string
    to leak through as a different platform.
    """
    if not html:
        return (None, None)
    wd_ats, wd_token = _detect_workday(html)
    if wd_ats:
        return (wd_ats, wd_token)
    for ats_name, pattern in _ATS_DETECTORS:
        m = pattern.search(html)
        if m:
            return (ats_name, m.group(1))
    if "factorial" in html.lower():
        from bs4 import BeautifulSoup
        soup = BeautifulSoup(html, "html.parser")
        tenants = {_factorial_tenant(a.get("href") or a.get("src"))
                   for a in soup.select("a[href], iframe[src]")}
        tenants.discard(None)
        if len(tenants) == 1:
            return "factorialhr", tenants.pop()
    return (None, None)


def fetch_careers_page(url, *, health=None):
    """One-shot HTTP GET of the careers page. Returns body text or empty string."""
    if not url:
        return ""
    import requests  # lazy — keeps imports cheap for tests that don't need HTTP
    from pipeline.board_health import BoardHealth
    report = BoardHealth("careers", health)
    try:
        r = requests.get(url, timeout=HTTP_TIMEOUT, headers={"User-Agent": USER_AGENT})
        if report.accepted(r) and r.text.strip():
            return r.text
        if r.status_code == 200:
            report.counts["unsupported"] += 1
    except Exception:
        report.counts["failed"] += 1
    report.finish([])
    return ""


# ---------------------------------------------------------------------------
# 3. Per-platform job fetchers — each returns a list of normalized job dicts
#    matching the shape the rest of the pipeline expects:
#      {title, company, location, job_url, description, job_type, date_posted}
# ---------------------------------------------------------------------------

def advertised_job_type(value):
    """Map only explicit, unambiguous feed values to supported search preferences."""
    if isinstance(value, list):
        value = value[0] if len(value) == 1 else None
    kind = re.sub(r"[-_ ]", "", str(value or "").casefold())
    return {
        "fulltime": "fulltime", "parttime": "parttime",
        "intern": "internship", "internship": "internship",
        "contract": "contract", "contractor": "contract",
    }.get(kind)


def _normalize_job(title, company, location, job_url, description, date_posted, job_type=None,
                   description_completeness="partial"):
    return {
        "title": title or "",
        "company": company or "",
        "location": location or "Remote/Unspecified",
        "job_url": job_url or "",
        "description": description or "",
        "description_completeness": description_completeness,
        "job_type": job_type or "fulltime",
        "job_type_is_inferred": not job_type,
        "date_posted": date_posted or "",
    }


def fetch_greenhouse_jobs(token, company_name, *, reader=None):
    """https://boards-api.greenhouse.io/v1/boards/{token}/jobs?content=true (public, no auth).

    The `content=true` query param makes Greenhouse inline each job's full
    description in the same response, avoiding one request per job.
    """
    import requests
    url = f"https://boards-api.greenhouse.io/v1/boards/{token}/jobs?content=true"
    if reader is not None:
        return reader(url, parse_greenhouse_payload, company_name, "greenhouse")
    try:
        r = requests.get(url, timeout=HTTP_TIMEOUT, headers={"User-Agent": USER_AGENT})
        r.raise_for_status()
        payload = r.json()
    except Exception as e:
        logger.warning("ATS greenhouse: %s fetch failed: %s", company_name, str(e)[:120])
        return []
    return parse_greenhouse_payload(payload, company_name)


def parse_greenhouse_payload(payload, company_name):
    """Pure parsing — separate from network so tests can pin payload shape.

    With `?content=true`, each job carries an HTML-encoded `content` field.
    We strip the HTML tags so downstream consumers (embedding, AI, viability
    pre-screen) all see clean plain text.
    """
    out = []
    for j in (payload or {}).get("jobs", []) or []:
        if not isinstance(j, dict):
            continue
        loc = ""
        if isinstance(j.get("location"), dict):
            loc = j["location"].get("name", "") or ""
        # A city by itself cannot establish domestic eligibility. Accept a
        # single corroborating office only, never a remote or regional label.
        offices = j.get("offices")
        if (isinstance(loc, str) and isinstance(offices, list) and len(offices) == 1
                and isinstance(offices[0], dict) and loc == offices[0].get("name")
                and re.fullmatch(r"[^\W\d_][\w .'-]+", loc) and not re.search(r"\bremote\b", loc, re.I)):
            address = offices[0].get("location")
            if isinstance(address, str) and address.startswith(loc + ", "):
                loc = address
        employment = next((field.get("value") for field in j.get("metadata") or []
                           if isinstance(field, dict) and field.get("name") in
                           {"Employment Length", "Employment Type", "Job Type"}), None)
        out.append(_normalize_job(
            title=j.get("title", ""),
            company=company_name,
            location=loc,
            job_url=j.get("absolute_url", ""),
            description=_clean_greenhouse_content(j.get("content", "")),
            description_completeness="full",
            job_type=advertised_job_type(employment),
            date_posted=j.get("first_published") or "",
        ))
    return out


def _clean_greenhouse_content(content):
    """Strip HTML tags + unescape entities from Greenhouse's `content` field.

    Greenhouse stores the description as HTML-escaped HTML. Preserve paragraphs
    and headings when converting it to plain text.
    """
    if not content:
        return ""
    import html as _html
    from pipeline.core_posting import clean_description
    return clean_description(_html.unescape(content))


def fetch_lever_jobs(token, company_name, *, reader=None):
    """https://api.lever.co/v0/postings/{token}?mode=json (public, no auth)."""
    import requests
    url = f"https://api.lever.co/v0/postings/{token}?mode=json"
    if reader is not None:
        return reader(url, parse_lever_payload, company_name, "lever")
    try:
        r = requests.get(url, timeout=HTTP_TIMEOUT, headers={"User-Agent": USER_AGENT})
        r.raise_for_status()
        payload = r.json()
    except Exception as e:
        logger.warning("ATS lever: %s fetch failed: %s", company_name, str(e)[:120])
        return []
    return parse_lever_payload(payload, company_name)


def parse_lever_payload(payload, company_name):
    from pipeline.core_posting import clean_description

    out = []
    for j in (payload or []):
        if not isinstance(j, dict):
            continue
        cats = j.get("categories", {}) or {}
        sections = [clean_description(j.get("descriptionPlain") or j.get("description"))]
        for section in j.get("lists") or ():
            if isinstance(section, dict):
                sections.append(clean_description(section.get("text")))
                sections.append(clean_description(section.get("content")))
        sections.append(clean_description(j.get("additionalPlain") or j.get("additional")))
        out.append(_normalize_job(
            title=j.get("text", ""),
            company=company_name,
            location=cats.get("location", "") or "",
            job_url=j.get("hostedUrl", ""),
            description="\n".join(filter(None, sections)),
            description_completeness="full",
            date_posted=_lever_ms_to_iso(j.get("createdAt")),
            job_type=advertised_job_type(cats.get("commitment")),
        ))
        # Some Lever boards advertise a global label alongside a finite
        # list of countries. Preserve any narrower locations for review.
        locations = cats.get("allLocations")
        if isinstance(locations, list):
            others = [x.strip() for x in locations if isinstance(x, str) and x.strip()
                      and x.strip().casefold() != out[-1]["location"].strip().casefold()]
            if others:
                out[-1]["secondary_locations"] = others
        valid_locations = locations is None or (isinstance(locations, list)
                                                and all(isinstance(x, str) and x.strip() for x in locations))
        if j.get("workplaceType") == "remote" and valid_locations:
            out[-1]["is_remote"] = True
    return out


def _lever_ms_to_iso(ms):
    if not ms:
        return ""
    try:
        return datetime.fromtimestamp(int(ms) / 1000, tz=timezone.utc).isoformat()
    except (ValueError, TypeError, OverflowError, OSError):
        return ""


def fetch_workable_jobs(token, company_name):
    """https://apply.workable.com/api/v3/accounts/{token}/jobs (public, no auth)."""
    import requests
    url = f"https://apply.workable.com/api/v3/accounts/{token}/jobs"
    try:
        r = requests.get(url, timeout=HTTP_TIMEOUT, headers={"User-Agent": USER_AGENT})
        r.raise_for_status()
        payload = r.json()
    except Exception as e:
        logger.warning("ATS workable: %s fetch failed: %s", company_name, str(e)[:120])
        return []
    return parse_workable_payload(payload, company_name, token)


def parse_workable_payload(payload, company_name, token=""):
    out = []
    for j in (payload or {}).get("jobs", []) or []:
        loc_dict = j.get("location") or {}
        loc = ", ".join(filter(None, [loc_dict.get("city"), loc_dict.get("country")]))
        # Workable usually doesn't include a direct apply URL in the list endpoint —
        # construct one from the shortcode if available, else fall back to account-level URL.
        shortcode = j.get("shortcode") or j.get("id") or ""
        url = (
            f"https://apply.workable.com/{token}/j/{shortcode}/"
            if token and shortcode else
            j.get("url", "") or j.get("apply_url", "")
        )
        out.append(_normalize_job(
            title=j.get("title", ""),
            company=company_name,
            location=loc or "Remote/Unspecified",
            job_url=url,
            description=j.get("description", "") or "",
            date_posted=j.get("published_on", "") or j.get("created_at", ""),
        ))
    return out


def fetch_ashby_jobs(token, company_name, *, reader=None):
    """https://api.ashbyhq.com/posting-api/job-board/{token}?includeCompensation=true (public, no auth)."""
    import requests
    url = f"https://api.ashbyhq.com/posting-api/job-board/{token}?includeCompensation=true"
    if reader is not None:
        return reader(url, parse_ashby_payload, company_name, "ashby")
    try:
        r = requests.get(url, timeout=HTTP_TIMEOUT, headers={"User-Agent": USER_AGENT})
        r.raise_for_status()
        payload = r.json()
    except Exception as e:
        logger.warning("ATS ashby: %s fetch failed: %s", company_name, str(e)[:120])
        return []
    return parse_ashby_payload(payload, company_name)


def parse_ashby_payload(payload, company_name):
    """Pure parser for Ashby's job board response.

    Shape:
      {"apiVersion": "...", "jobs": [
        {"id": "...", "title": "...", "location": "...", "department": "...",
         "employmentType": "FullTime", "jobUrl": "https://jobs.ashbyhq.com/.../...",
         "publishedAt": "ISO8601", "descriptionPlain": "...", ...}
      ]}
    """
    out = []
    for j in (payload or {}).get("jobs", []) or []:
        if not isinstance(j, dict) or j.get("isListed") is False:
            continue
        # Ashby usually exposes a plain string `location` but sometimes nests it.
        loc = j.get("location", "")
        if isinstance(loc, dict):
            loc = loc.get("name", "") or ""
        address = j.get("address")
        postal = address.get("postalAddress") if isinstance(address, dict) else None
        if (isinstance(postal, dict) and j.get("isRemote") is False
                and not j.get("secondaryLocations") and isinstance(loc, str)
                and loc and loc == postal.get("addressLocality") and loc.lower() != "remote"
                and isinstance(postal.get("addressCountry"), str) and postal["addressCountry"]):
            loc = f"{loc}, {postal['addressCountry']}"
        out.append(_normalize_job(
            title=j.get("title", ""),
            company=company_name,
            location=loc,
            job_url=j.get("jobUrl", "") or j.get("applyUrl", ""),
            description=j.get("descriptionPlain", "") or j.get("descriptionHtml", "") or "",
            description_completeness="full",
            date_posted=j.get("publishedAt") or "",
            job_type=advertised_job_type(j.get("employmentType")),
        ))
        places = []
        for item in j.get("secondaryLocations") or []:
            place = item.get("location") or item.get("name") if isinstance(item, dict) else item
            if isinstance(place, str) and place.strip():
                places.append(place.strip())
        if places:
            out[-1]["secondary_locations"] = places
        if j.get("isRemote") is True and j.get("workplaceType") in ("Remote", None):
            out[-1]["is_remote"] = True
        elif j.get("isRemote") is False or j.get("workplaceType") in ("OnSite", "Hybrid"):
            out[-1]["is_remote"] = False
    return out


def fetch_workday_jobs(token, company_name):
    """POST https://{tenant}.{cluster}.myworkdayjobs.com/wday/cxs/{tenant}/{site}/jobs.

    Token format: 'tenant|cluster|site' — see _detect_workday + _parse_workday_token.
    Workday's API is POST-only with a JSON body specifying paging + search text.
    """
    import requests
    tenant, cluster, site = _parse_workday_token(token)
    if not tenant or not cluster or not site:
        logger.warning("ATS workday: %s skipped: malformed token %r", company_name, token)
        return []
    url = f"https://{tenant}.{cluster}.myworkdayjobs.com/wday/cxs/{tenant}/{site}/jobs"
    body = {"limit": 20, "offset": 0, "searchText": ""}
    try:
        r = requests.post(
            url, json=body, timeout=HTTP_TIMEOUT,
            headers={"User-Agent": USER_AGENT, "Accept": "application/json", "Content-Type": "application/json"},
        )
        r.raise_for_status()
        payload = r.json()
    except Exception as e:
        logger.warning("ATS workday: %s fetch failed: %s", company_name, str(e)[:120])
        return []
    return parse_workday_payload(payload, company_name, tenant=tenant, cluster=cluster, site=site)


def parse_workday_payload(payload, company_name, tenant="", cluster="", site=""):
    """Pure parser for Workday's CXS /jobs response.

    Shape:
      {"total": N, "jobPostings": [
        {"title": "...", "externalPath": "/job/.../...",
         "locationsText": "Remote, USA", "postedOn": "Posted Yesterday", "bulletFields": []}
      ]}

    `externalPath` is a relative URL — we glue the public origin back on so the
    resulting job_url opens directly in a browser.
    """
    out = []
    base = f"https://{tenant}.{cluster}.myworkdayjobs.com" if tenant and cluster else ""
    for j in (payload or {}).get("jobPostings", []) or []:
        if not isinstance(j, dict):
            continue
        path = j.get("externalPath", "") or ""
        if path and base and path.startswith("/"):
            job_url = f"{base}/{site}{path}" if site else f"{base}{path}"
        else:
            job_url = path
        out.append(_normalize_job(
            title=j.get("title", ""),
            company=company_name,
            location=j.get("locationsText", "") or "",
            job_url=job_url,
            description="",                       # resolved from the requisition detail
            date_posted=j.get("postedOn", "") or "",
        ))
    return out


def _factorial_posting(page, slug, url, company):
    """Require one role body and a live apply link for this exact requisition."""
    from pipeline.core_posting import clean_description, source_description

    titles = page.select("h1")
    bodies = page.select("div.styledText")
    if (len(titles) != 1 or len(bodies) != 1
            or not page.find("a", href=f"/apply/{slug}")):
        return None
    metadata = [item.get_text(" ", strip=True) for item in page.select("li.flex")
                if bodies[0] not in item.parents]
    location = next((item for item in metadata if re.search(
        r"\b(?:Ramallah|Nablus|Palestine|Gaza|Hebron|Jenin|Bethlehem|Jerusalem)\b", item, re.I)), "")
    types = {kind for value in metadata if (kind := advertised_job_type(value))}
    job = _normalize_job(titles[0].get_text(" ", strip=True), company, location, url,
                         clean_description(str(bodies[0])), "", types.pop() if len(types) == 1 else None,
                         "full")
    job["source"] = "ats_factorial"
    if job["title"] and source_description(job).quality == "source":
        return job
    return None


def _factorial_links(board, base):
    pattern = re.compile(rf"(?:{re.escape(base)}|/)job_posting/([\w-]+-\d+)/?")
    for link in board.select("a[href]"):
        if match := pattern.fullmatch(link["href"]):
            yield f"{base}job_posting/{match[1]}", match[1]


def _birdie_links(board, base):
    for link in board.select("a[href]"):
        match = re.fullmatch(r"(?:https://www\.birdie-mena\.com)?/careers/([\w-]+)/?", link["href"])
        labels = list(link.stripped_strings)
        if match and len(labels) >= 2 and labels[0] == "OPEN":
            yield f"{base}/{match[1]}", labels[1]


def _birdie_posting(page, title, url, company):
    from pipeline.core_posting import clean_description

    sections = page.select("main .career")
    if len(sections) != 1:
        return None
    section = sections[0]
    heading = section.select_one("h1")
    if (not heading or heading.get_text(" ", strip=True) != title
            or next(section.stripped_strings, "") != "OPEN"
            or not page.find("link", rel="canonical", href=url)):
        return None
    body = clean_description(str(section))
    if "Responsibilities" not in body or not re.search(r"Qualifications|Requirements", body):
        return None
    job = _normalize_job(title, company, "", url, body, "",
                         advertised_job_type(list(section.stripped_strings)[1]),
                         "full")
    job["source"] = "ats_birdie"
    return job


def _klinico_links(board, base):
    for link in board.select("a[href]"):
        match = re.fullmatch(r"/careers/([a-z0-9-]+)/?", link["href"])
        title = link.select_one("h2")
        if match and title and title.get_text(strip=True):
            yield f"{base}/{match[1]}", title.get_text(" ", strip=True)


def _klinico_posting(page, title, url, company):
    """Keep the hiring criteria and their section headings, omit form fields."""
    articles = page.select("main article")
    if len(articles) != 1 or not page.find("link", rel="canonical", href=url.replace("://www.", "://")):
        return None
    article = articles[0]
    headings = article.select("h1")
    if (len(headings) != 1 or headings[0].get_text(" ", strip=True) != title
            or not article.select_one("section form")
            or not any(h.get_text(" ", strip=True) == "You probably fit if" for h in article.select("h2"))):
        return None
    for form in article.select("section:has(form)"):
        form.decompose()
    location = next((s for s in article.stripped_strings if re.fullmatch(
        r"Ramallah(?:,? or remote(?: within [^.!?]{1,60})?)?", s, re.I)), "")
    kind = "internship" if re.search(r"\bintern(?:ship)?\b", title, re.I) else None
    job = _normalize_job(title, company, location, url, article.get_text("\n", strip=True), "", kind, "full")
    job["source"] = "ats_klinico"
    return job


def _harri_links(board, base):
    for link in board.select("a[href]"):
        match = re.fullmatch(r"(?:https://harri\.com)?/careers_palestine/job/((\d+)-[\w-]+)", link["href"])
        if match:
            yield f"{base}/job/{match[1]}", match[2]


def _harri_posting(page, job_id, url, company):
    from pipeline.core_jobsps import parse_jobposting_ld
    from pipeline.core_posting import job_postings

    records = list(job_postings(page))
    if len(records) != 1 or not page.find("link", rel="canonical", href=url):
        return None
    record = records[0]
    org = record.get("hiringOrganization")
    if not isinstance(org, dict) or org.get("sameAs") != "https://harri.com/careers_palestine":
        return None
    job = parse_jobposting_ld(str(page), url, 60, expected_id=job_id, source="ats_harri")
    if job:
        for key in ("experienceRequirements", "skills"):
            value = record.get(key)
            if isinstance(value, str) and value not in job["description"]:
                job["description"] += f"\n{key}: {value}"
    return job


_DIRECT_BOARDS = {
    "https://www.klinico.co/careers": ("klinico", _klinico_links, _klinico_posting),
    "https://www.birdie-mena.com/careers": ("birdie", _birdie_links, _birdie_posting),
    "https://harri.com/careers_palestine": ("harri", _harri_links, _harri_posting),
}


def _direct_jobs(base, company_name, report, discover, parse):
    """Only follow exact employer requisitions, with per-board limits."""
    import requests
    from bs4 import BeautifulSoup
    from pipeline.core_posting import source_description

    def read(url):
        try:
            response = requests.get(url, headers={"User-Agent": USER_AGENT},
                                    timeout=HTTP_TIMEOUT, allow_redirects=False)
        except requests.RequestException:
            report.counts["failed"] += 1
            return None
        if report.accepted(response):
            return BeautifulSoup(response.text, "html.parser")
        return None

    deadline = time.monotonic() + 30
    board = read(base)
    if board is None:
        return report.finish([])
    links = dict(discover(board, base))
    report.counts["discovered"] = len(links)
    if not links and not re.search(r"\bno (?:open positions|job openings|vacancies)\b",
                                   board.get_text(" ", strip=True), re.I):
        report.counts["unsupported"] += 1
    jobs = []
    for index, (url, key) in enumerate(links.items()):
        if report.stop:
            break
        if index >= 20 or time.monotonic() >= deadline:
            report.counts["limited"] += len(links) - index
            break
        page = read(url)
        if page is None:
            continue
        try:
            job = parse(page, key, url, company_name)
        except (ValueError, TypeError, KeyError, AttributeError, IndexError):
            report.counts["unsupported"] += 1
            continue
        if job and source_description(job).quality == "source":
            jobs.append(job)
        else:
            report.counts["unsupported"] += 1
    return report.finish(jobs)


def fetch_factorialhr_jobs(token, company_name, *, health=None):
    """Read the public tenant board directly. The old API returns 404."""
    from pipeline.board_health import BoardHealth

    report = BoardHealth("factorial", health)
    base = f"https://{token}.factorial.com/"
    if not token or _factorial_tenant(base) != token:
        report.counts["unsupported"] += 1
        return report.finish([])
    return _direct_jobs(base, company_name, report, _factorial_links, _factorial_posting)


def parse_factorialhr_payload(payload, company_name, token=""):
    """Pure parser for FactorialHR's ATS API response.

    Tolerant to several shapes the endpoint returns across versions:
      - Bare list: [{...}, {...}]
      - Wrapped under "jobs" key: {"jobs": [{...}]}
      - Wrapped under "data" key: {"data": [{...}]}

    Each job entry typically has: id, title, description, locations,
    employment_type, url, slug. The public-facing apply URL pattern is
    `{token}.factorialhr.com/job_posting/{slug}` if `url` isn't explicit.
    """
    if isinstance(payload, list):
        items = payload
    elif isinstance(payload, dict):
        items = payload.get("jobs") or payload.get("data") or []
    else:
        items = []

    out = []
    for j in items or []:
        if not isinstance(j, dict):
            continue
        # FactorialHR uses different keys depending on the org's setup;
        # try them in order and fall back to empty string.
        loc = ""
        loc_field = j.get("locations") or j.get("location") or j.get("city")
        if isinstance(loc_field, list):
            # Sometimes a list of dicts, sometimes a list of strings.
            parts = []
            for x in loc_field:
                if isinstance(x, dict):
                    parts.append(x.get("name", "") or x.get("city", "") or "")
                elif isinstance(x, str):
                    parts.append(x)
            loc = ", ".join(p for p in parts if p)
        elif isinstance(loc_field, dict):
            loc = loc_field.get("name", "") or loc_field.get("city", "") or ""
        elif isinstance(loc_field, str):
            loc = loc_field

        emp_type = (j.get("employment_type", "") or j.get("contract_type", "") or "").lower()
        job_type = "internship" if "intern" in emp_type else "fulltime"

        # Construct apply URL if the API didn't supply one.
        job_url = j.get("url") or j.get("apply_url") or ""
        if not job_url and token:
            slug = j.get("slug") or j.get("id") or ""
            if slug:
                job_url = f"https://{token}.factorialhr.com/job_posting/{slug}"

        # Description may be HTML; let downstream HTML-stripping in core_ai
        # handle that. We just pass the raw text/HTML through.
        description = j.get("description", "") or j.get("description_plain", "") or ""

        out.append(_normalize_job(
            title=j.get("title", "") or j.get("name", ""),
            company=company_name,
            location=loc,
            job_url=job_url,
            description=description,
            description_completeness="full",
            date_posted=j.get("published_at", "") or j.get("created_at", "") or "",
            job_type=job_type,
        ))
    return out


# Dispatch table so callers don't need to switch/case.
_ATS_FETCHERS = {
    "greenhouse":  fetch_greenhouse_jobs,
    "lever":       fetch_lever_jobs,
    "workable":    fetch_workable_jobs,
    "ashby":       fetch_ashby_jobs,
    "workday":     fetch_workday_jobs,
    "factorialhr": fetch_factorialhr_jobs,
}


# ---------------------------------------------------------------------------
# 4. Cache layer — avoids re-detecting the ATS every run
# ---------------------------------------------------------------------------

class AtsCache:
    """{company_name -> {ats, token, detected_at}} persisted as JSON.

    Entries older than CACHE_TTL_DAYS are treated as misses so we re-detect
    if a company changes platform. Failed detections (ats=None) are also
    cached but with a shorter implicit TTL — caller decides whether to retry.
    """
    def __init__(self, filepath=ATS_CACHE_FILE):
        self.filepath = filepath
        self.data = {}
        self.load()

    def load(self):
        if not os.path.exists(self.filepath):
            return
        try:
            with open(self.filepath, "r", encoding="utf-8") as f:
                self.data = json.load(f) or {}
        except Exception as e:
            logger.warning("AtsCache load failed: %s", e)
            self.data = {}

    def save(self):
        try:
            d = os.path.dirname(self.filepath)
            if d:
                os.makedirs(d, exist_ok=True)
            with open(self.filepath, "w", encoding="utf-8") as f:
                json.dump(self.data, f, indent=2)
        except Exception as e:
            logger.warning("AtsCache save failed: %s", e)

    def get(self, company_name):
        entry = self.data.get(company_name)
        if not entry:
            return None
        # Expire stale detections so we re-check periodically.
        detected = entry.get("detected_at")
        if detected:
            try:
                dt = datetime.fromisoformat(detected.replace("Z", "+00:00"))
                age_days = (datetime.now(timezone.utc) - dt).days
                if age_days > CACHE_TTL_DAYS:
                    return None
            except Exception:
                pass
        return entry

    def set(self, company_name, ats, token):
        self.data[company_name] = {
            "ats": ats,
            "token": token,
            "detected_at": datetime.now(timezone.utc).isoformat(),
        }


# ---------------------------------------------------------------------------
# Careers-page extraction cache — skip the Gemini call on repeat ticks.
# ---------------------------------------------------------------------------
# The careers (BS4/Jina → Gemini) extraction is the bulk of Gemini Flash Lite
# RPD. The shared local collection runs once per TICK, but with several users on
# different schedules there are multiple productive ticks a day — each re-running
# the SAME extraction for the same companies. This cache stores the extracted
# job list per careers URL with a sub-day TTL so repeat ticks reuse it instead of
# re-calling Gemini. Empty results are cached too (a page with no openings is the
# common case for small companies — no point re-asking Gemini every tick).
#
# Persistence across workflow runs comes from caching data/ in CI (actions/cache
# in multi_user.yml); within a single run it lives in memory + this file.
CAREERS_CACHE_FILE = "data/careers_cache.json"
# Sub-24h on purpose: long enough that all of a day's ticks share one extraction,
# short enough that a page's new postings surface within a day.
CAREERS_CACHE_TTL_HOURS = 18

_CAREERS_CACHE = None  # lazy module-level singleton: {url: {jobs, fetched_at}}


def _careers_cache():
    """Lazy-load the careers cache singleton from disk (empty on any error)."""
    global _CAREERS_CACHE
    if _CAREERS_CACHE is None:
        data = {}
        if os.path.exists(CAREERS_CACHE_FILE):
            try:
                with open(CAREERS_CACHE_FILE, "r", encoding="utf-8") as f:
                    data = json.load(f) or {}
            except Exception as e:
                logger.warning("CareersCache load failed: %s", e)
        _CAREERS_CACHE = data
    return _CAREERS_CACHE


def careers_cache_get(url):
    """Return the cached job list for a careers URL, or None on miss/stale.

    None means "not cached / expired → go extract". An empty LIST is a valid
    cached result (the page had no jobs last time) and is returned as []."""
    if not url:
        return None
    entry = _careers_cache().get(url)
    if not entry:
        return None
    ts = entry.get("fetched_at")
    if ts:
        try:
            dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
            age_h = (datetime.now(timezone.utc) - dt).total_seconds() / 3600.0
            if age_h > CAREERS_CACHE_TTL_HOURS:
                return None
        except Exception:
            return None
    jobs = entry.get("jobs")
    return jobs if isinstance(jobs, list) else None


def careers_cache_set(url, jobs):
    """Cache the extracted job list (possibly empty) for a careers URL."""
    if not url:
        return
    _careers_cache()[url] = {
        "jobs": jobs if isinstance(jobs, list) else [],
        "fetched_at": datetime.now(timezone.utc).isoformat(),
    }


def save_careers_cache():
    """Persist the careers cache to disk. Best-effort; called once per run."""
    if _CAREERS_CACHE is None:
        return
    try:
        d = os.path.dirname(CAREERS_CACHE_FILE)
        if d:
            os.makedirs(d, exist_ok=True)
        with open(CAREERS_CACHE_FILE, "w", encoding="utf-8") as f:
            json.dump(_CAREERS_CACHE, f, indent=2)
    except Exception as e:
        logger.warning("CareersCache save failed: %s", e)


# ---------------------------------------------------------------------------
# 5. Custom-careers-page fallback (Wave 2 + Wave 3) — for pages with no ATS
# ---------------------------------------------------------------------------
#
# Many Palestinian companies host custom HTML / JS-rendered careers pages with
# no SaaS ATS at all. Two-tier extraction:
#
#   Tier 1 — BeautifulSoup on the careers HTML we ALREADY fetched during ATS
#            detection. Free, instant, works for SSR sites (which is most
#            company careers pages).
#   Tier 2 — Jina Reader (https://r.jina.ai/) renders JS and returns markdown.
#            Only used when Tier 1 yields ~no text (true SPA / React shell).
#
# Both tiers feed the same Gemini prompt that structures the text into job
# listings. Tier 2 is roughly 5-10x slower and uses an external rate-limited
# service, so the tiered approach is a real latency / reliability win.

JINA_BASE_URL = "https://r.jina.ai/"
JINA_TIMEOUT = 20                                  # Jina renders the page; needs more headroom

# Hard ceilings to keep the Gemini call cheap when a careers page is enormous.
JINA_MAX_MARKDOWN_CHARS = 12000

# Tier-1 BS extraction needs at least this many chars of meaningful text to be
# trusted. Below this we assume the page is SPA / JS-rendered and fall through
# to Jina (Tier 2).
BS_MIN_USEFUL_CHARS = 500


_JINA_PROMPT_TEMPLATE = """You are extracting job listings from a company's careers-page content.

Company: {company_name}
Source URL: {careers_url}

The content below was fetched from the careers page. Find every distinct job
listing it advertises. For each listing, return a JSON object with these
exact keys:
  - title            (job title as written)
  - location         (city/country/remote — leave empty string if not stated)
  - job_url          (absolute URL to the job posting; empty string if not on page)
  - description      (one or two sentences summarising the role; empty if none)
  - date_posted      (date string if shown, else empty)

Return a JSON object: {{"jobs": [ ... ]}}

CRITICAL RULES:
- Only include real job postings. Skip generic "Send us your CV" / "Join our
  talent pool" sections that aren't tied to a specific role.
- If the page advertises NO open positions, return {{"jobs": []}}.
- Output VALID JSON only. No prose, no markdown fences.

--- CONTENT START ---
{markdown}
--- CONTENT END ---
"""


def extract_text_from_html(html):
    """Strip scripts/styles/nav from HTML and return clean visible text.

    Used as the Tier-1 extractor for ATS-less careers pages. Cheap because we
    already have the HTML in memory from the ATS-detection fetch.
    Returns "" if BS4 isn't installed or parsing fails.
    """
    if not html:
        return ""
    try:
        from bs4 import BeautifulSoup
        soup = BeautifulSoup(html, "html.parser")
        for tag in soup(["script", "style", "noscript", "svg", "select"]):
            tag.decompose()
        for item in soup.select("[data-common--options-widget-target], [data-faceted-search-count], nav, footer"):
            item.decompose()
        text = soup.get_text(separator=" ")
    except Exception as e:
        logger.warning("BS4 extraction failed: %s", str(e)[:120])
        return ""
    return re.sub(r"\s+", " ", text).strip()


def fetch_jina_markdown(careers_url):
    """Hit Jina Reader and return the extracted markdown (or empty string)."""
    if not careers_url:
        return ""
    import requests
    url = JINA_BASE_URL + careers_url
    try:
        r = requests.get(url, timeout=JINA_TIMEOUT, headers={"User-Agent": USER_AGENT, "Accept": "text/plain"})
        if r.status_code == 200:
            return r.text or ""
        logger.warning("Jina: %s returned HTTP %s", careers_url, r.status_code)
    except Exception as e:
        logger.warning("Jina: fetch failed for %s: %s", careers_url, str(e)[:120])
    return ""


def parse_jina_jobs_response(text, company_name):
    """Pure parser. Accepts whatever Gemini returns and yields normalized job dicts.

    Tolerates: bare JSON object, JSON inside ```json fences, leading/trailing prose.
    """
    if not text:
        return []
    cleaned = text.strip()
    # Strip markdown fences if the model wrapped its JSON despite our instructions.
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```\s*$", "", cleaned)
    # Carve out the first {...} block in case there's leading prose.
    first_brace = cleaned.find("{")
    last_brace = cleaned.rfind("}")
    if first_brace == -1 or last_brace == -1 or last_brace <= first_brace:
        return []
    try:
        payload = json.loads(cleaned[first_brace : last_brace + 1])
    except Exception:
        return []
    out = []
    for j in (payload or {}).get("jobs", []) or []:
        if not isinstance(j, dict):
            continue
        title = (j.get("title") or "").strip()
        if not title:
            continue                                # skip placeholders
        job = _normalize_job(
            title=title,
            company=company_name,
            location=(j.get("location") or "").strip(),
            job_url=(j.get("job_url") or "").strip(),
            description=(j.get("description") or "").strip(),
            date_posted=(j.get("date_posted") or "").strip(),
        )
        job["source"] = "careers_summary"
        out.append(job)
    return out


def _gemini_structure_jobs(text_content, careers_url, company_name, gemini_api_key,
                           source_label, model="gemini-3.1-flash-lite"):
    """Send extracted text (either BS4 or Jina) to Gemini for job-list structuring.

    Returns a normalized job list, or [] if anything goes wrong. `source_label`
    is purely cosmetic (used in print statements so you can tell which tier
    contributed).
    """
    if not text_content.strip() or not gemini_api_key:
        return []
    truncated = text_content[:JINA_MAX_MARKDOWN_CHARS]
    prompt = _JINA_PROMPT_TEMPLATE.format(
        company_name=company_name,
        careers_url=careers_url,
        markdown=truncated,
    )
    try:
        from google import genai                   # lazy — keeps QA imports cheap
        from pipeline.core_llm import throttle_gemini  # share the Gemini 15-RPM budget
        # Bound a slow page extraction so other employers keep their turn.
        client = genai.Client(api_key=gemini_api_key, http_options={
            "timeout": 20_000, "retry_options": {"attempts": 1},
        })
        # Pace this on the SAME per-account bucket as the verdict path, so the
        # two Flash Lite paths never burst the shared per-minute limit between them.
        throttle_gemini(gemini_api_key)
        from pipeline.review_dispatch import active, contact_free, public_call
        if active():
            prompt = contact_free(prompt)
        response = public_call("public_text", model, prompt,
            lambda: client.models.generate_content(model=model, contents=prompt))
        text = getattr(response, "text", "") or ""
        # Tally this call into the usage tracker. These careers-page extraction
        # calls were previously invisible to the dashboard — they're the bulk of
        # Gemini Flash Lite RPD, so leaving them untracked badly under-counts
        # usage. Best-effort: tracking must never break extraction.
        try:
            from pipeline.core_llm_usage import get_tracker, extract_tokens
            get_tracker().record("Gemini", model, ok=True, tokens=extract_tokens(response))
        except Exception:
            pass
    except Exception as e:
        try:
            from pipeline.core_llm_usage import get_tracker
            get_tracker().record("Gemini", model, ok=False)
        except Exception:
            pass
        logger.warning("%s+Gemini extraction failed for %s: %s", source_label, company_name, str(e)[:120])
        return []
    finally:
        # This stage can be killed at the collection deadline. Store each
        # completed extraction now, without billing it to the first job seeker.
        if not preview.get() and os.environ.get("JOB_ALERTS_SHARED_COLLECTION") == "1":
            try:
                from pipeline.core_supabase import get_service_client
                from pipeline.usage_store import flush_usage
                flush_usage(get_service_client(), None, "Local collection")
            except Exception:
                logger.warning("Unable to save shared collection usage")
    jobs = parse_jina_jobs_response(text, company_name)
    if jobs:
        logger.info("%s fallback: extracted %d job(s) for %s", source_label, len(jobs), company_name)
    return jobs


def extract_jobs_via_jina(careers_url, company_name, gemini_api_key,
                          model="gemini-3.1-flash-lite"):
    """Tier-2 only: Jina Reader -> Gemini structuring.

    Kept as a thin wrapper for backward compatibility and for callers that
    want to skip Tier 1 entirely (e.g. when they don't have the HTML cached).
    """
    if not careers_url or not gemini_api_key:
        return []
    markdown = fetch_jina_markdown(careers_url)
    return _gemini_structure_jobs(markdown, careers_url, company_name, gemini_api_key,
                                  source_label="Jina", model=model)


def _attach_careers_evidence(html, careers_url, jobs):
    """Recover employer links discarded by plain-text extraction, without more HTTP."""
    from bs4 import BeautifulSoup
    from urllib.parse import urljoin, urlsplit

    soup = BeautifulSoup(html, "html.parser")
    links = {}
    for anchor in soup.select("a[href]"):
        href = anchor["href"].strip()
        if not href or href.startswith(("#", "?")):
            continue
        try:
            url = urljoin(careers_url, href)
            target = urlsplit(url)
            if (target.scheme != "https" or target.netloc != urlsplit(careers_url).netloc
                    or not re.search(r"/(?:careers|jobs|o|vacancies)/[^/]+", target.path, re.I)
                    or target.path.rstrip("/") == urlsplit(careers_url).path.rstrip("/")):
                continue
        except ValueError:
            continue
        for label in [anchor.get_text(" ", strip=True), *anchor.stripped_strings]:
            links.setdefault(" ".join(label.casefold().split()), set()).add(url)
    for job in jobs:
        title = " ".join(job["title"].casefold().split())
        urls = links.get(title, set())
        if len(urls) == 1 and len(title) >= 8:
            job["job_url"] = next(iter(urls))
            job["source"] = "careers_summary"


def _itg_openings(html, careers_url, company):
    """Match each ITG listing to its own dialog, never the surrounding board."""
    from bs4 import BeautifulSoup
    soup = BeautifulSoup(html, "html.parser")
    jobs = []
    for card in soup.select("a[data-target^='#']"):
        title = card.select_one("h3")
        location = card.select_one(".location p")
        dialogs = soup.find_all(id=card["data-target"][1:])
        if not title or not location or len(dialogs) != 1:
            continue
        heading = dialogs[0].select_one(".modal-title")
        body = dialogs[0].select_one(".modal-body")
        name = title.get_text(" ", strip=True)
        if not body or not heading or heading.get_text(" ", strip=True) != name:
            continue
        description = body.get_text("\n", strip=True)
        if len(description.split()) < 12:
            continue
        job = _normalize_job(name, company, location.get_text(" ", strip=True),
                             careers_url, description, "", description_completeness="full")
        job.update(source="careers_page", employer_dialog=True)
        jobs.append(job)
    return jobs


def _employer_board(html, careers_url, company):
    """Read only explicit role links on known boards. None means unknown layout."""
    from bs4 import BeautifulSoup
    from urllib.parse import urljoin, urlsplit

    base = careers_url.rstrip("/")
    teamtailor = base == "https://foothill.na.teamtailor.com/jobs"
    vatrin = base == "https://vatrin.app/en/careers"
    if not html or not (teamtailor or vatrin):
        return None
    soup = BeautifulSoup(html, "html.parser")
    jobs = {}
    for link in soup.select("a[href]"):
        try:
            url = urljoin(base, link["href"])
            target = urlsplit(url)
        except ValueError:
            continue
        if target.scheme != "https" or target.netloc != urlsplit(base).netloc:
            continue
        if teamtailor and re.fullmatch(r"/jobs/\d+[-\w]*/?", target.path):
            title = link.select_one("[data-job-title], h2, h3, .job-title") or link
            name = next(title.stripped_strings, "")
        elif vatrin and re.fullmatch(r"/careers/[a-z0-9-]+/?", target.path):
            name = next(link.stripped_strings, "")
        else:
            continue
        if len(name) < 5 or len(name) > 140:
            continue
        job = _normalize_job(name, company, "", url, "", "")
        if vatrin:
            metadata = [p.get_text(" ", strip=True) for p in link.select("p")]
            if (len(metadata) == 2 and metadata[0] == name
                    and re.fullmatch(r"Full Time, Partially Remote, Ramallah Office", metadata[1], re.I)):
                job.update(location="Ramallah", job_type="fulltime", job_type_is_inferred=False)
        job.update(source="careers_summary")
        jobs[url] = job
    if jobs:
        return list(jobs.values())
    if any(re.fullmatch(r"no (?:open positions right now|available jobs)[.!]?",
                        h.get_text(" ", strip=True), re.I) for h in soup.select("h1,h2,h3")):
        return []
    return None


_KNOWN_CAREERS = {"https://www.itgsoftware.com/careers", "https://itgsoftware.com/careers",
                  "https://foothill.na.teamtailor.com/jobs", "https://vatrin.app/en/careers"}


def extract_jobs_from_careers_page(careers_url, company_name, gemini_api_key,
                                   html=None, model="gemini-3.1-flash-lite", *, health=None):
    """Two-tier fallback for careers pages with no detectable ATS.

    Tier 1: BeautifulSoup extract on the supplied `html` (or freshly fetched if
            None). If the extracted text passes BS_MIN_USEFUL_CHARS, structure
            it with Gemini and return.
    Tier 2: Jina Reader renders the page (handles SPAs). Send markdown to
            Gemini, return results.

    Returns [] only if both tiers fail. Side effect: prints which tier won.

    Cached per careers URL (CAREERS_CACHE_TTL_HOURS) so repeat ticks in the same
    day reuse the result instead of re-calling Gemini — even an empty result is
    cached, since a page with no openings is the common case for small companies.
    """
    if not careers_url or not (gemini_api_key or careers_url.rstrip("/") in _KNOWN_CAREERS):
        return []

    cached = careers_cache_get(careers_url)
    if cached is not None:
        logger.info(
            "Careers cache hit for %s (%d job(s)) — skipping Gemini extraction.",
            company_name, len(cached),
        )
        return [{"source": "careers_summary", **job} for job in cached]

    if html is None:
        html = fetch_careers_page(careers_url, health=health)
    if not html:
        # Never route a denial or transport failure through the rendering proxy.
        return []

    jobs = _employer_board(html, careers_url, company_name)
    if jobs is not None:
        careers_cache_set(careers_url, jobs)
        return jobs
    jobs = []
    if careers_url.rstrip("/") in {"https://www.itgsoftware.com/careers", "https://itgsoftware.com/careers"}:
        jobs = _itg_openings(html, careers_url, company_name)
        if jobs:
            careers_cache_set(careers_url, jobs)
            return jobs
    if not gemini_api_key:
        return []
    bs_text = extract_text_from_html(html)
    if len(bs_text) >= BS_MIN_USEFUL_CHARS:
        jobs = _gemini_structure_jobs(bs_text, careers_url, company_name, gemini_api_key,
                                      source_label="BS4", model=model)
        if jobs and html:
            _attach_careers_evidence(html, careers_url, jobs)
        page_text = " ".join(bs_text.casefold().split())
        for job in jobs:
            title = " ".join(job["title"].casefold().split())
            if not job["job_url"] and len(title) >= 12 and title in page_text:
                job["job_url"] = careers_url
                job["source"] = "careers_page"
        if not jobs:
            # BS extraction yielded text but no jobs — could be the model missed
            # them, or the page legitimately has no openings. Fall through to Jina
            # anyway: it sometimes surfaces JS-injected job links the SSR hid.
            logger.info("BS4 extraction returned 0 jobs for %s; trying Jina", company_name)

    if not jobs:
        jobs = extract_jobs_via_jina(careers_url, company_name, gemini_api_key, model=model)

    careers_cache_set(careers_url, jobs)
    return jobs


# ---------------------------------------------------------------------------
# 6. Public entry point — used by local_companies.py
# ---------------------------------------------------------------------------

def _asal_openings(company):
    """Use the employer's public Recruitee feed before summarizing its board."""
    from datetime import datetime, timezone
    import requests
    from pipeline.core_posting import clean_description

    try:
        response = requests.get("https://careers.asaltech.com/api/offers/", timeout=6)
        response.raise_for_status()
        offers = response.json()["offers"]
        if not isinstance(offers, list):
            return None
    except (requests.RequestException, ValueError, KeyError, TypeError):
        logger.warning("ASAL feed unavailable; using careers page fallback")
        return None

    jobs = []
    for offer in offers:
        if not isinstance(offer, dict) or offer.get("status") != "published":
            continue
        url = str(offer.get("careers_url") or "")
        if not re.fullmatch(r"https://careers[.]asaltech[.]com/o/[a-zA-Z0-9_-]+/?", url):
            continue
        if offer.get("close_at"):
            try:
                close = datetime.fromisoformat(str(offer["close_at"]).replace(" UTC", "+00:00"))
                if close <= datetime.now(timezone.utc):
                    continue
            except (TypeError, ValueError):
                continue
        title = offer.get("title")
        if not title:
            continue
        body = clean_description(offer.get("description"))
        requirements = clean_description(offer.get("requirements"))
        kind = str(offer.get("employment_type_code") or "").split("_")[0]
        job = _normalize_job(
            title, company, offer.get("location"), url,
            "\n".join(filter(None, [body, requirements])),
            str(offer.get("published_at") or "")[:10],
            kind if kind in {"fulltime", "parttime", "internship", "contract"} else None,
            "full" if body and requirements else "partial",
        )
        job.update(source="ats_asal", is_remote=bool(offer.get("remote")))
        if job["is_remote"] and offer.get("country"):
            job["hiring_scope"] = offer["country"]
        jobs.append(job)
    return jobs


def get_jobs_for_company(company_name, careers_url, cache=None,
                         gemini_api_key=None, jina_fallback=False, *, health=None):
    """Detect (if needed) the ATS for one company and return its current jobs.

    Returns a list of normalized job dicts. Empty list if no ATS detected,
    no cached token, or every fetch failed.

    When `jina_fallback=True` and `gemini_api_key` is set, companies with no
    detectable ATS are routed through Jina Reader + Gemini extraction as a
    last resort. Cached ATS misses are honored either way so we don't hammer
    Jina on every run for the same dead-end pages.

    Side effect: when this triggers a fresh detection, the cache is updated
    in memory. Callers should `cache.save()` once at the end of the run.
    """
    base = str(careers_url).rstrip("/")
    from pipeline.palestine_employers import DIRECT, MONITORS, monitor
    if careers_url in MONITORS:
        return monitor(careers_url, company_name, health)
    if careers_url in DIRECT:
        from pipeline.board_health import BoardHealth
        name, discover, parse = DIRECT[careers_url]
        return _direct_jobs(careers_url, company_name, BoardHealth(name, health), discover, parse)
    if base in _DIRECT_BOARDS:
        from pipeline.board_health import BoardHealth
        name, discover, parse = _DIRECT_BOARDS[base]
        return _direct_jobs(base, company_name, BoardHealth(name, health), discover, parse)
    if base == "https://careers.asaltech.com":
        openings = _asal_openings(company_name)
        if openings is not None:
            return openings
    cache = cache if cache is not None else AtsCache()
    cached = cache.get(company_name)
    # The workbook still contains the legacy board address. Prefer its
    # trusted tenant over a cached miss or a stale asset-host detection.
    tenant = _factorial_tenant(careers_url)
    if tenant:
        cache.set(company_name, "factorialhr", tenant)
        return fetch_factorialhr_jobs(tenant, company_name, health=health)
    if cached and cached.get("ats") == "factorialhr" and not _factorial_tenant(
            f"https://{cached.get('token')}.factorial.com/"):
        cached = None

    if cached and cached.get("ats") and cached.get("token"):
        ats = cached["ats"]; token = cached["token"]
    elif cached and cached.get("ats") is None:
        # We tried before and found no ATS. The custom-page fallback still runs
        # because pages legitimately gain new postings between runs. No cached
        # HTML, so the tiered extractor will fetch fresh.
        if (jina_fallback and gemini_api_key) or base in _KNOWN_CAREERS:
            return extract_jobs_from_careers_page(careers_url, company_name,
                                                   gemini_api_key if jina_fallback else None,
                                                   health=health)
        return []
    else:
        html = fetch_careers_page(careers_url, health=health)
        if not html:
            return []
        ats, token = detect_ats_from_html(html)
        cache.set(company_name, ats, token)
        if not ats:
            if jina_fallback:
                logger.info("ATS not detected for %s; trying tiered fallback", company_name)
            else:
                logger.info("ATS not detected for %s", company_name)
            # Pass the already-fetched HTML so Tier 1 (BS4) is free of an
            # extra HTTP call. Tier 2 (Jina) only fires for true SPAs.
            if (jina_fallback and gemini_api_key) or base in _KNOWN_CAREERS:
                return extract_jobs_from_careers_page(careers_url, company_name,
                                                       gemini_api_key if jina_fallback else None,
                                                       html=html, health=health)
            return []
        logger.info("ATS detected for %s: %s/%s", company_name, ats, token)

    fetcher = _ATS_FETCHERS.get(ats)
    if not fetcher:
        return []
    return fetcher(token, company_name)
