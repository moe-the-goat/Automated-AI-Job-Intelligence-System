"""Resolve posting text and its provenance before running either AI evaluator."""
import json
from contextlib import contextmanager
from contextvars import ContextVar
import re
from time import monotonic
from dataclasses import dataclass
from datetime import date, datetime, timezone
from email.utils import parsedate_to_datetime
from urllib.parse import parse_qsl, unquote, urljoin, urlsplit

import requests
from pipeline import source_access
from bs4 import BeautifulSoup

from pipeline.core_match import posting_key, text


_POSTING_HOSTS = (
    "vatrin.app", "foothill.na.teamtailor.com", "linkedin.com", "indeed.com", "greenhouse.io", "lever.co", "ashbyhq.com",
    "myworkdayjobs.com", "workable.com", "smartrecruiters.com", "jobs.ps",
    "remotive.com", "jobicy.com", "remoteok.com", "weworkremotely.com", "himalayas.app", "arbeitnow.com",
)
_ATS_HOSTS = (
    "greenhouse.io", "lever.co", "ashbyhq.com", "myworkdayjobs.com", "workable.com", "smartrecruiters.com",
)
_DESCRIPTION_SELECTORS = (
    ".show-more-less-html__markup", "#content.job__description", "[data-ui='job-description']",
    "[data-automation-id='jobPostingDescription']", "#jobDescriptionText",
    "[data-qa='job-description']", "#job-description",
)
_LOGIN_ONLY = re.compile(r"^\s*(?:sign|log) in to (?:view|see|read) (?:the |this |full )*(?:job|description)", re.I)
_IMPORTANT = re.compile(
    r"(?:requirements?|qualifications?|must[- ]have|responsibilities|eligib\w*|residen\w*|"
    r"work authori[sz]ation|sponsor\w*|relocat\w*|\bremote\b|\bhybrid\b|on[- ]site|"
    r"office|\d+\s*(?:\+\s*)?years?|ph\.?d\.?|enrol\w*|salary|compensation|"
    r"المتطلبات|المؤهلات|الخبرة|مكان العمل|عن بعد)", re.I,
)
_HEADER = re.compile(r"^(?:(?:job|minimum|required|basic|preferred) )?(?:requirements?|qualifications?|responsibilities|what you(?:'ll| will) (?:do|need)|"
                     r"what we(?:'re| are) looking for|who you are|minimum qualifications)\s*:?$", re.I)
_GATE = re.compile(
    r"\b(?:must|required|mandatory|minimum|work authori[sz]ation|sponsor\w*|relocat\w*|"
    r"resid\w*|hybrid|on[- ]site|remote (?:in|from|within|only)|\d+\s*\+?\s*years?)\b", re.I,
)


@dataclass(frozen=True)
class PostingDescription:
    body: str
    quality: str
    url: str = ""
    location: str = ""
    hiring_scope: str = ""
    remote: bool | None = None
    employer_link: str = ""


def clean_description(value):
    value = text(value)
    if not re.search(r"</?[A-Za-z][^>]*>", value):
        return value
    soup = BeautifulSoup(re.sub(r"\s+", " ", value), "html.parser")
    for node in soup.select("script, style, template, nav, footer, aside"):
        node.decompose()
    for node in soup.select("p, li, br, h1, h2, h3, h4, div"):
        node.insert_before("\n")
        if node.name != "br":
            node.insert_after("\n")
    return "\n".join(" ".join(line.split()) for line in soup.get_text().splitlines() if line.strip())


def _usable(value):
    return (len(value.split()) >= 12 and not _LOGIN_ONLY.search(value)
            and not value.startswith(("[NO DESCRIPTION", "[DESCRIPTION TRUNCATED"))
            and not value.endswith(("...", "\u2026")))


def source_description(row):
    body = clean_description(row.get("description"))
    if not body or body.startswith(("[NO DESCRIPTION", "[DESCRIPTION TRUNCATED")):
        return PostingDescription("", "missing")
    if (row.get("description_completeness") == "full"
            and (text(row.get("source")) not in {"careers_summary", "careers_page"}
                 or row.get("employer_dialog") is True) and _usable(body)):
        return PostingDescription(body, "source", text(row.get("job_url")))
    return PostingDescription(body, "partial")


def _host_matches(host, domains):
    return any(host == domain or host.endswith("." + domain) for domain in domains)


def _public_url(url, domains=_POSTING_HOSTS):
    try:
        parsed = urlsplit(url)
        return (parsed.scheme == "https" and parsed.port in (None, 443)
                and not parsed.username and not parsed.password and _host_matches(parsed.hostname or "", domains))
    except ValueError:
        return False


def _words(value):
    return " ".join(re.findall(r"\w+", text(value).casefold()))


def _same_title(actual, expected):
    return bool(_words(expected) and _words(actual) == _words(expected))


def _same_company(actual, expected):
    def normalize(value):
        return re.sub(r"\s+(?:inc|ltd|llc|gmbh|corp|limited|incorporated)$", "", _words(value))

    return bool(normalize(expected) and normalize(actual) == normalize(expected))


def _items(value):
    return value if isinstance(value, list) else [value]


def job_postings(soup):
    for script in soup.select('script[type="application/ld+json"]'):
        try:
            root = json.loads(script.string or script.get_text())
        except (ValueError, TypeError, RecursionError):
            continue
        for item in _items(root):
            if not isinstance(item, dict):
                continue
            yield from _schema_postings(item)


def _schema_postings(item):
    pending = [item]
    while pending:
        item = pending.pop()
        if not isinstance(item, dict):
            continue
        if any(kind in _items(item.get("@type")) for kind in (
            "JobPosting", "https://schema.org/JobPosting", "http://schema.org/JobPosting",
        )):
            yield item
        pending.extend(_items(item.get("@graph")))
        pending.extend(_items(item.get("mainEntity")))


def _linked_identity(page, value):
    try:
        return posting_key(urljoin(page, value))
    except ValueError:
        return ""


def posting_records_for_url(records, url):
    """Multiple ads on one page require an explicit requisition link."""
    target = posting_key(url)
    selected = []
    for record in records:
        declared = text(record.get("url"))
        if declared:
            matches = _linked_identity(url, declared) == target
        else:
            matches = len(records) == 1
        if matches and record not in selected:
            selected.append(record)
    return selected


def _location(record):
    parts = []
    for place in _items(record.get("jobLocation")):
        address = place.get("address", {}) if isinstance(place, dict) else {}
        if isinstance(address, str):
            parts.append(address)
        elif isinstance(address, dict):
            country = address.get("addressCountry")
            country = country.get("name") if isinstance(country, dict) else country
            parts.append(", ".join(filter(None, map(text, (address.get("addressLocality"), address.get("addressRegion"), country)))))
    return "; ".join(filter(None, parts))


def _remote_area(record):
    return ", ".join(dict.fromkeys(
        name for item in _items(record.get("applicantLocationRequirements"))
        if isinstance(item, dict) and (name := text(item.get("name")))
    ))


def posting_expired(value, now):
    if not isinstance(value, str):
        return False
    try:
        if len(value) == 10:
            return date.fromisoformat(value) < now.date()
        expiry = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return False
    if expiry.tzinfo is None:
        return expiry.date() < now.date()
    return expiry < now


def _linked_employer_application(soup, url):
    # Only use role-owned apply controls, never a generic link in the description.
    if not _host_matches(urlsplit(url).hostname or "", ("linkedin.com",)):
        return ""
    links = set()
    for anchor in soup.select("a.apply-button[href], .apply-button a[href], a[data-tracking-control-name$='apply-button'][href]"):
        link = urljoin(url, anchor["href"])
        if _public_url(link, ("linkedin.com",)):
            parts = urlsplit(link)
            if parts.path.rstrip("/") == "/redir/redirect":
                targets = {value for key, value in parse_qsl(parts.query) if key == "url"}
                if len(targets) == 1:
                    link = targets.pop()
        if _public_url(link, _ATS_HOSTS):
            links.add(link)
    return links.pop() if len(links) == 1 else ""


def parse_posting_page(markup, url, row, *, alternate=False, now=None):
    """Accept only the matching requisition and a job-specific content block."""
    soup = BeautifulSoup(markup, "html.parser")
    expected_title, company = text(row.get("title")), text(row.get("company"))
    records = list(job_postings(soup))
    matching = []
    for record in posting_records_for_url(records, url):
        if not _same_title(record.get("title"), expected_title):
            continue
        organization = record.get("hiringOrganization")
        employer = text(organization.get("name")) if isinstance(organization, dict) else ""
        if (alternate or (company and employer)) and not _same_company(employer, company):
            continue
        if record not in matching:
            matching.append(record)
    if len(matching) == 1:
        record = matching[0]
        if posting_expired(record.get("validThrough"), now or datetime.now(timezone.utc)):
            return PostingDescription("", "closed", url)
        body = clean_description(record.get("description"))
        if _usable(body):
            remote = True if "TELECOMMUTE" in _items(record.get("jobLocationType")) else None
            return PostingDescription(
                body, "verified", url, _location(record), _remote_area(record), remote,
                employer_link=_linked_employer_application(soup, url),
            )
    # When structured markup exists but never identifies this role, do not
    # quietly fall through to an adjacent job's page content.
    if (records or alternate) and len(matching) != 1:
        return None
    if urlsplit(url).hostname == "vatrin.app":
        canonical = soup.select_one("link[rel=canonical][href]")
        headings = [h for h in soup.select("main h1, main h2")
                    if _same_title(h.get_text(" ", strip=True), expected_title)]
        if len(headings) != 1 or not canonical or _linked_identity(url, canonical["href"]) != posting_key(url):
            return None
        body = clean_description(str(headings[0].parent))
        if _usable(body) and re.search(r"responsibilities", body, re.I) and re.search(
                r"(?:requirements|qualifications|you can apply)", body, re.I):
            return PostingDescription(body, "verified", url)
        return None
    heading = soup.find("h1")
    if heading is None or not _same_title(heading.get_text(" ", strip=True), expected_title):
        return None
    canonical = soup.select_one("link[rel=canonical][href]")
    if canonical and _linked_identity(url, canonical["href"]) != posting_key(url):
        return None
    if soup.select_one(".closed-job"):
        return PostingDescription("", "closed", url)
    block = soup.select_one(", ".join(_DESCRIPTION_SELECTORS))
    body = clean_description(str(block)) if block is not None else ""
    employer = _linked_employer_application(soup, url)
    if _usable(body):
        return PostingDescription(body, "verified", url, employer_link=employer)
    # A role-specific apply link can survive a missing description. It is a
    # pointer only. The employer must independently verify title and company.
    if employer and company:
        return PostingDescription("", "missing", url, employer_link=employer)
    return None


_PROBE_STATE = ContextVar("posting_probe_state", default=None)


def _bucket(url):
    host = urlsplit(url).hostname or ""
    return next((domain for domain in _POSTING_HOSTS if _host_matches(host, (domain,))), host)


def _retry_seconds(header):
    value = str(header or "").strip()
    if re.fullmatch(r"[0-9]{1,10}", value):
        return max(1, int(value))
    try:
        return max(1, (parsedate_to_datetime(value) - datetime.now(timezone.utc)).total_seconds())
    except (ValueError, TypeError, OverflowError):
        return 60


class ProbeBudget:
    """One search's cooldowns, shared by aliases of the same public host."""
    def __init__(self, client=None):
        self.until = {}
        self.client = client

    def permit(self, url):
        """Zero means normal access, a negative ticket owns the recovery probe."""
        if self.client is None:
            return 0
        try:
            return int(self.client.rpc("source_permit", {"p_host": _bucket(url)}).execute().data)
        except Exception:
            _record("ledger_unavailable")
            return 300

    def recovered(self, url, ticket):
        if ticket < 0:
            try:
                self.client.rpc("source_recovered", {"p_host": _bucket(url), "p_ticket": ticket}).execute()
            except Exception:
                _record("ledger_unavailable")

    def delay(self, url):
        return max(0, self.until.get(_bucket(url), 0) - monotonic())

    def pause(self, url, header, *, denied=False):
        host = _bucket(url)
        from math import ceil
        delay = float("inf") if denied else ceil(_retry_seconds(header))
        self.until[host] = max(self.until.get(host, 0), monotonic() + delay)
        if self.client is not None:
            try:
                self.client.rpc("source_permit", {"p_host": host, "p_wait": -1 if denied else delay}).execute()
            except Exception:
                _record("ledger_unavailable")


_FETCH_COUNTS = ContextVar("posting_fetch_counts", default=None)


@contextmanager
def observe_fetches(counts, budget=None):
    state = _PROBE_STATE.set(budget)
    token = _FETCH_COUNTS.set(counts)
    try:
        yield
    finally:
        _FETCH_COUNTS.reset(token)
        _PROBE_STATE.reset(state)


def _record(outcome):
    counts = _FETCH_COUNTS.get()
    if counts is not None:
        counts[outcome] += 1


def _read_public(url):
    if not source_access.can_read(url):
        _record("restricted")
        return "", url
    # Redirects may be useful for canonical job links. Keep them on approved
    # posting hosts and preserve the exact identity across the hop.
    state = _PROBE_STATE.get()
    if state and state.delay(url):
        _record("cooldown_skipped")
        return "", url
    target = posting_key(url)
    deadline = monotonic() + 8
    ticket = state.permit(url) if state else 0
    if ticket > 0:
        state.until[_bucket(url)] = monotonic() + ticket
        _record("cooldown_skipped")
        return "", url
    for _ in range(2):
        _record("transport_attempt")
        with requests.get(
            url, timeout=(3, 5), allow_redirects=False, stream=True,
            headers={"User-Agent": "Mozilla/5.0 (compatible; JobAlerts/1.0)"},
        ) as response:
            if response.status_code in {301, 302, 303, 307, 308}:
                next_url = urljoin(url, response.headers.get("Location", ""))
                if not _public_url(next_url) or posting_key(next_url) != target:
                    return "", url
                url = next_url
                continue
            if response.status_code != 200:
                if state and response.status_code in (429, 503, 401, 403):
                    state.pause(url, response.headers.get("Retry-After"),
                                denied=response.status_code in (401, 403))
                _record(f"http_{response.status_code}")
                return "", url
            content = bytearray()
            for chunk in response.iter_content(32768):
                content.extend(chunk)
                if len(content) > 1_500_000 or monotonic() > deadline:
                    return "", url
            encoding = response.encoding if "charset" in response.headers.get("Content-Type", "").lower() else "utf-8"
            if state:
                state.recovered(url, ticket)
            return content.decode(encoding or "utf-8", errors="replace"), url
    return "", url


def _workday_description(url, row, *, alternate):
    parts = urlsplit(url)
    path = re.fullmatch(
        r"/(?:[a-z]{2}-[A-Z]{2}/)?([\w-]+)(/job/(?:[^/]+/)*[^/]+?)/?", parts.path,
    )
    if not path:
        return None
    tenant = parts.hostname.split(".")[0]
    site, job_path = path.groups()
    api_url = f"https://{parts.hostname}/wday/cxs/{tenant}/{site}{job_path}"
    markup, _ = _read_public(api_url)
    if not markup:
        return None
    try:
        payload = json.loads(markup)
    except ValueError:
        return None
    info = payload.get("jobPostingInfo") if isinstance(payload, dict) else None
    if not isinstance(info, dict) or not _same_title(info.get("title"), row.get("title")):
        return None
    if alternate and not any(_same_company(company, row.get("company")) for company in (info.get("company"), tenant)):
        return None
    declared = text(info.get("externalUrl"))
    req_id = text(info.get("jobReqId"))
    if declared:
        if _linked_identity(url, declared) != posting_key(url):
            return None
    elif not req_id or not unquote(job_path).endswith("_" + req_id):
        return None
    body = clean_description(info.get("jobDescription"))
    if _usable(body):
        return PostingDescription(body, "verified", url, text(info.get("location")))
    return None


def supported_posting(url, *, alternate=False):
    if not _public_url(url, _ATS_HOSTS if alternate else _POSTING_HOSTS):
        return False
    host = urlsplit(url).hostname
    if _host_matches(host, ("linkedin.com",)):
        return bool(re.fullmatch(r"https://www\.linkedin\.com/jobs/view/\d+", posting_key(url)))
    if _host_matches(host, ("indeed.com",)):
        return bool(re.fullmatch(r"https://www\.indeed\.com/viewjob\?jk=[A-Za-z0-9]+", posting_key(url)))
    if _host_matches(host, ("vatrin.app",)):
        return host == "vatrin.app" and bool(re.fullmatch(r"/careers/[a-z0-9-]+/?", urlsplit(url).path))
    if host == "foothill.na.teamtailor.com":
        return bool(re.fullmatch(r"/jobs/\d+[-\w]*/?", urlsplit(url).path))
    return True


def fetch_posting_description(url, row, *, alternate=False):
    if not supported_posting(url, alternate=alternate):
        return None
    hostname = urlsplit(url).hostname
    try:
        if _host_matches(hostname, ("myworkdayjobs.com",)):
            posting = _workday_description(url, row, alternate=alternate)
            if posting is not None:
                return posting
        markup, page_url = _read_public(url)
        if not markup:
            return None
        posting = parse_posting_page(markup, page_url, row, alternate=alternate)
        if not posting:
            _record("page_unverified")
        return posting
    except (requests.RequestException, ValueError, LookupError, RecursionError):
        _record("fetch_error")
        return None


def _posting_cache_key(row):
    return (posting_key(row.get("job_url")), posting_key(row.get("job_url_direct")),
            _words(row.get("title")), _words(row.get("company")))


def use_feed_description(row, cache):
    """Pin only complete original text so later passes cannot repeat an optional fetch."""
    posting = source_description(row)
    if posting.quality == "source":
        cache[_posting_cache_key(row)] = posting
    return posting


def resolve_posting_description(row, cache=None, *, find_employer=False):
    """Use complete feed text or fetch the exact role. Never promote a snippet."""
    source = source_description(row)
    if text(row.get("source")) == "careers_page":
        return source
    original = text(row.get("job_url"))
    direct = text(row.get("job_url_direct"))
    read_direct = _public_url(direct, _ATS_HOSTS) and posting_key(direct) != posting_key(original)
    key = _posting_cache_key(row)
    if cache is not None and key in cache:
        return cache[key] or source
    can_find_employer = find_employer and key[0].startswith("https://www.linkedin.com/jobs/view/")
    if source.quality == "source" and not read_direct and not can_find_employer:
        return source
    verified = None
    if read_direct:
        verified = fetch_posting_description(direct, row, alternate=True)
    if verified is None and original and (source.quality != "source" or can_find_employer):
        verified = fetch_posting_description(original, row)
        if verified and verified.employer_link and (can_find_employer or verified.quality == "missing"):
            fallback = verified if verified.quality == "verified" and source.quality != "source" else None
            if read_direct and posting_key(verified.employer_link) == key[1]:
                verified = fallback
            else:
                verified = fetch_posting_description(verified.employer_link, row, alternate=True) or fallback
        elif source.quality == "source" and verified and verified.quality != "closed":
            # Retain complete feed text unless an employer posting was verified.
            verified = None
    if cache is not None:
        cache[key] = verified
    return verified or source


def posting_context(row, posting):
    """Apply trusted metadata consistently in prefetch and verdict evaluation."""
    row = dict(row)
    row["description_quality"] = posting.quality
    row["verified_posting_url"] = posting.url if posting.quality == "verified" else ""
    if posting.location:
        row["location"] = posting.location
    if posting.hiring_scope:
        row["hiring_scope"] = posting.hiring_scope
    if posting.remote is not None:
        row["is_remote"] = posting.remote
    return row


def description_for_prompt(body):
    """Retain role context and select the requirements that a head/tail slice can miss."""
    limit = 6200
    if len(body) <= limit:
        return body
    start = body[:1800]
    end = body[-1500:]
    middle = body[len(start):-len(end)]
    candidates = []
    remaining = limit - len(start) - len(end) - 90
    after_header = 0
    for index, line in enumerate(re.split(r"\n+|(?<=[.!?])\s+", middle)):
        line = line.strip()
        if _HEADER.fullmatch(line):
            after_header = 6
        gate = _GATE.search(line)
        important = _IMPORTANT.search(line)
        if line and (gate or important or after_header):
            if len(line) > 400:
                match = gate or important
                offset = max(0, match.start() - 90) if match else 0
                line = line[offset:offset + 400]
            priority = 3 if gate else 2 if after_header else 1
            candidates.append((-priority, index, line))
        if after_header:
            after_header -= 1
    selected = []
    for _, index, line in sorted(candidates):
        if len(line) + 1 <= remaining:
            selected.append((index, line))
            remaining -= len(line) + 1
    if selected:
        excerpt = "\n".join(line for _, line in sorted(selected))
    else:
        offset = (len(middle) - remaining) // 2
        excerpt = middle[offset:offset + remaining]
    return start + "\n[Selected text from the middle]\n" + excerpt + "\n[End of posting]\n" + end
