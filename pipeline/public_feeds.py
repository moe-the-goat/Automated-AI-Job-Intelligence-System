"""Public discovery only. No profile inputs, model calls or off-site link crawling."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import re

from bs4 import BeautifulSoup
import feedparser
import pandas as pd
import requests

from pipeline.core_ats import advertised_job_type
from pipeline.core_posting import clean_description, source_description
from pipeline.core_search import HTTP_TIMEOUT, USER_AGENT
from pipeline.logging_setup import get_logger

logger = get_logger(__name__)


def _get(url, **params):
    response = requests.get(url, params=params, timeout=HTTP_TIMEOUT,
                            headers={"User-Agent": USER_AGENT}, allow_redirects=False)
    response.raise_for_status()
    if response.status_code != 200:
        raise ValueError("Unexpected feed response")
    return response


def _frame(rows):
    """The normal per-profile age filter runs later. Never substitute crawl time."""
    valid = {}
    now = datetime.now(timezone.utc)
    for row in rows:
        try:
            posted = datetime.fromisoformat(row["date_posted"].replace("Z", "+00:00"))
        except (ValueError, AttributeError):
            continue
        if not posted.tzinfo or posted > now or not row["company"] or not row["title"]:
            continue
        row["date_posted"] = posted.isoformat()
        row["description_completeness"] = "full"
        if source_description(row).quality == "source":
            valid.setdefault(row["job_url"], row)
    return pd.DataFrame(valid.values())


# Shared, fixed queries. A full-text search can match a passing reference in
# a description, so only retain technical titles for the specialty searches.
_CATEGORIES = ("software-development", "data", "devops", "qa", "cybersecurity")
_HARDWARE = r"\b(?:embedded|firmware|hardware|fpga|silicon|asic|robotics)\b"
_GAMES = r"\b(?:game|games|gameplay|unity|unreal)\b"
_SPECIALTIES = {
    "android": r"\b(?:android|mobile|flutter|ios|react native)\b",
    "firmware": _HARDWARE,
    "embedded": _HARDWARE,
    "FPGA": _HARDWARE,
    "gameplay": _GAMES,
    "unity": _GAMES,
    "computer vision": r"computer vision|machine learning|deep learning|\b(?:ml|ai)\b|perception",
    "intern": r"\bintern(?:ship)?\b|\bgraduate\b",
    "junior": r"\b(?:junior|jr|graduate|entry[ -]level)\b",
}
_REMOTE_FIRST_LINK = re.compile(r"https://remotefirstjobs\.com/(?:companies/[\w-]+/)?jobs/[\w-]+/?")


def _remote_first_page(key):
    params = {"category": key} if key in _CATEGORIES else {"query": key}
    try:
        payload = _get("https://remotefirstjobs.com/api/search-jobs", **params).json()
        if not isinstance(payload, dict) or not isinstance(payload.get("jobs"), list):
            raise ValueError("Missing jobs")
    except (requests.RequestException, ValueError) as exc:
        logger.warning("Remote First Jobs %s unavailable (%s)", key, type(exc).__name__)
        return []
    rows = []
    for item in payload["jobs"][:100]:
        fields = ("title", "company_name", "description", "url", "published_at")
        if not isinstance(item, dict) or not all(isinstance(item.get(k), str) and item[k].strip() for k in fields):
            continue
        if not _REMOTE_FIRST_LINK.fullmatch(item["url"]):
            continue
        if key in _SPECIALTIES and not re.search(_SPECIALTIES[key], item["title"], re.I):
            continue
        countries = item.get("locations")
        if not isinstance(countries, list) or not all(isinstance(c, str) and c.strip() for c in countries):
            continue
        try:
            posted = datetime.fromisoformat(item["published_at"].replace("Z", "+00:00"))
        except ValueError:
            continue
        # Free API returns offset-less ISO timestamps. Use the same UTC
        # convention as the existing feed window, never the time of import.
        if posted.tzinfo is None:
            posted = posted.replace(tzinfo=timezone.utc)
        scope = "; ".join(countries)
        rows.append(dict(title=item["title"].strip(), company=item["company_name"].strip(),
                         job_url=item["url"], date_posted=posted.isoformat(),
                         location=scope or "Remote", is_remote=True, hiring_scope=scope,
                         description=item["description"], source="remote_first_jobs",
                         job_type="internship" if item.get("seniority") == "intern" else None))
    return rows


def fetch_remote_first_jobs():
    with ThreadPoolExecutor(max_workers=3) as pool:
        pages = pool.map(_remote_first_page, (*_CATEGORIES, *_SPECIALTIES))
        return _frame(row for page in pages for row in page)


def fetch_anywhere_jobs():
    entries = feedparser.parse(_get("https://www.realworkfromanywhere.com/rss.xml").content).entries
    rows = []
    for entry in entries:
        url = entry.get("link", "")
        if not re.fullmatch(r"https://www\.realworkfromanywhere\.com/jobs/[\w-]+/?", url):
            continue
        try:
            date = parsedate_to_datetime(entry.get("published", "")).isoformat()
        except (TypeError, ValueError, OverflowError):
            continue
        company = entry.get("author", "").strip()
        title = entry.get("title", "").removesuffix(" at " + company).strip()
        # The board's name is not proof of an individual employer's hiring scope.
        rows.append(dict(title=title, company=company, location="Remote", is_remote=True,
                         job_url=url, description=entry.get("summary", ""), date_posted=date,
                         source="realworkfromanywhere"))
    return _frame(rows)


def fetch_python_jobs():
    # The RSS feed has full descriptions but no per-item timestamps. Join by
    # posting URL to avoid guessing the date or splitting a comma in a title.
    index = BeautifulSoup(_get("https://www.python.org/jobs/").content, "html.parser")
    entries = feedparser.parse(_get("https://www.python.org/jobs/feed/rss/").content).entries
    bodies = {e.get("link"): e.get("summary", "") for e in entries}
    rows = []
    for item in index.select("ol.list-recent-jobs li"):
        link = item.select_one(".listing-company-name a[href]")
        posted = item.select_one(".listing-posted time[datetime]")
        if not link or not posted or not re.fullmatch(r"/jobs/\d+/", link["href"]):
            continue
        url = "https://www.python.org" + link["href"]
        company = " ".join(s.strip() for s in link.find_next_siblings(string=True) if s.strip())
        place = item.select_one(".listing-location")
        rows.append(dict(title=link.get_text(strip=True), company=company,
                         location=place.get_text(strip=True) if place else "",
                         job_url=url, description=bodies.get(url, ""),
                         date_posted=posted["datetime"], source="python_org"))
    return _frame(rows)


_HN = "https://hn.algolia.com/api/v1"
_HIRING = re.compile(r"Ask HN: Who is hiring\? \([A-Za-z]+ 20\d\d\)", re.I)
_ROLE = re.compile(r"\b(?:engineers?|developers?|scientists?|programmers?|researchers?|"
                   r"architects?|designers?|analysts?|SRE|DevOps|technical staff)\b", re.I)


def _hiring_text(markup):
    """HN abbreviates long link labels even in otherwise complete comments."""
    body = clean_description(markup)
    if not body.endswith(("...", "…")):
        return body
    page = BeautifulSoup(markup, "html.parser")
    for link in page.select("a[href]"):
        label = link.get_text(strip=True)
        prefix = re.sub(r"(?:\.{3}|…)$", "", label)
        if (prefix != label and re.match(r"https://[a-z0-9.-]+/", prefix, re.I)
                and link["href"].startswith(prefix) and not link["href"].endswith(("...", "…"))):
            # Do not copy tracking parameters or fetch advertiser links.
            link.replace_with(link["href"].split("?")[0].split("#")[0])
    return clean_description(str(page))


def fetch_hn_jobs():
    stories = _get(_HN + "/search_by_date", tags="story,author_whoishiring", hitsPerPage=6).json()
    thread = next((s for s in stories["hits"] if s.get("author") == "whoishiring"
                   and _HIRING.fullmatch(s.get("title") or "")
                   and str(s.get("objectID")).isdigit()), None)
    if not thread:
        return pd.DataFrame()
    story = _get(_HN + "/items/" + str(thread["objectID"])).json()
    if story.get("author") != "whoishiring" or story.get("title") != thread["title"]:
        return pd.DataFrame()
    from pipeline.employer_discovery import hiring_boards
    seeds = hiring_boards(story)
    rows = []
    for post in story.get("children", []):
        # Only single-role employer posts. Replies and multi-role ads can
        # mix requirements and locations belonging to different openings.
        if (post.get("type") != "comment" or post.get("deleted") or post.get("dead")
                or not str(post.get("id")).isdigit() or not post.get("text")):
            continue
        body = _hiring_text(post["text"])
        parts = [p.strip() for p in body.partition("\n")[0].split("|")]
        if len(parts) < 3 or not 1 <= len(parts[0]) <= 90:
            continue
        titles = [p for p in parts[1:] if _ROLE.search(p)]
        if len(titles) != 1 or len(titles[0]) > 120 or re.search(
                r"\b(?:multiple|various|engineers|developers|and|hiring closed)\b|[;&]", titles[0], re.I):
            continue
        def kind(part):
            if re.match(r"^contract,\s*hourly(?:,|$)", part, re.I):
                return "contract"
            return advertised_job_type(part)

        types = {kind(p) for p in parts[1:]} - {None}
        place = [p for p in parts[1:] if p != titles[0] and not kind(p)
                 and not re.search(r"https?://|@|[$€£]", p)]
        if not place or re.search(r"\b(?:position filled|no longer hiring|applications closed)\b", body, re.I):
            continue
        rows.append(dict(title=titles[0], company=parts[0], location="; ".join(place),
                         job_type=next(iter(types)) if len(types) == 1 else None,
                         job_url=f"https://news.ycombinator.com/item?id={post['id']}",
                         description=body, date_posted=post.get("created_at"), source="hn_hiring"))
    frame = _frame(rows)
    frame.attrs["public_boards"] = seeds
    return frame
