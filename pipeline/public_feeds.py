"""Public discovery only. No profile inputs, model calls or off-site link crawling."""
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
    rows = []
    for post in story.get("children", []):
        # Only single-role employer posts. Replies and multi-role ads can
        # mix requirements and locations belonging to different openings.
        if (post.get("type") != "comment" or post.get("deleted") or post.get("dead")
                or not str(post.get("id")).isdigit() or not post.get("text")):
            continue
        body = clean_description(post["text"])
        parts = [p.strip() for p in body.partition("\n")[0].split("|")]
        if len(parts) < 3 or not 1 <= len(parts[0]) <= 90:
            continue
        titles = [p for p in parts[1:] if _ROLE.search(p)]
        if len(titles) != 1 or len(titles[0]) > 120 or re.search(
                r"\b(?:multiple|various|engineers|developers|and|hiring closed)\b|[;&]", titles[0], re.I):
            continue
        types = {advertised_job_type(p) for p in parts[1:]} - {None}
        place = [p for p in parts[1:] if p != titles[0] and not advertised_job_type(p)
                 and not re.search(r"https?://|@|[$€£]", p)]
        if not place or re.search(r"\b(?:position filled|no longer hiring|applications closed)\b", body, re.I):
            continue
        rows.append(dict(title=titles[0], company=parts[0], location="; ".join(place),
                         job_type=next(iter(types)) if len(types) == 1 else None,
                         job_url=f"https://news.ycombinator.com/item?id={post['id']}",
                         description=body, date_posted=post.get("created_at"), source="hn_hiring"))
    return _frame(rows)
