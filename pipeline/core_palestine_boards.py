"""Public IT vacancies on Wenak and Joby, independent of web search and Jobs.ps."""
from datetime import date, datetime, timedelta, timezone
import re
import time
from urllib.parse import unquote, urljoin

from bs4 import BeautifulSoup
import requests

from pipeline.core_jobsps import parse_jobposting_ld
from pipeline.core_posting import source_description
from pipeline.logging_setup import get_logger

logger = get_logger(__name__)

_WENAK = "https://www.wenak.ps/jobs?category=8"
_JOBY = "https://joby.ps/jobs.php?category_id=8&country_id=1&lang=en"
_SECTIONS = {"Job Description", "Responsibilities", "Requirements",
             "وصف الوظيفة", "المهام والمسؤوليات", "المتطلبات"}


def _read(root, selector):
    item = root.select_one(selector)
    return " ".join(item.stripped_strings) if item else ""


def _wenak_links(soup, now, days):
    for card in soup.select(".job-row-v9"):
        link = card.select_one("a.company-name[href]")
        if not link:
            continue
        url = urljoin(_WENAK, link["href"])
        if not re.fullmatch(r"https://www\.wenak\.ps/job/[0-9]+\.html", url):
            continue
        match = re.search(r"\b\d{4}-\d{2}-\d{2}\b", _read(card, ".job-details-row") or _read(card, ".job-detail-item"))
        if not match:
            continue
        try:
            posted = date.fromisoformat(match[0])
        except ValueError:
            continue
        if now.date() - timedelta(days=days) <= posted <= now.date():
            yield url, posted


def _wenak_job(html, url, posted, now):
    soup = BeautifulSoup(html, "html.parser")
    canonical = soup.select_one("link[rel=canonical]")
    deadline = re.search(r"\b\d{4}-\d{2}-\d{2}\b", _read(soup, ".job-deadline"))
    if not canonical or canonical.get("href") != url or not deadline or date.fromisoformat(deadline[0]) < now.date():
        return None
    company = _read(soup, ".job-title-section p").rsplit(" - ", 1)[0]
    meta = [" ".join(node.stripped_strings) for node in soup.select(".job-meta-item")]
    if not company or not meta:
        return None
    parts = [_read(card, ".job-card-body") for card in soup.select(".job-card")
             if _read(card, ".job-card-header") in _SECTIONS]
    hours = {"Full Time": "fulltime", "كامل": "fulltime", "Part Time": "parttime", "جزئي": "parttime"}
    return {
        "source": "wenak_ps", "job_url": url, "title": _read(soup, ".job-title-section h1"),
        "company": company, "location": meta[0], "date_posted": posted.isoformat(),
        "valid_through": deadline[0],
        "description": "\n".join(parts), "description_completeness": "full",
        "job_type": next((hours[x] for x in meta if x in hours), ""),
    }


def _joby_links(soup):
    for anchor in soup.select("a[href]"):
        url = urljoin(_JOBY, anchor["href"])
        match = re.fullmatch(r"https://joby\.ps/jobs/([0-9]+)-[\w-]+", unquote(url))
        if match:
            yield url, match[1]


def _board(index, now, days):
    deadline = time.monotonic() + 12
    result = requests.get(index, timeout=(2, 4), allow_redirects=False)
    if result.status_code != 200:
        logger.warning("Board %s: HTTP %d", index, result.status_code)
        return
    soup = BeautifulSoup(result.content, "html.parser", from_encoding="utf-8")
    links = _wenak_links(soup, now, days) if index == _WENAK else _joby_links(soup)
    for url, key in list(dict(links).items())[:5]:
        if time.monotonic() >= deadline:
            break
        try:
            detail = requests.get(url, timeout=(2, 4), allow_redirects=False)
            if detail.status_code in (401, 403, 429):
                break
            if detail.status_code != 200:
                continue
            html = detail.content.decode("utf-8")
            if index == _WENAK:
                row = _wenak_job(html, url, key, now)
            else:
                row = parse_jobposting_ld(html, url, days, now, expected_id=key, source="joby_ps")
                if row and (not row["location"].endswith(", PS") or not row["date_posted"]):
                    continue
            if row and row["title"] and row["company"] and source_description(row).quality == "source":
                yield row
        except (requests.RequestException, ValueError, TypeError) as exc:
            logger.warning("Board detail unavailable: %s", type(exc).__name__)


def _cross_board_key(job):
    """Match syndication only across publishers with the same deadline and city.

    Joby appends contract details and employer names to short Arabic role names.
    """
    def normalize(value):
        return " ".join(re.sub("[أإآ]", "ا", value.casefold()).replace("ـ", "").split())

    title = normalize(job["title"]).split("/ة للعمل على بند الاجر اليومي", 1)[0]
    city = normalize(job["location"].split(",", 1)[0]).removesuffix(" والبيرة")
    return normalize(job["company"]), title, city, job.get("valid_through")


def fetch_palestine_board_jobs(lookback_days):
    now = datetime.now(timezone.utc)
    jobs = []
    for index in (_WENAK, _JOBY):
        before = len(jobs)
        try:
            jobs.extend(_board(index, now, lookback_days))
        except (requests.RequestException, ValueError, TypeError) as exc:
            logger.warning("Board %s unavailable: %s", index, type(exc).__name__)
        logger.info("Board %s: %d recent IT posting(s).", index, len(jobs) - before)
    original = {_cross_board_key(row) for row in jobs if row["source"] == "wenak_ps"}
    return [row for row in jobs if row["source"] != "joby_ps" or _cross_board_key(row) not in original]
