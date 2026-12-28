"""Discover public boards from shared feeds. A directory is never eligibility evidence."""
from collections import Counter
from datetime import datetime, timezone
import logging
from math import gcd
import re
from time import monotonic
from urllib.parse import urlsplit

from bs4 import BeautifulSoup
import pandas as pd

from pipeline import board_watch as watch
from pipeline.core_match import EARLY_CAREER, text
from pipeline.core_posting import _read_public, observe_fetches
from pipeline.countries import COUNTRIES

logger = logging.getLogger(__name__)
_HOSTS = {"jobs.ashbyhq.com": "ashby", "jobs.lever.co": "lever",
          "job-boards.eu.greenhouse.io": "greenhouse",
          "boards.greenhouse.io": "greenhouse", "job-boards.greenhouse.io": "greenhouse"}
_DIRECTORY = re.compile(r"https://www\.realworkfromanywhere\.com/jobs/[a-z0-9-]+/?")
_GLOBAL = re.compile(r"(?:remote[, -]+(?:worldwide|global)|(?:worldwide|global|anywhere)(?: [-–] remote| \(remote\)| remote)?)", re.I)
_COUNTRY = {name.casefold(): name for name in COUNTRIES.values()}
_COUNTRY.update({"usa": "United States", "uk": "United Kingdom", "state of palestine": "Palestine",
                 "palestinian territories": "Palestine", "palestine, state of": "Palestine"})


def board_link(url, *, listing=False):
    """Extract an identifier only. All requests use fixed vendor connectors."""
    if not isinstance(url, str) or len(url) > 1024 or re.search(r"[\s\\]", url):
        return None
    try:
        parts = urlsplit(url)
    except ValueError:
        return None
    vendor = _HOSTS.get(parts.netloc.lower())
    token = parts.path.strip("/").split("/")[0]
    if (parts.scheme != "https" or not vendor or ".." in token
            or not watch._TENANT.fullmatch(f"{vendor}:{token}")):
        return None
    path = parts.path
    if vendor in {"lever", "ashby"} and path.count("/") >= 3:
        path = re.sub(r"/(?:apply|application)/?$", "", path)
    clean = parts._replace(path=path, query="", fragment="").geturl()
    if not listing and path in {"/" + token, "/" + token + "/"}:
        return vendor, token
    if watch.identity(vendor, token, clean):
        return vendor, token


def hiring_boards(story):
    """Include multi-role advertisements, never replies or deleted posts."""
    seeds = set()
    for post in story.get("children", []):
        if (not isinstance(post, dict) or post.get("type") != "comment"
                or post.get("deleted") or post.get("dead") or not str(post.get("id")).isdigit()
                or (story.get("id") and post.get("parent_id") != story["id"])):
            continue
        body = post.get("text")
        if not isinstance(body, str) or not any(host in body for host in _HOSTS):
            continue
        for anchor in BeautifulSoup(body, "html.parser").select("a[href]"):
            seed = board_link(anchor["href"])
            if seed:
                seeds.add(seed)
    return tuple(sorted(seeds))


def _rotate(items, tick, limit):
    if not items:
        return []
    # Workers can run at the same hour every day. A four-slot stride would
    # starve boards whenever the rotation period divides four.
    day, slot = divmod(tick, 4)
    period = len(items) // gcd(len(items), limit)
    stride = next(n for n in (4, 3, 2, 1) if gcd(period, n) == 1)
    start = ((day * stride + slot) * limit) % len(items)
    return (items[start:] + items[:start])[:limit]


def _directory_boards(frame, tick, budget, deadline, now=None):
    urls = {}
    fresh = set()
    for row in frame.to_dict("records"):
        url = text(row.get("job_url"))
        title = text(row.get("title"))
        company = text(row.get("company")).casefold()
        if (company and row.get("source") == "realworkfromanywhere" and _DIRECTORY.fullmatch(url)
                and watch._ROLE.search(title) and not watch._UNRELATED.search(title)):
            urls.setdefault(company, (url, title))
            if now and row.get("date_posted"):
                try:
                    date = datetime.fromisoformat(text(row["date_posted"]).replace("Z", "+00:00"))
                    if 0 <= (now - date).total_seconds() <= 72 * 3600:
                        fresh.add(company)
                except (TypeError, ValueError):
                    pass
    found = []
    selected = _rotate([entry for name, entry in urls.items() if name in fresh], tick, 3)
    if len(selected) < 3:
        selected.extend(_rotate([entry for name, entry in urls.items() if name not in fresh],
                                tick, 3 - len(selected)))
    with observe_fetches(Counter(), budget):
        for url, title in selected:
            if monotonic() > deadline:
                break
            try:
                markup, final = _read_public(url)
                if not markup or final != url:
                    continue
                page = BeautifulSoup(markup, "html.parser")
                canonical = page.select_one("link[rel=canonical]")
                if (not canonical or canonical.get("href") != url or not page.h1
                        or page.h1.get_text(" ", strip=True).casefold() != title.casefold()):
                    continue
                links = {a["href"] for a in page.select("a[href]") if a.get_text(strip=True) == "Apply"}
                if len(links) == 1 and (seed := board_link(links.pop(), listing=True)):
                    found.append(seed)
            except Exception as exc:
                logger.info("Directory detail skipped (%s)", type(exc).__name__)
    return found


def _opening(row):
    # Never convert a generic remote flag, EMEA or a list of regional offices
    # into a worldwide promise. Downstream checks still inspect the full text.
    item = dict(row, source="ats_discovery_public")
    location = text(row.get("location"))
    other = row.get("secondary_locations") or []
    if row.get("is_remote") is False and _GLOBAL.fullmatch(location):
        return None
    if (location.casefold() == "worldwide" and not other and row.get("is_remote") is None
            and re.search(r"(?im)^\s*[-•]?\s*Contribute from anywhere in the world\.\s*$",
                          text(row.get("description")))):
        item["is_remote"] = True
    if item.get("is_remote") is True and not text(row.get("hiring_scope")):
        if not other and _GLOBAL.fullmatch(location):
            item["hiring_scope"] = "Worldwide"
        elif other and (location.casefold() == "remote" or _GLOBAL.fullmatch(location)
                        or re.fullmatch(r"home[- ]based\s*[-–—,:]\s*worldwide", location, re.I)):
            # A narrower list beats the primary label. Leave mixed city/region
            # lists unresolved instead of guessing their country coverage.
            names = [_COUNTRY.get(text(s).casefold().removesuffix(" (remote)")) for s in other]
            if not all(names):
                return None
            item.update(location="Remote", hiring_scope=", ".join(dict.fromkeys(names)))
    return item


def discover(hn, directory, cache, *, now=None):
    """One bounded public pass per worker cache, independent of who searches first."""
    from pipeline.core_search import employer_boards

    now = now or datetime.now(timezone.utc)
    tick = int(now.timestamp() // 21600)
    deadline = monotonic() + 20
    known = {(fetch, t.casefold()) for fetch, t, _ in employer_boards()}

    def unseen(seed):
        vendor, token = seed
        return (watch.VENDORS[vendor], token.casefold()) not in known

    public = [s for s in hn.attrs.get("public_boards", ()) if unseen(s)]
    targets = _rotate(public, tick, 6)
    extra = _directory_boards(directory, tick, cache.probe_budget, deadline, now)
    targets.extend(s for s in extra if unseen(s) and s not in targets)
    jobs = {}
    visited = 0
    for vendor, token in targets:
        if monotonic() > deadline:
            break
        key = vendor + ":" + token
        try:
            if key not in cache.watch:
                cache.watch[key] = watch._read(vendor, token, cache.probe_budget)
            visited += 1
            recent = []
            for row in cache.watch[key]:
                when = datetime.fromisoformat(row["date_posted"].replace("Z", "+00:00"))
                if 0 <= (now - when).total_seconds() <= 72 * 3600:
                    item = _opening(row)
                    if item:
                        recent.append(item)
            recent.sort(key=lambda r: (not bool(EARLY_CAREER.search(r["title"])),
                                       r.get("hiring_scope") != "Worldwide"))
            for row in recent[:8]:
                jobs.setdefault(row["job_url"], row)
        except Exception as exc:
            logger.info("Public board unavailable (%s)", type(exc).__name__)
    logger.info("Public discovery: %d candidate boards, %d checked, %d recent technical listings",
                len(set(public + extra)), visited, len(jobs))
    return pd.DataFrame(jobs.values())
