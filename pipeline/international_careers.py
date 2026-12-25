"""Small public employer boards with separate index and application pages."""
import re
from urllib.parse import urljoin, urlsplit

import requests
from bs4 import BeautifulSoup

from pipeline.core_ats import USER_AGENT, advertised_job_type
from pipeline.core_match import EARLY_CAREER
from pipeline.core_posting import source_description


CAREERS = {
    "guanta": ("Guanta", "https://www.guanta.ai/en/careers/"),
    "nexorlio": ("Nexorlio", "https://www.nexorlio.com/careers"),
    "solentradigital": ("Solentra Digital", "https://solentradigital.com/careers/"),
}


def _text(node):
    return " ".join(node.stripped_strings) if node else ""


def _page(url):
    response = requests.get(url, timeout=(3, 5), headers={"User-Agent": USER_AGENT}, allow_redirects=False)
    response.raise_for_status()
    if response.status_code != 200:
        raise ValueError("Unexpected career page status")
    page = BeautifulSoup(response.content, "html.parser", from_encoding="utf-8")
    canonical = page.select_one("link[rel=canonical]")
    # Nexorlio publishes the apex domain in canonical links on its www host.
    allowed = {url}
    if url.startswith("https://www.nexorlio.com/"):
        allowed.add(url.replace("www.nexorlio.com/", "nexorlio.com/"))
    if not canonical or canonical.get("href") not in allowed or not page.main:
        raise ValueError("Unrecognized career page")
    return page.main


def _links(token, index, main):
    selector = {"guanta": "section.openings a[href]", "solentradigital": "article h3 a[href]",
                "nexorlio": "a[href]"}[token]
    path = re.escape(urlsplit(index).path.rstrip("/"))
    for link in main.select(selector):
        if not re.fullmatch(path + r"/[a-z0-9-]+/?", link["href"]):
            continue
        title = _text(link if token == "solentradigital" else link.h3)
        if title and re.search(r"\b(?:developer|engineer|data scientist)\b", title, re.I):
            yield urljoin(index, link["href"]), title, "worldwide" in _text(link).casefold()


def _detail(token, url, title, main):
    if _text(main.h1) != title:
        raise ValueError("Listing title changed")
    fields = {_text(dt): _text(dt.find_next_sibling("dd")) for dt in main.select("dt")}
    if token == "guanta":
        article = main.select_one("section.description article")
        worldwide = _text(main.select_one(".metadata .fact")) == "Worldwide"
        remote = re.search(r"\bremote work\b", _text(article), re.I)
        apply = main.select_one("form#careers-form")
    elif token == "nexorlio":
        apply = main.select_one("section#apply form")
        worldwide = remote = fields.get("Location") == "Fully remote — worldwide"
        article = main
    else:
        article = main.select_one("article")
        worldwide = fields.get("Eligibility") == "Open worldwide"
        remote = any(_text(node) == "Remote" for node in main.select("li, dd"))
        apply = main.find("a", href=urlsplit(url).path + "apply/")
    if not article or not apply or not article.select_one("h2"):
        raise ValueError("Missing job description or application")
    if not (worldwide and remote):
        return None
    for node in article.select("form, script, style, nav, footer"):
        node.decompose()
    body = "\n".join(article.stripped_strings)
    body = re.sub(r"\b[\w.+-]+@[\w.-]+\.\w+\b", "[email]", body)
    if re.search(r"\b(?:applications (?:are )?closed|no longer (?:hiring|accepting)|position filled)\b", body, re.I):
        return None
    kind = advertised_job_type(fields.get("Employment type"))
    if not kind and re.search(r"\bintern(?:ship)?\b", title, re.I):
        kind = "internship"
    row = dict(company=CAREERS[token][0], title=title, location="Remote", hiring_scope="Worldwide",
               is_remote=True, job_url=url, description=body, description_completeness="full",
               date_posted="", job_type=kind or "", job_type_is_inferred=not kind)
    if source_description(row).quality != "source":
        raise ValueError("Incomplete role")
    return row


def fetch_careers_jobs(token, company, *, reader=None):
    """A changed detail must be noticed even if the index is unchanged."""
    if reader is not None:
        return reader(CAREERS[token][1], fetch_careers_jobs, company, "careers")
    expected, index = CAREERS[token]
    if company != expected:
        raise ValueError("Unexpected employer")
    links = list(dict.fromkeys(_links(token, index, _page(index))))
    if not links:
        raise ValueError("No recognized job links")
    # Prioritize early-career details and stop the entire board on HTTP errors.
    targets = [(url, title) for url, title, worldwide in links if worldwide or token == "solentradigital"]
    targets.sort(key=lambda pair: not EARLY_CAREER.search(pair[1]))
    rows = []
    for url, title in targets[:5]:
        row = _detail(token, url, title, _page(url))
        if row:
            rows.append(row)
    return rows
