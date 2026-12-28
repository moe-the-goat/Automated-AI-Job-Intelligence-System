"""Small public employer boards with separate index and application pages."""
import re
from datetime import datetime, timezone
from urllib.parse import parse_qs, urljoin, urlsplit

import requests
from bs4 import BeautifulSoup

from pipeline.core_ats import USER_AGENT, advertised_job_type
from pipeline.core_match import EARLY_CAREER
from pipeline.core_posting import job_postings, posting_expired, posting_records_for_url, source_description


CAREERS = {
    "scalable": ("Scalable Capital", "https://api.smartrecruiters.com/v1/companies/ScalableGmbH/postings?limit=100"),
    "macrocoderz": ("MacroCoderz", "https://macrocoderz.com/careers"),
    "yc-mixrank": ("MixRank", "https://www.ycombinator.com/companies/mixrank/jobs"),
    "yc-terrakotta": ("Terrakotta", "https://www.ycombinator.com/companies/terrakotta/jobs"),
    "yc-rudus": ("Rudus", "https://www.ycombinator.com/companies/rudus/jobs"),
    "yc-karumi": ("Karumi", "https://www.ycombinator.com/companies/karumi/jobs"),
    "tpp": ("TPP", "https://tpp-careers.com/roles/"),
    "softwire": ("Softwire", "https://www.softwire.com/careers/open-roles"),
    "complear": ("Complear", "https://complear.com/careers"),
    "pandalogic": ("Pandalogic", "https://www.pandalogic.us/careers"),
    "neofelis": ("NeoFelis Labs", "https://www.neofelislabs.co.uk/careers"),
    "guanta": ("Guanta", "https://www.guanta.ai/en/careers/"),
    "nexorlio": ("Nexorlio", "https://www.nexorlio.com/careers"),
    "solentradigital": ("Solentra Digital", "https://solentradigital.com/careers/"),
    "sendnow": ("SendNow", "https://sendnow.live/careers"),
    "snapvibr": ("SnapVibr", "https://www.snapvibr.com/careers"),
    "recastagency": ("RECAST Agency", "https://recast-agency.com/en/careers"),
    "proofline": ("Proofline", "https://proofline.sh/careers/"),
}

# These boards also publish JobPosting metadata. Match the role, advertised
# location and application separately; a global company footer isn't enough.
_STRUCTURED = {
    "sendnow": ("li a[href]", "div > div", "careers@sendnow.live"),
    "snapvibr": ("article h3 a[href]", None, "careers@snapvibr.com"),
    "recastagency": ("a[href]", "h3", "info@recast-agency.com"),
    "proofline": ("a.career-link[href]", "h3", "intern-applicants@proofline.sh"),
}


def _text(node):
    return " ".join(node.stripped_strings) if node else ""


def _html(url):
    response = requests.get(url, timeout=(3, 5), headers={"User-Agent": USER_AGENT}, allow_redirects=False)
    response.raise_for_status()
    if response.status_code != 200:
        raise ValueError("Unexpected career page status")
    return BeautifulSoup(response.content, "html.parser", from_encoding="utf-8")


def _page(url):
    page = _html(url)
    # Pandalogic streams the actual articles after a loading placeholder,
    # without canonical links. Only accept its fixed host and named pages.
    if url.startswith("https://www.pandalogic.us/careers"):
        if not page.article or not _text(page.title).endswith(" · Pandalogic"):
            raise ValueError("Unrecognized Pandalogic page")
        return page
    canonical = page.select_one("link[rel=canonical]")
    # Nexorlio publishes the apex domain in canonical links on its www host.
    allowed = {url}
    if url.startswith("https://www.nexorlio.com/"):
        allowed.add(url.replace("www.nexorlio.com/", "nexorlio.com/"))
    if not canonical or canonical.get("href") not in allowed or not page.main:
        raise ValueError("Unrecognized career page")
    return page


def _links(token, index, main):
    if token == "pandalogic":
        for link in main.select("article h3 a[href]"):
            title = _text(link)
            if (re.fullmatch(r"/careers/[a-z0-9-]+", link["href"])
                    and re.search(r"\b(?:developer|engineer)\b", title, re.I)
                    and not re.search(r"\b(?:senior|staff|lead)\b", title, re.I)):
                yield urljoin(index, link["href"]), title, "Remote, worldwide" in _text(link.find_parent("article"))
        return
    if token == "neofelis":
        for link in main.select('a[href^="/careers/int-"]'):
            title = _text(link)
            if (re.fullmatch(r"/careers/int-\d+", link["href"])
                    and re.fullmatch(r"(?:(?:Machine Learning Research|Software Engineering|Cloud Services|"
                                     r"Embedded and Edge AI|Agent Trust and Identity|Computer Vision and Perception at the Edge)"
                                     r" Intern|(?:Desktop|Mobile) App Developer Intern(?:, [\w ,]+)?)", title)):
                yield urljoin(index, link["href"]), title, False
        return
    if token in _STRUCTURED:
        selector, heading, _ = _STRUCTURED[token]
    else:
        selector = {"guanta": "section.openings a[href]", "solentradigital": "article h3 a[href]",
                    "complear": "li a[href]", "nexorlio": "a[href]"}[token]
        heading = None if token == "solentradigital" else "h3"
    path = re.escape(urlsplit(index).path.rstrip("/"))
    for link in main.select(selector):
        if not re.fullmatch(path + r"/[a-z0-9-]+/?", link["href"]):
            continue
        title = _text(link.select_one(heading) if heading else link)
        if token == "proofline":
            title = title.replace(", Developer Tools", " — Developer Tools")
        if title and re.search(r"\b(?:developer|engineer|engineering intern|data scientist)\b", title, re.I):
            yield urljoin(index, link["href"]), title, "worldwide" in _text(link).casefold()


def _structured_role(token, url, title, page):
    records = posting_records_for_url(list(job_postings(page)), url)
    if len(records) != 1:
        raise ValueError("Missing or ambiguous job metadata")
    role = records[0]
    employer = role.get("hiringOrganization")
    if (role.get("title") != title or not isinstance(employer, dict)
            or employer.get("name") != CAREERS[token][0]):
        raise ValueError("Mismatched employer or role")
    if role.get("jobLocationType") != "TELECOMMUTE" or posting_expired(
            role.get("validThrough"), datetime.now(timezone.utc)):
        return None
    if "jobLocation" in role:
        location = role["jobLocation"]
        if not isinstance(location, dict) or not isinstance(location.get("address"), dict):
            return None
        if location["address"].get("addressCountry") not in {"Global", "Worldwide"}:
            return None
    if "applicantLocationRequirements" in role:
        areas = role["applicantLocationRequirements"]
        areas = areas if isinstance(areas, list) else [areas]
        if not all(isinstance(area, dict) and area.get("@type") == "Country"
                   and isinstance(area.get("name"), str) and area["name"].strip() for area in areas):
            return None
        names = {area["name"].strip() for area in areas}
        # RECAST and Proofline enumerate all 249 ISO territories, including
        # Palestine. Never promote a shorter country list to worldwide.
        if names != {"Worldwide"} and not (len(names) == len(areas) == 249 and "Palestinian Territories" in names):
            return None
    for link in page.main.select('a[href^="mailto:"]'):
        target = urlsplit(link["href"])
        if target.path != _STRUCTURED[token][2]:
            continue
        subject = parse_qs(target.query).get("subject", [""])[0]
        if (token == "proofline" and "Intern" in title) or title in subject:
            return role
    raise ValueError("Missing role application")


def _detail(token, url, title, main, role=None):
    if _text(main.h1) != title:
        raise ValueError("Listing title changed")
    fields = {_text(dt): _text(dt.find_next_sibling("dd")) for dt in main.select("dt")}
    if token == "complear":
        article = main
        header = main.h1.find_parent("section")
        if not header or not header.select_one('a[href="#apply"]'):
            return None
        labels = {_text(node) for node in header.select("div")}
        worldwide = remote = "Remote (Worldwide)" in labels
        if "Full-time" in labels:
            fields["Employment type"] = "Full-time"
        apply = main.select_one('#apply form:has(input[type=file]) button[type=submit]:not([disabled])')
        if not apply:
            return None
    elif token == "pandalogic":
        article = main
        worldwide = remote = fields.get("Location") == "Remote, worldwide"
        apply = article.select_one('form:has(input[type=file][required]) button[type=submit]:not([disabled])')
        if not apply or "Apply for " + title not in _text(article):
            return None
    elif token == "guanta":
        article = main.select_one("section.description article")
        worldwide = _text(main.select_one(".metadata .fact")) == "Worldwide"
        remote = re.search(r"\bremote work\b", _text(article), re.I)
        apply = main.select_one("form#careers-form")
    elif token == "nexorlio":
        apply = main.select_one("section#apply form")
        worldwide = remote = fields.get("Location") == "Fully remote — worldwide"
        article = main
    elif token == "solentradigital":
        article = main.select_one("article")
        worldwide = fields.get("Eligibility") == "Open worldwide"
        remote = any(_text(node) == "Remote" for node in main.select("li, dd"))
        apply = main.find("a", href=urlsplit(url).path + "apply/")
    else:
        article = main.select_one("article") if token == "sendnow" else main
        apply = role
        if token == "snapvibr":
            remote = worldwide = _text(main.select_one("header .career-badge-remote")) == "100% Remote (Worldwide)"
            if "Accepting Applications" not in [_text(x) for x in main.select("header .career-badge")]:
                return None
        elif token == "proofline":
            remote = worldwide = _text(main.select_one("header .learn-meta")).startswith("Fully remote worldwide ·")
        else:
            remote = worldwide = fields.get("Location") in {"Remote, worldwide", "Remote · Worldwide"}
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
    role = role or {}
    kind = advertised_job_type(role.get("employmentType") or fields.get("Employment type"))
    if not kind and re.search(r"\bintern(?:ship)?\b", title, re.I):
        kind = "internship"
    row = dict(company=CAREERS[token][0], title=title, location="Remote", hiring_scope="Worldwide",
               is_remote=True, job_url=url, description=body, description_completeness="full",
               date_posted=role.get("datePosted") or "", job_type=kind or "", job_type_is_inferred=not kind)
    if source_description(row).quality != "source":
        raise ValueError("Incomplete role")
    return row


def _neofelis_role(page, url, title, company):
    """Keep the actual country list. The London office is not the workplace."""
    from pipeline.core_posting import clean_description
    records = posting_records_for_url(list(job_postings(page)), url)
    code = url.rsplit("/", 1)[1].upper()
    if len(records) != 1 or not page.main or _text(page.main.h1) != title:
        raise ValueError("Unverified internship identity")
    role = records[0]
    if (role.get("url") != url or role.get("title") != title
            or role.get("identifier", {}).get("value") != code
            or role.get("hiringOrganization", {}).get("name") != company):
        raise ValueError("Mismatched internship metadata")
    kinds = role.get("employmentType")
    expiry = role.get("validThrough")
    if not isinstance(expiry, str):
        return None
    datetime.fromisoformat(expiry.replace("Z", "+00:00"))
    if (role.get("jobLocationType") != "TELECOMMUTE" or not isinstance(kinds, list) or "INTERN" not in kinds
            or "Remote, worldwide" not in _text(page.main.h1.parent)
            or posting_expired(expiry, datetime.now(timezone.utc))):
        return None
    countries = role.get("applicantLocationRequirements")
    if not isinstance(countries, list) or not all(
            isinstance(area, dict) and area.get("@type") == "Country" and isinstance(area.get("name"), str)
            for area in countries):
        return None
    names = ["Palestine" if x["name"] == "Palestine, State of" else x["name"] for x in countries]
    if "Palestine" not in names:
        return None
    subject = code + " " + title.replace(",", "")
    if not any(urlsplit(a["href"]).path == "careers@neofelislabs.co.uk"
               and parse_qs(urlsplit(a["href"]).query).get("subject") == [subject]
               for a in page.main.select('a[href^="mailto:"]')):
        raise ValueError("Missing internship application")
    body = clean_description(role.get("description") or "")
    if re.search(r"\b(?:applications (?:are )?closed|position filled|no longer accepting applications)\b",
                 body + "\n" + _text(page.main.h1.parent), re.I):
        return None
    if not all(label in body for label in ("You will", "You bring", "How to apply")):
        raise ValueError("Incomplete internship description")
    row = dict(company=company, title=title, location="Remote", is_remote=True,
               hiring_scope=", ".join(names), job_url=url, job_type="internship", job_type_is_inferred=False,
               description=re.sub(r"\b[\w.+-]+@[\w.-]+\.\w+\b", "[email]", body),
               description_completeness="full", date_posted=role.get("datePosted") or "")
    return row if source_description(row).quality == "source" else None


def _tpp(index):
    listing = _page(index).main
    booking = _page(urljoin(index, "/aptitude-test/")).main
    faq = _page(urljoin(index, "/faqs/")).main
    options = {_text(option) for option in booking.select(
        'form[action="/aptitude-test/"] select:not([disabled]) option:not([disabled])')}
    # This is an employer policy, not a guarantee for a particular applicant.
    policy = next((_text(p) for p in faq.select(".panel-collapse")
                   if _text(p).startswith("We can sponsor visa applications for the Skilled Worker visa")), "")
    if not policy or "We have one office in Leeds and most of our roles are based here" not in _text(faq):
        return []
    rows = []
    for title in ("Graduate Software Developer", "Graduate AI and Machine Learning Software Engineer"):
        url = index + title.lower().replace(" ", "-") + "/"
        if title not in options or not listing.find("a", href=url):
            continue
        main = _page(url).main
        content = main.select_one(".role-content")
        if (_text(main.h1) != title or not main.select_one('a[href="/aptitude-test/"]')
                or not content or not content.select_one(".requirements-container")):
            continue
        for extra in content.select("h4, iframe, script, form, .modal"):
            extra.decompose()
        body = "\n".join(content.stripped_strings)
        if re.search(r"applications (?:are )?closed|no longer accepting", body, re.I):
            continue
        rows.append(dict(company="TPP", title=title, job_url=url, location="Leeds, UK",
                         description=f"{body}\nEmployer FAQ\n{policy}", description_completeness="full",
                         date_posted="", is_remote=False, job_type="", job_type_is_inferred=True))
    return rows


def _softwire(index):
    # The site renders its vacancies from embedded slugs. Never fetch a URL
    # supplied by the index. Verify the intake again on the application form.
    data = " ".join(tag.get_text() for tag in _html(index).select("script")).replace('\\"', '"')
    years = set(re.findall(r'"slug":"graduate-consultant-software-engineer-(20\d\d)"', data))
    if not years:
        raise ValueError("No recognized Softwire graduate intake")
    rows = []
    for year in sorted(years, reverse=True)[:2]:
        url = f"{index}/graduate-consultant-software-engineer-{year}"
        main = _html(url).main
        title = f"Graduate Consultant Software Engineer {year}"
        if not main or _text(main.h1) != title:
            raise ValueError("Unexpected graduate intake")
        body = _text(main)
        location = "London | Cambridge | Manchester"
        links = {a["href"] for a in main.select("a[href]") if _text(a) == "Apply Now"}
        if ("This is a permanent role" not in body or "Location " + location not in body
                or re.search(r"applications (?:are )?closed|no longer accepting", body, re.I)
                or len(links) != 1):
            continue
        link = links.pop()
        if not re.fullmatch(r"https://online\.softwire\.com/apply/form\?vacancyCode=[a-zA-Z0-9]+", link):
            continue
        form = _html(link).select_one('form#application[action="/apply/submit"]')
        if _text(form and form.select_one("strong")) != f"Consultant software engineer {year} UK":
            continue
        rows.append(dict(company="Softwire", title=title, job_url=url, location=location,
                         description=body, description_completeness="full", date_posted="",
                         is_remote=False, job_type="fulltime", job_type_is_inferred=False))
    return rows


def _remote_entry(index, read, now):
    """Keep the published country list even when the visible label says worldwide."""
    from pipeline.core_posting import clean_description
    board = read(index)
    links = {}
    for anchor in board.select("main a[href^='/careers/']"):
        if not re.fullmatch(r"/careers/[a-z0-9-]+", anchor["href"]):
            continue
        title = _text(anchor.h3)
        tags = {_text(x) for x in anchor.select("li")}
        if title and "Remote" in tags and tags & {"Entry level", "Internship"}:
            links[urljoin(index, anchor["href"])] = title
    rows = []
    for url, title in list(links.items())[:5]:
        detail = read(url)
        ads = list(job_postings(detail))
        if len(ads) != 1 or not detail.main or _text(detail.main.h1) != title:
            continue
        ad = ads[0]
        form = detail.main.select_one("form:has(button[type=submit]):has(input[name=cv])")
        if (ad.get("url") != url or ad.get("title") != title
                or not isinstance(ad.get("hiringOrganization"), dict)
                or ad["hiringOrganization"].get("name") != "MacroCoderz"
                or ad.get("jobLocationType") != "TELECOMMUTE"
                or ad.get("directApply") is not True or not form
                or not form.find("input", attrs={"name":"role", "value":title})):
            continue
        try:
            published = datetime.fromisoformat(ad["datePosted"].replace("Z", "+00:00")).date()
            expires = datetime.fromisoformat(ad["validThrough"].replace("Z", "+00:00"))
            if published > now.date() or expires.tzinfo is None or expires <= now:
                continue
        except (KeyError, ValueError, TypeError, AttributeError):
            continue
        countries = ad.get("applicantLocationRequirements")
        if not isinstance(countries, list) or not countries or not all(
                isinstance(x, dict) and x.get("@type") == "Country" and isinstance(x.get("name"), str)
                and x["name"].strip() for x in countries):
            continue
        kind = advertised_job_type(ad.get("employmentType"))
        row = dict(company="MacroCoderz", title=title, job_url=url, location="Remote",
                   hiring_scope=", ".join(x["name"] for x in countries), is_remote=True,
                   description=clean_description(ad.get("description")), description_completeness="full",
                   date_posted=published.isoformat(), job_type=kind or "", job_type_is_inferred=not kind)
        if source_description(row).quality == "source":
            rows.append(row)
    return rows


def fetch_careers_jobs(token, company, *, reader=None):
    """A changed detail must be noticed even if the index is unchanged."""
    if reader is not None:
        return reader(CAREERS[token][1], fetch_careers_jobs, company, "careers")
    expected, index = CAREERS[token]
    if company != expected:
        raise ValueError("Unexpected employer")
    if token == "scalable":
        from pipeline.scalable_careers import openings
        return openings(index, company)
    if token == "macrocoderz":
        return _remote_entry(index, _page, datetime.now(timezone.utc))
    if token.startswith("yc-"):
        from pipeline.yc_graduates import graduate_jobs
        if token == "yc-mixrank":
            employer = _page("https://mixrank.com/careers/")
            if "Work remotely, from anywhere" not in {_text(h) for h in employer.select("h3")}:
                return []
            return graduate_jobs(index, company, _html, global_remote=True)
        return graduate_jobs(index, company, _html)
    if token == "tpp":
        return _tpp(index)
    if token == "softwire":
        return _softwire(index)
    page = _page(index)
    links = list(dict.fromkeys(_links(token, index, page if token == "pandalogic" else page.main)))
    if not links:
        raise ValueError("No recognized job links")
    # Prioritize early-career details and stop the entire board on HTTP errors.
    junior = set()
    if token == "sendnow":
        # Some SendNow titles omit the level shown alongside the title.
        junior = {urljoin(index, anchor["href"]) for anchor in page.main.select("li a[href]")
                  if re.search(r"\bJunior\s*·", _text(anchor))}
    if token in _STRUCTURED:
        targets = [(url, title) for url, title, _ in links if EARLY_CAREER.search(title) or url in junior]
    else:
        targets = [(url, title) for url, title, worldwide in links
                   if worldwide or token in {"solentradigital", "neofelis"}]
    targets.sort(key=lambda pair: not EARLY_CAREER.search(pair[1]))
    rows = []
    limit = 8 if token in {"sendnow", "neofelis"} else 5
    if token in {"sendnow", "neofelis"} and len(targets) > limit:
        # Rotate overflow rather than revisiting the same prefix forever.
        offset = (datetime.now(timezone.utc).toordinal() * limit) % len(targets)
        targets = targets[offset:] + targets[:offset]
    for url, title in targets[:limit]:
        page = _page(url)
        if token == "pandalogic":
            if _text(page.title) == title + " · Pandalogic" and len(page.select("article")) == 1:
                row = _detail(token, url, title, page.article)
                if row:
                    rows.append(row)
            continue
        if token == "neofelis":
            row = _neofelis_role(page, url, title, company)
            if row:
                rows.append(row)
            continue
        role = None
        if token in _STRUCTURED:
            role = _structured_role(token, url, title, page)
            if not role:
                continue
        row = _detail(token, url, title, page.main, role)
        if row:
            rows.append(row)
    return rows
