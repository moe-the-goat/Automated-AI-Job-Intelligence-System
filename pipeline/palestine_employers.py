"""Deterministic local hiring routes. Never infer a role from a company name or CV form."""
from datetime import datetime
import json
import re
from urllib.parse import urljoin, urlsplit
from zoneinfo import ZoneInfo

from bs4 import BeautifulSoup

from pipeline.board_health import BoardHealth
from pipeline.core_posting import source_description


def _text(node):
    return " ".join(node.stripped_strings) if node else ""


def _job(company, source, url, title, body, location="", kind=""):
    return dict(company=company, source="ats_" + source, title=title, job_url=url,
                description=_text(body), description_completeness="full",
                job_type=kind, job_type_is_inferred=not kind, location=location, date_posted="")


def _homyt_links(page, base):
    for anchor in page.select("a[href]"):
        match = re.fullmatch(r"https://homyt\.com/(?:en/)?join_detail/(\d+)", anchor["href"])
        title = _text(anchor)
        if match and title and title.lower() != "view job":
            yield f"https://homyt.com/en/join_detail/{match[1]}", title


def _homyt_detail(page, title, url, company):
    article = page.select_one("article.blog-item")
    slug = url.rsplit("/", 1)[1]
    if (article and _text(page.h1) == title == _text(article.h3)
            and article.find("a", href=f"https://homyt.com/join_apply/{slug}")):
        return _job(company, "homyt", url, title, article)


def _krioza_links(page, base):
    for anchor in page.select("main a[href]"):
        match = re.fullmatch(r"/jobs/([\w-]+-\d+)", anchor["href"])
        if (match and _text(anchor.h3) and not re.search(r"^Accounting\b", _text(anchor.h3), re.I)
                and re.fullmatch(r"[1-9]\d* open positions?", _text(anchor.h5), re.I)):
            yield f"{base}/{match[1]}", _text(anchor.h3)


def _krioza_posted(page, slug):
    for script in page.select('script[type="application/ld+json"]'):
        try:
            data = json.loads(script.string or "")
        except ValueError:
            continue
        graph = data.get("@graph") if isinstance(data, dict) else None
        if not isinstance(graph, list):
            continue
        for item in graph:
            if (not isinstance(item, dict) or item.get("@type") != "JobPosting"
                    or not re.fullmatch(r"https://(?:www\.)?krioza\.com/jobs/" + re.escape(slug)
                                        + r"/?#jobposting", str(item.get("@id")))):
                continue
            try:
                posted = datetime.fromisoformat(str(item.get("datePosted")).replace("Z", "+00:00"))
            except ValueError:
                continue
            if posted.tzinfo:
                return posted.isoformat()
    return ""


def _krioza_detail(page, title, url, company):
    slug = url.rsplit("/", 1)[1]
    main = page.select_one("main #wrap.js_hr_recruitment")
    if (main and _text(main.h1) == title and main.find("a", href=f"/jobs/apply/{slug}")
            and any(_text(heading) == "Requirements" for heading in main.select("h3"))):
        # Keep independent requirements on separate lines. Inline emphasis
        # inside a single alternative must not split it into two requirements.
        from pipeline.core_posting import clean_description
        row = _job(company, "krioza", url, title, main, _text(main.address))
        row["date_posted"] = _krioza_posted(page, slug)
        row["description"] = clean_description(str(main))
        return row


def _astra_links(page, base):
    for anchor in page.select("a.careers-job[href]"):
        if (re.fullmatch(r"/careers/\d+/", anchor["href"]) and _text(anchor.b)
                and "مندوب" not in _text(anchor.b)):
            yield "https://jobs.astra.ps" + anchor["href"], _text(anchor.b)


def _astra_detail(page, title, url, company):
    article = page.select_one("article.careers-about")
    chips = [_text(x) for x in page.select(".careers-hero-job .careers-chip")]
    if (article and _text(page.h1) == title and page.select_one('a.careers-cta[href="#apply"]')
            and page.select_one("#apply") and len(chips) == 2):
        kind = {"تدريب": "internship", "دوام كامل": "fulltime", "دوام جزئي": "parttime"}.get(chips[0], "")
        return _job(company, "astra", url, title, article, chips[1], kind)


def _today():
    return datetime.now(ZoneInfo("Asia/Jerusalem")).date()


def _closing(date):
    try:
        return datetime.strptime(date, "%d-%b-%Y").date()
    except ValueError:
        return None


def _ooredoo_links(page, base):
    for tr in page.select("tr"):
        cells = tr.find_all("td")
        anchor = tr.select_one('a[href^="/palestine/vacancy/"]')
        if (len(cells) == 4 and _text(cells[2]) not in {"Sales", "Finance", "Human Resources"}
                and anchor and re.fullmatch(r"/palestine/vacancy/\d+", anchor["href"])
                and re.fullmatch(r"VAC\d+", _text(cells[0]))):
            close = _closing(_text(cells[3]))
            if close and close >= _today():
                yield "https://ooredoo.sniperhire.net" + anchor["href"], (
                    _text(cells[0]), _text(anchor), close)


def _ooredoo_detail(page, key, url, company):
    number, title, close = key
    section = page.select_one(".vacancydetails")
    if not section or _text(section.select_one(".vac-num")) != f"{number} - {title}":
        return
    fields = {_text(li.select_one(".descr")): _text(li.select_one(".sc-val"))
              for li in section.select("ul.searchCategs li")}
    if (close < _today() or _closing(fields.get("Closing Date:", "")) != close
            or not fields.get("Location:", "").startswith("Palestine")
            or not any(_text(a) == "Apply for this Vacancy" for a in page.select("a[href]"))):
        return
    parts = [_text(node) for node in section.select(".sectn")
             if not _text(node).startswith("Internal Information")]
    if len(parts) < 2:
        return
    kind = "fulltime" if fields.get("Contract Type:", "").startswith("Full Time") else ""
    job = _job(company, "ooredoo", url, title, None, fields["Location:"], kind)
    job.update(description="\n".join(parts), valid_through=close.isoformat())
    return job


def _palaid_links(page, base):
    if page.select_one('a[href="https://www.palaid.ps/electrical-engineer"]') and _text(page.h3):
        yield "https://www.palaid.ps/electrical-engineer", _text(page.h3)


def _palaid_detail(page, title, url, company):
    if (_text(page.h1) == title and page.main and "West Bank, Palestine" in _text(page.main)
            and page.select_one('a[href="https://www.palaid.ps/submit-your-application"]')):
        return _job(company, "palaid", url, title, page.main, "West Bank, Palestine",
                    "internship" if "Internship" in _text(page.main) else "")


def _supercode_links(page, base):
    for card in page.select(".job-item"):
        title = _text(card.h2)
        apply = card.select_one("a[href]")
        if (not title or not apply or _text(apply) != "Apply"
                or not re.fullmatch(r"https://www\.supercode\.ps/en/job/apply/new\?id=[1-9]\d*", apply["href"])
                or re.search(r"when there is a vacancy|join (?:to )?the super code|closed|expired|deadline|انتهى",
                             _text(card), re.I)):
            continue
        yield apply["href"], title


def _supercode_detail(page, title, url, company):
    area = page.select_one(".contact-area")
    form = area.select_one('form[action="/en/job/apply/new"]') if area else None
    if (not form or " ".join(_text(page.h1).split()) != "Apply " + title
            or not form.select_one('input[name="job_id"][value="' + url.rsplit("=", 1)[1] + '"]')
            or not form.select_one('[type="submit"]:not([disabled])')):
        return None
    form.decompose()
    if not re.search(r"qualifications|المؤهلات", _text(area), re.I):
        return None
    return _job(company, "supercode", url, title, area)


# Registration uses the normalized URL. Requests preserve the canonical trailing slash.
def _deloitte_links(page, base):
    from pipeline.region_weighting import matches_career_path
    for card in page.select('a[href]'):
        title = _text(card)
        if (re.fullmatch(r"https://middleeastjobs\.deloitte\.com/careersME/PipelineDetail/"
                         r"[\w-]+/[0-9]+", card["href"])
                and (matches_career_path(title) or re.search(r"\bIT Audit\b", title, re.I))):
            yield card["href"], title


def _deloitte_detail(page, title, url, company):
    from pipeline.core_posting import job_postings, clean_description, posting_expired
    detail = page.select_one("main article.article--details")
    apply = "https://middleeastjobs.deloitte.com/careersME/Login?pipelineId=" + url.rsplit("/", 1)[1]
    if (not detail or _text(page.select_one("main h2")) != title
            or "Ramallah, Palestine" not in detail.stripped_strings
            or not any(_text(a) == "Apply" for a in page.select("main a[href]") if a["href"] == apply)):
        return
    items = [item for item in job_postings(page) if item.get("title") == title]
    if len(items) != 1 or posting_expired(items[0].get("validThrough"), datetime.now(ZoneInfo("Asia/Jerusalem"))):
        return
    try:
        posted = datetime.strptime(items[0].get("datePosted") or "", "%Y-%m-%d").date()
    except (TypeError, ValueError):
        return
    if posted > _today():
        return
    row = _job(company, "deloitte", url, title, detail, "Ramallah, Palestine",
               "internship" if re.search(r"\bintern(?:ship)?\b", title, re.I) else "")
    row.update(description=clean_description(str(detail)), date_posted=posted.isoformat())
    return row


def _next_links(page, base):
    from pipeline.region_weighting import matches_career_path
    for card in page.select("main a[href]"):
        title = _text(card.h3)
        if (matches_career_path(title) and "View role & apply" in _text(card)
                and re.fullmatch(r"/careers/[a-z0-9-]+", card["href"])):
            yield urljoin(base, card["href"]), title


def _next_detail(page, title, url, company):
    from pipeline.core_posting import job_postings, clean_description, posting_expired
    if (_text(page.select_one("main h1")) != title or not page.select_one("main #apply form")
            or not page.select_one('main a[href="#apply"]')):
        return
    records = [item for item in job_postings(page) if item.get("url") == url
               and item.get("title") == title and item.get("directApply") is True
               and isinstance(item.get("hiringOrganization"), dict)
               and item["hiringOrganization"].get("name") == "Next Dynamics Inc."]
    if len(records) != 1:
        return
    item = records[0]
    headings = [h for h in page.select("main h2") if _text(h) == "Required qualifications"]
    if len(headings) != 1 or posting_expired(item.get("validThrough"), datetime.now(ZoneInfo("Asia/Jerusalem"))):
        return
    content = headings[0].find_parent("section")
    if not content or "Key responsibilities" not in _text(content.parent):
        return
    try:
        posted = datetime.fromisoformat(str(item.get("datePosted")).replace("Z", "+00:00"))
    except ValueError:
        return
    if not posted.tzinfo or posted.date() > _today():
        return
    # The employer accepts applications but does not publish a hiring area.
    row = _job(company, "nextdynamics", url, title, None,
               kind="fulltime" if item.get("employmentType") == "FULL_TIME" else "")
    row.update(description=clean_description(str(content.parent)), date_posted=posted.isoformat())
    return row


DIRECT = {
    "https://middleeastjobs.deloitte.com/careersME/SearchJobs?search=Ramallah":
        ("deloitte", _deloitte_links, _deloitte_detail),
    "https://nextdynamicsinc.com/careers": ("nextdynamics", _next_links, _next_detail),
    "https://www.supercode.ps/en/jobs": ("supercode", _supercode_links, _supercode_detail),
    "https://homyt.com/en/join_show/11": ("homyt", _homyt_links, _homyt_detail),
    "https://www.krioza.com/jobs": ("krioza", _krioza_links, _krioza_detail),
    "https://jobs.astra.ps/careers/": ("astra", _astra_links, _astra_detail),
    "https://ooredoo.sniperhire.net/palestine?language=en": ("ooredoo", _ooredoo_links, _ooredoo_detail),
    "https://www.palaid.ps/careers": ("palaid", _palaid_links, _palaid_detail),
}


def _erpmax(page, company, report):
    roles = []
    for card in page.select(".result .my-5"):
        link = card.select_one("a[href]")
        title = _text(card.h3)
        if not title or not link or _text(link) != "Apply Now":
            report.counts["unsupported"] += 1
            continue
        slug = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")
        if not slug or link["href"] != f"/job_application?new=1&job_title={slug}":
            report.counts["unsupported"] += 1
            continue
        body = _text(card)
        if re.search(r"آخر موعد|deadline|closing date", body, re.I):
            stamp = re.search(r"آخر موعد[^.]{0,40}?(\d{1,2}/\d{1,2}/\d{4})", body)
            try:
                close = datetime.strptime(stamp[1], "%d/%m/%Y").date() if stamp else None
            except ValueError:
                close = None
            if not close or close < _today():
                report.counts["expired" if close else "unsupported"] += 1
                continue
        row = _job(company, "erpmax", "https://www.erpmaxsolutions.com" + link["href"], title, card)
        if source_description(row).quality == "source":
            roles.append(row)
        else:
            report.counts["unsupported"] += 1
    return roles


def _explicit_empty(page, name):
    content = _text(page).replace("\u200b", "")
    if name == "logitude":
        current = content.partition("Current Openings")[2].partition("Previous Opportunities")[0]
        return current.strip().casefold() == "no open positions currently"
    if name == "vita":
        return any(_text(x).casefold() == "no open positions" for x in page.select("h1, h2, h3"))
    if name == "alameen":
        return any(_text(x) == "No open positions right now" for x in page.select("h2"))
    if name == "adham":
        return "No open positions at the moment" in content
    if name == "isra":
        return "لا توجد وظائف شاغرة" in content
    if name == "bisan":
        return "we don't have open positions" in content
    if name == "hesabate":
        return bool(re.search(r"لا يوجد (?:أي )?(?:وظائف|شواغر|شاغر وظيفي)", content))
    if name == "provision":
        roles = page.select('a[href^="https://provision.ps/en/careers/"]')
        return bool(roles) and all("Closed" in _text(x) for x in roles)
    return False


# Do not send archived ads, speculative applications or JS shells for AI extraction.
MONITORS = {
    "https://mediflex.cloud/en/career": "mediflex",
    "https://unicoders.io/careers": "unicoders",
    "https://www.vita.ps/careers": "vita",
    "https://www.iconnect-tech.com/home/careers": "iconnect",
    "https://career.fratello-holding.com/": "fratello",
    "https://www.endeavorpal.com/careers/": "endeavor",
    "https://radixtechs.com/careers/": "radix",
    "https://progmix.dev/join-the-team": "progmix",
    "https://www.adham.ps/career": "adham",
    "https://iscosoft.com/careers": "isra",
    "https://www.bisan.com/careers": "bisan",
    "https://www.erpmaxsolutions.com/jobs": "erpmax",
    "https://www.logitudeworld.com/careers/": "logitude",
    "https://alameentech.com/en/careers": "alameen",
    "https://hesabate.hesabate.com/jobs": "hesabate",
    "https://provision.ps/en/careers": "provision",
}


def _careers_script(page, url, name, report):
    """Read one same-origin public asset as text. Never execute downloaded scripts."""
    import requests
    import time
    from pipeline.core_ats import USER_AGENT

    path, ceiling = {
        "vita": (r"/assets/index-[\w-]+\.js", 5_000_000),
        "radix": (r"/static/js/main\.[a-f0-9]+\.js", 750_000),
    }[name]
    links = [tag["src"] for tag in page.select("script[src]") if re.fullmatch(path, tag["src"])]
    if len(links) != 1:
        return ""
    deadline = time.monotonic() + 6
    try:
        with requests.get(urljoin(url, links[0]), timeout=(2, 4), stream=True,
                          allow_redirects=False, headers={"User-Agent": USER_AGENT}) as response:
            if not report.accepted(response):
                return ""
            data = bytearray()
            for block in response.iter_content(65536):
                if time.monotonic() > deadline or len(data) + len(block) > ceiling:
                    report.counts["limited"] += 1
                    return ""
                data.extend(block)
            return data.decode("utf-8", errors="replace")
    except requests.RequestException:
        report.counts["failed"] += 1
        return ""


def _monitor_state(page, url, name, report):
    """Distinguish explicitly closed boards from general recruitment pages."""
    if name in {"mediflex", "unicoders"}:
        # Shared application widgets cannot uniquely identify a requisition.
        # Keep watching for independent role links via _board_details.
        if name == "mediflex":
            options = {_text(item) for item in page.select("form option")}
            if any(_text(card.select_one(".job-title")) in options and _text(card.select_one("button")) == "Apply Now"
                   for card in page.select(".job-card")):
                return "discovery_only"
        elif ("Open Positions" in _text(page.main) and "Ramallah, Palestine" in _text(page.main)
              and any(_text(b) == "Apply Now" for b in page.select("main button"))):
            return "discovery_only"
    if name == "progmix" and _text(page.select_one("main h1")) == "Join the team":
        intro = page.select_one("main .inner-body-desc")
        if ("Progmix supports equal employment opportunities" in _text(intro)
                and not page.select_one("main a[href], main form, main h2, main h3")):
            return "discovery_only"
    if name == "endeavor" and page.select_one("#__nuxt"):
        configs = (tag.string or "" for tag in page.select("script:not([src])"))
        if any('window.__NUXT__.config=' in config and 'disableFeaturedJob:"true"' in config
               for config in configs):
            return "discovery_only"
    if name == "vita" and page.select_one("#root"):
        script = _careers_script(page, url, name, report)
        # The translation dictionary also lists departments and sample roles.
        # Require a rendered no-openings heading and resume invitation together.
        if ('noOpenings:"No Open Positions"' in script
                and re.search(r'"static\.careers\.title".{0,550}"h2".{0,150}"static\.careers\.noOpenings"'
                              r'.{0,800}"static\.careers\.contactUs"', script)):
            return "empty"
    if name == "radix" and page.select_one("main.careers-prerender #jobs"):
        script = _careers_script(page, url, name, report)
        # Descriptions stay published after hiring. Check the entire role array.
        arrays = re.findall(r'\[({id:\d+,key:"\w+",department:[^\[\]]{1,30000})\]', script)
        if (len(arrays) == 1 and '"hired"===' in script and "careers.positionFilled" in script
                and all(re.fullmatch(r'\{id:\d+,key:"\w+",department:[^{}]+,status:"hired"\}', item)
                        for item in re.split(r'(?<=\}),(?=\{)', arrays[0]))):
            return "empty"
    return "unsupported"


def monitor(url, company, health):
    import requests
    from pipeline.core_ats import HTTP_TIMEOUT, USER_AGENT
    name = MONITORS[url]
    report = BoardHealth(name, health)
    try:
        response = requests.get(url, timeout=HTTP_TIMEOUT, headers={"User-Agent": USER_AGENT},
                                allow_redirects=False)
    except requests.RequestException:
        report.counts["failed"] += 1
        return report.finish([])
    if not report.accepted(response):
        return report.finish([])
    page = BeautifulSoup(response.content, "html.parser", from_encoding="utf-8")
    if _explicit_empty(page, name):
        return report.finish([])
    jobs = (_erpmax(page, company, report) if name == "erpmax"
            else _board_details(page, url, company, report))
    if not jobs and not report.counts:
        state = _monitor_state(page, url, name, report)
        if state != "empty" and not report.counts:
            report.counts[state] += 1
    return report.finish(jobs)


def _board_details(page, url, company, report):
    """Look for exact published details on monitored boards as layouts change."""
    import requests
    from pipeline.core_ats import USER_AGENT
    from pipeline.core_posting import job_postings
    from pipeline.url_validation import is_specific_job_url_like
    if MONITORS[url] == "logitude":
        # Old links in the second section still look like active applications.
        archived = page.find(string=re.compile("Previous Opportunities", re.I))
        if not archived:
            return []
        for link in list(archived.find_all_next("a")):
            link.decompose()
    seen, jobs, closed = set(), [], set()
    candidates = []
    # A client-rendered board can still advertise a specific public detail URL.
    # Never score the index record itself or follow unrelated structured data.
    dynamic = MONITORS[url] in {"vita", "radix", "progmix", "endeavor", "mediflex", "unicoders"}
    for link in page.select("a[href]"):
        if re.search(r"\b(?:closed|filled|expired|hired)\b|منتهي", _text(link), re.I):
            if dynamic:
                try:
                    closed.add(urljoin(url, link["href"]).rstrip("/"))
                except ValueError:
                    continue
        else:
            candidates.append(link["href"])
    if dynamic:
        candidates.extend(record["url"] for record in job_postings(page)
                          if isinstance(record.get("url"), str))
    for href in candidates:
        if report.stop or len(seen) >= 4:
            break
        try:
            target = urljoin(url, href)
            parts = urlsplit(target)
            if (parts.scheme != "https" or parts.netloc != urlsplit(url).netloc
                    or parts.fragment or parts.query or target.rstrip("/") == url.rstrip("/")
                    or not is_specific_job_url_like(target) or target in seen or target.rstrip("/") in closed):
                continue
            seen.add(target)
            response = requests.get(target, timeout=(2, 4), allow_redirects=False,
                                    headers={"User-Agent": USER_AGENT})
            if report.accepted(response):
                row = _indexed_role(response.text, target, company)
                if row:
                    jobs.append(row)
                elif dynamic:
                    report.counts["unsupported"] += 1
        except (requests.RequestException, ValueError, TypeError, RecursionError, OverflowError):
            report.counts["failed"] += 1
    return jobs


def _indexed_role(markup, url, company):
    """Search is discovery only. Require the original employer and current evidence."""
    from pipeline.core_jobsps import parse_jobposting_ld
    from pipeline.core_posting import _same_company, job_postings, posting_records_for_url

    page = BeautifulSoup(markup, "html.parser")
    records = posting_records_for_url(list(job_postings(page)), url)
    if len(records) != 1 or page.select_one(".closed-job"):
        return
    record = records[0]
    if not record.get("url") and not page.find("link", rel="canonical", href=url):
        return
    deadline = str(record.get("validThrough") or "")
    try:
        close = datetime.fromisoformat(deadline.replace("Z", "+00:00")).date() if deadline else None
    except ValueError:
        return
    if close and close < _today():
        return
    # Keep a long-running requisition only with a current employer deadline.
    row = parse_jobposting_ld(markup, url, 3650 if close else 60, source="ats_employer_site")
    names = [company]
    if company == "AIPilot Software, Inc." and urlsplit(url).netloc == "www.vita.ps":
        names.extend(("AiPilot LLC", "Vita | فيتا"))
    if (not row or not any(_same_company(row["company"], name) for name in names)
            or source_description(row).quality != "source"):
        return
    if row["date_posted"]:
        try:
            posted = datetime.fromisoformat(row["date_posted"].replace("Z", "+00:00")).date()
        except ValueError:
            return
        if posted > _today():
            return
    elif not deadline:
        return
    row["valid_through"] = deadline[:10]
    return row


def discover(sites, deadline, known):
    """Check exact employer URLs within a shared time allowance. No snippet scoring."""
    import requests
    import time
    from pipeline.core_ats import USER_AGENT
    from pipeline.core_match import posting_key
    from pipeline.core_websearch import search_paused, web_search
    from pipeline.local_registry import DISCOVERY, WATCH
    from pipeline.url_validation import is_specific_job_url_like

    jobs = []
    for company, host in sites:
        if time.monotonic() >= deadline or search_paused():
            break
        if not host or (DISCOVERY.get(company) != host and WATCH.get(company) != host):
            continue
        report = BoardHealth(host)
        accepted = []
        try:
            query = f"site:{host} (careers OR hiring OR vacancies OR jobs OR وظائف OR توظيف OR تدريب)"
            results = web_search(query, max_results=3, timelimit=None)
            if not results:
                report.counts["no_search_results"] += 1
            for result in results:
                if report.stop or time.monotonic() >= deadline:
                    break
                url = result.get("href", "")
                parts = urlsplit(url)
                if (parts.scheme != "https" or parts.netloc != host or parts.query or parts.fragment
                        or not is_specific_job_url_like(url) or posting_key(url) in known):
                    continue
                report.counts["discovered"] += 1
                response = requests.get(url, timeout=(2, 4), allow_redirects=False,
                                        headers={"User-Agent": USER_AGENT})
                if not report.accepted(response):
                    continue
                row = _indexed_role(response.text, url, company)
                if row:
                    known.add(posting_key(url))
                    accepted.append(row)
                else:
                    report.counts["unsupported"] += 1
        except (requests.RequestException, ValueError, TypeError, AttributeError, RecursionError, OverflowError):
            report.counts["failed"] += 1
        jobs.extend(report.finish(accepted))
    return jobs
