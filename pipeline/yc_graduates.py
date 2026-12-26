"""Verified new-graduate roles from individual YC employer boards."""
import json
import re
from datetime import datetime, timezone
from urllib.parse import parse_qs, urljoin, urlsplit

from bs4 import BeautifulSoup

from pipeline.core_match import EARLY_CAREER, _NO_SPONSOR
from pipeline.core_posting import job_postings, posting_expired, source_description


def _props(page):
    node = page.select_one("[data-page]")
    if not node:
        raise ValueError("Missing public job data")
    return json.loads(node["data-page"])["props"]


def _application(page, job):
    link = job.get("applyUrl", "")
    if not link.startswith("https://account.ycombinator.com/authenticate?"):
        return False
    target = parse_qs(urlsplit(link).query).get("continue")
    return (target == [f"https://www.workatastartup.com/application?signup_job_id={job['id']}"]
            and page.find("a", href=link))


def _posting(index, listed, read, global_remote):
    url = urljoin(index, listed["url"])
    page = read(url)
    job = _props(page).get("job") or {}
    keys = ("id", "url", "companyName", "title", "visa", "location", "minExperience", "type", "role")
    if (any(job.get(key) != listed.get(key) for key in keys) or job.get("isIncomplete") is not False
            or not page.h1 or page.h1.get_text(strip=True) != job["title"].strip() or not _application(page, job)):
        return
    ads = [ad for ad in job_postings(page) if ad.get("url") == url]
    if len(ads) != 1:
        return
    ad = ads[0]
    if (ad.get("title") != job["title"] or ad.get("hiringOrganization", {}).get("name") != job["companyName"]
            or posting_expired(ad.get("validThrough"), datetime.now(timezone.utc))):
        return
    body = BeautifulSoup(ad.get("description") or "", "html.parser").get_text("\n", strip=True)
    country = ad.get("applicantLocationRequirements")
    if global_remote:
        if (ad.get("jobLocationType") != "TELECOMMUTE"
                or "Applicants from all geographies and backgrounds are welcome." not in body
                or re.search(r"\b(?:must reside|must be (?:based|located)|residents only|only hire|limited to)\b",
                             body, re.I)):
            return
        if country and not (isinstance(country, dict) and country.get("@type") == "Country"
                            and re.fullmatch("[A-Z]{2}", country.get("name") or "")):
            return
    elif country:
        return
    if (_NO_SPONSOR.search(body) or re.search(
            r"only support (?:TN|transfers)|transfers only|will not sponsor|visa transfers?|"
            r"(?:sponsor|sponsorship|visas?) (?:is )?only|only (?:sponsor|transfer)|"
            r"applications (?:are )?closed|no longer accepting", body, re.I)):
        return
    row = dict(company=job["companyName"], title=job["title"], job_url=url,
               location=job["location"], is_remote=global_remote, job_type="fulltime", job_type_is_inferred=False,
               description=body, description_completeness="full", date_posted=ad.get("datePosted") or "")
    if source_description(row).quality == "source":
        if global_remote:
            row["hiring_scope"] = f"YC applicant country: {country['name']}" if country else "Worldwide"
        else:
            row["description"] = "Visa: Will sponsor\nExperience: Any (new grads ok)\n" + body
        return row


def graduate_jobs(index, company, read, *, global_remote=False):
    def route_matches(r):
        if global_remote:
            return (r.get("location") == "Remote" and "Remote (Global)" in r.get("title", "")
                    and r.get("visa") == "US citizenship/visa not required")
        return r.get("visa") == "Will sponsor" and r.get("location") and "remote" not in r["location"].lower()

    path = re.escape(urlsplit(index).path)
    targets = [r for r in _props(read(index))["jobPostings"]
               if r.get("companyName") == company and r.get("role") == "eng"
               and not re.search(r"\b(?:founding|senior|staff|principal|lead|PhD)\b", r.get("title", ""), re.I)
               and r.get("type") == "Full-time" and route_matches(r)
               and r.get("minExperience") == "Any (new grads ok)" and not r.get("isIncomplete")
               and re.fullmatch(path + r"/[a-zA-Z0-9_-]+", r.get("url", ""))]
    targets.sort(key=lambda r: not EARLY_CAREER.search(r["title"]))
    return [job for r in targets[:4] if (job := _posting(index, r, read, global_remote))]
