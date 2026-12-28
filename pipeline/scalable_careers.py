"""Bounded first-party SmartRecruiters adapter for Scalable Capital."""
from datetime import datetime, timedelta, timezone
import re

import requests

from pipeline.core_ats import HTTP_TIMEOUT, USER_AGENT, advertised_job_type
from pipeline.core_match import EARLY_CAREER, text
from pipeline.core_posting import clean_description, source_description
from pipeline.region_weighting import matches_career_path


def _read(url):
    response = requests.get(url, timeout=HTTP_TIMEOUT, allow_redirects=False,
                            headers={"User-Agent": USER_AGENT})
    response.raise_for_status()
    if response.status_code != 200:
        raise ValueError("Unexpected recruitment response")
    data = response.json()
    if not isinstance(data, dict):
        raise ValueError("Unexpected posting format")
    return data


def _listed(item):
    if not isinstance(item, dict) or not isinstance(item.get("company"), dict):
        return False
    try:
        date = datetime.fromisoformat(text(item.get("releasedDate")).replace("Z", "+00:00"))
    except ValueError:
        return False
    now = datetime.now(timezone.utc)
    return (item["company"].get("identifier") == "ScalableGmbH"
            and date.tzinfo and now - timedelta(days=30) <= date <= now
            and isinstance(item.get("id"), str) and re.fullmatch(r"[0-9]{15}", item["id"])
            and matches_career_path(text(item.get("name")))
            and not re.search(r"\b(?:manager|director|recruiter)\b", text(item["name"]), re.I))


def _role(card, detail, company):
    url = text(detail.get("postingUrl"))
    if (detail.get("active") is not True or detail.get("visibility") != "PUBLIC"
            or not _listed(detail) or any(card.get(k) != detail.get(k)
                                         for k in ("id", "name", "releasedDate"))
            or not re.fullmatch(r"https://jobs\.smartrecruiters\.com/ScalableGmbH/"
                                + card["id"] + r"(?:-[\w-]+)?", url)):
        return
    location = detail.get("location")
    if not isinstance(location, dict) or not text(location.get("fullLocation")):
        return
    ad = detail.get("jobAd")
    sections = ad.get("sections") if isinstance(ad, dict) else None
    if not isinstance(sections, dict):
        return
    parts = []
    for key in ("jobDescription", "qualifications", "additionalInformation"):
        section = sections.get(key)
        body = clean_description(section.get("text")) if isinstance(section, dict) else ""
        if not body and key != "additionalInformation":
            return
        parts.append(body)
    kind = detail.get("typeOfEmployment")
    row = dict(company=company, title=text(card["name"]), job_url=url,
               date_posted=detail["releasedDate"], location=text(location["fullLocation"]),
               is_remote=location.get("remote") is True and not location.get("hybrid"),
               description="\n".join(parts), description_completeness="full",
               job_type=advertised_job_type(kind.get("label") if isinstance(kind, dict) else None))
    if source_description(row).quality == "source":
        return row


def openings(index, company):
    cards = _read(index).get("content")
    if not isinstance(cards, list):
        raise ValueError("Missing SmartRecruiters index")
    unique = {card["id"]: card for card in cards[:100] if _listed(card)}
    targets = sorted(unique.values(), key=lambda card: card["releasedDate"], reverse=True)
    targets.sort(key=lambda card: not EARLY_CAREER.search(card["name"]))
    rows = []
    for card in targets[:3]:
        # Never follow a ref or application link supplied in a result.
        try:
            detail = _read(index.split("?")[0] + "/" + card["id"])
        except requests.HTTPError as exc:
            if exc.response is not None and exc.response.status_code in (404, 410):
                continue
            raise
        role = _role(card, detail, company)
        if role:
            rows.append(role)
    return rows
