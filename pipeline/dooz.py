"""Public Palestinian employment notices. Only current, identified ads are eligible."""
from datetime import datetime, timedelta
import re
import time
from zoneinfo import ZoneInfo

from bs4 import BeautifulSoup
import requests

from pipeline.board_health import BoardHealth
from pipeline.core_posting import source_description

INDEX = "https://www.dooz.ps/cat/19"
_TECH = re.compile(
    r"مبرمج|برمجيات|مطور|التقني|تكنولوجيا المعلومات|نظم المعلومات|تحليل البيانات|محلل (?:بيانات|إحصائي)|"
    r"شبكات|مصمم.*(?:جرافيك|واجهات)|الأمن السيبراني|الدعم الفني|دعم فني|ذكاء اصطناعي|software|developer|data analyst", re.I)


def _field(node):
    return " ".join(node.stripped_strings) if node else ""


def _employer(body):
    named = re.search(r"^About ([A-Z][\w&-]{1,40}):\s*\n(\1 [\w’' .&-]{2,55}) is a technology company\b",
                      body, re.M)
    if named:
        return named[2]
    announced = re.search(r"تعلن (.{3,85}?) عن (?:توفر|حاجتها|رغبتها|فتح باب|شاغر)", body)
    if announced:
        return announced[1].strip()
    for pattern in (r"(?:الجهة المعلنة|اسم الشركة|اسم المؤسسة):\s*(.{3,80})$",
                    r"للانضمام إلى فريقنا في (شركة [^.\n،]{3,60})\.",
                    r"^About ([A-Z][\w’' .&-]{2,65})$",
                    r"^([A-Z][\w’' .&-]{2,65}) (?:takes action for|is seeking|is hiring) "):
        match = re.search(pattern, body, re.M)
        if match and match[1].lower() not in {"the role", "the job", "us", "the company", "you"}:
            return match[1].strip()
    return ""


def parse_ad(page, url, title, today, days):
    story = page.select_one(".body-story")
    if not story or not page.find("link", rel="canonical", href=url) or _field(story.h1) != title:
        return
    deadline = re.search(r"\b\d{2}\.\d{2}\.\d{4}\b", _field(story.h4))
    content = story.find("div", recursive=False)
    if not deadline or not content or "آخر موعد" not in _field(story.h4):
        return
    try:
        closing = datetime.strptime(deadline[0], "%d.%m.%Y").date()
        posted = datetime.strptime(_field(story.small).split(" || ")[0], "%Y-%m-%d").date()
    except ValueError:
        return
    if not today - timedelta(days=days) <= posted <= today <= closing:
        return
    body = "\n".join(content.stripped_strings)
    company = _employer(body)
    city = re.search(r"^(?:المكان|مكان العمل):[ \t]*(.{2,65})$", body, re.M)
    if not company or not city or "متطلبات الوظيفة" not in body:
        return
    # Preserve the notice as the application route. Do not send phone
    # numbers or applicant instructions through ranking.
    body = re.split(r"(?:آلية التقديم|طريقة التقديم|كيفية التقديم|How to Apply|للاستفسار)", body, 1, re.I)[0]
    body = re.sub(r"\S+@\S+|https?://\S+|(?<!\d)(?:\+?\d[ -]?){9,14}(?!\d)", "", body)
    row = dict(source="dooz_ps", title=title.removeprefix("مطلوب ").strip(), company=company,
               job_url=url, location=city[1].strip(), description=body, description_completeness="full",
               date_posted=posted.isoformat(), valid_through=closing.isoformat(), job_type="")
    if source_description(row).quality == "source":
        return row


def fetch_dooz(days, health=None):
    today = datetime.now(ZoneInfo("Asia/Jerusalem")).date()
    deadline = time.monotonic() + 18
    report = BoardHealth("dooz", health)
    jobs, seen = [], set()

    def read(url):
        try:
            response = requests.get(url, timeout=(2, 4), allow_redirects=False)
            if report.accepted(response):
                return BeautifulSoup(response.content, "html.parser", from_encoding="utf-8")
        except requests.RequestException:
            report.counts["failed"] += 1

    url = INDEX
    for number in range(1, 5):
        if report.stop or time.monotonic() >= deadline:
            break
        index = read(url)
        if not index:
            break
        cards = index.select(".main-title2 a[href]")
        if not cards:
            report.counts["unsupported"] += 1
            break
        for anchor in cards:
            link, title = anchor["href"], _field(anchor)
            if report.stop or time.monotonic() >= deadline or len(seen) >= 6:
                return report.finish(jobs)
            if (link in seen or not re.fullmatch(r"https://www\.dooz\.ps/p/\d+", link)
                    or not _TECH.search(title)):
                continue
            seen.add(link)
            page = read(link)
            if page:
                row = parse_ad(page, link, title, today, days)
                if row:
                    jobs.append(row)
                else:
                    report.counts["unverified_or_expired"] += 1
        url = f"{INDEX}/{number + 1}"
        if not index.find("a", href=url):
            break
    return report.finish(jobs)
