"""Independent Palestinian boards, fixed-origin requests and employer fallback."""
import json
from datetime import datetime, timedelta, timezone
from unittest.mock import Mock, patch

import pandas as pd

from pipeline import core_local_sources as local


TODAY = datetime.now(timezone.utc).date()
OPEN = TODAY + timedelta(days=3)
WENAK = "https://www.wenak.ps/job/53032.html"
JOBY = "https://joby.ps/jobs/9632-developer"
BODY = "Write automated tests and build software for the ministry digital services and financial reporting team."


def _response(html):
    return Mock(status_code=200, content=html.encode())


def _wenak(deadline=OPEN):
    return _response(f"""
        <link rel="canonical" href="{WENAK}">
        <div class="job-title-section"><h1>مبرمج</h1><p>Ministry - تكنولوجيا المعلومات</p></div>
        <div class="job-meta-item">Ramallah and Al-Bireh</div>
        <div class="job-meta-item">Full Time</div>
        <div class="job-deadline">Deadline: {deadline}</div>
        <div class="job-card"><div class="job-card-header">وصف الوظيفة</div>
          <div class="job-card-body">{BODY}</div></div>
        <div class="job-card"><div class="job-card-header">Quick Actions</div>
          <div class="job-card-body">Report Issue</div></div>
    """)


def _wenak_index():
    return _response(f"""<div class="job-row-v9">
        <a class="company-name" href="{WENAK}">Ministry</a>
        <div class="job-detail-item">{TODAY}</div></div>""")


def _joby(identifier=9632):
    record = {
        "@type": "JobPosting", "title": "Developer", "description": BODY,
        "identifier": {"value": identifier}, "datePosted": str(TODAY), "validThrough": str(OPEN),
        "jobLocation": {"address": {"addressCountry": "PS", "addressLocality": "Ramallah"}},
        "hiringOrganization": {"name": "Example"},
    }
    return _response(f'<script type="application/ld+json">{json.dumps(record)}</script>')


def test_wenak_verified_sections_only_and_closed_postings_skipped():
    from pipeline.core_palestine_boards import fetch_palestine_board_jobs
    with patch("requests.get", side_effect=[_wenak_index(), _wenak(), Mock(status_code=403)]):
        jobs = fetch_palestine_board_jobs(7)
    assert len(jobs) == 1 and jobs[0]["company"] == "Ministry"
    assert jobs[0]["job_url"] == WENAK and jobs[0]["source"] == "wenak_ps"
    assert "automated tests" in jobs[0]["description"] and "Report Issue" not in jobs[0]["description"]
    with patch("requests.get", side_effect=[_wenak_index(), _wenak(TODAY - timedelta(days=1)), Mock(status_code=403)]):
        assert not fetch_palestine_board_jobs(7)


def test_joby_requires_exact_listing_identity_and_does_not_follow_foreign_links():
    from pipeline.core_palestine_boards import fetch_palestine_board_jobs
    for identifier, expected in [(9632, [JOBY]), (9999, [])]:
        html = f'<a href="https://other.test/jobs/9999-developer">Bad</a><a href="{JOBY}">Good</a>'
        with patch("requests.get", side_effect=[
            Mock(status_code=429), _response(html), _joby(identifier)
        ]) as get:
            rows = fetch_palestine_board_jobs(7)
        assert get.call_args.args[0] == JOBY
        assert [row["job_url"] for row in rows] == expected


def test_nvidia_fallback_requires_verified_region_and_company_and_deduplicates():
    def query(**kwargs):
        if kwargs["search_term"] != "NVIDIA":
            return pd.DataFrame()
        return pd.DataFrame([
            dict(title="QA Engineer", company=company, job_url=url, location=region)
            for company, url, region in [
                ("NVIDIA", "u1", "Rawabi, West Bank"), ("NVIDIA", "u1", "Rawabi, West Bank"),
                ("NVIDIA", "u2", "Palestine, TX"), ("Other", "u3", "Rawabi, West Bank"),
            ]
        ])
    assert not local._regional_linkedin_jobs(query, 7)
    rows = local._regional_linkedin_jobs(query, 7, nvidia_fallback=True)
    assert [r["job_url"] for r in rows] == ["u1"]


def test_arabic_syndication_needs_matching_company_city_role_and_deadline():
    from pipeline.core_palestine_boards import fetch_palestine_board_jobs
    first = dict(company="وزارة الإتصالات", location="رام الله والبيرة", title="مبرمج",
                 source="wenak_ps", valid_through="2026-12-22")
    second = dict(first, company="وزارة الاتصالات", title="مبرمج/ة للعمل على بند الأجر اليومي",
                  source="joby_ps", location="رام الله, PS")
    other = dict(second, location="نابلس, PS")
    later = dict(second, valid_through="2026-12-31")
    with patch("pipeline.core_palestine_boards._board", side_effect=[[first], [second, other, later]]):
        assert fetch_palestine_board_jobs(7) == [first, other, later]
