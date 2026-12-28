"""Public posting shapes observed in the December source replay, with synthetic data."""
from datetime import datetime, timezone
from unittest.mock import patch

from bs4 import BeautifulSoup

from pipeline import core_search, dooz
from pipeline.core_match import classify_posting_location, experience_gap
from pipeline.core_shortlist import candidate_path_matches
from pipeline.core_telegram import _extract_apply_link, _applications_closed
from pipeline.palestine_employers import _krioza_posted


def test_local_notices_require_identifiable_companies():
    assert dooz._employer("About ABC:\nABC Software is a technology company based in X.") == "ABC Software"
    assert not dooz._employer("About ABC:\nOther Software is a technology company based in X.")
    assert dooz._TECH.search("مطلوب موظفة دعم فني وصيانة")
    assert dooz._employer("للانضمام إلى فريقنا في شركة الاختبار. تفاصيل") == "شركة الاختبار"
    assert _extract_apply_link('<a href="https://example.org/a?one=1&amp;two=2">') == "https://example.org/a?one=1&two=2"


def test_local_application_deadline_is_inclusive_and_distinct_from_opening():
    text = "يبدأ تقديم الطلبات اليوم 03/12/2026 وينتهي يوم الاحد 20/12/2026 الساعة الثانية عشرة"
    now = datetime(2026, 12, 20, 21, 59, tzinfo=timezone.utc)
    assert not _applications_closed(text, now)
    assert _applications_closed(text, now.replace(hour=22))
    assert not _applications_closed(text.replace("وينتهي", "ويبدأ"), now.replace(hour=22))
    assert not _applications_closed("آخر موعد للتقديم: 31/11/2026", now)


def test_job_date_uses_only_same_employer_and_requisition():
    markup = ('<script type="application/ld+json">bad data</script>'
              '<script type="application/ld+json">{"@graph":[{"@type":"JobPosting",'
              '"@id":"https://krioza.com/jobs/role-2/#jobposting",'
              '"datePosted":"2026-12-13T22:02:32+00:00"}]}</script>')
    page = BeautifulSoup(markup, "html.parser")
    assert _krioza_posted(page, "role-2") == "2026-12-13T22:02:32+00:00"
    assert not _krioza_posted(page, "role-3")
    assert not _krioza_posted(BeautifulSoup(markup.replace("krioza.com", "example.com"), "html.parser"), "role-2")


def test_temporary_remote_days_and_experience_floors():
    for phrase in ("20 days of remote working a year", "20 business days remote working"):
        body = phrase + ": Work from anywhere in the world, or cover mandatory office days."
        assert classify_posting_location(dict(location="Warsaw"), body, "Palestine")[0] != "eligible"
    for body in ("4+ years shipping production software, building scalable APIs.", "الخبرة: ٥ سنوات"):
        assert experience_gap(body, "entry")
        assert not experience_gap(body, "senior")
    assert not experience_gap("الخبرة: 5 سنوات مفضلة", "entry")
    assert not experience_gap("Optional: 4 years shipping production software", "entry")


def test_remote_student_invitation_and_hardware_duties_are_independent():
    title = "Robotics and Software Engineering Intern"
    row = dict(title=title, location="Remote", is_remote=True)
    body = ("Test robotics software and hardware using Arduino.\n"
            "University students and graduates from all countries can apply.")
    assert candidate_path_matches(title, body, ["embedded", "ai_ml"]) == ("embedded",)
    assert not candidate_path_matches(title, "We make robotics products.", ["embedded"])
    for home in ("Palestine", "Germany", "India"):
        assert classify_posting_location(row, body, home)[0] == "eligible"
        assert classify_posting_location(dict(row, hiring_scope="Canada"), body, home)[0] != "eligible"
        assert classify_posting_location(row, body + "\nUS only.", home)[0] != "eligible"
        assert classify_posting_location(row, body.replace("can apply", "use our software"), home)[0] != "eligible"


def test_separate_global_field_requires_matching_role_and_remote_title():
    row = dict(title="Junior ML Engineer, Remote- Contract", location="Remote")
    body = "Role Title: Junior ML Engineer\nLocation: Global, fully remote\nJob Type: Contract"
    assert classify_posting_location(row, body, "Palestine")[0] == "eligible"
    for invalid in (body.replace("Junior", "Senior"), body.replace("\n", " "), body + "\nCanada only."):
        assert classify_posting_location(row, invalid, "Palestine")[0] != "eligible"


def test_jobicy_industry_does_not_hide_security_engineers():
    with patch.object(core_search.requests, "get") as get:
        get.return_value.json.return_value = {"jobs": [
            {"jobIndustry": ["Retail"], "jobTitle": "Security Engineer", "jobGeo": "Canada"},
            {"jobIndustry": ["Retail"], "jobTitle": "Cashier"},
        ]}
        row, = core_search.fetch_jobicy_jobs().to_dict("records")
        assert row["title"] == "Security Engineer" and row["hiring_scope"] == "Canada"


def test_exa_research_sponsorship_preserves_relocation_and_experience_checks():
    role = dict(title="Research Engineer, Generalist", location="San Francisco, California",
                company="Exa", job_url="https://jobs.ashbyhq.com/exa/11111111-2222-3333-4444-555555555555",
                description_completeness="full", date_posted="2026-12-06T00:00:00Z",
                description="Develop search and retrieval models and build machine learning systems. "
                            "We're happy to sponsor international candidates (e.g., STEM OPT, OPT, H1B, O1, TN).")
    row, = core_search.board_openings("exa", [role])
    assert classify_posting_location(row, row["description"], "Palestine")[0] == "international"
    assert classify_posting_location(row, row["description"] + " No visa sponsorship.", "Palestine")[0] != "international"
