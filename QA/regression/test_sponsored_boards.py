"""First-party public board discovery is separate from applicant qualification."""
from unittest.mock import patch

from pipeline import core_ats, core_search
from pipeline.core_match import classify_posting_location

BASE = "Build production APIs in Python, maintain tests and ship incremental improvements with your team."


def role(token, num, **overrides):
    job = dict(title="Graduate Applied AI Engineer", jobUrl=f"https://jobs.ashbyhq.com/{token}/{num}",
               location="Berlin", employmentType="FullTime", isListed=True,
               publishedAt="2026-10-01T00:00:00Z", descriptionPlain=BASE)
    return {**job, **overrides}


def test_sponsored_openings_preserve_requirements_and_avoid_assuming_remote():
    def board(token, company):
        if token == "stratos":
            raise ValueError("unavailable")
        if token != "Resonance":
            return []
        body = BASE + " We can sponsor visas for eligible candidates."
        job = role(token, 1, descriptionPlain=body)
        return core_ats.parse_ashby_payload({"jobs": [
            job, job, dict(job, jobUrl="https://jobs.ashbyhq.com/another/2"),
            dict(job, jobUrl="https://jobs.ashbyhq.com/Resonance/3", isListed=False),
            role(token, 4), role(token, 5, descriptionPlain="Visa sponsorship"),
        ]}, company)

    with patch("pipeline.international_careers.fetch_careers_jobs", return_value=[]), \
            patch.object(core_ats, "fetch_greenhouse_jobs", return_value=[]), \
            patch.object(core_ats, "fetch_lever_jobs", return_value=[]), \
            patch.object(core_ats, "fetch_ashby_jobs", side_effect=board):
        rows = core_search.fetch_international_employer_jobs().to_dict("records")
    assert len(rows) == 1
    job = rows[0]
    assert job["date_posted"] == "2026-10-01T00:00:00Z" and job["location"] == "Berlin"
    assert job["source"] == "ats_resonance" and not job.get("is_remote")
    assert classify_posting_location(job)[0] == "international"


def test_global_board_requires_remote_mode_and_no_narrower_locations():
    job = role("railway", 1, location="Global", isRemote=True, workplaceType="Remote")
    jobs = [job, dict(job, workplaceType="Hybrid", jobUrl="https://jobs.ashbyhq.com/railway/2"),
            dict(job, secondaryLocations=["US"], jobUrl="https://jobs.ashbyhq.com/railway/3"),
            role("railway", 4, location="Remote", isRemote=True)]
    rows = core_search._international_openings("railway", core_ats.parse_ashby_payload({"jobs": jobs}, "Railway"))
    assert len(rows) == 1 and rows[0]["hiring_scope"] == "Worldwide"


def test_large_board_has_bounded_contribution_and_graduate_coverage():
    jobs = [role("railway", n, location="Global", isRemote=True, title="Senior Software Engineer")
            for n in range(20)] + [role("railway", 20, location="Global", isRemote=True)]
    rows = core_search._international_openings("railway", core_ats.parse_ashby_payload({"jobs": jobs}, "Railway"))
    assert len(rows) == 12 and rows[0]["title"] == "Graduate Applied AI Engineer"
