import json
from unittest.mock import patch

from pipeline.international_careers import fetch_careers_jobs
from pipeline.core_match import classify_posting_location
from QA.regression.test_early_career_boards import response


def test_sponsorship_requires_matching_public_job_application_and_unrestricted_offer():
    path = "/companies/terrakotta/jobs/abc-new-grad"
    apply = ("https://account.ycombinator.com/authenticate?continue="
             "https%3A%2F%2Fwww.workatastartup.com%2Fapplication%3Fsignup_job_id%3D17")
    role = dict(id=17, companyName="Terrakotta", title="Software Engineer (New Grad)", url=path,
                location="Seattle, WA, US", type="Full-time", role="eng", visa="Will sponsor",
                minExperience="Any (new grads ok)", isIncomplete=False, applyUrl=apply)

    def fetch(extra="", **changes):
        def page(props):
            return f"""<div data-page='{json.dumps(dict(props=props))}'></div>"""
        ad = {"@type": "JobPosting", "title": role["title"], "url": "https://www.ycombinator.com" + path,
              "hiringOrganization": {"name": "Terrakotta"}, "datePosted": "2026-11-10",
              "description": "Ship features and build secure data services in Python. " * 10 + extra}
        index = page(dict(jobPostings=[role]))
        detail = page(dict(job=dict(role, **changes))) + f"""
            <h1>{role['title']}</h1><a href="{apply}">Apply to role</a>
            <script type="application/ld+json">{json.dumps(ad)}</script>"""
        with patch("requests.get", side_effect=[response(index), response(detail)]):
            return fetch_careers_jobs("yc-terrakotta", "Terrakotta")

    row, = fetch()
    assert classify_posting_location(row)[0] == "international" and not row["is_remote"]
    assert not fetch(id=18)
    assert not fetch(visa="US citizen/visa only")
    assert not fetch("We will only support TN visas or transfers.")
    assert not fetch("No visa sponsorship.")
    assert not fetch("Visa sponsorship only for existing employees.")
