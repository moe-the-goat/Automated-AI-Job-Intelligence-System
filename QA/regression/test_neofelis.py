"""A remote internship still needs explicit hiring scope and a current application."""
import json
from datetime import datetime, timezone
from unittest.mock import patch

from pipeline import international_careers as careers, employer_inventory
from pipeline.core_match import classify_posting_location
from QA.regression.test_early_career_boards import response


def test_generic_engineering_internship_needs_an_ai_evaluation_duty():
    from pipeline.core_shortlist import candidate_path_matches
    title = "Software Engineering Intern"
    role = "Build tools that run tests against AI systems and record results."
    assert candidate_path_matches(title, role, ["ai_ml"]) == ("ai_ml",)
    for unrelated in ("We build tools that run tests against AI systems.",
                      "Build tools with AI systems.", "Test the checkout flow using AI tools."):
        assert not candidate_path_matches(title, unrelated, ["ai_ml"])
    assert not candidate_path_matches("Account Executive", role, ["ai_ml"])


def test_internship_preserves_the_country_list_and_rejects_stale_or_unrelated_roles():
    company, base = careers.CAREERS["neofelis"]
    spec = (careers.fetch_careers_jobs, "neofelis", company)
    title = "Software Engineering Intern"
    path = "/careers/int-03"
    url = base + "/int-03"
    board = (f'<link rel="canonical" href="{base}"><main><a href="{path}">{title}</a>'
             f'<a href="https://other.example{path}">{title}</a></main>')
    role = dict(url=url, title=title, identifier={"value": "INT-03"}, hiringOrganization={"name": company},
                employmentType=["INTERN", "PART_TIME"], jobLocationType="TELECOMMUTE",
                validThrough="2099-02-23", **{"@type": "JobPosting"},
                applicantLocationRequirements=[{"@type": "Country", "name": "Palestine, State of"},
                                               {"@type": "Country", "name": "Jordan"}],
                description="You will build APIs using Python and TypeScript. You bring software projects. How to apply.")
    detail = (f'<link rel="canonical" href="{url}"><main><h1>{title}</h1>Remote, worldwide'
              '<a href="mailto:careers@neofelislabs.co.uk?subject=INT-03%20Software%20Engineering%20Intern">Apply</a>'
              f'<script type="application/ld+json">{json.dumps(role)}</script></main>')
    for html, status in [(detail, "ok"), (detail.replace("2099", "2001"), "filtered"),
                         (detail.replace("Palestine, State of", "Canada"), "filtered"),
                         (detail.replace("TELECOMMUTE", "ONSITE"), "filtered"),
                         (detail.replace("You will", "Applications closed. You will"), "filtered"),
                         (detail.replace("subject=INT-03", "subject=INT-04"), "unsupported")]:
        with patch("requests.get", side_effect=[response(board), response(html)]) as get:
            record = employer_inventory.observe(spec, {}, "fixture", datetime.now(timezone.utc))
        assert [call.args[0] for call in get.call_args_list] == [base, url]
        assert record["p_status"] == status
        if status == "ok":
            row, = record["p_rows"]
            assert row["hiring_scope"] == "Palestine, Jordan" and row["job_type"] == "internship"
            assert classify_posting_location(row)[0] == "eligible"
        else:
            assert not record["p_rows"]
