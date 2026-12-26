"""Junior requirements should survive natural language without inventing skills."""

from pipeline.core_match import assess_match
from pipeline.cv_evidence import direct_support, recover


CV = "Built an order dashboard with JavaScript and React."
ROLE = "You are comfortable with JavaScript and the basics of React, and you can use Git without fear."


def test_positive_fluency_preserves_literal_evidence():
    assert recover(CV, ROLE, "", ROLE) == (CV, ROLE)
    assert direct_support(CV, ROLE, CV, ROLE)
    result = assess_match(
        dict(location="Ramallah", job_url="https://example.org/jobs/123"),
        dict(is_valid=True, tech_fit=80, experience_fit=85, suspicious=False, scam=False),
        CV, ROLE, "entry",
    )
    assert result["match_percentage"] == 82
    assert result["is_valid"] and result["evidence_source"] == "verified source text"


def test_explicit_work_stack_can_supply_two_skills_but_alternatives_cannot():
    cv = "Implemented a search API in Python and TypeScript."
    role = "You will work in TypeScript and Python alongside another engineer."
    assert recover(cv, role, "", "") == (cv, role)
    assert recover(cv, role.replace(" and ", " or "), "", "") == ("", "")
    assert recover(cv, "Our clients are comfortable with TypeScript and Python.", "", "") == ("", "")


def test_negations_and_unsupported_claims_still_block_recovery():
    for bad in ("You are not comfortable with JavaScript and React.",
                "You can use JavaScript without React.",
                "You aren't comfortable with React and JavaScript.",
                "You can use Git without fear but don't need JavaScript or React."):
        assert recover(CV, bad, "", "") == ("", "")
    for cv in ("Built a dashboard with JavaScript and Git.", "Never built JavaScript and React apps.",
               "Skills: JavaScript and React", "Built a dashboard without React and JavaScript."):
        assert recover(cv, ROLE, "", "") == ("", "")
    assert recover(CV, ROLE, "Built Python projects.", "") == ("", "")


def test_basic_skill_lines_need_independent_non_optional_requirements():
    cv = "Built an importer using Python and SQL."
    role = "Basic Python\nBasic SQL and databases"
    quote, duty = recover(cv, role, "", "")
    assert quote == cv and duty in role.splitlines()
    for bad in ("Basic Python or SQL", "Basic Python\nBasic SQL is optional",
                "Basic Python\nPreferred qualifications\nBasic SQL",
                "Basic Python\nBasic SQL not required", "Basic Python\nBasic Git"):
        assert recover(cv, bad, "", "") == ("", "")
