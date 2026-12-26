"""No external calls or personal records required."""
from pipeline.core_match import assess_match

CV = "Built ingestion services with Python, PostgreSQL and Docker."
BODY = "Develop APIs using Python and PostgreSQL."
ROW = dict(title="Backend Engineer", location="Ramallah", job_url="https://example.org/jobs/1")


def score(cv=CV, body=BODY, row=ROW, **extras):
    result = dict(is_valid=True, tech_fit=80, experience_fit=85, suspicious=False, scam=False)
    result.update(extras)
    return assess_match(row, result, cv, body, "entry")


def test_recover_from_both_sources_without_trusting_model_wording():
    for extras in ({}, dict(role_evidence="Python and PostgreSQL", cv_evidence="Python + Postgres")):
        r = score(**extras)
        assert r["is_valid"] and r["has_cv_evidence"]
        assert CV in r["match_note"] and BODY in r["match_note"]
        assert r["match_percentage"] == 82


def test_partial_overlap_cannot_confirm_an_explicit_proficiency_list():
    cv = "Built Python and SQL tooling."
    role = "Build Python and SQL services.\n - Write strong Python, PySpark and SQL"
    for suffix in ("", "\nNever used PySpark.", "\n=== PUBLIC GITHUB PROJECTS ===\nUsed PySpark."):
        result = score(cv + suffix, role)
        assert not result["is_valid"] and "PySpark" in result["gap_note"]
    assert score(cv + "\nUsed PySpark for batch processing.", role)["is_valid"]
    assert score(cv, role.replace(" - Write", "Nice to have\n - Write"))["is_valid"]
    assert score(cv, role.replace("and SQL", "or SQL", 1).replace("PySpark and", "PySpark or"),
                 cv_evidence=cv, role_evidence="Build Python or SQL services.")["is_valid"]


def test_recovery_is_not_permission_to_invent_experience():
    for cv in ("Built services with Python.", "No experience with Python and PostgreSQL.",
               "Planning to learn Python and PostgreSQL.", "Python and PostgreSQL are desired.",
               "Skills: Python and PostgreSQL", "Python and PostgreSQL developer wanted"):
        assert not score(cv)["has_cv_evidence"], cv
    assert not score(cv_evidence="I shipped Kubernetes and Rust")["is_valid"]
    assert not score(body="Our customers use Python and PostgreSQL.")["is_valid"]
    assert not score(row=dict(ROW, description_quality="partial"))["is_valid"]
    assert not score(row=dict(ROW, location="Remote"))["is_valid"]
    assert not score(body=BODY+" Minimum 3 years of experience required.")["is_valid"]
    assert not score(is_valid=False)["is_valid"]


def test_generic_or_negative_literal_quotes_do_not_prove_fit():
    for cv, role in (("Collaborated across multiple teams", "Collaborate across multiple teams"),
                     ("Never used Python", "Build with Python"),
                     ("No Java experience", "Java experience required")):
        assert not score(cv, role, role_evidence=role, cv_evidence=cv)["has_cv_evidence"]


def test_optional_and_required_experience_after_graduation():
    from pipeline.core_match import experience_gap
    req = "Has at least 1 year of post-graduate working experience"
    assert experience_gap(req, "entry")
    assert not experience_gap(req + " preferred", "entry")
    assert not experience_gap("Up to 1 year of post-graduate experience", "entry")
    assert not score(body=BODY + " " + req)["is_valid"]


def test_graduate_replay_requires_real_evidence_and_preserves_uncertainty():
    cv = "Built an automation tool using Python.\nSkills: Linux and Java"
    role = ("We work from firmware up to applications.\n"
            "Deliver code in one of Python, Java or Rust.\nExperience with Linux.")
    confirmed = score(cv, role, tech_fit=60, experience_fit=70, gap_evidence="work from firmware")
    assert confirmed["is_valid"] and confirmed["match_percentage"] == 64
    assert not score(cv, role, row=dict(ROW, location="Remote, EMEA"))["is_valid"]
    assert not score(cv, role, row=dict(ROW, location="Remote, EMEA"),
                     experience_fit=30)["is_valid"]
    assert not score(cv, role + " You must live in Canada.", row=dict(ROW, location="Remote, EMEA"))["review_lead"]


def test_attribute_skills_to_the_candidate_and_check_both_sides_of_quotes():
    for extra in ("Our client requires PostgreSQL.", "Seeking PostgreSQL training."):
        assert not score("Built a Python app. " + extra)["is_valid"]
    assert not score("Built Power BI dashboards with PowerBI.", "Build Power BI and PowerBI reports.")["is_valid"]
    assert not score("Python and PostgreSQL were never used.", cv_evidence="Python and PostgreSQL",
                     role_evidence=BODY)["is_valid"]
    assert not score("Used Git.", "Use Git.", cv_evidence="Used Git", role_evidence="Use Git")["is_valid"]
    assert not score(body="Our customers use Python and PostgreSQL.",
                     cv_evidence=CV, role_evidence="Python and PostgreSQL")["is_valid"]


def test_active_work_and_optional_experience_are_not_false_blockers():
    gap = "Experience in Go is optional"
    assert score("I build Python and PostgreSQL applications.", BODY + " " + gap + ".", gap_evidence=gap)["is_valid"]
    assert not score(body=BODY + " You must know Rust.", gap_evidence="You must know Rust")["is_valid"]


def test_mixed_requirements_and_separate_skills_header():
    gap = "Rust is required and Go is optional"
    assert not score(body=BODY + " " + gap, gap_evidence=gap)["is_valid"]
    cv = "Built APIs with Python"
    role = "Develop APIs with Python"
    assert score("Skills: Excel\n" + cv, role, cv_evidence=cv, role_evidence=role)["is_valid"]


def test_flattened_skills_can_support_a_separate_work_bullet():
    work = "Built a Python importer."
    cv = "Experience ◦ " + work + " ◦ Documented the release. Technical Skills Languages Python, Java, SQL Backend Docker, Linux Education BSc"
    for requirement in ("Basic SQL", "Familiarity with Linux"):
        result = score(cv, "Basic Python\n" + requirement)
        assert result["is_valid"] and result["match_percentage"] == 82
        assert work in result["match_note"] and "Technical Skills" not in result["match_note"]


def test_flattened_sections_do_not_invent_work_or_hide_contradictions():
    role = "Basic Python\nBasic SQL"
    work = "Experience ◦ Built a Python importer. "
    section = "Technical Skills Languages Python, SQL"
    for cv in (section, "Experience ◦ Never built a Python importer. " + section,
               work + "No " + section, work + "Technical Skills Languages Python, Java Education SQL",
               work + "Technical Skills Languages Python, Java No Tools SQL",
               work + "Technical Skills Languages Python, Java Backend SQL not used",
               work + "Technical Skills Languages Python, Java ◦ Learning SQL",
               work + "Technical Skills Languages Python, Java === PUBLIC GITHUB PROJECTS === SQL"):
        assert not score(cv, role)["is_valid"]
    for override in (dict(tech_fit=54), dict(experience_fit=54), dict(is_valid=False),
                     dict(cv_evidence="Built a Rust application.")):
        assert not score(work + section, role, **override)["is_valid"]
