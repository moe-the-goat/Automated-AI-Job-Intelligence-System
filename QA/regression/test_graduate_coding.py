from pipeline.core_match import assess_match


def test_beginner_program_requires_matching_cohort_and_applied_coding():
    degree = "Bachelor's in Computer Science, expected graduation 2028\n"
    project = "Built a Python API using PostgreSQL."
    requirement = "We welcome beginners but require some coding experience."
    role = requirement + " You can use any programming language."

    def check(cv=degree + project, body=role, **changes):
        row = dict(title="Graduate Software Developer 2028", location="Ramallah",
                   job_url="https://example.org/job/123")
        verdict = dict(is_valid=True, suspicious=False, scam=False, tech_fit=80, experience_fit=85)
        verdict.update(changes)
        return assess_match(row, verdict, cv, body, "entry")

    result = check()
    assert result["is_valid"] and result["match_percentage"] == 82
    assert project in result["match_note"] and requirement in result["match_note"]
    for cv in (degree + "Skills: Python, PostgreSQL", project, degree + "Never " + project,
               degree.replace("2028", "2029") + project, degree + "Built a Python demo.",
               degree + "=== PUBLIC GITHUB PROJECTS ===\n" + project):
        assert not check(cv)["is_valid"]
    for body in (requirement, role.replace("welcome", "do not welcome"),
                 role + " You must know Java.", role.replace("any", "one specific"),
                 role[:-1] + " except Python."):
        assert not check(body=body)["is_valid"]
    for changes in (dict(is_valid=False), dict(tech_fit=54), dict(cv_evidence="Used Scala."),
                    dict(gap_evidence="some coding experience")):
        assert not check(**changes)["is_valid"]
