"""Source-only recovery across flattened postings and structured resumes."""
from pipeline.cv_evidence import recover


def test_specialist_evidence_requires_literal_shared_skills():
    from pipeline.cv_evidence import direct_support, skills
    for term in ("FPGA circuits","Excel spreadsheets","Unity games","Unreal Engine projects",
                 "Godot games","VHDL modules","RTOS systems","SIEM dashboards","SolidWorks models"):
        cv, role = f"Built and tested {term}", f"Build and maintain {term}"
        assert direct_support(cv,role,cv,role),term
        assert not direct_support(cv,role,"Never "+cv,role)
        assert not direct_support(cv,role,cv,"Planning to "+role)
    for phrase in ("I excel at teamwork", "Excel in a fast environment", "Worked in unity",
                   "Promoted team unity", "Unreal results", "Maintained engine parts"):
        assert not skills(phrase),phrase

BODY = "Build Python and PostgreSQL services."
PROJECT = "Projects\nInventory tracker\nPython, PostgreSQL\n• Built the import service."
INTERN = "Internship\nBuilt a Python importer.\nTechnical Skills\nProgramming Python, Java\nEngineering Docker, Linux"


def test_project_stack_needs_contiguous_work():
    cv, role = recover(PROJECT, BODY, "", "")
    assert cv == "Python, PostgreSQL • Built the import service."
    assert role == BODY
    for work in ("Never built it.", "Our team built it.", "Planned an import service.",
                 "Built nothing with these tools; never used them."):
        assert recover(PROJECT.replace("Built the import service.", work), BODY, "", "") == ("", "")
    assert recover("Python, PostgreSQL\n\n• Built an importer.", BODY, "", "") == ("", "")
    assert recover(PROJECT, BODY, "Used Rust instead", "") == ("", "")


def test_internship_and_independent_requirements_in_flattened_text():
    role = ("What we are looking for in you Deliver software in one of Python or Java "
            "Experience with Ubuntu or another Linux distribution "
            "Excellent English Additional skills that would be nice to have Experience with Go")
    cv, quote = recover(INTERN, role, "", "")
    assert cv == "Built a Python importer." and "Python" in quote and quote in role
    assert recover(INTERN, "Deliver code in Python or Java.", "", "") == ("", "")
    assert recover(INTERN, "Deliver code in Python or Java. Experience with Python.", "", "") == ("", "")
    assert recover(INTERN, "Use Python. Preferred qualifications: Experience with Linux.", "", "") == ("", "")
    assert recover(INTERN, "Use Python. Experience with Linux (Ubuntu preferred).", "", "")[0] == cv
    assert recover(INTERN, "Use Python. Preferred qualifications: Go. Required skills: Experience with Linux.", "", "")[0] == cv
    assert recover(INTERN.replace("Built", "Never built"), role, "", "") == ("", "")

def test_internship_and_project_work_can_support_a_sponsored_role():
    from pipeline.core_match import assess_match
    cv = "Internship\nBuilt automation in Python.\nProjects\nPython, FastAPI, Docker\n• Answers questions with citations."
    body = ("Build APIs using FastAPI or Django. Strong Python fundamentals. "
            "1–2 years of practical Python experience; recent graduates with relevant projects are welcome. "
            "Visa sponsorship is available for overseas hires.")
    row = dict(location="Tokyo, Japan", job_url="https://example.org/jobs/2")
    verdict = dict(is_valid=True, tech_fit=80, experience_fit=75, suspicious=False, scam=False)
    result = assess_match(row, verdict.copy(), cv, body, "entry")
    assert result["is_valid"] and result["evidence_source"] == "verified source text"
    for conflict in (" Minimum 3 years of professional experience required.", " No visa sponsorship."):
        assert not assess_match(row, verdict.copy(), cv, body + conflict, "entry")["is_valid"]
    assert not recover(INTERN, "Use Python. No Experience with Linux required.", "", "")[0]
