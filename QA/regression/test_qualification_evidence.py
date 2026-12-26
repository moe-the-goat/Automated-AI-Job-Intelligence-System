"""A model can overlook a hard prerequisite while quoting an unrelated overlap."""
from QA.regression.test_qualification_quality import check, CV


def test_explicit_skill_lists_require_positive_evidence_for_each_item():
    for extra in ("Required skills: Python, SQL and Django.",
                  "Requirements:\n- Python\n- Hands-on experience with Django.",
                  "Must have: Django or Flask.",
                  "Strong proficiency in Django is required.",
                  "Django is mandatory."):
        result = check(extra)
        assert result["review_lead"] and not result["is_valid"], extra
        assert "Django" in result["gap_note"] and result["tech_fit"] == 54
        assert check(extra, CV + "\nDeveloped a Django application.")["is_valid"], extra
    for bad in ("Never used Django.", "Our team used Django.", "=== PUBLIC GITHUB PROJECTS ===\nBuilt Django APIs."):
        assert not check("Required skills: Django.", CV + "\n" + bad)["is_valid"]
    for allowed in ("Requirements: Python or Django.", "Preferred skills: Django.",
                    "Requirements: Python. Nice to have: Django.", "Django is not required.",
                    "Requirements: A web framework such as Django or Flask."):
        assert check(allowed)["is_valid"], allowed


def test_production_experience_needs_applied_evidence_in_the_requested_stack():
    for requirement in ("Production experience with Python is required.",
                        "You must have experience deploying Python services to production.",
                        "Minimum qualifications:\n• Experience running Python in production.",
                        "You have shipped Python code to production."):
        for bad in ("", "Built production-ready Python projects.", "Never shipped Python to production.",
                    "Maintained Java in production.", "Our team deployed Python to production.",
                    "=== PUBLIC GITHUB PROJECTS ===\nShipped Python to production."):
            result = check(requirement, CV + "\n" + bad)
            assert result["review_lead"] and not result["is_valid"], (requirement, bad)
            assert "production" in result["gap_note"].lower() and result["experience_fit"] == 54
        assert check(requirement, CV + "\nDeployed Python services to production.")["is_valid"]


def test_future_deployment_and_optional_experience_do_not_require_production_work():
    for extra in ("Deploy Python services to production.", "You will ship code to production.",
                  "Preferred qualifications:\nProduction experience with Python.",
                  "Production experience with Python is not required.",
                  "Production experience or academic projects accepted.",
                  "Requirements: Python. Responsibilities: Maintain production services.",
                  "We have shipped software to production."):
        assert check(extra)["is_valid"], extra


def test_strong_skills_cover_languages_and_an_applied_framework_or_libraries():
    full = ("Strong development skills in Python, TypeScript, and JavaScript, "
            "with experience using React or similar front-end frameworks.")
    languages = CV + "\nDeveloped TypeScript and JavaScript components."
    for partial in (CV, languages, languages + "\nSkills: React.", CV + "\nDeveloped React components."):
        assert not check(full, partial)["is_valid"]
    for framework in ("React", "Vue.js", "Angular"):
        assert check(full, languages + f"\nImplemented a UI using {framework}.")["is_valid"]
    tools = "Strong Python skills, including pandas, NumPy."
    assert not check(tools, CV + "\nUsed pandas.")["is_valid"]
    assert check(tools, CV + "\nUsed pandas and NumPy.")["is_valid"]
    assert check("Preferred qualifications:\n" + full)["is_valid"]


def test_professional_language_requires_work_evidence_not_personal_projects():
    language = ("Professional experience with at least one backend language such as "
                "TypeScript (Node.js), Python, Java, Go or C#.")
    for extra in ("", "\nProjects\nDeveloped Python APIs.", "\nWork Experience\nBuilt SQL reports.",
                  "\nWork Experience\nProjects\nCreated Java APIs.", "\nNo professional experience with Java."):
        result = check(language, CV + extra)
        assert result["experience_fit"] == 54 and not result["is_valid"]
    for proof in ("Professional experience with Java.", "Work Experience\nDeveloped Python APIs.",
                  "Employment\nMaintained C# services."):
        assert check(language, CV + "\n" + proof)["is_valid"]
    assert check("Preferred qualifications:\n" + language)["is_valid"]


def test_required_pair_and_alternative_learning_path():
    assert check("You bring\nPython\nSkills and tools\nDocker and Kubernetes.")["is_valid"]
    pair = "You bring\nWorking knowledge of TypeScript and React, and enough comfort with SQL to read queries."
    assert not check(pair, CV + "\nBuilt TypeScript services.")["is_valid"]
    assert check(pair, CV + "\nBuilt TypeScript and React apps with SQL.")["is_valid"]
    either = ("Development languages: Proficient in using functional languages including JavaScript and Typescript, "
              "with an openness to learning and adapting to Elixir, or the other way around!")
    assert not check(either, CV + "\nBuilt TypeScript services.")["is_valid"]
    for proof in ("Built TypeScript and JavaScript apps.", "Developed Elixir services."):
        assert check(either, CV + "\n" + proof)["is_valid"]


def test_production_scope_stays_attached_to_the_work_that_was_shipped():
    cases = [
        ("Proven experience building and operating scalable data pipelines or distributed data processing systems in production.",
         "Operated distributed data processing systems in production."),
        ("MUST HAVE\n\n - Have shipped production LLM agent systems that other people depended on.",
         "Deployed LLM agents to production for support teams."),
        ("Experience designing and building production-level fullstack systems.",
         "Maintained a production full-stack system."),
    ]
    for requirement, proof in cases:
        for unrelated in ("", "Built a Python API in production.", "Built production-ready fullstack projects.",
                          "Maintained an LLM chatbot in production.\nBuilt an LLM agent as a project."):
            result = check(requirement, CV + "\n" + unrelated)
            assert result["experience_fit"] == 54 and not result["is_valid"], (requirement, unrelated)
        assert check(requirement, CV + "\n" + proof)["is_valid"], requirement
