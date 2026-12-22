"""A cited phrase is a gap only if supported by the posting context."""
from pipeline.core_match import assess_match


def check(body, quote):
    cv = "Built Python and PostgreSQL services"
    role = "Develop Python and PostgreSQL services"
    row = dict(location="Remote", hiring_scope="Worldwide", job_url="https://example.org/jobs/9")
    result = dict(is_valid=True, tech_fit=75, experience_fit=80, suspicious=False, scam=False,
                  role_evidence=role, cv_evidence=cv, gap_evidence=quote)
    return assess_match(row, result, cv, role + ". " + body, "entry")


def test_optional_container_examples_in_flattened_posting():
    body = ("We are hiring Python and Kubernetes engineers. Run on machines or on Kubernetes. "
            "Work with both Kubernetes and cloud applications What we are looking for in you "
            "Academic Python experience Additional skills that would be nice to have "
            "Experience with container technologies (Docker, LXD, Kubernetes, etc.)")
    assert check(body, "Kubernetes")["is_valid"]
    for extra in (" Kubernetes is required.", " Minimum qualifications: Kubernetes administration.",
                  " What you will bring: Kubernetes experience."):
        assert check(body + extra, "Kubernetes")["gap_note"]
    assert check("Experience with Kubernetes. " + body, "Kubernetes")["gap_note"]


def test_team_overview_and_optional_web_experience():
    quote = "maintaining foundational software: architectures, package managers, compilers"
    intro = "The four key teams that ship Ubuntu are Foundations: " + quote
    assert check(intro + " Server: leading development Bring your existing expertise.", quote)["is_valid"]
    assert check(intro + " and applicants must have experience in packaging.", quote)["gap_note"]
    skill = "Experience working on a large scale React project"
    assert check("Required skills: CSS Useful experience if you have it " + skill, skill)["is_valid"]
    assert check("Required skills and experience " + skill, skill)["gap_note"]
