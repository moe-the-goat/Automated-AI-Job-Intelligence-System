"""Model gap excerpts must preserve the exceptions in the original posting."""
from pipeline.core_match import assess_match


GRADUATE = "1–2 years of professional experience; recent graduates with projects are welcome."
OPTIONAL = "Preferred qualifications: Experience with Docker."


def assess(clause, quote, **changes):
    cv = "Built Python and SQL services as an intern. Built AI agents with Python."
    duty = "Develop Python and SQL services."
    row = dict(title="Junior Backend Engineer", location="Nablus", job_url="https://example.org/jobs/1")
    verdict = dict(is_valid=True, tech_fit=80, experience_fit=70, suspicious=False, scam=False,
                   role_evidence=duty, cv_evidence="Built Python and SQL services", gap_evidence=quote)
    verdict.update(changes)
    return assess_match(row, verdict, cv, duty + " " + clause, "entry")


def test_graduate_alternative_covers_both_short_and_full_gap_excerpts():
    for quote in (GRADUATE, "1–2 years of professional experience", "2 years of professional experience",
                  "recent graduates with projects are welcome"):
        result = assess(GRADUATE, quote)
        assert result["is_valid"] and not result["gap_note"], quote
    assert assess("2 years of experience or a recent graduate.", "2 years of experience")["is_valid"]


def test_optional_heading_inside_excerpt_does_not_turn_preference_into_requirement():
    for quote in (OPTIONAL, "Experience with Docker", OPTIONAL.rstrip(".")):
        assert assess(OPTIONAL, quote)["is_valid"], quote
    assert assess("Preferred qualifications:\nExperience with Docker.", OPTIONAL)["is_valid"]


def test_separate_obligations_and_ambiguous_excerpts_still_block():
    for body, quote in (
        (GRADUATE + " You must know Kubernetes.", GRADUATE),
        (GRADUATE + " Minimum 3 years of professional experience.", GRADUATE),
        ("Recent graduates are welcome. 2 years of experience.", "2 years of experience"),
        ("2 years of experience or recent graduates are welcome if licensed.", "2 years of experience"),
        (GRADUATE + " Prior professional experience is required.", "professional experience"),
        (OPTIONAL + " Required skills: Experience with Docker.", OPTIONAL),
        (OPTIONAL + " You must know Django.", OPTIONAL),
        ("Preferred qualifications: Docker is required.", "Preferred qualifications: Docker is required."),
    ):
        result = assess(body, quote)
        assert not result["is_valid"] and result["gap_note"], body


def test_ignoring_a_false_gap_does_not_override_a_model_rejection_or_low_score():
    for clause in (GRADUATE, OPTIONAL):
        assert not assess(clause, clause, is_valid=False)["is_valid"]
        assert not assess(clause, clause, experience_fit=54)["is_valid"]


def test_required_heading_and_dotted_skills_survive_optional_gap_removal():
    for obligation in ("Required skills: You must know Kubernetes.",
                       "You must know Next.js.", "Experience with Node.js is required.",
                       "Mandatory qualifications: You must know .NET."):
        result = assess(OPTIONAL + " " + obligation, OPTIONAL)
        assert not result["is_valid"] and result["gap_note"], obligation
    assert assess(OPTIONAL + " Required skills: You must know Python or Next.js.", OPTIONAL)["is_valid"]
    assert assess(OPTIONAL + " Required skills: You must know Python. Next.js is optional.", OPTIONAL)["is_valid"]


def test_unconditional_project_acceptance_is_not_a_missing_requirement():
    for phrase in ("Entry-level opportunity. Academic projects count.",
                   "Coursework projects are accepted.", "Personal projects count.",
                   "Projects accepted.", "University projects are welcome."):
        assert assess(phrase, phrase)["is_valid"], phrase
    for phrase in ("Academic projects count only if deployed.",
                   "Academic projects count toward the required portfolio.",
                   "Academic projects are required.", "Projects accepted if licensed."):
        assert not assess(phrase, phrase)["is_valid"], phrase
    assert not assess("Academic projects count only if deployed.", "Academic projects count")["is_valid"]
    assert not assess("Academic projects count. You must know Kubernetes.", "Academic projects count.")["is_valid"]
    assert not assess("Academic projects count.", "Academic projects count.", is_valid=False)["is_valid"]
