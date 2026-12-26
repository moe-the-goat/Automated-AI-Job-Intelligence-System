"""Only prerequisites may disqualify an otherwise supported match."""
from pipeline.core_match import assess_match, experience_gap


def _check(posting, gap, **changes):
    cv = "Built responsive web applications with React and TypeScript."
    role = "Build web applications with React and TypeScript."
    row = dict(title="Junior Software Engineer", location="Ramallah",
               job_url="https://example.org/jobs/123")
    verdict = dict(is_valid=True, suspicious=False, scam=False, tech_fit=70,
                   experience_fit=85, cv_evidence=cv, role_evidence=role, gap_evidence=gap)
    verdict.update(changes)
    return assess_match(row, verdict, cv, role + "\n" + posting, "entry")


def test_preferred_tool_is_not_a_prerequisite_even_with_an_alternative():
    gap = "headless browser automation (Puppeteer or Playwright)"
    for heading in ("Bonus / Preferred Skills", "Bonus skills", "Preferred skills", "Nice to have"):
        body = heading + "\nExperience with " + gap + " or automated testing tools."
        result = _check(body, gap)
        assert result["is_valid"] and result["match_percentage"] == 76, heading
        assert not _check(body, gap, is_valid=False)["is_valid"]
        assert not _check(body, gap, experience_fit=54)["is_valid"]
        assert not _check(body + "\nYou bring\nExperience with " + gap, gap)["is_valid"]
        assert not _check(body + "\nMinimum qualifications: " + gap, gap)["is_valid"]
        assert not _check(heading + ": " + gap + " is mandatory.", gap)["is_valid"]
    assert not experience_gap("Preferred skills: 3 years of experience.", "entry")
    assert experience_gap("Preferred skills: Docker. You bring: 3 years of experience.", "entry")


def test_future_work_is_not_a_prior_qualification():
    duty = "run evals and write up honestly what improved and what did not."
    for body in ("You will " + duty, "You’ll " + duty, "What you'll do:\n- " + duty):
        verdict = _check(body, duty)
        assert verdict["is_valid"] and not verdict["gap_note"], body
        assert not _check(body, duty, cv_evidence="")["gap_note"]
    gap = "Assist in model deployment, optimization, and performance monitoring."
    assert _check("Responsibilities\n" + gap, gap)["is_valid"]
    assert not _check("You will " + duty, duty, role_evidence="", cv_evidence="",
                      tech_fit=54)["is_valid"]


def test_unpunctuated_duties_stop_at_hiring_conditions():
    task = "Design clean APIs and implement them using Python"
    duties = "What You'll Work On\n- Own platform APIs\n- Build client tools\n- " + task
    assert _check(duties + "\nWhat You Bring\nPython or TypeScript", task)["is_valid"]
    assert not _check(duties + "\nYou bring\nWorking knowledge of Python and Django", task)["is_valid"]
    for boundary in ("Minimum qualifications", "Candidates need to", "Requirements", "You bring"):
        assert not _check("Responsibilities\nDevelop features\n" + boundary + "\n" + task, task)["is_valid"]
    assert not _check(duties + " with prior experience required", task)["is_valid"]
    assert not _check(duties + "\nMinimum qualifications\n" + task, task)["is_valid"]


def test_duty_exceptions_do_not_erase_other_requirements():
    gap = "run evals"
    for body in ("You must run evals.", "You will need to run evals.",
                 "You will run evals and must have prior experience.",
                 "You will run evals. Required qualifications: ability to run evals.",
                 "Responsibilities: run evals with at least three years of experience.",
                 "You will run evals if you have a degree.",
                 "You will run evals; previous work required to run evals."):
        assert not _check(body, gap)["is_valid"], body
    for requirement in ("work in person in Paris", "relocate to London", "travel every week"):
        assert not _check("You will " + requirement, requirement)["is_valid"]
