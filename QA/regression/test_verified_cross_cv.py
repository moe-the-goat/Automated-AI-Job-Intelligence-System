"""Decision-level replay with synthetic CVs, no provider calls."""
from pipeline.core_match import assess_match


def evaluate(cv, role, **updates):
    result = dict(is_valid=True, suspicious=False, scam=False, tech_fit=85, experience_fit=80)
    result.update(updates)
    return assess_match(dict(location="Ramallah", job_url="https://example.org/jobs/123"),
                        result, cv, role, "entry")


def test_framework_category_requires_a_named_framework_and_work():
    role = "You bring\nPython and at least one machine learning framework."
    cv = "Built a Python evaluation tool.\nTechnical Skills\nML: PyTorch"
    result = evaluate(cv, role)
    assert result["is_valid"] and result["match_percentage"] == 83
    assert "Built a Python evaluation tool" in result["match_note"]
    for bad in ("Built a Python machine learning tool.", "Skills: Python, TensorFlow",
                "Built a Python tool.\nNever used PyTorch.",
                "Built a Python tool.\n=== PUBLIC GITHUB PROJECTS ===\nUsed PyTorch."):
        assert not evaluate(bad, role)["is_valid"]
    for bad in ("Preferred qualifications\nPython and at least one machine learning framework.",
                "Build Python APIs.\nJava and at least one machine learning framework.",
                "You bring\nPython or at least one machine learning framework."):
        assert not evaluate(cv, bad)["is_valid"]
    for overrides in (dict(experience_fit=54), dict(tech_fit=54), dict(is_valid=False),
                      dict(cv_evidence="Used Rust for this.")):
        assert not evaluate(cv, role, **overrides)["is_valid"]


def test_basic_skill_gap_requires_applied_evidence_for_every_skill():
    gap = "Basic understanding of HTML and CSS"
    role = "Build React and JavaScript apps.\n" + gap
    work = "Built React and JavaScript apps.\n"
    cv = work + "Created pages with HTML5.\nStyled pages using CSS3."
    assert evaluate(cv, role, gap_evidence=gap)["is_valid"]
    for extra in ("", "Built HTML pages.", "Skills: HTML and CSS", "Never used HTML or CSS.",
                  "Built HTML pages. Never used CSS.", "Built HTML and CSS pages.\nNever used CSS.",
                  "Our team used HTML and CSS.", "=== PUBLIC GITHUB PROJECTS ===\nUsed HTML and CSS."):
        assert not evaluate(work + extra, role, gap_evidence=gap)["is_valid"]
    for extra in (" for 3 years", " and accessibility", " in production"):
        assert not evaluate(cv, role + extra, gap_evidence=gap)["is_valid"]


def test_review_names_the_unverified_source():
    cv = "Built a Python server."
    role = "Develop Python services."
    for overrides, reason in ((dict(role_evidence=role), "Missing or unverifiable CV excerpt"),
                              (dict(cv_evidence=cv), "Missing or unverifiable posting excerpt")):
        result = evaluate(cv, role, **overrides)
        assert result["review_lead"] and reason in result["match_note"]
        assert reason in result["verdict"]
