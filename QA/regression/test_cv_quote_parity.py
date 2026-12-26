from pipeline.core_ai import _score_posting


def test_pdf_typography_recovery_uses_the_original_source_words():
    role = "Build Python services for product teams."
    row = dict(location="Ramallah", job_url="https://example.org/job/1", description_quality="source")

    def score(cv, **updates):
        verdict = dict(is_valid=True, tech_fit=90, experience_fit=85, suspicious=False,
                       scam=False, role_evidence=role, cv_evidence="Built a multi-user Python service.")
        verdict.update(updates)
        return _score_posting(row, verdict, cv, role, "entry")

    cv = "Built a multi‑user Python service."
    result = score(cv)
    assert result["is_valid"] and cv in result["match_note"]
    assert result["match_percentage"] == 88
    for bad in ("Never " + cv, "Built a multi‑user Java service.", "=== PUBLIC GITHUB PROJECTS ===\n" + cv):
        assert not score(bad)["is_valid"]
    assert not score(cv, experience_fit=54)["is_valid"]
    assert not score(cv, is_valid=False)["is_valid"]
    assert not score(cv, cv_evidence="Built a different Python service.")["is_valid"]


def test_missing_quote_requires_independent_language_and_llm_project_proof():
    row = dict(location="Ramallah", job_url="https://example.org/job/1", description_quality="source")
    role = "You write good code in Python or TypeScript and have built something with LLMs."
    work = "Built an AI agent (Python, Gemini API) for reviewing changes."

    def score(cv, **updates):
        verdict = dict(is_valid=True, tech_fit=90, experience_fit=85, suspicious=False,
                       scam=False, role_evidence=role, cv_evidence="Built an agent using Python")
        verdict.update(updates)
        return _score_posting(row, verdict, cv, role, "entry")

    result = score(work)
    assert result["is_valid"] and work in result["match_note"]
    for cv in (work.replace("Gemini API", "REST API"), work.replace("Python", "Ruby"),
               "Never " + work, "Skills: Python and Gemini API", "Our team " + work):
        assert not score(cv)["is_valid"]
    assert not score(work, cv_evidence="Built an agent using Rust")["is_valid"]
    assert not score(work, gap_evidence="built something with LLMs")["is_valid"]
