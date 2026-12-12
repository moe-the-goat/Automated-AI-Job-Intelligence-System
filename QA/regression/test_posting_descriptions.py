"""Description evidence must belong to the exact requisition being ranked."""
import json
from datetime import datetime, timezone
from unittest.mock import patch

import pandas as pd

from multi_user_runner import _apply_similarity_floor, _prepare_candidates
from pipeline.core_ai import evaluate_job_with_ai, evaluate_job_with_gemini, quick_viability_check
from pipeline.core_ats import parse_lever_payload
from pipeline.core_jobsps import parse_jobposting_ld
from pipeline.core_notify import format_match_digest
from pipeline.core_posting import (
    PostingDescription, description_for_prompt, fetch_posting_description,
    parse_posting_page, resolve_posting_description,
)


URL = "https://www.linkedin.com/jobs/view/101"
OTHER_URL = "https://www.linkedin.com/jobs/view/102"
ROW = {"title": "AI Engineer", "company": "Sample", "location": "Ramallah", "job_url": URL}
BODY = "Build and test Python APIs and maintain the PostgreSQL pipelines used by the product team."
CV = "Built and tested Python APIs for a student project."
VERDICT = json.dumps({"is_valid": True, "tech_fit": 90, "experience_fit": 75,
                     "role_evidence": "test Python APIs", "cv_evidence": "tested Python APIs",
                     "compensation": "$2000"})


def schema(url=URL, **fields):
    return {
        "@type": "JobPosting", "title": ROW["title"],
        "hiringOrganization": {"name": ROW["company"]}, "description": BODY,
        "url": url, **fields,
    }


def markup(*records):
    return f'<script type="application/ld+json">{json.dumps({"@graph": records})}</script>'


def test_same_title_different_requisition_and_board_url_variants():
    other = schema(OTHER_URL, description="Another opening requires eight years of cloud engineering.")
    expected = schema("https://www.linkedin.com/jobs/view/ai-engineer-101?trk=search")
    resolved = parse_posting_page(markup(other, expected), URL, ROW)
    assert resolved == PostingDescription(BODY, "verified", URL)
    assert parse_posting_page(markup(other), URL, ROW) is None


def test_indeed_identity_keeps_the_job_key_across_tracking_parameters():
    url = "https://www.indeed.com/viewjob?jk=abc123&from=search"
    record = schema("https://www.indeed.com/viewjob?jk=abc123")
    assert parse_posting_page(markup(record), url, ROW).body == BODY
    assert parse_posting_page(markup(record), url.replace("abc123", "zz9"), ROW) is None


def test_login_and_generic_page_never_count_as_posting_text():
    assert parse_posting_page(f"<main><h1>AI Engineer</h1><p>{BODY}</p></main>", URL, ROW) is None
    login = (
        "<h1>AI Engineer</h1><div class='show-more-less-html__markup'>"
        "Sign in to view this job. Create a profile to see jobs, people and companies that interest you.</div>"
    )
    assert parse_posting_page(login, URL, ROW) is None
    real = f"<nav>Sign in to LinkedIn</nav><h1>AI Engineer</h1><div class='show-more-less-html__markup'>{BODY}</div>"
    assert parse_posting_page(real, URL, ROW).body == BODY


def test_exact_posting_checks_expiration_and_remote_scope():
    now = datetime(2026, 12, 10, tzinfo=timezone.utc)
    expired = schema(validThrough="2026-12-01")
    assert parse_posting_page(markup(expired), URL, ROW, now=now).quality == "closed"
    new = schema(jobLocationType="TELECOMMUTE", applicantLocationRequirements=[{"name": "United States"}])
    posting = parse_posting_page(markup(new), URL, ROW)
    assert posting.remote and posting.hiring_scope == "United States"
    with patch("pipeline.core_posting.fetch_posting_description", return_value=posting):
        with patch("pipeline.core_llm.call_gemini_verdict") as model:
            result, _ = evaluate_job_with_gemini(ROW, CV, "fake")
    assert not result["is_valid"] and "United States" in result["verdict"]
    model.assert_not_called()


def test_audited_hybrid_and_seniority_requirements_block_early_matches():
    bonnie = {**ROW, "title": "AI Engineer (Agent Platform)", "company": "Bonnie",
              "location": "Amsterdam, Netherlands", "is_remote": True}
    nedap = {**ROW, "title": "Data Engineer - Data Platform", "company": "Nedap",
             "location": "Groenlo, Netherlands"}
    hybrid = "Location: Hybrid (Amsterdam Office). The role needs EU work authorization. " + BODY
    experienced = "You have at least five years of relevant experience as a Data Engineer. " + BODY
    with patch("pipeline.core_llm.call_gemini_verdict") as model:
        for row, body, reason in ((bonnie, hybrid, "hybrid"), (nedap, experienced, "five years")):
            posting = PostingDescription(body, "verified", URL)
            with patch("pipeline.core_posting.fetch_posting_description", return_value=posting):
                result, _ = evaluate_job_with_gemini(row, CV, "fake")
            assert not result["is_valid"] and reason in result["verdict"]
    model.assert_not_called()


def test_exact_employer_link_takes_priority_over_aggregator_feed_copy():
    employer = "https://boards.greenhouse.io/sample/jobs/101"
    row = {**ROW, "description_completeness": "full", "description": BODY, "job_url_direct": employer}
    updated = PostingDescription(BODY + " Work in our office.", "verified", employer)
    with patch("pipeline.core_posting.fetch_posting_description", return_value=updated) as fetch:
        assert resolve_posting_description(row) == updated
    fetch.assert_called_once_with(employer, row, alternate=True)
    with patch("pipeline.core_posting.fetch_posting_description", return_value=None):
        assert resolve_posting_description(row).quality == "source"


def test_shorter_verified_posting_replaces_long_preview_in_both_model_passes():
    row = {**ROW, "description": ("Unrelated recruiting newsletter and company boilerplate. " * 30)}
    cache = {}
    posting = PostingDescription(BODY, "verified", URL)
    with patch("pipeline.core_posting.fetch_posting_description", return_value=posting) as read:
        with patch("pipeline.core_llm.call_llm_with_fallback", side_effect=RuntimeError("quota")) as primary:
            _, evaluated = evaluate_job_with_ai(row, CV, "fake", None, description_cache=cache)
        with patch("pipeline.core_llm.call_gemini_verdict", return_value=VERDICT) as backup:
            result, _ = evaluate_job_with_gemini(row, CV, "fake", description_cache=cache)
    assert not evaluated and result["is_valid"] and result["description"] == BODY
    assert result["description_quality"] == "verified"
    assert read.call_count == 1
    for provider in (primary, backup):
        prompt = provider.call_args.args[0]
        assert BODY in prompt and "recruiting newsletter" not in prompt


def test_blocked_page_remains_a_lead_even_with_realistic_cv_overlap():
    row = {**ROW, "description": BODY + " Work from anywhere in the world. Estimated salary $2000."}
    with patch("pipeline.core_posting.fetch_posting_description", return_value=None):
        with patch("pipeline.core_llm.call_gemini_verdict", return_value=VERDICT) as model:
            result, _ = evaluate_job_with_gemini(row, CV, "fake")
    assert "Unverified preview" in model.call_args.args[0]
    assert result["review_lead"] and not result["is_valid"] and not result["has_cv_evidence"]
    assert result["compensation"] == "Not stated"
    _, plain, _ = format_match_digest([], [{**row, **result}])
    assert "Full job description unavailable" in plain and "Estimated CV fit 84%" in plain and "From the posting" not in plain


def test_missing_description_does_not_spend_ai_credit():
    with patch("pipeline.core_posting.fetch_posting_description", return_value=None):
        with patch("pipeline.core_llm.call_gemini_verdict") as model:
            result, evaluated = evaluate_job_with_gemini(ROW, CV, "fake")
    assert evaluated and not result["is_valid"] and result["description_quality"] == "missing"
    model.assert_not_called()


def test_unverified_preview_cannot_screen_out_valid_candidate_before_fetch():
    row = {**ROW, "description": "A different senior role requires 8+ years of experience."}
    assert quick_viability_check(row, legacy_geo=False)[0]
    posting = PostingDescription(BODY, "verified", URL)
    with patch("pipeline.core_posting.fetch_posting_description", return_value=posting):
        with patch("pipeline.core_llm.call_gemini_verdict", return_value=VERDICT):
            result, _ = evaluate_job_with_gemini(row, CV, "fake")
    assert result["is_valid"]


def test_complete_feeds_win_over_long_deduped_preview_and_need_no_fetch():
    actual = {**ROW, "description": BODY, "description_completeness": "full"}
    preview = {**ROW, "description": "Other jobs at this employer. " * 50}
    selected = _prepare_candidates(pd.DataFrame([preview, actual]), {}, "entry")
    assert selected.iloc[0]["description"] == BODY
    with patch("pipeline.core_posting.fetch_posting_description") as read:
        assert resolve_posting_description(actual).quality == "source"
    read.assert_not_called()


def test_similarity_floor_keeps_relevant_titles_with_incomplete_postings():
    candidates = pd.DataFrame([
        {**ROW, "_complete_source": False, "path_fit": True, "similarity": 0.1},
        {**ROW, "job_url": OTHER_URL, "_complete_source": True, "path_fit": True, "similarity": 0.1},
    ])
    retained = _apply_similarity_floor(candidates, {URL: [1.0], OTHER_URL: [1.0]}, 0.30)
    assert retained["job_url"].tolist() == [URL]


def test_middle_excerpt_keeps_eligibility_and_experience():
    requirements = "Requirements\nWork authorization in the United States is required.\nMinimum 5 years of experience."
    long_actual_posting = BODY + "\n" + ("Our group develops the products. " * 190)
    long_actual_posting += "\n" + requirements + "\n" + ("Our group supports the products. " * 190)
    excerpt = description_for_prompt(long_actual_posting)
    assert len(excerpt) <= 6200
    assert "Work authorization in the United States is required." in excerpt
    assert "Minimum 5 years of experience." in excerpt


def test_workday_detail_must_match_requisition_and_title():
    url = "https://nvidia.wd5.myworkdayjobs.com/en-US/NVIDIAExternalCareerSite/job/Remote/AI-Engineer_JR101"
    row = {**ROW, "company": "NVIDIA", "job_url": url}
    info = {"title": ROW["title"], "jobReqId": "JR101", "jobDescription": BODY, "location": "California"}
    with patch("pipeline.core_posting._read_public", return_value=(json.dumps({"jobPostingInfo": info}), url)) as read:
        result = fetch_posting_description(url, row)
    assert result == PostingDescription(BODY, "verified", url, "California")
    assert read.call_args.args[0].endswith("/wday/cxs/nvidia/NVIDIAExternalCareerSite/job/Remote/AI-Engineer_JR101")
    wrong = {**info, "jobReqId": "JR102"}
    with patch("pipeline.core_posting._read_public", side_effect=[(json.dumps({"jobPostingInfo": wrong}), url), ("", url)]):
        assert fetch_posting_description(url, row) is None


def test_lever_requires_sections_beyond_the_description_field():
    data = [{"text": "AI Engineer", "descriptionPlain": BODY,
             "lists": [{"text": "Minimum Qualifications", "content": "<li>Five years of experience required.</li>"}],
             "additionalPlain": "Office attendance is required in Amsterdam."}]
    row = parse_lever_payload(data, "Sample")[0]
    assert row["description_completeness"] == "full"
    assert "Minimum Qualifications\nFive years of experience required." in row["description"]
    assert row["description"].endswith("Office attendance is required in Amsterdam.")


def test_jobs_ps_uses_the_matching_record_and_preserves_the_end_of_the_posting():
    url = "https://www.jobs.ps/en/jobs/ai-engineer-101"
    date = {"datePosted": "2026-12-09"}
    other = schema("https://www.jobs.ps/en/jobs/ai-engineer-102", **date)
    long_body = BODY * 100 + " Applicants must have Python experience."
    wanted = schema(url, description=long_body, **date)
    now = datetime(2026, 12, 10, tzinfo=timezone.utc)
    job = parse_jobposting_ld(markup(other, wanted), url, 7, now)
    assert job["description_completeness"] == "full"
    assert job["description"].endswith("Applicants must have Python experience.")
    assert parse_jobposting_ld(markup(other), url, 7, now) is None
