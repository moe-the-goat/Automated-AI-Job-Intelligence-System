"""Audit regressions for country scope, evidence, ranking, and sending useful leads."""
from datetime import date
from unittest.mock import patch

import pandas as pd

from multi_user_runner import _ApiCache, _prepare_candidates, _run_ai_loop, _scrape_for_user
from pipeline.core_ai import _build_verdict_prompt
from pipeline.core_filter import apply_pipeline_filters, filter_api_jobs
from pipeline.core_match import assess_match, is_internship, posting_eligibility, posting_key
from pipeline.core_notify import format_match_digest


CV = "Built and tested Python APIs and PostgreSQL pipelines for a capstone."
DESCRIPTION = "Build and maintain Python APIs and PostgreSQL pipelines."
BASE = {"title": "Junior Backend Engineer", "company": "Employer", "job_url": "https://example.org/jobs/12"}


def result(**values):
    return {
        "is_valid": True, "tech_fit": 90, "experience_fit": 75, "logistics_fit": 95,
        "suspicious": False, "scam": False,
        "role_evidence": "maintain Python APIs", "cv_evidence": "tested Python APIs",
        **values,
    }


def test_audit_worldwide_vs_amsterdam_hybrid():
    hybrid = {**BASE, "location": "Amsterdam, Netherlands", "is_remote": True}
    body = "This role is hybrid. " + DESCRIPTION
    assert posting_eligibility(hybrid, body)[0] == "excluded"
    assert not assess_match(hybrid, result(), CV, body, "entry")["is_valid"]


def test_country_locks_override_generic_remote_and_worldwide():
    us = {**BASE, "location": "USA", "hiring_scope": "USA"}
    assert posting_eligibility(us, "Our product is used worldwide.")[0] == "excluded"
    assert posting_eligibility(us, DESCRIPTION, "United States")[0] == "eligible"
    assert posting_eligibility({**BASE, "location": "Worldwide", "hiring_scope": "Worldwide"},
                               "Remote in United States. Build APIs.")[0] == "excluded"
    assert posting_eligibility({**BASE, "location": "Remote"},
                               "Work from anywhere in the world. You must be authorized to work in the United States.")[0] == "excluded"
    assert posting_eligibility({**BASE, "location": "EMEA", "hiring_scope": "EMEA"})[0] == "unknown"
    assert posting_eligibility({**BASE, "location": "EMEA", "hiring_scope": "EMEA"},
                               "Work from anywhere in the world.")[0] == "unknown"


def test_explicit_sponsored_relocation_remains_available():
    row = {**BASE, "location": "On-site, London"}
    assert posting_eligibility(row, "Visa sponsorship is available.")[0] == "international"
    assert posting_eligibility(row, "We do not offer visa sponsorship.")[0] == "excluded"


def test_local_and_worldwide_require_posting_evidence():
    assert posting_eligibility({**BASE, "location": "Nablus Office"})[0] == "eligible"
    assert posting_eligibility({**BASE, "location": "Palestine/Remote"})[0] == "unknown"
    assert posting_eligibility({**BASE, "location": "Remote"}, "We sell products worldwide.")[0] == "unknown"
    assert posting_eligibility({**BASE, "location": "Remote"}, "Work from anywhere in the world.")[0] == "eligible"
    assert posting_eligibility({**BASE, "source": "careers_page", "location": "Nablus",
                                "description": DESCRIPTION})[0] == "unknown"


def test_score_uses_cv_fit_and_exact_overlapping_evidence():
    row = {**BASE, "location": "Rawabi"}
    valid = assess_match(row, result(compensation="$400,000 per year"), CV, DESCRIPTION, "entry")
    assert valid["is_valid"] and valid["match_percentage"] == 84 and valid["logistics_fit"] == 100
    assert valid["compensation"] == "Not stated"
    unknown = assess_match({**row, "location": "Remote"}, result(), CV, DESCRIPTION, "entry")
    assert unknown["review_lead"] and not unknown["is_valid"] and unknown["logistics_fit"] == 0
    ungrounded = assess_match(row, result(cv_evidence="Google Kubernetes production"), CV, DESCRIPTION, "entry")
    assert not ungrounded["is_valid"] and "Kubernetes" not in ungrounded["verdict"]
    off_path = assess_match({**row, "path_fit": False}, result(), CV, DESCRIPTION, "entry")
    assert off_path["review_lead"] and not off_path["is_valid"]


def test_entry_stretch_and_graduate_gate_are_separate_from_geography():
    row = {**BASE, "location": "Rawabi"}
    body = DESCRIPTION + " Minimum 3 years of professional experience."
    assert not assess_match(row, result(), CV, body, "entry")["is_valid"]
    assert assess_match(row, result(), CV, body, "mid")["is_valid"]
    doctorate = DESCRIPTION + " Applicants must be currently pursuing a PhD."
    assert not assess_match(row, result(), CV, doctorate, "entry")["is_valid"]


def test_bonus_and_old_requisition_are_not_mandatory():
    row = {**BASE, "location": "Rawabi"}
    body = DESCRIPTION + " Three years preferred. 3 years of experience is a plus."
    assert assess_match(row, result(), CV, body, "entry")["is_valid"]
    assert posting_eligibility(row, "This job has expired.")[0] == "excluded"


def test_canonical_urls_do_not_swallow_indeed_requisition_ids():
    assert posting_key("https://ca.linkedin.com/jobs/view/some-title-1234?trackingId=ab") == "https://www.linkedin.com/jobs/view/1234"
    assert posting_key("https://uk.indeed.com/viewjob?jk=A&utm_source=feed") != posting_key("https://uk.indeed.com/viewjob?jk=B")
    assert not posting_key("javascript:alert(1)")


def test_intentional_search_titles_survive_feed_and_global_filters():
    titles = ["QA Engineer", "Cybersecurity Analyst", "iOS Developer", "Applied Scientist",
              "Analytics Engineer", "Firmware Engineer", "Gameplay Programmer", "Business Intelligence Analyst"]
    jobs = pd.DataFrame({"title": titles, "company": "Test", "date_posted": ""})
    jobs = filter_api_jobs(jobs, hours_old=72)
    assert set(apply_pipeline_filters(jobs, preserve_postings=True)["title"]) == set(titles)


def test_candidate_preparation_preserves_worldwide_copy_over_country_locked_copy():
    rows = pd.DataFrame([
        {**BASE, "job_url": "https://www.linkedin.com/jobs/view/12?trackingId=a",
         "location": "USA", "hiring_scope": "USA", "description": DESCRIPTION},
        {**BASE, "job_url": "https://ca.linkedin.com/jobs/view/junior-role-12",
         "location": "Worldwide", "hiring_scope": "Worldwide", "description": DESCRIPTION},
    ])
    out = _prepare_candidates(rows, {"paths": ["backend"]}, "entry")
    assert len(out) == 1 and out.iloc[0]["has_location_evidence"]


def test_shared_candidates_honor_explicit_types_and_user_company_blocks():
    rows = pd.DataFrame([
        {**BASE, "location": "Rawabi", "job_type": "fulltime"},
        {**BASE, "title": "Software Engineering Intern", "location": "Nablus", "job_url": "https://example.org/jobs/13"},
    ])
    user = {"search_queries": [{"job_type": "internship"}]}
    assert list(_prepare_candidates(rows, user, "entry")["job_url"]) == ["https://example.org/jobs/13"]
    assert _prepare_candidates(rows, user, "entry", blocked_companies={"employer"}).empty


def test_email_preserves_lead_only_runs_without_false_internship_or_links():
    title = "Software Engineer, Internal Audit"
    job = {**BASE, "title": title, "eligibility_note": "Location needs a check.",
           "match_percentage": 80, "has_cv_evidence": True}
    assert not is_internship(job)
    markup, plain, subject = format_match_digest([], [job], today=date(2026, 12, 10))
    assert "1 job lead to check" in subject and "Worth checking" in markup
    assert "WORTH CHECKING" in plain and title in markup and title in plain
    assert "Internships" not in markup and "Location needs a check." in markup and "Location needs a check." in plain
    markup, _, _ = format_match_digest([], [{**job, "job_url": "javascript:alert(1)", "title": "<unsafe>"}])
    assert "&lt;unsafe&gt;" in markup and "javascript:" not in markup


def test_prompt_shows_location_and_keeps_late_requirements():
    role = {**BASE, "location": "Amsterdam", "hiring_scope": "Netherlands"}
    prompt = _build_verdict_prompt(role, CV, DESCRIPTION + " filler" * 1200 + " Required: 4 years of experience.")
    assert "Amsterdam" in prompt and "Netherlands" in prompt
    assert "Required: 4 years of experience." in prompt and "role_evidence" in prompt


def test_both_evaluators_use_grounded_evidence_to_approve():
    from json import dumps

    row = {**BASE, "location": "Rawabi", "description_completeness": "full",
           "description": DESCRIPTION + " " + "Review APIs and write unit tests. " * 5}
    with patch("pipeline.core_llm.call_llm_with_fallback", return_value=dumps(result())) as main:
        scored = _run_ai_loop(pd.DataFrame([row]), CV, provider="cerebras_groq", cerebras_key="fake")
    assert main.call_count == 1
    assert scored.iloc[0]["is_valid"] and scored.iloc[0]["match_percentage"] == 84
    row["location"] = "Remote"
    with patch("pipeline.core_llm.call_gemini_verdict", return_value=dumps(result())) as gemini:
        scored = _run_ai_loop(pd.DataFrame([row]), CV, provider="gemini", gemini_key="fake")
    assert gemini.call_count == 1
    assert scored.iloc[0]["review_lead"] and not scored.iloc[0]["is_valid"]


def test_indeed_country_error_does_not_discard_other_configured_boards():
    import sys
    from types import SimpleNamespace
    from unittest.mock import Mock

    jobs = pd.DataFrame([BASE])
    jobspy = Mock(side_effect=[ValueError("Invalid country string: 'sri lanka'"), jobs])
    user = {"search_queries": [{"sites": ["indeed", "linkedin"], "country_indeed": "sri lanka"}]}
    with patch("pipeline.source_access.permitted", return_value=True), \
            patch.dict(sys.modules, {"jobspy": SimpleNamespace(scrape_jobs=jobspy)}):
        with patch.object(_ApiCache, "get", return_value=pd.DataFrame()):
            with patch.dict("os.environ", {"GEMINI_API_KEY": ""}):
                out = _scrape_for_user(user, _ApiCache())
    assert len(out) == 1
    assert jobspy.call_args.kwargs["site_name"] == ["linkedin"]
    assert jobspy.call_args.kwargs["country_indeed"] == "USA"


def test_worker_sends_leads_after_primary_outage_without_claiming_matches():
    _exercise_delivery(1)


def test_seven_saved_regional_leads_send_two_in_both_email_parts():
    _exercise_delivery(7)


def _exercise_delivery(count):
    from json import dumps
    from unittest.mock import Mock
    import multi_user_runner as worker

    body = DESCRIPTION + " This role uses documented APIs and a shared test suite. " * 3
    jobs = pd.DataFrame([
        *[{**BASE, "location": "Remote, EMEA", "description": body, "description_completeness": "full",
           "job_url": f"https://example.org/jobs/{100+i}", "company": f"Company {i}"} for i in range(count)],
        {**BASE, "job_url": "https://example.org/jobs/13", "location": "Remote, USA", "description": body},
    ])
    tracker = Mock()
    tracker.is_seen.return_value = False
    send = Mock(return_value=(True, "accepted"))
    finalize = Mock()
    persist = Mock(return_value=count)
    config = {
        "_runs_used_today": Mock(return_value=0),
        "_insert_run": Mock(return_value=1),
        "_set_next_run": Mock(),
        "_build_preferences_provider": Mock(return_value=(None, "digest")),
        "_scrape_for_user": Mock(return_value=jobs),
        "load_blocked_companies": Mock(return_value=set()),
        "attach_similarity": Mock(side_effect=lambda frame, *_, **__: (frame, {})),
        "load_job_embedding_history": Mock(return_value={}),
        "_persist_job_results": persist,
        "send_email_transport": send,
        "_finalize_run": finalize,
        "_flush_llm_usage": Mock(),
        "SupabaseJobTracker": Mock(return_value=tracker),
    }
    user = {"user_id": "test", "notification_email": "candidate@example.org", "cv_text": CV, "frequency_hours": 24}
    with patch.multiple(worker, **config):
        with patch.dict("os.environ", {"CEREBRAS_API_KEY": "fake", "GEMINI_API_KEY": "fake"}):
            with patch("pipeline.core_llm.call_llm_with_fallback", side_effect=RuntimeError("quota exhausted")):
                with patch("pipeline.core_llm.call_gemini_verdict", return_value=dumps(result())) as gemini:
                    worker._run_for_user(user, Mock(), _ApiCache(), dry_run=False)
    assert gemini.call_count == count
    assert persist.call_args.args[3].empty
    assert len(persist.call_args.args[4]) == count
    shown = min(count, 2)
    assert f"{shown} job lead" in send.call_args.args[1]
    for i in range(shown):
        assert f"Company {i}" in send.call_args.args[2] and f"Company {i}" in send.call_args.kwargs["text"]
    assert "EMEA" in send.call_args.kwargs["text"]
    if count > shown:
        assert f"Company {shown}" not in send.call_args.kwargs["text"]
    assert finalize.call_args.kwargs["email_status"] == "sent"
    assert tracker.mark_seen.call_count == count

def test_digest_keeps_estimates_and_selects_the_actual_duties():
    row = {**BASE, "description_quality": "source", "match_percentage": 84,
           "tech_fit": 90, "experience_fit": 75, "has_cv_evidence": False,
           "description": "About us\nWe are a fast growing company.\nResponsibilities\n" + DESCRIPTION,
           "eligibility_note": "Check work authorization."}
    for part in format_match_digest([], [row])[:2]:
        assert "Estimated CV fit 84%" in part
        assert "Tech 90%" in part and "Experience 75%" in part
        assert DESCRIPTION in part and "fast growing" not in part
        assert "Check work authorization." in part
    limited = {**row, "description_quality": "unavailable", "match_percentage": float("nan")}
    for part in format_match_digest([], [limited])[:2]:
        assert DESCRIPTION not in part and "CV fit unavailable" in part


def test_remote_worldwide_location_label_supplies_evidence():
    row = {**BASE, "location": "Remote (Worldwide)"}
    assert posting_eligibility(row, DESCRIPTION)[0] == "eligible"
    assert posting_eligibility(row, DESCRIPTION + " You must reside in Canada.")[0] == "excluded"


def test_role_restriction_cannot_be_hidden_by_an_earlier_worldwide_line():
    row = {**BASE, "location": "Remote"}
    body = "Remote - Worldwide\nRemote - United States\n" + DESCRIPTION
    assert posting_eligibility(row, body)[0] == "excluded"


def test_foreign_city_named_after_palestine_is_not_a_palestinian_workplace():
    row = {**BASE, "location": "New Palestine, Indiana, United States"}
    assert posting_eligibility(row, DESCRIPTION)[0] != "eligible"


def test_verified_local_body_names_the_workplace_without_source_metadata():
    row = {**BASE, "location": ""}
    state, note = posting_eligibility(row, "This role is based in Nablus. " + DESCRIPTION)
    assert state == "eligible"
    assert "Nablus" in note


def test_digest_explains_email_floor_and_mixed_sections():
    row = {**BASE, "match_percentage": 90, "description_quality": "verified",
           "description": "Develop APIs for <b>payments</b> and test orders."}
    html, plain, subject = format_match_digest([row], [{**row, "title": "Role B"}], saved_count=7, min_match=80)
    assert "1 job match + 1 review lead" in subject
    for part in (html, plain):
        assert "Showing 2 of 7 saved jobs at your 80% email minimum" in part
        assert "Develop APIs for payments and test orders." in part
