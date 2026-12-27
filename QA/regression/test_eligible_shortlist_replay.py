"""Replays discovery through the digest with frozen postings and verdicts."""
import json
from contextlib import ExitStack
from unittest.mock import Mock, patch
from urllib.parse import quote

import pandas as pd

import multi_user_runner as worker
from pipeline.core_posting import PostingDescription


CV = "Currently pursuing a bachelor's degree. Built and tested computer vision models in Python."
BODY = (
    "Build and test computer vision models in Python. Document experiments and "
    "collaborate with teammates on a shared model evaluation suite."
)
SHORT = "Software team opening."
REMOTE_URL = "https://www.linkedin.com/jobs/view/701"
DIRECT_URL = "https://boards.greenhouse.io/visionco/jobs/701"
VALID = {
    "is_valid": True, "tech_fit": 90, "experience_fit": 85,
    "role_evidence": "computer vision models in Python",
    "cv_evidence": "computer vision models in Python",
    "scam": False, "suspicious": False,
}


def _job(job_id, title, location, body=BODY, **attrs):
    return {
        "job_url": f"https://example.org/jobs/{job_id}", "title": title, "company": "Example employer",
        "location": location, "description": body, "description_completeness": "full", **attrs,
    }


def replay(*, independent_link=False):
    """Run this same fixture from either checkout. No external calls or writes."""
    jobs = [
        _job("internal", "ML Engineer (Internal applicants only)", "Rawabi"),
        _job("graduate", "Computer Vision Engineer", "Nablus", BODY + " You are enrolled in a Master's programme."),
        *[_job(f"local{i}", "Machine Learning Engineer", "Ramallah") for i in range(5)],
        _job("international", "Computer Vision Engineer", "London, United Kingdom",
             BODY + " This role is hybrid. Visa sponsorship is available."),
        _job("remote", "Graduate Software Engineer", "", SHORT, job_url=REMOTE_URL,
             description_completeness="partial", company="VisionCo"),
    ]
    if independent_link:
        jobs[-1]["job_url_direct"] = DIRECT_URL
    worthy = {job["job_url"] for job in jobs[2:] if job["job_url"] != REMOTE_URL} | {DIRECT_URL}
    scores = {job["job_url"]: 0.96 - index * 0.02 for index, job in enumerate(jobs)}

    def embed(frame, *_args, **_kwargs):
        out = frame.copy()
        out["similarity"] = [
            (scores[url] if "computer vision models" in body else 0.15)
            for url, body in zip(out["job_url"], out["description"])
        ]
        return out.sort_values("similarity", ascending=False), dict.fromkeys(out["job_url"], [1.0])

    def fetch(url, _row, *, alternate=False):
        if url == REMOTE_URL:
            return PostingDescription(BODY, "verified", REMOTE_URL, employer_link=DIRECT_URL)
        if url == DIRECT_URL and alternate:
            return PostingDescription(BODY + " Work remotely from Palestine.", "verified", DIRECT_URL)
        raise AssertionError(f"Unexpected posting fetch: {url}")

    tracker = Mock()
    tracker.is_seen.return_value = False
    persist = Mock(return_value=5)
    verdict = Mock(return_value=json.dumps(VALID))
    feed_reader = Mock(side_effect=fetch)
    configs = {
        "_runs_used_today": Mock(return_value=0),
        "_insert_run": Mock(return_value=1),
        "_set_next_run": Mock(),
        "_build_preferences_provider": Mock(return_value=(lambda _row: "", "digest")),
        "_scrape_for_user": Mock(return_value=pd.DataFrame(jobs)),
        "load_blocked_companies": Mock(return_value=set()),
        "attach_similarity": Mock(side_effect=embed),
        "load_job_embedding_history": Mock(return_value={}),
        "_persist_job_results": persist,
        "save_job_embedding_history": Mock(),
        "create_feedback_token": Mock(return_value="fixture-token"),
        "send_email_transport": Mock(return_value=(True, None)),
        "_finalize_run": Mock(),
        "_flush_llm_usage": Mock(),
        "SupabaseJobTracker": Mock(return_value=tracker),
        "WILDCARD_COUNT": 0,
        "SIMILARITY_FLOOR": 0.30,
    }
    user = {
        "user_id": "fixture-user", "notification_email": "candidate@example.org",
        "cv_text": CV, "frequency_hours": 24, "paths": ["ai_ml"], "ai_eval_top_n": 5,
    }
    with ExitStack() as stack:
        stack.enter_context(patch.multiple(worker, **configs))
        stack.enter_context(patch.object(worker, "_discover_keys", side_effect=lambda name, *_: "mock" if name == "CEREBRAS_API_KEY" else ""))
        stack.enter_context(patch("pipeline.core_posting.fetch_posting_description", feed_reader))
        stack.enter_context(patch("pipeline.core_llm.call_llm_with_fallback", verdict))
        # Exercise the persistence boundary with all writes and delivery stubbed.
        worker._run_for_user(user, Mock(), worker._ApiCache(), dry_run=False)

    assert configs["_finalize_run"].call_args.kwargs["status"] == "success"
    confirmed, leads = persist.call_args.args[3:]
    urls = [row["verified_posting_url"] or row["job_url"] for row in confirmed.to_dict("records")]
    top_five = urls[:5]
    found = {DIRECT_URL if url == REMOTE_URL else url for url in top_five}
    return {
        "confirmed_top_five": len(top_five),
        "apply_worthy_top_five": len(worthy.intersection(found)),
        "eligible_missed_top_five": len(worthy - found),
        "review_leads": len(leads),
        "model_calls": verdict.call_count,
        "posting_reads": feed_reader.call_count,
        "direct_remote_link": DIRECT_URL in top_five,
        "sponsored_result": "https://example.org/jobs/international" in top_five,
    }


@patch("pipeline.source_access.permitted", new=lambda site: True)  # Simulated authorized broker
def test_replay_recovers_eligible_generic_remote_and_sponsored_roles_within_model_budget():
    metrics = replay()
    assert metrics["confirmed_top_five"] == metrics["apply_worthy_top_five"] == 5
    assert metrics["model_calls"] == 5
    assert metrics["posting_reads"] == 2  # The results reuse both prefetched pages.
    assert metrics["direct_remote_link"] and metrics["sponsored_result"]


def test_outage_preserves_independent_role_without_claiming_exclusive_jobs():
    exclusive = replay()
    assert exclusive["posting_reads"] == 0 and not exclusive["direct_remote_link"]
    direct = replay(independent_link=True)
    assert direct["posting_reads"] == 1 and direct["direct_remote_link"]
    assert direct["confirmed_top_five"] == direct["apply_worthy_top_five"] == direct["model_calls"] == 5
    assert direct["sponsored_result"]


def test_hard_blockers_require_profile_evidence_and_honor_alternatives():
    from pipeline.core_match import assess_match, mandatory_mismatch

    row = _job("degree", "Data Science Intern", "Amsterdam")
    masters = BODY + " You are enrolled in a Master's programme."
    assert mandatory_mismatch(row, masters, CV)
    for uncertain in ("Built Python projects.", CV + " Previously completed a master's degree."):
        assert not mandatory_mismatch(row, masters, uncertain)
    for body in (
        BODY + " You are enrolled in a Master's programme\nor a bachelor's programme.",
        BODY + " Currently pursuing a Master's programme is preferred.",
        BODY + " You'll work alongside colleagues currently pursuing a Master's programme.",
    ):
        assert not mandatory_mismatch(row, body, CV)
    rejected = assess_match(row, VALID.copy(), CV, masters, "entry")
    assert not rejected["is_valid"] and not rejected["review_lead"]
    internal = _job("internal", "ML Engineer (Internal applicants only)", "Nablus")
    assert mandatory_mismatch(internal, BODY, CV)
    assert not mandatory_mismatch(internal, BODY, CV + " Current employer: Example employer.")


def test_clearance_requirement_prioritizes_the_more_actionable_lead_over_a_higher_score():
    from pipeline.core_match import assess_match

    row = _job("review", "Computer Vision Engineer", "Remote")
    normal = assess_match(row, VALID.copy(), CV, BODY, "entry")
    restricted = BODY + " You must be able to obtain security clearance."
    clearance = assess_match(row, {**VALID, "tech_fit": 98}, CV, restricted, "entry")
    assert normal["review_lead"] and clearance["review_lead"]
    assert clearance["match_percentage"] > normal["match_percentage"]
    assert clearance["review_priority"] < normal["review_priority"]
    assert "security clearance" in clearance["gap_note"]


def test_prefetch_and_primary_allocation_have_disjoint_bounded_budgets():
    from pipeline.core_shortlist import enrich_shortlist_candidates, split_shortlist

    titles = ["ML Engineer", "ML Engineer", "ML Engineer", "Backend Engineer", "Data Engineer", "ML Engineer"]
    routes = ["local", "local", "remote", "international", "remote", "local"]
    paths = [("ai_ml",), ("ai_ml",), ("ai_ml",), ("backend",), ("data_engineering",), ("ai_ml",)]
    frame = pd.DataFrame([
        {"title": title, "hiring_route": route, "path_matches": match, "path_fit": True,
         "has_location_evidence": True, "_complete_source": False,
         "posting_key": f"https://example.org/jobs/{index}", "job_url": f"https://example.org/jobs/{index}"}
        for index, (title, route, match) in enumerate(zip(titles, routes, paths))
    ])
    with patch("pipeline.core_shortlist.resolve_posting_description", return_value=PostingDescription("", "missing")) as read:
        assert len(enrich_shortlist_candidates(frame, paths=(), cv_text=CV, cache={}, limit=2)) == len(frame)
    assert read.call_count == 2
    top, rest = split_shortlist(frame, 4, 0, ("ai_ml", "backend", "data_engineering"))
    assert set(top["hiring_route"]) == {"local", "remote", "international"}
    assert set(top["path_matches"]) == {("ai_ml",), ("backend",), ("data_engineering",)}
    assert len(top) == 4 and len(rest) == 2
    assert set(top["posting_key"]).isdisjoint(rest["posting_key"])


def test_verified_employer_application_requires_a_matching_job_on_an_approved_host():
    from pipeline.core_posting import parse_posting_page, resolve_posting_description

    row = _job("remote", "Graduate Software Engineer", "Remote", SHORT, job_url=REMOTE_URL,
               description_completeness="partial", company="VisionCo")
    redirect = "https://www.linkedin.com/redir/redirect?url=" + quote(DIRECT_URL, safe="")
    broken = "https://unapproved.example/jobs/701"
    listing = f'<h1>{row["title"]}</h1><div id="job-description">{BODY}</div>'
    listing += f'<a href="{broken}">Unrelated link</a><a class="apply-button" href="{redirect}">Apply</a>'
    broker = parse_posting_page(listing, REMOTE_URL, row)
    assert broker.employer_link == DIRECT_URL
    conflict = listing + '<a class="apply-button" href="https://boards.greenhouse.io/visionco/jobs/702">Apply</a>'
    assert not parse_posting_page(conflict, REMOTE_URL, row).employer_link
    assert not parse_posting_page(listing.replace(redirect, broken), REMOTE_URL, row).employer_link

    with patch("pipeline.core_posting.fetch_posting_description", side_effect=[broker, None]) as read:
        assert resolve_posting_description(row, {}, find_employer=True) == broker
    assert read.call_args.args[0] == DIRECT_URL and read.call_args.kwargs == {"alternate": True}


def test_required_enrollment_must_extend_to_first_possible_internship_start():
    from pipeline.core_match import mandatory_mismatch
    row = {"title": "Software Engineering Intern"}
    cv = "B.Sc. in Engineering, expected February 2028"
    role = "Must be in school until the end of internship program\nStart Date: June 1, 2028, August 2, 2028"
    assert mandatory_mismatch(row, role, cv)
    for uncertain in (cv.replace("February ", ""), cv.replace("February", "June"),
                      cv + "\nMaster's program from March 2028", "Graduating Feb 2028"):
        assert not mandatory_mismatch(row, role, uncertain)
    for alternative in (role.replace("June", "January"), role.replace("Must", "May"),
                        role.replace("Start Date", "Deadline"), role + "\nRecent graduates welcome"):
        assert not mandatory_mismatch(row, alternative, cv)
