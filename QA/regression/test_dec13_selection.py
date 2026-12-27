"""Offline paired controls for the December run audit."""
from unittest.mock import patch
from pipeline.core_match import classify_posting_location, assess_match, experience_gap
from pipeline.core_posting import PostingDescription
from pipeline.core_ai import _prepare_posting, _score_posting
from pipeline.core_shortlist import split_shortlist
from multi_user_runner import _prepare_candidates
import pandas as pd


ROW = dict(title="Software Engineer", company="Acme", location="Remote",
           job_url="https://example.org/job/42", hiring_scope="Worldwide")
VERDICT = dict(is_valid=True, tech_fit=90, experience_fit=85, suspicious=False, scam=False,
               role_evidence="Build Python APIs", cv_evidence="Developed Python APIs")
CV = "Developed Python APIs in a research lab."
BODY = "Build Python APIs and maintain backend services for a distributed payments platform."


def test_explicit_restrictions_override_broad_metadata():
    for clause in (
        "You must be authorized to work in the U.S.",
        "This role is open to US residents only.",
        "Remote worldwide. Remote within Canada only.",
        "US citizenship required.",
        "Applicants must reside in Belgium.",
        "Candidates must be based in Germany at the time of application.",
        "Remote worldwide except Canada, Palestine and Japan.",
    ):
        state = classify_posting_location(ROW, BODY + " " + clause)[0]
        assert state == "excluded", (clause, state)


def test_foreign_location_is_not_proof_of_a_lock():
    for loc in ("Antwerp, Belgium", "Cairo, Egypt"):
        assert classify_posting_location(dict(ROW, location=loc, hiring_scope=""), BODY)[0] == "unknown"
    for clause in ("Our customers are in Canada.", "US citizenship is not required.",
                   "Our offices are in Germany.", "No visa sponsorship is available."):
        assert classify_posting_location(ROW, BODY + " " + clause)[0] == "eligible"


def test_worldwide_label_without_scope_and_with_remote_flag():
    row = dict(ROW, location="Worldwide", hiring_scope="", is_remote=True)
    assert classify_posting_location(row, BODY)[0] == "eligible"


def test_role_specific_local_restriction_is_positive():
    assert classify_posting_location(dict(ROW, hiring_scope=""), "Applicants must be based in Palestine.")[0] == "eligible"


def test_location_must_not_confuse_a_us_city_with_palestine():
    for loc in ("Palestine, TX", "Palestine, Texas", "East Palestine, Ohio"):
        assert classify_posting_location(dict(ROW, hiring_scope="", location=loc), BODY)[0] != "eligible", loc


def test_remote_lists_and_negated_remote_promises():
    row = dict(ROW, hiring_scope="")
    assert classify_posting_location(row, "Remote in the U.S. or Palestine.")[0] == "eligible"
    assert classify_posting_location(ROW, "Remote in the U.S. or Canada.")[0] == "excluded"
    assert classify_posting_location(ROW, "We do not hire remotely from any country.")[0] != "eligible"
    assert classify_posting_location(row, "This role is based in Palestine, Texas.")[0] != "eligible"


def test_cached_missing_body_does_not_take_a_shortlist_slot():
    from pipeline.core_shortlist import enrich_shortlist_candidates, evaluable_candidates
    frame = _prepare_candidates(pd.DataFrame([ROW]), {}, "entry")
    with patch("pipeline.core_shortlist.resolve_posting_description", return_value=PostingDescription("", "missing")) as fetch:
        checked = enrich_shortlist_candidates(frame, [], CV, {})
        assert evaluable_candidates(checked).empty
        assert len(evaluable_candidates(pd.concat([checked, frame]))) == 1
        fetch.assert_called_once()


def test_generic_words_cannot_confirm_cv_fit():
    for a, b in (("Design reliable systems", "Maintain existing systems"),
                 ("At least 2 years of experience", "Over 2 years of experience"),
                 ("Develop modern web applications", "Build web applications")):
        score = assess_match(ROW, dict(VERDICT, role_evidence=a, cv_evidence=b), b, a, "mid")
        assert not score["has_cv_evidence"] and not score["is_valid"], (a, b)


def test_optional_experience_and_unrelated_preference_are_distinct():
    assert not experience_gap("Optional: 3 years of experience in research.", "entry")
    assert experience_gap("Python preferred. 3 years of experience required.", "entry")


def test_verified_duties_can_recover_path_after_prefetch():
    frame = _prepare_candidates(pd.DataFrame([dict(ROW, title="Developer")]), {"paths": ["backend"]}, "entry")
    assert not frame.iloc[0]["path_fit"]
    with patch("pipeline.core_ai.resolve_posting_description", return_value=PostingDescription(BODY, "verified")):
        row, body, skip = _prepare_posting(frame.iloc[0], "entry", {}, CV)
        assert skip is None
        assert _score_posting(row, dict(VERDICT), CV, body, "entry")["is_valid"]


def test_selected_path_precedes_off_path_padding_after_route_reserve():
    frame = pd.DataFrame([
        dict(title="Wrong path", path_fit=False, path_matches=(), hiring_route="local", has_location_evidence=True),
        dict(title="Backend", path_fit=True, path_matches=("backend",), hiring_route="", has_location_evidence=False),
        dict(title="Backend 2", path_fit=True, path_matches=("backend",), hiring_route="", has_location_evidence=False),
    ])
    top, _ = split_shortlist(frame, 2, 0, ["backend"])
    assert list(top.title) == ["Backend", "Backend 2"], list(top.title)


def test_multiple_roles_on_one_careers_page_keep_separate_history():
    from pipeline.core_filter import apply_pipeline_filters
    from multi_user_runner import _jobs_to_rows
    page = dict(ROW, source="careers_page", location="Nablus", hiring_scope="", description=BODY)
    rows = pd.DataFrame([page, dict(page, title="Frontend Engineer"), dict(page, title=" Software  Engineer ")])
    prepared = _prepare_candidates(rows, {}, "entry")
    assert len(prepared) == 2, list(prepared.title)
    public = _jobs_to_rows(prepared, 1, "u", ai_evaluated=False)
    assert all(row["job_url"] == ROW["job_url"] for row in public)
    class Tracker:
        def is_seen(self, key):
            return key == prepared.iloc[0].posting_key
    remaining = apply_pipeline_filters(rows, Tracker(), local=True, preserve_postings=True)
    assert list(remaining.title) == ["Frontend Engineer"]


@patch("pipeline.source_access.permitted", new=lambda site: True)  # Mock adapter only
def test_shared_jobs_board_does_not_inherit_the_searched_employer():
    from pipeline.core_local_sources import ddg_search_for_jobs
    from pipeline.url_validation import is_specific_job_url_like
    assert not is_specific_job_url_like("https://harri.com/jobs/location/51.5073509,-0.127758,London")
    hits = [{"title":"Assistant - Jobs.ps","body":"Another employer","href":"https://www.jobs.ps/en/jobs/assistant-70305"}]
    with patch("pipeline.core_websearch.web_search", side_effect=[[], hits]), patch("time.sleep"):
        assert not ddg_search_for_jobs("Inab Technologies", "jobs.ps")
    with patch("pipeline.core_websearch.web_search", side_effect=[[], [dict(hits[0],body="Inab Technologies is hiring")]]), patch("time.sleep"):
        assert len(ddg_search_for_jobs("Inab Technologies", "jobs.ps")) == 1


def test_reappearing_job_extends_seen_window_after_delivery():
    from unittest.mock import MagicMock
    from pipeline.core_supabase import SupabaseJobTracker
    client = MagicMock()
    tracker = SupabaseJobTracker("u", client=client)
    tracker.mark_seen(ROW["job_url"])
    tracker.save()
    call = client.table.return_value.upsert.call_args
    assert not call.kwargs.get("ignore_duplicates") and call.args[0][0]["evaluated_at"]
