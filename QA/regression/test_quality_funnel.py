"""From discovery to actual delivery, with no network or account data."""
from unittest.mock import patch

import pandas as pd

from multi_user_runner import _prepare_candidates
from pipeline.core_posting import PostingDescription
from pipeline.funnel import Funnel, before_ranking, digest_leads

BODY = "Build Python APIs and PostgreSQL services for teams deploying machine learning models in production."


def job(i, complete=False):
    return dict(title="Junior Backend Engineer", company=f"Company {i}", origin="global",
                location="Remote", site="linkedin", job_url=f"https://www.linkedin.com/jobs/view/{i}",
                description=BODY if complete else "", description_completeness="full" if complete else "")


@patch("pipeline.source_access.permitted", new=lambda site: True)  # Mock adapter only
def test_only_full_usable_postings_compete_for_embedding():
    rows = _prepare_candidates(pd.DataFrame([job(1), job(2), job(3), job(4, True)]),
                               {"paths": ["backend"]}, "entry")
    def resolve(url, row, **kw):
        if url.endswith("1"):
            return PostingDescription(BODY, "verified", url, hiring_scope="Worldwide")
        if url.endswith("2"):
            return PostingDescription(BODY + " Applicants must live in Canada.", "verified", url)
    audit = Funnel()
    with patch("pipeline.core_posting.fetch_posting_description", side_effect=resolve):
        pool = before_ranking(rows, ["backend"], "Built Python APIs", "entry", {}, audit, limit=3)
    assert set(pool.company) == {"Company 1", "Company 4"}
    assert pool.loc[pool.company.eq("Company 1"), "has_location_evidence"].item()
    assert audit.counts["linkedin"]["recovered"] == 2
    assert audit.counts["linkedin"]["missing"] == 1


def test_only_verified_regional_leads_without_other_gaps_can_reach_email():
    row = dict(has_cv_evidence=True, hiring_route="regional", path_fit=True, type_fit=True,
               gap_note="", experience_fit=75, match_percentage=93, description_quality="verified")
    rows = pd.DataFrame([dict(row, **change) for change in (
        {"has_cv_evidence": False}, {"gap_note": "3+ years"}, {"path_fit": False},
        {"hiring_route": ""}, {"type_fit": False}, {"experience_fit": 40},
        {"description_quality": "partial"}, {"match_percentage": 65}, {}, {}, {})])
    assert list(digest_leads(rows, 80).index) == [8, 9]
    assert len(rows) == 11


def test_quality_benchmark():
    from QA.quality_benchmark import run
    outcomes = run()
    assert len(outcomes) >= 12
    assert all(expected == actual for _, expected, actual in outcomes), outcomes


def test_encrypted_report_retains_delivery_and_source_counts():
    import io
    import os
    from contextlib import redirect_stdout
    from pipeline.preview_report import PrivateKey, decode, decode_report, show_report
    key = PrivateKey.generate()
    output = io.StringIO()
    audit = Funnel()
    scored = pd.DataFrame([dict(job(1), posting_key="one", verdict_received=True,
                                is_valid=False, review_lead=True, tech_fit=90,
                                experience_fit=78, match_percentage=85)])
    audit.stage(scored, "selected")
    with patch.dict(os.environ, GITHUB_ACTIONS="true", PREVIEW_PUBLIC_KEY=bytes(key.public_key).hex()), redirect_stdout(output):
        show_report(scored, scored, email_keys=set(), funnel=audit)
    lines = output.getvalue().splitlines()
    assert all("Company 1" not in line for line in lines)
    result = decode_report(lines, key)
    assert result["sources"]["linkedin"]["selected"] == 1
    assert result["rows"] == decode(lines, key)
    assert result["rows"][0]["delivery"].startswith("Dashboard only")


def test_promising_employers_get_a_turn_before_repeat_listings():
    from pipeline.retrieval import select_open_roles
    rows = [dict(job(i, True), still_hiring=True, _complete_source=True, type_fit=True,
                 company="One" if i else "Two", source="ats_ashby", path_fit=True,
                 has_location_evidence=True, listed_date="2026-01-01") for i in range(22)]
    shortlist = select_open_roles(pd.DataFrame(rows), BODY, "entry")
    assert len(shortlist) == 20
    assert set(shortlist.head(2).company) == {"One", "Two"}


@patch("pipeline.source_access.permitted", new=lambda site: True)  # Mock adapter only
def test_partial_collection_is_accounted_for_when_probes_run_out():
    frame = _prepare_candidates(pd.DataFrame([job(1), job(2), job(3)]),
                                {"paths": ["backend"]}, "entry")
    audit = Funnel()
    with patch("pipeline.funnel.resolve_posting_description", return_value=PostingDescription("", "missing")):
        result = before_ranking(frame, ["backend"], BODY, "entry", {}, audit, limit=1)
    assert result.empty
    assert audit.counts["linkedin"] == {"probed": 1, "missing": 1, "deferred": 2, "deferred_limit": 2}
