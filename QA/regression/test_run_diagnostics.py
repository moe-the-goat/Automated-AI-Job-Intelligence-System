import pandas as pd

from pipeline.funnel import Funnel
from QA.analysis.compare_sources import compare
from QA.regression.test_compare_sources import row, snapshot


def test_daily_supply_deduplicates_observations_without_assuming_unjudged_hits():
    data = snapshot([row(1, confirmed=True), row(2, confirmed=None)], 1)
    day = data["profiles"][0]["days"][0]
    data["span"] = 2
    data["profiles"][0]["days"].insert(0, dict(day, sequence=1))
    report = compare(data)["profiles"][0]
    assert report["missing_days"] == ["2026-01-02"]
    assert report["normal"]["calendar"] == [
        dict(day="2026-01-01", known_fresh_supply=2, known_fresh_confirmed=1, known_shortfall=1)]
    assert report["normal"]["days"][0]["known_hits_at"]["7"] == 2


def test_multi_blocked_lead_counted_once_without_excerpts():
    frame = pd.DataFrame([dict(source="board", posting_key="private", verdict_received=True,
                               review_lead=True, logistics_fit=0, has_cv_evidence=False)] * 2)
    audit = Funnel()
    audit.outcomes(frame, frame.head(1), frame.head(0))
    assert audit.summary() == dict(deferred=0, dashboard_only=1, unscored=0, gap_evidence=1)
    assert audit.counts["board"] == dict(out_duplicate=1, out_review=1, gap_evidence=1,
                                         gap_location=1, dashboard_only=1)


def test_chronological_replay_spends_retries_once_and_reopens_unjudged_roles():
    rows = [row(i, confirmed=True, _no_known_gap=True) for i in range(60)]
    data = snapshot(rows, 2)
    data.update(budget=35, wildcards=5, secondary=25, chronological=True,
                omit_one_at_a_time=["ats_ashby"])
    data["profiles"][0]["days"][0]["protected_retries"] = 21
    profile = compare(data)["profiles"][0]
    first, second = profile["normal"]["days"]
    assert first["selected"] == 39 and first["secondary_selected"] == 4
    assert second["selected"] == 21 and second["already_seen"] == 39
    assert profile["without_source"][0]["days"][0]["observations"] == 0
    rows[0]["confirmed"] = None
    data["profiles"][0]["days"][0]["protected_retries"] = 0
    second = compare(data)["profiles"][0]["normal"]["days"][1]
    assert second["already_seen"] == 59 and second["selected_without_verdict"] == 1


def test_linkedin_redirect_is_not_an_independent_observation():
    data = snapshot([row(1, verified_posting_url="https://de.linkedin.com/jobs/view/1234")], 1)
    assert compare(data)["profiles"][0]["without_linkedin"]["days"][0]["observations"] == 0
