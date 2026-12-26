"""An old review must earn fresh consideration without resetting seen history."""
from types import SimpleNamespace
from unittest.mock import Mock

import pandas as pd

from pipeline.lead_recheck import eligible_rechecks, suppress_repeated_leads
from pipeline.open_role_turns import fingerprint
from QA.regression.test_verified_match_digest import BASE, CV, DESCRIPTION


ROLE = dict(BASE, source="ats_example", still_hiring=True, description_completeness="full",
            location="Worldwide", hiring_scope="Worldwide",
            description=DESCRIPTION + " The team is hiring junior developers working remotely worldwide.")
URL = ROLE["job_url"]
LEAD = dict(BASE, id=2, run_id=8, ai_evaluated=False, is_valid=None, logistics_fit=100,
            tech_fit=85, experience_fit=80, pre_flagged_low_quality=False, suspicious=False,
            ai_verdict="Still hiring · Listed by employer · date unknown\n"
                       "The posting advertises worldwide remote work.\nThe CV fit needs a closer look.")
TURN = dict(run_id=8, scored=[fingerprint(ROLE)])


def recheck(cv=CV, role=ROLE, leads=None, turns=None, feedback=(), bookmarks=()):
    records = dict(job_results=[LEAD] if leads is None else leads,
                   open_role_turns=[TURN] if turns is None else turns, feedback=feedback, bookmarks=bookmarks)
    queries = []

    def table(name):
        query = Mock()
        queries.append(query)
        for method in ("select", "eq", "gte", "order", "limit", "in_"):
            getattr(query, method).return_value = query
        query.execute.return_value = SimpleNamespace(data=records[name])
        return query

    tracker = Mock()
    tracker.is_seen.return_value = True
    keys = eligible_rechecks(SimpleNamespace(table=table), dict(user_id="u", cv_text=cv),
                              pd.DataFrame([role]), tracker, "entry")
    for query in queries:
        query.eq.assert_any_call("user_id", "u")
    return keys


def test_recheck_needs_new_proof_and_the_same_live_posting():
    assert recheck() == {URL}
    assert not recheck(cv="Built Python services.")
    assert not recheck(role=dict(ROLE, description=ROLE["description"] + " Offer closed."))
    assert not recheck(turns=[TURN, dict(TURN, run_id=9)])
    assert not recheck(turns=[])
    assert not recheck(turns=[TURN] + [dict(run_id=i, scored=[]) for i in range(90)])
    assert not recheck(role=dict(ROLE, job_url_direct="https://example.org/another"))
    assert not recheck(role=dict(ROLE, description_completeness="partial"))
    assert recheck(leads=[dict(LEAD, ai_verdict=LEAD["ai_verdict"].replace(
        "The CV fit needs a closer look.", "Missing or unverifiable CV excerpt."))]) == {URL}
    for changes in (dict(ai_evaluated=True, is_valid=True), dict(logistics_fit=0),
                    dict(experience_fit=54), dict(ai_verdict="CV: “Python” · Role: “Python”"),
                    dict(suspicious=True)):
        assert not recheck(leads=[dict(LEAD, **changes)])


def test_recheck_respects_past_delivery_and_personal_decisions():
    assert not recheck(leads=[LEAD, dict(LEAD, id=1, ai_evaluated=True, is_valid=True)])
    assert not recheck(feedback=[dict(job_result_id=2, job_url=URL)])
    assert not recheck(feedback=[dict(job_result_id=None, job_url=URL + "?utm_medium=weekly")])
    assert not recheck(bookmarks=[dict(job_result_id=2)])
    scored = pd.DataFrame([dict(posting_key=URL, review_lead=True, is_valid=False),
                           dict(posting_key="new", review_lead=True, is_valid=False),
                           dict(posting_key="confirmed", review_lead=False, is_valid=True)])
    suppress_repeated_leads(scored, {URL, "confirmed"})
    assert scored.review_lead.tolist() == [False, True, False]
    assert scored.is_valid.tolist() == [False, False, True]
