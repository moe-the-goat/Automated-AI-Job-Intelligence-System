import pandas as pd

from multi_user_runner import _prepare_candidates, _mobility_answers
from pipeline.review_work import records
from pipeline.core_match import _travel_answer, mandatory_mismatch, classify_posting_location
from QA.regression.test_quality_funnel import job, BODY


def test_preferences_filter_only_confirmed_conflicts():
    travel = "Willing to travel for onsite deployments"
    item = dict(job(12, True), description=BODY + "\n" + travel)
    def prepare(**answers):
        return _prepare_candidates(pd.DataFrame([item]), answers, "entry")
    assert prepare(willing_to_travel=False).empty
    assert not prepare().empty
    row = prepare(willing_to_travel=True).to_dict("records")[0]
    assert _travel_answer(row, travel, item["description"])
    checkpoint = records(pd.DataFrame([row]))[0]
    assert "willing_to_travel" not in checkpoint
    checkpoint.update(_mobility_answers({"willing_to_travel": True}))
    assert _travel_answer(checkpoint, travel, item["description"])
    assert _mobility_answers({"willing_to_travel": "false"})["willing_to_travel"] is None
    assert not _travel_answer({}, travel, travel)
    assert not _travel_answer(row, travel, travel + " up to 80%")
    assert not mandatory_mismatch(dict(willing_to_travel=False), "No travel is required.", "")
    assert mandatory_mismatch(dict(willing_to_relocate=False), "You must relocate to Berlin.", "")


def test_conditional_sponsorship_does_not_satisfy_explicit_need():
    row = dict(location="London, United Kingdom", needs_visa_sponsorship=True)
    assert classify_posting_location(row, "Relocation support and visa sponsorship where applicable")[0] != "international"
    assert classify_posting_location(row, "We offer visa sponsorship.")[0] == "international"
    assert classify_posting_location(dict(row, needs_visa_sponsorship=False), "We do not sponsor visas.")[0] != "international"
