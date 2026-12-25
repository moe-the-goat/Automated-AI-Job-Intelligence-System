from contextlib import redirect_stdout
from io import StringIO
from unittest.mock import patch
from nacl.public import PrivateKey
import pandas as pd

from pipeline.preview_report import show_report, decode
from pipeline.core_match import assess_match


def test_all_gates_explain_the_same_decision():
    row = dict(title="Software Engineer", location="Remote", job_url="https://example.com/jobs/1",
               path_fit=False, type_fit=False)
    verdict = dict(is_valid=True, tech_fit=95, experience_fit=40, suspicious=False, scam=False)
    result = assess_match(row, verdict, "Built Python apps", "Develop Python apps", "entry")
    assert result["review_lead"] and not result["is_valid"]
    reasons = result["blockers"]
    for reason in ("Experience fit", "career path", "Employment type", "CV excerpt", "posting excerpt"):
        assert any(reason in x for x in reasons)
    assert result["eligibility_note"] in reasons


def test_report_round_trip_keeps_details_off_actions_logs():
    frame = pd.DataFrame([dict(title="Private job", company="Acme", job_url="https://example.org/jobs/7",
                               posting_key="job7", blockers=("Missing CV excerpt",), match_note="secret CV quote",
                               verdict_received=True, is_valid=False, review_lead=True, evaluation_failed=False,
                               match_percentage=90, tech_fit=90, experience_fit=90)])
    private = PrivateKey.generate()
    output = StringIO()
    with patch.dict("os.environ", GITHUB_ACTIONS="true", PREVIEW_PUBLIC_KEY=bytes(private.public_key).hex()):
        with redirect_stdout(output):
            show_report(frame, frame, min_match=95)
    log = output.getvalue()
    assert "Private job" not in log and "secret CV quote" not in log
    rows = decode(log.splitlines(), private)
    assert "Dashboard only" in rows[0]["delivery"]
    assert rows[0]["title"] == "Private job"
    assert rows[0]["blockers"] == ["Missing CV excerpt"]
    assert "secret CV quote" not in str(rows)
    with patch.dict("os.environ", GITHUB_ACTIONS="true", PREVIEW_PUBLIC_KEY=""):
        out = StringIO()
        with redirect_stdout(out):
            show_report(frame, frame)
        assert "Private job" not in out.getvalue()


def test_team_scope_is_not_a_mandatory_candidate_requirement():
    from pipeline.core_match import assess_match
    row = dict(location="Remote", hiring_scope="Worldwide", job_url="https://example.org/jobs/1")
    quote = "work from the lowest levels of Linux to desktop applications"
    result = dict(is_valid=True, tech_fit=60, experience_fit=70, suspicious=False, scam=False,
                  role_evidence="Develop Python services", gap_evidence=quote)
    body = "We " + quote + ". Develop Python services."
    cv = "Built Python services"
    incomplete = assess_match(row, dict(result), cv, body, "entry")
    assert not incomplete["is_valid"] and not incomplete["gap_note"]
    assert incomplete["blockers"] == ("Missing or unverifiable CV excerpt",)
    result["cv_evidence"] = cv
    assert assess_match(row, dict(result), cv, body, "entry")["is_valid"]
    for requirement in ("You must " + quote, "We require you to " + quote,
                        "We " + quote + " and require expertise in firmware",
                        "We " + quote + ". You must " + quote):
        checked = assess_match(row, dict(result), cv, requirement + ". Develop Python services.", "entry")
        assert checked["gap_note"] and not checked["is_valid"]
