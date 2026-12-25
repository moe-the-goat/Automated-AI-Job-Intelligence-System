"""Regional hiring is useful in discovery, never proof of a particular country."""
import pandas as pd

from pipeline.core_match import classify_posting_location
from pipeline.core_shortlist import shortlist_metadata, split_shortlist


def test_remote_hiring_region_is_a_country_check_not_a_confirmation():
    for row, region in (
        (dict(source="ats_canonical", location="Home based - EMEA"), "EMEA"),
        (dict(location="Home Based - Americas; Home based - EMEA"), "EMEA"),
        (dict(location="Remote, EMEA"), "EMEA"),
        (dict(location="Middle East", is_remote=True), "Middle East"),
        (dict(location="Remote", hiring_scope="MENA"), "MENA"),
        (dict(location="Remote", title="Developer (Remote - EMEA)"), "EMEA"),
        (dict(description="This role is remote in the Middle East."), "Middle East"),
        (dict(location="Remote", description="Candidates must be based in EMEA."), "EMEA"),
    ):
        state, note, route = classify_posting_location(row)
        assert (state, route) == ("unknown", "regional"), (row, state, route)
        assert region in note and "Palestine" in note
        if row.get("source") == "ats_canonical":
            assert "employer" in note.lower()


def test_market_or_timezone_is_not_a_hiring_area():
    for row in (
        dict(location="EMEA"),
        dict(title="EMEA account manager", location="Remote"),
        dict(location="Remote (EMEA timezone)"),
        dict(location="Remote", description="We serve customers in the Middle East."),
        dict(location="Remote, EMEA", location_is_inferred=True),
        dict(location="Remote, EMEA", description="This is not a remote position."),
        dict(location="Remote, EMEA", description="Hiring in selected countries."),
        dict(location="Remote, EMEA", description="You must have the right to work in South Africa."),
        dict(location="Remote, EMEA", description="Remote within France only."),
        dict(location="Remote, EMEA", description="This role is based in the UK."),
        dict(location="Remote, EMEA", description="We do not hire candidates based in Palestine."),
        dict(location="Remote, EMEA", description="Location: Remote - US only."),
        dict(location="Remote, EMEA", description="This role is hybrid."),
        dict(location="Remote, EMEA", hiring_scope="US"),
    ):
        state, _, route = classify_posting_location(row)
        assert state in {"excluded", "unknown"} and not route, (row, state, route)
    assert not classify_posting_location(dict(location="Remote, MENA"), home_country="Canada")[2]


def test_country_evidence_wins_and_broad_claim_does_not_override_region():
    row = dict(location="Home based - EMEA")
    assert classify_posting_location(row, "Work remotely from Palestine.")[0] == "eligible"
    assert classify_posting_location(row, "Work from anywhere in the world.")[0] == "unknown"
    assert classify_posting_location(dict(location="Remote", hiring_scope="Worldwide"),
                                     "Remote within EMEA.")[0] == "unknown"


def test_regional_leads_fill_slots_after_verified_roles_before_unknowns_in_both_passes():
    paths = ["backend"]
    rows = []
    for location in ("Remote", "Remote, EMEA", "Home based - EMEA", "Ramallah", "Remote (Worldwide)"):
        row = dict(location=location, title="Backend Engineer", _complete_source=True, type_fit=True)
        rows.append(dict(row, **shortlist_metadata(row, paths, "")))
    top, rest = split_shortlist(pd.DataFrame(rows), 3, 0, paths)
    assert list(top.hiring_route) == ["local", "remote", "regional"]
    assert list(rest.hiring_route) == ["regional", ""]
    assert list(top.has_location_evidence) == [True, True, False]


def test_employer_evidence_requires_same_board_and_specific_remote_statement():
    from pipeline.core_search import _palestine_hiring_signals
    role = dict(job_url="https://himalayas.app/companies/one/jobs/junior", source="himalayas",
                company="Example", hiring_scope="", location="Remote", is_remote=True)
    other = dict(role, job_url="https://himalayas.app/companies/one/jobs/other", hiring_scope="Palestine, Canada")
    body = "Location: We have remote roles open in every time zone."
    linked = _palestine_hiring_signals([role.copy(), other]).iloc[0]
    assert classify_posting_location(linked, body)[::2] == ("unknown", "regional")
    assert not classify_posting_location(linked, "Our team spans all time zones.")[2]
    assert not classify_posting_location(linked, body + " Must reside in Canada.")[2]
    for bad in [dict(other, company="Another"), dict(other, hiring_scope="Worldwide"),
                dict(other, job_url=other["job_url"].replace("/one/", "/two/"))]:
        row = _palestine_hiring_signals([role.copy(), bad]).iloc[0]
        assert not classify_posting_location(row, body)[2]


def test_arabic_programmer_needs_duties_to_match_backend():
    from pipeline.core_shortlist import candidate_path_matches
    assert not candidate_path_matches("مبرمج", "", ["backend"])
    assert candidate_path_matches("مبرمج", "كتابة الشيفرة للبرامج والعمل على قواعد المعلومات", ["backend"])
    assert candidate_path_matches("مهندس الذكاء الاصطناعي", "", ["ai_ml"])
