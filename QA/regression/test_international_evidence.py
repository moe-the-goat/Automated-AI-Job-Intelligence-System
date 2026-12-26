"""Country evidence must come from the vacancy, even for strong CV matches."""
from pipeline.core_match import assess_match, classify_posting_location


def score(body, **changes):
    row = dict(title="Junior engineer", location="Remote, EMEA", job_url="https://example.org/jobs/7")
    row.update(changes)
    result = dict(is_valid=True, tech_fit=95, experience_fit=90, suspicious=False, scam=False,
                  cv_evidence="Built APIs in Python", role_evidence="Build APIs in Python")
    return assess_match(row, result, "Built APIs in Python.", "Build APIs in Python. " + body, "entry")


def test_explicit_eligible_country_on_same_remote_vacancy():
    for body in (
        "Eligible countries: Jordan, Palestinian Territory and Egypt.",
        "Eligible countries:\n- Jordan\n- Palestine\n- Egypt\n\nBenefits: insurance.",
        "Remote hiring locations: Jordan, State of Palestine and Egypt.",
        "This remote position is open to candidates from Palestine.",
        "This role is open to applicants residing in the West Bank.",
    ):
        match = score(body)
        assert match["is_valid"] and match["match_percentage"] == 93, (body, match["blockers"])
        assert "Palestine" in match["eligibility_note"]


def test_foreign_or_conflicting_country_list_overrides_global_labels():
    for body in (
        "Eligible countries: Jordan and Egypt.",
        "Eligible countries: Palestine, TX.",
        "Eligible countries: Jordan, Egypt and Palestine. We only hire in Germany.",
        "This position is open to candidates from Canada.",
        "This role is open to applicants from Palestine, subject to local authorization.",
        "Eligible countries: Jordan and Palestine. You must have the right to work in Canada.",
        "Eligible countries: Jordan and Palestine. Hiring is limited to selected countries.",
    ):
        assert not score(body, location="Remote", hiring_scope="Worldwide")["is_valid"], body


def test_no_remote_confirmation_from_marketing_or_relocation_invitations():
    for body in (
        "We serve customers in Palestine.",
        "Applications welcome from all time zones.",
        "This role is open to applicants from Palestine, TX.",
        "This role is open to applicants from Palestine, subject to local authorization.",
        "Eligible countries: Jordan and Egypt.\nCustomers:\n- Palestine",
    ):
        assert not score(body)["is_valid"], body
    row = dict(location="London")
    assert classify_posting_location(row, "International applicants are welcome.")[0] == "unknown"
    assert classify_posting_location(row, "International applicants are welcome. We sponsor visas.")[0] == "international"


def test_publisher_applicant_country_conflict_survives_body_invitation():
    row = dict(location="Remote", hiring_scope="YC applicant country: CA", title="Engineer (Remote, Global)")
    body = "Remote worldwide. This remote role is open to applicants from Palestine."
    assert classify_posting_location(row, body)[0] == "unknown"
