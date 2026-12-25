"""Paired controls for explicit location, experience, and evidence gates."""
from pipeline.core_match import assess_match, classify_posting_location, experience_gap

ROW = dict(title="Backend Developer", job_url="https://example.org/1", location="Remote",
           hiring_scope="Worldwide")
CV = "Built services with Python and PostgreSQL."
ROLE = "Develop APIs using Python and PostgreSQL."


def score(extra="", cv=CV, gap="", **changes):
    result = dict(is_valid=True, tech_fit=90, experience_fit=85, suspicious=False, scam=False,
                  role_evidence=ROLE, cv_evidence="Python and PostgreSQL", gap_evidence=gap)
    return assess_match({**ROW, **changes}, result, cv, ROLE + " " + extra, "entry")


def test_finite_hiring_countries_and_employer_footprint():
    heading = "We are currently able to hire in the following: US States : Ohio, Idaho. Countries: "
    for countries in ("Brazil, Kenya*, Morocco and the United Kingdom.", "Canada, Germany, India."):
        result = score(heading + countries)
        assert not result["is_valid"] and not result["review_lead"]
    assert score(heading + "Brazil, Palestine and the United Kingdom.")["is_valid"]
    assert score("Our team currently lives in Canada and India.")["is_valid"]
    assert not score(location="Canada; Singapore; Hong Kong")["is_valid"]
    assert not score(location="Home based - Americas")["is_valid"]
    assert classify_posting_location(
        dict(location="Canada; Singapore; Hong Kong", is_remote=True), home_country="Canada",
    )[0] == "eligible"
    assert not score(location="Remote, MENA")["is_valid"]
    assert score(location="Remote, MENA", extra="Work remotely from Palestine.")["is_valid"]


def test_relocation_is_not_automatically_worldwide_or_visa_sponsorship():
    for clause in ("Are you currently based in Bangalore or open to relocate?",
                   "You must relocate to Berlin.", "Relocation to Canada is required."):
        r = score(clause)
        assert not r["is_valid"] and r["review_lead"]
        assert score(clause + " We offer visa sponsorship.")["logistics_fit"] == 75
    assert score("Relocation to Berlin is optional.")["is_valid"]
    assert score("Relocation to Berlin is not required.")["is_valid"]


def test_worldwide_employer_label_is_evidence_unless_contradicted():
    row = dict(location="Home based - Worldwide", source="ats_canonical")
    assert classify_posting_location(row)[0] == "eligible"
    assert classify_posting_location(row, "You must live in Canada.")[0] == "excluded"
    assert classify_posting_location(dict(row, location_is_inferred=True))[0] == "unknown"


def test_minima_are_bound_to_the_correct_requirement():
    for clause in ("Three years of experience, Docker preferred.",
                   "Python preferred, minimum two years of work experience.",
                   "Three to five years of experience.",
                   "Two years of experience required but Go is optional.",
                   "At least one year of post-graduate working experience, Docker preferred."):
        assert experience_gap(clause, "entry"), clause
        r = score(clause)
        assert r["review_lead"] and not r["is_valid"]
        assert not experience_gap(clause, "mid")
    for clause in ("Up to three years of experience.", "Two years of experience preferred.",
                   "No more than two years of experience.", "Zero to two years of experience.",
                   "Two years of experience not required.", "Optional: three years of experience."):
        assert score(clause)["is_valid"], clause


def test_screening_and_third_party_claims():
    sap = "Successful candidates might be required to undergo a background verification with an external vendor."
    assert score(sap, gap=sap)["is_valid"]
    assert score("Background verification checks by an external vendor.",
                 gap="Background verification checks by an external vendor")["is_valid"]
    assert not score("Active security clearance required.", gap="Active security clearance required")["is_valid"]
    assert not score(cv="My colleagues built services with Python and PostgreSQL.")["has_cv_evidence"]
    assert score(cv="My colleagues used Ruby.\n" + CV)["has_cv_evidence"]



def test_secondary_locations_are_not_exhaustive():
    row = dict(location="Remote", secondary_locations=["London", "Bangalore, India"])
    claim = "Work from anywhere in the world."
    assert classify_posting_location(row, claim)[0] == "unknown"
    assert classify_posting_location(row, "Work remotely from Palestine.")[0] == "eligible"
    assert classify_posting_location(dict(row, secondary_locations=["Palestine"]), claim)[0] == "eligible"
    assert classify_posting_location(dict(row, secondary_locations=[]), claim)[0] == "eligible"
    assert classify_posting_location(dict(row, hiring_scope="Worldwide"), claim)[0] == "eligible"
