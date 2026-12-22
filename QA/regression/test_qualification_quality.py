"""High model scores must not hide eligibility or concrete qualification gaps."""
from pipeline.core_match import assess_match, classify_posting_location, experience_gap

ROLE = "Develop software services using Python and SQL."
CV = "Built Python and SQL services during an internship."
ROW = dict(title="Junior Developer", location="Berlin", job_url="https://example.org/jobs/42")
VISA = "We can sponsor visas for eligible candidates."


def check(extra, cv=CV, gap="", level="entry"):
    result = dict(is_valid=True, tech_fit=98, experience_fit=91, suspicious=False, scam=False,
                  role_evidence=ROLE, cv_evidence=CV, gap_evidence=gap)
    return assess_match(ROW, result, cv, ROLE + " " + VISA + " " + extra, level)


def test_role_level_sponsorship_accepts_plural_but_checks_restrictions():
    assert classify_posting_location(ROW, VISA)[0] == "international"
    assert classify_posting_location(ROW, "We will sponsor work visas.")[0] == "international"
    for offer in ("Relocation support and visa sponsorship, handled properly.",
                  "With UK Skilled Worker visa sponsorship and support for Global Talent applications.",
                  "Hybrid office policy, with visa sponsorship available."):
        assert classify_posting_location(ROW, offer)[0] == "international"
    for body in ("Visa and relocation support.", "We cannot provide relocation support and visa sponsorship.",
                 "We can sponsor visas for specific nationalities.", "We can sponsor visas if you are a resident.",
                 "We cannot sponsor visas.", "Ask whether we can sponsor visas.",
                 "We can sponsor visas for other positions.", "We can sponsor visas only for existing staff.",
                 VISA + " You must already have the right to work in Germany.",
                 VISA + " No visa sponsorship.", "We can sponsor visas for selected roles."):
        assert classify_posting_location(ROW, body)[0] not in ("eligible", "international"), body


def test_numeric_qualification_overrides_a_model_that_ignored_one_year_minimum():
    for clause in ("1+ year professional experience in Python development with either Flask or Django.",
                   "One year of commercial experience with Flask.",
                   "1+ years of full-time industry experience using Django.",
                   "Minimum 1 year of professional Python experience.",
                   "Experience: 3+ Years.", "At least 1 year of experience in a similar role.",
                   "One year of experience is mandatory.", "3+ years of hands-on Python experience."):
        verdict = check(clause)
        assert verdict["review_lead"] and not verdict["is_valid"], clause
        assert verdict["experience_fit"] < 55 and verdict["match_percentage"] < 85
        assert verdict["gap_note"] and verdict["logistics_fit"] == 75
        assert not experience_gap(clause, "mid")
    assert check("Required qualifications: 3+ Years", gap="3+ Years")["experience_fit"] < 55
    assert check("1 year of professional experience with Flask.",
                 CV + "\n2 years of professional experience with Flask.")["is_valid"]
    for extra in ("Skills: Flask.", "2 years of professional experience with Java.",
                  "Never had 2 years of professional experience with Flask."):
        assert not check("1 year of professional experience with Flask.", CV + "\n" + extra)["is_valid"]


def test_training_and_explicit_graduate_exceptions_are_not_hard_minima():
    for clause in ("1 year internship programme.", "0–2 years of professional experience.",
                   "Preferred qualifications: 3 years of professional experience.",
                   "1 year of professional experience preferred.",
                   "2 years of experience or equivalent academic projects.",
                   "2 years of experience or a recent graduate.",
                   "1–2 years of professional experience; recent graduates with projects are welcome.",
                   "We have been in business for 3+ years."):
        assert check(clause)["is_valid"], clause
    assert not check("Recent graduates are welcome. Minimum 3 years of professional experience.")["is_valid"]
    assert not check("Preferred qualifications: Docker. Required skills: 3 years of experience.")["is_valid"]


def test_an_explicit_missing_skill_can_block_without_a_model_gap():
    for clause in ("You must know Django.", "Applicants must be proficient in Django or Flask.",
                   "Experience with Django is required."):
        result = check(clause)
        assert result["review_lead"] and not result["is_valid"] and "Django" in result["gap_note"]
    assert check("You must know Django or Python.")["is_valid"]
    assert check("Experience with Django is not required.")["is_valid"]
    assert check("You must know Python and SQL.")["is_valid"]
    assert check("You must know Python and Django.")["gap_note"]
    assert check("You must know Django.", CV + "\nBuilt projects without Django.")["gap_note"]
