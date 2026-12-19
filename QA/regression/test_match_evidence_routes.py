"""Paired eligibility and evidence controls at the worker's recommendation boundary."""
from pipeline.core_match import assess_match, classify_posting_location


ROW = dict(title="Software Engineer", location="Remote", job_url="https://example.org/jobs/7")
WORLD = dict(ROW, hiring_scope="Worldwide")


def _score(row, clause="", role="Use Python for ETL", cv="Built Python services", **changes):
    result = dict(is_valid=True, tech_fit=90, experience_fit=80, suspicious=False, scam=False,
                  role_evidence=role, cv_evidence=cv)
    result.update(changes)
    return assess_match(row, result, cv, f"{role}. {clause}", "entry")


def test_explicit_exclusions_win_over_broad_feed_scope():
    for clause in (
        "We do not hire remotely from Palestine.",
        "We cannot hire remotely from Palestine at this time.",
        "You can't work remotely from Palestine.",
        "We cannot hire candidates based in Palestine.",
        "We don't accept applications from the West Bank.",
        "Applicants must live in the United States.",
        "You must have the right to work in the UK.",
        "Open to UK residents only.",
        "This position is only open to applicants based in Canada.",
    ):
        score = _score(WORLD, clause)
        assert not score["is_valid"] and not score["review_lead"], clause
    for location in ("Remote - US only", "Remote (Canada only)"):
        assert not _score(dict(WORLD, location=location))["is_valid"], location


def test_negated_foreign_exclusions_are_not_positive_foreign_requirements():
    assert _score(WORLD, "We do not hire remotely from Canada.")["is_valid"]
    assert _score(WORLD, "You do not need the right to work in the UK.")["is_valid"]
    assert _score(WORLD, "We do not offer visa sponsorship.")["is_valid"]


def test_workplace_labels_and_positive_remote_hiring_count():
    for body, route in (
        ("Work location: Nablus.", "local"),
        ("Location: Ramallah, Palestine.", "local"),
        ("مكان العمل: رام الله", "local"),
        ("This role is open to candidates based in Palestine.", "remote"),
        ("This fully remote role is open to applicants anywhere in the world.", "remote"),
        ("We are hiring worldwide for this fully remote position.", "remote"),
    ):
        state, note, actual = classify_posting_location(ROW, body)
        assert (state, actual) == ("eligible", route), (body, state, note)


def test_hiring_evidence_is_not_a_benefit_or_headquarters():
    for clause in (
        "Work from anywhere in the world for up to 30 days per year.",
        "Our office location: Ramallah, Palestine.",
        "We are a worldwide remote company.",
        "Our clients are located in Palestine.",
        "You cannot work from anywhere in the world.",
        "Location: Bethlehem, Pennsylvania.",
        "Work location: outside Ramallah.",
    ):
        assert classify_posting_location(ROW, clause)[0] == "unknown", clause


def test_direct_sponsorship_keeps_foreign_hybrid_role():
    row = dict(ROW, location="London, United Kingdom")
    for clause in ("We provide visa sponsorship.", "We offer work visa sponsorship for this role."):
        score = _score(row, "This role is hybrid. " + clause)
        assert score["is_valid"] and score["logistics_fit"] == 75, clause
    for clause in ("We cannot provide visa sponsorship.", "We used to provide visa sponsorship.",
                   "We offer visa sponsorship for other roles only.",
                   "We offer visa sponsorship. This position does not offer sponsorship."):
        assert not _score(row, "This role is hybrid. " + clause)["is_valid"], clause


def test_entry_experience_caps_and_preferences_do_not_block():
    for clause in ("Up to 2 years of experience.", "No more than 3 years of experience.",
                   "Currently pursuing a PhD preferred.", "Currently pursuing a master's or bachelor's degree."):
        assert _score(WORLD, clause)["is_valid"], clause
    for clause in ("A minimum of 2 years of experience is required.",
                   "Currently pursuing a PhD required.", "PhD required. Python preferred."):
        assert not _score(WORLD, clause)["is_valid"], clause


def test_skill_variants_still_require_literal_quotes():
    for role, cv in (
        ("Experience with Node.js", "Built NodeJS applications"),
        ("Experience with React.js", "Built React applications"),
        ("Build Python-based integrations", "Programming in Python"),
    ):
        score = _score(WORLD, role=role, cv=cv)
        assert score["has_cv_evidence"] and score["is_valid"], (role, cv)
        assert role in score["match_note"] and cv in score["match_note"]
    for role, cv, quote in (
        ("Develop JavaScript applications", "Programming in Java", "Develop Java"),
        ("Build Java services", "Programming in JavaScript", "Build Java services"),
        ("Develop REST APIs", "Experience building SOAP APIs", "Develop REST APIs"),
    ):
        score = _score(WORLD, role=role, cv=cv, role_evidence=quote)
        assert not score["has_cv_evidence"] and not score["is_valid"], (role, cv)
