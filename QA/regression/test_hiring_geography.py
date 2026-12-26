"""Role-level evidence for remote contracts, relocation, and district residency."""
from pipeline.core_match import classify_posting_location


def state(body, location="Dubai, United Arab Emirates", **row):
    return classify_posting_location(dict(row, location=location), body)[0]


def test_role_specific_country_lists_and_application_limits():
    heading = "This remote role is open to candidates from the following countries: "
    assert state(heading + "Jordan, Palestine and Egypt.", "Remote") == "eligible"
    assert state("Countries eligible for this position: PS, Egypt.", "Remote") == "eligible"
    for restriction in ("We only accept applications from Canada.",
                        "Accepting candidates only from Germany.",
                        "Eligible work locations: Palestine, TX.",
                        heading + "Canada, Germany.",
                        heading + "Jordan, excluding Palestine."):
        assert state("Remote worldwide. " + restriction, "Remote") in {"unknown", "excluded"}
    assert state(heading + "Palestine, Jordan.", "Remote", hiring_scope="Canada") != "eligible"
    assert state("We have customers in the following countries: Palestine, Canada.", "Remote") == "unknown"


def test_explicit_remote_hiring_and_role_specific_permits():
    invitation = "This remote position is open to candidates based in Palestine."
    assert state(invitation, "Remote") == "eligible"

    assert state(invitation, "Remote", hiring_scope="USA") != "eligible"
    assert state(invitation.replace("Palestine", "Palestine, TX"), "Remote") != "eligible"
    assert state("Remote work. Our customers are based in Palestine.", "Remote") == "unknown"
    offer = "We provide work permit sponsorship for this position."
    assert state(offer) == "international"
    for text in (offer[:-1] + " if approved.", "Can we provide work permit sponsorship?",
                 offer + " We do not currently offer visa sponsorship.",
                 "We offer visa sponsorship. This position is not eligible for sponsorship.",
                 "Do you require work permit sponsorship?", "Relocation allowance provided."):
        assert state(text) != "international", text


REMOTE = "Fully remote and flexible — set your own hours and work from anywhere."
RELOCATION = (
    "The programme is open to international applicants ready to relocate to our offices. "
    "We’ll support you with visa assistance, travel costs, and accommodation. "
    "You’ll be expected to spend around 3 days per week in the office."
)


def test_remote_freelance_evidence_respects_scope():
    assert state(REMOTE) == "eligible"
    assert state(REMOTE.rstrip(".") + "\nFlexible hours") == "eligible"
    for body in (
        REMOTE.replace("anywhere.", "anywhere in Germany."),
        REMOTE.replace("anywhere.", "anywhere for 20 days."),
        "Our software helps users work from anywhere.",
        "Fully remote within Europe. Work from anywhere.",
        REMOTE + " UK residents only.",
        REMOTE + " Excluding Palestine.",
        REMOTE + " This role is hybrid.",
        REMOTE + " Applicants must have the right to work in Germany.",
    ):
        assert state(body) not in {"eligible", "international"}, body
    assert state(REMOTE, hiring_scope="United States") == "excluded"


def test_overseas_relocation_requires_positive_role_evidence():
    assert state(RELOCATION) == "international"
    assert state("Visa sponsorship is available for overseas hires.", "Tokyo, Japan") == "international"
    for body in (
        RELOCATION.replace("visa assistance", "training"),
        RELOCATION.replace("is open", "is not open"),
        RELOCATION.replace("We’ll support you with", "We cannot provide"),
        RELOCATION + " No visa sponsorship.",
        RELOCATION + " Applicants must already be authorized to work in Canada.",
        "International applicants can ask about visa assistance.",
    ):
        assert state(body) not in {"eligible", "international"}, body


def test_local_workplace_does_not_establish_district_residence():
    location = "رام الله والبيرة"
    assert state("العمل في محافظة رام الله والبيرة", location) == "eligible"
    assert state("أن يكون من سكان محافظة رام الله والبيرة.", location) == "unknown"
    assert state("انتهى موعد التقديم", location) == "excluded"


def test_flattened_global_workplace_needs_agreement_and_no_narrower_scope():
    title = "Backend Engineer | Global, Remote - Contract"
    body = "Role: Engineer Location: Global, Fully remote Time per task: 2 hours"
    assert state(body, "Remote", title=title) == "eligible"
    assert state(body.replace("Fully remote", "Fullyremote"), "Remote", title=title) == "eligible"
    assert state(body, "Remote", title="Backend Engineer") == "unknown"
    assert state(body, "Remote", title=title, hiring_scope="Canada") != "eligible"
    assert state(body, "Remote", title=title, secondary_locations=["USA"]) != "eligible"
    for restriction in (" Must live in Canada.", " Only from Germany.", " Not open to applicants in India."):
        assert state(body + restriction, "Remote", title=title) != "eligible"
    assert state("Our global team works across time zones.", "Remote", title=title) == "unknown"
