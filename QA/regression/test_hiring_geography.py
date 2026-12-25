"""Role-level evidence for remote contracts, relocation, and district residency."""
from pipeline.core_match import classify_posting_location


def state(body, location="Dubai, United Arab Emirates", **row):
    return classify_posting_location(dict(row, location=location), body)[0]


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
