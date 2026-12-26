"""An onboarding checklist describes future work, even after the first item."""
from QA.regression.test_requirement_context import _check


DUTY = "Write tests for each change"
LIST = ("What you'll do\nIn your first 90 days\nShip a fix with a mentor.\n"
        "Fix bugs across the stack.\nBuild and present a small feature.\n")


def test_later_duty_in_an_onboarding_list_is_not_a_missing_skill():
    for prefix in (LIST, LIST.replace("\n", " "), "Responsibilities: Build APIs. • "):
        body = prefix + DUTY + ", and learn our review process."
        result = _check(body, DUTY)
        assert result["is_valid"] and not result["gap_note"], prefix
        assert not _check(body, DUTY, is_valid=False)["is_valid"]
        assert not _check(body, DUTY, experience_fit=54)["is_valid"]


def test_duty_context_stops_at_conditions_and_new_sections():
    for body in (DUTY, LIST + "Minimum qualifications: " + DUTY,
                 LIST + "Who you are. " + DUTY,
                 LIST + DUTY + " using prior industry experience.",
                 LIST + DUTY + " in a take-home assessment.",
                 LIST + DUTY + " is required.",
                 LIST + DUTY + ". Applicants must have the ability to " + DUTY):
        assert _check(body, DUTY)["gap_note"], body
