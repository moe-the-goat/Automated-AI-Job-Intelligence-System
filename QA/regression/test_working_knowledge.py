"""Clearing a future duty must not hide a separate hiring condition."""
from QA.regression.test_requirement_context import _check


def test_working_knowledge_requires_all_named_skills_even_after_duty_is_cleared():
    duty = "Write tests for each feature"
    intro = "Responsibilities: " + duty + ".\n"
    stack = "Working knowledge of TypeScript and React"
    full = stack + ", and enough comfort with SQL to write queries."
    result = _check(intro + "You bring\n" + full, duty)
    assert not result["is_valid"] and "SQL" in result["gap_note"]
    assert _check(intro + "You bring\n" + stack + ".", duty)["is_valid"]
    assert _check(intro + "Nice to have\n" + full, duty)["is_valid"]
    assert _check(intro + "You bring\nWorking knowledge of React or Vue.", duty)["is_valid"]
    assert not _check(intro + "You bring\nWorking knowledge of TypeScript and Vue.", duty)["is_valid"]
