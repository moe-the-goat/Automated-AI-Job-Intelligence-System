"""Junior roles still need duties in a selected path."""
from pipeline.core_shortlist import candidate_path_matches, shortlist_metadata


def test_developer_tooling_needs_work_on_the_sdk():
    title = "Software Engineering Intern — Developer Tools"
    paths = ("backend", "fullstack", "ai_ml")
    intro = "Build useful developer tools and test them with users."
    work = "You’ll work with our founder, shipping improvements to our CLI, Python and TypeScript SDKs."
    row = dict(title=title, location="Remote", hiring_scope="Worldwide")
    result = shortlist_metadata(row, paths, intro + "\n" + work)
    assert result["path_matches"] == ("backend",) and result["path_fit"]
    assert candidate_path_matches(title, "Develop internal developer tools. Maintain Python SDKs.", paths)
    for sentence in ("Use a Python SDK to write documentation.", "You won't build Python SDKs.",
                     "We sell TypeScript SDKs to clients.", "Use AI to help with documentation."):
        assert not candidate_path_matches(title, intro + "\n" + sentence, paths)
    assert not candidate_path_matches("Marketing Intern", intro + "\n" + work, paths)
    assert not candidate_path_matches(title, "", paths)


def test_generalist_intern_needs_a_code_change_and_both_sides_of_the_stack():
    title = "Junior Developer Intern"
    paths = ("backend", "frontend", "fullstack", "ai_ml", "data_science")
    change = "Make small changes to existing code with guidance."
    training = "Frontend and backend development basics."
    body = change + "\nWhat interns can learn\n" + training
    assert candidate_path_matches(title, body, paths) == paths[:3]
    assert candidate_path_matches("Software Engineering Internship", body, paths) == paths[:3]
    for weak in (change, training, "Do not write code. " + training,
                 change + " We help hire frontend and backend developers.",
                 "Run manual tests using AI assistants. " + training):
        assert not candidate_path_matches(title, weak, paths)
    assert not candidate_path_matches("Junior Business Developer Intern", body, paths)
