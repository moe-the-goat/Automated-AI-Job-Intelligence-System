from unittest.mock import patch

from pipeline.core_match import classify_posting_location
from pipeline.international_careers import fetch_careers_jobs
from QA.regression.test_early_career_boards import response


def test_softwire_checks_permanent_role_and_correct_live_intake():
    index = '<script>{"slug":"graduate-consultant-software-engineer-2030"}</script>'
    page = """<main><h1>Graduate Consultant Software Engineer 2030</h1>
        This is a permanent role. Location London | Cambridge | Manchester
        <a href="https://online.softwire.com/apply/form?vacancyCode=Abc123">Apply Now</a>
        <h2>In Brief</h2>Develop software for customers and learn Python in a team.
        All interviews except the final one are conducted remotely.
        For permanent roles, Softwire offers visa sponsorship for non-UK nationals and
        will cover application costs for a Skilled Worker visa or Indefinite Leave to Remain.</main>"""
    form = """<form id="application" action="/apply/submit">
        <strong>Consultant software engineer 2030 UK</strong></form>"""

    def fetch(detail, application=form):
        with patch("requests.get", side_effect=[response(index), response(detail), response(application)]):
            return fetch_careers_jobs("softwire", "Softwire")

    row, = fetch(page)
    assert classify_posting_location(row)[0] == "international"
    assert not row["is_remote"]
    for extra in ("UK residents only.", "Everyone except Palestine.", "No visa sponsorship."):
        assert classify_posting_location(row, row["description"] + " " + extra)[0] != "international"
    assert not fetch(page.replace("permanent role.", "temporary role."))
    assert not fetch(page.replace("online.softwire.com", "example.org"))
    assert not fetch(page, form.replace("2030", "2029"))
