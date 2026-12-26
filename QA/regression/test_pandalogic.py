from unittest.mock import patch

from pipeline import international_careers as careers
from pipeline.core_match import classify_posting_location
from QA.regression.test_early_career_boards import response


def test_streamed_job_requires_matching_title_worldwide_scope_and_live_form():
    title = "Junior / Mid-level Python Developer"
    index = f"""<title>Careers · Pandalogic</title><article>Remote, worldwide
        <h3><a href="/careers/python">{title}</a></h3></article>"""
    detail = f"""<title>{title} · Pandalogic</title><main>Loading role</main>
        <article><h1>{title}</h1><dl><dt>Location</dt><dd>Remote, worldwide</dd>
        <dt>Employment type</dt><dd>Full-time</dd></dl>
        <h2>Requirements</h2>{"Write Python services and test SQL APIs using FastAPI. " * 15}
        <h2>Apply</h2>Apply for {title}.
        <form><input type="file" required><button type="submit">Submit application</button></form>
        </article>"""

    def fetch(page):
        with patch.object(careers.requests, "get", side_effect=[response(index), response(page)]):
            return careers.fetch_careers_jobs("pandalogic", "Pandalogic")

    row, = fetch(detail)
    assert row["job_url"] == "https://www.pandalogic.us/careers/python"
    assert classify_posting_location(row)[0] == "eligible"
    assert "Submit application" not in row["description"]
    for before, after in (("Remote, worldwide", "Remote, US"), ("type=\"file\"", ""),
                          ("Apply for " + title, "Apply for another role"),
                          ("Requirements", "Applications closed")):
        assert not fetch(detail.replace(before, after))
