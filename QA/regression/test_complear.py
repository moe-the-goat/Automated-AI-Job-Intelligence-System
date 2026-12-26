from unittest.mock import patch

from pipeline import international_careers as careers
from pipeline.core_match import classify_posting_location
from QA.regression.test_early_career_boards import response


def test_complear_needs_worldwide_role_and_direct_application():
    base = "https://complear.com/careers"
    title = "AI Engineer (Junior)"
    index = f"""<link rel="canonical" href="{base}"><main><li>
        <a href="/careers/ai"><h3>{title}</h3>Remote (Worldwide)</a></li></main>"""
    detail = f"""<link rel="canonical" href="{base}/ai"><main>
        <section><h1>{title}</h1><div>Remote (Worldwide)</div><div>Full-time</div>
        <a href="#apply">Apply Now</a></section>
        <h2>The Job</h2>{"Build and test Python tools for technical documentation. " * 10}
        <section id="apply"><form><input type="file"><button type="submit">Apply</button></form>
        </section></main>"""

    def fetch(page):
        with patch.object(careers.requests, "get", side_effect=[response(index), response(page)]):
            return careers.fetch_careers_jobs("complear", "Complear")

    row, = fetch(detail)
    assert row["job_url"] == base + "/ai"
    assert classify_posting_location(row)[0] == "eligible"
    assert row["job_type"] == "fulltime"
    assert not fetch(detail.replace("Worldwide", "Portugal"))
    assert not fetch(detail.replace('type="submit"', 'type="button"'))
    assert not fetch(detail.replace("The Job", "Applications closed"))
