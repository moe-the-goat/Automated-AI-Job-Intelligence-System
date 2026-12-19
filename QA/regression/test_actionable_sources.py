"""Same-input controls for source and shortlist decisions."""
from unittest.mock import patch

import pandas as pd

from pipeline.core_ats import get_jobs_for_company
from pipeline.core_shortlist import split_shortlist


def test_full_role_beats_preview_in_same_route_and_path():
    row = dict(path_fit=True, path_matches=("backend",), hiring_route="local",
               has_location_evidence=True, type_fit=True)
    pool = pd.DataFrame([dict(row, title="Preview", _complete_source=False),
                         dict(row, title="Full", _complete_source=True)])
    top, rest = split_shortlist(pool, 1, 0, ["backend"])
    assert list(top.title) == ["Full"]
    assert list(rest.title) == ["Preview"]


def test_asal_uses_open_employer_records_with_requirements():
    offer = dict(title="Ruby Engineer", status="published", location="Ramallah",
                 careers_url="https://careers.asaltech.com/o/ruby", remote=False,
                 description="<p>Build secure Ruby APIs for our payments service with the product team.</p>",
                 requirements="<p>Ruby and SQL required.</p>", employment_type_code="fulltime_permanent")
    offers = [offer, dict(offer, status="draft"), dict(offer, close_at="2020-01-01 00:00:00 UTC"),
              dict(offer, careers_url="https://example.org/o/ruby")]
    with patch("requests.get") as fetch, patch("pipeline.core_ats.fetch_careers_page", return_value=""):
        fetch.return_value.json.return_value = {"offers": offers}
        jobs = get_jobs_for_company("ASAL", "https://careers.asaltech.com/")
    assert len(jobs) == 1
    assert jobs[0]["job_url"] == offer["careers_url"]
    assert "SQL required" in jobs[0]["description"]
    assert not jobs[0]["job_type_is_inferred"]


def test_employer_dialog_requires_same_title_and_isolated_role():
    from pipeline.core_ats import _itg_openings
    from pipeline.core_posting import source_description
    from pipeline.core_match import classify_posting_location
    html = """<a data-target="#entry"><h3>Graduate Engineer</h3>
        <div class="location"><p>Nablus Office</p></div></a>
        <div id="entry"><h2 class="modal-title">Graduate Engineer</h2>
        <div class="modal-body">Build Python software for our team in a collaborative
        engineering environment. Fresh graduates welcome.</div></div>
        <div id="other">US citizens only</div>"""
    url = "https://www.itgsoftware.com/careers"
    job, = _itg_openings(html, url, "ITG")
    assert "citizens" not in job["description"]
    assert source_description(job).quality == "source"
    assert classify_posting_location(job)[0] == "eligible"
    assert not _itg_openings(html.replace("Graduate", "Senior", 1), url, "ITG")


def test_shared_board_requires_unique_same_host_link():
    from pipeline.core_ats import _attach_careers_evidence
    job = dict(title="Ruby Developer", job_url="")
    url = "https://example.com/careers"
    html = '<a href="/careers/ruby"><span>Ruby Developer</span> Nablus</a>'
    other = '<a href="/careers/other">Ruby Developer</a>'
    _attach_careers_evidence(html + other, url, [job])
    assert not job["job_url"]
    _attach_careers_evidence(html.replace("/careers/", "https://other.org/jobs/"), url, [job])
    assert not job["job_url"]
    _attach_careers_evidence(html, url, [job])
    assert job["job_url"] == url + "/ruby"


def test_source_report_separates_skips_and_failures_from_rejections():
    from multi_user_runner import _source_yield
    rows = [dict(source="ats_asal", is_valid=False, review_lead=False,
                 evaluation_failed=False, verdict_received=False, skip_category="location")]
    rows.extend([dict(rows[0], evaluation_failed=True), dict(rows[0], verdict_received=True)])
    assert _source_yield(pd.DataFrame(rows)) == {
        "ats_asal": {"location": 1, "failed": 1, "rejected": 1}
    }
