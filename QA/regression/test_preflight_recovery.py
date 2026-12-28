"""Only validated employer descriptions and eligible reserves reach scoring."""
from unittest.mock import patch

import pandas as pd

from pipeline.core_posting import resolve_posting_description
from pipeline.core_shortlist import refill_missing
from pipeline.preview_log import public_lines


def test_preview_failure_never_exposes_exception_details():
    from pipeline.preview_log import failure
    message = failure("profiles", TimeoutError("private user and search"))
    assert message == "Preview failure: profiles at line 0 (timeout)"
    assert list(public_lines(["00:00:00 WARNING __main__: " + message, message + " private",
                              failure("private", ValueError("private"))])) == [message]

URL = "https://www.linkedin.com/jobs/view/4231"
DIRECT = "https://boards.greenhouse.io/example/jobs/322"
ROW = dict(title="Data Engineer", company="Example", job_url=URL)
BODY = "Develop Python and SQL workflows for our application and test the results with other engineers."
PAGE = f'<h1>Data Engineer</h1><a class="apply-button" href="{DIRECT}">Apply</a>'
EMPLOYER = ('<script type="application/ld+json">{"@type":"JobPosting","title":"Data Engineer",'
            '"hiringOrganization":{"name":"Example"},"description":"' + BODY + '"}</script>')


def test_missing_description_can_recover_through_verified_application():
    cache = {}
    with patch("pipeline.core_posting._read_public", side_effect=[(PAGE, URL), (EMPLOYER, DIRECT)]) as read:
        posting = resolve_posting_description(ROW, cache)
        assert posting.quality == "verified" and posting.body == BODY and posting.url == DIRECT
        assert resolve_posting_description(ROW, cache) == posting
        assert read.call_count == 2
    for bad in (EMPLOYER.replace("Example", "Other"), EMPLOYER.replace("Data Engineer", "Programmer")):
        with patch("pipeline.core_posting._read_public", side_effect=[(PAGE, URL), (bad, DIRECT)]):
            assert resolve_posting_description(ROW, {}).quality == "missing"
    with patch("pipeline.core_posting._read_public", return_value=(PAGE.replace("Data", "Sales"), URL)) as read:
        assert resolve_posting_description(ROW, {}).quality == "missing"
        assert read.call_count == 1


def test_preflight_keeps_route_and_skips_unusable_spares():
    def job(key, route="local"):
        return dict(posting_key=key, path_fit=True, hiring_route=route, has_location_evidence=True,
                    _complete_source=True, description=BODY, description_completeness="full")
    selected = pd.DataFrame([job("senior"), job("valid")])
    reserve = pd.DataFrame([job("remote", "remote"), job("closed"), job("junior")])
    ready = lambda row: row["posting_key"] not in {"senior", "closed"}
    filled, rest = refill_missing(selected, reserve, {}, screen=ready)
    assert filled.posting_key.tolist() == ["junior", "valid"]
    assert rest.posting_key.tolist() == ["remote", "closed"]
    limited, _ = refill_missing(selected, reserve, {}, limit=1, screen=ready)
    assert limited.equals(selected)
    lines = ["Reserve before evaluation: 4 candidates, 2 complete", "Primary unusable selections replaced: 1"]
    assert list(public_lines(lines + [lines[0] + " sensitive"])) == lines
