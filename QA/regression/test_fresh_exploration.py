from datetime import datetime, timedelta, timezone
import pandas as pd
from pipeline.core_search import REMOTE_BOARDS, board_openings, employer_boards
from pipeline.core_shortlist import split_shortlist
from pipeline.retrieval import employer_windows
from QA.regression.test_quality_funnel import BODY


def test_added_boards_require_current_verified_remote_links():
    tokens = [name for _, name, _ in employer_boards()]
    now = datetime.now(timezone.utc)
    for token in REMOTE_BOARDS:
        assert tokens.count(token) == 1
        url = f"https://jobs.ashbyhq.com/{token}/12345678-1234-1234-1234-123456789abc"
        job = dict(job_url=url, title="Backend Engineer", description=BODY, location="Remote",
                   description_completeness="full", company=token, date_posted=now.isoformat(), is_remote=True)
        rows = board_openings(token, [job, dict(job, job_url=url.replace(token, "different")),
            dict(job, is_remote=False), dict(job, description_completeness="partial"),
            dict(job, date_posted=(now-timedelta(days=7)).isoformat())])
        assert len(rows) == 2 and "hiring_scope" not in rows[0]
        assert len(employer_windows(pd.DataFrame(rows), 72, lambda raw, **_: raw)) == 1


def test_exploration_keeps_valid_alternatives_and_reserve():
    frame = pd.DataFrame([dict(job_url=str(i), path_fit=i<38, path_matches=("backend",) if i<38 else (),
        type_fit=True, _complete_source=True, hiring_route="local", has_location_evidence=True)
        for i in range(90)])
    selected, reserve = split_shortlist(frame, 30, 5, ["backend"])
    assert selected.path_fit.all() and len(selected) == 35 and len(reserve) == 55
    assert set(selected.job_url).isdisjoint(reserve.job_url)


def test_wildcards_keep_at_least_as_many_location_backed_rows():
    frame = pd.DataFrame([dict(job_url=str(i), path_fit=i<50, path_matches=("backend",) if i<50 else (),
        type_fit=True, _complete_source=True, hiring_route="local" if i<30 or i>=50 else "",
        has_location_evidence=i<30 or i>=50) for i in range(100)])
    baseline = frame.iloc[30:].sample(frac=1, random_state=42).head(5)
    selected, _ = split_shortlist(frame, 30, 5, ["backend"])
    assert selected.has_location_evidence.sum() >= 30 + baseline.has_location_evidence.sum()
