from unittest.mock import patch
import pandas as pd

from pipeline.retrieval import employer_windows, select_open_roles, hybrid_rank
from pipeline.core_filter import filter_api_jobs
from pipeline.core_shortlist import prepare_reserve
from pipeline.core_posting import PostingDescription
from pipeline.core_notify import format_match_digest
from pipeline.core_ats import parse_greenhouse_payload, parse_ashby_payload


def job(i, body="Develop Python services with PostgreSQL"):
    return dict(title="Junior Backend Developer", company="Example", posting_key=str(i),
                job_url=f"https://example.org/jobs/{i}", home_country="Palestine",
                source="ats_example", location="Remote", hiring_route="remote", path_matches=("backend",),
                path_fit=True, type_fit=True, description=body, description_completeness="full",
                _complete_source=bool(body), has_location_evidence=True)


def test_open_window_uses_first_publication_and_requires_live_evidence():
    now = pd.Timestamp.now(tz="UTC")
    old = (now - pd.Timedelta(days=8)).isoformat()
    parsed = parse_greenhouse_payload({"jobs": [{"first_published":old, "updated_at":now.isoformat()}]}, "Example")
    assert parsed[0]["date_posted"] == old
    raw = pd.DataFrame([dict(job(1), date_posted=old), dict(job(2), date_posted=now.isoformat()),
                        dict(job(3), date_posted=old, has_location_evidence=False),
                        dict(job(4), date_posted=old, path_fit=False),
                        dict(job(5), date_posted=old, source="other")])
    tagged = employer_windows(raw, 72, filter_api_jobs)
    assert "still_hiring" not in raw
    selected = select_open_roles(tagged, "Built Python systems", "entry")
    assert selected.posting_key.tolist() == ["2","1"]
    assert selected.still_hiring.tolist() == [False,True]
    html, plain, _ = format_match_digest(selected.to_dict("records"), [])
    assert "Still hiring" in html and "STILL HIRING" in plain
    assert old[:10] in html and old[:10] in plain
    assert plain.count("Junior Backend Developer") == 2


def test_distinct_roles_before_another_city_for_the_same_opening():
    rows = pd.DataFrame([dict(job(i), still_hiring=True, listed_date="date unknown",
                              location=city, hiring_route="international")
                         for i, city in enumerate(("London", "Paris", "Berlin"))])
    rows.loc[0, "title"] = "Junior Python Developer"
    with patch("pipeline.retrieval.MAX_OPEN_ROLES", 2):
        result = select_open_roles(rows, "Built Python services", "entry")
        assert result.title.nunique() == 2
    assert len(select_open_roles(rows, "Built Python services", "entry")) == 3


def test_entry_competitors_use_graduation_and_project_evidence_before_keyword_count():
    def role(i, company, title, body):
        return dict(job(i, body), company=company, title=title, still_hiring=True, listed_date="date unknown")

    rows = pd.DataFrame([
        role(1, "First", "Software Engineering Intern", "Python SQL Docker Git Linux"),
        role(2, "First", "Backend Engineer - University Graduate 2031", "Build Python APIs"),
        role(3, "Second", "Early Career Research Engineer", "Python SQL Docker"),
        role(4, "Second", "Early Career Product Engineer", "You have built and shipped something with AI."),
    ])
    cv = "Python SQL Docker Git Linux\nBachelor's degree, expected May 2031\nDeployed an AI service."
    with patch("pipeline.retrieval.MAX_OPEN_ROLES", 2):
        chosen = select_open_roles(rows, cv, "entry")
        assert set(chosen.posting_key) == {"2", "4"}
        for other in ("Python SQL Docker Git Linux", cv.replace("2031", "2030").replace("Deployed", "Never deployed")):
            assert set(select_open_roles(rows, other, "entry").posting_key) == {"1", "3"}
        assert set(select_open_roles(rows, cv, "mid").posting_key) == {"1", "3"}


def test_equal_scores_do_not_depend_on_feed_completion_order():
    common = "Python Docker PostgreSQL Git Linux TypeScript"
    rows = [dict(job(i, common), still_hiring=True, listed_date="date unknown",
                 company="A" if i < 3 else "B") for i in range(1, 5)]
    rows[1]["description"] += " FastAPI"
    rows[2]["location"], rows[3]["location"] = "Paris", "London"
    with patch("pipeline.retrieval.MAX_OPEN_ROLES", 2):
        for order in (rows, rows[::-1], rows[2:] + rows[:2]):
            result = select_open_roles(pd.DataFrame(order), common + " FastAPI", "entry")
            assert result.posting_key.tolist() == ["2", "3"]


def test_ashby_location_labels_retained():
    rows = parse_ashby_payload({"jobs":[{"location":"Remote","secondaryLocations":[
        {"location":"London"}, {"name":"Paris"}, "Berlin", None]}]}, "Example")
    assert rows[0]["secondary_locations"] == ["London","Paris","Berlin"]


def test_rank_fusion_only_uses_supported_terms_and_preserves_input():
    raw = pd.DataFrame([job(1,"Build Java applications"), job(2), job(3,"Work with Ruby")])
    assert hybrid_rank(raw, "Built Python and PostgreSQL systems").iloc[0].posting_key == "2"
    assert hybrid_rank(raw, "Git").equals(raw)
    assert "_lexical" not in raw
    result = hybrid_rank(raw, "Built Java applications")
    assert result.iloc[0].posting_key == "1"


def test_thin_day_missing_body_resolved_before_selection_without_replacement():
    rows = pd.DataFrame([job(1, ""), job(2), job(3, "")])
    with patch("pipeline.core_shortlist.resolve_posting_description",
               side_effect=[PostingDescription("", "missing"), PostingDescription("", "closed")]) as resolver:
        ready = prepare_reserve(rows, ["backend"], "Python", {})
    assert ready.posting_key.tolist() == ["2"] and resolver.call_count == 2
