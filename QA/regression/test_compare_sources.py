"""Losing LinkedIn must not remove independently observed employer URLs."""
import json

from QA.analysis.compare_sources import compare, freeze


def row(i, **values):
    return dict(dict(title="Junior Backend Engineer", company="Example",
                     source="ats_ashby", job_url=f"https://jobs.ashbyhq.com/example/{i}",
                     description="Develop Python apps", path_fit=True, type_fit=True,
                     path_matches=["backend"], hiring_route="local", _complete_source=True,
                     has_location_evidence=True, match_note="Private feedback",
                     family=str(i), eligible=True, fresh=True, seen=False, apply_worthy=True),
                **values)


def snapshot(rows, days=7):
    return dict(start="2026-01-01", budget=10, profiles=[dict(skills="Python", level="entry",
                paths=["backend"], days=[dict(day=f"2026-01-0{d+1}", rows=rows) for d in range(days)])])


def test_seven_day_comparison_counts_distinct_positive_families_and_preserves_independent_copies():
    rows = [row(1, source="linkedin_regional", job_url="https://linkedin.com/jobs/view/123",
                verified_posting_url=row(1)["job_url"]), row(1), row(2, source="linkedin"),
            row(3, seen=True), row(4, _complete_source=False),
            row(5, apply_worthy=False, confirmed=True), row(6, fresh=None)]
    result = compare(snapshot(rows))
    assert all(term not in json.dumps(result) for term in ("Python", "Private feedback", "https://"))
    report = result["profiles"][0]
    assert not report["missing_days"]
    normal, disabled = report["normal"], report["without_linkedin"]
    assert normal["distinct_fresh_apply_worthy"] == 2
    assert disabled["distinct_fresh_apply_worthy"] == 1
    assert disabled["distinct_missed_positives"] == 2
    assert disabled["distinct_independent_missed"] == 0
    assert normal["days"][0]["selected"] == 4
    for arm in (normal, disabled):
        assert len(arm["days"]) == 7 and arm["inference_calls"] == 0
        assert arm["days"][0]["already_seen"] == 1
        assert arm["days"][1]["repeated_families"] == arm["days"][0]["selected"]
        assert arm["days"][0]["false_confirmations"] == 1


def test_partial_week_and_missing_labels_cannot_hide_behind_zero_counts():
    data = snapshot([row(1, apply_worthy=None, source="linkedin")], 1)
    report = compare(data)["profiles"][0]
    assert len(report["missing_days"]) == 6 and report["unlabeled_observations"] == 1
    assert report["without_linkedin"]["days"][0]["observations"] == 0
    assert report["normal"]["days"][0]["selected_without_verdict"] == 1
    data["profiles"][0]["days"] *= 2
    try:
        compare(data)
    except ValueError:
        return
    assert False, "A duplicated date cannot stand in for a new observation"


def test_frozen_worker_allowlist_and_older_rotation():
    sample = freeze(row(1), family="a", fresh=True, seen=False, eligible=True)
    assert "match_note" not in sample
    older = [row(i, still_hiring=True, fresh=False, confirmed=False) for i in range(21)]
    report = compare(snapshot(older, 3))["profiles"][0]
    for arm in ("normal", "without_linkedin"):
        assert report[arm]["distinct_missed_positives"] == 0
        assert [entry["selected"] for entry in report[arm]["days"]] == [10, 10, 1]
        assert all(entry["repeated_families"] == 0 for entry in report[arm]["days"])


def test_expanded_window_preserves_fresh_jobs_and_private_turns_for_nine_profiles():
    older = [row(i, still_hiring=True, fresh=False, confirmed=False) for i in range(38)]
    fresh = [row(100 + i, confirmed=True) for i in range(5)]
    data = snapshot(older + fresh, 2)
    data["budget"] = 35
    data["profiles"] *= 9
    profiles = compare(data)["profiles"]
    assert len(profiles) == 9
    for profile in profiles:
        for arm in ("normal", "without_linkedin"):
            report = profile[arm]
            assert [day["selected"] for day in report["days"]] == [25, 23]
            assert [day["fresh_apply_worthy"] for day in report["days"]] == [5, 5]
            assert report["distinct_missed_positives"] == 0
            assert report["inference_calls"] == report["replay_cost_usd"] == 0
