"""Offline rotation and digest replays with synthetic employer postings."""
from unittest.mock import MagicMock

import pandas as pd

from pipeline.core_notify import format_match_digest
from pipeline.open_role_turns import admissions, fingerprint, load_turns, save_turn
from pipeline.retrieval import select_open_roles


def role(i, **changes):
    url = f"https://jobs.ashbyhq.com/example/{i}"
    return dict(dict(title="Junior Backend Developer", company="Example",
                     location="London", hiring_route="international", logistics_fit=75,
                     posting_key=url, job_url=url, still_hiring=True, listed_date="2026-01-01",
                     source="ats_ashby", _complete_source=True, path_fit=True, type_fit=True,
                     path_matches=("backend",), has_location_evidence=True,
                     description="Build services with Python and PostgreSQL."), **changes)


def select(rows, history=None, primary_slots=35):
    return select_open_roles(pd.DataFrame(rows), "Built Python apps", "entry",
                             history=history, paths=("backend", "data"), primary_slots=primary_slots)


def test_three_pass_rotation_and_per_user_isolation():
    rows = [role(i) for i in range(41)] + [role(42, still_hiring=False)]
    client = MagicMock()
    table = client.table.return_value
    query = table.select.return_value.eq.return_value.gte.return_value
    response = query.order.return_value.order.return_value.limit.return_value.execute.return_value
    history, covered = [], set()
    for run, expected in enumerate((20, 40, 41), 1):
        response.data = list(reversed(history))
        selected = select(rows, load_turns(client, "profile-a"))
        table.select.return_value.eq.assert_called_with("user_id", "profile-a")
        admitted = admissions(selected)
        assert len(selected) == 21 and selected.iloc[0].job_url == rows[-1]["job_url"]
        assert len(admitted) == 20
        covered.update(admitted)
        assert len(covered) == expected
        save_turn(client, "profile-a", run, admitted, list(admitted)[:7])
        record = table.insert.call_args.args[0]
        assert record["user_id"] == "profile-a" and record["run_id"] == run
        assert len(record["scored"]) == 7
        assert "https" not in str(record) and "Python" not in str(record)
        history.append(record)
    response.data = []
    independent = select(rows, load_turns(client, "profile-b"))
    table.select.return_value.eq.assert_called_with("user_id", "profile-b")
    assert list(admissions(independent).values()) == history[0]["admitted"]


def test_pending_can_retry_but_scored_history_cannot_refill_empty_slots():
    rows = [role(i) for i in range(14)]
    history = {fingerprint(row): (True, -3) for row in rows}
    history[fingerprint(rows[0])] = (False, 0)
    rows[1]["description"] += " Remote work now supported."
    rows[2]["job_url"] += "?utm_source=test"
    assert fingerprint(rows[2]) == fingerprint(role(2))
    selected = select(rows, history)
    assert selected.posting_key.tolist() == [rows[1]["posting_key"], rows[0]["posting_key"]]
    assert "is_valid" not in selected


def test_routes_and_paths_survive_the_cap_without_weakening_evidence():
    rows = [role(i) for i in range(25)]
    rows[0].update(hiring_route="remote")
    rows[1].update(hiring_route="local")
    rows[2].update(path_matches=("data",))
    rows.extend([role(100, path_fit=False), role(101, _complete_source=False),
                 role(102, has_location_evidence=False), role(103, type_fit=False)])
    selected = select(rows)
    assert len(selected) == 20
    assert set(selected.hiring_route) == {"international", "remote", "local"}
    assert set(selected.path_matches) == {("backend",), ("data",)}
    assert all(key in {r["posting_key"] for r in rows[:25]} for key in selected.posting_key)


def test_adaptive_window_protects_current_and_local_roles_and_bounded_profiles():
    older = [role(i) for i in range(25)]
    for count, capacity, expected in [(5, 35, 20), (20, 35, 15), (35, 35, 10), (5, 10, 10)]:
        current = [role(100 + i, still_hiring=False) for i in range(count)]
        selected = select(older + current, primary_slots=capacity)
        assert len(admissions(selected)) == expected
        assert selected.posting_key.tolist()[:count] == [r["posting_key"] for r in current]
    pending = [role(i, still_hiring=False, _complete_source=False, origin="global") for i in range(100, 160)]
    assert len(admissions(select(older + pending))) == 20
    for row in pending[:20]:
        row["origin"] = "local"
    assert len(admissions(select(older + pending))) == 15


def test_extra_admissions_go_only_to_unscored_eligible_jobs():
    rows = [role(i) for i in range(25)]
    history = {fingerprint(row): (True, -1) for row in rows}
    assert not admissions(select(rows, history))
    for item in rows[:14]:
        history[fingerprint(item)] = (False, 0)
    assert set(admissions(select(rows, history))) == {r["posting_key"] for r in rows[:14]}
    unsafe = [role(100, source="linkedin"), role(101, job_url="http://example.org/job"),
              role(102, _complete_source=False), role(103, type_fit=False),
              role(104, has_location_evidence=False), role(105, path_fit=False)]
    assert set(admissions(select(rows[:14] + unsafe))) == {r["posting_key"] for r in rows[:14]}


def test_matching_graduate_intake_in_body_can_reach_primary_after_unscored_turn():
    from pipeline.retrieval import hybrid_rank
    from pipeline.core_shortlist import split_shortlist
    cv = "Bachelor's in Computer Science, expected graduation 2027\nBuilt Python services on Linux."
    candidate = role(99, title="Graduate Software Engineer, Linux",
                     description="We are hiring 2026 and 2027 Graduate Software Engineers. Use Python on Linux.")
    others = [role(i, company=str(i)) for i in range(45)]

    def replay(row, scored=False):
        history = {fingerprint(row): (scored, -1)}
        window = select_open_roles(pd.DataFrame(others + [row]), cv, "entry", history=history,
                                   paths=("backend",), primary_slots=35)
        assert len(window) == 20
        ranked = hybrid_rank(window.iloc[::-1], cv)
        primary, _ = split_shortlist(ranked, 10, 0, ("backend",))
        return row["posting_key"] in primary.posting_key.values

    assert replay(candidate)
    assert not replay(candidate, scored=True)
    for change in (dict(path_fit=False), dict(has_location_evidence=False), dict(type_fit=False),
                   dict(title="Graduate Software Engineer Intern"), dict(title="Graduate 2025 Engineer"),
                   dict(description="Published in 2027. Build Python on Linux."),
                   dict(description="We welcome 2027 graduates. Build with Python and Git.")):
        assert not replay(dict(candidate, **change)), change


def test_legacy_size_rejection_falls_back_once_without_retaining_unadmitted_scores():
    admitted = {str(i): f"key-{i}" for i in range(20)}
    for code, message, calls in [("23514", "open_role_turns_admitted_check", 2),
                                 ("23514", "open_role_turns_check", 2),
                                 ("23514", "other_check", 1), ("23505", "duplicate key", 1),
                                 ("", "timeout", 1)]:
        client = MagicMock()
        error = RuntimeError()
        error.code, error.message = code, message
        insert = client.table.return_value.insert
        insert.return_value.execute.side_effect = [error, None]
        save_turn(client, "profile", 1, admitted, ["0", "19"])
        assert insert.call_count == calls
        payload = insert.call_args_list[0].args[0]
        assert len(payload["admitted"]) == 20 and payload["scored"] == ["key-0", "key-19"]
        if calls == 2:
            fallback = insert.call_args.args[0]
            assert fallback["admitted"] == list(admitted.values())[:10]
            assert fallback["scored"] == ["key-0"]


def test_history_outage_and_preview_never_write_a_turn_without_a_run():
    client = MagicMock()
    client.table.side_effect = RuntimeError("Unavailable")
    assert load_turns(client, "a") == {}
    save_turn(client, "a", 1, {"some_key": "fingerprint"})
    client.reset_mock()
    save_turn(client, "a", None, {"some_key": "fingerprint"})
    save_turn(client, "a", 3, {})
    client.table.assert_not_called()


def test_city_group_retains_each_link_score_and_eligibility():
    london = role(1, title="Graduate Developer – London", match_percentage=83,
                  eligibility_note="London sponsorship conditional.")
    berlin = role(2, title="Graduate Developer (Berlin)", location="Berlin, Germany",
                  match_percentage=79, eligibility_note="Check German requirements.")
    html, plain, _ = format_match_digest([london, role(3), berlin], [])
    for part in (html, plain):
        assert part.count("Graduate Developer") == 1
        assert part.index("London sponsorship") < part.index("Check German") < part.index("Junior Backend")
        for row in (london, berlin):
            assert row["job_url"] in part and f'{row["match_percentage"]}%' in part
            assert row["location"] in part


def test_keep_different_verdicts_eligibility_and_date_windows_separate():
    for change in ({"still_hiring": False}, {"company": "Other"}, {"hiring_route": "remote"},
                   {"logistics_fit": 100}, {"source": "linkedin"}, {"location": "London"}):
        row = dict(role(2, location="Berlin"), **change)
        assert format_match_digest([role(1), row], [])[1].count("Junior Backend") == 2
    assert format_match_digest([role(1)], [role(2, location="Berlin")])[1].count("Junior Backend") == 2
