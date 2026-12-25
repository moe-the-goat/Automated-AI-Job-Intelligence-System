"""The benchmark must not turn provider failures into rejections or mix jobs."""
from QA.analysis.efficiency import compare, read_calls, stats, solo
from QA.analysis.review_capacity import capacity, projection
from QA.efficiency_benchmark import build
from QA.efficiency_cases import cases, check


def test_generated_inputs_are_blind_deterministic_and_cover_all_cases():
    check()
    inputs = build()
    assert inputs == build()
    assert sorted(sum(inputs["groups"], [])) == list(range(300))
    for group, batch in zip(inputs["groups"], inputs["batches"]):
        assert len(group) == 25 and "expected" not in batch.lower()
        assert "example.org" not in batch
        assert all(str(101 + j) + " | " in batch for j in range(25))


def test_missing_and_failed_batches_never_count_as_negative_answers():
    data = build()
    items = list(cases())
    codes = "".join("Y" if items[i][-1] else "N" for i in data["groups"][0])
    calls = list(read_calls(["ROW 0 groq batch 0 100 20 10 " + codes,
                             "ROW 0 groq batch 1 120 30 10 incomplete"]))
    rows = [r for r in compare(calls, data, items) if r["model"] == "groq" and r["mode"] == "batch"]
    m = stats(rows)
    assert not m["fp"] and not m["fn"] and m["tp"] + m["tn"] == 25
    assert m["unresolved_positive"] + m["unresolved_negative"] == 275


def test_duplicate_or_misrouted_call_is_refused():
    line = "ROW 1 large batch 0 300 30 10 invalid"
    for lines in ([line, line], [line.replace("ROW 1", "ROW 2")]):
        try:
            list(read_calls(lines))
        except ValueError:
            continue
        raise AssertionError("Invalid record was counted")


def test_replay_tracks_unverified_quotes():
    _, row, cv, text, _ = list(cases())[3]
    outcome = solo("1,80,70,0,1,0,43,0,31,-1,22", row, cv, text)
    assert outcome["unsupported"] == 1 and not outcome["gap"]


def test_capacity_preserves_demand_and_rounds_whole_retries():
    assert capacity(3000, 1000, "groq") == 36
    assert capacity(6001, 100, "groq") == 0
    assert capacity(3500, 100, "groq", other_requests=80) == 0
    assert capacity(3000, 100, "small", other_neurons=8000) == 0
    profiles = projection(9, 2, prompt=4283, outputs={"large": 617, "small": 612})
    for count, maximum, pending in profiles.values():
        assert count == 1080 and maximum + pending == count
    assert profiles["small"][1] > profiles["large"][1]
