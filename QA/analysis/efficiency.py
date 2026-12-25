"""Read only the redacted diagnostic rows from the synthetic efficiency benchmark."""
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
import json
from pathlib import Path
from statistics import median
import sys

from QA.efficiency_benchmark import build, cases
from pipeline.core_ai import _parse_ai_response, _score_posting

# Cloudflare neurons per million tokens, observed 2026-12-25.
# https://developers.cloudflare.com/workers-ai/platform/pricing/
RATES = {"large": (31818, 68182), "small": (18182, 27273),
         "granite": (1542, 10158), "llama": (4119, 34868)}
MODELS = ("groq", "large", "small", "llama", "granite")


@dataclass(frozen=True)
class Call:
    account: int
    model: str
    mode: str
    index: int
    prompt: int
    completion: int
    ms: int
    value: str

    def cost(self):
        a, b = RATES.get(self.model, (0, 0))
        return (a * self.prompt + b * self.completion) / 1_000_000


def read_calls(lines):
    seen = set()
    for line in lines:
        if not line.startswith("ROW "):
            continue
        _, pos, model, mode, index, x, y, ms, value = line.split()
        item = Call(int(pos), model, mode, int(index), int(x), int(y), int(ms), value)
        key = model, mode, item.index
        limit = 300 if mode == "solo" and model == "granite" else 12
        if (model not in MODELS or mode not in {"solo", "batch"} or
                mode == "solo" and model == "llama" or key in seen or
                not 0 <= item.index < limit or min(item.prompt, item.completion) <= 0 or
                item.account != (0 if model == "groq" else 1 + item.index % 3)):
            raise ValueError(f"Unexpected or duplicate observation {key}")
        seen.add(key)
        yield item


def solo(value, row, cv, body):
    """Replay score-affecting fields. Unmatched quotes are never invented."""
    valid, tech, exp, suspicious, verdict, *offsets = map(int, value.split(","))
    if (len(offsets) != 6 or any(v not in (0, 1) for v in (valid, suspicious, verdict))
            or not 0 <= tech <= 100 or not 0 <= exp <= 100):
        raise ValueError("Malformed fields")
    answer = dict(is_valid=bool(valid), tech_fit=tech, experience_fit=exp,
                  suspicious=bool(suspicious), verdict="Present" if verdict else "")
    bad = 0
    for j, (field, source) in enumerate((("cv_evidence", cv), ("role_evidence", body), ("gap_evidence", body))):
        start, size = offsets[2*j:2*j+2]
        if start < -2 or size < 0 or (start >= 0 and start + size > len(source)):
            raise ValueError("Invalid excerpt bounds")
        bad += int(start == -1)
        answer[field] = source[start:start+size] if start >= 0 else ""
    result = _score_posting(dict(row), _parse_ai_response(json.dumps(answer)), cv, body, "entry")
    return dict(actual=int(result["is_valid"]), raw_valid=valid, tech=tech, experience=exp,
                unsupported=bad, evidence=result["evidence_source"], gap=int(bool(result["gap_note"])),
                excluded=int(not result["is_valid"] and not result["review_lead"]))


def compare(calls, data, items):
    obs = {(c.model, c.mode, c.index): c for c in calls}
    rows = []
    for model in MODELS:
        for mode in ("batch", "solo"):
            if mode == "solo" and model == "llama":
                continue
            n = 300 if mode == "solo" and model == "granite" else 12
            for index in range(n):
                call = obs.get((model, mode, index))
                ids = data["groups"][index] if mode == "batch" else [index]
                for j, k in enumerate(ids):
                    name, row, cv, text, expected = items[k]
                    outcome = dict(model=model, mode=mode, index=index, case=name,
                                   scenario=name.rsplit("-", 1)[0], expected=int(expected), actual=None)
                    if call is None or call.value in ("invalid", "incomplete"):
                        outcome["status"] = call.value if call else "missing"
                    elif mode == "batch":
                        if len(call.value) != len(ids) or not set(call.value) <= {"Y", "N"}:
                            raise ValueError("Bad batch")
                        outcome.update(status="ok", actual=int(call.value[j] == "Y"))
                    else:
                        try:
                            outcome.update(solo(call.value, row, cv, text), status="ok")
                        except ValueError:
                            outcome["status"] = "invalid"
                    rows.append(outcome)
    return rows


def stats(rows):
    pairs = Counter((r["expected"], r["actual"]) for r in rows)
    return {name: pairs[k] for name, k in (
        ("tp", (1, 1)), ("fp", (0, 1)), ("tn", (0, 0)), ("fn", (1, 0)),
        ("unresolved_positive", (1, None)), ("unresolved_negative", (0, None)))}


def summary(rows, calls):
    groups = defaultdict(list)
    for row in rows:
        groups[row["mode"], row["model"]].append(row)
    result = {}
    for (mode, model), subset in groups.items():
        metrics = stats(subset)
        related = [c for c in calls if (c.mode, c.model) == (mode, model)]
        metrics.update(calls=len(related), prompt=sum(c.prompt for c in related),
                       output=sum(c.completion for c in related), neurons=round(sum(c.cost() for c in related), 4),
                       median_ms=median([c.ms for c in related]) if related else None,
                       unsupported=sum(r.get("unsupported", 0) > 0 for r in subset))
        result[mode + "_" + model] = metrics
    return result


def run(log_path, inputs_path):
    data = json.loads(inputs_path.read_text(encoding="utf-8-sig"))
    if data != build():
        raise ValueError("Prompts or fixture order changed. Use the benchmark revision.")
    calls = list(read_calls(log_path.read_text(encoding="utf-8-sig").splitlines()))
    rows = compare(calls, data, list(cases()))
    metrics = summary(rows, calls)
    with log_path.with_suffix(".csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)
    log_path.with_suffix(".metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    for key, details in metrics.items():
        print(key, *details.values())
    for i in range(1, 4):
        selected = [c for c in calls if c.account == i]
        print("account", i, len(selected), round(sum(c.cost() for c in selected), 3))


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]))
