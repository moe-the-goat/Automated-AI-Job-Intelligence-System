"""Inspect registered employers offline or explicitly sample public listings."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json

from pipeline.core_match import EARLY_CAREER, classify_posting_location
from pipeline.core_posting import source_description
from pipeline.core_search import _board_counts, employer_boards
from pipeline.employer_inventory import observe


def check(spec):
    """Use the same reader, payload validation and limits as a shared refresh."""
    now = datetime.now(timezone.utc)
    result = observe(spec, {}, "audit", now)
    rows = result["p_rows"] or []
    counts = _board_counts(rows, now)
    evidence = Counter()
    early = Counter()
    for row in rows:
        if source_description(row).quality != "source":
            label = "incomplete"
        else:
            state, _, route = classify_posting_location(row)
            label = route if state == "eligible" and route else state
        evidence[label] += 1
        if EARLY_CAREER.search(row["title"]):
            early[label] += 1
    return {
        "company": spec[2], "status": result["p_status"], "listings": len(rows),
        "age": {key: counts.get(key, 0) for key in ("fresh", "older", "unknown")},
        "location_evidence": dict(evidence), "early_career_by_location": dict(early),
    }


def report(tokens=(), live=False):
    boards = [spec for spec in employer_boards() if not tokens or spec[1] in tokens]
    if set(tokens) - {spec[1] for spec in boards}:
        raise ValueError("Use registered employer tokens only")
    if not live:
        return {token: name for _, token, name in boards}
    with ThreadPoolExecutor(max_workers=3) as pool:
        return {spec[1]: result for spec, result in zip(boards, pool.map(check, boards))}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tokens", nargs="*", help="Exact board tokens, default all registered employers")
    parser.add_argument("--check-boards", action="store_true", help="Read official public job feeds")
    args = parser.parse_args()
    print(json.dumps(report(args.tokens, args.check_boards), ensure_ascii=False, indent=2))
