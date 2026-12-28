"""Offline paired selection. See QA/analysis/README.md for the snapshot contract."""
import argparse
from datetime import date, timedelta
import json
from pathlib import Path
from time import perf_counter
from urllib.parse import urlsplit

import pandas as pd

from pipeline.core_match import posting_key, text
from pipeline.core_shortlist import split_shortlist
from pipeline.evaluation_queue import _reserve_order, SECONDARY_SLOT_LIMIT
from pipeline.open_role_turns import admissions
from pipeline.retrieval import hybrid_rank, select_open_roles


def freeze(row, *, family, fresh, seen, eligible, apply_worthy=None, confirmed=None):
    """Allowlist permitted fields from a prepared row, excluding user evidence."""
    source = text(row.get("source")) or text(row.get("site"))
    url = posting_key(row.get("job_url"))
    key = posting_key(row.get("verified_posting_url")) or url
    if not source or not url or not text(family):
        raise ValueError("Every observation needs a source, URL and family")
    flags = ("_complete_source", "type_fit", "path_fit", "has_location_evidence")
    flags += tuple(name for name in ("_no_known_gap", "_early") if name in row)
    if not all(type(value) is bool for value in (seen, eligible, *(row[field] for field in flags))):
        raise ValueError("Selection flags must be booleans")
    if any(value is not None and type(value) is not bool for value in (fresh, apply_worthy, confirmed)):
        raise ValueError("Freshness, human labels and verdicts must be boolean or null")
    older = text(row.get("still_hiring")).lower() == "true"
    if older and fresh:
        raise ValueError("An older listing cannot also be fresh")
    host = urlsplit(url).hostname
    linkedin = "linkedin" in source.lower() or any(
        name == "linkedin.com" or name.endswith(".linkedin.com")
        for name in (host, urlsplit(key).hostname))
    return {
        **{field: text(row.get(field)) for field in (
            "title", "location", "company", "description", "listed_date", "hiring_route")},
        **{field: row[field] for field in flags},
        "path_matches": list(row["path_matches"]), "source": source,
        "job_url": url, "verified_posting_url": key, "posting_key": key,
        "still_hiring": older, "_current_window": not older, "linkedin": linkedin,
        "family": str(family), "fresh": fresh, "seen": seen, "eligible": eligible,
        "apply_worthy": apply_worthy, "confirmed": confirmed,
    }


def _observation(raw):
    return freeze(raw, family=raw["family"], fresh=raw["fresh"], seen=raw["seen"],
                  eligible=raw["eligible"], apply_worthy=raw.get("apply_worthy"),
                  confirmed=raw.get("confirmed"))


def _select(rows, profile, history, budget, wildcards, extra):
    # Remove unavailable channels *before* deduplication. A separately observed
    # employer copy can survive even if the LinkedIn copy was ranked first.
    pool = [r for r in rows if r["eligible"] and r["_complete_source"] and not r["seen"]]
    if not pool:
        return [], {}, 0
    frame = pd.DataFrame(pool).drop_duplicates("posting_key").reset_index(drop=True)
    paths, terms = profile["paths"], profile["skills"]
    window = select_open_roles(frame, terms, profile["level"], history=history, paths=paths,
                               primary_slots=budget)
    selected, reserve = split_shortlist(hybrid_rank(window, terms), budget - wildcards, wildcards, paths)
    if extra:
        selected = pd.concat([selected, _reserve_order(reserve).head(extra)], ignore_index=True)
    return selected.to_dict("records"), admissions(window), len(frame)


def _arm(days, profile, budget, disabled, *, wildcards, secondary, chronological, omit=None):
    start = perf_counter()
    history, daily = {}, []
    selected_families, fresh_hits, positive, independent = set(), set(), set(), set()
    all_hits, confirmed_families = set(), set()
    targets = {}
    completed = set()
    for index, (stamp, observations, retries) in enumerate(days):
        if chronological:
            observations = [dict(row, seen=True) if row["posting_key"] in completed else row
                            for row in observations]
        available = [r for r in observations if not (disabled and r["linkedin"]) and r["source"] != omit]
        picked, admitted, pool = _select(available, profile, history, budget, wildcards, secondary - retries)
        scored = {r["posting_key"] for r in picked if r["confirmed"] is not None}
        completed.update(scored)
        for key, token in admitted.items():
            previously, _ = history.get(token, (False, 0))
            history[token] = (previously or key in scored, index)
        positives = {r["family"] for r in observations if r["apply_worthy"] and not r["seen"]}
        direct = {r["family"] for r in observations if not r["linkedin"] and
                  r["apply_worthy"] and not r["seen"] and r["eligible"] and r["_complete_source"]}
        hits = {r["family"] for r in picked if r["apply_worthy"]}
        fresh = {r["family"] for r in picked if r["apply_worthy"] and r["fresh"]}
        chosen = {r["family"] for r in picked}
        supply, delivered = targets.setdefault(stamp, (set(), set()))
        supply.update(r["family"] for r in observations
                      if r["apply_worthy"] and r["fresh"] and not r["seen"])
        delivered.update(r["family"] for r in picked
                         if r["apply_worthy"] and r["fresh"] and r["confirmed"])
        daily.append({
            "run_index": index,
            "protected_retries": retries, "secondary_selected": max(0, len(picked) - budget),
            "known_hits_at": {str(k): len({r["family"] for r in picked[:k] if r["apply_worthy"]})
                              for k in (5, 7, 10, 35, 60)},
            "day": stamp.isoformat(), "observations": len(available),
            "complete_descriptions": sum(r["_complete_source"] for r in available),
            "already_seen": sum(r["seen"] for r in available),
            "eligible": pool, "selected": len(picked), "unselected_eligible": pool - len(picked),
            "selected_without_verdict": len(picked) - len(scored),
            "repeated_families": len(chosen & selected_families),
            "fresh_apply_worthy": len(fresh), "missed_positives": len(positives - hits),
            "independent_positives_missed": len(direct - hits),
            "unlabeled_selected": sum(r["apply_worthy"] is None for r in picked),
            "false_confirmations": sum(r["confirmed"] is True and r["apply_worthy"] is False for r in picked),
        })
        selected_families.update(chosen)
        fresh_hits.update(fresh)
        all_hits.update(hits)
        confirmed_families.update(r["family"] for r in picked if r["confirmed"] is True)
        positive.update(positives)
        independent.update(direct)
    return {
        "days": daily, "distinct_fresh_apply_worthy": len(fresh_hits),
        "calendar": [{"day": day.isoformat(), "known_fresh_supply": len(supply),
                      "known_fresh_confirmed": len(hits), "known_shortfall": len(supply - hits)}
                     for day, (supply, hits) in targets.items()],
        "distinct_known_positives": len(positive), "distinct_independent_positives": len(independent),
        "distinct_missed_positives": len(positive - all_hits),
        "distinct_independent_missed": len(independent - all_hits),
        "distinct_confirmed": len(confirmed_families),
        "replay_seconds": round(perf_counter() - start, 4), "inference_calls": 0,
        "replay_cost_usd": 0, "live_cost_usd": None, "live_seconds": None,
    }


def compare(snapshot):
    start = date.fromisoformat(snapshot["start"])
    span = snapshot.get("span", 7)
    if type(span) is not int or not 1 <= span <= 366:
        raise ValueError("Expected 1 to 366 calendar days")
    expected = {start + timedelta(days=i) for i in range(span)}
    budget = snapshot["budget"]
    if type(budget) is not int or budget < 1 or not snapshot["profiles"]:
        raise ValueError("Expected a positive selection budget and at least one profile")
    wildcards = snapshot.get("wildcards", 0)
    secondary = snapshot.get("secondary", 0)
    chronological = snapshot.get("chronological", False)
    if (type(wildcards) is not int or not 0 <= wildcards <= min(5, budget - 1)
            or type(secondary) is not int or not 0 <= secondary <= SECONDARY_SLOT_LIMIT
            or type(chronological) is not bool or budget > 35):
        raise ValueError("Invalid review capacity or replay mode")
    options = dict(wildcards=wildcards, secondary=secondary, chronological=chronological)
    omitted = snapshot.get("omit_one_at_a_time", [])
    if not isinstance(omitted, list) or any(not isinstance(s, str) or not s for s in omitted):
        raise ValueError("Expected a list of source names")
    reports = []
    for index, profile in enumerate(snapshot["profiles"]):
        days = {}
        for entry in profile["days"]:
            stamp = date.fromisoformat(entry["day"])
            sequence = entry.get("sequence", 0)
            if type(sequence) is not int or sequence < 0 or (stamp, sequence) in days or stamp not in expected:
                raise ValueError("Invalid or duplicate run outside comparison window")
            retries = entry.get("protected_retries", 0)
            if type(retries) is not int or not 0 <= retries <= min(secondary, budget):
                raise ValueError("Retries exceed available capacity")
            days[stamp, sequence] = ([_observation(row) for row in entry["rows"]], retries)
        ordered = [(day, rows, retries) for (day, _), (rows, retries) in sorted(days.items())]
        reports.append({
            "profile_index": index,
            "missing_days": [d.isoformat() for d in sorted(expected - {day for day, _, _ in ordered})],
            "unlabeled_observations": sum(row["apply_worthy"] is None for rows, _ in days.values() for row in rows),
            "normal": _arm(ordered, profile, budget, False, **options),
            "without_linkedin": _arm(ordered, profile, budget, True, **options),
            "without_source": [_arm(ordered, profile, budget, False, omit=source, **options)
                               for source in omitted],
        })
    return {"budget": budget, **options, "profiles": reports}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(json.loads(args.snapshot.read_text(encoding="utf-8"))), indent=2))
