"""Bounded, per-search description checks and private source accounting."""
from collections import Counter, defaultdict
import re
from time import monotonic

import pandas as pd

from pipeline.core_ai import _prepare_posting
from pipeline.core_match import experience_gap, posting_key, text
from pipeline.core_posting import observe_fetches, resolve_posting_description
from pipeline.core_shortlist import shortlist_metadata
from pipeline.cv_evidence import skills


def source(row):
    label = text(row.get("source")) or text(row.get("site")) or text(row.get("origin"))
    return label.lower() if re.fullmatch(r"[a-zA-Z0-9_-]{1,48}", label) else "other"


class Funnel:
    """No job text, URLs, account IDs, prompts or personal fields."""
    def __init__(self):
        self.counts = defaultdict(Counter)

    def stage(self, frame, name):
        for row in frame.to_dict("records"):
            self.counts[source(row)][name] += 1


_EARLY = re.compile(r"\b(?:junior|graduate|entry.level|intern(?:ship)?|trainee|associate)\b", re.I)


def _probe_order(rows, cv, level):
    # Spread opportunities across employers before taking more of the same.
    profile = skills(cv)
    def priority(row):
        return (row.get("origin") == "local" or bool(row["hiring_route"]),
                row["path_fit"], bool(text(row.get("job_url_direct"))),
                level == "entry" and bool(_EARLY.search(row["title"])),
                len(skills(row["title"]) & profile))
    ordered = sorted(rows, key=priority, reverse=True)
    seen = Counter()
    def turn(row):
        key = text(row["company"]).casefold() or row["posting_key"]
        seen[key] += 1
        return (not (row.get("origin") == "local" or row["hiring_route"]), seen[key])
    return sorted(ordered, key=turn)


def before_ranking(frame, paths, cv, level, cache, audit, *, limit=60, seconds=150):
    """Resolve exact postings before embedding. Never score an empty fallback."""
    if frame.empty:
        return frame
    ready, pending = [], []
    for row in frame.to_dict("records"):
        (ready if row["_complete_source"] and not text(row.get("job_url_direct")) else pending).append(row)
    ordered = _probe_order(pending, cv, level)
    deadline = monotonic() + seconds
    result = []
    seen = set()
    for i, row in enumerate(ready + ordered):
        counts = audit.counts[source(row)]
        if i >= len(ready):
            if i - len(ready) >= limit or monotonic() >= deadline:
                counts["deferred"] += 1
                continue
            counts["probed"] += 1
            with observe_fetches(counts):
                posting = resolve_posting_description(row, cache, find_employer=True)
            if posting.quality == "verified":
                counts["recovered"] += 1
            if posting.quality not in {"verified", "source"}:
                counts[posting.quality] += 1
                continue
        checked, body, skip = _prepare_posting(row, level, cache, cv)
        if skip:
            counts[skip["skip_category"]] += 1
            continue
        key = posting_key(checked.get("verified_posting_url")) or row["posting_key"]
        if key in seen:
            counts["duplicate"] += 1
            continue
        seen.add(key)
        checked.update(description=body, _complete_source=True)
        checked.update(shortlist_metadata(checked, paths, body))
        checked["_no_known_gap"] = not experience_gap(body, level, cv)
        checked["_early"] = level == "entry" and bool(_EARLY.search(row["title"]))
        checked["_current_window"] = text(row.get("still_hiring")).lower() != "true"
        counts["ready"] += 1
        if checked["has_location_evidence"]:
            counts["located"] += 1
        result.append(checked)
    return pd.DataFrame(result) if result else frame.iloc[:0].copy()


def digest_leads(leads, minimum):
    """At most two evidence-backed regional leads. Other leads stay in the dashboard."""
    if leads.empty:
        return leads
    mask = (leads["match_percentage"].ge(minimum) & leads["experience_fit"].ge(55)
            & leads["path_fit"].eq(True) & leads["type_fit"].eq(True)
            & leads["has_cv_evidence"].eq(True) & leads["gap_note"].map(text).eq("")
            & leads["description_quality"].isin(["verified", "source"])
            & leads["hiring_route"].eq("regional"))
    return leads.loc[mask].head(2)
