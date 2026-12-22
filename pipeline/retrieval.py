"""Per-search retrieval. No feedback writes or model calls."""
from collections import Counter
import math
import re

import pandas as pd

from pipeline.core_match import text, experience_gap
from pipeline.cv_evidence import skills

# Older jobs must come from a current first-party published jobs response.
# The cap applies after seen, role, authorization and employer filters.
MAX_OPEN_ROLES = 10
_EARLY = re.compile(r"\b(?:graduate|early career|junior|entry.level|intern(?:ship)?|associate)\b", re.I)


def employer_windows(raw, hours, filter_fn):
    """Mark listings outside the user's window without changing shared cache rows."""
    # Include even long-running evergreen openings if still listed this tick.
    pool = filter_fn(raw, hours_old=24 * 365 * 10).copy()
    if pool.empty:
        return pool
    now = pd.Timestamp.now(tz="UTC")
    dates = pd.to_datetime(pool["date_posted"], format="mixed", errors="coerce", utc=True) if (
        "date_posted" in pool) else pd.Series(pd.NaT, index=pool.index, dtype="datetime64[ns, UTC]")
    fresh = dates.between(now - pd.Timedelta(hours=hours), now)
    pool["still_hiring"] = ~fresh
    pool["listed_date"] = dates.dt.strftime("%Y-%m-%d").fillna("date unknown")
    return pool.loc[dates.isna() | dates.le(now)]


def select_open_roles(frame, cv, level):
    if frame.empty or "still_hiring" not in frame:
        return frame
    older = frame["still_hiring"].eq(True)
    if not older.any():
        return frame
    profile = skills(cv)
    ranked = []
    for idx, row in frame[older].iterrows():
        if not (row["_complete_source"] and row["path_fit"] and row["type_fit"]
                and row["has_location_evidence"] and text(row["source"]).startswith("ats_")
                and text(row["job_url"]).startswith("https://")):
            continue
        body = row["description"]
        if experience_gap(body, level, cv):
            continue
        overlap = len(profile & skills(body))
        junior = bool(_EARLY.search(row["title"]))
        if not overlap and not junior:
            continue
        ranked.append(((level == "entry" and junior, min(6, overlap), row["listed_date"]), idx))
    # Keep junior roles first, then interleave employers within each tier.
    # Backfill unused space instead of enforcing a hard employer cap.
    turns = Counter()
    def rank(item):
        (early, _, _), idx = item
        key = (early, text(frame.loc[idx].get("company")).casefold())
        turns[key] += 1
        return (not early, turns[key])
    diversified = sorted(sorted(ranked, reverse=True), key=rank)
    chosen = [idx for _, idx in diversified[:MAX_OPEN_ROLES]]
    result = pd.concat([frame[~older], frame.loc[chosen]], ignore_index=True)
    if level == "entry":
        result["_early"] = result["title"].str.contains(_EARLY)
    return result


def hybrid_rank(frame, cv):
    """Fuse semantic order with BM25 over explicit technologies within this pool.

    Only promote positive lexical hits. Preserve the original order on ties
    and in the absence of supported skills. Never turn retrieval into approval.
    """
    if frame.empty:
        return frame
    terms = skills(cv) - {"git", "github", "gitlab", "rest", "ci/cd"}
    if not terms:
        return frame
    docs = []
    for row in frame.to_dict("records"):
        title = skills(text(row.get("title")))
        body = text(row.get("description")) if row.get("_complete_source") else ""
        doc = Counter({term: 2 for term in title})
        for clause in re.split(r"[\n;]|(?<=[.!?])\s+", body[:12000]):
            doc.update(skills(clause))
        docs.append(doc)
    freq = Counter(t for doc in docs for t in doc)
    mean = sum(sum(doc.values()) for doc in docs) / len(docs)
    if not mean:
        return frame
    scores = []
    for doc in docs:
        norm = 1.2 * (.25 + .75 * sum(doc.values()) / mean)
        scores.append(sum(math.log1p((len(docs) - freq[t] + .5) / (freq[t] + .5))
                          * doc[t] * 2.2 / (doc[t] + norm) for t in sorted(terms & doc.keys())))
    lexical = pd.Series(scores).rank(method="min", ascending=False)
    ranked = frame.copy()
    ranked["_lexical"] = scores
    ranked["_fusion"] = [1 / (61 + i) + (1 / (60 + lexical[i]) if score else 0)
                         for i, score in enumerate(scores)]
    return ranked.sort_values("_fusion", ascending=False, kind="stable").reset_index(drop=True)


def still_hiring_label(row):
    if text(row.get("still_hiring")).lower() != "true":
        return ""
    return "Still hiring · Listed by employer · " + (text(row.get("listed_date")) or "date unknown")
