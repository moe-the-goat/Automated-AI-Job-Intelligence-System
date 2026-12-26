"""Per-search retrieval. No feedback writes or model calls."""
from collections import Counter
from itertools import groupby
import math
import re

import pandas as pd

from pipeline.core_match import EARLY_CAREER, _EXPECTED_UNDERGRAD, text, experience_gap, is_internship
from pipeline.core_shortlist import choose_coverage
from pipeline.cv_evidence import skills
from pipeline.open_role_turns import BASE_OPEN_ROLES, fingerprint

# Older jobs must come from a current first-party published jobs response.
# The cap applies after seen, role, authorization and employer filters.
MAX_OPEN_ROLES = 20  # Also bounded by app migration 0034.
_GENERIC_TERMS = {"git", "github", "gitlab", "rest", "ci/cd"}


def _delivery_topics(value, *, candidate):
    """Ranking evidence only. A skills list doesn't demonstrate delivery."""
    topics = set()
    for line in re.split(r"\n|(?<=[.!?])\s+", value):
        if not re.search(r"\b(?:shipped|deployed|launched|released|live)\b", line, re.I):
            continue
        if re.search(r"\b(?:never|not|no|without|haven['’]t|plan to|want to)\b", line, re.I):
            continue
        if not candidate and not re.search(r"\b(?:you|experience|candidates?)\b", line, re.I):
            continue
        topics.update(skills(line))
        if re.search(r"\b(?:AI|LLMs?|machine learning|artificial intelligence)\b", line, re.I):
            topics.add("ai")
    return topics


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


def select_open_roles(frame, cv, level, *, history=None, paths=(), primary_slots=None):
    """Rotate admitted roles, prioritizing untouched postings before retries.

    Preserve route, career path, junior and employer diversity within a turn.
    A rejected or deferred posting must not take the first slot every day.
    """
    if frame.empty or "still_hiring" not in frame:
        return frame
    older = frame["still_hiring"].eq(True)
    if not older.any():
        return frame
    # Keep every current listing for verification. Local jobs can reserve
    # space even before their full description arrives, but origin alone
    # says nothing about a user's preferred role, job type or eligibility.
    limit = MAX_OPEN_ROLES
    if primary_slots is not None:
        priority = frame["_complete_source"].eq(True)
        if "origin" in frame:
            priority |= frame["origin"].eq("local")
        priority &= frame["path_fit"].eq(True) & frame["type_fit"].eq(True) & frame["has_location_evidence"].eq(True)
        # Use the same experience check as the older candidates. A known
        # mismatch can still be reviewed but should not claim space upfront.
        priority &= ~older
        complete = priority & frame["_complete_source"].eq(True)
        if complete.any():
            priority.loc[complete] = frame.loc[complete, "description"].map(
                lambda body: not experience_gap(body, level, cv))
        spare = primary_slots - int(priority.sum())
        limit = min(limit, max(BASE_OPEN_ROLES, spare))
    profile = skills(cv)
    resume = cv.partition("\n\n=== PUBLIC GITHUB PROJECTS ===")[0] if level == "entry" else ""
    years = {match[1] for match in _EXPECTED_UNDERGRAD.finditer(resume)}
    delivered = _delivery_topics(resume, candidate=True)
    ranked = []
    turns = {}
    for idx, row in frame[older].iterrows():
        if not (row["_complete_source"] and row["path_fit"] and row["type_fit"]
                and row["has_location_evidence"] and text(row["source"]).startswith("ats_")
                and text(row["job_url"]).startswith("https://")):
            continue
        body = row["description"]
        if experience_gap(body, level, cv):
            continue
        matched = profile & skills(body)
        overlap = len(matched)
        junior = bool(EARLY_CAREER.search(row["title"]))
        if not overlap and not junior:
            continue
        previous = history.get(fingerprint(row)) if history else None
        turns[idx] = (1 + int(previous[0]), previous[1]) if previous else (0, 0)
        listed = text(row["listed_date"])
        early = level == "entry" and junior
        cohort = re.search(r"\b(?:graduate|new grad)(?: class of)?[ -]+(20\d\d)\b", row["title"], re.I)
        aligned = early and (
            (cohort is not None and years == {cohort[1]} and not is_internship(row))
            or bool(delivered & _delivery_topics(body, candidate=False)))
        # Within an employer, favor relevant technologies over generic
        # tooling. Keep the first pass across different employers intact.
        supported = aligned or bool(matched - _GENERIC_TERMS)
        ranked.append(((early, supported, aligned, min(6, overlap),
                        "" if listed == "date unknown" else listed, overlap), idx))
    # Keep junior roles first, then interleave employers within each tier.
    # Backfill unused space instead of enforcing a hard employer cap.
    employers = Counter()
    first_locations = {}

    def rank(item):
        (early, *_), idx = item
        row = frame.loc[idx]
        key = (turns[idx], early, text(row.get("company")).casefold())
        # Keep distinct requisitions. Give another city for the same title
        # a later place within this turn, without losing route coverage.
        role = (key, text(row.get("title")).casefold(), text(row.get("hiring_route")))
        location = text(row.get("location")).casefold()
        alternate = bool(key[2] and location and first_locations.setdefault(role, location) != location)
        employers[key] += 1
        return (turns[idx], not early, alternate, employers[key])
    # Preserve the capped score and recency first. Resolve remaining ties
    # by full overlap and then URL, never the order in which boards returned.
    ranked.sort(key=lambda item: frame.at[item[1], "job_url"])
    ranked.sort(key=lambda item: item[0], reverse=True)
    diversified = sorted(ranked, key=rank)
    chosen = []
    for turn, group in groupby(diversified, key=lambda item: turns[item[1]]):
        # Extra places are for jobs still waiting for a first verdict.
        if turn[0] == 2:
            limit = min(limit, BASE_OPEN_ROLES)
        space = limit - len(chosen)
        if space <= 0:
            break
        indices = [idx for _, idx in group]
        if len(indices) > space:
            pool = [(idx, frame.at[idx, "hiring_route"] if "hiring_route" in frame else "",
                     frame.at[idx, "path_matches"] if "path_matches" in frame else ())
                    for idx in indices]
            reserved = choose_coverage(pool, paths, space)
            indices = reserved + [idx for idx in indices if idx not in reserved]
        chosen.extend(indices[:space])
        if len(chosen) >= limit:
            break
    result = pd.concat([frame[~older], frame.loc[chosen]], ignore_index=True)
    if level == "entry":
        result["_early"] = result["title"].str.contains(EARLY_CAREER)
    return result


def hybrid_rank(frame, cv):
    """Fuse semantic order with BM25 over explicit technologies within this pool.

    Only promote positive lexical hits. Preserve the original order on ties
    and in the absence of supported skills. Never turn retrieval into approval.
    """
    if frame.empty:
        return frame
    terms = skills(cv) - _GENERIC_TERMS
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
