"""Bounded, per-search description checks and private source accounting."""
from collections import Counter, defaultdict
import re
from datetime import datetime, timezone
from time import monotonic, sleep
from zlib import crc32

import pandas as pd
from pipeline import source_access

from pipeline.core_ai import _prepare_posting
from pipeline.core_match import EARLY_CAREER, experience_gap, posting_key, text
from pipeline.core_posting import (
    ProbeBudget, _bucket, observe_fetches, resolve_posting_description, supported_posting,
    use_feed_description, source_description,
)
from pipeline.core_shortlist import shortlist_metadata
from pipeline.core_supabase import linkedin_signature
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

    def summary(self):
        totals = Counter()
        for counts in self.counts.values():
            totals.update(counts)
        return dict(deferred=totals["deferred"], dashboard_only=totals["dashboard_only"],
                    unscored=max(0, totals["ranked"] - totals["scored"]),
                    gap_evidence=totals["gap_evidence"])

    def outcomes(self, scored, unique, digest):
        """One terminal disposition per selected observation. No quotes or identifiers."""
        remaining = Counter(unique["posting_key"])
        mailed = set(digest["posting_key"])
        for row in scored.to_dict("records"):
            counts = self.counts[source(row)]
            key = row["posting_key"]
            if not remaining[key]:
                counts["out_duplicate"] += 1
                continue
            remaining[key] -= 1
            if row.get("evaluation_failed"):
                outcome = "failed"
            elif not row.get("verdict_received"):
                outcome = "skipped"
            elif row.get("is_valid"):
                outcome = "match"
            elif row.get("review_lead"):
                outcome = "review"
            else:
                outcome = "reject"
            counts["out_" + outcome] += 1
            if outcome in ("match", "review") and key not in mailed:
                counts["dashboard_only"] += 1
            if outcome in ("review", "reject"):
                for field, flag in (("path_fit", "path"), ("type_fit", "type"),
                                    ("has_cv_evidence", "evidence"), ("logistics_fit", "location")):
                    if field in row and not row[field]:
                        counts["gap_" + flag] += 1
                for field in ("experience_fit", "tech_fit"):
                    if field in row and row[field] < 55:
                        counts["gap_" + field] += 1


def _probe_order(rows, cv, level):
    # Spread opportunities across employers before taking more of the same.
    profile = skills(cv)
    day = datetime.now(timezone.utc).date().toordinal()
    def priority(row):
        return (row.get("origin") == "local" or bool(row["hiring_route"]),
                row["path_fit"], bool(text(row.get("job_url_direct"))),
                level == "entry" and bool(EARLY_CAREER.search(row["title"])),
                len(skills(row["title"]) & profile),
                (crc32(str(row["posting_key"]).encode()) + day * 2654435761) % 2**32)
    ordered = sorted(rows, key=priority, reverse=True)
    seen = Counter()
    def turn(row):
        key = text(row["company"]).casefold() or row["posting_key"]
        seen[key] += 1
        return (not row["path_fit"], seen[key], not bool(row["hiring_route"]),
                level == "entry" and not EARLY_CAREER.search(row["title"]))
    # Give each independent host a probe before a second request to any
    # host. Redistribute unused turns; do not expand the overall budget.
    # Regional and global LinkedIn aliases share a turn and cooldown.
    hosts = Counter()
    def host_turn(row):
        direct = text(row.get("job_url_direct"))
        url = direct if supported_posting(direct, alternate=True) else row["job_url"]
        host = _bucket(url)
        hosts[host] += 1
        return (hosts[host], host == "linkedin.com")
    return sorted(sorted(ordered, key=turn), key=host_turn)


def before_ranking(frame, paths, cv, level, cache, audit, *, limit=60, seconds=150, budget=None, tracker=None):
    """Resolve exact postings before embedding. Never score an empty fallback."""
    if frame.empty:
        return frame
    ready, pending = [], []
    for row in frame.to_dict("records"):
        original = text(row.get("job_url"))
        direct = text(row.get("job_url_direct"))
        alternate = supported_posting(direct, alternate=True) and posting_key(direct) != posting_key(original)
        if tracker is not None and ((alternate and tracker.is_seen(direct)) or tracker.is_repost(row) is True):
            audit.counts[source(row)]["seen_direct"] += 1
            continue
        if row["_complete_source"] and not alternate:
            ready.append(row)
        elif not alternate and (not supported_posting(original) or source(row) == "careers_page"):
            quality = source_description(row).quality
            audit.counts[source(row)]["unsupported_" + quality] += 1
        elif not alternate and not source_access.can_read(original):
            # Old partial rows cannot consume a probe or delay permitted hosts.
            audit.counts[source(row)]["restricted"] += 1
        else:
            pending.append(row)
    ordered = _probe_order(pending, cv, level)
    budget = budget or ProbeBudget()
    deadline = monotonic() + seconds
    result, seen = [], set()
    probes = 0
    linkedin_next = 0
    # Service independent hosts before waiting. A typical 60-second
    # cooldown can fit in this pass. Never expand the overall deadline.
    cooldown_wait = min(120.0, seconds)
    queue = ready + ordered
    first_pass = len(queue)
    for i, row in enumerate(queue):
        counts = audit.counts[source(row)]
        if i >= len(ready):
            original = text(row.get("job_url"))
            direct = text(row.get("job_url_direct"))
            urls = [url for url, alternate in ((direct, True), (original, False))
                    if supported_posting(url, alternate=alternate) and source_access.can_read(url)]
            # Honor host cooldowns. A direct employer link is independent
            # of a blocked aggregator. Only pace reads of LinkedIn itself.
            reason = ""
            delay = min(budget.delay(url) for url in urls)
            if delay > 0 and i < first_pass:
                queue.append(row)
                continue
            if 0 < delay <= cooldown_wait and probes < limit and monotonic() + delay < deadline:
                sleep(delay)
                cooldown_wait -= delay
                counts["resumed_after_wait"] += 1
            if all(budget.delay(url) > 0 for url in urls):
                reason = "rate"
            elif probes >= limit:
                reason = "limit"
            else:
                linkedin = posting_key(urls[0]).startswith("https://www.linkedin.com/jobs/view/")
                wait = max(0, linkedin_next - monotonic()) if linkedin else 0
                if monotonic() + wait >= deadline:
                    reason = "time"
            if reason:
                if row["_complete_source"] and use_feed_description(row, cache).quality == "source":
                    counts["kept_source"] += 1
                else:
                    counts["deferred"] += 1
                    counts["deferred_" + reason] += 1
                    continue
            else:
                if wait:
                    sleep(wait)
                if linkedin:
                    linkedin_next = monotonic() + 1.2
                counts["probed"] += 1
                probes += 1
                with observe_fetches(counts, budget):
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
        checked.update(description=body, _complete_source=True)
        signature = linkedin_signature(checked)
        if (key in seen or signature in seen
                or (tracker is not None and (tracker.is_seen(key) or tracker.is_repost(checked) is True))):
            counts["duplicate"] += 1
            continue
        seen.add(key)
        if signature:
            seen.add(signature)
        checked.update(shortlist_metadata(checked, paths, body))
        checked["_no_known_gap"] = not experience_gap(body, level, cv)
        checked["_early"] = level == "entry" and bool(EARLY_CAREER.search(row["title"]))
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
