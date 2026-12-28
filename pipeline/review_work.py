"""Resumable, profile-scoped review work and fair scheduling for the opt-in dispatcher."""
from collections import deque
from datetime import datetime, timedelta
import json
import logging
import time
from uuid import uuid4

import pandas as pd

from pipeline.review_dispatch import digest, now

log = logging.getLogger(__name__)
LEASE_SECONDS = 1200


def identity(user):
    # Restore checks trial rows individually. A toggle should never force
    # a repeat scrape for the remaining ordinary reviews.
    from pipeline.search_learning import FIELDS
    profile = {k: v for k, v in user.items() if k not in ("next_run_at", "_learning_sources", "_learning_returns", *FIELDS)}
    if "search_queries" in profile:
        profile["search_queries"] = [
            {k: v for k, v in query.items() if k not in ("id", "origin")}
            for query in profile["search_queries"]
        ]
    # Older snapshots may lack secondary location restrictions.
    return digest({"version": 2, "profile": profile})


def pending_users(client, users, load_user):
    """Return only due and active continuations. A continuation owns the original run ID."""
    instant = now()
    work = (client.table("review_work").select("run_id,user_id,retry_at,leased_until,delivering")
            .order("created").execute().data)
    due = []
    busy = set()
    for row in work:
        if row["user_id"] in busy:
            continue
        busy.add(row["user_id"])
        if row["delivering"] or max(datetime.fromisoformat(row[k]) for k in ("retry_at", "leased_until")) > instant:
            continue
        for profile in load_user(row["user_id"]):
            if profile["user_id"] == row["user_id"]:
                due.append(dict(profile, _resume_id=row["run_id"]))
    # Preserve next_run_at while a previous search is outstanding.
    return due + [u for u in users if u["user_id"] not in busy]


def cleanup(db):
    for table, column, age in (("review_decisions", "expires", 0), ("review_calls", "started", 7)):
        db.table(table).delete().lt(column, (now()-timedelta(days=age)).isoformat()).execute()


def records(frame):
    # Do not retain provider payloads, contacts, embeddings or arbitrary source columns.
    public = ("title company location description job_url job_url_direct verified_posting_url employer_dialog "
              "description_quality description_completeness posting_key origin source site "
              "home_country hiring_scope selected_paths path_fit type_fit still_hiring "
              "secondary_locations job_type_is_inferred location_is_inferred hiring_route "
              "path_matches valid_through palestine_board_reference "
              "pre_flagged_low_quality review_priority has_location_evidence _complete_source "
              "_no_known_gap _early _current_window date_posted job_type is_remote _trial_version _trial_expiry "
              "salary_source min_amount max_amount interval currency similarity weighted_score")
    safe = frame[[k for k in public.split() if k in frame]]
    return json.loads(safe.to_json(orient="records", date_format="iso", force_ascii=False))


class Work:
    def __init__(self, db, user, run_id):
        self.db, self.run, self.uid = db, run_id, user["user_id"]
        self.token = str(uuid4())
        self.profile = identity(user)
        self.delivering = False
        self.remaining = 0
        self.saved = False

    def _lease(self):
        return dict(lease=self.token, leased_until=(now()+timedelta(seconds=LEASE_SECONDS)).isoformat())

    def claim(self):
        row = (self.db.table("review_work").update(self._lease()).eq("run_id", self.run)
               .eq("user_id", self.uid).eq("delivering", False).lte("leased_until", now().isoformat())
               .lte("retry_at", now().isoformat()).execute().data)
        if not row:
            return None
        state = row[0]["payload"]
        self.saved = True
        self.remaining = row[0]["remaining"]
        return state

    def _write(self, fields):
        rows = (self.db.table("review_work").update(fields).eq("run_id", self.run)
                .eq("user_id", self.uid).eq("lease", self.token).eq("delivering", False).execute().data)
        if not rows:
            raise LostLease()

    def start(self, primary, reserve, admitted, stats, replace=False):
        size = len(primary)+len(reserve)
        payload = dict(primary=records(primary), reserve=records(reserve), admitted=admitted,
                       profile=self.profile, stats=stats, captured=now().isoformat())
        fields = dict(payload=payload, remaining=size, **self._lease())
        if replace:
            self._write(fields)
        else:
            self.db.table("review_work").insert(dict(run_id=self.run, user_id=self.uid, **fields)).execute()
        self.saved = True
        self.remaining = size

    def pause(self, seconds):
        self._write(dict(remaining=self.remaining, leased_until=now().isoformat(),
                         retry_at=(now()+timedelta(seconds=seconds)).isoformat()))

    def heartbeat(self):
        self._write(dict(remaining=self.remaining, **self._lease()))

    def begin_delivery(self):
        # A crashed delivery must be reconciled, never silently sent twice.
        self._write(dict(delivering=True, payload={}, remaining=0))
        self.delivering = True

    def stale(self, state):
        return state["profile"] != self.profile or (
            now()-datetime.fromisoformat(state["captured"]) >= timedelta(hours=24))


class LostLease(Exception):
    pass


def restore(state, tracker, blocked, *, user=None):
    """Recheck seen and blocked rules and retain the verified source for short deferrals."""
    from pipeline.core_posting import PostingDescription, _posting_cache_key
    from pipeline.core_match import listing_key, text
    from pipeline.core_shortlist import company_blocked
    from pipeline.search_learning import active
    cache = {}
    blocked = {text(company).casefold() for company in blocked}

    def frame(rows):
        accepted = []
        for row in rows:
            if row.get("_trial_version"):
                if (not user or not active(user)
                        or row["_trial_version"] != f"{user['learning_revision']}:{user['learning_changed_at']}"):
                    continue
                try:
                    if datetime.fromisoformat(row["_trial_expiry"]) <= now():
                        continue
                except (KeyError, TypeError, ValueError):
                    continue
            if (tracker.is_seen(listing_key(row)) or tracker.is_seen(row.get("verified_posting_url"))
                    or tracker.is_seen(row.get("job_url_direct"))
                    or tracker.is_repost(row) is True
                    or company_blocked(row, blocked)):
                continue
            if row.get("description_quality") in ("verified", "source") and row.get("description"):
                cache[_posting_cache_key(row)] = PostingDescription(
                    row["description"], row["description_quality"],
                    row.get("verified_posting_url") or row["job_url"])
            accepted.append(row)
        return pd.DataFrame(accepted)
    return frame(state["primary"]), frame(state["reserve"]), cache


def evaluate_turns(primary, reserve, evaluate, router, work, flush, audit):
    """Yield control after every candidate. Never count an unanswered call as a decision."""
    audit.stage(primary, "primary")
    audit.stage(reserve, "reserve")
    pending = deque(range(len(primary)+len(reserve)))
    pool = pd.concat([primary, reserve], ignore_index=True)
    results = {}
    attempts = {}
    start = time.monotonic()
    last_heartbeat = start
    while pending:
        if time.monotonic()-last_heartbeat >= 120:
            work.heartbeat()
            last_heartbeat = time.monotonic()
        idx = pending[0]
        frame = pool.iloc[[idx]]
        router.wait = 0
        result = evaluate(frame, provider="coordinated", router=router)
        flush()
        if result["evaluation_failed"].iat[0]:
            attempts[idx] = attempts.get(idx, 0)+1
            wait = router.wait or 60
            if wait > 65 or attempts[idx] > 3 or time.monotonic()-start > 900:
                work.pause(wait)
                log.info("Review work deferred: %d pending, retry in %ds.", len(pending), wait)
                return None
            audit.stage(frame, "retry")
            yield wait
            continue
        results[idx] = result
        pending.popleft()
        work.remaining = len(pending)
        if len(results)%5 == 0:
            work.heartbeat()
        if pending:
            yield 0
    log.info("Coordinated reviews: %d tasks, %d calls, %d cached.",len(results),router.attempts,router.hits)
    return pd.concat(list(results.values()), ignore_index=True)


def round_robin(steps, clock=time.monotonic, sleep=time.sleep):
    queue = deque((0, it) for it in steps)
    failures = 0
    while queue:
        at, it = queue.popleft()
        if at > clock():
            queue.append((at, it))
            delay = min(t for t, _ in queue)-clock()
            if delay > 0:
                sleep(delay)
            continue
        try:
            delay = next(it)
        except StopIteration as done:
            failures += int(done.value is False)
        else:
            queue.append((clock()+delay, it))
    return failures
