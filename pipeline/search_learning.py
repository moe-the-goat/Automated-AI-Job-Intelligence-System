"""Private, bounded tie breaks. No edits to queries, embeddings, scores or feedback."""
import os
import logging
import re
from datetime import datetime, timedelta, timezone
from collections import defaultdict
from hashlib import sha256
from math import isfinite

from pipeline.core_match import posting_key, text, is_internship, classify_posting_location
from pipeline.cv_evidence import positive, skills
from pipeline.funnel import source
from pipeline.learning_cost import execute, measured

WARMUP = 10
FIELDS = ("search_learning_enabled", "learning_revision", "learning_changed_at", "learning_window_days")
logger = logging.getLogger(__name__)
MAX_MOVES = 3
_FLAGS = ("_complete_source", "_current_window", "path_fit", "type_fit",
          "_no_known_gap", "has_location_evidence")


def _hash(value):
    return sha256(value.encode()).hexdigest()[:24]


def active(user):
    return (user.get("search_learning_enabled") is True and all(user.get(k) for k in FIELDS)
            and os.getenv("DISABLE_SEARCH_LEARNING", "").lower() not in {"1", "true", "yes", "on"})


@measured
def capture(user, search, site, jobs):
    """Keep query provenance local to this run, outside all shared frames."""
    mapping = user.get("_learning_sources")
    if mapping is None:
        return
    try:
        identity = (search["id"], search["origin"])
        for url in jobs.get("job_url", []):
            key = (site.lower(), posting_key(url))
            mapping.setdefault(key, set()).add(identity)
    except Exception:
        # Incomplete attribution must never affect scraping or rewards.
        user["_learning_sources"] = None


def _eligible(row):
    return (all(row.get(k) is True for k in _FLAGS)
            and row.get("hiring_route") in ("local", "remote")
            and classify_posting_location(row, home_country=text(row.get("home_country")) or "Palestine")[::2]
            == ("eligible", row["hiring_route"])
            and not any(text(row.get(k)).lower() == "true" for k in
                        ("suspicious", "pre_flagged_low_quality", "_graduate_intake", "still_hiring"))
            and bool(text(row.get("company")) and posting_key(row.get("posting_key"))))


def _peers(left, right):
    score = left.get("match_percentage")
    if not isinstance(score, (float, int)) or not 0 < score <= 100 or score != right.get("match_percentage"):
        return False
    if not (_eligible(left) and _eligible(right)):
        return False
    for key in ("origin", "hiring_route", "path_matches", "job_type", "_early"):
        if left.get(key) != right.get(key):
            return False
    if is_internship(left) != is_internship(right):
        return False
    for key in ("similarity", "weighted_score"):
        values = [row.get(key) for row in (left,right)]
        if any(not isinstance(v,(int,float)) or not isfinite(v) or v <= 0 for v in values):
            return False
        if abs(values[0] - values[1]) > 0.02:
            return False
    return True


class Learning:
    def __init__(self, user):
        self.enabled = user.get("search_learning_enabled") is True
        self.uid, self.revision = user["user_id"], user["learning_revision"]
        self.scope = _hash(f"v1:{user['user_id']}:{user['learning_revision']}")
        self.signals = {"scope": self.scope, "hits": []}
        self.moves = 0
        self.reposts = set()
        self.queries = user.get("_learning_sources", {})
        self.terms = set()
        cv = user["cv_text"].partition("=== PUBLIC GITHUB PROJECTS ===")[0]
        for line in cv.splitlines():
            if positive(line, line):
                self.terms.update(skills(line))
        self.terms -= {"git","github","gitlab","rest","ci/cd"}

    def _overlap(self, row):
        return self.terms & skills(text(row.get("title")) + " " + text(row.get("description"))[:6000])

    def _channel(self, row):
        paths = sorted(row.get("path_matches") or ())
        query = None
        if not text(row.get("source")) and row.get("origin") == "global" and text(row.get("site")):
            keys = self.queries.get((source(row), posting_key(row.get("job_url"))), set())
            if len(keys) != 1:
                return None
            query = next(iter(keys))
            if not query[0] or query[1] not in ("auto", "manual"):
                return None
        return _hash(str((self.scope, source(row), query, paths, row["hiring_route"])))

    def observe(self, frame):
        """Observe the original candidate pool independently of verdicts and ordering."""
        if not self.enabled:
            return
        seen = set()
        for row in frame.to_dict("records"):
            if row.get("job_url") in self.reposts or not _eligible(row) or not self._overlap(row):
                continue
            company = " ".join(row["company"].casefold().split())
            vacancy = _hash(self.scope + posting_key(row["posting_key"]))
            channel = self._channel(row)
            if vacancy in seen or not channel:
                continue
            seen.add(vacancy)
            self.signals["hits"].append([vacancy, _hash(self.scope + company), channel])
            if len(seen) == 100:
                break

    def rank(self, frame, history):
        """Only swap disjoint neighbors. Keep every row and all original values."""
        if not self.enabled or len(history) < WARMUP or len(frame) < 2:
            return frame
        employers, runs = defaultdict(set), defaultdict(set)
        seen = set()
        for turn, record in enumerate(history):
            if record["scope"] != self.scope:
                return frame
            for vacancy, company, channel in record["hits"]:
                if vacancy in seen:
                    continue
                seen.add(vacancy)
                employers[channel].add(company)
                runs[channel].add(turn)
        proven = {key for key in runs if len(runs[key]) >= 3 and len(employers[key]) >= 2}
        order = list(range(len(frame)))
        rows = frame.to_dict("records")
        i = 0
        while i+1 < len(rows) and self.moves < MAX_MOVES:
            a, b = rows[i:i+2]
            if (not any(r.get("job_url") in self.reposts for r in (a,b))
                    and _peers(a,b) and self._channel(b) in proven and self._channel(a)
                    and self._channel(a) not in proven
                    and len(self._overlap(b)) >= max(1,len(self._overlap(a)))):
                order[i], order[i+1] = order[i+1], order[i]
                self.moves += 1
                i += 1
            i += 1
        return frame.iloc[order] if self.moves else frame

    @measured
    def save(self, client, run_id):
        try:
            if self.enabled and self.signals["hits"]:
                payload = dict(
                    user_id=self.uid, revision=self.revision, run_id=run_id,
                    healthy=True, moves=self.moves, signals=self.signals)
                execute(client.table("search_learning_runs").insert(payload), payload)
        except Exception:
            logger.warning("Skipped optional learning write.")


@measured
def prepare(client, user, candidates, matches, *, reposts=()):
    """Only break ties after all model inputs, retries and verdicts are final."""
    baseline = matches, None
    if not active(user) or user.get("_learning_sources", {}) is None:
        return baseline
    try:
        session = Learning(user)
        session.reposts = set(reposts)
        session.observe(candidates)
        if not session.signals["hits"]:
            return baseline
        since = (datetime.now(timezone.utc) - timedelta(days=user["learning_window_days"])).isoformat()
        records = execute(client.table("search_learning_runs").select("run_id,user_id,revision,signals")
                   .eq("user_id", session.uid).eq("revision", session.revision).eq("healthy", True)
                   .gte("created_at", since).order("created_at", desc=True).limit(30))
        history = []
        if len({r["run_id"] for r in records}) != len(records):
            return baseline
        for r in records:
            data = r["signals"]
            if (r["user_id"] != session.uid or r["revision"] != session.revision
                    or data["scope"] != session.scope or not 1 <= len(data["hits"]) <= 100
                    or any(len(hit) != 3 or not all(re.fullmatch("[a-f0-9]{24}", v) for v in hit)
                           for hit in data["hits"])):
                return baseline
            history.append(data)
        current = execute(client.table("preferences").select(",".join(("user_id", *FIELDS)))
                   .eq("user_id", session.uid))
        if len(current) != 1 or any(current[0][k] != user[k] for k in ("user_id", *FIELDS)):
            return baseline
        ordered = session.rank(matches, history)
        logger.info("Learning evidence: %d prior runs, %d observations, %d swaps.",
                    len(history), len(session.signals["hits"]), session.moves)
        return ordered, session
    except Exception:
        logger.warning("Using original match order. Optional learning data unavailable.")
        return baseline
