"""Private, bounded tie breaks. No edits to queries, embeddings, scores or feedback."""
import os
import logging
import re
from datetime import datetime, timedelta, timezone
from collections import defaultdict
from hashlib import sha256
from math import isfinite

from pipeline.core_match import posting_key, text, is_internship, classify_posting_location
from pipeline.cv_evidence import positive
from pipeline.funnel import source
from pipeline.learning_cost import execute, measured
from pipeline import discovery, historical_learning

WARMUP = discovery.WARMUP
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
        urls = user.setdefault("_learning_returns", {}).setdefault((site.lower(), identity), set())
        for url in jobs.get("job_url", []):
            key = (site.lower(), posting_key(url))
            if not key[1]:
                continue
            urls.add(key[1])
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
        self.history = []
        self.trial_keys = set()
        self.level = user.get("experience_level","entry")
        self.options = {}
        self.returns = {}
        self.eligible = set()
        self.excluded = set()
        for search in user.get("search_queries", []):
            if not search.get("id") or search.get("origin") not in {"manual","auto"}:
                continue
            for site in search.get("sites") or ["linkedin","indeed"]:
                identity = (site.lower(),(search["id"],search["origin"]))
                q = discovery.key(self.scope,identity)
                self.options[q] = (search,site)
                if identity in user.get("_learning_returns",{}):
                    self.returns[q] = user["_learning_returns"][identity]
                    self.excluded.update(self.returns[q])
        self.terms = set()
        cv = user["cv_text"].partition("=== PUBLIC GITHUB PROJECTS ===")[0]
        for line in cv.splitlines():
            if positive(line, line):
                self.terms.update(discovery.competencies(line))
        self.terms -= {"git","github","gitlab","rest","ci/cd"}

    def _overlap(self, row):
        return self.terms & discovery.competencies(text(row.get("title")) + " " + text(row.get("description"))[:6000])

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
        self.excluded.update(frame.get("posting_key", []))
        for row in frame.to_dict("records"):
            direct_query = (not text(row.get("source")) and row.get("origin")=="global"
                            and bool(text(row.get("site"))))
            if len(seen)>=100 and not direct_query:
                continue
            if row.get("job_url") in self.reposts or not _eligible(row) or not self._overlap(row):
                continue
            company = " ".join(row["company"].casefold().split())
            vacancy = _hash(self.scope + posting_key(row["posting_key"]))
            url = posting_key(row.get("job_url")) or posting_key(row["posting_key"])
            if direct_query:
                self.eligible.add(url)
            if len(seen)>=100:
                continue
            channel = self._channel(row)
            if vacancy in seen or not channel:
                continue
            seen.add(vacancy)
            for term in discovery.variants(row,self.level):
                self.signals.setdefault("titles",[]).append([term,vacancy,_hash(self.scope+company)])
            self.signals["hits"].append([vacancy, _hash(self.scope + company), channel])
        self.signals["queries"] = discovery.summarize(self.options,self.returns,self.eligible)
        self.signals["unavailable"] = sorted(self.options.keys()-self.returns.keys())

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
    def save(self, client, run_id, *, healthy=True):
        try:
            if self.enabled and (self.signals["hits"] or not healthy):
                payload = dict(
                    user_id=self.uid, revision=self.revision, run_id=run_id,
                    healthy=healthy, moves=self.moves, signals=self.signals)
                execute(client.table("search_learning_runs").insert(payload), payload)
        except Exception:
            logger.warning("Skipped optional learning write.")


def _history(client, user, session):
    since = (datetime.now(timezone.utc) - timedelta(days=user["learning_window_days"])).isoformat()
    records = execute(client.table("search_learning_runs").select("run_id,user_id,revision,signals")
               .eq("user_id", session.uid).eq("revision", session.revision).eq("healthy", True)
               .gte("created_at", since).order("created_at", desc=True).limit(30))
    history = []
    if len({r["run_id"] for r in records}) != len(records):
        raise ValueError('Invalid learning history')
    for r in records:
        if r.get("healthy") is False:
            continue
        data = r["signals"]
        if (r["user_id"] != session.uid or r["revision"] != session.revision
                or data["scope"] != session.scope or not 1 <= len(data["hits"]) <= 100
                or any(len(hit) != 3 or not all(re.fullmatch("[a-f0-9]{24}", v) for v in hit)
                       for hit in data["hits"])):
            raise ValueError('Invalid learning history')
        history.append(dict(data, run_id=r["run_id"]))
    return history


def _current(client, user, session):
    current = execute(client.table("preferences").select(",".join(("user_id", *FIELDS)))
               .eq("user_id", session.uid))
    return len(current)==1 and all(current[0][k]==user[k] for k in ("user_id", *FIELDS))


@measured
def expand(client, user, run_id, ordinary, local, tracker, prepare_candidates, *, board=None):
    """Return an unchanged pool on any uncertainty. Never call a verdict provider."""
    import pandas as pd
    baseline = ordinary, None
    if not active(user) or user.get("_learning_sources") is None or not user.get("_learning_returns"):
        return baseline
    try:
        session = Learning(user)
        session.history = _history(client, user, session)
        if any(h["run_id"]==run_id for h in session.history):
            return ordinary, session
        historical = []
        if len(session.history)<WARMUP:
            if not any(s.get("origin")=="auto" and site in {"indeed","linkedin"} and session.returns.get(q)
                       for q,(s,site) in session.options.items()):
                return ordinary, session
            try:
                historical = historical_learning.candidates(client,session)
            except Exception:
                # A missing migration must never disable normal observation.
                return ordinary, session
            if not historical:
                return ordinary, session
        for frame in (ordinary, local):
            for field in ("job_url","job_url_direct","verified_posting_url"):
                session.excluded.update(posting_key(url) for url in frame.get(field, []))
        candidates = _experiment(session, client, user, tracker, prepare_candidates, board, historical)
        if not candidates:
            return ordinary, session
        if not _current(client,user,session):
            return baseline
        extra = pd.DataFrame(candidates)
        extra["_trial_version"] = f"{session.revision}:{user['learning_changed_at']}"
        extra["_trial_expiry"] = extra.pop("expires")
        session.trial_keys = {posting_key(url) for url in extra["job_url"]}
        session.signals["trial"]["vacancies"] = sorted(_hash(session.scope+k) for k in session.trial_keys)
        return pd.concat([ordinary,extra],ignore_index=True), session
    except Exception as error:
        logger.warning("Using ordinary search after optional discovery failure (%s).",type(error).__name__)
        return baseline


def limit_new(frame, session):
    """Bound extra embedding inputs, without reserving any verdict positions."""
    if session is None or not session.trial_keys or frame.empty:
        return frame
    new = frame["posting_key"].isin(session.trial_keys)
    cap = min(3, max(1, int((~new).sum()) // 10))
    keep = ~new | (new.cumsum() <= cap)
    session.signals["trial"]["admitted"] = int((keep & new).sum())
    return frame if keep.all() else frame.loc[keep].reset_index(drop=True)


def _experiment(session, client, user, tracker, prepare_candidates, board, historical):
    # Read only feedback fields used for discovery, never notes or contact details.
    reactions = execute(client.table("feedback").select("user_id,title,job_url,company,feedback_type")
                        .eq("user_id",session.uid).order("submitted_at",desc=True).limit(200))
    weights, denied = discovery.preferences(reactions,session.uid,session.level)
    # Sparse days can have a completed trial but no ordinary hits. They count
    # for rollback, never for warmup, ranking or positive title evidence.
    since = (datetime.now(timezone.utc) - timedelta(days=user["learning_window_days"])).isoformat()
    outcomes = execute(client.table("search_learning_runs")
                       .select("run_id,user_id,revision,healthy,trial:signals->trial")
                       .eq("user_id",session.uid).eq("revision",session.revision)
                       .gte("created_at",since).order("created_at",desc=True).limit(30))
    if (len({r["run_id"] for r in outcomes}) != len(outcomes)
            or any(r["user_id"] != session.uid or r["revision"] != session.revision for r in outcomes)):
        raise ValueError("Invalid discovery outcomes")
    blocks = execute(client.table("feedback").select("user_id,company").eq("user_id",session.uid)
                     .eq("feedback_type","block_company").limit(1000))
    if len(blocks)>=1000 or any(row["user_id"]!=session.uid for row in blocks):
        return
    blocked = {" ".join(text(row["company"]).casefold().split()) for row in blocks}
    terms = historical_learning.suggestions(historical,session,user,denied,blocked) if historical else set()
    decision = discovery.plan(session.history,session.options,weights,session.level,
                              available=session.returns,outcomes=outcomes,seed_terms=terms)
    if not decision or not _current(client,user,session):
        return
    q,term,mode = decision
    search,site = session.options[q]
    if board is None:
        from jobspy import scrape_jobs as board
    candidates = discovery.explore(session,user,search,site,term,tracker,blocked,prepare_candidates,board,
                                    excluded=session.excluded | denied)
    if candidates is not None:
        if mode=="historical":
            candidates = candidates[:1]
        session.signals["trial"] = dict(query=q,term=term,mode=mode,added=len(candidates))
    return candidates


@measured
def prepare(client, user, candidates, matches, *, reposts=(), prior=None):
    """Learn only from the baseline cohort, keeping trial outcomes separate."""
    baseline = matches, None
    if not active(user) or user.get("_learning_sources", {}) is None:
        return baseline
    try:
        session = prior or Learning(user)
        session.reposts = set(reposts)
        if session.trial_keys:
            candidates = candidates[~candidates["posting_key"].isin(session.trial_keys)]
        session.observe(candidates)
        if not session.signals["hits"] and "trial" not in session.signals:
            return baseline
        if prior is None:
            session.history = _history(client,user,session)
        if not _current(client,user,session):
            return baseline
        return session.rank(matches,session.history), session
    except Exception:
        logger.warning("Using original match order. Optional learning data unavailable.")
        return baseline


@measured
def diagnostics(client, user, run_id, *, prior=None):
    if not active(user) or user.get("_learning_sources") is None:
        return
    try:
        session = Learning(user)
        if prior and prior.uid == session.uid and prior.revision == session.revision:
            trial = prior.signals.get("trial")
            if trial and not trial["added"]:
                session.signals["trial"] = trial
        session.signals["queries"] = discovery.summarize(session.options,session.returns,set())
        session.signals["unavailable"] = sorted(session.options.keys()-session.returns.keys())
        session.save(client,run_id,healthy=False)
    except Exception:
        logger.warning("Skipped optional discovery diagnostics.")


@measured
def complete(session, client, run_id, scored, approved, digest):
    """Only credit the winning copy, after successful persistence and delivery."""
    try:
        if "trial" in session.signals:
            def count(frame):
                return len(session.trial_keys.intersection(frame.get("posting_key", [])))
            session.signals["trial"].update(
                selected=count(scored), evaluated=count(scored[scored["verdict_received"]]),
                approved=count(approved), digest=count(digest))
        session.save(client,run_id,healthy=bool(session.signals["hits"]))
    except Exception:
        logger.warning("Skipped optional learning outcomes.")
