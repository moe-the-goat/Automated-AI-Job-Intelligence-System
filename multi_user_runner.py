"""
MULTI-USER RUNNER — B7
----------------------
The multi-tenant analog of `scraper.py`. Wakes up on a fixed cron tick,
loads every user whose `preferences.next_run_at <= NOW()` and `is_active`,
runs the existing pipeline against each one's CV + search_queries, persists
results into Supabase, and dispatches the daily email via Resend.

Stays a separate top-level entry point (next to scraper.py and
local_companies.py) rather than refactoring scraper.run_pipeline() so:

  * the single-user pipeline keeps shipping mail daily during the B10
    dual-run window without us holding two contracts in our head, and
  * the multi-user worker can diverge as it needs to (skip cv_text.txt,
    skip GitHub-Issue routing, skip the static feedback page) without
    breaking the single-user path.

CLI:
    python multi_user_runner.py                      # process all due users
    python multi_user_runner.py --dry-run            # persist runs+results, no email
    python multi_user_runner.py --user-id <uuid>     # process one specific user
    python multi_user_runner.py --skip-due-check     # ignore next_run_at gating
                                                       (use with --user-id for forced replays)
    python multi_user_runner.py --user-id <uuid> --skip-due-check --manual
                                                     # user "Run now": stamps the run
                                                       manual + cancels today's scheduled
                                                       tick (still bounded by the 2/day budget)

Env (in addition to the scraper's existing secrets):
    SUPABASE_URL
    SUPABASE_SERVICE_ROLE_KEY
    SENDER_EMAIL            Gmail address that sends the alerts (SMTP transport)
    EMAIL_APP_PASSWORD      Google app password for SENDER_EMAIL
    GEMINI_EMBED2_API_KEY   (or GEMINI_EMBED_API_KEY / GEMINI_API_KEY fallback)
"""

import argparse
import hashlib
import json
import os
import sys
import time
import traceback
from collections import Counter
from datetime import datetime, timedelta, timezone
from typing import Optional
from zoneinfo import ZoneInfo

import pandas as pd

from pipeline.logging_setup import configure_logging, get_logger
from pipeline.core_search import (
    fetch_remotive_jobs,
    fetch_arbeitnow_jobs,
    fetch_jobicy_jobs,
    fetch_remoteok_jobs,
    fetch_himalayas_jobs,
    fetch_themuse_jobs,
    fetch_wwr_jobs,
    fetch_international_employer_jobs,
    fetch_yc_workatastartup_jobs,
)
from pipeline.core_filter import filter_api_jobs, apply_pipeline_filters
from pipeline.core_local_sources import collect_local_raw_jobs
from pipeline.core_ai import (
    evaluate_job_with_ai,
    evaluate_job_with_gemini,
    quick_viability_check,
    skipped_result,
)
from pipeline.core_embedding import (
    attach_similarity,
    drop_semantic_duplicates,
    retrieve_relevant_feedback,
    load_job_embedding_cache,
    save_job_embedding_cache,
)
from pipeline.core_notify import MATCH_DISPLAY_THRESHOLD, format_match_digest
from pipeline.core_match import is_internship, posting_eligibility, posting_key, text as posting_text
from pipeline.core_posting import clean_description, source_description
from pipeline.region_weighting import matches_career_path
# Transport: Gmail SMTP (sends to any recipient, no domain needed). Replaced
# Resend, which required a verified custom domain to reach arbitrary addresses.
from pipeline.core_email_smtp import send_email as send_email_transport
from pipeline.core_supabase import (
    SupabaseConfigError,
    SupabaseJobTracker,
    get_service_client,
    load_job_embedding_history,
    save_job_embedding_history,
)
from pipeline.core_feedback_supabase import (
    RAG_FEEDBACK_THRESHOLD,
    RAG_TOP_K,
    count_feedback_entries,
    create_feedback_token,
    ensure_feedback_embeddings,
    load_blocked_companies,
    load_candidate_preferences,
    load_feedback_embeddings,
)

logger = get_logger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Tuning knobs (mirror scraper.py)
# ─────────────────────────────────────────────────────────────────────────────

AI_EVAL_TOP_N = 55                  # matched to the legacy global scraper so the
                                    # finalized-job count is comparable (was 30 —
                                    # too few cleared the bar, ~8-9 vs the old ~20+)
WILDCARD_COUNT = 5
LOWER_RANKED_EVAL_LIMIT = 25        # matched to scraper.py (was 15)
DESCRIPTION_EXCERPT_CHARS = 1000    # persisted to job_results so Tab B survives URL rot

# Minimum ABSOLUTE CV-similarity a GLOBAL job must clear to be worth an AI
# verdict. Ranking (weighted_score) only ORDERS jobs; on a thin day the top-N
# can fill with textually-unrelated global jobs that then clear the 55% display
# floor. This gate drops those cheaply (the similarity is already computed).
# Conservative + env-overridable (SIMILARITY_FLOOR); 0 disables it. Local jobs
# are exempt — they're pre-vetted and kept even at lower similarity. The per-run
# log line prints the similarity distribution so this can be tuned from real data.
try:
    SIMILARITY_FLOOR = float(os.environ.get("SIMILARITY_FLOOR", "0.30"))
except (TypeError, ValueError):
    SIMILARITY_FLOOR = 0.30

# Closed-beta gate: only users with profiles.is_whitelisted = true are
# processed. The worker is the thing that spends API quota and sends mail, so
# the whitelist is enforced HERE (not just in the UI). Set False to open up.
WHITELIST_ONLY = True

# Run lock: a user's next_run_at is pushed forward to now + cadence at the START
# of their run (a claim), so an overlapping cron tick can't re-select a user
# whose run is still in flight. On failure we pull it back to a shorter retry.
FAILURE_RETRY_HOURS = 2

# Per-user daily run budget. Each user gets this many runs per local day
# (Asia/Jerusalem), counting BOTH the scheduled cron tick and any manual
# "Run now" dispatches — so a user who lets the schedule fire has one manual
# run left, and a user who triggers two manual runs gets no scheduled one.
# Enforced HERE (the worker spends the quota: API tokens + mail) so it can't
# be bypassed by hitting the dispatch endpoint directly; the dashboard only
# mirrors the count for display.
MAX_RUNS_PER_DAY = 2

# The locale the daily budget resets in — matches the project's 9 AM
# Jerusalem schedule, so "today" lines up with the user's day, not UTC.
RUN_BUDGET_TZ = "Asia/Jerusalem"

# Include the Palestinian local-market sources (Telegram, jobs.ps, per-company
# ATS/DDG/JobSpy) in every user's run. The local market is the SAME for everyone,
# so it's collected ONCE per cron tick (shared cache) and merged into each user's
# pipeline, where their own CV-ranking + RAG personalizes which local jobs surface.
# Local rows use the lighter filter (local=True); global rows use the full filter.
INCLUDE_LOCAL_SOURCES = True


# ─────────────────────────────────────────────────────────────────────────────
# Lightweight per-tick caches
# ─────────────────────────────────────────────────────────────────────────────
#
# Public-API fetchers (Remotive / Arbeitnow / etc.) take no arguments and
# return the entire feed. With N users we'd be re-fetching the same payload
# N times per cron tick. Cache by name within a single run() invocation so
# 5 users = 1 fetch.
class _ApiCache:
    def __init__(self):
        self._cache: dict = {}

    def get(self, name: str, fetch_fn):
        if name not in self._cache:
            try:
                self._cache[name] = fetch_fn()
                logger.info("API cache: %s fetched (%d rows).", name, len(self._cache[name]))
            except Exception as e:
                logger.warning("API cache: %s fetch failed: %s. Treating as empty.", name, e)
                self._cache[name] = pd.DataFrame()
        return self._cache[name]


class _LocalJobsCache:
    """Supplies the Palestinian local-market jobs ONCE per cron tick.

    The local market is identical for every user, so it's gathered a single time
    and the same raw list is handed to each user's pipeline (where per-user CV
    ranking + RAG decides what surfaces).

    Two modes:
      * default — lazily SCRAPE on first ask (single-job runs).
      * from_file — LOAD a pre-collected list from JSON (sharded runs: a separate
        'collect-local' job scrapes once and shares the result via an artifact, so
        the parallel shards don't each re-scrape DDG/JobSpy/careers).
    """
    def __init__(self, from_file: Optional[str] = None):
        self._jobs = None  # None = not yet resolved
        self._from_file = from_file

    def get(self) -> list:
        if self._jobs is not None:
            return self._jobs
        if self._from_file:
            self._jobs = _load_local_jobs(self._from_file)
            logger.info("Local cache: loaded %d job(s) from %s.", len(self._jobs), self._from_file)
            return self._jobs
        try:
            gemini_key = os.environ.get("GEMINI_API_KEY", "")
            jobs, st = collect_local_raw_jobs(gemini_key=gemini_key)
            self._jobs = jobs
            logger.info(
                "Local cache: %d raw local job(s) collected this tick (ats=%d ddg=%d jobspy=%d telegram=%d jobs_ps=%d).",
                len(jobs), st["ats_jobs"], st["ddg_jobs"], st["jobspy_jobs"],
                st["telegram_jobs"], st["jobsps_jobs"],
            )
        except Exception as e:
            logger.warning("Local cache: collection failed: %s. Treating as empty.", e)
            self._jobs = []
        return self._jobs


def _dump_local_jobs(path: str, jobs: list) -> bool:
    """Publish a complete snapshot without corrupting the previous one."""
    temporary_path = f"{path}.tmp"
    try:
        d = os.path.dirname(path)
        if d:
            os.makedirs(d, exist_ok=True)
        # JobSpy records may contain date, Timestamp, and missing pandas values.
        payload = pd.DataFrame(jobs or []).to_json(orient="records", date_format="iso", force_ascii=False)
        with open(temporary_path, "w", encoding="utf-8") as output:
            output.write(payload)
        os.replace(temporary_path, path)
    except Exception as error:
        logger.warning("Could not publish local snapshot to %s: %s", path, error)
        return False
    return True


def _load_local_jobs(path: str) -> list:
    """Read pre-collected local jobs from JSON. [] on any failure (a shard with
    no local jobs still processes its users' global jobs)."""
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, list) else []
    except Exception as e:
        logger.warning("Could not read local jobs from %s: %s — treating as empty.", path, e)
        return []


# ─────────────────────────────────────────────────────────────────────────────
# Pipeline plumbing
# ─────────────────────────────────────────────────────────────────────────────

def _flush_llm_usage(client, user_id: str) -> None:
    """Persist this user-run's LLM/embedding usage to llm_usage_daily and reset
    the tracker for the next user. Upserts per (user_id, provider, model, day),
    ADDING to today's counters via the increment RPC so multiple runs in a day
    accumulate. Best-effort: any failure is logged, never raised.
    """
    try:
        from pipeline.core_llm_usage import get_tracker
        rows = get_tracker().snapshot_and_reset()
        if not rows:
            # Visible on purpose: "no usage recorded" is itself diagnostic — it
            # means record() never fired (vs. an RPC failure below).
            logger.info("llm_usage: nothing to flush for %s (0 tracked calls).", user_id)
            return
        total = sum(r["requests"] for r in rows)
        logger.info(
            "llm_usage: flushing %d model-rows (%d calls) for %s.",
            len(rows), total, user_id,
        )
        day = _budget_day_str()
        ok_rows = 0
        for r in rows:
            try:
                client.rpc("bump_llm_usage", {
                    "p_user_id": user_id,
                    "p_provider": r["provider"],
                    "p_model": r["model"],
                    "p_day": day,
                    "p_requests": r["requests"],
                    "p_requests_failed": r["requests_failed"],
                    "p_tokens": r["tokens"],
                    "p_peak_rpm": r["peak_rpm"],
                }).execute()
                ok_rows += 1
            except Exception as e:
                logger.warning(
                    "llm_usage flush failed for %s %s/%s: %s",
                    user_id, r["provider"], r["model"], str(e)[:200],
                )
        logger.info("llm_usage: %d/%d rows written for %s.", ok_rows, len(rows), user_id)
    except Exception as e:
        logger.warning("llm_usage flush skipped for %s: %s", user_id, str(e)[:120])


def _join_keys(*env_names) -> str:
    """Comma-join the non-empty values of the named env vars, in order.

    Used to pass MULTIPLE API keys (multiple accounts) for one provider to
    core_llm, which round-robins across them. Returns "" when none are set, "k1"
    for one, "k1,k2" for two — all of which core_llm._parse_keys handles.
    """
    keys = [os.environ.get(n, "").strip() for n in env_names]
    return ",".join(k for k in keys if k)


def _discover_keys(base: str, legacy: str = None) -> str:
    """Auto-discover every API account configured for a provider and comma-join
    them, so adding an account is a pure secrets change — no code edit.

    Discovery order: `base`, then the optional `legacy` name (the historical
    MULTI_* secret that already holds account #2 for Cerebras/Groq), then
    `base_2`, `base_3`, … stopping at the FIRST missing number (numbering must be
    contiguous). Duplicate values are dropped so a key wired under two names isn't
    double-counted. Order doesn't matter — core_llm round-robins over the set.

    Examples:
      _discover_keys("CEREBRAS_API_KEY", "MULTI_CEREBRAS_API_KEY")
        → CEREBRAS_API_KEY, MULTI_CEREBRAS_API_KEY, CEREBRAS_API_KEY_2, _3, …
      _discover_keys("GEMINI_EMBED_API_KEY")
        → GEMINI_EMBED_API_KEY, GEMINI_EMBED_API_KEY_2, _3, …
    """
    names = [base]
    if legacy:
        names.append(legacy)
    n = 2
    while os.environ.get(f"{base}_{n}", "").strip():
        names.append(f"{base}_{n}")
        n += 1

    out, seen = [], set()
    for nm in names:
        v = os.environ.get(nm, "").strip()
        if v and v not in seen:
            seen.add(v)
            out.append(v)
    return ",".join(out)


# ─────────────────────────────────────────────────────────────────────────────
# Sharding — split a tick's work across N parallel runner jobs (matrix). Each
# shard processes a DISJOINT set of users AND uses a DISJOINT slice of each
# provider's accounts, so the shards run truly in parallel without colliding on
# any account's rate limit. shard_count must be ≤ the smallest provider account
# pool (else two shards would share an account); the workflow matrix sets it.
# ─────────────────────────────────────────────────────────────────────────────

def _user_shard(user_id: str, shard_count: int) -> int:
    """Stable shard assignment for a user: hash(user_id) mod shard_count. Stable
    across ticks (no DB coordination needed) and evenly distributed."""
    if shard_count <= 1:
        return 0
    h = int(hashlib.sha256(str(user_id).encode("utf-8")).hexdigest(), 16)
    return h % shard_count


def _shard_slice(csv: str, shard_index: int, shard_count: int) -> str:
    """Take this shard's disjoint slice of a provider's discovered keys.

    keys[shard_index::shard_count] gives non-overlapping slices across shards, so
    no account is used by two shards (no rate-limit collision). With one key or no
    sharding the full list is returned. If there are FEWER keys than shards (a
    misconfiguration — shard_count should be ≤ the account pool), we fall back to
    a round-robin pick so the shard still has a key to work with."""
    keys = [k for k in (csv or "").split(",") if k]
    if shard_count <= 1 or len(keys) <= 1:
        return csv or ""
    sliced = keys[shard_index::shard_count]
    if not sliced:
        sliced = [keys[shard_index % len(keys)]]
    return ",".join(sliced)


def _run_ai_loop(df, cv_text, *,
                 provider, cerebras_key=None, groq_key=None,
                 gemini_key=None, preferences_for=None, experience_level="entry",
                 target_paths="", description_cache=None):
    """Same shape as scraper._run_ai_loop, copied (not imported) so we don't
    introduce an entry-point-to-entry-point dependency. See scraper.py for
    the full design notes — the contract is identical.

    `experience_level` is the user's target seniority; it gates the pre-screen's
    senior-experience skip and is surfaced in the verdict prompt. `target_paths`
    is the user's chosen career tracks as a readable string, surfaced in the prompt.
    """
    if df is None or df.empty:
        return df

    verdicts, valid_mask, match_pcts = [], [], []
    tech_fits, exp_fits, log_fits = [], [], []
    comps, efforts, suspiciouses, scams = [], [], [], []
    blacklisteds = []
    leads, descriptions, eligibility_notes, match_notes, gap_notes, evidence = [], [], [], [], [], []
    description_qualities, locations, posting_urls = [], [], []
    failed_calls, verdicts_received = [], []
    prescreen_skipped = 0

    for _, row in df.iterrows():
        is_viable, reason = quick_viability_check(row, experience_level=experience_level, legacy_geo=False)
        if not is_viable:
            prescreen_skipped += 1
            logger.info("[SKIP] %-55s -> %s", str(row.get('title', ''))[:55], reason)
            result = skipped_result(reason)
            evaluated = True
        else:
            if provider == "gemini":
                result, evaluated = evaluate_job_with_gemini(
                    row, cv_text, gemini_key, preferences_for=preferences_for,
                    experience_level=experience_level, target_paths=target_paths,
                    description_cache=description_cache,
                )
            else:
                result, evaluated = evaluate_job_with_ai(
                    row, cv_text, cerebras_key, groq_key, preferences_for=preferences_for,
                    experience_level=experience_level, target_paths=target_paths,
                    description_cache=description_cache,
                )

        verdicts.append(result["verdict"])
        valid_mask.append(result["is_valid"])
        match_pcts.append(result["match_percentage"])
        tech_fits.append(result["tech_fit"])
        exp_fits.append(result["experience_fit"])
        log_fits.append(result["logistics_fit"])
        comps.append(result["compensation"])
        efforts.append(result["effort"])
        suspiciouses.append(result["suspicious"])
        scams.append(result.get("scam", False))
        blacklisteds.append(bool(row.get("pre_flagged_low_quality", False)))
        leads.append(bool(evaluated and result.get("review_lead")))
        descriptions.append(result.get("description", row.get("description", "")))
        description_qualities.append(result.get("description_quality", "unchecked"))
        locations.append(result.get("location", row.get("location", "")))
        posting_urls.append(result.get("verified_posting_url", ""))
        eligibility_notes.append(result.get("eligibility_note", ""))
        match_notes.append(result.get("match_note", ""))
        gap_notes.append(result.get("gap_note", ""))
        evidence.append(bool(result.get("has_cv_evidence")))
        failed_calls.append(not evaluated)
        verdicts_received.append(bool(result.get("verdict_received")))

    logger.info("Pre-screen summary (%s): skipped %d / %d.",
                provider, prescreen_skipped, len(df))
    logger.info("Posting descriptions (%s): %s", provider, dict(Counter(description_qualities)))
    out = df.copy()
    out['ai_verdict'] = verdicts
    out['match_percentage'] = match_pcts
    out['tech_fit'] = tech_fits
    out['experience_fit'] = exp_fits
    out['logistics_fit'] = log_fits
    out['compensation'] = comps
    out['effort'] = efforts
    out['suspicious'] = suspiciouses
    out['scam'] = scams
    out['pre_flagged_low_quality'] = blacklisteds
    out['is_valid'] = valid_mask
    out["review_lead"] = leads
    out["description"] = descriptions
    out["description_quality"] = description_qualities
    out["location"] = locations
    out["verified_posting_url"] = posting_urls
    out["eligibility_note"] = eligibility_notes
    out["match_note"] = match_notes
    out["gap_note"] = gap_notes
    out["has_cv_evidence"] = evidence
    out["evaluation_failed"] = failed_calls
    out["verdict_received"] = verdicts_received
    return out


def _scrape_for_user(user_row: dict, api_cache: _ApiCache) -> pd.DataFrame:
    """Run all search sources for one user, return a combined raw DataFrame.

    JobSpy queries are per-user (each user has different search_terms +
    locations). The public-API feeds are global, so they come from the
    cache shared across users on this cron tick.
    """
    from jobspy import scrape_jobs  # lazy: heavy import only when actually scraping

    all_dfs = []

    # 1) Per-user JobSpy searches
    for search in user_row.get("search_queries", []):
        term = search.get("search_term", "")
        location = search.get("location", "Worldwide")
        sites = search.get("sites") or ["linkedin", "indeed"]
        options = dict(
            site_name=sites,
            search_term=term,
            location=location,
            distance=search.get("distance", 50),
            job_type=search.get("job_type"),
            is_remote=bool(search.get("is_remote", True)),
            results_wanted=int(search.get("results_wanted", 30)),
            hours_old=int(search.get("hours_old", 24)),
            country_indeed=search.get("country_indeed", "USA"),
        )
        try:
            try:
                jobs = scrape_jobs(**options)
            except ValueError as error:
                if "indeed" not in sites or "invalid country string" not in str(error).lower():
                    raise
                remaining = [site for site in sites if site != "indeed"]
                logger.warning("Indeed country unsupported for '%s'. Other boards: %s", term, remaining)
                if not remaining:
                    continue
                jobs = scrape_jobs(**{**options, "site_name": remaining})
            if not jobs.empty and "site" in jobs.columns:
                jobs = jobs.copy()
                # Indeed returns the inline description attached to each job key.
                jobs.loc[jobs["site"].eq("indeed"), "description_completeness"] = "full"
            logger.info("JobSpy '%s' in '%s': %d jobs.", term, location, len(jobs))
            all_dfs.append(jobs)
        except Exception as e:
            logger.warning("JobSpy '%s' in '%s' failed: %s", term, location, e)

    # 2) Shared public APIs (cached across users this tick)
    api_hours_old = int(user_row.get("api_hours_old", 72))
    for name, fetch_fn in [
        ("Remotive", fetch_remotive_jobs),
        ("Arbeitnow", fetch_arbeitnow_jobs),
        ("Jobicy", fetch_jobicy_jobs),
        ("RemoteOK", fetch_remoteok_jobs),
        ("Himalayas", fetch_himalayas_jobs),
        ("TheMuse", fetch_themuse_jobs),
        ("WWR", fetch_wwr_jobs),
        ("Employer ATS", fetch_international_employer_jobs),
    ]:
        raw = api_cache.get(name, fetch_fn)
        if raw.empty:
            continue
        filtered = filter_api_jobs(raw, hours_old=api_hours_old)
        if not filtered.empty:
            all_dfs.append(filtered)

    # 3) YC Work at a Startup — only if Gemini key is set
    yc_key = os.environ.get("GEMINI_API_KEY", "")
    if yc_key:
        yc_raw = api_cache.get("YC", lambda: fetch_yc_workatastartup_jobs(gemini_api_key=yc_key))
        if not yc_raw.empty:
            all_dfs.append(yc_raw)

    if not all_dfs:
        return pd.DataFrame()
    return pd.concat(all_dfs, ignore_index=True)


def _prepare_candidates(combined, user, experience_level, blocked_companies=()):
    """Give deterministic rejects no embedding or LLM budget."""

    records = []
    paths = user.get("paths") or []
    requested_types = {posting_text(search.get("job_type")) for search in user.get("search_queries", [])}
    if "" in requested_types:
        requested_types.clear()
    for row in combined.to_dict("records"):
        url = posting_key(row.get("job_url"))
        if not url:
            continue
        row["posting_key"] = url
        row["home_country"] = posting_text(user.get("home_country")) or "Palestine"
        row["title"] = posting_text(row.get("title"))
        row["company"] = posting_text(row.get("company"))
        if " ".join(row["company"].casefold().split()) in blocked_companies:
            continue
        job_type = "internship" if is_internship(row) else posting_text(row.get("job_type"))
        if job_type == "fulltime" and row.get("job_type_is_inferred") is True:
            job_type = ""
        if requested_types and job_type and job_type not in requested_types:
            continue
        row["type_fit"] = not requested_types or job_type in requested_types
        row["description"] = clean_description(row.get("description"))
        row["location"] = posting_text(row.get("location"))
        if row.get("location_is_inferred") is True or row["location"].lower() in {
            "local/remote", "palestine/remote", "remote/unspecified",
        }:
            row["location"] = ""
        row["path_fit"] = not paths or matches_career_path(row["title"], paths)
        source = source_description(row)
        row["_complete_source"] = source.quality == "source"
        state, _ = posting_eligibility(row, source.body if row["_complete_source"] else "", row["home_country"])
        viable, _ = quick_viability_check(row, experience_level=experience_level, legacy_geo=False)
        if viable:
            row["has_location_evidence"] = state in {"eligible", "international"}
            records.append(row)
    if not records:
        return combined.iloc[0:0].copy()
    candidates = pd.DataFrame(records)
    candidates["_description_length"] = candidates["description"].str.len()
    return (
        candidates.sort_values(
            ["_complete_source", "has_location_evidence", "_description_length"], ascending=False, kind="stable"
        )
        .drop_duplicates("posting_key")
        .drop(columns=["_description_length"])
        .reset_index(drop=True)
    )


def _build_preferences_provider(user_id: str, feedback_embed_key: str):
    """Decide RAG vs digest for one user, return (preferences_for_callable, mode_label)."""
    entry_count = ensure_feedback_embeddings(user_id, feedback_embed_key, min_entries=RAG_FEEDBACK_THRESHOLD)

    if entry_count >= RAG_FEEDBACK_THRESHOLD:
        embeddings = load_feedback_embeddings(user_id)
        loaded = len(embeddings.get("entries", []))
        # Tier 8: the standing structured preference profile (the digest keeps it
        # fresh even past the RAG threshold now). In RAG mode we PREPEND it to the
        # per-job retrieved reactions, so the scorer gets both the candidate's
        # overall preferences AND the few most-similar past reactions.
        profile = (load_candidate_preferences(user_id) or "").strip()
        if loaded == 0:
            # entry_count says the corpus is past the RAG threshold, but the
            # embedding join returned nothing. That's not "no feedback" — it's a
            # load failure (e.g. the feedback↔feedback_embeddings FK missing from
            # PostgREST's schema cache, PGRST200). Without this guard the run
            # logs a cheerful "RAG mode (N entries)" while every verdict gets
            # ZERO feedback context. Make the degradation impossible to miss.
            logger.error(
                "User %s: RAG mode selected (%d feedback entries) but the embedding "
                "corpus loaded EMPTY — RAG retrieval will return no context this run. "
                "Check the feedback↔feedback_embeddings relationship / PostgREST schema "
                "cache (see migration 0010).",
                user_id, entry_count,
            )
        else:
            logger.info(
                "User %s: RAG mode (%d feedback entries, %d embedded, profile %s).",
                user_id, entry_count, loaded, "present" if profile else "empty",
            )

        def preferences_for(row):
            retrieved = (retrieve_relevant_feedback(
                row, embeddings, feedback_embed_key, top_k=RAG_TOP_K,
            ) or "").strip()
            if not profile:
                return retrieved
            parts = [f"OVERALL PREFERENCE PROFILE (from all your feedback):\n{profile}"]
            if retrieved:
                parts.append(
                    "MOST RELEVANT PAST REACTIONS to jobs like this one:\n" + retrieved
                )
            return "\n\n".join(parts).strip()

        return preferences_for, "rag"

    digest = load_candidate_preferences(user_id)
    logger.info(
        "User %s: digest mode (%d entries; RAG at %d). Profile: %s.",
        user_id, entry_count, RAG_FEEDBACK_THRESHOLD,
        f"{len(digest)} chars" if digest else "empty",
    )

    def preferences_for(_row):
        return digest

    return preferences_for, "digest"


# ─────────────────────────────────────────────────────────────────────────────
# Supabase persistence helpers
# ─────────────────────────────────────────────────────────────────────────────

def _load_due_users(client, *, only_user_id: Optional[str] = None, skip_due_check: bool = False):
    """Load preferences + profile + search_queries for users due to run.

    Returns a list of dicts shaped:
      {
        "user_id": uuid,
        "notification_email": str,
        "cv_text": str,
        "frequency_hours": int,
        "api_hours_old": int,
        "ai_eval_top_n": int,
        "search_queries": [ {search_term, location, sites, ...}, ... ],
      }
    """
    now_iso = datetime.now(timezone.utc).isoformat()

    # Query 1: due preferences + the 1:1 profile. We can embed profiles because
    # preferences.user_id is an FK to profiles. We CANNOT embed search_queries
    # here — it has no FK to preferences (both only reference profiles), so
    # PostgREST rejects the join (PGRST200). search_queries is loaded separately.
    # Base columns + the optional digest-pref columns. min_match_percentage is
    # newer (migration 0021); if the live schema predates it the SELECT errors, so
    # we retry with the base columns and treat the threshold as 0 (no filter).
    _base_cols = (
        "user_id, frequency_hours, is_active, next_run_at, "
        "notification_email, ai_eval_top_n, api_hours_old, "
        "profiles!inner(cv_text, is_whitelisted)"
    )
    # Optional newer columns (migrations 0021/0022/0023/0025). If the live schema
    # predates any, the SELECT errors → fall back to the base columns and treat
    # the missing prefs as their defaults (threshold 0, no note, entry-level, no paths).
    _ext_cols = _base_cols + ", min_match_percentage, preference_note, experience_level, paths"

    def _run_pref_query(cols):
        q = client.table("preferences").select(cols).eq("is_active", True)
        if only_user_id:
            q = q.eq("user_id", only_user_id)
        elif not skip_due_check:
            q = q.lte("next_run_at", now_iso)
        return q.execute()

    try:
        resp = _run_pref_query(_ext_cols)
    except Exception as e:
        if ("min_match_percentage" in str(e) or "preference_note" in str(e)
                or "experience_level" in str(e) or "paths" in str(e)):
            logger.warning(
                "preferences SELECT rejected a newer column (migration 0021/0022/0023/0025 "
                "not applied?) — retrying with base columns (defaults applied)."
            )
            try:
                resp = _run_pref_query(_base_cols)
            except Exception as e2:
                logger.critical("Failed to load due users: %s", e2)
                return []
        else:
            logger.critical("Failed to load due users: %s", e)
            return []

    pref_rows = resp.data or []
    if not pref_rows:
        return []

    # Query 2: active search_queries for exactly those users, in one round trip.
    user_ids = [r["user_id"] for r in pref_rows]
    searches_by_user: dict[str, list] = {}
    try:
        searches_resp = (
            client.table("search_queries")
            .select(
                "user_id, search_term, location, sites, job_type, is_remote, "
                "results_wanted, hours_old, country_indeed, is_active"
            )
            .in_("user_id", user_ids)
            .eq("is_active", True)
            .execute()
        )
        for s in searches_resp.data or []:
            searches_by_user.setdefault(s["user_id"], []).append(s)
    except Exception as e:
        logger.critical("Failed to load search_queries: %s", e)
        return []

    users = []
    for row in pref_rows:
        uid = row["user_id"]
        profile = row.get("profiles") or {}
        if isinstance(profile, list):
            profile = profile[0] if profile else {}

        # Closed-beta gate — enforced at the worker, not just the UI.
        if WHITELIST_ONLY and not profile.get("is_whitelisted"):
            logger.info("Skipping user %s — not whitelisted (closed beta).", uid)
            continue

        cv_text = (profile.get("cv_text") or "").strip()
        if not cv_text:
            logger.warning("Skipping user %s — no cv_text on profile.", uid)
            continue

        searches = searches_by_user.get(uid, [])
        if not searches:
            logger.warning("Skipping user %s — no active search_queries.", uid)
            continue

        users.append({
            "user_id": uid,
            "notification_email": row["notification_email"],
            "cv_text": cv_text,
            "frequency_hours": row["frequency_hours"],
            "api_hours_old": row["api_hours_old"],
            "ai_eval_top_n": row.get("ai_eval_top_n") or AI_EVAL_TOP_N,
            # Per-user minimum match % for the EMAIL digest (0 = no filter).
            "min_match_percentage": int(row.get("min_match_percentage") or 0),
            # User-authored steering note, folded into every AI verdict.
            "preference_note": (row.get("preference_note") or "").strip(),
            # Target seniority (entry|mid|senior; default entry) — relaxes the
            # entry-level senior-role filters and steers EXPERIENCE_FIT scoring.
            "experience_level": (row.get("experience_level") or "entry"),
            # Chosen career paths (slugs, may be empty) — per-user role-weighting
            # in ranking + surfaced in the verdict prompt. Empty → legacy behavior.
            "paths": (row.get("paths") if isinstance(row.get("paths"), list) else []),
            "search_queries": searches,
            # The scheduled time that made this user due — used as the ANCHOR for
            # the next run so a late fire doesn't drift the schedule (see
            # _compute_next_run_anchored). May be None for a manual/--skip-due run.
            "next_run_at": row.get("next_run_at"),
        })

    # Optional public-GitHub signal (Tier 6a): the web app stores a short digest
    # of each user's public repos on profiles.github_summary. Append it to the CV
    # so it flows into BOTH the embedding rank and the verdict prompt. Separate
    # query (not in the profiles embed) so a pre-migration-0027 schema degrades to
    # a no-op instead of failing the whole due-users load.
    if users:
        try:
            gh_resp = (
                client.table("profiles")
                .select("user_id, github_summary")
                .in_("user_id", [u["user_id"] for u in users])
                .execute()
            )
            gh_by_user = {
                r["user_id"]: (r.get("github_summary") or "").strip()
                for r in (gh_resp.data or [])
            }
            enriched = 0
            for u in users:
                summary = gh_by_user.get(u["user_id"], "")
                if summary:
                    u["cv_text"] = f"{u['cv_text']}\n\n=== PUBLIC GITHUB PROJECTS ===\n{summary}"
                    enriched += 1
            if enriched:
                logger.info("GitHub signal: enriched %d user CV(s) with public-repo digest.", enriched)
        except Exception as e:
            logger.info("GitHub signal enrich skipped (migration 0027 not applied?): %s", str(e)[:120])

    return users


def _insert_run(client, user_id: str, *, trigger: str = "scheduled") -> Optional[int]:
    """Create the runs row with status='running' and return its id.

    `trigger` records whether this was the scheduled cron tick or a manual
    user dispatch (runs.run_trigger). Falls back to a trigger-less insert if
    the column doesn't exist yet (migration 0014 not applied), so a partial
    deploy degrades to the old behavior instead of failing every run.
    """
    if trigger not in ("scheduled", "manual"):
        trigger = "scheduled"
    payload = {"user_id": user_id, "status": "running", "run_trigger": trigger}
    try:
        resp = client.table("runs").insert(payload).execute()
        rows = resp.data or []
        return rows[0]["id"] if rows else None
    except Exception as e:
        # Most likely cause pre-migration: column run_trigger does not exist.
        # Retry once without it so runs keep working during the deploy window.
        logger.warning(
            "INSERT runs with run_trigger failed for %s (%s) — retrying without it.",
            user_id, e,
        )
        try:
            resp = (
                client.table("runs")
                .insert({"user_id": user_id, "status": "running"})
                .execute()
            )
            rows = resp.data or []
            return rows[0]["id"] if rows else None
        except Exception as e2:
            logger.error("INSERT runs failed for user %s: %s", user_id, e2)
            return None


def _finalize_run(client, run_id: int, *,
                  status: str,
                  scraped: int = 0, filtered: int = 0,
                  ai_evaluated: int = 0, approved: int = 0,
                  lower_ranked: int = 0, error: Optional[str] = None,
                  email_status: Optional[str] = None,
                  email_error: Optional[str] = None):
    payload = {
        "status": status,
        "ended_at": datetime.now(timezone.utc).isoformat(),
        "scraped": scraped,
        "filtered": filtered,
        "ai_evaluated": ai_evaluated,
        "approved": approved,
        "lower_ranked": lower_ranked,
        "error": (error or "")[:2000] if error else None,
    }
    # Email-delivery outcome (Tier D). Added separately so a pre-migration-0020
    # schema (no email_status/email_error) still finalizes the run via the retry
    # below rather than losing the whole update.
    if email_status is not None:
        payload["email_status"] = email_status
        payload["email_error"] = (email_error or "")[:1000] if email_error else None
    try:
        client.table("runs").update(payload).eq("id", run_id).execute()
    except Exception as e:
        if email_status is not None and ("email_status" in str(e) or "email_error" in str(e)):
            logger.warning(
                "UPDATE runs rejected email columns for run %s (migration 0020 not "
                "applied?) — retrying without them: %s", run_id, str(e)[:160],
            )
            for k in ("email_status", "email_error"):
                payload.pop(k, None)
            try:
                client.table("runs").update(payload).eq("id", run_id).execute()
                return
            except Exception as e2:
                e = e2
        logger.error("UPDATE runs failed for run %s: %s", run_id, e)


def _persist_job_results(client, run_id: int, user_id: str,
                         top_df: pd.DataFrame, lower_df: pd.DataFrame):
    """Bulk-insert job_results for one run. ai_evaluated=True for top + wildcards;
    ai_evaluated=False for the lower-ranked section."""
    rows = []
    rows.extend(_jobs_to_rows(top_df, run_id, user_id, ai_evaluated=True))
    rows.extend(_jobs_to_rows(lower_df, run_id, user_id, ai_evaluated=False))
    if not rows:
        return 0
    try:
        # Chunk to keep payload size sane on big runs.
        chunk = 100
        inserted = 0
        for i in range(0, len(rows), chunk):
            client.table("job_results").insert(rows[i:i + chunk]).execute()
            inserted += len(rows[i:i + chunk])
        return inserted
    except Exception as e:
        # Deploy-order safety net for W1: if the live schema predates
        # migration 0011 (no `origin` column), strip the key and retry once
        # rather than losing the whole run's results. Loud on purpose —
        # the migration should have been applied before this code shipped.
        if "origin" in str(e).lower():
            logger.error(
                "INSERT job_results rejected `origin` for run %s — migration "
                "0011 is NOT applied. Retrying without provenance: %s",
                run_id, e,
            )
            stripped = [{k: v for k, v in r.items() if k != "origin"} for r in rows]
            try:
                chunk = 100
                inserted = 0
                for i in range(0, len(stripped), chunk):
                    client.table("job_results").insert(stripped[i:i + chunk]).execute()
                    inserted += len(stripped[i:i + chunk])
                return inserted
            except Exception as e2:
                logger.error("Retry without origin also failed for run %s: %s", run_id, e2)
                return 0
        logger.error("Bulk INSERT job_results failed for run %s: %s", run_id, e)
        return 0


def _jobs_to_rows(df: pd.DataFrame, run_id: int, user_id: str, *, ai_evaluated: bool):
    if df is None or df.empty:
        return []
    out = []
    for _, row in df.iterrows():
        description = str(row.get("description", "") or "")
        out.append({
            "run_id": run_id,
            "user_id": user_id,
            "title": _safe_str(row.get("title")),
            "company": _safe_str(row.get("company")),
            "location": _safe_str(row.get("location")),
            "job_url": posting_text(row.get("verified_posting_url")) or _safe_str(row.get("job_url")),
            "description_excerpt": description[:DESCRIPTION_EXCERPT_CHARS] or None,
            "ai_evaluated": ai_evaluated,
            "ai_verdict": _safe_str(row.get("ai_verdict")) if ai_evaluated else None,
            "is_valid": _coerce_bool(row.get("is_valid")) if ai_evaluated else None,
            "match_percentage": _coerce_int(row.get("match_percentage")),
            "tech_fit": _coerce_int(row.get("tech_fit")),
            "experience_fit": _coerce_int(row.get("experience_fit")),
            "logistics_fit": _coerce_int(row.get("logistics_fit")),
            "compensation": _safe_str(row.get("compensation")),
            "effort": _safe_effort(row.get("effort")),
            "suspicious": bool(row.get("suspicious", False)),
            "pre_flagged_low_quality": bool(row.get("pre_flagged_low_quality", False)),
            "pre_flagged_trusted": bool(row.get("pre_flagged_trusted", False)),
            "similarity": _coerce_similarity(row.get("similarity")),
            "origin": _safe_origin(row.get("origin")),
        })
    return out


def _safe_str(v) -> Optional[str]:
    if v is None:
        return None
    s = str(v).strip()
    return s or None


def _coerce_int(v) -> Optional[int]:
    if v is None:
        return None
    try:
        n = int(float(v))
    except (TypeError, ValueError):
        return None
    if not (0 <= n <= 100):
        # The schema CHECK is 0..100; clamp instead of dropping.
        return max(0, min(100, n))
    return n


def _coerce_bool(v) -> Optional[bool]:
    if v is None:
        return None
    return bool(v)


def _coerce_similarity(v) -> Optional[float]:
    if v is None:
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return round(max(0.0, min(1.0, f)), 4)


_VALID_EFFORTS = {"low", "medium", "high", "unknown"}


def _safe_effort(v):
    if v is None:
        return None
    s = str(v).strip().lower()
    return s if s in _VALID_EFFORTS else None


_VALID_ORIGINS = {"global", "local"}


def _safe_origin(v):
    """Coerce the provenance tag to the schema's CHECK ('global'|'local').
    Anything else — including pandas NaN, which str()s to 'nan' — maps to
    None so a pre-W1 frame or a malformed value never fails the insert."""
    if v is None:
        return None
    s = str(v).strip().lower()
    return s if s in _VALID_ORIGINS else None


def _compute_next_run(frequency_hours, *, now=None) -> datetime:
    """When the user should next be eligible: now + their cadence (min 1h).

    Used for MANUAL runs (no schedule to anchor to) and as the fallback when a
    scheduled anchor is missing. For SCHEDULED runs use _compute_next_run_anchored
    so a late fire doesn't drift the user's chosen time.
    """
    now = now or datetime.now(timezone.utc)
    return now + timedelta(hours=max(1, int(frequency_hours)))


def _parse_iso(value):
    """Parse an ISO timestamp (Supabase returns these as strings) to an aware
    UTC datetime. Returns None on anything unparseable."""
    if value is None:
        return None
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=timezone.utc)
    try:
        dt = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
    except (ValueError, TypeError):
        return None


def _compute_next_run_anchored(scheduled_at, frequency_hours, *, now=None) -> datetime:
    """Next eligible time anchored to the SCHEDULED time, not the fire time.

    A daily user scheduled for 10:00 keeps landing at 10:00 even if a tick fires
    late at 11:00 — the next run is scheduled_at + cadence (10:00 tomorrow), NOT
    fired_at + cadence (11:00 tomorrow). This stops the schedule from drifting
    later every time GitHub/cron fires a bit late.

    Advances in whole cadence steps until strictly in the future, so a very late
    or long-missed run catches up to the next future slot on the ORIGINAL cadence
    rather than firing back-to-back. Falls back to now+cadence when there's no
    usable anchor (manual / first run / unparseable value).
    """
    now = now or datetime.now(timezone.utc)
    step = timedelta(hours=max(1, int(frequency_hours)))
    anchor = _parse_iso(scheduled_at)
    if anchor is None:
        return now + step
    nxt = anchor + step
    # Catch up: if we're so late that anchor+step is already past, keep adding
    # whole steps until the next slot is in the future (bounded loop).
    if nxt <= now:
        # Jump most of the way in one division, then nudge the remainder.
        behind = (now - anchor).total_seconds()
        steps = int(behind // step.total_seconds()) + 1
        nxt = anchor + step * steps
        while nxt <= now:
            nxt += step
    return nxt


def _compute_retry(*, now=None) -> datetime:
    """When to retry after a failed run — sooner than a full cadence so a
    transient error (provider 5xx, network) recovers without waiting a day."""
    now = now or datetime.now(timezone.utc)
    return now + timedelta(hours=FAILURE_RETRY_HOURS)


def _set_next_run(client, user_id: str, when: datetime):
    try:
        client.table("preferences").update(
            {"next_run_at": when.isoformat()}
        ).eq("user_id", user_id).execute()
    except Exception as e:
        logger.error("UPDATE preferences.next_run_at failed for %s: %s", user_id, e)


def _budget_day_start_utc(*, now=None) -> datetime:
    """The UTC instant of the most recent local-midnight in RUN_BUDGET_TZ.

    The daily run budget resets at midnight Jerusalem; runs.started_at is
    stored in UTC, so we convert that local-midnight back to UTC for the
    `started_at >= …` count. Mirrors the runs_used_today SQL RPC exactly so
    the worker's enforcement and the dashboard's display never disagree.
    """
    now = now or datetime.now(timezone.utc)
    tz = ZoneInfo(RUN_BUDGET_TZ)
    local_now = now.astimezone(tz)
    local_midnight = local_now.replace(hour=0, minute=0, second=0, microsecond=0)
    return local_midnight.astimezone(timezone.utc)


def _budget_day_str(*, now=None) -> str:
    """The LOCAL (Jerusalem) calendar date of the current budget day, as
    YYYY-MM-DD.

    This is the day stamp for llm_usage_daily. Note it must be the LOCAL date,
    not `_budget_day_start_utc().date()` — that returns the UTC date of the
    Jerusalem-midnight instant, which is always the PREVIOUS calendar day (local
    midnight falls at 21:00–22:00 UTC the day before). The web dashboard filters
    "today" by the Jerusalem calendar date, so we must write that same date or
    the Today view is empty all day.
    """
    now = now or datetime.now(timezone.utc)
    return now.astimezone(ZoneInfo(RUN_BUDGET_TZ)).date().isoformat()


def _next_budget_day_start_utc(*, now=None) -> datetime:
    """The UTC instant of the NEXT local-midnight — i.e. when the budget next
    resets. Used to park a user's next_run_at past today so an exhausted or
    manually-triggered user isn't re-selected again today."""
    return _budget_day_start_utc(now=now) + timedelta(days=1)


def _runs_used_today(client, user_id: str, *, now=None) -> int:
    """How many runs this user has started since local-midnight Jerusalem.

    Counts runs rows directly — the same source of truth the dashboard reads
    via the runs_used_today RPC. Returns a large sentinel on query failure so
    a transient DB error fails CLOSED (skips the run) rather than handing out
    free runs; the scheduled tick will simply try again next hour.
    """
    day_start = _budget_day_start_utc(now=now)
    try:
        resp = (
            client.table("runs")
            .select("id", count="exact")
            .eq("user_id", user_id)
            .gte("started_at", day_start.isoformat())
            .execute()
        )
        if resp.count is not None:
            return int(resp.count)
        return len(resp.data or [])
    except Exception as e:
        logger.error("Count runs-today failed for %s: %s — failing closed.", user_id, e)
        return MAX_RUNS_PER_DAY  # treat as exhausted so we don't over-spend


# ─────────────────────────────────────────────────────────────────────────────
# Per-user pipeline
# ─────────────────────────────────────────────────────────────────────────────

def _wrap_preferences_with_note(base_provider, note):
    """Wrap a preferences provider so the user's own steering note is prepended to
    its learned context for every job. Empty/blank note → the provider is returned
    unchanged. The note is the user's direct hand on scoring (feedback-loop UI)."""
    note = (note or "").strip()
    if not note:
        return base_provider

    def provider(row):
        ctx = base_provider(row) or ""
        header = (
            "The candidate explicitly stated these preferences — weight them "
            f"heavily when judging fit:\n{note}"
        )
        return f"{header}\n\n{ctx}".strip()

    return provider


def _wrap_preferences_with_starter(base_provider, paths):
    """Prepend a generic per-path STARTER PROFILE as a clearly-subordinate default,
    so a brand-new user (no feedback digest/RAG, no steering note) still gets
    scoring guidance from day one. It's always present but explicitly labeled as a
    generic default that the real signals below override — so it never dilutes a
    well-fed user's actual note/feedback. No matching paths → provider unchanged.
    This is a prompt-time prior only; it is never written to the feedback store."""
    from pipeline.region_weighting import starter_profile_text
    starter = starter_profile_text(paths)
    if not starter:
        return base_provider

    def provider(row):
        ctx = base_provider(row) or ""
        header = (
            "STARTER PROFILE — a generic default for the candidate's chosen "
            "career track(s). Use it only as a baseline expectation of what a "
            "strong match looks like; anything about the candidate's "
            "own preferences or past reactions overrides it:\n"
            f"{starter}"
        )
        return f"{header}\n\n{ctx}".strip()

    return provider


def _filter_by_min_match(df, min_match: int):
    """Rows with match_percentage >= min_match. A 0/negative floor returns the
    frame unchanged (the default — no filtering). Rows with a missing/NA match
    are treated as 0, so they're excluded once a real floor is set. Used to honor
    a user's min-match digest preference for the EMAIL only."""
    if min_match <= 0 or df is None or df.empty or "match_percentage" not in df.columns:
        return df
    pct = pd.to_numeric(df["match_percentage"], errors="coerce").fillna(0)
    return df[pct >= min_match].reset_index(drop=True)


def _apply_similarity_floor(df, job_embeddings, floor):
    """Drop GLOBAL jobs whose ABSOLUTE CV-similarity is below `floor`, before AI eval.

    Ranking (weighted_score) only ORDERS jobs; on a thin day the top-N can fill
    with textually-unrelated jobs that then clear the 55% display floor. This
    gate removes those cheaply — the `similarity` column is already computed.

    Keep a role within the requested paths when its description is incomplete
    so a preview cannot reject it before the posting reader runs.

    Other safeguards:
      * `floor` <= 0, an empty frame, or NO successful embeddings → no-op.
      * A job whose embedding FAILED (its URL absent from `job_embeddings`) is
        KEPT — we never drop on uncertainty (mirrors drop_semantic_duplicates).
      * LOCAL jobs are EXEMPT — they're pre-vetted Palestinian companies and are
        intentionally kept even at lower textual similarity (this floor targets
        the global firehose, not the curated local market).
    """
    if (floor is None or floor <= 0 or df is None or df.empty
            or not job_embeddings or "similarity" not in df.columns
            or "job_url" not in df.columns):
        return df
    embedded = df["job_url"].astype(str).isin(set(job_embeddings.keys()))
    sim = pd.to_numeric(df["similarity"], errors="coerce").fillna(0.0)
    drop_mask = embedded & (sim < floor)
    if "origin" in df.columns:
        drop_mask &= df["origin"].astype(str).str.lower() != "local"
    if "_complete_source" in df.columns and "path_fit" in df.columns:
        drop_mask &= df["_complete_source"] | ~df["path_fit"]
    if not drop_mask.any():
        return df
    return df[~drop_mask].reset_index(drop=True)


def _budget_allows_run(used: int, *, admin_override: bool = False) -> bool:
    """Whether a run may proceed given how many runs the user has already used
    today. An admin override (forced run from /admin) bypasses the 2/day cap;
    otherwise the cap is enforced. Pure helper so the policy is unit-testable."""
    if admin_override:
        return True
    return used < MAX_RUNS_PER_DAY


def _run_for_user(user: dict, client, api_cache: _ApiCache, *, dry_run: bool,
                  local_cache=None, trigger: str = "scheduled",
                  admin_override: bool = False, job_embed_cache=None,
                  shard_index: int = 0, shard_count: int = 1):
    """End-to-end pipeline for one user. Never raises — failures are logged
    and recorded on the runs row so other users in the batch still execute.

    `local_cache` (a _LocalJobsCache) supplies the shared Palestinian local-market
    jobs collected once per tick. When provided, local jobs are filtered with the
    lighter local=True rules and merged with the user's globally-filtered jobs
    before CV ranking, so each user sees local jobs personalized to their CV.

    `trigger` is 'scheduled' (cron) or 'manual' (a user "Run now" dispatch).
    It's stamped on the runs row and decides the post-run next_run_at handling.
    """
    user_id = user["user_id"]
    # The user's target seniority (default 'entry'): relaxes the entry-level
    # senior-role filters for mid/senior users and is surfaced in the AI prompt.
    experience_level = (user.get("experience_level") or "entry")
    # The user's chosen career paths (slugs, may be empty). Drives per-user role
    # weighting in ranking and is surfaced (as readable labels) in the AI prompt.
    # Empty → legacy behavior (hardcoded role tiers, no target-paths prompt line).
    from pipeline.region_weighting import format_paths
    paths = user.get("paths") or []
    target_paths = format_paths(paths)

    # Daily-budget gate. Counts BOTH scheduled and manual runs since local
    # midnight Jerusalem; at/over the cap we skip WITHOUT creating a run row
    # (so the skip itself doesn't burn a slot). This is the authoritative
    # enforcement point — the dashboard's count is only a mirror.
    used = _runs_used_today(client, user_id)
    if not _budget_allows_run(used, admin_override=admin_override):
        logger.info(
            "User %s: daily run budget exhausted (%d/%d) — skipping %s run; "
            "budget resets at local midnight.",
            user_id, used, MAX_RUNS_PER_DAY, trigger,
        )
        # Park a scheduled tick past today so the cron doesn't keep re-selecting
        # this user every hour for the rest of the day. A manual dispatch that
        # hits the cap simply no-ops (the user is told 0 runs left in the UI).
        if trigger == "scheduled":
            _set_next_run(client, user_id, _next_budget_day_start_utc())
        return
    if admin_override and used >= MAX_RUNS_PER_DAY:
        logger.info(
            "User %s: admin override — running despite budget (%d/%d used today).",
            user_id, used, MAX_RUNS_PER_DAY,
        )

    run_id = _insert_run(client, user_id, trigger=trigger)
    if run_id is None:
        logger.error("Could not create run row for %s — skipping.", user_id)
        return

    # Claim the user up front: push next_run_at to now + cadence BEFORE the slow
    # pipeline runs, so a cron tick that overlaps this run won't re-select this
    # user mid-flight (the workflow `concurrency` guard is the first line of
    # defense; this is the data-layer backstop, e.g. for a manual dispatch that
    # overlaps the schedule). On failure we pull it back to a short retry below.
    #
    # On a MANUAL run we additionally cancel today's still-pending scheduled
    # tick: a manual run consumes one of the 2 daily slots, so if the user's
    # next scheduled run is still later TODAY we push it past local midnight.
    # This is what makes "manual now → today's scheduled one is cancelled"
    # hold exactly, instead of the user getting an extra run. (If their cadence
    # already lands tomorrow, next_run_at is left at the normal claim value.)
    if trigger == "manual":
        scheduled_next = _compute_next_run(user["frequency_hours"])
        next_budget_day = _next_budget_day_start_utc()
        _set_next_run(client, user_id, max(scheduled_next, next_budget_day))
    else:
        # Anchor the next run to the user's SCHEDULED time, not when this tick
        # actually fired — so a late fire (e.g. scheduled 10:00, fired 11:00)
        # keeps the next run at 10:00, instead of drifting it to 11:00.
        _set_next_run(
            client, user_id,
            _compute_next_run_anchored(user.get("next_run_at"), user["frequency_hours"]),
        )

    tracker = SupabaseJobTracker(user_id, client=client)
    stats = {"scraped": 0, "filtered": 0, "ai_evaluated": 0, "approved": 0, "lower_ranked": 0}
    # Email-delivery outcome (Tier D). Defaults to "none" (no email this run) and
    # is set to sent/failed/skipped in the email block below.
    email_status = "none"
    email_error = None

    try:
        # 1. Build the RAG / digest preferences provider
        feedback_embed_key = (
            os.environ.get("GEMINI_EMBED2_API_KEY")
            or os.environ.get("GEMINI_EMBED_API_KEY")
            or os.environ.get("GEMINI_API_KEY", "")
        )
        base_preferences_for, _mode = _build_preferences_provider(user_id, feedback_embed_key)
        # Fold the user's own steering note (feedback-loop UI) into the learned
        # context for EVERY job verdict, on top of the auto-derived digest/RAG.
        preferences_for = _wrap_preferences_with_starter(base_preferences_for, paths)
        # Outermost layer: a generic per-path starter profile as a subordinate
        # default, so cold-start users (no feedback, no note) still get guidance.
        # Reads general → specific: starter default → steering note → learned.
        preference_provider = _wrap_preferences_with_note(preferences_for, user.get("preference_note"))
        preference_cache = {}

        def preferences_for(row):
            key = row["posting_key"]
            if key not in preference_cache:
                preference_cache[key] = preference_provider(row) if preference_provider else ""
            return preference_cache[key]

        # 2. Scrape — global (per-user searches + public APIs) and shared local.
        # Tag provenance HERE, before the merge, so the origin survives the
        # URL-dedup concat and lands in job_results (task W1 — the web app
        # splits Local vs Global/Remote sections on this). The local rows'
        # fine-grained `source` (ddg_linkedin / telegram / jobs_ps …) is
        # collapsed to one 'local' value; source itself stays worker-side.
        global_jobs = _scrape_for_user(user, api_cache)
        if not global_jobs.empty:
            global_jobs["origin"] = "global"
        local_jobs = pd.DataFrame()
        if local_cache is not None:
            raw_local = local_cache.get()
            if raw_local:
                local_jobs = pd.DataFrame(raw_local)
                local_jobs["origin"] = "local"
        stats["scraped"] = int(len(global_jobs) + len(local_jobs))
        if global_jobs.empty and local_jobs.empty:
            logger.info("User %s: no jobs scraped this tick.", user_id)
            _finalize_run(client, run_id, status="success", **stats)
            tracker.save()
            return

        # 3. Deterministic filters (tracker drops seen URLs first). Global jobs
        # get the aggressive firehose filter; local jobs get the lighter local=True
        # filter (pre-vetted companies, Arabic-safe). Then merge for ranking.
        filtered_parts = []
        if not global_jobs.empty:
            g = apply_pipeline_filters(global_jobs, tracker=tracker, experience_level=experience_level, preserve_postings=True)
            logger.info("User %s: global jobs %d scraped → %d survived filtering.",
                        user_id, len(global_jobs), len(g))
            if not g.empty:
                filtered_parts.append(g)
        if not local_jobs.empty:
            l = apply_pipeline_filters(local_jobs, tracker=tracker, local=True, preserve_postings=True)
            # Local is the differentiator — log scraped→survived so a big gap here
            # (jobs lost AFTER scraping) is visible vs a collection shortfall.
            logger.info("User %s: local jobs %d scraped → %d survived filtering.",
                        user_id, len(local_jobs), len(l))
            if not l.empty:
                filtered_parts.append(l)

        if not filtered_parts:
            logger.info("User %s: 0 jobs survived the pre-filters.", user_id)
            _finalize_run(client, run_id, status="success", **stats)
            tracker.save()
            return
        combined = _prepare_candidates(
            pd.concat(filtered_parts, ignore_index=True), user, experience_level,
            blocked_companies=load_blocked_companies(user_id, client),
        )
        stats["filtered"] = int(len(combined))
        if combined.empty:
            _finalize_run(client, run_id, status="success", **stats)
            return

        # 4. CV embedding pre-rank
        # All providers AUTO-DISCOVER their accounts (base → MULTI_ legacy →
        # _2/_3…), so adding an account is just a new secret — no code change.
        # core_llm round-robins across the comma-joined set and rate-limits each
        # account independently, so every account adds real headroom.
        # When sharded, each shard takes a DISJOINT slice of every provider's
        # accounts so parallel shards never contend for the same account's RPM.
        cerebras_key = _shard_slice(
            _discover_keys("CEREBRAS_API_KEY", "MULTI_CEREBRAS_API_KEY"), shard_index, shard_count)
        groq_key = _shard_slice(
            _discover_keys("GROQ_API_KEY", "MULTI_GROQ_API_KEY"), shard_index, shard_count)
        # Gemini Flash Lite (lower-ranked verdicts) — rotated across accounts.
        gemini_key = _shard_slice(_discover_keys("GEMINI_API_KEY"), shard_index, shard_count)
        # Gemini embeddings (CV + job pre-rank) — its own account pool; the
        # embedding RPD is the capacity bottleneck, so a 2nd embed account here is
        # the highest-leverage scale-up. Falls back to the verdict keys if no
        # dedicated embed key is set.
        gemini_embed_key = _shard_slice(
            _discover_keys("GEMINI_EMBED_API_KEY"), shard_index, shard_count) or gemini_key

        combined, job_embeddings = attach_similarity(
            combined, user["cv_text"], gemini_embed_key,
            job_embed_cache=job_embed_cache, paths=paths,
        )
        complete_urls = set(combined.loc[combined["_complete_source"], "job_url"])
        trusted_embeddings = {url: vector for url, vector in job_embeddings.items() if url in complete_urls}

        # 4b. Semantic dedup — drop "same job reposted at a new URL" against this
        # user's rolling 14-day embedding history (the multi-user analog of the
        # legacy local cache; SupabaseJobTracker already handled exact-URL repeats).
        history = load_job_embedding_history(user_id, client=client)
        if history and trusted_embeddings:
            before = len(combined)
            combined = drop_semantic_duplicates(combined, trusted_embeddings, history=history)
            dropped = before - len(combined)
            if dropped:
                logger.info("User %s: semantic dedup dropped %d reposted job(s).", user_id, dropped)

        # 4c. Relevance floor — drop GLOBAL jobs too textually-dissimilar to the CV
        # to be worth an AI verdict. Ranking only ORDERS; this GATES, so a thin day
        # can't fill the top-N with unrelated jobs that then clear the 55% floor.
        # Guarded (no-op on embedding outage) and exempts local jobs; the log line
        # prints the similarity spread so SIMILARITY_FLOOR can be tuned from real data.
        if SIMILARITY_FLOOR > 0 and job_embeddings and "similarity" in combined.columns:
            sims = pd.to_numeric(combined["similarity"], errors="coerce").dropna()
            before = len(combined)
            combined = _apply_similarity_floor(combined, job_embeddings, SIMILARITY_FLOOR)
            dropped = before - len(combined)
            if not sims.empty:
                logger.info(
                    "User %s: similarity floor %.2f — sim [%.3f..%.3f] median %.3f; dropped %d/%d.",
                    user_id, SIMILARITY_FLOOR, sims.min(), sims.max(), sims.median(), dropped, before,
                )

        # 5. Split into AI-eval set + lower-ranked
        if combined.empty:
            _finalize_run(client, run_id, status="success", **stats)
            return
        combined = combined.sort_values(
            ["has_location_evidence", "path_fit"], ascending=False, kind="stable"
        ).reset_index(drop=True)
        top_n = int(user.get("ai_eval_top_n") or AI_EVAL_TOP_N)
        if len(combined) > top_n:
            top_slice = combined.head(top_n)
            rest = combined.iloc[top_n:]
            n_wild = min(WILDCARD_COUNT, len(rest))
            wildcards = rest.sample(n_wild, random_state=42) if n_wild else rest.iloc[:0]
            ai_set = pd.concat([top_slice, wildcards]).reset_index(drop=True)
            lower_ranked = rest.drop(wildcards.index).reset_index(drop=True)
        else:
            ai_set = combined.reset_index(drop=True)
            lower_ranked = pd.DataFrame()

        # 6. Top section — Cerebras+Groq
        description_cache = {}
        ai_set = _run_ai_loop(
            ai_set, user["cv_text"],
            provider="cerebras_groq",
            cerebras_key=cerebras_key, groq_key=groq_key,
            preferences_for=preferences_for,
            experience_level=experience_level, target_paths=target_paths,
            description_cache=description_cache,
        )
        # 7. Lower-ranked — Gemini Flash Lite
        retry_limit = 5 if ai_set["verdict_received"].any() else LOWER_RANKED_EVAL_LIMIT
        retries = ai_set[ai_set["evaluation_failed"]].head(retry_limit)
        eval_slice = pd.concat([retries, lower_ranked], ignore_index=True).head(LOWER_RANKED_EVAL_LIMIT)
        if gemini_key and not eval_slice.empty:
            eval_slice = _run_ai_loop(
                eval_slice, user["cv_text"],
                provider="gemini",
                gemini_key=gemini_key,
                preferences_for=preferences_for,
                experience_level=experience_level, target_paths=target_paths,
                description_cache=description_cache,
            )
            scored = pd.concat([
                ai_set[~ai_set["posting_key"].isin(eval_slice["posting_key"])], eval_slice,
            ], ignore_index=True)
        else:
            scored = ai_set
        stats["ai_evaluated"] = int(scored["verdict_received"].sum())
        if not stats["ai_evaluated"] and scored["evaluation_failed"].any():
            raise RuntimeError("No AI provider returned a verdict for the shortlisted jobs.")
        scored["display_key"] = scored["verified_posting_url"].map(posting_key).replace("", pd.NA).fillna(scored["posting_key"])
        valid_top = (
            scored[scored["is_valid"]].sort_values("match_percentage", ascending=False, kind="stable")
            .drop_duplicates("display_key")
        )
        lower_ranked = scored[
            scored["review_lead"] & ~scored["display_key"].isin(valid_top["display_key"])
        ].sort_values(
            ["path_fit", "match_percentage"], ascending=False, kind="stable"
        ).drop_duplicates("display_key")
        stats["approved"] = len(valid_top)
        stats["lower_ranked"] = len(lower_ranked)

        # 8. Persist to Supabase
        persisted = _persist_job_results(client, run_id, user_id, valid_top, lower_ranked)
        logger.info("User %s: persisted %d job_results row(s).", user_id, persisted)

        # 9. Send email (skipped on --dry-run). Honor the user's min-match floor
        # for the EMAIL ONLY — every result is still persisted above, so the
        # dashboard shows the full set for review/feedback; the digest is curated.
        configured_floor = user.get("min_match_percentage")
        min_match = MATCH_DISPLAY_THRESHOLD if configured_floor is None else int(configured_floor)
        email_top = _filter_by_min_match(valid_top, min_match)
        email_lower = _filter_by_min_match(lower_ranked, min_match).head(5)
        if min_match > 0:
            logger.info(
                "User %s: min_match=%d%% → emailing %d/%d top + %d/%d lower-ranked.",
                user_id, min_match, len(email_top), len(valid_top),
                len(email_lower), len(lower_ranked),
            )
        if not dry_run and (not email_top.empty or not email_lower.empty):
            # W2: mint the tokenized feedback-page link for this (user, run).
            # APP_BASE_URL unset or token insert failing (e.g. migration 0012
            # not applied) degrades to the same email without a link — the
            # send itself must never be blocked by the feedback feature.
            feedback_url = None
            app_base = os.environ.get("APP_BASE_URL", "").strip().rstrip("/")
            if app_base and persisted:
                fb_token = create_feedback_token(user_id, run_id, client=client)
                if fb_token:
                    feedback_url = f"{app_base}/f/{fb_token}"
            elif not app_base:
                logger.info(
                    "User %s: APP_BASE_URL not set — email goes out without a feedback link.",
                    user_id,
                )

            html, text, subject = format_match_digest(
                email_top.to_dict("records"), email_lower.to_dict("records"), feedback_url=feedback_url,
            )
            ok, _info = send_email_transport(
                user["notification_email"],
                subject,
                html,
                text=text,
            )
            # Record delivery outcome (Tier D) so the admin can see send failures —
            # a run can "succeed" while its email silently fails (e.g. SMTP auth).
            if ok:
                email_status = "sent"
            else:
                email_status = "failed"
                email_error = str(_info)[:1000] if _info else "send returned not-ok"
                logger.warning("User %s: email send failed — run success, email FAILED: %s",
                               user_id, email_error)
        elif dry_run:
            email_status = "skipped"
            logger.info("User %s: --dry-run, email not sent.", user_id)

        kept_urls = set()
        if email_status == "sent":
            kept_urls.update(email_top["job_url"])
            kept_urls.update(email_lower["job_url"])
        if persisted == len(valid_top) + len(lower_ranked):
            kept_urls.update(valid_top.loc[~valid_top["posting_key"].isin(email_top["posting_key"]), "job_url"])
        kept_keys = scored.loc[scored["job_url"].isin(kept_urls), "display_key"]
        related = scored[scored["display_key"].isin(kept_keys)]
        kept_urls.update(related["job_url"])
        kept_urls.update(filter(None, related["verified_posting_url"]))
        for url in kept_urls:
            tracker.mark_seen(url)
        survivors = {u: v for u, v in trusted_embeddings.items() if u in kept_urls and v is not None}
        if survivors:
            save_job_embedding_history(user_id, survivors, client=client)

        _finalize_run(client, run_id, status="success", **stats,
                      email_status=email_status, email_error=email_error)
        tracker.save()

    except Exception as e:
        logger.error("User %s: pipeline crashed: %s\n%s", user_id, e, traceback.format_exc())
        _finalize_run(
            client, run_id, status="failed",
            error=f"{type(e).__name__}: {e}",
            **stats,
        )
        # Pull the claim back to a short retry so a transient failure recovers
        # well before the full cadence would have allowed.
        _set_next_run(client, user_id, _compute_retry())
        tracker.save()

    finally:
        # Flush this user's LLM/embedding usage tally to Supabase, attributed to
        # them, and reset for the next user. Runs on success AND failure so even
        # a crashed run's spent calls are counted. Never raises into the loop.
        _flush_llm_usage(client, user_id)


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

def main(argv: Optional[list] = None) -> int:
    parser = argparse.ArgumentParser(description="Multi-user job-alerts worker (B7).")
    parser.add_argument("--dry-run", action="store_true",
                        help="Persist runs+results to Supabase but do NOT send email.")
    parser.add_argument("--user-id", default=None,
                        help="Process only this user (UUID). Useful for onboarding / replays.")
    parser.add_argument("--skip-due-check", action="store_true",
                        help="Ignore preferences.next_run_at gating (use with --user-id).")
    parser.add_argument("--manual", action="store_true",
                        help="Mark this run as a user-initiated manual dispatch "
                             "(stamps run_trigger='manual' and cancels today's "
                             "pending scheduled run). Use with --user-id.")
    parser.add_argument("--admin-override", action="store_true",
                        help="Admin forced run: bypass the 2/day budget cap. "
                             "Use with --user-id (ignored otherwise).")
    # --- Sharding (parallel matrix jobs) ---
    parser.add_argument("--shard-index", type=int, default=0,
                        help="This shard's index in [0, shard-count). Processes only "
                             "users whose hash maps to it, using a disjoint key slice.")
    parser.add_argument("--shard-count", type=int, default=1,
                        help="Total number of parallel shards (matrix size). 1 = no sharding.")
    parser.add_argument("--collect-local-only", action="store_true",
                        help="Collect the shared local-market jobs, write them to "
                             "--local-jobs-file, and exit. The 'collect-local' stage of "
                             "the sharded workflow uses this so local sources are scraped ONCE.")
    parser.add_argument("--local-jobs-file", default=None,
                        help="Path to the shared local-jobs JSON. With --collect-local-only "
                             "it's the OUTPUT; otherwise it's READ instead of re-scraping.")
    args = parser.parse_args(argv)

    configure_logging()

    # Normalize shard params defensively (a bad matrix value shouldn't crash).
    shard_count = args.shard_count if args.shard_count and args.shard_count > 0 else 1
    shard_index = args.shard_index if 0 <= args.shard_index < shard_count else 0

    # Stage 1 of the sharded workflow: scrape local jobs once and hand off via a
    # file (uploaded as an artifact). No Supabase / users needed here.
    if args.collect_local_only:
        out = args.local_jobs_file or "data/local_jobs.json"
        if not INCLUDE_LOCAL_SOURCES:
            logger.info("Local sources disabled — writing empty local-jobs file.")
            return 0 if _dump_local_jobs(out, []) else 1
        if not _dump_local_jobs(out, []):
            return 1
        try:
            gemini_key = os.environ.get("GEMINI_API_KEY", "")
            jobs, st = collect_local_raw_jobs(
                gemini_key=gemini_key, checkpoint=lambda rows: _dump_local_jobs(out, rows),
            )
            logger.info(
                "collect-local: %d job(s) (ats=%d ddg=%d jobspy=%d telegram=%d jobs_ps=%d) → %s",
                len(jobs), st["ats_jobs"], st["ddg_jobs"], st["jobspy_jobs"],
                st["telegram_jobs"], st["jobsps_jobs"], out,
            )
        except Exception as e:
            logger.error("collect-local failed: %s — preserving the most recent snapshot.", e)
            return 1
        return 0 if _dump_local_jobs(out, jobs) else 1

    try:
        client = get_service_client()
    except SupabaseConfigError as e:
        logger.critical(str(e))
        return 2

    users = _load_due_users(
        client,
        only_user_id=args.user_id,
        skip_due_check=args.skip_due_check,
    )
    # Keep only the users that belong to THIS shard (disjoint across shards). A
    # targeted --user-id run still routes to its hash-assigned shard, so the other
    # shards no-op rather than double-processing.
    if shard_count > 1:
        users = [u for u in users if _user_shard(u["user_id"], shard_count) == shard_index]
        logger.info("Shard %d/%d: %d user(s) after sharding.", shard_index, shard_count, len(users))
    logger.info("Multi-user runner: %d user(s) to process.", len(users))
    if not users:
        return 0

    api_cache = _ApiCache()
    # Shared local-market jobs: loaded from the collect-local artifact when sharded
    # (so shards don't each re-scrape), otherwise scraped once on first use.
    local_cache = (
        _LocalJobsCache(from_file=args.local_jobs_file) if INCLUDE_LOCAL_SOURCES else None
    )
    # Shared job-embedding cache: dedupes embeds WITHIN a tick (a job seen by
    # multiple due users via the shared global scrape is embedded once) AND ACROSS
    # ticks — seeded from the disk cache the workflow persists, so the slowly-
    # churning public feeds aren't re-embedded every tick. The embedding is a pure
    # function of the job text (keyed by its sha256), so reuse is exact. Flushed
    # back to disk after the loop. Empty/failed load → old per-tick-only behavior.
    job_embed_cache: dict = load_job_embedding_cache()
    if job_embed_cache:
        logger.info("Job-embedding cache: seeded %d entr%s from disk.",
                    len(job_embed_cache), "y" if len(job_embed_cache) == 1 else "ies")
    # A manual dispatch targets exactly one user (--user-id); guard against
    # --manual being passed for a whole-batch run, which would mis-stamp every
    # scheduled tick as manual.
    trigger = "manual" if (args.manual and args.user_id) else "scheduled"
    if args.manual and not args.user_id:
        logger.warning("--manual ignored: it requires --user-id. Treating as scheduled.")
    # Admin override only makes sense for a single targeted user; a batch override
    # would let the whole cohort blow past the budget, which is never intended.
    admin_override = bool(args.admin_override and args.user_id)
    if args.admin_override and not args.user_id:
        logger.warning("--admin-override ignored: it requires --user-id.")
    tick_start = time.time()
    for user in users:
        user_start = time.time()
        logger.info("--- Starting user %s (%s) ---", user["user_id"], trigger)
        _run_for_user(user, client, api_cache, dry_run=args.dry_run,
                      local_cache=local_cache, trigger=trigger,
                      admin_override=admin_override, job_embed_cache=job_embed_cache,
                      shard_index=shard_index, shard_count=shard_count)
        logger.info(
            "--- Finished user %s in %.1fs ---",
            user["user_id"], time.time() - user_start,
        )

    # Persist this tick's embeddings (seeded + newly computed) so the next tick
    # reuses them instead of re-embedding the same slowly-churning feed jobs.
    save_job_embedding_cache(job_embed_cache)

    logger.info(
        "Multi-user runner: %d user(s) done in %.1fs.",
        len(users), time.time() - tick_start,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
