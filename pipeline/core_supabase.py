"""
CORE SUPABASE MODULE
--------------------
Thin server-side wrapper around supabase-py for the multi-user worker.

The worker always uses the **service-role key**, which bypasses Row-Level
Security by design. RLS is enforced for the Next.js app (anon key); the
worker is trusted infrastructure and reads/writes any user's rows.

Also provides `SupabaseJobTracker` — a drop-in replacement for
`pipeline.core_filter.JobTracker` that persists seen URLs in the per-user
`seen_jobs` table instead of `seen_jobs.json`. Same interface (`is_seen`,
`mark_seen`, `save`) so `apply_pipeline_filters(df, tracker=...)` doesn't
care which one it gets.

Env:
  SUPABASE_URL                 required
  SUPABASE_SERVICE_ROLE_KEY    required — server-side, NEVER ship to the browser
"""

from hashlib import sha256
import os
from typing import Optional

from pipeline.logging_setup import get_logger
from pipeline.core_match import listing_key, posting_key, text

logger = get_logger(__name__)


# Cache the client at module level so a multi-user run that touches Supabase
# 50 times reuses the same connection pool instead of reconnecting per call.
_CACHED_CLIENT = None
_HISTORY_PAGE_SIZE = 500
DESCRIPTION_EXCERPT_CHARS = 1000


def linkedin_signature(row, *, excerpt=False):
    """Catch new LinkedIn IDs with the same role, employer, location and substantial text."""
    if not posting_key(row.get("job_url")).startswith("https://www.linkedin.com/jobs/view/"):
        return None
    company, title, location = (" ".join(text(row.get(k)).casefold().split())
                                for k in ("company", "title", "location"))
    body = text(row.get("description")) or text(row.get("description_excerpt"))
    if excerpt:
        body = body[:DESCRIPTION_EXCERPT_CHARS]
    body = " ".join(body.split())
    if not company or not title or len(body) < 300:
        return None
    return company, title, location, sha256(body.encode()).digest()


def _history_key(value):
    raw = text(value)
    if raw.startswith(("urn:ja:linkedin:", "urn:ja:url:")):
        return raw
    key = posting_key(raw)
    if len(key.encode()) > 1800:
        return "urn:ja:url:" + sha256(key.encode()).hexdigest()
    return key


def _repost_key(signature):
    return "urn:ja:linkedin:" + sha256(repr(signature).encode()).hexdigest()


def _read_history(client, table, columns, user_id, timestamp=None, since=None):
    offset = 0
    while True:
        query = client.table(table).select(columns).eq("user_id", user_id)
        if timestamp:
            query = query.gte(timestamp, since)
        query = query.order("id" if table == "job_results" else "job_url")
        response = query.range(offset, offset + _HISTORY_PAGE_SIZE - 1).execute()
        page = response.data or []
        yield from page
        if len(page) < _HISTORY_PAGE_SIZE:
            break
        offset += len(page)


class SupabaseConfigError(RuntimeError):
    """Raised at worker boot when SUPABASE_URL / SUPABASE_SERVICE_ROLE_KEY are missing.

    Fail loud at startup rather than silently producing zero-user runs.
    """


def get_service_client():
    """Return a cached service-role Supabase client.

    Lazy import keeps `supabase` off the import path for the single-user
    `scraper.py` / `local_companies.py` flows that don't touch Supabase.
    """
    global _CACHED_CLIENT
    if _CACHED_CLIENT is not None:
        return _CACHED_CLIENT

    url = os.environ.get("SUPABASE_URL", "").strip()
    key = os.environ.get("SUPABASE_SERVICE_ROLE_KEY", "").strip()
    if not url or not key:
        raise SupabaseConfigError(
            "SUPABASE_URL and SUPABASE_SERVICE_ROLE_KEY must both be set "
            "for the multi-user worker."
        )

    from supabase import create_client  # lazy: not needed in single-user pipeline

    _CACHED_CLIENT = create_client(url, key)
    return _CACHED_CLIENT


def reset_client_cache():
    """Test hook — drop the cached client so the next get_service_client() reconnects."""
    global _CACHED_CLIENT
    _CACHED_CLIENT = None


# ---------------------------------------------------------------------------
# SupabaseJobTracker
# ---------------------------------------------------------------------------

class SupabaseJobTracker:
    """Drop-in replacement for core_filter.JobTracker, backed by `seen_jobs`.

    Interface contract (must match JobTracker):
      - is_seen(url) -> bool
      - mark_seen(url) -> None
      - save() -> None

    Loads the user's evaluated and displayed URLs in pages on construction
    so every is_seen() during the run is O(1). New URLs are buffered and
    flushed in a single UPSERT on save().

    Per-user isolation is enforced at the query level — the worker uses
    service-role (bypasses RLS), so we MUST pass user_id explicitly on every
    read AND write or we'd risk cross-user leaks.
    """

    def __init__(self, user_id: str, client=None):
        if not user_id:
            raise ValueError("SupabaseJobTracker requires a user_id")
        self.user_id = user_id
        self._client = client or get_service_client()
        self.seen_urls: set = set()
        self._pending: list[str] = []
        self.load()

    def load(self):
        try:
            seen = {
                key for row in _read_history(self._client, "seen_jobs", "job_url", self.user_id)
                if (key := _history_key(row.get("job_url")))
            }
            # Historical dashboard results include leads, failed deliveries,
            # and rows saved before a tracker write was interrupted. Recover
            # role-specific keys too, since shared careers links omit them.
            reposts = set()
            columns = "job_url,title,company,location,description_excerpt"
            for row in _read_history(self._client, "job_results", columns, self.user_id):
                if key := posting_key(row.get("job_url")):
                    seen.add(_history_key(key))
                    if role := listing_key(dict(row, source="careers_page")):
                        seen.add(role)
                    if signature := linkedin_signature(row, excerpt=True):
                        reposts.add(signature)
            self.seen_urls = seen
            self.reposts = reposts
            logger.info(
                "SupabaseJobTracker: loaded %d seen URL(s) for user %s.",
                len(self.seen_urls), self.user_id,
            )
        except Exception as exc:
            raise RuntimeError("Could not load complete job history.") from exc

    def is_seen(self, url: Optional[str]) -> bool:
        return _history_key(url) in self.seen_urls

    def is_repost(self, row):
        signature = linkedin_signature(row, excerpt=True)
        return signature in self.reposts or bool(signature and _repost_key(signature) in self.seen_urls)

    def remember_reposts(self, rows):
        # Rejections have no dashboard row from which to recover this identity.
        for row in rows:
            if signature := linkedin_signature(row, excerpt=True):
                self.mark_seen(_repost_key(signature))

    def mark_seen(self, url: Optional[str]) -> None:
        url = _history_key(url)
        if not url:
            return
        if url not in self.seen_urls:
            self.seen_urls.add(url)
            self._pending.append(url)

    def save(self) -> None:
        """Flush newly-seen URLs to the seen_jobs table in a single UPSERT."""
        if not self._pending:
            return
        from datetime import datetime, timezone
        now = datetime.now(timezone.utc).isoformat()
        rows = [{"user_id": self.user_id, "job_url": url, "evaluated_at": now} for url in self._pending]
        try:
            self._client.table("seen_jobs").upsert(
                rows, on_conflict="user_id,job_url"
            ).execute()
            logger.info(
                "SupabaseJobTracker.save: persisted %d new URL(s) for user %s.",
                len(rows), self.user_id,
            )
            self._pending = []
        except Exception as e:
            # Retain the buffer so the caller can retry before discarding the tracker.
            logger.error(
                "SupabaseJobTracker.save FAILED for user %s (%d rows queued): %s",
                self.user_id, len(rows), e,
            )
            return False


# ---------------------------------------------------------------------------
# Per-user job embedding history (semantic dedup — multi-user analog of
# core_embedding's local embedding_history.json)
# ---------------------------------------------------------------------------

# Only compare against recent history — mirrors the legacy 14-day rolling cache.
# Older reposts are no longer "the same job reposted", just normal churn.
JOB_EMBEDDING_LOOKBACK_DAYS = 14


def load_job_embedding_history(user_id: str, client=None) -> dict:
    """Return {job_url: embedding_vector} of this user's recently-surfaced jobs.

    Multi-user equivalent of core_embedding.load_embedding_history(): the rolling
    window of prerank embeddings that drop_semantic_duplicates() compares new
    jobs against. Reads only the last JOB_EMBEDDING_LOOKBACK_DAYS. Returns {} on
    any error so dedup degrades to a no-op rather than crashing the run.
    """
    if not user_id:
        return {}
    client = client or get_service_client()
    from datetime import datetime, timedelta, timezone

    since = (
        datetime.now(timezone.utc) - timedelta(days=JOB_EMBEDDING_LOOKBACK_DAYS)
    ).isoformat()
    try:
        rows = list(_read_history(client, "job_embeddings", "job_url, embedding", user_id, "embedded_at", since))
    except Exception as e:
        logger.warning("load_job_embedding_history failed for %s: %s", user_id, e)
        return {}

    out = {}
    for row in rows:
        url = row.get("job_url")
        vec = row.get("embedding")
        if url and isinstance(vec, list) and vec:
            out[url] = vec
    return out


def save_job_embedding_history(user_id: str, embeddings: dict, client=None) -> int:
    """Upsert {job_url: embedding_vector} for this user. Returns rows written.

    Called with the embeddings of jobs that survived to delivery, so next run's
    dedup has fresh history. embedded_at refreshes on conflict so a re-surfaced
    job stays inside the rolling window. Stored as a plain jsonb array (the
    comparison is a Python cosine loop, not a pgvector query). Best-effort.
    """
    if not user_id or not embeddings:
        return 0
    client = client or get_service_client()
    from datetime import datetime, timezone

    now_iso = datetime.now(timezone.utc).isoformat()
    rows = [
        {"user_id": user_id, "job_url": url, "embedding": list(vec), "embedded_at": now_iso}
        for url, vec in embeddings.items()
        if url and vec is not None
    ]
    if not rows:
        return 0
    try:
        # Chunk to keep the payload sane — vectors are large.
        written = 0
        for i in range(0, len(rows), 100):
            client.table("job_embeddings").upsert(
                rows[i:i + 100], on_conflict="user_id,job_url"
            ).execute()
            written += len(rows[i:i + 100])
        logger.info("save_job_embedding_history: wrote %d embedding(s) for user %s.", written, user_id)
        return written
    except Exception as e:
        logger.error("save_job_embedding_history failed for %s: %s", user_id, e)
        return 0
