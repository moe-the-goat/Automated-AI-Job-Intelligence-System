"""
CORE FEEDBACK (Supabase) MODULE
-------------------------------
Supabase-backed analog of `pipeline.core_feedback`. Same public API shape so
multi_user_runner.py can plug it into the same RAG / digest switch the
single-user pipeline uses.

Mapping vs the GitHub Contents API version:

  load_candidate_preferences(user_id)   -> SELECT preferences.candidate_preferences
  count_feedback_entries(user_id)       -> SELECT profiles.feedback_count  (denormalized)
  load_feedback_embeddings(user_id)     -> SELECT feedback + feedback_embeddings
                                            shaped as {"entries": [{"text", "embedding"}]}
                                            so core_embedding.retrieve_relevant_feedback
                                            consumes it unchanged.
  ensure_feedback_embeddings(user_id, embed_api_key)
                                        -> embed any feedback rows with no embedding
                                            yet, insert into feedback_embeddings,
                                            return total feedback count.

ingest_pending_feedback() has no analog — in the multi-user world feedback
lands directly in the `feedback` table via the Next.js /api/feedback route,
so there's nothing to drain at run start.

The RAG_FEEDBACK_THRESHOLD / RAG_TOP_K constants are re-exported from the
old module so both paths stay in lockstep when we tune them.
"""

import hashlib
import secrets
from datetime import datetime, timedelta, timezone
from typing import Optional

from pipeline.logging_setup import get_logger
from pipeline.core_feedback import RAG_FEEDBACK_THRESHOLD, RAG_TOP_K
from pipeline.core_supabase import get_service_client

logger = get_logger(__name__)

# Lifetime of an email feedback link (task W2). Must stay in sync with the
# default on email_feedback_tokens.expires_at (migration 0012) and the copy
# in the email CTA / web page.
FEEDBACK_TOKEN_TTL_DAYS = 30

__all__ = [
    "RAG_FEEDBACK_THRESHOLD",
    "RAG_TOP_K",
    "FEEDBACK_TOKEN_TTL_DAYS",
    "load_candidate_preferences",
    "count_feedback_entries",
    "load_feedback_embeddings",
    "ensure_feedback_embeddings",
    "format_entry_text",
    "create_feedback_token",
]


def create_feedback_token(user_id: str, run_id: int, *, client=None,
                          ttl_days: int = FEEDBACK_TOKEN_TTL_DAYS) -> Optional[str]:
    """Mint the secret behind one email's feedback page (task W2).

    Returns the RAW url-safe token for embedding in the email URL, or None on
    any failure — the caller degrades to an email without a feedback link.
    Only the SHA-256 hex lands in email_feedback_tokens: a read of the table
    (or a leaked backup) cannot reconstruct working links. The matching hash
    check lives in the SECURITY DEFINER RPCs from migration 0012.
    """
    if not user_id or not run_id:
        return None
    client = client or get_service_client()
    token = secrets.token_urlsafe(32)   # 256 bits of entropy, 43 url-safe chars
    token_hash = hashlib.sha256(token.encode("utf-8")).hexdigest()
    expires_at = datetime.now(timezone.utc) + timedelta(days=ttl_days)
    try:
        client.table("email_feedback_tokens").insert({
            "token_hash": token_hash,
            "user_id": user_id,
            "run_id": run_id,
            "expires_at": expires_at.isoformat(),
        }).execute()
        return token
    except Exception as e:
        logger.error(
            "create_feedback_token failed for user %s run %s — the email goes "
            "out WITHOUT a feedback link (is migration 0012 applied?): %s",
            user_id, run_id, e,
        )
        return None


def format_entry_text(entry: dict) -> str:
    """Canonical short-text representation of a Supabase feedback row.

    Matches `core_feedback.format_entry_text` for the GitHub-backed log so
    embeddings created here and there are directly comparable. The schema
    drift is small (Supabase row has `feedback_type` not `feedback`,
    `company`/`title` are denormalized columns rather than nested) — we
    paper over it here, in one place.
    """
    if not isinstance(entry, dict):
        return ""
    feedback_type = entry.get("feedback_type") or entry.get("feedback") or "unknown"
    title = entry.get("title") or "?"
    company = entry.get("company") or "?"
    parts = [f"[{feedback_type}]", f"{title} @ {company}"]
    note = entry.get("note")
    if note:
        parts.append(f"— note: {note}")
    return " ".join(parts)


def load_candidate_preferences(user_id: str, client=None) -> str:
    """Return preferences.candidate_preferences for the user, or '' on miss/error."""
    if not user_id:
        return ""
    client = client or get_service_client()
    try:
        resp = (
            client.table("preferences")
            .select("candidate_preferences")
            .eq("user_id", user_id)
            .limit(1)
            .execute()
        )
        rows = resp.data or []
        if not rows:
            return ""
        return rows[0].get("candidate_preferences") or ""
    except Exception as e:
        logger.warning("load_candidate_preferences failed for %s: %s", user_id, e)
        return ""


def load_blocked_companies(user_id, client):
    """Read only the requesting user's current company-block reactions."""
    if not user_id:
        return set()
    companies = set()
    page_size = 500
    try:
        for offset in range(0, 10_000, page_size):
            rows = (
                client.table("feedback").select("company").eq("user_id", user_id)
                .eq("feedback_type", "block_company").order("id")
                .range(offset, offset + page_size - 1).execute()
            ).data or []
            companies.update(
                " ".join(row["company"].casefold().split()) for row in rows if row.get("company")
            )
            if len(rows) < page_size:
                break
    except Exception as exc:
        logger.warning("Could not load company blocks for user %s: %s", user_id, exc)
    return companies


def count_feedback_entries(user_id: str, client=None) -> int:
    """Return profiles.feedback_count for the user.

    Denormalized counter is incremented by the /api/feedback route on insert
    so a fast SELECT replaces a COUNT(*) over the feedback table on every run.
    Falls back to 0 silently — a wrong-low count just means we stay in digest
    mode for one more cycle, never a silent crash.
    """
    if not user_id:
        return 0
    client = client or get_service_client()
    try:
        resp = (
            client.table("profiles")
            .select("feedback_count")
            .eq("user_id", user_id)
            .limit(1)
            .execute()
        )
        rows = resp.data or []
        if not rows:
            return 0
        return int(rows[0].get("feedback_count") or 0)
    except Exception as e:
        logger.warning("count_feedback_entries failed for %s: %s", user_id, e)
        return 0


def _feedback_changed_since(submitted_at, embedded_at):
    if not submitted_at or not embedded_at:
        return False
    try:
        changed = datetime.fromisoformat(submitted_at.replace("Z", "+00:00"))
        embedded = datetime.fromisoformat(embedded_at.replace("Z", "+00:00"))
        return changed > embedded
    except (TypeError, ValueError):
        return True


def load_feedback_embeddings(user_id: str, client=None) -> dict:
    """Return the user's feedback corpus shaped for core_embedding.retrieve_relevant_feedback.

    Shape: {"entries": [{"text": str, "embedding": list[float]}, ...]}

    Joins `feedback` with `feedback_embeddings` on feedback.id. Rows without
    an embedding yet (ensure_feedback_embeddings hasn't caught up) are
    dropped — retrieval would skip them anyway and including them just
    inflates the result list.
    """
    empty = {"entries": []}
    if not user_id:
        return empty
    client = client or get_service_client()

    try:
        # Inner join via Supabase's foreign-key embed syntax. `embedding` is a
        # pgvector — supabase-py returns it as a string like "[0.1,0.2,...]"
        # on the wire (PostgREST serializes vectors that way), so we parse
        # below.
        resp = (
            client.table("feedback")
            .select(
                "id, feedback_type, title, company, note, submitted_at, "
                "feedback_embeddings!inner(embedding, embedded_at)"
            )
            .eq("user_id", user_id)
            .order("submitted_at", desc=True)
            .execute()
        )
    except Exception as e:
        logger.warning("load_feedback_embeddings failed for %s: %s", user_id, e)
        return empty

    entries = []
    for row in resp.data or []:
        embed_payload = row.get("feedback_embeddings")
        # supabase-py returns the joined record as either a dict (single match)
        # or a list with one element depending on schema; tolerate both.
        if isinstance(embed_payload, list):
            embed_payload = embed_payload[0] if embed_payload else None
        if not isinstance(embed_payload, dict):
            continue
        if _feedback_changed_since(row.get("submitted_at"), embed_payload.get("embedded_at")):
            continue
        vec = _parse_pgvector(embed_payload.get("embedding"))
        if vec is None:
            continue
        text = format_entry_text(row)
        if not text:
            continue
        entries.append({"text": text, "embedding": vec})

    return {"entries": entries}


def ensure_feedback_embeddings(
    user_id: str,
    embed_api_key: str,
    client=None,
    *,
    min_entries=0,
) -> int:
    """Embed new or edited feedback once the retrieval corpus is large enough.

    Returns the feedback count so the caller can decide when to use retrieval.
    """
    if not user_id:
        return 0
    client = client or get_service_client()

    try:
        all_resp = (
            client.table("feedback")
            .select("id, feedback_type, title, company, note, submitted_at")
            .eq("user_id", user_id)
            .order("submitted_at", desc=True)
            .execute()
        )
        feedback_rows = all_resp.data or []
    except Exception as e:
        logger.warning("ensure_feedback_embeddings: feedback fetch failed for %s: %s", user_id, e)
        return 0

    total = len(feedback_rows)
    if total == 0 or total < min_entries:
        return total

    try:
        emb_resp = (
            client.table("feedback_embeddings")
            .select("feedback_id, embedded_at")
            .eq("user_id", user_id)
            .execute()
        )
        already_embedded = {r["feedback_id"]: r.get("embedded_at") for r in (emb_resp.data or [])}
    except Exception as e:
        logger.warning("ensure_feedback_embeddings: existing-embedding fetch failed for %s: %s", user_id, e)
        return total

    missing = [
        row for row in feedback_rows
        if row["id"] not in already_embedded
        or _feedback_changed_since(row.get("submitted_at"), already_embedded[row["id"]])
    ]
    if not missing:
        return total

    if not embed_api_key:
        logger.warning(
            "ensure_feedback_embeddings: %d row(s) need embedding but no embed API key set "
            "for user %s — RAG will skip those entries.",
            len(missing), user_id,
        )
        return total

    # Lazy import to avoid pulling google-genai into pipelines that don't need it.
    from pipeline.core_embedding import embed_feedback_text

    new_rows = []
    skipped = 0
    for row in missing:
        text = format_entry_text(row)
        vec = embed_feedback_text(text, embed_api_key) if text else None
        if vec is None:
            skipped += 1
            continue
        new_rows.append({
            "feedback_id": row["id"],
            "user_id": user_id,
            # pgvector's text input format is "[1,2,3]"; PostgREST maps a raw
            # JSON array to a Postgres array literal "{1,2,3}", which fails the
            # vector cast. Send the bracket-string form explicitly.
            "embedding": to_pgvector_literal(vec),
            # Store the timestamp of the version we embedded. If feedback
            # changes mid-request, the new revision will still be refreshed.
            "embedded_at": row.get("submitted_at") or datetime.now(timezone.utc).isoformat(),
        })

    if not new_rows:
        if skipped:
            logger.warning(
                "ensure_feedback_embeddings: %d row(s) couldn't be embedded (API failure) for %s.",
                skipped, user_id,
            )
        return total

    try:
        client.table("feedback_embeddings").upsert(
            new_rows, on_conflict="feedback_id"
        ).execute()
        logger.info(
            "ensure_feedback_embeddings: +%d new, %d skipped, %d total for user %s.",
            len(new_rows), skipped, total, user_id,
        )
    except Exception as e:
        logger.error(
            "ensure_feedback_embeddings: upsert FAILED for user %s (%d rows lost): %s",
            user_id, len(new_rows), e,
        )

    return total


def to_pgvector_literal(vec) -> Optional[str]:
    """Format a list of floats as pgvector's text input literal: '[0.1,0.2,...]'.

    Inverse of _parse_pgvector. Used on INSERT so PostgREST sends a string the
    vector type accepts, rather than a JSON array (which becomes a PG array
    literal and fails the cast). Returns None for an empty / non-list input.
    """
    if not isinstance(vec, list) or not vec:
        return None
    try:
        return "[" + ",".join(repr(float(x)) for x in vec) + "]"
    except (TypeError, ValueError):
        return None


def _parse_pgvector(raw) -> Optional[list]:
    """Best-effort decode of whatever shape PostgREST hands back for a vector column.

    Observed shapes in supabase-py 2.x:
      - list[float]                (rare — only with explicit casting)
      - str "[0.1,0.2,...]"        (default PostgREST JSON serialization of vector)
      - None                       (NULL embedding)

    Returns None on anything we can't safely decode so the caller drops the entry.
    """
    if raw is None:
        return None
    if isinstance(raw, list):
        try:
            return [float(x) for x in raw]
        except (TypeError, ValueError):
            return None
    if isinstance(raw, str):
        s = raw.strip()
        if not (s.startswith("[") and s.endswith("]")):
            return None
        try:
            return [float(x) for x in s[1:-1].split(",") if x.strip()]
        except ValueError:
            return None
    return None
