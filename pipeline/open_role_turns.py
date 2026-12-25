"""Per-profile rotation for the bounded older-employer window.

An admission is a chance to compete for a verdict, never a delivery or
qualification. Keep it separate from both shared collection and seen_jobs.
"""
from datetime import datetime, timedelta, timezone
import hashlib
import logging

from pipeline.core_match import posting_key, text

logger = logging.getLogger(__name__)
BASE_OPEN_ROLES = 10  # Original storage bound through app migration 0033.


def fingerprint(row):
    """Reconsider a changed posting, ignoring tracking and whitespace churn."""
    fields = [posting_key(row.get("job_url"))]
    fields.extend(" ".join(text(row.get(field)).split())
                  for field in ("title", "location", "description"))
    return hashlib.sha256("\0".join(fields).encode()).hexdigest()


def load_turns(client, user_id):
    """Return {fingerprint: (ever scored, most recent turn)}; oldest sorts first."""
    if not user_id:
        return {}
    since = (datetime.now(timezone.utc) - timedelta(days=30)).isoformat()
    try:
        rows = (client.table("open_role_turns").select("admitted,scored")
                .eq("user_id", user_id).gte("created_at", since)
                .order("created_at", desc=True).order("run_id", desc=True).limit(90)
                .execute().data)
        history = {}
        for age, row in enumerate(rows):
            for key in row["admitted"]:
                scored, last = history.get(key, (False, -age))
                history[key] = (scored or key in row["scored"], last)
        return history
    except Exception as exc:
        # Allow deployment before migration 0033 and degrade safely on outages.
        logger.warning("Older posting history unavailable (%s). Using ranked selection.", type(exc).__name__)
        return {}


def admissions(selected):
    if "still_hiring" not in selected:
        return {}
    older = selected.loc[selected["still_hiring"].eq(True)]
    return {row["posting_key"]: fingerprint(row) for row in older.to_dict("records")}


def save_turn(client, user_id, run_id, admitted, scored_keys=()):
    if not admitted or not user_id or not run_id:
        return
    judged = set(scored_keys)

    def insert(entries):
        client.table("open_role_turns").insert({
            "user_id": user_id, "run_id": run_id,
            "admitted": list(entries.values()),
            "scored": [value for key, value in entries.items() if key in judged],
        }).execute()

    try:
        try:
            insert(admitted)
        except Exception as exc:
            # Only a definitive pre-0034 size rejection permits a smaller
            # retry. Never retry an ambiguous insert or log the payload.
            if (len(admitted) <= BASE_OPEN_ROLES or getattr(exc, "code", "") != "23514"
                    or not any(name in str(getattr(exc, "message", "")) for name in (
                        "open_role_turns_admitted_check", "open_role_turns_check"))):
                raise
            logger.warning("Older posting history requires migration 0034. Recording first ten only.")
            insert(dict(list(admitted.items())[:BASE_OPEN_ROLES]))
    except Exception as exc:
        # Never turn a delivered search into a retry for a rotation write.
        logger.warning("Older posting turn not recorded (%s).", type(exc).__name__)
