"""Persist completed model attempts without recording prompts, secrets or CVs."""
import logging
import os
import uuid

from pipeline.core_llm_usage import get_tracker

log = logging.getLogger(__name__)


def flush_usage(client, user_id, workflow, run=None):
    rows = get_tracker().snapshot_and_reset()
    if not rows:
        return
    count = sum(r["requests"] for r in rows)
    batch = [dict(r, id=str(uuid.uuid4()), workflow=workflow, user_id=user_id,
                  workflow_run=str(run or os.getenv("GITHUB_RUN_ID") or "") or None)
             for r in rows]
    try:
        client.table("ai_usage_batches").insert(batch).execute()
        log.info("llm_usage: %s saved %d calls across %d rows", workflow, count, len(rows))
    except Exception as exc:
        # Only an unambiguous missing table permits legacy fallback. A network
        # timeout may follow a successful insert and trigger.
        if user_id and getattr(exc, "code", "") in ("PGRST205", "42P01"):
            for row in rows:
                payload = {"p_" + k: row[k] for k in (
                    "provider", "model", "day", "requests", "requests_failed", "tokens", "peak_rpm"
                )}
                try:
                    client.rpc("bump_llm_usage", dict(payload, p_user_id=user_id)).execute()
                except Exception:
                    log.warning("llm_usage: legacy write failed for %s", row["model"])
            log.warning("llm_usage: legacy fallback, apply migration 0031")
        else:
            log.warning("llm_usage: %s write unconfirmed for %d attempts (%s)",
                        workflow, count, type(exc).__name__)
