"""Let newly supported dashboard leads compete once for a fresh verdict."""
from datetime import datetime, timedelta, timezone
import logging

from pipeline.core_match import assess_match, posting_key, text
from pipeline.core_posting import source_description
from pipeline.open_role_turns import fingerprint

logger = logging.getLogger(__name__)
_MISSING = (
    "The CV fit needs a closer look.",
    "Missing or unverifiable CV excerpt.",
    "Missing or unverifiable posting excerpt.",
    "Missing or unverifiable posting excerpt. Missing or unverifiable CV excerpt.",
    "Verified excerpts lack specific common skills or include a negation.",
)


def _supported(row, lead, user, level):
    # Only a dashboard lead without prior proof. Regional leads can have
    # been emailed, but require positive evidence and have zero logistics.
    if (lead["ai_evaluated"] is not False or lead["is_valid"] is not None
            or lead["logistics_fit"] not in (75, 100) or lead["suspicious"]
            or lead["pre_flagged_low_quality"] or lead["title"] != row["title"]
            or lead["company"] != row["company"]):
        return False
    lines = text(lead["ai_verdict"]).splitlines()
    if len(lines) != 3 or not lines[0].startswith("Still hiring · ") or lines[2] not in _MISSING:
        return False
    # A review lead previously passed the model's validity check. Use its
    # actual scores solely to test whether local evidence has improved.
    probe = dict(is_valid=True, suspicious=False, scam=False,
                 tech_fit=lead["tech_fit"], experience_fit=lead["experience_fit"])
    current = dict(row, description_quality="source", home_country=user.get("home_country") or "Palestine")
    result = assess_match(current, probe, user["cv_text"], row["description"], level)
    return result["is_valid"] and result["eligibility_note"] == lines[1]


def eligible_rechecks(client, user, jobs, tracker, level):
    """Fail closed on absent or ambiguous history. Never alter seen_jobs."""
    if not user.get("user_id") or jobs.empty or "still_hiring" not in jobs:
        return set()

    def read(table, columns):
        return client.table(table).select(columns).eq("user_id", user["user_id"])

    try:
        live = {}
        for row in jobs[jobs["still_hiring"].eq(True)].to_dict("records"):
            key = posting_key(row.get("job_url"))
            if not (key and text(row.get("source")).startswith("ats_") and tracker.is_seen(key)):
                continue
            if key in live:
                live[key] = None
                continue
            posting = source_description(row)
            direct = posting_key(row.get("job_url_direct"))
            if posting.quality == "source" and direct in ("", key):
                live[key] = dict(row, description=posting.body, title=text(row.get("title")),
                                 location="" if row.get("location_is_inferred") is True else text(row.get("location")))
            else:
                live[key] = None
        if not live:
            return set()
        since = (datetime.now(timezone.utc) - timedelta(days=14)).isoformat()
        leads = (read("job_results", "id,run_id,title,company,job_url,ai_evaluated,is_valid,ai_verdict,"
                      "logistics_fit,tech_fit,experience_fit,suspicious,pre_flagged_low_quality")
                 .eq("ai_evaluated", False).gte("created_at", since)
                 .order("id", desc=True).limit(80).execute().data)
        candidates = {}
        for lead in leads:
            key = posting_key(lead["job_url"])
            if live.get(key) and _supported(live[key], lead, user, level):
                candidates[key] = lead
        if not candidates:
            return set()
        # The same posting must have been scored exactly once, on the
        # recorded run. A changed description or second verdict closes it.
        turns = (read("open_role_turns", "run_id,scored").gte("created_at", since)
                 .order("run_id", desc=True).limit(90).execute().data)
        companies = list({lead["company"] for lead in candidates.values()})
        history = (read("job_results", "id,job_url").in_("company", companies)
                   .limit(500).execute().data)
        if len(history) >= 500 or len(turns) >= 90:
            return set()
        ids = [lead["id"] for lead in candidates.values()]
        touched = {r["job_result_id"] for table in ("feedback", "bookmarks")
                   for r in read(table, "job_result_id").in_("job_result_id", ids).execute().data}
        feedback = (read("feedback", "job_url").in_("company", companies).limit(500).execute().data)
        if len(feedback) >= 500:
            return set()
        reacted = {posting_key(r["job_url"]) for r in feedback}
        allowed = []
        for key, lead in candidates.items():
            token = fingerprint(live[key])
            attempts = [t["run_id"] for t in turns if token in t["scored"]]
            previous = [r["id"] for r in history if posting_key(r["job_url"]) == key]
            if (attempts == [lead["run_id"]] and previous == [lead["id"]]
                    and lead["id"] not in touched and key not in reacted):
                allowed.append(key)
        return set(allowed[:2])
    except Exception as exc:
        logger.warning("Skipped dashboard rechecks (%s).", type(exc).__name__)
        return set()


def suppress_repeated_leads(scored, keys):
    if keys:
        scored.loc[scored["posting_key"].isin(keys), "review_lead"] = False
