"""Private per-posting diagnostics. Never include a CV, prompt or raw provider error."""
import argparse
import base64
import json
import os
import re
import sys
import zlib

from nacl.public import PrivateKey, PublicKey, SealedBox

from pipeline.core_match import text, posting_key
from pipeline.retrieval import still_hiring_label

MARK = "JOB_PREVIEW_V1 "


def report_rows(scored, unique, *, min_match=0, email_keys=None):
    winners = set(unique.get("posting_key", []))
    rows = []
    for job in scored.to_dict("records"):
        scored_ok = job["verdict_received"]
        status = ("confirmed" if job["is_valid"] else "review" if job["review_lead"]
                  else "failed" if job["evaluation_failed"] else "rejected" if scored_ok else "skipped")
        reasons = list(job.get("blockers", ()))
        if job["posting_key"] not in winners:
            reasons.append("Duplicate of another posting in this preview")
            status = "duplicate"
        info = {k: text(job.get(k))[:200] for k in
                ("title", "company", "location", "source", "site", "review_route", "review_provider",
                 "review_model", "review_model_source", "description_quality", "evidence_source")}
        url = text(job.get("verified_posting_url")) or text(job.get("job_url"))
        info.update(status=status, url=url if posting_key(url) else "", blockers=reasons)
        info["window"] = still_hiring_label(job) or "Current search"
        if scored_ok:
            info.update({k: int(job[k]) for k in ("match_percentage", "tech_fit", "experience_fit")})
            if status in {"confirmed", "review"}:
                info["delivery"] = ("Included in digest" if info["match_percentage"] >= min_match
                                    else f"Dashboard only (email minimum {min_match}%)")
                if email_keys is not None and job["posting_key"] not in email_keys and info["match_percentage"] >= min_match:
                    info["delivery"] = "Dashboard only (review criteria or lead limit)"
            info["eligibility"] = text(job.get("eligibility_note"))
            if "Another listing" in info["eligibility"]:
                info["related_listing"] = text(job.get("palestine_board_reference"))
        rows.append(info)
    return rows


def render(rows):
    for job in sorted(rows, key=lambda x: ["confirmed","review","rejected","skipped","failed","duplicate"].index(x["status"])):
        source = job["source"] or job["site"]
        heading = f"{job['status'].upper()} | {job['title']} | {job['company']} | {job['location']} | {source}"
        lines = [heading, job["url"]]
        if job.get("window"):
            lines.append(job["window"])
        if job.get("review_model"):
            lines.append(f"Verdict: {job['review_provider']} / {job['review_model']} ({job['review_model_source']})")
        if "match_percentage" in job:
            lines.append(f"Fit {job['match_percentage']}%, technical {job['tech_fit']}, experience {job['experience_fit']}")
            if job.get("delivery"):
                lines.append(job["delivery"])
            if job.get("evidence_source"):
                lines.append("CV evidence: " + job["evidence_source"])
            if job["eligibility"] and job["eligibility"] not in job["blockers"]:
                lines.append(job["eligibility"])
        lines.extend("- " + reason for reason in job["blockers"])
        if job.get("related_listing"):
            lines.append("Separate listing for context only: " + job["related_listing"])
        print("\n".join(re.sub(r"[\x00-\x1f\x7f-\x9f]", " ", line) for line in lines), end="\n\n")


def show_report(scored, unique, *, min_match=0, email_keys=None, funnel=None):
    rows = report_rows(scored, unique, min_match=min_match, email_keys=email_keys)
    if os.getenv("GITHUB_ACTIONS") != "true":
        if not os.getenv("CI"):
            render(rows)
        return
    key = os.getenv("PREVIEW_PUBLIC_KEY")
    if not key:
        print("Private report omitted. Supply a public key and user_id for a targeted preview.")
        return
    box = SealedBox(PublicKey(bytes.fromhex(key)))
    report = {"rows": rows, "sources": funnel.counts} if funnel is not None else rows
    payload = json.dumps(report, ensure_ascii=False).encode()
    encrypted = base64.b64encode(box.encrypt(zlib.compress(payload))).decode()
    parts = [encrypted[i:i+2000] for i in range(0, len(encrypted), 2000)]
    for i, part in enumerate(parts):
        print(f"{MARK}{i}/{len(parts)} {part}")


def decode_report(lines, private):
    parts = {}
    total = 0
    for line in lines:
        m = re.search(MARK + r"(\d+)/(\d+) ([A-Za-z0-9+/=]+)\s*$", line)
        if m:
            i, count = int(m[1]), int(m[2])
            if i in parts or total not in (0, count):
                raise ValueError("Expected one preview per run")
            parts[i], total = m[3], count
    if not total or len(parts) != total:
        raise ValueError("Missing or incomplete preview")
    encrypted = base64.b64decode("".join(parts[i] for i in range(total)), validate=True)
    return json.loads(zlib.decompress(SealedBox(private).decrypt(encrypted)))


def decode(lines, private):
    report = decode_report(lines, private)
    return report["rows"] if isinstance(report, dict) else report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("keygen", "read"))
    parser.add_argument("keyfile")
    args = parser.parse_args()
    if args.command == "keygen":
        private = PrivateKey.generate()
        with os.fdopen(os.open(args.keyfile, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as f:
            f.write(bytes(private))
        print(bytes(private.public_key).hex())
    else:
        with open(args.keyfile, "rb") as f:
            report = decode_report(sys.stdin, PrivateKey(f.read()))
            if isinstance(report, dict):
                print(json.dumps(report["sources"], indent=2))
                report = report["rows"]
            render(report)
