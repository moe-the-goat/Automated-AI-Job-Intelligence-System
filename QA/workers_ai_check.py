"""Manual Workers Free check. Only generated examples and aggregate logs."""
from collections import Counter
import os

from QA.quality_benchmark import CASES, CV, DUTY
from pipeline.core_ai import _build_verdict_prompt, _parse_ai_response, _score_posting
from pipeline.core_shortlist import shortlist_metadata
from pipeline.workers_ai import Unavailable, WorkersAI


def check(client):
    counts = Counter()
    for index in (0, 2, 4, 5, 9, 11):
        _, location, clause, expected = CASES[index]
        body = f"{DUTY} {clause}"
        row = dict(company="Sample", title="Junior Backend Engineer", location=location,
                   type_fit=True, description_quality="source", job_url="https://example.org/jobs/1")
        row.update(shortlist_metadata(row, ["backend"], body))
        prompt = _build_verdict_prompt(row, CV, body, target_paths="Backend")
        answer = _parse_ai_response(client.request(prompt))
        scored = _score_posting(row, answer, CV, body, "entry")
        counts["parsed"] += 1
        counts["model_reported"] += int(answer.get("review_model_source") == "reported")
        counts["verified"] += int(scored.get("has_cv_evidence", False))
        counts["wrong_confirmations"] += int(scored["is_valid"] and expected != "confirmed")
        counts["missed"] += int(not scored["is_valid"] and expected == "confirmed")
        for field, original in (("role_evidence", body), ("cv_evidence", CV), ("gap_evidence", body)):
            if answer.get(field) and answer[field] not in original:
                counts["unsupported_quotes"] += 1
    return counts


def main():
    client = None
    try:
        client = WorkersAI(os.getenv("CLOUDFLARE_ACCOUNT_ID"), os.getenv("CLOUDFLARE_API_TOKEN"),
                           free_account=os.getenv("WORKERS_FREE_CONFIRMED") == "true")
        result = check(client)
        print("Synthetic decisions", dict(result))
        return int(any(result[k] for k in ("wrong_confirmations", "missed", "unsupported_quotes")))
    except Unavailable as error:
        print("Workers AI stopped", str(error))
        return 1
    except Exception:
        print("Synthetic evaluation stopped")
        return 1
    finally:
        if client:
            print("Attempts", client.attempts, "reported input tokens", client.prompt_tokens,
                  "reported output tokens", client.completion_tokens,
                  "estimated neurons from reported usage", round(client.estimated_neurons, 1))


if __name__ == "__main__":
    raise SystemExit(main())
