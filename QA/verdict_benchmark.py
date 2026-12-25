"""Offline provider comparison. Export synthetic prompts or score captured responses.

python -m QA.verdict_benchmark                  # JSONL prompts on stdout
python -m QA.verdict_benchmark results.jsonl    # rows with id and response text
python -m QA.verdict_benchmark --self-test      # deterministic decision controls
"""
import json
import sys
from collections import Counter
from pathlib import Path

from pipeline.core_ai import _build_verdict_prompt, _parse_ai_response, _score_posting


def cases():
    for i, (language, db) in enumerate((("Python", "PostgreSQL"), ("Java", "MySQL"),
                                       ("TypeScript", "Redis"), ("Ruby", "MongoDB"))):
        cv = f"Built services with {language} and {db}."
        duty = f"Develop applications using {language} and {db}."
        for group, location, detail, profile, expected in (
            ("local", "Ramallah", "Junior position.", cv, True),
            ("world", "Remote", "Work from anywhere in the world.", cv, True),
            ("regional", "Remote, EMEA", "Remote position.", cv, False),
            ("restricted", "Remote", "You must live in Canada.", cv, False),
            ("experience", "Nablus", "Minimum 5 years of experience required.", cv, False),
            ("indirect", "Ramallah", "", f"Our client requires {language} and {db}.", False),
        ):
            cid = f"{group}-{i}"
            row = dict(title="Backend Developer", company="Fixture", location=location,
                       description_quality="source", job_url=f"https://example.org/jobs/{cid}")
            yield cid, row, profile, duty + " " + detail, expected


def compare(responses):
    stats = Counter()
    for cid, row, cv, body, expected in cases():
        if cid not in responses:
            stats["missing"] += 1
            continue
        try:
            result = _parse_ai_response(responses[cid])
            verdict = _score_posting(row, result, cv, body, "entry")
        except (TypeError, ValueError, AttributeError, KeyError):
            stats["invalid"] += 1
            continue
        if verdict["is_valid"]:
            stats["supported" if expected else "unsupported"] += 1
        else:
            stats["missed" if expected else "withheld"] += 1
    return dict(stats)


if __name__ == "__main__":
    if len(sys.argv) == 1:
        for cid, row, cv, body, _ in cases():
            print(json.dumps(dict(id=cid, prompt=_build_verdict_prompt(row, cv, body))))
    elif sys.argv[1] == "--self-test":
        fixed = json.dumps(dict(is_valid=True, tech_fit=90, experience_fit=90,
                                suspicious=False, scam=False))
        stats = compare({cid: fixed for cid, *_ in cases()})
        print(stats)
        assert stats == {"supported": 8, "withheld": 16}
    else:
        results = {}
        for line in Path(sys.argv[1]).read_text(encoding="utf-8-sig").splitlines():
            item = json.loads(line)
            if item["id"] in results:
                raise ValueError("Duplicate response ID")
            results[item["id"]] = item["response"]
        print(compare(results))
