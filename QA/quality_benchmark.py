"""Run python -m QA.quality_benchmark. Fixed inputs, no external calls.

Paraphrased requirement patterns from graduate AI, US staffing, cloud
engineering and regional searches. These are regression cases, not estimates
of market precision. Keep the model answer optimistic to test the checks.
"""
from collections import Counter
import pandas as pd

from pipeline.core_match import assess_match
from pipeline.core_shortlist import shortlist_metadata
from pipeline.funnel import digest_leads


CV = "Built Python and SQL services as an intern.\nProjects\nBuilt AI agents with Python."
DUTY = "Develop Python and SQL services."
VISA = "We can sponsor visas for eligible candidates."
CASES = [
    ("graduate AI", "Berlin", VISA + " Graduating students can apply.", "confirmed"),
    ("sponsored role", "London", "Visa sponsorship available.", "confirmed"),
    ("Palestinian workplace", "Nablus", "Projects accepted.", "confirmed"),
    ("graduate exception", "Nablus", "1–2 years of professional experience; recent graduates with projects are welcome.", "confirmed"),
    ("preferred tool", "Ramallah", "Preferred qualifications: Experience with Docker.", "confirmed"),
    ("professional minimum", "California", "Visa sponsorship provided. 1+ year professional experience with either Flask or Django.", "dashboard"),
    ("duration table", "Remote", "Experience: 3+ years.", "dashboard"),
    ("explicit tool", "Ramallah", "You must know Kubernetes.", "dashboard"),
    ("sponsorship unavailable", "London", "We cannot sponsor visas.", "dashboard"),
    ("generic remote", "Remote", "Flexible schedule.", "dashboard"),
    ("regional lead", "Remote, EMEA", "Flexible schedule.", "regional"),
    ("local conflict", "Nablus", "You must live in Canada.", "excluded"),
]


def run():
    outcomes = []
    for name, location, clause, expected in CASES:
        body = DUTY + " " + clause
        row = dict(title="Junior Backend Engineer", location=location, type_fit=True,
                   description_quality="source", job_url="https://example.org/jobs/1")
        row.update(shortlist_metadata(row, ["backend"], body))
        score = assess_match(row, dict(tech_fit=98, experience_fit=85, is_valid=True,
                                       suspicious=False, scam=False, role_evidence=DUTY,
                                       cv_evidence="Built Python and SQL services"), CV, body, "entry")
        if score["is_valid"]:
            actual = "confirmed"
        elif not score["review_lead"]:
            actual = "excluded"
        else:
            actual = "dashboard" if digest_leads(pd.DataFrame([{**row, **score}]), 55).empty else "regional"
        outcomes.append((name, expected, actual))
    return outcomes


if __name__ == "__main__":
    results = run()
    print(Counter(actual for _, _, actual in results))
    differences = [r for r in results if r[1] != r[2]]
    if differences:
        raise SystemExit(str(differences))
