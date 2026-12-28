# Seven-day source comparison

Run from the worker root with `python -m QA.analysis.compare_sources .claude/week.json`.
The command reads one local JSON file and prints aggregate counts. It never
fetches postings, dispatches searches, queries the database, or calls models.
Keep inputs in the ignored `.claude/` directory. Never commit real snapshots.

## Inputs

Use the same local calendar dates with the same observation window
and primary budget in both arms. Each profile is represented by its position
in the array. Use short technology terms and synthetic experience settings.
Never supply CVs, user identifiers, signed links, or private feedback.

```json
{
  "start": "2026-01-01",
  "budget": 10,
  "profiles": [{
    "skills": "Python SQL",
    "level": "entry",
    "paths": ["backend"],
    "days": [{
      "day": "2026-01-01",
      "rows": [{
        "source": "ats_ashby", "job_url": "https://example.org/jobs/1",
        "title": "Junior Backend Engineer", "company": "Example",
        "location": "Nablus", "description": "Develop Python applications.",
        "hiring_route": "local", "path_matches": ["backend"],
        "_complete_source": true, "type_fit": true, "path_fit": true,
        "has_location_evidence": true, "still_hiring": false,
        "family": "role-1", "fresh": true, "eligible": true, "seen": false,
        "apply_worthy": true, "confirmed": null
      }]
    }]
  }]
}
```

For each permitted observation, call
`freeze(row, family=..., fresh=..., seen=..., eligible=..., apply_worthy=..., confirmed=...)`
from this module with a prepared worker record. Only pass descriptions and
URLs permitted for local retention. Check the result before saving. Keep
separate copies from each independently observed channel before deduplication.
Use the original discovery source, even for a verified employer redirect.
Supply `verified_posting_url` only for an exact requisition. Preserve the
same input ranking order for both arms. Include rejected rows in the input.

- `family` is a stable, manually verified role identifier across sources,
  dates and location variants. Use the same identifier only for equivalent
  roles. Individual posting URLs remain independent for selection.
- `fresh` records publication within the original time window. Use null for
  unknown dates. Set `still_hiring` and `listed_date` as in worker retrieval.
- `eligible` records whether the job passed the frozen preflight and
  relevance gates, independent of shortlist capacity. Mark `seen` from the
  same initial history on both sides for each date.
- `apply_worthy` is a human decision for that profile, independent of
  ranking. Include positives among rejected and missed jobs. `confirmed`
  is the frozen worker verdict. Use null for missing labels or verdicts.

The optional `span` covers 1–366 days and defaults to seven. For multiple
searches on one day, give each a different integer `sequence` starting at zero.
Set `budget` to 35, `wildcards` to 5 and `secondary` to 25 to compare the
full queues. Include boolean `_no_known_gap` and `_early` from the original
prepared rows for ordering. Per run, `protected_retries` consumes secondary
slots first. This models a fixed retry count and does not simulate outages.
Set `chronological` to true to suppress scored posting keys independently
in each arm. Seed this mode with history preceding the comparison period.
Keep unscored outcomes null. The optional `omit_one_at_a_time` list contains
source names. The `without_source` array follows that order, removing one
source before deduplication each time. Do not sum overlapping contributions.

## Interpretation

Both arms use worker rotation, hybrid ranking and primary shortlist coverage,
with zero wildcard and secondary slots by default. One arm removes LinkedIn observations
before deduplication. A separate direct observation survives. Each arm keeps
independent turn history and uses an identical per-search selection budget.
Missing days are reported separately. Never treat a missing snapshot as an
empty search or reuse one day's results as evidence for later dates.

Fresh positives count distinct human-labeled families. Misses include known
unseen positives even if the job was rejected before ranking. Independent
misses restrict that denominator to eligible full non-LinkedIn observations.
Already-seen and description counts are per observation. Repeated families
were selected on a previous day. Unselected eligible rows and selected rows
without verdicts are separate counts. False confirmations require both
a positive frozen verdict and a negative human label. Check missing labels
and verdicts before interpreting any zero. Replay duration and cost exclude
live collection and hosted inference. Real usage and latency require separate
observations. The report alone cannot establish readiness for a merge.
