# Shared employer inventory

The scheduled collector runs once after the due check and QA, before parallel shards. The collector reads the public Greenhouse, Lever and Ashby boards registered in `pipeline/core_search.py`. Each shard reads the current GitHub run ID and attempt only. A preview bypasses collection and uses direct feeds in memory. Manual CLI runs outside Actions retain the direct path.

| Layer | Data | Lifetime |
|---|---|---|
| employer_boards | Latest permitted public board snapshot, digest, status, retry time, last success | One snapshot per board. Stale cached bodies clear after seven days on subsequent collection. |
| employer_openings | Employer and canonical URL, first reported publication, first and last observation, description hash and evidence | 90 days since observation, pruned during collection |
| Local employer handoff | Existing shared local file. Selected deterministic local sources also record metadata without bodies. | One-day artifact. Local discovery feeds and messages stay out of inventory. |
| open_role_turns | Private per-run posting fingerprints and which received verdicts | 30-day query window. Pruned during inserts or on parent deletion. |
| Existing caches | Careers extraction, ATS detection and job embeddings | Existing expiry rules. Never use an embedding or private seen history to establish availability. |

## Verification and rollout

1. Run `python QA/run_all.py` in the worker and `npm run qa` in the app. The app gate includes isolated SQL tests. To run only those, use `node QA/run_all.mjs inventory`. These use PGlite with minimal parent tables and do not exercise hosted REST limits or service credentials.
2. Before rollout, verify the service-only grants, permitted reuse for each feed, available database storage and transfer budget. Apply app migrations 0032 through 0034 in order to an authorized test environment. Migration 0034 widens both rotation constraints and preserves existing ten-item turns. Run the paired [source comparison](README.md) on permitted snapshots and inspect selected, rejected and missed examples at equal review time. Synthetic data alone cannot establish a coverage gain.
3. For an approved deployment, migrate before enabling the workflow. Confirm one refresh per due collection, independent shards, private histories, and source counts. Compare confirmed roles, description coverage, failures, age and payload size. A throttle must not mark a job closed. An empty result must not be treated as a verified closure either.
4. Roll back by restoring the previous worker and workflow together. The additional tables are additive. Leave historical data intact pending an explicit retention decision.

## Maintenance

- Verify employer ownership and hiring routes on actual requisitions before registering a board. Board keys must be unique. Keep parser fixtures for each supported layout. Update `VERSION` in `pipeline/employer_inventory.py` when changing normalized fields or admission rules. Unchanged response bytes with matching versions skip parsing. A failed refresh preserves history but has no eligible results. A missing snapshot falls back to direct reads.
- Approval to share one public listing does not extend to user scores, CVs, feedback, searches, notification addresses or consent. Add fields deliberately through the public allowlist. Use one user and one successful run when advancing a private turn.
- The older-role window admits up to ten eligible jobs and expands to twenty for jobs awaiting a first verdict when primary capacity permits. Every current listing stays in the pool. Complete on-path current jobs with matching employment type and local jobs awaiting checks count against expansion. These are admissions into ranking. Scoring and delivery follow their own limits. Unknown publication dates stay unknown.
- Overlapping searches can read the same turn history before either finishes. If a database still on 0033 rejects the larger array, only the first ten admissions and their scores can be recorded. The worker logs this condition. Apply migration 0034 before enabling the larger window.
- Public board retry times survive collection runs. Discovery cooldowns are per shard when the upstream library surfaces HTTP status. Detail probes share a deadline and redistribute unused host turns. Monitor suppressed errors and long resets separately.

## Repeatable coverage checks

Run `python -m QA.analysis.local_coverage` for the workbook gaps and `python -m QA.analysis.international_coverage` for registered board tokens. Both default to offline inspection. A hosted profile, a hiring destination and a domain search have different levels of evidence. Check actual listings separately.

For a public sample, run `python -m QA.analysis.international_coverage --check-boards parallel inferact`. Use exact registered tokens, quoting names with spaces. Omitting tokens checks all boards. Each sample uses the inventory reader with no database connection, private profiles, model calls or delivery. It makes requests immediately, so respect any outstanding provider retry times before sampling. Compare fresh (72 hours), older and unknown dates separately. Location evidence uses the default Palestine check. It does not assess experience or confirm a match. A failed or blocked request gives no information about whether jobs have closed.
