# Cross-project search learning rehearsal

From the worker root run `python -X utf8 -m QA.analysis.rehearsal`. Install the worker test dependencies, psutil and the app's development dependencies first. The sibling public app checkout must be named `job-alerts-app` and contain migration 0037. Use Node 22. The simulation uses assertions and refuses optimized Python.

The script launches a temporary in-memory PGlite process over stdio. The fixture loads selected app migrations including signup, preferences, feedback, results, search settings and learning. It supplies the auth identity locally and uses only the preference, result and feedback sections of 0002, leaving out vector storage. The worker adapter translates a subset of PostgREST operations to SQL. Worker operations use the database owner and dashboard reads use the authenticated role with row-level security. Python socket connections are blocked. No provider, SMTP or hosted database credentials are needed.

## Acceptance checks

1. Advance the age of stored observations over 90 days. Generate two scheduled opportunities per day for hourly debug users subject to the daily cap, and one per interval for daily, two-day and weekly users. The fixture supplies a qualifying baseline on every turn. Real activation can take longer.
2. Run overlapping worker threads for due accounts. Check history length, career-specific queries, block lists, admission and trial outcomes. The first ten qualifying searches collect history. A trial is expected on the eleventh. Synthetic verdicts reward some owners and reject others. Switch one previously successful owner to failures for 30 cycles and back to success. Require cooldown and recovery.
3. Exercise worker orchestration separately after history accumulates. Use synthetic board listings, embeddings, verdicts and a captured mail transport. Persist actual result rows and check each account's dashboard visibility, recipient and job links. Inject failed persistence and failed email. Their expected warnings are part of the test.
4. Reject unfinished and stale work. Pause, resume and reset one account. Check ordinary results while paused and preserve the owner's manual note, feedback and another account's history.

## Reading the output

The nine rows show owner index, cycles, trials, evaluated trials and retained trials. The 90-day fixture produced 836 cycles and 593 evaluated trials. Owner zero's market reversal reduced trials from 170 to 143. The other eight accounts kept their original trial counts.

The timing measures the learning workload, including SQL and fixture setup per cycle. It excludes the subsequent delivery checks and all external provider latency. Seven batches have all nine owners due. Memory is reported for Python and Node separately. Peak working set is available on Windows. PGlite serializes database transactions. This does not test concurrent hosted locks, real scheduled dispatch, browser rendering, inbox delivery, live match quality or AI pricing.
