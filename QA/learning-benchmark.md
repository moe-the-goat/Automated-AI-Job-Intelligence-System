# Search learning cost and activation

Local synthetic measurements on Windows, AMD64, Python 3.11.9 and pandas 2.3.0. No live job search, model request, production database or deployment. Results describe incremental learning work, excluding the original search and scoring.

## Worker

Run `python -X utf8 QA/benchmark_learning.py` from the worker root. The benchmark blocks socket connections and checks the model usage tracker. It times query attribution, observation, history decoding and validation, tie breaking, accounting and a simulated write. The PostgREST fixture decodes compact JSON in memory. No remote round-trip latency is included. Input frames and prior history are prepared before timing. Logging output is disabled.

| Candidates | Description chars | History runs | Median | p95 | Peak extra Python allocations | JSON sent / received |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 20 | 600 | 0 | 9.47 ms | 11.66 ms | 57,160 B | 1,854 / 2,071 B |
| 100 | 1,800 | 10 | 134.38 ms | 173.20 ms | 810,416 B | 8,494 / 93,391 B |
| 500 | 5,000 | 30 | 357.98 ms | 387.99 ms | 2,432,228 B | 8,494 / 262,771 B |
| 500 with 20 overlapping | ~1,800 | 30 | 620.53 ms | 670.21 ms | Unmeasured | Unmeasured |

Each row uses 30 timed repetitions and nearest-rank p95 after three warm-ups (two for sparse). The first three include a separate tracemalloc pass. This excludes native allocations and process baseline. The dense scenarios stop recording after 100 observations. The sparse case scans all candidates. Cold history gave zero swaps. The 10 and 30 run fixtures deliberately allow three swaps. Each qualifying trial used two reads and one write. Sizes exclude HTTP headers, query parameters, transport compression and retries.

Nine sequential synthetic owners with 100 candidates each and 30 prior runs took 1.281 seconds at the median across 10 batches. Combined JSON response bodies were 2,364,939 bytes per batch. No network attempts or model usage recorded. Neither this nor the database microbenchmark measures production concurrency or hosted service latency.

## Database

In the public app project run `node QA/check-learning.mjs --benchmark`. The in-memory PGlite fixture runs migration 0037 and exercises the actual write trigger. Nine owners each generated 30 qualifying runs with 100 hashed observations each. The table, indexes and TOAST storage grew by 1,613,824 bytes according to pg_total_relation_size. For 270 inserts the median was 0.65 ms and p95 was 1.31 ms. For 90 reads of 30 records each the median was 1.95 ms and p95 was 4.04 ms. These numbers depend on local hardware and synthetic data compressibility.

## Interpreting costs

The original pipeline still pays for ordinary scoring and embeddings. Learning runs locally, protects provider entry points, and makes ordering decisions only after scoring and deduplication. It can reorder equally scored, comparable confirmed matches by one place. It cannot change the AI candidate set, issue new prompts, or increase the evaluation budget. The worker logs aggregate execution time, attempted learning database reads and writes, compact JSON sizes, blocked accesses and tracked model calls and tokens. The normal usage tracker remains independent.

The first ten qualifying runs only collect evidence. A qualifying run requires usable overlap, a successful evaluation and persistence, and no unresolved evaluation or email failure. Run 11 may break ties if there is repeated source evidence. At most the latest 30 qualifying runs within the schedule window are read. Retention is time based, so more than 30 records can be stored. Weekly uses 90 days. Hourly debug, daily and every two days use 30 days. The normal two-run daily limit still applies. Missed or unqualified runs can delay readiness indefinitely. This benchmark does not measure job quality.
