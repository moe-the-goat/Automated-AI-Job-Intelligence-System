# Search learning cost and activation

Local synthetic measurements on Windows, AMD64, Python 3.11.9 and pandas 2.3.0. No live job search, model request, production database or deployment. Results describe incremental learning work, excluding the original search and scoring.

## Adaptive discovery

Run `python -X utf8 QA/benchmark_discovery.py` in the worker repository. Socket connections are blocked. The benchmark covers query attribution, scoring-independent title extraction, history validation, feedback and block reads, trial planning, a fake board, the real deterministic screening pipeline and a simulated history insert. There are 100 baseline candidates, 30 history records with 100 hits and 200 title observations each, one automatic query, five synthetic returns and three admitted postings. After three warm-ups, 30 trials took 239.34 ms at the median and 528.20 ms at p95 while the worker suite also ran. An additional pass peaked at 6,453,651 bytes of tracked Python allocations. Eight simulated database requests transferred 24,525 bytes of compact write payloads and 756,224 bytes of response bodies per trial. These timings exclude remote latency and normal AI review. The benchmark simulates verdicts. No live calls were made.

The extra board query has a cost in network traffic and worker time. One board query can involve several HTTP requests, including LinkedIn descriptions. Only automatic Indeed and LinkedIn searches are eligible as templates. After ten qualifying runs, the worker can test one public occupational phrase when a template has at least three nonempty observations with fewer than 10% exclusive eligible results. A phrase needs at least three distinct observed vacancies across at least two employers. Application and bookmark reactions increase priority. When the template has a recognized career path, a trial phrase must share a recognized path. Negative relevance feedback reduces the priority of a phrase. A wrong-location report excludes the vacancy without penalizing the role. A company block excludes the employer. Missing reactions are neutral.

The trial leaves saved searches intact. It joins the ordinary candidate pool before filtering and ranking. The worker tracks admissions, selections, verdicts, approvals and inclusion in the digest by posting identity. Two productive trials out of three with sufficient approvals can keep a title in rotation. Two consecutive measured misses pause the title in the same market for ten qualifying runs. Unavailable boards and missing verdicts do not count as rejections. Disabling learning stops future trials. A reset clears automatic history while preserving feedback and delivered results.

## Integrated review cost

Run `python -m QA.analysis.discovery_usage` from the worker root. It exercises the normal prompt builder and email renderer with mocked providers, an in-memory database, and a fake board. One learned job has a substantially longer description than each of the short baseline postings.

| Original jobs | Verdict requests off / on | Prompt bytes off / on | Embedding inputs off / on |
| ---: | ---: | ---: | ---: |
| 7 | 7 / 8 | 23,331 / 28,958 | 7 / 8 |
| 35 | 35 / 36 | 116,680 / 122,307 | 35 / 36 |
| 60 | 60 / 60 | 200,030 / 202,323 | 60 / 61 |
| 65 | 60 / 60 | 200,030 / 202,323 | 65 / 66 |

Prompt bytes are a size comparison only. They exclude output tokens, embedding requests, caching, throttles and retries. They cannot establish billable token use. With fewer than 20 ordinary candidates passing initial checks, at most one learned posting reaches embedding. With 20–29 the cap is two, then three. No verdict slot is reserved. A user with 30 ranked slots keeps five wildcard slots and the shared 25-slot secondary budget, including primary retries. A full queue can change which jobs are reviewed. A thin queue may use previously idle slots. The per-user ranked count remains configurable through the existing ai_eval_top_n setting.

The offline model in `python -m QA.analysis.review_capacity` and [the review capacity plan](analysis/REVIEW_CAPACITY.md) do not establish spare capacity for every user. No allowance was increased. Before expanding allocations, verify measured peak input and output tokens, successful and failed calls, retry load, other workloads and reset windows per independent provider quota across all users and shards.

## Earlier worker baseline before discovery trials

Run `python -X utf8 QA/benchmark_learning.py` from the worker root. The benchmark blocks socket connections and checks the model usage tracker. It times query attribution, observation, history decoding and validation, tie breaking, accounting and a simulated write. The PostgREST fixture decodes compact JSON in memory. No remote round-trip latency is included. Input frames and prior history are prepared before timing. Logging output is disabled.

| Candidates | Description chars | History runs | Median | p95 | Peak extra Python allocations | JSON sent / received |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 20 | 600 | 0 | 9.47 ms | 11.66 ms | 57,160 B | 1,854 / 2,071 B |
| 100 | 1,800 | 10 | 134.38 ms | 173.20 ms | 810,416 B | 8,494 / 93,391 B |
| 500 | 5,000 | 30 | 357.98 ms | 387.99 ms | 2,432,228 B | 8,494 / 262,771 B |
| 500 with 20 overlapping | ~1,800 | 30 | 620.53 ms | 670.21 ms | Unmeasured | Unmeasured |

Each row uses 30 timed repetitions and nearest-rank p95 after three warm-ups (two for sparse). The first three include a separate tracemalloc pass. This excludes native allocations and process baseline. The dense scenarios stop recording after 100 observations. The sparse case scans all candidates. Cold history gave zero swaps. The 10 and 30 run fixtures deliberately allow three swaps. Each qualifying trial used two reads and one write. Sizes exclude HTTP headers, query parameters, transport compression and retries.

Nine sequential synthetic owners with 100 candidates each and 30 prior runs took 1.281 seconds at the median across 10 batches. Combined JSON response bodies were 2,364,939 bytes per batch. No network attempts or model usage recorded. Neither this nor the database microbenchmark measures production concurrency or hosted service latency.

## Earlier database baseline with hashes only

In the public app project run `node QA/check-learning.mjs --benchmark`. The in-memory PGlite fixture runs migration 0037 and exercises the actual write trigger. Nine owners each generated 30 qualifying runs with 100 hashed observations each. The table, indexes and TOAST storage grew by 1,613,824 bytes according to pg_total_relation_size. For 270 inserts the median was 0.65 ms and p95 was 1.31 ms. For 90 reads of 30 records each the median was 1.95 ms and p95 was 4.04 ms. These numbers depend on local hardware and synthetic data compressibility.

## Interpreting costs

Discovery planning uses no AI. Admitted jobs use normal embeddings, feedback retrieval and AI evaluation. The worker records those calls in the existing model usage tracker. Discovery logs cover local planning and optional database operations only.

The first ten qualifying runs only collect evidence. A qualifying run requires usable overlap, a successful evaluation and persistence, and no unresolved evaluation or email failure. Run 11 may break ties if there is repeated source evidence. The worker reads up to 30 qualifying runs within the schedule window. For warmed-up discovery it also reads trial metadata from the latest 30 runs, including runs without qualifying baseline results. This extra read added 4,222 response bytes in the fixture with no previous trials. Older trial outcomes outside those 30 records are unavailable for rollback. Retention is time based, so more than 30 records can be stored. Weekly uses 90 days. Hourly debug, daily and every two days use 30 days. The normal two-run daily limit still applies. Missed or unqualified runs can delay readiness indefinitely. This benchmark does not measure job quality.
