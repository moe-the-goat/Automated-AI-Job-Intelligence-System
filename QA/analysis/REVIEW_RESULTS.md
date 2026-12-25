# Job Alerts • 300-case model comparison

25 December 2026 · [Capacity and release plan](REVIEW_CAPACITY.md)

## Decision

Keep the existing Groq GPT-OSS 120B primary. Cloudflare GPT-OSS 120B was the strongest grouped configuration in this run. GPT-OSS 20B is the most promising lower-cost individual fallback to validate. Neither has earned automatic promotion. No live routing, account rotation, entitlements or deployment changed.

## Matched screens

The first pass sent the same shuffled twelve groups of 25 synthetic postings to each model. The inputs mixed 12 historical cases with 24 role profiles under 12 conditions each. There were 149 eligible and 151 ineligible controls. The compact task was a binary recommendation, including region, evidence and qualifications. Production reviews require individual scores and evidence. Never send multiple users' real data together.

| Model | First correct | First unresolved | Correct after retries | Missed eligible | False confirmations | Still unresolved |
|---|---:|---:|---:|---:|---:|---:|
| Cloudflare GPT-OSS 120B | 296 | 0 | 296 | 3 | 1 | 0 |
| Cloudflare GPT-OSS 20B | 216 | 75 | 290 | 8 | 2 | 0 |
| Groq GPT-OSS 120B | 282 | 0 | 282 | 17 | 1 | 0 |
| Cloudflare Llama 3.1 8B Instruct FP8 Fast | 106 | 175 | 238 | 27 | 18 | 17 |
| Cloudflare Granite 4.0 H Micro | 156 | 100 | 233 | 16 | 47 | 4 |

Only incomplete and invalid groups were resubmitted in groups of five and then, as needed, individually. A complete incorrect classification was never overwritten. The three first-pass GPT-OSS 20B failures each hit exactly 3,400 completion tokens. Smaller batches recovered all 75. Most Llama and Granite failures involved malformed or incomplete response mappings. Treat missing results as unresolved. Both 120B screens incorrectly confirmed the generic remote case. Cloudflare also missed a graduate alternative and two sponsorship cases. Groq missed many more visa opportunities in this compact format. This is a reason to require individual review of negatives. A provider win cannot be inferred from one run with different temperature and reasoning settings.

## Full-prompt checks

The original 12 cases were evaluated individually with the updated prompt. All three GPT-OSS configurations got 12/12 after local scoring. The three additional Cloudflare 120B misses also passed individual checks on all three configurations. The fourth error, generic remote, was already among the first 12. GPT-OSS 20B also passed 23 targeted local cases and seven additional cases selected from its grouped mistakes. Final observed totals were 15/15 for each 120B provider and 45/45 for 20B. The extras are selected diagnostics, not a random holdout. The first 12 contained only five positive cases. Do not equate these figures with 300 individual GPT-OSS reviews.

Granite received 300 individual full prompts. It marked every one valid. Local rules initially returned 126 positives and **151** negatives, or **277/300**. All 23 misses were local postings with project acceptance incorrectly cited as a gap. A narrow full-sentence exception recovered those 23 in an offline replay. 220 of 300 responses contained at least one nonempty excerpt absent verbatim from source. The synthetic controls also pass with a deliberately optimistic fixed answer. The replay reaching 300/300 therefore measures the local rules on known fixtures. It is no evidence of a perfect judge.

The revised prompt removes example values. Missing decisions, missing scores and blank copied examples take the existing error path. Real zero-score negative decisions remain valid. Scoring now checks graduate exceptions and optional headings even when the model includes the header in the quote. Mandatory clauses written after a heading and dotted technologies such as Next.js remain detectable. Conditional acceptance, required skills, independent experience minima and explicit negative verdicts remain protected by regression tests.

## Resource audit

The three runs made 550 calls, including 27 Groq requests with 43,022 reported total tokens. The 523 Cloudflare requests used an estimated 6,967.95 neurons. Account 1 made 177 calls (2,454.46 neurons), account 2 made 171 (2,211.65), and account 3 made 175 (2,301.84). Token-derived estimates are not a remaining balance. Testing was partitioned before execution. No provider switch on exhaustion. [Cloudflare rates](https://developers.cloudflare.com/workers-ai/platform/pricing/)

[First pass](https://github.com/moe-the-goat/Automated-AI-Job-Intelligence-System/actions/runs/51819572198) · [Five-job recovery](https://github.com/moe-the-goat/Automated-AI-Job-Intelligence-System/actions/runs/51826660560) · [Individual checks](https://github.com/moe-the-goat/Automated-AI-Job-Intelligence-System/actions/runs/51827073143)

The manual branch was deleted. Only aggregate measurements, classifications and synthetic quote offsets were retained for analysis. Scores were reconstructed with exact source substrings. An unlocatable excerpt is counted as unsupported and discarded. This conservative reconstruction can differ from a production parser tolerating whitespace or HTML differences. No raw model prose, private profiles or hidden reasoning was required. Compact first-pass requests used 0.3 temperature and low hidden reasoning on Groq and 0 on Workers. The model versions and behavior may change.

## Offline reproduction

From the worker root run `python -m QA.efficiency_cases` for the fixture checks. Generate blind inputs with `python -m QA.efficiency_benchmark .claude/large-inputs.json` in an existing ignored folder. Use `python -m QA.analysis.efficiency .claude/large.log .claude/large-inputs.json` for first-pass metrics with the current scorer. Save the log under a fresh basename to avoid overwriting any prior CSV. Input rows begin with ROW and contain account slot, model alias, mode, group or case index, input tokens, output tokens, latency in milliseconds and sanitized payload. The analyzer verifies prompt identity and order, rejects duplicate calls and keeps failures separate. The local pre-correction CSV is preserved separately. This workflow makes no inference calls.
