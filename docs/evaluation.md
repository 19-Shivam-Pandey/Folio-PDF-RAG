# Evaluation

## Structure-aware index and conversation memory

The offline check used the default 800-token parents and 200-token children with up to 30 tokens of overlap. Five sample PDFs yielded 26 children. The service passed 24 of 24 [development cases](../evaluation/labels.json), 10 of 10 [held-out cases](../evaluation/heldout.json) and 12 of 12 [query cases](../evaluation/query_modes.py) with the fictional brief. The sets overlap. These are small regression checks, and they do not measure conversational quality in production.

[Conversation tests](../tests/test_conversation_memory.py) use successive turns, separate browser keys and a reopened SQLite library. They verify that context changes retrieval only within the intended scope. [QA](QA.md) records the browser run.

## Historical release evaluation, December 22

**Keep 200/30 as the default.** It tied for fewest chunks and had the most accepted local Qwen selections on the development questions. The 128/20 profile had the fastest mean development retrieval in this run and merits a comparison on larger libraries. No profile showed a supported-answer advantage here.

The original 110-word release, the immediately preceding hybrid release and the current application are different comparisons. For this release, we ran the same five fictional PDFs, MiniLM, BM25, reciprocal rank fusion, local MS MARCO reranker and verified Qwen selector with four splitters. Each query started in its own session. The cosine cutoff was 0.28 and each independent clause retrieved up to four passages. For scoring we interleaved clauses by rank, deduplicated chunk IDs and used the first four results. A multi-part answer may draw from the full union. Retrieval time ends at the final retrieval call. Total time covers the service call through answer selection. HTTP overhead is excluded.

## Results by profile

[Development records](../evaluation/development.json) contain 24 questions per profile. All four scored 18/18 supported answers, 6/6 correct abstentions, 0 false answers, 21/21 accurate references, 18/18 complete citation sets and 1.00 for both recall and MRR at four. The preceding hybrid release had the same development accuracy. Overlapping chunks inflated precision at 240/40 because repeated evidence can count twice. The original pre-hybrid pipeline answered 13/18 supported questions correctly.

| Splitter | Chunks | P@4 | Qwen / fallback out of 18 | Mean retrieval ms | Mean total ms |
|---|---:|---:|---:|---:|---:|
| 110 words | 18 | 29.2% | 2 / 16 | 263 | 2379 |
| 128/20 | 22 | 29.2% | 2 / 16 | 212 | 1444 |
| 200/30 | 14 | 29.2% | 3 / 15 | 429 | 1918 |
| 240/40 | 14 | 31.9% | 2 / 16 | 499 | 2206 |

## Separate question set

[Ten new questions](../evaluation/heldout.json) used existing fact labels assigned before running the comparisons. The documents were familiar. This was an internal regression exercise. The initial errors were inspected during development, so a future blind test still needs fresh questions and independent human review.

| Across each profile | [Before](../evaluation/heldout-before.json) | [After](../evaluation/heldout-after.json) |
|---|---:|---:|
| Supported correct and fully cited | 5/6 | 5/6 |
| Citation accuracy | 6/7 | 6/6 |
| Unknown accuracy | 3/4 | 4/4 |
| False answers | 1 | 0 |
| Overall correct | 8/10 | 9/10 |
| Qwen / extraction fallback / unknown | 0 / 6 / 4 | 0 / 5 / 5 |

The revised price check rejected a scanning fee offered as a carton price. The badge pickup location was retrieved yet the selector still abstained on its paraphrase. Recall and MRR at four stayed at 1.00. Precision was 29.2% for the first three profiles and 33.3% at 240/40. A [repeat](../evaluation/heldout-repeat.json) produced identical rankings, modes and answer text for all 40 cases. The repeat resulted from a runner state leak when switching labels within one Python process. Fixed the runner to use a local variable and verified all 96 development cases separately. A later tokenizer word guard left all 34 normalized questions unchanged.

| Mean search ms | Before | After | Repeat | Mean total ms after / repeat |
|---|---:|---:|---:|---:|
| 110 words | 217 | 1405 | 341 | 10987 / 1418 |
| 128/20 | 186 | 1238 | 237 | 5751 / 1220 |
| 200/30 | 280 | 1465 | 380 | 5935 / 1467 |
| 240/40 | 303 | 446 | 428 | 1609 / 1437 |

The baseline did not record total time. Execution order, cold Qwen loading and workstation load confound these single runs. Models for embedding and reranking were primed. Qwen loaded on first use. These figures do not establish a general latency improvement. Use the same command in the README with `--heldout` and a fresh output name to repeat the second set.

## Prior release record

# Offline comparison

## Decision

Start at **200 content tokens with up to 30 shared tokens**. This option and 240/40 used the fewest chunks (14). At 200/30 the median retrieval time was lower and each retrieved fact counted just once per question. If retrieval time matters more than storage, 128/20 had the lowest median among the revised variants on this run. The data do not establish an accuracy winner among the splitters.

## Measured results

All five runs used Python 3.11 on the same Windows machine, five fictional PDFs (10 physical pages), cached MiniLM embeddings, the local Qwen GGUF and independent SQLite databases. The original service used its dense search and strict evidence selection. The other four runs held hybrid retrieval, the local MS MARCO reranker, the evidence rules, local provider and question order constant. The 110-word row uses the frozen original splitter so the answer improvement can be separated from chunking changes.

| Pipeline | Chunks | Precision@4 | Recall@4 | MRR@4 | Correct answers | Correct citations | Unknowns | Retrieval median / mean (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Original, 110/20 words | 18 | 29.2% | 100% | 1.00 | 13/18 | 15/15 | 6/6 | 12.7 / 16.4 |
| Hybrid, 110/20 words | 18 | 29.2% | 100% | 1.00 | 18/18 | 21/21 | 6/6 | 164.9 / 198.5 |
| Hybrid, 128/20 tokens | 22 | 29.2% | 100% | 1.00 | 18/18 | 21/21 | 6/6 | 158.9 / 174.8 |
| Hybrid, 200/30 tokens | 14 | 29.2% | 100% | 1.00 | 18/18 | 21/21 | 6/6 | 200.7 / 251.9 |
| Hybrid, 240/40 tokens | 14 | 31.9% | 100% | 1.00 | 18/18 | 21/21 | 6/6 | 237.0 / 267.1 |

The original pipeline retrieved every labeled fact but missed two lodging paraphrases, the loan and filing paraphrases and the compound paraphrase. All revised versions improved answer selection. The higher precision at 240 came from two overlapping copies of the permit deadline and carton weight facts. It did not increase the number of questions answered.

The 200/30 run accepted 3 Qwen selections and returned 15 verified extractive fallbacks. Qwen attempted to select evidence for supported questions. No generative output was accepted as an uncited factual statement. The other hybrid runs accepted 2 model selections each. The original version did not expose per-answer modes. These results cover the whole service, including its fallback.

## Labeling and scoring

The [labels](../evaluation/labels.json) were written from the policy text before comparing outputs. They identify an expected passage by filename, physical page and complete normalized sentence, independently of generated chunk IDs. They separately specify the answer fact. The labels were authored for this project and have no independent human review. The collection contains 15 single-fact questions, three multi-document questions and six unknowns. The four longer pages each require at least two token windows at every tested size.

- Precision@4 counts chunks containing at least one complete labeled sentence on its labeled page, divided by four. A single relevant passage normally gives 25%. A duplicate hit can raise this metric.
- Recall@4 counts distinct expected facts found in the first four divided by all facts required for that question. MRR@4 uses the reciprocal position of the first matching chunk, or zero. Retrieval and answer rates average across the 18 supported questions.
- Correct answers contain all required fact strings and exactly one line per expected fact. This is a narrow automated check. The citation check separately requires the ID, filename and page to match a retrieved passage, the passage to contain the labeled sentence and the answer line to contain the expected fact with its citation. The denominator is all returned source records. Empty answers earn no citation credit toward full support.
- Unknown accuracy requires the standard abstention and an empty source list for each of the six unsupported questions.
- Latency is a single wall-clock observation per question, aggregated across all 24 after loading the models. It includes question preparation, query embedding, search, fusion and passage reranking as applicable. It excludes the subsequent sentence selection, Qwen generation and HTTP transport. The timing wrapper calls the real retrieval function unchanged. Normal desktop load can affect timing.

## Limits and reproduction

An early trial returned a scanning charge when asked for a discount. We tightened the missing-qualifier check and reran all four variants. This suite is a development set. Its perfect final scores do not estimate accuracy on unseen PDFs. Ambiguous wording, conflicts, poorly extracted tables, unusual units and prompt injection remain risks. A useful next test is a separate, independently reviewed set with hard negatives and contradictory policies.

See [the baseline records](../evaluation/before.json), [all revised runs](../evaluation/results.json), [evaluation code](../evaluation/run.py) and [run instructions](../README.md). The pre-change baseline was measured using an isolated copy of the previous service and the same scoring code with timing around its original search call. The shipped runner reproduces the four controlled variants. It does not ship a second legacy application.

## Local query planner comparison

The [runner](../evaluation/query_modes.py) used the same five sample PDFs and one fictional UTF-8 brief across three sequential runs. The brief includes two adjacent requirement lists and an explicit acronym definition. The 12 cases and expected sources were fixed before measurement. Each mode used 200/30, the same index, refusal checks and warmed local Qwen, MiniLM and cross-encoder. Each call started a new chat. Times cover service requests, excluding model startup and browser transport. See [per-question results](../evaluation/query-results.json).

| Mode | Correct | Supported | Unsupported | Planner calls | Total planner time | Mean request | Median request |
|---|---:|---:|---:|---:|---:|---:|---:|
| Off | 11/12 | 8/9 | 3/3 | 0 | 0 s | 820 ms | 788 ms |
| Weak only | 12/12 | 9/9 | 3/3 | 4 | 5.31 s | 1370 ms | 1468 ms |
| Always | 12/12 | 9/9 | 3/3 | 12 | 16.03 s | 2254 ms | 2226 ms |

Weak mode avoided eight calls and averaged 39% lower latency than always-on in this run. Both planning modes returned two verified Qwen selections, five verified extractive fallbacks, two direct section answers and three abstentions. The off path had one verified Qwen selection and an additional abstention. Correctness requires matching expected text, document and page, cited chunk support and no false citation for an unknown. This narrow test cannot establish broad accuracy.

**What helped.** The extra correct answer involved a unique long form printed for BCP. Qwen suggested the expansion. Python independently confirmed it from the scoped text. The deterministic glossary check could plausibly provide that gain on its own. This experiment does not isolate a unique model benefit. The typo in "tell me all functional reuqrements" already worked with deterministic heading matching. Always-on planning returned "List all functional requirements" but added about 851 ms of planner time. Ten always-on requests produced no new accepted search variant. The small model often repeats the query.

**Failure and correction.** Initially every attempted plan in the fixed comparison failed strict JSON field validation. The small model supplied the wrong keys or types and the ordinary path remained available. After changing to short question lines, Python constructed the structured plan and rejected malformed or constraint-changing proposals. The reported numbers come from the complete rerun. No fallback due to malformed model output occurred in that rerun. This is a small development benchmark with substantial timing variation. The local default is weak mode. Use off when latency on unsupported questions matters more.
