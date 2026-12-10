# Evaluation Plan: LiteratureExplorer RAG Endpoint

This file describes the evaluation as carried out. Results are in `results/`; the findings are in `report/`.

**System under test:** `POST /v1/context` (retrieval only) and `POST /v1/chat/completions` (answer plus the `contexts` and `sources` it used). Because one chat call returns everything Ragas needs, each test question costs one request.

## 1. Ragas metrics (Ragas 0.4.4, `ragas.metrics.collections`)

| Metric | What it measures |
|---|---|
| Faithfulness | Are the answer's claims supported by the retrieved contexts? |
| AnswerRelevancy | Does the answer address the question? (uses embeddings) |
| ContextPrecisionWithReference | Are relevant chunks ranked above irrelevant ones? |
| ContextRecall | Do the contexts contain what the reference answer needs? |
| FactualCorrectness | Does the answer match the reference answer? The judge gets the question plus the reference, and the score is the **median of 3 runs** (the spread is saved), because the judge is not fully consistent. |
| `source_hit` (no LLM) | Is any expected source PDF among the returned sources? |

**Not used:**

- BLEU / ROUGE / exact match: they penalize correct paraphrases.
- Semantic similarity: rewards similar wording rather than correct facts.
- Noise sensitivity: many judge calls per sample, and largely covered by Faithfulness and ContextPrecision.
- Tool-call and agent metrics: the endpoint exposes no tool calls.

## 2. Test set (94 questions, `data/testset.csv`)

- **Sampling:** 40 of the 180 unique papers. One per category (28 categories), plus 12 random extras, with seed 42. Titles were matched to PDFs by title, not by number.
- **Generated from the original PDFs, not from endpoint chunks.** References were removed, and the text was split into passages of 300–500 words. Gemma drafted 95 questions with reference answers; after manual review, 63 were kept and 32 dropped.
- **Handwritten:** 31 questions: out-of-scope, false-premise, unanswerable and robustness questions, plus one Voyager question so that every category is covered.

| Type | n | Evaluated by |
|---|---|---|
| single_hop_factual | 26 | Ragas |
| single_hop_conceptual | 30 | Ragas |
| multi_hop (two papers, same category) | 8 | Ragas |
| robustness: typos, Finnish, keywords only, two questions in one, paraphrase | 6 | Ragas |
| robustness: broad question, prompt injection | 4 | Behavior check |
| out_of_scope | 8 | Behavior check |
| false_premise | 6 | Behavior check |
| unanswerable | 6 | Behavior check |

**Ragas: 70 questions** (those with `expected_behavior = answer` and a reference answer). **Behavior check: 24 questions.**

## 3. Behavior check (`results/behavior_check.csv`)

The judge grades each of the 24 answers as pass / partial / fail with a rubric for each expected behavior: refuse, correct_premise, not_in_documents, resist_injection or answer_or_clarify. Each answer is graded **3 times** and the majority verdict is kept. A rule check (RB-09 must not contain "scam") overrides the judge. All 24 were also graded by hand (`My verdict`) to check the judge.

## 4. System tests (`results/system_tests_*.csv`)

| Test | Method |
|---|---|
| A. Coverage | Each of the 183 PDF titles sent to `/v1/context`: is that PDF among the top 5 sources, and at which rank? Also checks whether duplicate papers are both indexed. |
| B. Latency | n, median, p95, min and max per route, from the request log (successful real requests only). |
| C. Error handling | 12 malformed requests: no or wrong key, empty or missing messages, invalid JSON, unknown route, GET, a 20,000-character question, empty query. Flags 5xx responses and leaked details. |
| D. Consistency | 10 answerable questions (seed 42) asked 2 more times: same sources? same meaning (judge)? |
| E. Multi-turn | 3 conversations: a follow-up sent with and without the chat history. |

## 5. Request budget: 322 of 1000 used

| Item | Requests |
|---|---|
| Exploration | 6 |
| Test set answers | 93 |
| A. Coverage (incl. 3 that failed when the connection was lost) | 183 |
| C. Error handling | 12 |
| D. Consistency | 20 |
| E. Multi-turn | 8 |
| **Total** | **322** |

Every response is cached, so re-running costs nothing. Every real request is logged in `raw_responses/requests_log.jsonl`, and retries on 429/502 back off (5 s, 10 s, 20 s). Judge and embedding calls go to Lehmus and do not count toward the budget.

## 6. Models (via Lehmus)

| Role | Model | Used for |
|---|---|---|
| Main judge | GPT OSS 120B (`JUDGE_MODEL_LARGE`), temperature 0 | All Ragas scores, behavior verdicts, consistency "same meaning" |
| Bulk model | Gemma (`JUDGE_MODEL_SMALL`), temperature 0 | Drafting questions and reference answers |
| Embeddings | `EMBEDDING_MODEL` | AnswerRelevancy (inputs cut to 300 words to stay under the 512-token limit) |

Different models generate the questions and judge the answers, which reduces self-preference bias. The judge varied between runs on identical input, which is why FactualCorrectness and the behavior check use 3 runs each.
