"""Score the collected endpoint answers with Ragas (v0.4 "collections" metrics).

Run from the project folder (with the venv activated):
    python src/run_ragas.py --limit 5     # first 5 eligible questions only
    python src/run_ragas.py               # all eligible questions

Finished (question, metric) scores are cached in results/cache_ragas/, so a
re-run only evaluates what is missing or failed last time.
"""

import os

# Turn off Ragas' usage analytics (otherwise it sends telemetry to Ragas' servers).
# Must be set before ragas is imported.
os.environ["RAGAS_DO_NOT_TRACK"] = "true"

import argparse
import asyncio
import hashlib
import json
import math
import re
import statistics
import warnings
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from openai import AsyncOpenAI
from ragas.embeddings import OpenAIEmbeddings
from ragas.llms import llm_factory
from ragas.metrics.collections import (AnswerRelevancy, ContextPrecisionWithReference,
                                       ContextRecall, FactualCorrectness, Faithfulness)

warnings.filterwarnings("ignore", category=DeprecationWarning)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TESTSET_CSV = PROJECT_ROOT / "data" / "testset.csv"
RESPONSES_JSONL = PROJECT_ROOT / "raw_responses" / "testset_responses.jsonl"
RESULTS_CSV = PROJECT_ROOT / "results" / "ragas_scores.csv"
CACHE_DIR = PROJECT_ROOT / "results" / "cache_ragas"

MAX_WORKERS = 4           # at most 4 metric evaluations at the same time
TIMEOUT_SECONDS = 600     # per metric evaluation (one may make several LLM calls)
EMBEDDING_MAX_WORDS = 300  # ~400 tokens: safely under the 512-token embedding limit

load_dotenv(PROJECT_ROOT / ".env")
JUDGE_MODEL = os.getenv("JUDGE_MODEL_LARGE")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL")

METRIC_NAMES = ["faithfulness", "answer_relevancy", "context_precision",
                "context_recall", "factual_correctness"]

# Version tag per metric, part of the cache key. Change a metric's tag whenever
# its settings or inputs change, so old cached scores are never reused.
METRIC_VERSIONS = {
    "faithfulness": "v1",
    "answer_relevancy": "v1",
    "context_precision": "v1",
    "context_recall": "v1",
    # v2: judge gets question + reference; median of 3 tries
    "factual_correctness": "v2-question-ref-median3",
}

# The judge gives different verdicts for identical input, and FactualCorrectness
# answers have only 1-3 claims, so one flipped verdict swings the score a lot.
# Score it several times and keep the median (and the spread, to report noise).
FACTUAL_TRIES = 3


class TruncatingEmbeddings(OpenAIEmbeddings):
    """The Lehmus embedding model accepts at most 512 tokens, so cut long texts.

    Without the model's own tokenizer we count words: 300 words is about 400
    tokens for English text, leaving a safety margin.
    """

    @staticmethod
    def _truncate(text):
        words = text.split()
        return " ".join(words[:EMBEDDING_MAX_WORDS])

    def embed_text(self, text, **kwargs):
        return super().embed_text(self._truncate(text), **kwargs)

    async def aembed_text(self, text, **kwargs):
        return await super().aembed_text(self._truncate(text), **kwargs)

    def embed_texts(self, texts, **kwargs):
        return super().embed_texts([self._truncate(t) for t in texts], **kwargs)

    async def aembed_texts(self, texts, **kwargs):
        return await super().aembed_texts([self._truncate(t) for t in texts], **kwargs)


def build_metrics():
    client = AsyncOpenAI(base_url=os.getenv("LEHMUS_BASE_URL"),
                         api_key=os.getenv("LEHMUS_API_KEY"),
                         timeout=300, max_retries=3)
    # max_tokens is raised from Ragas' default (1024): GPT OSS is a reasoning
    # model and long inputs could otherwise cut its JSON reply short.
    llm = llm_factory(JUDGE_MODEL, provider="openai", client=client,
                      temperature=0, max_tokens=8192)
    embeddings = TruncatingEmbeddings(client=client, model=EMBEDDING_MODEL)

    # Each metric: the Ragas object, and {ascore argument: sample field} it needs
    same = lambda *names: {n: n for n in names}
    return {
        "faithfulness": (Faithfulness(llm=llm),
                         same("user_input", "response", "retrieved_contexts")),
        "answer_relevancy": (AnswerRelevancy(llm=llm, embeddings=embeddings),
                             same("user_input", "response")),
        "context_precision": (ContextPrecisionWithReference(llm=llm),
                              same("user_input", "reference", "retrieved_contexts")),
        "context_recall": (ContextRecall(llm=llm),
                           same("user_input", "retrieved_contexts", "reference")),
        # The reference includes the question: our short references often don't
        # name the subject ("Bilevel Autoresearch"), and without it the judge
        # rejects correct claims that mention it.
        "factual_correctness": (FactualCorrectness(llm=llm),
                                {"response": "response",
                                 "reference": "reference_with_question"}),
    }


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def normalize(name):
    """Compare file names loosely ("work: Human" vs "work_ Human", case, spaces)."""
    return re.sub(r"[^a-z0-9]", "", name.lower())


def source_hit(expected, returned):
    """1 if any expected source document is among the returned sources, else 0."""
    expected_set = {normalize(d) for d in expected.split("|") if d.strip()}
    returned_set = {normalize(s) for s in returned}
    return int(bool(expected_set & returned_set))


def load_samples():
    testset = pd.read_csv(TESTSET_CSV, dtype=str, keep_default_na=False)
    responses = {}
    with open(RESPONSES_JSONL, encoding="utf-8") as f:
        for line in f:
            record = json.loads(line)
            responses[record["id"]] = record

    eligible = testset[(testset["expected_behavior"] == "answer")
                       & (testset["reference_answer"].str.strip() != "")]
    samples, skipped = [], []
    for _, row in eligible.iterrows():
        resp = responses.get(row["id"])
        if resp is None or resp.get("error") or not resp.get("answer"):
            skipped.append(row["id"])
            continue
        samples.append({
            "id": row["id"],
            "question_type": row["question_type"],
            "user_input": row["question"],
            "response": resp["answer"],
            "retrieved_contexts": [c["text"] for c in resp.get("contexts", [])],
            "reference": row["reference_answer"],
            "reference_with_question": (f"Question: {row['question']}\n"
                                        f"Answer: {row['reference_answer']}"),
            "source_hit": source_hit(row["source_documents"], resp.get("sources", [])),
        })
    return samples, skipped


# ---------------------------------------------------------------------------
# Scoring with cache
# ---------------------------------------------------------------------------

def cache_path(metric_name, inputs):
    """Cache key: judge model + metric + its version tag + exact inputs.
    If any of these change, the question is scored again."""
    key = json.dumps([JUDGE_MODEL, metric_name, METRIC_VERSIONS[metric_name], inputs],
                     sort_keys=True, ensure_ascii=False)
    return CACHE_DIR / f"{hashlib.sha256(key.encode('utf-8')).hexdigest()}.json"


async def run_metric(metric, metric_name, inputs):
    """One score, or several (median) for FactualCorrectness.

    Returns (score, tries). tries is the list of individual scores.
    Any failed try makes the whole result fail (NaN), so it is retried next run.
    """
    n_tries = FACTUAL_TRIES if metric_name == "factual_correctness" else 1
    tries = []
    for _ in range(n_tries):
        result = await asyncio.wait_for(metric.ascore(**inputs), timeout=TIMEOUT_SECONDS)
        tries.append(float(result.value))
    if any(math.isnan(t) for t in tries):
        return math.nan, tries
    return statistics.median(tries), tries


async def score_one(semaphore, sample, metric_name, metric, fields):
    """Returns (score, tries, error)."""
    inputs = {arg: sample[field] for arg, field in fields.items()}
    path = cache_path(metric_name, inputs)
    if path.exists():
        cached = json.loads(path.read_text(encoding="utf-8"))
        return cached["score"], cached.get("tries", [cached["score"]]), None

    async with semaphore:
        try:
            score, tries = await run_metric(metric, metric_name, inputs)
        except Exception as e:
            return math.nan, [], f"{sample['id']} {metric_name}: {type(e).__name__}: {str(e)[:200]}"

    if math.isnan(score):  # failed: don't cache, so the next run retries it
        return score, tries, f"{sample['id']} {metric_name}: returned NaN"
    path.write_text(json.dumps({"id": sample["id"], "metric": metric_name,
                                "version": METRIC_VERSIONS[metric_name], "judge": JUDGE_MODEL,
                                "inputs": inputs, "score": score, "tries": tries},
                               ensure_ascii=False, indent=2), encoding="utf-8")
    detail = f"  tries {tries}" if len(tries) > 1 else ""
    print(f"  {sample['id']:8} {metric_name:20} {score:.3f}{detail}")
    return score, tries, None


async def evaluate(samples):
    metrics = build_metrics()
    semaphore = asyncio.Semaphore(MAX_WORKERS)
    jobs = [(s, name, metric, fields)
            for s in samples for name, (metric, fields) in metrics.items()]
    results = await asyncio.gather(*(score_one(semaphore, *job) for job in jobs))

    scores = {s["id"]: {} for s in samples}
    errors = []
    for (sample, name, _, _), (score, tries, error) in zip(jobs, results):
        scores[sample["id"]][name] = score
        if name == "factual_correctness":
            # spread = max - min of the tries: 0 means the judge agreed with itself
            ok = len(tries) == FACTUAL_TRIES and not any(math.isnan(t) for t in tries)
            scores[sample["id"]]["factual_correctness_spread"] = (
                round(max(tries) - min(tries), 3) if ok else math.nan)
            scores[sample["id"]]["factual_correctness_tries"] = (
                " | ".join(f"{t:.2f}" for t in tries) if ok else "")
        if error:
            errors.append(error)
    return scores, errors


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, help="only evaluate the first N eligible questions")
    args = parser.parse_args()

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    samples, skipped = load_samples()
    print(f"{len(samples)} questions eligible (expected_behavior=answer, with reference)")
    if skipped:
        print(f"Skipped (no answer or request failed): {', '.join(skipped)}")
    if args.limit:
        samples = samples[:args.limit]
        print(f"--limit {args.limit}: evaluating {len(samples)} question(s)")
    print(f"Judge: {JUDGE_MODEL}  Embeddings: {EMBEDDING_MODEL}  Workers: {MAX_WORKERS}\n")

    scores, errors = asyncio.run(evaluate(samples))

    table = pd.DataFrame([{"id": s["id"], "question_type": s["question_type"],
                           **scores[s["id"]], "source_hit": s["source_hit"]}
                          for s in samples])
    RESULTS_CSV.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(RESULTS_CSV, index=False, encoding="utf-8")

    columns = METRIC_NAMES + ["source_hit"]
    print("\n=== Average per metric (NaN excluded) ===")
    print(table[columns].mean().round(3).to_string())
    print("\n=== Average per question_type ===")
    by_type = table.groupby("question_type")[columns].mean().round(3)
    by_type.insert(0, "n", table.groupby("question_type").size())
    with pd.option_context("display.width", 200):
        print(by_type.to_string())

    spread = table["factual_correctness_spread"].dropna()
    if len(spread):
        print(f"\n=== FactualCorrectness judge noise ({FACTUAL_TRIES} tries per question) ===")
        print(f"  average spread (max - min): {spread.mean():.3f}")
        print(f"  questions where all tries agreed: {(spread == 0).sum()}/{len(spread)}")

    print("\n=== NaN (failed) scores per metric ===")
    print(table[METRIC_NAMES].isna().sum().to_string())
    for error in errors:
        print(f"  {error}")
    print(f"\nSaved to {RESULTS_CSV}")


if __name__ == "__main__":
    main()
