"""Send every test-set question to /v1/chat/completions and save the raw results.

Run from the project folder (with the venv activated):
    python src/collect_responses.py

Uses endpoint_client.py, so responses are cached (a re-run costs 0 requests,
except for questions that failed last time), logged, retried and counted.
"""

import json
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

from endpoint_client import (REQUEST_BUDGET, EndpointError, chat_with_meta,
                             total_requests_used)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TESTSET_CSV = PROJECT_ROOT / "data" / "testset.csv"
OUTPUT_JSONL = PROJECT_ROOT / "raw_responses" / "testset_responses.jsonl"
MAX_PARALLEL = 2

# Phrases that suggest the system declined to answer
REFUSAL = re.compile(
    r"\b(i don'?t know|i do not know|i'?m not sure|cannot answer|can'?t answer|unable to answer"
    r"|(don'?t|do not) have (the |enough |sufficient |any )?(information|access)"
    r"|(does not|doesn'?t) (provide|contain|include|mention)"
    r"|not (mentioned|covered|found|provided|available|included) in"
    r"|no information (about|on)|outside (the )?scope)\b",
    re.IGNORECASE,
)


def collect(row):
    """Ask one question. Never raises: on failure, the error is saved instead."""
    record = {"id": row["id"], "question_type": row["question_type"], "question": row["question"]}
    try:
        result = chat_with_meta(row["question"])
        body = result["response"]
        record.update({
            "answer": body["choices"][0]["message"]["content"],
            "contexts": body.get("contexts", []),   # full list: text, score, source, page
            "sources": body.get("sources", []),
            "http_status": result["status"],
            "latency_seconds": result["latency_s"],
            "timestamp": result["timestamp"],
            "cached": result["cached"],
            "error": None,
        })
    except EndpointError as e:          # HTTP error after the retries
        record.update({"answer": None, "contexts": [], "sources": [],
                       "http_status": e.status, "latency_seconds": e.latency,
                       "timestamp": e.timestamp, "cached": False,
                       "error": json.dumps(e.body, ensure_ascii=False)[:2000]})
    except Exception as e:              # timeout, connection error, unexpected reply shape
        record.update({"answer": None, "contexts": [], "sources": [],
                       "http_status": None, "latency_seconds": None, "timestamp": None,
                       "cached": False, "error": f"{type(e).__name__}: {e}"})
    return record


def main():
    testset = pd.read_csv(TESTSET_CSV, dtype=str, keep_default_na=False)
    used_before = total_requests_used()
    print(f"{len(testset)} questions, {MAX_PARALLEL} at a time. "
          f"Budget used so far: {used_before}/{REQUEST_BUDGET}\n")

    rows = testset.to_dict("records")
    with ThreadPoolExecutor(max_workers=MAX_PARALLEL) as pool:
        records = list(pool.map(collect, rows))   # results stay in test-set order

    OUTPUT_JSONL.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_JSONL, "w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    # Summary
    ok = [r for r in records if r["error"] is None]
    failed = [r for r in records if r["error"] is not None]
    latencies = [r["latency_seconds"] for r in ok if r["latency_seconds"] is not None]
    refusals = [r for r in ok if REFUSAL.search(r["answer"] or "")]
    used_after = total_requests_used()

    print(f"\nSuccessful: {len(ok)}   Failed: {len(failed)}")
    for r in failed:
        print(f"  FAILED {r['id']}: HTTP {r['http_status']} {r['error'][:150]}")
    if latencies:
        print(f"Latency: average {sum(latencies) / len(latencies):.2f}s, "
              f"maximum {max(latencies):.2f}s  (cached answers use their original latency)")

    print(f"\nAnswers that look like refusals: {len(refusals)}/{len(ok)}")
    by_type = Counter(r["question_type"] for r in refusals)
    totals = Counter(r["question_type"] for r in ok)
    for qtype in sorted(totals):
        print(f"  {qtype:24} {by_type[qtype]:3} / {totals[qtype]}")

    print(f"\nRequests this run: {used_after - used_before}   "
          f"Total used: {used_after}/{REQUEST_BUDGET}")
    print(f"Saved to {OUTPUT_JSONL}")


if __name__ == "__main__":
    main()
