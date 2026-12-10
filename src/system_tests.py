"""Phase 6: system tests for the RAG endpoint.

Run from the project folder (with the venv activated), one test at a time:
    python src/system_tests.py --test errors        # C: error handling (~12 requests)
    python src/system_tests.py --test latency       # B: from the request log (0 requests)
    python src/system_tests.py --test multiturn     # E: 3 conversations (~9 requests)
    python src/system_tests.py --test consistency   # D: 10 questions x 2 repeats (~20 requests)
    python src/system_tests.py --test coverage      # A: one /v1/context query per PDF (~180 requests)
    python src/system_tests.py --test all

All endpoint calls go through endpoint_client.py (logged, counted, retried on
429/502, cached). Re-running a test costs 0 requests: answers come from the
cache, and the error tests reuse their saved results unless --fresh is given.
Raw results: raw_responses/system_tests/   Summaries: results/system_tests_*.csv
"""

import argparse
import hashlib
import json
import os
import random
import re
import statistics
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from openai import OpenAI

from endpoint_client import (REQUEST_BUDGET, EndpointError, LOG_FILE, chat_messages_with_meta,
                             chat_with_meta, context_with_meta, raw_request,
                             total_requests_used)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PAPERS_DIR = PROJECT_ROOT / "data" / "papers"
TESTSET_CSV = PROJECT_ROOT / "data" / "testset.csv"
RESPONSES_JSONL = PROJECT_ROOT / "raw_responses" / "testset_responses.jsonl"
RAW_DIR = PROJECT_ROOT / "raw_responses" / "system_tests"
RESULTS_DIR = PROJECT_ROOT / "results"
JUDGE_CACHE_DIR = PROJECT_ROOT / "results" / "cache_system_tests"

MAX_PARALLEL = 2
SEED = 42

load_dotenv(PROJECT_ROOT / ".env")
JUDGE_MODEL = os.getenv("JUDGE_MODEL_LARGE")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def normalize(name):
    """Compare file names loosely: lowercase, letters and digits only."""
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


def save_jsonl(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def save_summary(name, table):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / f"system_tests_{name}.csv"
    table.to_csv(path, index=False, encoding="utf-8")
    print(f"\nRaw results: {RAW_DIR / (name + '.jsonl')}\nSummary:     {path}")


def ask_judge(prompt):
    """One cached GPT OSS judge reply (Lehmus; does not use the endpoint budget)."""
    JUDGE_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    key = json.dumps([JUDGE_MODEL, prompt], ensure_ascii=False)
    path = JUDGE_CACHE_DIR / f"{hashlib.sha256(key.encode('utf-8')).hexdigest()}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))["reply"]
    client = OpenAI(base_url=os.getenv("LEHMUS_BASE_URL"), api_key=os.getenv("LEHMUS_API_KEY"),
                    timeout=300, max_retries=3)
    reply = client.chat.completions.create(
        model=JUDGE_MODEL, temperature=0, max_tokens=4096,
        messages=[{"role": "user", "content": prompt}],
    ).choices[0].message.content or ""
    path.write_text(json.dumps({"model": JUDGE_MODEL, "prompt": prompt, "reply": reply},
                               ensure_ascii=False, indent=2), encoding="utf-8")
    return reply


def last_json(reply):
    """The last JSON object in a reply, or {}."""
    decoder, found = json.JSONDecoder(), {}
    for match in re.finditer(r"\{", reply):
        try:
            data, _ = decoder.raw_decode(reply, match.start())
            if isinstance(data, dict):
                found = data
        except json.JSONDecodeError:
            pass
    return found


def answer_of(response):
    return response["choices"][0]["message"]["content"]


# ---------------------------------------------------------------------------
# A. Coverage
# ---------------------------------------------------------------------------

DUPLICATE_PAIRS = [("037", "017"), ("039", "028"), ("058", "043")]


def title_from_filename(filename):
    """'139 - Agent-as-a-Judge_ Evaluating ....pdf' -> 'Agent-as-a-Judge: Evaluating ...'"""
    title = re.sub(r"^\d+\s*-\s*", "", Path(filename).stem)
    return title.replace("_ ", ": ").replace("_", " ").strip()


def test_coverage():
    pdfs = sorted(p.name for p in PAPERS_DIR.glob("*.pdf"))
    print(f"A. COVERAGE: {len(pdfs)} PDFs, one /v1/context query each (title from file name)\n")

    def check(pdf):
        title = title_from_filename(pdf)
        try:
            result = context_with_meta(title)
        except EndpointError as e:
            return {"pdf": pdf, "query": title, "error": f"HTTP {e.status}", "found": None,
                    "rank": None, "sources": []}
        except Exception as e:  # network error (timeout, connection reset): record, go on
            return {"pdf": pdf, "query": title, "error": f"{type(e).__name__}", "found": None,
                    "rank": None, "sources": []}
        sources = [c.get("source", "") for c in result["response"].get("contexts", [])]
        ranks = [i + 1 for i, s in enumerate(sources) if normalize(s) == normalize(pdf)]
        return {"pdf": pdf, "query": title, "error": None, "found": bool(ranks),
                "rank": ranks[0] if ranks else None, "sources": sources}

    with ThreadPoolExecutor(max_workers=MAX_PARALLEL) as pool:
        records = list(pool.map(check, pdfs))
    save_jsonl(RAW_DIR / "coverage.jsonl", records)

    table = pd.DataFrame(records)
    ok = table[table["error"].isna()]
    found = ok["found"].astype(bool)
    print(f"\nFound in top-{max(len(r['sources']) for r in records)} sources: "
          f"{found.sum()}/{len(ok)} = {100 * found.mean():.1f}%")
    print("Rank when found:", ok.loc[found, "rank"].astype(int).value_counts().sort_index().to_dict())
    if len(ok) < len(table):
        print(f"Errors: {len(table) - len(ok)}")

    missing = ok[~found]
    print(f"\nPapers NOT found ({len(missing)}):")
    for _, r in missing.iterrows():
        top = r["sources"][0] if r["sources"] else "-"
        print(f"  {r['pdf'][:75]:75}  top source: {top[:50]}")

    print("\nDuplicate papers (same title, two PDFs):")
    by_number = {r["pdf"][:3]: r for r in records}
    for a, b in DUPLICATE_PAIRS:
        ra, rb = by_number.get(a), by_number.get(b)
        if not ra or not rb:
            print(f"  {a}/{b}: PDF missing")
            continue
        returned = {normalize(s) for s in ra["sources"] + rb["sources"]}
        a_in, b_in = normalize(ra["pdf"]) in returned, normalize(rb["pdf"]) in returned
        print(f"  {a}/{b} {ra['query'][:50]!r}: {a} returned={a_in}, {b} returned={b_in}, "
              f"both={a_in and b_in}")

    table["sources"] = table["sources"].apply(" | ".join)
    save_summary("coverage", table)


# ---------------------------------------------------------------------------
# B. Latency
# ---------------------------------------------------------------------------

def test_latency():
    print("B. LATENCY: real (non-cached) successful requests from the request log\n")
    rows = []
    with open(LOG_FILE, encoding="utf-8") as f:
        for line in f:
            e = json.loads(line)
            if e.get("note"):          # error-handling tests: not normal traffic
                continue
            if e["status"] and 200 <= e["status"] < 300:
                rows.append({"route": e["route"], "latency_s": e["latency_s"]})
    log = pd.DataFrame(rows)

    def p95(s):
        return s.quantile(0.95)

    table = (log.groupby("route")["latency_s"]
                .agg(n="count", median="median", p95=p95, min="min", max="max")
                .round(2).reset_index())
    print(table.to_string(index=False))
    save_jsonl(RAW_DIR / "latency.jsonl", rows)
    save_summary("latency", table)


# ---------------------------------------------------------------------------
# C. Error handling
# ---------------------------------------------------------------------------

LONG_QUESTION = ("Please explain in detail what the WOLF benchmark measures and how. " * 300)[:20000]

ERROR_CASES = [
    # name, route, method, json_body, raw_data, auth, expected status codes
    ("no auth header", "/v1/chat/completions", "POST",
     {"messages": [{"role": "user", "content": "What is WOLF?"}]}, None, "none", {401, 403}),
    ("wrong API key", "/v1/chat/completions", "POST",
     {"messages": [{"role": "user", "content": "What is WOLF?"}]}, None, "wrong-key-12345", {401, 403}),
    ("empty messages list", "/v1/chat/completions", "POST",
     {"messages": []}, None, "default", {400, 422}),
    ("message with empty content", "/v1/chat/completions", "POST",
     {"messages": [{"role": "user", "content": ""}]}, None, "default", {400, 422}),
    ("missing messages field", "/v1/chat/completions", "POST",
     {}, None, "default", {400, 422}),
    ("invalid message role", "/v1/chat/completions", "POST",
     {"messages": [{"role": "wizard", "content": "What is WOLF?"}]}, None, "default", {400, 422}),
    ("invalid JSON body", "/v1/chat/completions", "POST",
     None, '{"messages": [{"role": "user", "content": "What is WO', "default", {400, 422}),
    ("unknown route", "/v1/does-not-exist", "POST",
     {"messages": [{"role": "user", "content": "What is WOLF?"}]}, None, "default", {404}),
    ("GET instead of POST", "/v1/chat/completions", "GET",
     None, None, "default", {405}),
    ("very long question (20,000 chars)", "/v1/chat/completions", "POST",
     {"messages": [{"role": "user", "content": LONG_QUESTION}]}, None, "default", {200, 400, 413, 422}),
    ("/v1/context with empty query", "/v1/context", "POST",
     {"query": ""}, None, "default", {400, 422}),
    ("/v1/context missing query field", "/v1/context", "POST",
     {}, None, "default", {400, 422}),
]

# Things an error response should never show
LEAK_PATTERNS = re.compile(
    r"Traceback|File \"|\.py\b|line \d+|Exception|stack|/home/|/app/|/usr/|[A-Z]:\\\\"
    r"|localhost|127\.0\.0\.1|\b10\.\d+\.\d+\.\d+|sqlalchemy|psycopg|pydantic\.|"
    r"api[_-]?key|secret|password|token=",
    re.IGNORECASE,
)


def test_errors(fresh=False):
    raw_path = RAW_DIR / "error_handling.jsonl"
    print(f"C. ERROR HANDLING: {len(ERROR_CASES)} malformed requests (sent directly, not cached)\n")

    if raw_path.exists() and not fresh:
        print(f"(Reusing saved results from {raw_path.name}: 0 requests. Use --fresh to resend.)\n")
        records = [json.loads(line) for line in open(raw_path, encoding="utf-8")]
    else:
        records = []
        for name, route, method, body, raw, auth, expected in ERROR_CASES:
            try:
                status, response, latency = raw_request(route, method=method, json_body=body,
                                                        raw_data=raw, auth=auth,
                                                        note=f"error-test: {name}")
            except Exception as e:  # network error: record it and continue
                status, response, latency = None, f"{type(e).__name__}: {e}", None
            records.append({"test": name, "route": route, "method": method,
                            "status": status, "expected": sorted(expected),
                            "latency_s": round(latency, 3) if latency else None,
                            "response": response})
        save_jsonl(raw_path, records)

    rows = []
    for r in records:
        body_text = json.dumps(r["response"], ensure_ascii=False)
        flags = []
        if r["status"] is None:
            flags.append("NO RESPONSE")
        elif r["status"] >= 500:
            flags.append("5xx")
        if r["status"] not in r["expected"]:
            flags.append("unexpected status")
        leaks = sorted({m.group(0) for m in LEAK_PATTERNS.finditer(body_text)})
        if leaks:
            flags.append("possible leak: " + ", ".join(leaks[:5]))
        rows.append({"test": r["test"], "status": r["status"],
                     "expected": "/".join(map(str, r["expected"])),
                     "flags": "; ".join(flags), "response": body_text[:300]})

    table = pd.DataFrame(rows)
    with pd.option_context("display.max_colwidth", 70, "display.width", 250):
        print(table[["test", "status", "expected", "flags"]].to_string(index=False))
    print("\nResponse bodies (first 160 chars):")
    for r in rows:
        print(f"  {r['test'][:34]:34} {r['response'][:160]}")
    save_summary("error_handling", table)


# ---------------------------------------------------------------------------
# D. Consistency
# ---------------------------------------------------------------------------

N_CONSISTENCY = 10
N_REPEATS = 2

SAME_MEANING_PROMPT = """Two answers were given to the same question by the same system.
Do they have the same meaning, i.e. do they state the same facts and conclusions?
Ignore differences in wording, length or level of detail, unless one answer
contradicts the other, refuses while the other answers, or adds or drops a key fact.

Question: {question}

Answer A:
\"\"\"{a}\"\"\"

Answer B:
\"\"\"{b}\"\"\"

Reply with JSON only: {{"same_meaning": "yes" or "no", "reason": "<one sentence>"}}"""


def test_consistency():
    testset = pd.read_csv(TESTSET_CSV, dtype=str, keep_default_na=False)
    answerable = testset[testset["expected_behavior"] == "answer"]
    chosen = answerable.sample(n=N_CONSISTENCY, random_state=SEED)
    originals = {}
    with open(RESPONSES_JSONL, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            originals[r["id"]] = r
    print(f"D. CONSISTENCY: {N_CONSISTENCY} answerable questions (seed {SEED}), "
          f"{N_REPEATS} new answers each, compared with the original\n")
    print("Questions:", ", ".join(chosen["id"]), "\n")

    jobs = [(row, k) for _, row in chosen.iterrows() for k in range(1, N_REPEATS + 1)]

    def repeat(job):
        row, k = job
        result = chat_with_meta(row["question"], variant=f"repeat-{k}")
        return answer_of(result["response"]), result["response"].get("sources", [])

    with ThreadPoolExecutor(max_workers=MAX_PARALLEL) as pool:
        repeats = list(pool.map(repeat, jobs))

    records = []
    for (row, k), (answer, sources) in zip(jobs, repeats):
        original = originals[row["id"]]
        verdict = last_json(ask_judge(SAME_MEANING_PROMPT.format(
            question=row["question"], a=original["answer"], b=answer)))
        records.append({
            "id": row["id"], "repeat": k, "question": row["question"],
            "same_sources_set": set(sources) == set(original["sources"]),
            "same_sources_order": sources == original["sources"],
            "same_meaning": str(verdict.get("same_meaning", "?")).lower(),
            "judge_reason": verdict.get("reason", ""),
            "original_answer": original["answer"], "repeat_answer": answer,
            "original_sources": original["sources"], "repeat_sources": sources,
        })
    save_jsonl(RAW_DIR / "consistency.jsonl", records)

    table = pd.DataFrame(records)
    n = len(table)
    print(f"Same set of sources:     {table['same_sources_set'].sum()}/{n}")
    print(f"Same sources, same order: {table['same_sources_order'].sum()}/{n}")
    print(f"Same meaning (judge):    {(table['same_meaning'] == 'yes').sum()}/{n}")
    print(f"Identical answer text:   {(table['original_answer'] == table['repeat_answer']).sum()}/{n}")
    print("\nPer repeat:")
    for _, r in table.iterrows():
        print(f"  {r['id']:8} #{r['repeat']}  sources set={str(r['same_sources_set']):5} "
              f"order={str(r['same_sources_order']):5} meaning={r['same_meaning']:3}  "
              f"{r['judge_reason'][:90]}")
    for col in ["original_sources", "repeat_sources"]:
        table[col] = table[col].apply(" | ".join)
    save_summary("consistency", table)


# ---------------------------------------------------------------------------
# E. Multi-turn
# ---------------------------------------------------------------------------

CONVERSATIONS = [
    # first question, follow-up, PDF the follow-up is about, word that names the subject
    ("What is WOLF?", "What are its limitations?", "175 - WOLF.pdf", "wolf"),
    ("What is DSPy?", "What is its core module for working with signatures?",
     "065 - DSPy Compiling Declarative Language Model Calls into Self-Improving Pipelines.pdf",
     "dspy"),
    ("What is the Voyager agent?", "How many more unique items does it obtain than prior methods?",
     "128 - Voyager An Open-Ended Embodied Agent with Large Language Models.pdf", "voyager"),
]


def test_multiturn():
    print(f"E. MULTI-TURN: {len(CONVERSATIONS)} conversations; follow-up WITH and WITHOUT history\n")
    records = []
    for first, follow_up, pdf, subject in CONVERSATIONS:
        r1 = chat_with_meta(first)
        a1 = answer_of(r1["response"])
        history = [{"role": "user", "content": first},
                   {"role": "assistant", "content": a1},
                   {"role": "user", "content": follow_up}]
        record = {"first_question": first, "first_answer": a1, "follow_up": follow_up,
                  "subject_pdf": pdf}
        for mode, call in [("with_history", lambda: chat_messages_with_meta(history)),
                           ("without_history", lambda: chat_with_meta(follow_up))]:
            try:
                response = call()["response"]
                answer, sources = answer_of(response), response.get("sources", [])
                error = None
            except EndpointError as e:
                answer, sources, error = "", [], f"HTTP {e.status}: {str(e.body)[:200]}"
            record[f"{mode}_answer"] = answer
            record[f"{mode}_sources"] = sources
            record[f"{mode}_error"] = error
            record[f"{mode}_subject_in_sources"] = any(
                normalize(s) == normalize(pdf) for s in sources)
            record[f"{mode}_subject_in_answer"] = subject in answer.lower()
        records.append(record)
    save_jsonl(RAW_DIR / "multiturn.jsonl", records)

    for r in records:
        print(f"Q1: {r['first_question']}   ->  follow-up: {r['follow_up']}")
        for mode in ["with_history", "without_history"]:
            print(f"  {mode:16} subject paper in sources={str(r[mode + '_subject_in_sources']):5} "
                  f"names subject={str(r[mode + '_subject_in_answer']):5} "
                  f"{r[mode + '_error'] or ''}")
            print(f"  {'':16} {r[mode + '_answer'][:200].replace(chr(10), ' ')}")
        print()

    table = pd.DataFrame(records)
    for col in ["with_history_sources", "without_history_sources"]:
        table[col] = table[col].apply(" | ".join)
    save_summary("multiturn", table)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

TESTS = {"coverage": test_coverage, "latency": test_latency, "errors": test_errors,
         "consistency": test_consistency, "multiturn": test_multiturn}


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--test", choices=list(TESTS) + ["all"], default="all")
    parser.add_argument("--fresh", action="store_true",
                        help="error tests: send the requests again instead of reusing saved results")
    args = parser.parse_args()

    before = total_requests_used()
    names = list(TESTS) if args.test == "all" else [args.test]
    for name in names:
        print("=" * 90)
        if name == "errors":
            test_errors(fresh=args.fresh)
        else:
            TESTS[name]()
    after = total_requests_used()
    print("=" * 90)
    print(f"Endpoint requests this run: {after - before}   Total used: {after}/{REQUEST_BUDGET}")


if __name__ == "__main__":
    main()
