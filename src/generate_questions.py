"""Generate DRAFT test questions from the 40 sampled papers (for manual review).

Run from the project folder (with the venv activated):
    python src/generate_questions.py
"""

import hashlib
import itertools
import json
import logging
import os
import random
import re
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from openai import OpenAI
from pypdf import PdfReader

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SAMPLE_CSV = PROJECT_ROOT / "data" / "sampled_documents.csv"
PAPERS_DIR = PROJECT_ROOT / "data" / "papers"
CACHE_DIR = PROJECT_ROOT / "data" / "cache_generation"
OUTPUT_CSV = PROJECT_ROOT / "data" / "testset_drafts.csv"

SEED = 42
N_MULTI_HOP = 15
TARGET_WORDS = 400   # passages end up roughly 300-500 words
MAX_PARALLEL = 3     # at most 3 model requests at the same time

# pypdf prints many harmless font warnings; only show real errors
logging.getLogger("pypdf").setLevel(logging.ERROR)

load_dotenv(PROJECT_ROOT / ".env")
MODEL = os.getenv("JUDGE_MODEL_SMALL")
client = OpenAI(base_url=os.getenv("LEHMUS_BASE_URL"),
                api_key=os.getenv("LEHMUS_API_KEY"),
                timeout=180, max_retries=3)


# ---------------------------------------------------------------------------
# 1. PDF text extraction
# ---------------------------------------------------------------------------

# A line that is only a "References"/"Bibliography" heading, optionally numbered
# ("7 References", "8. REFERENCES"), or one glued to the first citation ("9References [1]").
REFERENCES_HEADING = re.compile(
    r"^\s*(\d+\.?\s*)?(references|bibliography|works cited)\s*(\[1\].*)?$",
    re.IGNORECASE | re.MULTILINE,
)


# Things that appear in reference lists: arXiv IDs, URLs, DOIs, "2023." years
CITATION_MARKERS = re.compile(r"arXiv|https?://|doi\.org|\bURL\b|\b(?:19|20)\d{2}[a-z]?\.")


def extract_pages(pdf_path):
    """Return a list of (page_number, text) with the references section removed."""
    reader = PdfReader(pdf_path)
    pages = [(i + 1, page.extract_text() or "") for i, page in enumerate(reader.pages)]

    # Find the references heading. A real one is followed by citations, and is
    # not in the first 10% of the paper (that would be a table of contents).
    # Papers with long appendices put it as early as ~20% of the text.
    total_chars = sum(len(text) for _, text in pages)
    chars_so_far = 0
    for index, (page_no, text) in enumerate(pages):
        for match in REFERENCES_HEADING.finditer(text):
            following = text[match.end():] + (pages[index + 1][1] if index + 1 < len(pages) else "")
            looks_like_citations = len(CITATION_MARKERS.findall(following[:2000])) >= 3
            if chars_so_far + match.start() > 0.1 * total_chars and looks_like_citations:
                # Keep the text before the heading, drop this page's rest and all later pages
                return pages[:index] + [(page_no, text[:match.start()])]
        chars_so_far += len(text)
    return pages  # no references heading found: keep everything


def clean(text):
    text = re.sub(r"(\w)-\s*\n\s*(\w)", r"\1\2", text)  # re-join words split by a line-end hyphen
    return re.sub(r"\s+", " ", text).strip()


# ---------------------------------------------------------------------------
# 2. Passages of ~300-500 words that keep their page numbers
# ---------------------------------------------------------------------------

def make_passages(pages):
    """Split the whole paper into equal-sized passages of ~400 words.

    Every word remembers its page, so each passage knows where it starts and
    ends ("4" or "4-5" if it crosses a page break).
    """
    words = [(page_no, w) for page_no, text in pages for w in clean(text).split()]
    if not words:
        return []
    n_passages = max(1, round(len(words) / TARGET_WORDS))
    size = len(words) / n_passages
    passages = []
    for i in range(n_passages):
        chunk = words[round(i * size): round((i + 1) * size)]
        first, last = chunk[0][0], chunk[-1][0]
        passages.append({
            "page": str(first) if first == last else f"{first}-{last}",
            "text": " ".join(w for _, w in chunk),
        })
    return passages


def is_real_content(text):
    """Rough filter for passages worth asking about.

    Rejects passages that are mostly numbers (tables), author/affiliation
    lists, a pile of figure/table captions, or citation lists.
    """
    tokens = text.split()
    if len(tokens) < 250:
        return False
    words = [t for t in tokens if re.fullmatch(r"[A-Za-z][A-Za-z'’-]{2,}[.,;:]?", t)]
    numbers = [t for t in tokens if re.search(r"\d", t)]
    sentences = len(re.findall(r"[a-z][.!?]\s+[A-Z]", text))
    affiliations = len(re.findall(r"@|universit|institute|department|\bInc\b", text, re.I))
    captions = len(re.findall(r"\b(Figure|Fig\.|Table)\s*\d", text))
    return (len(words) / len(tokens) > 0.6      # mostly real words
            and len(numbers) / len(tokens) < 0.15  # not a table of numbers
            and sentences >= 6                     # actual prose
            and affiliations <= 3                  # not an author list
            and captions <= 5                      # not just captions
            and len(CITATION_MARKERS.findall(text)) <= 4)  # not a reference list


# ---------------------------------------------------------------------------
# 3. Prompts and model calls
# ---------------------------------------------------------------------------

RULES = """Rules:
- The question must be answerable ONLY from the given {source}.
- The question must be self-contained, like a real user would ask: name the method, system or topic (e.g. "In the WOLF benchmark, ..."), but never say "in this paper", "in this study", "according to the passage" or similar.
- The reference answer must be short (1-3 sentences) and fully supported by the {source}.
- Reply with JSON only, no other text: {{"question": "...", "reference_answer": "..."}}"""

TASKS = {
    "single_hop_factual":
        "Write one question that asks for a specific fact, number, or name stated in the passage.",
    "single_hop_conceptual":
        "Write one question that asks to explain an idea, method, or reason described in the passage.",
    "multi_hop":
        "Write one question that can only be answered by combining information from BOTH "
        "passages (for example, a comparison). Neither passage alone may be enough.",
}

INTRO = ("You are creating test questions for evaluating a question-answering "
         "system over a library of AI research papers.\n\n")


def single_prompt(question_type, title, passage):
    return (INTRO
            + f'Paper title: {title}\nPassage (page {passage["page"]}):\n"""\n{passage["text"]}\n"""\n\n'
            + TASKS[question_type] + "\n\n" + RULES.format(source="passage"))


def multi_prompt(title_a, passage_a, title_b, passage_b):
    return (INTRO
            + f'Passage 1, from the paper "{title_a}" (page {passage_a["page"]}):\n"""\n{passage_a["text"]}\n"""\n\n'
            + f'Passage 2, from the paper "{title_b}" (page {passage_b["page"]}):\n"""\n{passage_b["text"]}\n"""\n\n'
            + TASKS["multi_hop"] + "\n\n" + RULES.format(source="passages"))


def ask_model(prompt):
    """Return the model's reply, from the cache if this exact prompt was asked before."""
    key = hashlib.sha256((MODEL + "\n" + prompt).encode("utf-8")).hexdigest()
    cache_file = CACHE_DIR / f"{key}.json"
    if cache_file.exists():
        return json.loads(cache_file.read_text(encoding="utf-8"))["reply"]

    response = client.chat.completions.create(
        model=MODEL, temperature=0,
        messages=[{"role": "user", "content": prompt}],
    )
    reply = response.choices[0].message.content or ""
    cache_file.write_text(json.dumps({"model": MODEL, "prompt": prompt, "reply": reply},
                                     ensure_ascii=False, indent=2), encoding="utf-8")
    return reply


def parse_reply(reply):
    """Pull {"question": ..., "reference_answer": ...} out of the reply,
    even if the model wrapped it in ```json fences or added extra text.

    If the reply has several JSON objects (the model sometimes corrects
    itself), use the LAST valid one.
    """
    decoder = json.JSONDecoder()
    found = None
    for start in [m.start() for m in re.finditer(r"\{", reply)]:
        try:
            data, _ = decoder.raw_decode(reply, start)
        except json.JSONDecodeError:
            continue
        if isinstance(data, dict) and data.get("question") and data.get("reference_answer"):
            found = data
    return found


# ---------------------------------------------------------------------------
# 4. Build the jobs
# ---------------------------------------------------------------------------

def pick_multi_hop_pairs(papers, rng, n):
    """Pairs of papers from the same category, spread across categories.

    Round-robin: take one pair from each category in turn before taking a
    second pair from any category. Top up with cross-category pairs if needed.
    """
    by_category = defaultdict(list)
    for p in papers:
        by_category[p["category"]].append(p)

    pair_lists = []
    for category in sorted(by_category):
        pairs = list(itertools.combinations(by_category[category], 2))
        rng.shuffle(pairs)
        if pairs:
            pair_lists.append(pairs)
    rng.shuffle(pair_lists)

    chosen = []
    while len(chosen) < n and any(pair_lists):
        for pairs in pair_lists:
            if pairs and len(chosen) < n:
                chosen.append(pairs.pop())

    if len(chosen) < n:
        print(f"Only {len(chosen)} same-category pairs; adding cross-category pairs.")
        used = {frozenset((a["pdf"], b["pdf"])) for a, b in chosen}
        others = [pair for pair in itertools.combinations(papers, 2)
                  if frozenset((pair[0]["pdf"], pair[1]["pdf"])) not in used]
        chosen += rng.sample(others, n - len(chosen))
    return chosen


def main():
    if not MODEL:
        sys.exit("JUDGE_MODEL_SMALL is not set in .env")
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    sample = pd.read_csv(SAMPLE_CSV)

    # Extract and split every paper
    papers = []
    for _, row in sample.iterrows():
        passages = make_passages(extract_pages(PAPERS_DIR / row.pdf_filename))
        good = [p for p in passages if is_real_content(p["text"])]
        print(f"{len(good):3}/{len(passages):3} usable passages  {row.pdf_filename}")
        papers.append({"title": row.title, "category": row.category,
                       "pdf": row.pdf_filename, "good": good})

    rng = random.Random(SEED)
    jobs = []  # each job: question type, prompt, and the metadata to save

    # Single-hop: 2 random passages per paper (1 factual + 1 conceptual)
    for paper in papers:
        if len(paper["good"]) < 2:
            print(f"SKIPPED (fewer than 2 usable passages): {paper['pdf']}")
            continue
        p1, p2 = rng.sample(paper["good"], 2)
        paper["used"] = [p1, p2]
        for qtype, passage in [("single_hop_factual", p1), ("single_hop_conceptual", p2)]:
            jobs.append({"type": qtype,
                         "prompt": single_prompt(qtype, paper["title"], passage),
                         "docs": [paper["pdf"]], "categories": [paper["category"]],
                         "pages": [passage["page"]], "contexts": [passage["text"]]})

    # Multi-hop: one fresh passage (not used above, if possible) from each paper of a pair
    def fresh_passage(paper):
        unused = [p for p in paper["good"] if p not in paper.get("used", [])]
        return rng.choice(unused or paper["good"])

    usable = [p for p in papers if p["good"]]
    for a, b in pick_multi_hop_pairs(usable, rng, N_MULTI_HOP):
        pa, pb = fresh_passage(a), fresh_passage(b)
        jobs.append({"type": "multi_hop",
                     "prompt": multi_prompt(a["title"], pa, b["title"], pb),
                     "docs": [a["pdf"], b["pdf"]], "categories": [a["category"], b["category"]],
                     "pages": [pa["page"], pb["page"]], "contexts": [pa["text"], pb["text"]]})

    # Ask the model, at most MAX_PARALLEL requests at a time
    print(f"\nAsking {MODEL} for {len(jobs)} questions ({MAX_PARALLEL} at a time)...")
    with ThreadPoolExecutor(max_workers=MAX_PARALLEL) as pool:
        replies = list(pool.map(lambda job: ask_model(job["prompt"]), jobs))

    # Build the output table
    rows, failed = [], []
    prefixes = {"single_hop_factual": "SHF", "single_hop_conceptual": "SHC", "multi_hop": "MH"}
    counters = Counter()
    for job, reply in zip(jobs, replies):
        data = parse_reply(reply)
        if data is None:
            failed.append((job, reply))
            continue
        counters[job["type"]] += 1
        rows.append({
            "id": f"{prefixes[job['type']]}-{counters[job['type']]:03d}",
            "question_type": job["type"],
            "question": data["question"].strip(),
            "reference_answer": data["reference_answer"].strip(),
            "source_documents": " | ".join(job["docs"]),
            "category": " | ".join(dict.fromkeys(job["categories"])),  # no repeats
            "page": " | ".join(job["pages"]),
            "reference_context": "\n\n---\n\n".join(job["contexts"]),
        })

    pd.DataFrame(rows).to_csv(OUTPUT_CSV, index=False, encoding="utf-8")

    # Report
    print("\nQuestions created per type:")
    for qtype in prefixes:
        print(f"  {qtype:24} {counters[qtype]}")
    print(f"  {'TOTAL':24} {len(rows)}")

    if failed:
        print(f"\n{len(failed)} reply(ies) could not be parsed as JSON:")
        for job, reply in failed:
            print(f"  [{job['type']}] {job['docs']}: {reply[:150]!r}")

    banned = re.compile(r"\b(this|the) (paper|study|passage|text|article|work)\b", re.I)
    flagged = [r for r in rows if banned.search(r["question"])]
    if flagged:
        print(f"\n{len(flagged)} question(s) break the 'self-contained' rule; fix them in review:")
        for r in flagged:
            print(f"  {r['id']}: {r['question']}")

    print(f"\nSaved to {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
