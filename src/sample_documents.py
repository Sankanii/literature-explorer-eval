"""Pick a stratified random sample of 40 documents and match each to its PDF.

Run from the project folder (with the venv activated):
    python src/sample_documents.py
"""

import re
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CSV_PATH = PROJECT_ROOT / "data" / "documents.csv"
PAPERS_DIR = PROJECT_ROOT / "data" / "papers"
OUTPUT_PATH = PROJECT_ROOT / "data" / "sampled_documents.csv"

SEED = 42
SAMPLE_SIZE = 40


def normalize(text):
    """Lowercase and keep only letters and digits, so small differences
    (":" vs "_", curly quotes, dashes, spaces) don't break the match."""
    return re.sub(r"[^a-z0-9]", "", str(text).lower())


def pdf_title(filename):
    """'175 - WOLF.pdf' -> 'WOLF' (drop the number prefix and the extension)."""
    return re.sub(r"^\d+\s*-\s*", "", Path(filename).stem)


def find_pdf(title, pdf_index):
    """Return the PDF file name for a title, or None if nothing matches.

    1. Exact match after normalizing.
    2. Otherwise: one is the beginning of the other. Many PDF names are
       shortened ("WOLF" for "WOLF: Werewolf-based Observations ...") or cut
       off at a length limit. If several match, take the longest (most specific).
    """
    key = normalize(title)
    exact = [f for f, k in pdf_index if k == key]
    if exact:
        return exact[0]
    partial = [(f, k) for f, k in pdf_index if k and (key.startswith(k) or k.startswith(key))]
    if partial:
        return max(partial, key=lambda fk: len(fk[1]))[0]
    return None


def main():
    # 1. The real header (Num, Title, URL, Category) is on row 2, so skip row 1
    docs = pd.read_csv(CSV_PATH, skiprows=1)

    # 2. Remove duplicate titles (keep the first occurrence)
    duplicates = docs[docs.duplicated("Title")]
    docs = docs.drop_duplicates("Title", keep="first").reset_index(drop=True)
    print(f"Loaded {len(docs) + len(duplicates)} rows, removed {len(duplicates)} "
          f"duplicate title(s) -> {len(docs)} documents")
    for _, row in duplicates.iterrows():
        print(f"  duplicate removed: #{row.Num} {row.Title} ({row.Category})")

    # 3. Match titles to PDFs by title (NOT by number: numbers shift after #92).
    #    Sorted so that if two PDFs are identical matches, the choice is stable.
    pdf_index = [(f.name, normalize(pdf_title(f.name)))
                 for f in sorted(PAPERS_DIR.glob("*.pdf"))]
    if not pdf_index:
        sys.exit(f"No PDFs found in {PAPERS_DIR}. Run src/extract_papers.py first.")
    docs["pdf_filename"] = docs["Title"].apply(lambda t: find_pdf(t, pdf_index))

    missing = docs[docs["pdf_filename"].isna()]
    print(f"\nTitles with no PDF: {len(missing)}")
    for _, row in missing.iterrows():
        print(f"  #{row.Num} {row.Title}")

    matched = docs.dropna(subset=["pdf_filename"])
    unused = sorted(set(f for f, _ in pdf_index) - set(matched["pdf_filename"]))
    if unused:
        print(f"PDFs not matched to any title: {len(unused)}")
        for f in unused:
            print(f"  {f}")

    # 4. One random document per category, then random extras up to 40
    per_category = matched.groupby("Category").sample(n=1, random_state=SEED)
    remaining = matched.drop(per_category.index)
    n_extra = SAMPLE_SIZE - len(per_category)
    if n_extra < 0:
        sys.exit(f"More categories ({len(per_category)}) than SAMPLE_SIZE ({SAMPLE_SIZE}).")
    extras = remaining.sample(n=n_extra, random_state=SEED)
    sample = pd.concat([per_category, extras])

    # 5. Save with the requested columns
    sample = (sample.rename(columns={"Title": "title", "Category": "category"})
                    [["title", "category", "pdf_filename"]]
                    .sort_values(["category", "title"])
                    .reset_index(drop=True))
    sample.to_csv(OUTPUT_PATH, index=False, encoding="utf-8")

    print(f"\nSampled {len(sample)} documents "
          f"({len(per_category)} categories x 1 + {n_extra} extra), seed {SEED}:\n")
    with pd.option_context("display.max_colwidth", 60, "display.width", 200):
        print(sample.to_string())
    print(f"\nSaved to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
