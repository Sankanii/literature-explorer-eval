"""Build the final test set from the reviewed drafts plus the handwritten questions.

Run from the project folder (with the venv activated, and Excel closed):
    python src/build_testset.py
"""

import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REVIEW_XLSX = PROJECT_ROOT / "data" / "testset_review.xlsx"
HANDWRITTEN_CSV = PROJECT_ROOT / "data" / "handwritten_questions.csv"
PAPERS_DIR = PROJECT_ROOT / "data" / "papers"
OUTPUT_CSV = PROJECT_ROOT / "data" / "testset.csv"

COLUMNS = ["id", "question_type", "question", "expected_behavior", "reference_answer",
           "source_documents", "category", "page", "reference_context"]


def main():
    # dtype=str keeps everything as text (e.g. page "3-4"); fillna("") turns empty cells into ""
    review = pd.read_excel(REVIEW_XLSX, dtype=str).fillna("")
    review["decision"] = review["decision"].str.strip().str.lower()

    # 1. Report the review decisions
    print("Review decisions:")
    for decision in ["keep", "fix", "drop"]:
        print(f"  {decision:6} {(review['decision'] == decision).sum()}")

    empty = review[review["decision"] == ""]
    if len(empty):
        print(f"\n{len(empty)} row(s) have NO decision and are left out until reviewed:")
        print("  " + ", ".join(empty["id"]))

    invalid = review[~review["decision"].isin(["", "keep", "fix", "drop"])]
    if len(invalid):
        print(f"\n{len(invalid)} row(s) have an unknown decision and are left out:")
        for _, row in invalid.iterrows():
            print(f"  {row['id']}: {row['decision']!r}")

    # 2. Keep "keep" and "fix" rows; for "fix", use the fixed text where filled in
    kept = review[review["decision"].isin(["keep", "fix"])].copy()
    is_fix = kept["decision"] == "fix"
    for target, fixed in [("question", "fixed_question"),
                          ("reference_answer", "fixed_reference_answer")]:
        has_fix = is_fix & (kept[fixed].str.strip() != "")
        kept.loc[has_fix, target] = kept.loc[has_fix, fixed].str.strip()

    unfixed = kept[is_fix & (kept["fixed_question"].str.strip() == "")
                   & (kept["fixed_reference_answer"].str.strip() == "")]
    if len(unfixed):
        print(f"\nWarning: {len(unfixed)} 'fix' row(s) have no fixed text; the original is used:")
        print("  " + ", ".join(unfixed["id"]))

    kept["expected_behavior"] = "answer"

    # 3. Append the handwritten questions (keep_default_na=False: empty stays "")
    handwritten = pd.read_csv(HANDWRITTEN_CSV, dtype=str, keep_default_na=False)
    final = pd.concat([kept, handwritten], ignore_index=True)
    final = final.reindex(columns=COLUMNS).fillna("")

    # Sanity checks
    duplicates = final[final["id"].duplicated()]["id"].tolist()
    if duplicates:
        sys.exit(f"Duplicate ids: {duplicates}")
    available = {p.name for p in PAPERS_DIR.glob("*.pdf")}
    if available:  # only check if the PDFs have been extracted
        for _, row in final.iterrows():
            for doc in filter(None, (d.strip() for d in row["source_documents"].split("|"))):
                if doc not in available:
                    print(f"Warning: {row['id']} cites a PDF that doesn't exist: {doc}")

    # 4. Save
    final.to_csv(OUTPUT_CSV, index=False, encoding="utf-8")

    # 5. Counts
    print(f"\nFinal test set: {len(final)} questions")
    print(final["question_type"].value_counts().to_string())
    print(f"\nSaved to {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
