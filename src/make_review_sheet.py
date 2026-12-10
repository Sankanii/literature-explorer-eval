"""Turn data/testset_drafts.csv into an Excel sheet for manual review.

Run from the project folder (with the venv activated):
    python src/make_review_sheet.py           # refuses to overwrite an existing sheet
    python src/make_review_sheet.py --force   # overwrite (loses your review edits!)
"""

import sys
from pathlib import Path

import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DRAFTS_CSV = PROJECT_ROOT / "data" / "testset_drafts.csv"
REVIEW_XLSX = PROJECT_ROOT / "data" / "testset_review.xlsx"

# Problems found while checking the drafts
NOTES = {
    "SHF-013": 'Says "described in the text". Name the topic instead, e.g. '
               '"In the proposed music AI agent architecture for the post-streaming era, ...".',
    "SHF-035": '"In the study regarding the value of prompting skills" is vague. '
               'Name it, e.g. "In the discrete choice experiment on the value of prompting skills, ...".',
    "SHC-035": 'Names the WRONG topic: "the study of firm AI adoption", but the source is '
               '"The Value of Prompting Skills". Also refers to "the researchers". Rename the study.',
    "MH-011": 'Says "in the study of LLMs in the scientific method". Name both works directly; '
              'also check the link between the two passages is real, not forced.',
    "SHF-001": '"an emerging consensus": no topic named. Add the context, e.g. '
               '"In research on designing human-AI interaction, ...".',
    "SHF-002": '"the researchers": which study? Name the meta-analysis of human-AI combinations. '
               'Also a trivial detail (software versions); consider drop.',
    "SHF-037": '"authors\' Overall Scores": which study? Name it (training humans in '
               'requirement-driven LLM use / prompt engineering).',
    "SHC-031": 'Too generic: many papers could answer it, but the reference only reflects one '
               'passage. Make it specific to this paper or drop.',
    "MH-003": 'Forced comparison of unrelated topics (black-box agentic AI vs. prompting skills '
              'and hiring). Not a question a real user would ask; drop or re-pair.',
}

# Column order and width (in Excel character units); review columns next to the question
COLUMNS = [
    ("id", 10), ("question_type", 14), ("question", 50), ("reference_answer", 50),
    ("decision", 11), ("fixed_question", 40), ("fixed_reference_answer", 40), ("notes", 45),
    ("source_documents", 35), ("category", 22), ("page", 8), ("reference_context", 100),
]
REVIEW_COLUMNS = {"decision", "fixed_question", "fixed_reference_answer", "notes"}


def estimated_row_height(row):
    """Excel doesn't auto-size rows in files written by openpyxl, so estimate.

    Count wrapped lines in the short columns (not the long reference_context),
    15 points per line, between 45 and 300 points. Read the full context in
    the formula bar or by making the row taller.
    """
    lines = 1
    for name, width in COLUMNS:
        if name == "reference_context":
            continue
        text = str(row.get(name) or "")
        lines = max(lines, len(text) // max(width - 2, 1) + 1)
    return min(max(lines * 15, 45), 300)


def main():
    if REVIEW_XLSX.exists() and "--force" not in sys.argv:
        sys.exit(f"{REVIEW_XLSX} already exists. Use --force to overwrite (this loses review edits).")

    drafts = pd.read_csv(DRAFTS_CSV)
    unknown = set(NOTES) - set(drafts["id"])
    if unknown:
        print(f"Warning: notes for IDs not in the drafts: {sorted(unknown)}")

    drafts["decision"] = ""
    drafts["fixed_question"] = ""
    drafts["fixed_reference_answer"] = ""
    drafts["notes"] = drafts["id"].map(NOTES).fillna("")

    wb = Workbook()
    ws = wb.active
    ws.title = "review"

    header_fill = PatternFill("solid", fgColor="DDDDDD")
    review_fill = PatternFill("solid", fgColor="FFF2CC")   # light yellow = fill these in
    wrap = Alignment(wrap_text=True, vertical="top")

    # Header row
    for col, (name, width) in enumerate(COLUMNS, start=1):
        cell = ws.cell(row=1, column=col, value=name)
        cell.font = Font(bold=True)
        cell.fill = review_fill if name in REVIEW_COLUMNS else header_fill
        cell.alignment = wrap
        ws.column_dimensions[cell.column_letter].width = width

    # Data rows
    for r, (_, row) in enumerate(drafts.iterrows(), start=2):
        for col, (name, _) in enumerate(COLUMNS, start=1):
            value = row[name]
            cell = ws.cell(row=r, column=col, value=None if pd.isna(value) else value)
            cell.alignment = wrap
            if name in REVIEW_COLUMNS:
                cell.fill = review_fill
        ws.row_dimensions[r].height = estimated_row_height(row)

    # Dropdown for "decision": keep / fix / drop
    decision_col = ws.cell(row=1, column=[n for n, _ in COLUMNS].index("decision") + 1).column_letter
    dropdown = DataValidation(type="list", formula1='"keep,fix,drop"', allow_blank=True)
    dropdown.add(f"{decision_col}2:{decision_col}{len(drafts) + 1}")
    ws.add_data_validation(dropdown)

    ws.freeze_panes = "C2"                 # header row and id/type stay visible while scrolling
    ws.auto_filter.ref = ws.dimensions     # filter buttons in the header

    wb.save(REVIEW_XLSX)
    print(f"Saved {len(drafts)} rows to {REVIEW_XLSX}")
    print(f"Pre-filled notes for {drafts['notes'].astype(bool).sum()} rows: "
          f"{', '.join(i for i in drafts['id'] if i in NOTES)}")


if __name__ == "__main__":
    main()
