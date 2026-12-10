"""Extract the PDFs from papers.zip into data/papers/, fixing names Windows can't use.

Run from the project folder (with the venv activated):
    python src/extract_papers.py                       # uses data/papers.zip
    python src/extract_papers.py --zip path/to/papers.zip

Safe to re-run: files from an earlier run are overwritten, not duplicated.
"""

import argparse
import re
import shutil
import sys
import zipfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ZIP = PROJECT_ROOT / "data" / "papers.zip"   # *.zip is in .gitignore
OUTPUT_DIR = PROJECT_ROOT / "data" / "papers"

# Characters Windows forbids in file names, plus invisible control characters
INVALID_CHARS = re.compile(r'[<>:"/\\|?*\x00-\x1f]')


def safe_name(name):
    """Replace invalid characters with "_". Windows also forbids names
    that end in a space or a dot, so strip those from the end."""
    cleaned = INVALID_CHARS.sub("_", name).rstrip(" .")
    return cleaned or "unnamed.pdf"


def unique_path(folder, name, used):
    """If two different zip entries in THIS run end up with the same cleaned
    name, add (2), (3), ... so the second one doesn't overwrite the first.
    Files left by an earlier run are simply overwritten."""
    path = folder / name
    stem, suffix = path.stem, path.suffix
    counter = 2
    while path.name in used:
        path = folder / f"{stem} ({counter}){suffix}"
        counter += 1
    used.add(path.name)
    return path


def main():
    parser = argparse.ArgumentParser(description="Extract papers.zip into data/papers/")
    parser.add_argument("--zip", type=Path, default=DEFAULT_ZIP,
                        help=f"path to papers.zip (default: {DEFAULT_ZIP.relative_to(PROJECT_ROOT)})")
    zip_path = parser.parse_args().zip
    if not zip_path.exists():
        sys.exit(f"Zip not found: {zip_path}\nPut papers.zip in data/ or pass --zip <path>.")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    extracted = 0
    renamed = []  # (original name, new name)
    used = set()  # names written in this run

    with zipfile.ZipFile(zip_path) as zf:
        for info in zf.infolist():
            if info.is_dir() or not info.filename.lower().endswith(".pdf"):
                continue

            # Use only the last part of the path ("papers/x.pdf" -> "x.pdf").
            # This also means a malicious path like "../../x.pdf" can never
            # write outside data/papers/.
            original = info.filename.rsplit("/", 1)[-1]
            target = unique_path(OUTPUT_DIR, safe_name(original), used)

            # Copy the file's bytes out of the zip into the target file
            with zf.open(info) as src, open(target, "wb") as dst:
                shutil.copyfileobj(src, dst)

            extracted += 1
            if target.name != original:
                renamed.append((original, target.name))

    print(f"Extracted {extracted} PDF files to {OUTPUT_DIR}")
    if renamed:
        print(f"\nRenamed {len(renamed)} file(s):")
        for old, new in renamed:
            print(f"  {old}\n    -> {new}")
    else:
        print("No files needed renaming.")


if __name__ == "__main__":
    main()
