"""Print exactly what the model saw for questions matching some words.

    python scripts/show_example.py --split dev --find "notional value of derivatives"
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from finqa.data import DATA_DIR, load_split, table_to_text  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--split", default="dev")
    p.add_argument("--find", required=True, help="words from the question (case-insensitive)")
    a = p.parse_args()

    raw = {r["id"]: r for r in json.loads((DATA_DIR / f"{a.split}.json").read_text(encoding="utf-8"))}
    hits = [e for e in load_split(a.split) if a.find.lower() in e.question.lower()]
    if not hits:
        sys.exit("No question matches those words.")
    for ex in hits:
        print("=" * 90)
        print(f"ID: {ex.id}\nQUESTION: {ex.question}\nGOLD: {ex.gold!r} via {ex.program}\n")
        print("RAW TABLE ROWS (as stored in FinQA):")
        for row in raw[ex.id]["table"]:
            print("  ", row)
        print("\nTABLE AS THE MODEL SAW IT:\n" + table_to_text(raw[ex.id]["table"]))
        print("\nFULL CONTEXT:\n" + ex.context)


if __name__ == "__main__":
    main()
