"""Print a few FinQA examples the way the model will see them.

    python scripts/inspect_examples.py --split train --n 3
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from finqa.data import load_split  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--split", default="train")
    p.add_argument("--n", type=int, default=3)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()

    examples = load_split(a.split)
    for ex in random.Random(a.seed).sample(examples, a.n):
        print("=" * 90)
        print(f"ID: {ex.id}   steps: {ex.steps}   ~{ex.approx_tokens} tokens")
        print(ex.context[:2500] + (" …" if len(ex.context) > 2500 else ""))
        print(f"\nQUESTION: {ex.question}")
        print(f"GOLD PROGRAM: {ex.program}")
        print(f"GOLD ANSWER: {ex.gold!r}   (written as: {ex.gold_text})")


if __name__ == "__main__":
    main()
