"""Download FinQA into data/FinQA and print a quick overview.

    python scripts/download_data.py
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TARGET = ROOT / "data" / "FinQA"
REPO = "https://github.com/czyssrs/FinQA.git"


def main() -> None:
    if not (TARGET / "dataset" / "train.json").exists():
        if not shutil.which("git"):
            sys.exit("git is not installed. Install Git, or download the repo as a ZIP from "
                     f"{REPO[:-4]} and unzip it to {TARGET}")
        print(f"Cloning {REPO} ...")
        subprocess.run(["git", "clone", "--depth", "1", REPO, str(TARGET)], check=True)

    sys.path.insert(0, str(ROOT))
    from finqa.data import load_split

    for split in ("train", "dev", "test"):
        examples = load_split(split)
        long = sum(e.approx_tokens > 3000 for e in examples)
        steps = {k: sum(e.steps == k for e in examples) for k in (1, 2)}
        print(f"{split:5}: {len(examples):5} questions | 1-step {steps[1]} | 2-step {steps[2]} | "
              f"3+ steps {len(examples) - steps[1] - steps[2]} | longer than ~3000 tokens: {long}")


if __name__ == "__main__":
    main()
