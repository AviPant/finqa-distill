"""Load FinQA and turn each example into plain text a language model can read."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "FinQA" / "dataset"
SPLITS = ("train", "dev", "test")


@dataclass
class Example:
    id: str
    question: str
    context: str          # report text + table, as plain text
    gold: float | str     # executed answer: a number, or "yes"/"no"
    gold_text: str        # the human-written answer, e.g. "1.6%"
    program: str          # gold calculation, e.g. "subtract(5829, 5735), divide(#0, 5735)"

    @property
    def steps(self) -> int:
        """Number of operations in the gold program (1, 2, 3...)."""
        return max(1, len(re.findall(r"[a-z_]+\(", self.program)))

    @property
    def approx_tokens(self) -> int:
        """Rough token count (about 4 characters per token) for length filtering."""
        return (len(self.context) + len(self.question)) // 4


def clean_cell(cell: str) -> str:
    return re.sub(r"\s+", " ", str(cell)).strip()


def table_to_text(table: list[list[str]]) -> str:
    """Rows separated by newlines, cells by ' | '. Empty rows are dropped."""
    lines = []
    for row in table:
        cells = [clean_cell(c) for c in row]
        if any(cells):
            lines.append(" | ".join(cells))
    return "\n".join(lines)


def build_context(raw: dict) -> str:
    pre = " ".join(clean_cell(s) for s in raw.get("pre_text", []) if clean_cell(s) not in ("", "."))
    post = " ".join(clean_cell(s) for s in raw.get("post_text", []) if clean_cell(s) not in ("", "."))
    parts = [pre, "TABLE:\n" + table_to_text(raw.get("table", [])), post]
    return "\n\n".join(p for p in parts if p.strip())


def _gold_value(qa: dict) -> float | str:
    value = qa.get("exe_ans")
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip().lower()
    if text in ("yes", "no"):
        return text
    try:
        return float(text.replace(",", ""))
    except ValueError:
        return text


def to_example(raw: dict) -> Example | None:
    qa = raw.get("qa")
    if not qa or "question" not in qa:
        return None
    return Example(
        id=str(raw.get("id", qa.get("question")[:40])),
        question=clean_cell(qa["question"]),
        context=build_context(raw),
        gold=_gold_value(qa),
        gold_text=str(qa.get("answer", "")),
        program=str(qa.get("program", "")),
    )


def load_split(split: str, data_dir: Path | str = DATA_DIR, max_tokens: int | None = None) -> list[Example]:
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}")
    path = Path(data_dir) / f"{split}.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run: python scripts/download_data.py")
    raw = json.loads(path.read_text(encoding="utf-8"))
    examples = [e for e in (to_example(r) for r in raw) if e is not None]
    if max_tokens:
        examples = [e for e in examples if e.approx_tokens <= max_tokens]
    return examples
