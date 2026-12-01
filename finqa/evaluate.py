"""Run a model on a FinQA split and score it.

Examples:
    python -m finqa.evaluate --model qwen2.5:3b --split dev --limit 20
    python -m finqa.evaluate --model qwen2.5:32b --split dev --limit 200 --mode calc
    python -m finqa.evaluate --model qwen2.5:3b --mode direct --split dev --limit 200

Results are written one line per question (JSONL), so an interrupted run resumes where it
stopped. A summary JSON with accuracy, speed and per-step accuracy is written next to it.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Iterable, Protocol

from .answers import is_correct, parse_output, parse_output_lenient
from .data import Example, load_split
from .prompts import build_messages

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"


class ChatModel(Protocol):
    def chat(self, messages: list[dict]): ...


def run(model_name: str, client: ChatModel, examples: Iterable[Example], out_path: Path,
        mode: str = "calc", verbose: bool = True) -> dict:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done: dict[str, dict] = {}
    if out_path.exists():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                done[row["id"]] = row

    examples = list(examples)
    with out_path.open("a", encoding="utf-8") as f:
        for i, ex in enumerate(examples, 1):
            if ex.id in done:
                continue
            reply = client.chat(build_messages(ex, mode))
            parsed = parse_output(reply.text)
            lenient = parse_output_lenient(reply.text)
            row = {
                "id": ex.id, "question": ex.question, "steps": ex.steps, "approx_tokens": ex.approx_tokens,
                "gold": ex.gold, "gold_text": ex.gold_text, "program": ex.program,
                "prediction": parsed.value, "source": parsed.source, "expression": parsed.expression,
                "error": parsed.error, "correct": is_correct(parsed.value, ex.gold),
                "lenient_prediction": lenient.value, "lenient_correct": is_correct(lenient.value, ex.gold),
                "output": reply.text, "output_tokens": reply.output_tokens, "seconds": round(reply.seconds, 3),
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            done[ex.id] = row
            if verbose:
                mark = "✓" if row["correct"] else "✗"
                print(f"[{i}/{len(examples)}] {mark} pred={parsed.value!r} gold={ex.gold!r} ({reply.tokens_per_second:.1f} tok/s)")

    rows = [done[e.id] for e in examples if e.id in done]
    summary = summarise(model_name, mode, rows)
    out_path.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def summarise(model_name: str, mode: str, rows: list[dict]) -> dict:
    n = len(rows)
    by_steps: dict[str, list[bool]] = defaultdict(list)
    for r in rows:
        by_steps["3+" if r["steps"] >= 3 else str(r["steps"])].append(r["correct"])
    # Old result files have no lenient fields: fall back to the strict mark (rescore.py adds them).
    lenient = [r.get("lenient_correct", r["correct"]) for r in rows]
    tokens = sum(r["output_tokens"] for r in rows)
    seconds = sum(r["seconds"] for r in rows)
    return {
        "model": model_name,
        "mode": mode,
        "questions": n,
        "accuracy": round(100 * sum(r["correct"] for r in rows) / n, 2) if n else None,
        "lenient_accuracy": round(100 * sum(lenient) / n, 2) if n else None,
        "unparsed": sum(1 for r in rows if r["prediction"] is None),
        "unparsed_lenient": sum(1 for r in rows if r.get("lenient_prediction", r["prediction"]) is None),
        "accuracy_by_steps": {k: {"n": len(v), "accuracy": round(100 * sum(v) / len(v), 2)}
                              for k, v in sorted(by_steps.items())},
        "avg_output_tokens": round(tokens / n, 1) if n else None,
        "tokens_per_second": round(tokens / seconds, 2) if seconds else None,
    }


def main() -> None:
    from .llm import OllamaClient

    p = argparse.ArgumentParser(description="Evaluate an Ollama model on FinQA")
    p.add_argument("--model", required=True, help="Ollama model tag, e.g. qwen2.5:3b")
    p.add_argument("--split", default="dev", choices=["train", "dev", "test"])
    p.add_argument("--limit", type=int, default=50, help="number of questions (0 = all)")
    p.add_argument("--mode", default="calc", choices=["calc", "direct"])
    p.add_argument("--max-tokens", type=int, default=3000, help="skip examples longer than this (approx. tokens)")
    p.add_argument("--num-ctx", type=int, default=8192)
    p.add_argument("--host", default="http://127.0.0.1:11434")
    p.add_argument("--data-dir", default=None)
    p.add_argument("--out", default=None, help="results file (default: results/<split>_<model>_<mode>.jsonl)")
    p.add_argument("--quiet", action="store_true")
    a = p.parse_args()

    kwargs = {"data_dir": a.data_dir} if a.data_dir else {}
    examples = load_split(a.split, max_tokens=a.max_tokens, **kwargs)
    if a.limit:
        examples = examples[: a.limit]   # fixed order, so every model sees the same questions

    safe = re.sub(r"[^A-Za-z0-9._-]+", "-", a.model)
    out = Path(a.out) if a.out else RESULTS_DIR / f"{a.split}_{safe}_{a.mode}.jsonl"
    client = OllamaClient(a.model, host=a.host, num_ctx=a.num_ctx)

    start = time.time()
    summary = run(a.model, client, examples, out, a.mode, verbose=not a.quiet)
    print(json.dumps(summary, indent=2))
    print(f"Saved {out} ({time.time() - start:.0f}s)")


if __name__ == "__main__":
    main()