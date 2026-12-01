"""Re-mark saved results with the current parser and checker. No model calls needed.

    python scripts/rescore.py results/dev_qwen2.5-32b_calc.jsonl

Writes <name>.rescored.jsonl and <name>.rescored.summary.json, and prints which answers changed.
The summary includes lenient_accuracy (formatting slips such as "= 704.25" or "* 100%" repaired).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from finqa.answers import is_correct, parse_output, parse_output_lenient  # noqa: E402
from finqa.evaluate import summarise  # noqa: E402


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    path = Path(sys.argv[1])
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]

    changed = []
    for r in rows:
        parsed = parse_output(r["output"])
        correct = is_correct(parsed.value, r["gold"])
        if correct != r["correct"]:
            changed.append((r["question"], r["prediction"], parsed.value, r["gold"], correct))
        lenient = parse_output_lenient(r["output"])
        r.update(prediction=parsed.value, source=parsed.source, expression=parsed.expression,
                 error=parsed.error, correct=correct, lenient_prediction=lenient.value,
                 lenient_correct=is_correct(lenient.value, r["gold"]))

    out = path.with_name(path.stem.removesuffix(".rescored") + ".rescored.jsonl")
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    stem = path.stem.removesuffix(".rescored")
    model = stem.split("_")[1] if stem.startswith(("dev_", "test_", "train_")) else stem.split("_")[0]
    mode = "direct" if stem.endswith("direct") else "calc"
    summary = summarise(model, mode, rows)
    out.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    for q, old, new, gold, ok in changed:
        print(f"{'FIXED ' if ok else 'BROKEN'} {q[:70]}\n       was {old!r} -> now {new!r} (gold {gold!r})")
    print(f"\n{len(changed)} answer(s) changed.")
    print(json.dumps(summary, indent=2))
    print(f"Saved {out}")


if __name__ == "__main__":
    main()