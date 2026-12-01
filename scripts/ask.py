"""Ask the distilled model a question about your own report text, and get the calculated answer.

    python scripts/ask.py                                   # built-in example
    python scripts/ask.py --report my_report.txt --question "what was the percentage change in revenue?"
    python scripts/ask.py --report my_report.txt            # then type questions; empty line to quit

The report file is plain text: paste a paragraph and/or a table (one row per line, cells separated by |).
The model writes its reasoning and a CALC line; the safe calculator turns that into the answer.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from finqa.answers import parse_output  # noqa: E402
from finqa.llm import OllamaClient  # noqa: E402
from finqa.prompts import CALC_INSTRUCTIONS, SYSTEM  # noqa: E402

EXAMPLE_REPORT = """net revenue increased in 2015 , primarily due to higher retail electric prices .
TABLE:
 | 2015 | 2014
net revenue | $ 5829 | $ 5735
operating expenses | $ 4120 | $ 4302"""
EXAMPLE_QUESTION = "what was the percentage change in net revenue from 2014 to 2015?"


def ask(client: OllamaClient, report: str, question: str) -> None:
    user = f"REPORT EXTRACT:\n{report}\n\nQUESTION: {question}\n\n{CALC_INSTRUCTIONS}"
    reply = client.chat([{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}])
    print("\n--- model ---")
    print(reply.text.strip())
    parsed = parse_output(reply.text)
    print("--- answer ---")
    if parsed.value is None:
        print(f"Could not calculate ({parsed.error or 'no CALC line'})")
    elif isinstance(parsed.value, str):
        print(parsed.value)
    else:
        v = parsed.value
        print(f"{v:,.4f}" + (f"   (as a percentage: {v * 100:.2f}%)" if abs(v) < 10 else ""))
    print(f"({reply.output_tokens} tokens, {reply.tokens_per_second:.0f} tok/s)\n")


def main() -> None:
    p = argparse.ArgumentParser(description="Ask the distilled FinQA model a question")
    p.add_argument("--model", default="qwen2.5-3b-finqa")
    p.add_argument("--report", help="text file with the report extract (paragraphs and/or a table)")
    p.add_argument("--question")
    a = p.parse_args()

    client = OllamaClient(a.model)
    report = Path(a.report).read_text(encoding="utf-8") if a.report else EXAMPLE_REPORT
    if a.question or not a.report:
        if not a.report:
            print("Using the built-in example report:\n" + EXAMPLE_REPORT)
        ask(client, report, a.question or EXAMPLE_QUESTION)
        return
    while True:
        q = input("Question (empty to quit): ").strip()
        if not q:
            break
        ask(client, report, q)


if __name__ == "__main__":
    main()