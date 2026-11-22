"""Prompts. Every model in the project (teacher and students) gets exactly the same ones,
so comparisons are fair."""

from __future__ import annotations

from .data import Example

SYSTEM = (
    "You are a careful financial analyst. You answer questions about company annual reports "
    "using only the numbers given in the report extract."
)

# "calc": reasoning, then an expression that our code executes (the main method).
CALC_INSTRUCTIONS = """Answer the question using the report extract above.

1. In 2-5 short sentences, say which numbers you need and where they are (text or table row/column).
2. On the last line write exactly:
CALC: <arithmetic expression>

Rules for the CALC line:
- Use only numbers, + - * / and brackets. No words, units, $ or % signs.
- Copy numbers exactly as written in the report (drop thousands separators).
- For a percentage or percentage change, write the ratio, e.g. (5829 - 5735) / 5735.
- For a yes/no question, write a comparison, e.g. 5829 > 5735."""

# "direct": the model must give the final number itself (the baseline we expect to lose).
DIRECT_INSTRUCTIONS = """Answer the question using the report extract above.
Give only the final answer on one line, as:
ANSWER: <number, or yes/no>"""


def build_messages(ex: Example, mode: str = "calc") -> list[dict]:
    instructions = CALC_INSTRUCTIONS if mode == "calc" else DIRECT_INSTRUCTIONS
    user = f"REPORT EXTRACT:\n{ex.context}\n\nQUESTION: {ex.question}\n\n{instructions}"
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]
