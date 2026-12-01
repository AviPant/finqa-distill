"""Read the model's answer and decide whether it is right.

FinQA stores the executed result of the gold program (exe_ans). A percentage question
can have exe_ans 0.0164 while a person writes 1.64 or 1.6%, so a prediction counts as
correct if it matches the gold value directly or after scaling by 100.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

from .calc import CalcError, safe_calc

REL_TOL = 0.01     # 1% relative tolerance covers rounding in the report numbers
ABS_TOL = 1e-4

# Found anywhere on a line, so "2. CALC: ...", "- CALC: ..." and "**CALC:** ..." all work.
_CALC_LINE = re.compile(r"\bCALC\s*\**\s*:\s*\**\s*(.+?)\s*\**\s*$", re.IGNORECASE | re.MULTILINE)
_ANSWER_LINE = re.compile(r"\bANSWER\s*\**\s*:\s*\**\s*(.+?)\s*\**\s*$", re.IGNORECASE | re.MULTILINE)
_NUMBER = re.compile(r"-?\d[\d,]*\.?\d*(?:e-?\d+)?")

# Lenient scoring: undo common formatting slips in a CALC line that the strict parser rejects.
_TRAILING_RESULT = re.compile(r"(?<![<>=!])=(?!=).*$")          # "(a + b) / 2 = 704.25" -> "(a + b) / 2"
_UNIT_WORDS = re.compile(r"\b(?:million|billion|thousand|mn|bn)s?\b", re.IGNORECASE)
_PERCENT = re.compile(r"(?<=[\d)])\s*%")                          # "* 100%" -> "* 100"


@dataclass
class Parsed:
    value: float | str | None   # None when nothing usable was found
    source: str                 # "calc", "answer", "last-number" or "none"
    expression: str = ""
    error: str = ""


def parse_number(text: str) -> float | str | None:
    t = text.strip().lower().strip("`*. ")
    word = re.match(r"(yes|no)\b", t)
    if word:
        return word.group(1)
    match = _NUMBER.search(t.replace("$", ""))
    if not match:
        return None
    try:
        value = float(match.group().replace(",", ""))
    except ValueError:
        return None
    return value


def parse_output(text: str) -> Parsed:
    """Prefer the last CALC line (executed safely), then an ANSWER line, then the last number."""
    calcs = _CALC_LINE.findall(text or "")
    if calcs:
        expr = calcs[-1].strip()
        try:
            return Parsed(safe_calc(expr), "calc", expr)
        except CalcError as exc:
            return Parsed(None, "calc", expr, str(exc))
    answers = _ANSWER_LINE.findall(text or "")
    if answers:
        value = parse_number(answers[-1])
        return Parsed(value, "answer" if value is not None else "none")
    numbers = _NUMBER.findall(text or "")
    if numbers:
        value = parse_number(numbers[-1])
        if value is not None:
            return Parsed(value, "last-number")
    return Parsed(None, "none")


def repair_expression(expr: str) -> str:
    """Remove a trailing "= result", unit words and % signs. Returns "" if nothing is left."""
    expr = _TRAILING_RESULT.sub("", expr)
    expr = _UNIT_WORDS.sub("", expr)
    expr = _PERCENT.sub("", expr)
    expr = " ".join(expr.split())
    return expr.replace("( ", "(").replace(" )", ")")


def parse_output_lenient(text: str) -> Parsed:
    """Like parse_output, but a CALC line that fails is retried once after repair_expression.

    Used as a second metric only: the gap between strict and lenient accuracy shows how much
    of a model's error is formatting rather than reasoning.
    """
    parsed = parse_output(text)
    if parsed.source != "calc" or parsed.value is not None:
        return parsed
    repaired = repair_expression(parsed.expression)
    if not repaired or repaired == parsed.expression:
        return parsed
    try:
        return Parsed(safe_calc(repaired), "calc-repaired", repaired)
    except CalcError as exc:
        return Parsed(None, "calc", parsed.expression, f"{parsed.error}; after repair: {exc}")


def _close(a: float, b: float) -> bool:
    return math.isclose(a, b, rel_tol=REL_TOL, abs_tol=ABS_TOL)


def is_correct(predicted: float | str | None, gold: float | str) -> bool:
    if predicted is None:
        return False
    if isinstance(gold, str) or isinstance(predicted, str):
        return str(predicted).strip().lower() == str(gold).strip().lower()
    if not math.isfinite(predicted):
        return False
    # Same value, or the same value written as a percentage instead of a ratio (either way round).
    return _close(predicted, gold) or _close(predicted, gold * 100) or _close(predicted * 100, gold)