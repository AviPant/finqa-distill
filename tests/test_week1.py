from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from finqa.answers import is_correct, parse_output  # noqa: E402
from finqa.calc import CalcError, safe_calc  # noqa: E402
from finqa.data import load_split, table_to_text, to_example  # noqa: E402
from finqa.evaluate import run  # noqa: E402
from finqa.prompts import build_messages  # noqa: E402

# Same shape as a FinQA record (numbers are made up).
RAW = {
    "id": "ACME/2019/page_42.pdf-1",
    "pre_text": ["operating expenses are summarised below .", "."],
    "post_text": ["amounts are in millions ."],
    "table": [["", "2019", "2018"], ["operating expenses", "$ 5,829", "$ 5,735"], ["", "", ""]],
    "qa": {"question": "what was the percentage change in operating expenses from 2018 to 2019?",
           "program": "subtract(5829, 5735), divide(#0, 5735)", "exe_ans": 0.01639, "answer": "1.6%"},
}


# ------------------------------------------------------------------ data
def test_table_and_context():
    assert table_to_text(RAW["table"]) == " | 2019 | 2018\noperating expenses | $ 5,829 | $ 5,735"
    ex = to_example(RAW)
    assert "TABLE:" in ex.context and "amounts are in millions" in ex.context
    assert ex.steps == 2 and ex.gold == pytest.approx(0.01639)


def test_yes_no_and_missing_qa():
    raw = dict(RAW, qa=dict(RAW["qa"], exe_ans="yes"))
    assert to_example(raw).gold == "yes"
    assert to_example({"id": "x"}) is None


def test_load_split_and_length_filter(tmp_path):
    (tmp_path / "dev.json").write_text(json.dumps([RAW, dict(RAW, id="long", pre_text=["word " * 20000])]))
    assert len(load_split("dev", tmp_path)) == 2
    assert [e.id for e in load_split("dev", tmp_path, max_tokens=3000)] == [RAW["id"]]


# ------------------------------------------------------------------ safe calculator
@pytest.mark.parametrize("expr,expected", [
    ("(5829 - 5735) / 5735", 0.016390584),
    ("5,829 - 5,735", 94.0),
    ("$1,200 * 3", 3600.0),
    ("-(2 + 3) * 4", -20.0),
    ("`10 / 4`", 2.5),
])
def test_calc_ok(expr, expected):
    assert safe_calc(expr) == pytest.approx(expected)


def test_calc_comparison():
    assert safe_calc("5829 > 5735") == "yes"
    assert safe_calc("5829 <= 5735") == "no"


@pytest.mark.parametrize("expr", [
    "__import__('os').system('echo hi')", "open('x')", "2 ** 1000", "a + 1", "1 / 0",
    "(1 > 0) + 1", "", "1" * 500, "[1, 2]",
])
def test_calc_rejects(expr):
    with pytest.raises(CalcError):
        safe_calc(expr)


# ------------------------------------------------------------------ answer checking
@pytest.mark.parametrize("pred,gold,ok", [
    (0.01639, 0.01639, True),
    (1.64, 0.01639, True),        # model gave percent, gold is a ratio
    (0.0164, 1.64, True),         # model gave ratio, gold is percent
    (1.6, 0.01639, False),        # rounded too much (2.4% off)
    (94.0, 94.4, True),           # within 1%
    (-0.0164, 0.0164, False),     # wrong sign
    ("yes", "yes", True),
    ("no", "yes", False),
    (None, 1.0, False),
    (0.0, 0.0, True),
])
def test_is_correct(pred, gold, ok):
    assert is_correct(pred, gold) is ok


def test_parse_output_prefers_last_calc():
    text = "Need opex for both years.\nCALC: (5829-5735)/5735\nOops, keep that.\n**CALC:** (5829 - 5735) / 5735"
    parsed = parse_output(text)
    assert parsed.source == "calc" and parsed.value == pytest.approx(0.01639, rel=1e-3)


@pytest.mark.parametrize("text", [
    "1. Find the numbers.\n2. CALC: 637 / 5.0",
    "- CALC: 637 / 5.0",
    "Steps done. CALC: 637 / 5.0",
])
def test_parse_output_finds_numbered_calc(text):
    parsed = parse_output(text)
    assert parsed.source == "calc" and parsed.value == pytest.approx(127.4)


def test_parse_output_fallbacks():
    assert parse_output("ANSWER: 1.6%").value == pytest.approx(1.6)
    assert parse_output("ANSWER: yes").value == "yes"
    assert parse_output("ANSWER: none of these").source == "none"
    assert parse_output("The change is about 94 million.").source == "last-number"
    bad = parse_output("CALC: revenue - costs")
    assert bad.value is None and bad.error


# ------------------------------------------------------------------ prompts and the evaluation loop
def test_prompts_are_identical_except_instructions():
    ex = to_example(RAW)
    calc, direct = build_messages(ex, "calc"), build_messages(ex, "direct")
    assert calc[0] == direct[0]
    assert "CALC:" in calc[1]["content"] and "ANSWER:" in direct[1]["content"]


@dataclass
class FakeReply:
    text: str
    output_tokens: int = 40
    seconds: float = 2.0

    @property
    def tokens_per_second(self):
        return 20.0


class FakeClient:
    def __init__(self):
        self.calls = 0

    def chat(self, messages):
        self.calls += 1
        return FakeReply("Opex 2019 and 2018 from the table.\nCALC: (5829 - 5735) / 5735")


def test_run_scores_and_resumes(tmp_path):
    examples = [to_example(RAW), to_example(dict(RAW, id="b", qa=dict(RAW["qa"], exe_ans=0.5)))]
    out = tmp_path / "r.jsonl"
    client = FakeClient()
    summary = run("fake", client, examples, out, verbose=False)
    assert summary["questions"] == 2 and summary["accuracy"] == 50.0
    assert summary["accuracy_by_steps"]["2"]["n"] == 2
    assert summary["tokens_per_second"] == 20.0

    run("fake", client, examples, out, verbose=False)      # second run: nothing new to ask
    assert client.calls == 2
    assert out.with_suffix(".summary.json").exists()
