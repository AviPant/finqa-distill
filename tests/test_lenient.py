from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from finqa.answers import is_correct, parse_output, parse_output_lenient, repair_expression  # noqa: E402
from finqa.evaluate import summarise  # noqa: E402


def test_repair_expression():
    assert repair_expression("(705.4 + 703.1) / 2 = 704.25") == "(705.4 + 703.1) / 2"
    assert repair_expression("(164 - 199) / 199 * 100%") == "(164 - 199) / 199 * 100"
    assert repair_expression("(21 million - 47 million) / 47 million") == "(21 - 47) / 47"
    assert repair_expression("57.7 million > 68.9 million") == "57.7 > 68.9"
    assert repair_expression("5829 >= 5735") == "5829 >= 5735"          # comparisons are kept


def test_lenient_fixes_what_strict_rejects():
    text = "Numbers from the table.\nCALC: (705.4 + 703.1) / 2 = 704.25"
    strict = parse_output(text)
    lenient = parse_output_lenient(text)
    assert strict.value is None and strict.error
    assert lenient.source == "calc-repaired"
    assert is_correct(lenient.value, 704.25)


def test_lenient_leaves_good_answers_alone():
    text = "CALC: (5829 - 5735) / 5735"
    assert parse_output_lenient(text) == parse_output(text)


def test_lenient_yes_no_with_units():
    assert parse_output_lenient("CALC: 57.7 million > 68.9 million").value == "no"


def test_lenient_still_fails_on_nonsense():
    assert parse_output_lenient("CALC: <arithmetic expression>").value is None
    lenient = parse_output_lenient("CALC: 19,397,34 + 19,371,41 = 3876875")
    assert lenient.value is None and "after repair" in lenient.error


def test_summary_has_both_metrics_and_reads_old_files():
    rows = [
        {"steps": 1, "correct": True, "prediction": 1.0, "lenient_correct": True, "lenient_prediction": 1.0,
         "output_tokens": 10, "seconds": 1.0},
        {"steps": 2, "correct": False, "prediction": None, "lenient_correct": True, "lenient_prediction": 2.0,
         "output_tokens": 10, "seconds": 1.0},
        {"steps": 3, "correct": False, "prediction": None, "output_tokens": 10, "seconds": 1.0},  # old row
    ]
    s = summarise("m", "calc", rows)
    assert s["accuracy"] == 33.33
    assert s["lenient_accuracy"] == 66.67
    assert s["unparsed"] == 2 and s["unparsed_lenient"] == 1
