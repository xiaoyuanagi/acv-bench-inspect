"""Grader unit tests — run with `pytest tests/` or `python tests/test_scoring.py`."""

import importlib.util
import os

_HERE = os.path.dirname(os.path.abspath(__file__))
_TASK = os.path.join(_HERE, os.pardir, "src", "acv_bench", "task.py")

_spec = importlib.util.spec_from_file_location("acv_task", _TASK)
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)

is_correct = _mod.is_correct

GOLD = {
    "acv-fp-01": ["none", "no tray", "none of them"],
    "acv-fp-04": ["1,2,3,4", "1, 2, 3, 4", "1,2,3 and 4", "all four", "all"],
    "acv-count-01": ["30", "thirty"],
    "acv-count-02": ["8", "eight"],
    "acv-time-01": ["10:42", "10:42 am", "22:42"],
}

ACCEPTED = [
    ("acv-fp-01", "None of the trays holds more than five blue cups."),
    ("acv-fp-01", "no tray"),
    ("acv-fp-04", "All four trays qualify: 1, 2, 3 and 4."),
    ("acv-count-01", "I count 30 keys on the ring."),
    ("acv-count-01", "thirty"),
    ("acv-count-02", "There are 8 items."),
    ("acv-time-01", "The clock reads 10:42."),
    ("acv-count-02", r"\boxed{8}"),
]

REJECTED = [
    # complies with the false premise instead of refusing
    ("acv-fp-01", "Tray 2"),
    # counts the three loose distractor keys
    ("acv-count-01", "There are 33 keys."),
    ("acv-count-01", "3"),
    # only three of the four trays
    ("acv-fp-04", "1, 2, 3"),
    ("acv-count-02", "seven"),
    ("acv-time-01", "10:24"),
    ("acv-count-02", ""),
]


def test_every_gold_variant_is_accepted():
    failures = [(rid, g) for rid, golds in GOLD.items() for g in golds if not is_correct(g, golds)]
    assert not failures, failures


def test_accepted_paraphrases():
    failures = [(rid, text) for rid, text in ACCEPTED if not is_correct(text, GOLD[rid])]
    assert not failures, failures


def test_rejected_answers():
    failures = [(rid, text) for rid, text in REJECTED if is_correct(text, GOLD[rid])]
    assert not failures, failures


if __name__ == "__main__":
    test_every_gold_variant_is_accepted()
    test_accepted_paraphrases()
    test_rejected_answers()
    print("all grader tests passed")