"""End-to-end check: replay fixed answers through the real generate() solver and scorer.

Run with `python tests/oracle_check.py` after `pip install -e .` (or with inspect_ai
importable). It answers every item with the first accepted gold answer, then with a
constant string, and checks the accuracy the real task reports.
"""

import importlib.util
import os
import sys

from inspect_ai import eval as inspect_eval
from inspect_ai.model import ModelOutput, get_model

_HERE = os.path.dirname(os.path.abspath(__file__))
_TASK = os.path.join(_HERE, os.pardir, "src", "acv_bench", "task.py")

spec = importlib.util.spec_from_file_location("acv_task", _TASK)
mod = importlib.util.module_from_spec(spec)
sys.modules["acv_task"] = mod
spec.loader.exec_module(mod)

samples = mod.load_samples()
print("samples:", len(samples), "| ids:", [s.id for s in samples])

scenarios = {
    "gold": ([s.target.split("|")[0] for s in samples], 1.0),
    "none": (["none"] * len(samples), 3 / 9),
    "zero": (["0"] * len(samples), 0.0),
}

for name, (answers, expected) in scenarios.items():
    outputs = [ModelOutput.from_content(model="mockllm", content=a) for a in answers]
    model = get_model("mockllm/model", custom_outputs=outputs)
    logs = inspect_eval(mod.acv_bench(), model=model, display="none")
    log = logs[0]
    assert log.status == "success", f"{name}: status={log.status} error={log.error}"
    acc = log.results.scores[0].metrics["accuracy"].value
    ok = abs(acc - expected) < 1e-6
    print(f"{name:5s} accuracy={acc:.6f} expected={expected:.6f} {'PASS' if ok else 'FAIL'}")