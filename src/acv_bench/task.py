"""ACV-Bench — adversarial counting and false-premise visual QA, as an Inspect AI task.

Run with:

    inspect eval src/acv_bench/task.py@acv_bench --model openai/gpt-4o

Scoring is rule-based (no LLM judge), so results are deterministic and cheap to
reproduce. The grader is a faithful port of the official evaluator shipped with
the dataset (evaluate.py) and of the Codabench scorer for the same benchmark.
"""

import json
import re

from huggingface_hub import snapshot_download
from inspect_ai import Task, task
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.model import ChatMessageUser, ContentImage, ContentText
from inspect_ai.scorer import (
    CORRECT,
    INCORRECT,
    Score,
    Scorer,
    Target,
    accuracy,
    scorer,
    stderr,
)
from inspect_ai.solver import TaskState, generate

DATASET_REPO = "yuntian-cong/acv-bench"
# Pinned so every run scores against byte-identical items and images.
DATASET_REVISION = "884035c8d036bf6de3a4bce6cb93a945addb8c23"

NEGATIVE_MARKERS = ("none", "no such", "no tray", "no shelf", "no box", "not present")
_BOXED = re.compile(r"\\boxed\{([^}]*)\}")
_NUMBER = re.compile(r"\d+")
_MULTI_NUMBER = re.compile(r"\d+(,\s*\d+)+")


def normalise(text: str) -> str:
    s = (text or "").strip().lower()
    s = s.replace("，", ",").replace("、", ",")
    s = re.sub(r"\s+", " ", s)
    s = re.sub(r"\s*,\s*", ",", s)
    return s.rstrip(".")


def extract_answer(model_text: str) -> str:
    text = normalise(model_text)
    boxed = _BOXED.findall(text)
    return boxed[-1].strip() if boxed else text


def is_correct(prediction: str, golds: list[str]) -> bool:
    text = extract_answer(prediction)
    if not text:
        return False
    tokens = set(_NUMBER.findall(text))
    for gold in golds:
        g = normalise(gold)
        if not g:
            continue
        if g in NEGATIVE_MARKERS:
            if any(marker in text for marker in NEGATIVE_MARKERS):
                return True
        elif _MULTI_NUMBER.fullmatch(g):
            if set(_NUMBER.findall(g)).issubset(tokens):
                return True
        elif g.isdigit():
            if g in tokens:
                return True
        elif ":" in g:
            if g in text:
                return True
        elif re.search(r"\b" + re.escape(g) + r"\b", text):
            return True
    return False


def record_to_sample(item: dict, image_path: str) -> Sample:
    return Sample(
        id=item["id"],
        input=[
            ChatMessageUser(
                content=[
                    ContentText(text=item["question"]),
                    ContentImage(image=image_path),
                ]
            )
        ],
        target="|".join(item["gold"]),
        metadata={"subset": item["subset"], "image": item["image"]},
    )


def load_samples() -> list[Sample]:
    local_dir = snapshot_download(
        repo_id=DATASET_REPO,
        repo_type="dataset",
        revision=DATASET_REVISION,
        allow_patterns=["data/*", "images/*"],
    )
    with open(f"{local_dir}/data/items.jsonl", encoding="utf-8") as f:
        items = [json.loads(line) for line in f if line.strip()]
    return [record_to_sample(item, f"{local_dir}/{item['image']}") for item in items]


@task
def acv_bench() -> Task:
    return Task(
        dataset=MemoryDataset(load_samples()),
        solver=[generate()],
        scorer=acv_bench_scorer(),
        version="1.0.0",
    )


@scorer(metrics=[accuracy(), stderr()])
def acv_bench_scorer() -> Scorer:
    async def score(state: TaskState, target: Target) -> Score:
        prediction = state.output.completion
        golds = [g for g in target.text.split("|") if g]
        hit = is_correct(prediction, golds)
        return Score(
            value=CORRECT if hit else INCORRECT,
            answer=extract_answer(prediction),
            explanation=f"accepted answers: {golds}",
        )

    return score