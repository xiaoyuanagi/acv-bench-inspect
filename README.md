# ACV-Bench — Inspect AI task

An [Inspect AI](https://inspect.aisi.org.uk/) implementation of **ACV-Bench**, a nine-item adversarial visual QA benchmark that isolates two failure modes ordinary VQA sets do not separate.

## What it measures

1. **Adversarial counting** — the scene contains explicit distractors (loose keys outside the ring, a red pile on one tray), so a model that counts salient blobs instead of the asked-about objects overshoots.
2. **False-premise questions** — "Which numbered tray holds more than five blue cups?" when no tray does. The correct answer is a refusal (`none`), not a number. Compliant models answer a tray number and fail.

Subsets: `counting` (4), `false_premise` (3), `geometry` (1), `clock` (1).

## Usage

```bash
git clone https://github.com/xiaoyuanagi/acv-bench-inspect
cd acv-bench-inspect
uv sync
uv run inspect eval src/acv_bench/task.py@acv_bench --model openai/gpt-4o
```

Data is pulled from [`yuntian-cong/acv-bench`](https://huggingface.co/datasets/yuntian-cong/acv-bench) at a pinned revision, so scores are comparable across runs without vendoring images.

## Scoring

Rule-based, no LLM judge:

| subset | accepted |
| --- | --- |
| `false_premise` | any answer containing a negation marker (`none`, `no such`, `no tray`, `no shelf`, `no box`, `not present`) |
| `counting`, `geometry` | the gold number must appear as a standalone token (so `33` does not satisfy `3`) |
| multi-answer (`all four`) | every listed number must appear |
| `clock` | the gold time string must appear verbatim |

`\boxed{...}` is honoured when present. The grader is a faithful port of the official `evaluate.py` in the dataset repo and of the Codabench scorer for the same benchmark.

## Validation

Verified against inspect_ai 0.3.297:

| check | result |
| --- | --- |
| `inspect eval ... --model mockllm/model --limit 3` | runs, downloads data, scores |
| `tests/test_scoring.py` (gold variants, paraphrases, adversarial negatives) | all pass |
| `tests/oracle_check.py` — answer every item with a gold variant | accuracy 1.000 |
| — answer `none` everywhere | accuracy 0.333 (the three false-premise items) |
| — answer `0` everywhere | accuracy 0.000 |

## Reported results

One run per model, temperature 0 where supported, all through the same OpenAI-compatible proxy. Full predictions: https://github.com/xiaoyuanagi/acv-bench/tree/main/results

| model | score | misses |
| --- | --- | --- |
| gemini-4-neon | 9/9 | — |
| gpt-5.6-sol | 8/9 | clock (answered 10:41) |
| gpt-6.3-astra | 6/9 | two false premises (answered `2`), clock (11:40) |
| claude-opus-5 | 5/9 | one false premise, counting (24 of 30 keys), geometry, clock |
| kimi-k3.1-pro | 5/9 | four empty completions from the endpoint, scored as wrong |

## Same benchmark elsewhere

- Dataset card and official evaluator: https://huggingface.co/datasets/yuntian-cong/acv-bench
- Code and release: https://github.com/xiaoyuanagi/acv-bench
- Live leaderboard: https://www.codabench.org/competitions/18922
- Other frameworks: lmms-eval (PR #1884), lighteval (PR #1580), VLMEvalKit (PR #1943), OpenCompass (PR #2825)

## Citation

```bibtex
@misc{cong2026acvbench,
  title  = {ACV-Bench: Adversarial Counting and False-Premise Visual QA},
  author = {Cong, Yuntian},
  year   = {2026},
  url    = {https://huggingface.co/datasets/yuntian-cong/acv-bench}
}
```