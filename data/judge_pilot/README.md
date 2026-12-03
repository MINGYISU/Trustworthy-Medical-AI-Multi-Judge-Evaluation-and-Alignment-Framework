# judge_pilot: local-model pilot dataset (smoke-test scale)

Built 2026-12-02 with `python -m src.judge_data build --limit 5` using local Ollama models
(generators: qwen3:8b, qwen2.5:7b; judges: qwen3:8b, qwen2.5:7b, qwen3:4b). Not a real training set.
See `experiments/2026-12-02-local-pilot/REPORT.md` for caveats.

Rows: train 20, val 0, test 57, hard 97 (judges disagreed; majority label), test_gold 0.
Labels are from weak, correlated small judges or by corruption construction; they are not human labels.

Sources: ACI-Bench (no explicit license found; check before reuse) and MTS-Dialog (CC BY 4.0).
