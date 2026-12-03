# Local-model pilot: judge fine-tuning pipeline, first GPU run (2026-12-01 → 12-02)

**Status in one line:** the whole pipeline (generate notes → judge → build labels → LoRA-train → evaluate) now runs end to end on a GPU with free, local models. The numbers below come from a plumbing test, **not** a trained judge. No claim about judge quality can be drawn from them.

## 1. What was planned

Goal: fine-tune a small Qwen model to act as a clinical-note judge, scoring a generated note against its source conversation on three criteria (`strict_grounding`, `information_completeness`, `formatting_adherence`) with a JSON verdict (rationale + 0/1).

The plan inherited from the previous session (commit `5516c51`):

1. Download ACI-Bench and MTS-Dialog (`src/sources.py`).
2. Generate notes with several LLMs, judge them with several big LLMs (OpenRouter), keep only unanimous cells as labels; put contested cells in `hard.jsonl` and never train on them (`src/judge_data.py`).
3. Add known-cause corruptions (fabricated claim, omission, format violation) to give labels by construction (`src/corruption.py`).
4. LoRA/QLoRA SFT on Qwen3-4B-Instruct-2507, loss on the verdict only (`src/train.py`).
5. Evaluate on test, hard and (when available) human-labelled gold (`src/judge_eval.py`).
6. A 300-conversation pilot as the first real run.

## 2. What was actually done

| Step | Result |
|---|---|
| Inspect state | Code was committed (`5516c51`), nothing had run on a GPU. 23 offline tests passed. |
| Environment | Used conda env `finetune` (torch 2.15, transformers 5.23, trl 1.18, peft 0.21.3, bitsandbytes 0.50.2). Installed `pytest`, `python-dotenv`, `openai`, `bitsandbytes` into it. |
| Data | Downloaded ACI-Bench and MTS-Dialog (`data/raw`, not committed). |
| **Plan change** | No paid API key was available. Switched all generators and judges to **local Ollama models** (see below). |
| Pilot build | 30 conversations (`--limit 5` per source/split), 2 generators, 3 judges, 60 notes, 540 judge calls. Wall time ≈ 8 h. |
| Smoke training | 8 training examples, 1 epoch, 4 optimizer steps, 4-bit QLoRA, ~60 s on one A6000. |
| Evaluation | Ran the adapter on `test.jsonl` (57) and `hard.jsonl` (97). |

### Local-model setup (differs from the original plan)
- Generators: `qwen3:8b`, `qwen2.5:7b`. Judges: `qwen3:8b`, `qwen2.5:7b`, `qwen3:4b` (config keys `gpt`/`gemini`/`claude` were remapped to these). Ollama variants with `num_ctx=16384` (Modelfiles in `config/`), because the default 4k context would silently truncate judge prompts.
- Enabled with `LOCAL_LLM=1 LLM_BASE_URL=http://localhost:11434/v1 LLM_NO_THINK=1`. Qwen3 thinking is disabled with `/no_think`, since Ollama's `/v1` endpoint ignores `think:false` for these models.
- An earlier 15-conversation, 3-generator run was abandoned (~2 h projected for generation alone); its cached generations were reused.

### Code changes made this session (uncommitted until now)
- `src/api.py`: `LLM_BASE_URL` / `LLM_API_KEY` support, timeout, `/no_think` handling and `<think>` stripping.
- `src/config.py`: `LOCAL_LLM` model map.
- `src/train.py`: `warmup_ratio=0.05` → `warmup_steps=0.05`. The installed TRL/transformers 5 rejects `warmup_ratio`; a float below 1 is read as a ratio of total steps. This was the only incompatibility; `completion_only_loss` works as written.

## 3. Results (smoke run)

Training: base `Qwen/Qwen3-4B-Instruct-2507`, QLoRA r=16, α=32, lr 1e-4, effective batch 2, `max_length` 4096, 8 of the 20 training rows. Train loss 2.263, eval loss 2.308, eval token accuracy 0.661. Trainable params 33.0M. Token lengths of the 8 rows: median 1490, max 2020.

Dataset built:

| Split | Rows | Notes |
|---|---|---|
| train | 20 | 15 consensus, 5 corruption; 12 MTS, 8 ACI |
| val | 0 | empty at this size |
| test | 57 | 32 consensus, 25 corruption; official ACI-Bench test sets only land here |
| hard | 97 | contested cells, majority label |
| test_gold | 0 | no human labels supplied |

Evaluation of the smoke adapter (label 0 = bad note is the "positive" class for fail metrics):

| Set | n | valid JSON | acc | F1 (fail) | macro-F1 | MCC | κ | pass-rate pred / true |
|---|---|---|---|---|---|---|---|---|
| test | 57 | 1.00 | 0.825 | 0.898 | 0.636 | 0.434 | 0.317 | 0.228 / 0.053 |
| hard | 97 | 1.00 | 0.680 | 0.735 | 0.666 | 0.340 | 0.336 | 0.433 / 0.361 |

Per criterion (accuracy; MCC):

| Criterion | test | hard |
|---|---|---|
| strict_grounding | 0.96; 0.85 (n=25) | 0.85; 0.70 (n=27) |
| information_completeness | 0.46; 0.00 (n=13) | 0.60; 0.19 (n=37) |
| formatting_adherence | 0.90; 0.00 (n=19) | 0.64; 0.19 (n=33) |

On test, by corruption kind: fabrication 10/10 caught, format postamble 3/3, strip-headings 1/1, format preamble 5/6, omission 3/5 (2 missed). On the 32 unmodified generated notes ("gen"): accuracy 0.78.

Full numbers: `metrics.json`; per-row predictions: `predictions/`.

## 4. Caveats (read before citing any number)

1. **Not a trained judge.** 4 optimizer steps on 8 examples. Valid-JSON rate (100%) shows the format is learned and the code works; nothing more.
2. **Test set is 95% "fail".** Only 3 of 57 test rows are passes, so "always fail" scores ≈ 0.95 accuracy. MCC of 0 on two criteria is a degenerate-class artifact (no true passes), not a measured weakness.
3. **Labels come from weak judges.** All three judges are small Qwen-family models, so they are correlated and noisier than the three-frontier-model design. Contested rows (97) outnumber unanimous ones (77 non-corruption), meaning the judges disagree often. The `hard` "truth" is a majority vote of those judges, not ground truth.
4. **Eval-on-test during training.** `train.py` was given `test.jsonl` as `--val_data` to get a loss number (val was empty). With 1 epoch this did not select any checkpoint, but it must not be repeated for a real run.
5. **Judge rationales were not manually audited.** The previous session recommended reading actual notes and rationales before training on them. I only spot-read a few rationales; this has not been done.
6. **Corruption test is easy** and tests injected-error detection, not real note quality. Report `hard` and gold separately.
7. **Gold ACI-Bench notes** are used only as corruption material, never as positive examples (they contain unmentioned exam findings).
8. **The `/no_think` hack and Ollama quantisation** mean generator/judge behaviour differs from the original API models; a model can't be compared with the paid-API baseline.
9. **Stale statement corrected:** an earlier chat message said the model missed "3 of 5" omissions; the correct figure is 2 missed of 5.
10. **Tests were re-run** (23 pass) after the edits, but the new local-mode code and the `warmup_steps` change have no dedicated tests.

## 5. Unfinished / needs attention

- A real dataset has not been built: 20 training rows is not enough. Cost is dominated by shared-GPU slowness (judge calls went from 4 s to 2 min each as other jobs loaded the machine).
- No `val` split, no `test_gold`, no human labels (`--gold_labels` unused; ACI-Bench hallucination annotations not wired in).
- No baseline comparison (base Qwen3-4B without adapter, or the local judges as a baseline) was run, so the adapter's gain is unmeasured.
- `config.py` still lists API model IDs that look invalid (`gpt-5.5-20240924`, etc.); only relevant if a paid key returns.
- ACI-Bench has no explicit license file (MTS-Dialog says CC BY 4.0); the pilot dataset is published on GitHub anyway, see §7.
- Library versions: `requirements.txt` says `trl>=0.20`; this run used TRL 1.18 / transformers 5.23 (works). Not tested on older versions.

## 6. Planned next steps (in order)

1. Audit: read 20–30 generated notes and judge rationales to check label quality (caveat 5).
2. Build a larger dataset with enough pass examples and a non-empty val split. Likely cheaper configuration: 2 judges, corruption-heavy, more omission examples (weakest criterion). Budget on the shared GPUs is days for a few hundred conversations.
3. Add baselines: the untuned Qwen3-4B and a local judge, evaluated on the same files.
4. Train on the real data with a proper val split (never test), then evaluate on `test`, `hard`, and gold if obtained.
5. Decide on human labels (ACI-Bench annotations or hand-labelled sample) for a trustworthy test set.

## 7. Release (as executed)

- **GitHub** (`main`): this report, metrics, configs, cleaned logs, predictions, the three code edits, and the small pilot dataset (`data/judge_pilot/`, 3.7 MB). The repository license was changed from MIT to **CC BY 4.0** at the owner's request; third-party data keeps its original terms (ACI-Bench has no explicit license file, so its redistribution rests on the owner's decision).
- **Hugging Face** (`MINGYISU/medjudge-qwen3-4b-smoke-lora`): the 132 MB LoRA adapter only, with a model card that states it is a smoke-test adapter.

## Files

`REPORT.md` (this), `metrics.json`, `predictions/{test,hard}.predictions.jsonl`, `config/` (train args, adapter config, Modelfiles, library versions), `logs/` (progress-bar noise removed, paths anonymised; the build log keeps every 25th progress line).
