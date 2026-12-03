# Trustworthy Medical AI: Multi-Judge Evaluation and Alignment Framework

## Central Idea

This project investigates how reliable supervision signals can be constructed for real-world AI tasks where ground-truth answers are unavailable. Instead of relying on a single model or evaluator, the framework uses multiple generator models to produce diverse candidate solutions and multiple specialized judge models to independently assess their quality. Through cross-model evaluation, agreement analysis, and ranking, the system identifies the most reliable candidate responses and evaluators. While consensus does not guarantee the discovery of a true gold answer, it provides a practical mechanism for approximating high-quality supervision in domains where objective ground truth is difficult or impossible to obtain.

## A specific example

We will use medical note generation as a concreate example. The goal is to ask a LLM to generate medical note summaries from a patient-docotor conversations, with strict rules and guidelines applied, controlling what and how the LLM should generate the outputs. 

## Background

Medical note generation systems are increasingly used to convert patient-provider conversations into structured clinical documentation. However, these systems introduce safety risks including hallucinated medical information, omission of critical patient details, and formatting inconsistencies that may impact downstream clinical workflows.

## Evaluation System Details

This project presents an evaluation framework for assessing the reliability and safety of AI medical note generators. The framework focuses on three key dimensions:

- **Grounding and Hallucination Detection** — ensuring generated notes contain only information supported by the original conversation.
- **Information Extraction Completeness** — measuring whether clinically relevant information is preserved.
- **Documentation Compliance** — verifying adherence to required note structures and formatting standards.
- You may also add your own dimensions if you think they are important! Customize it in `src/evaluator.py`

We will choose a set of generator models to produce medical notes from clicinal conversation inputs, and then use closed-weights LLM-based judges to evaluate the generated notes across the above dimensions. The evaluation results will be analyzed to identify the most reliable **generator** and **judge models**, and to understand the strengths and weaknesses of different approaches.

The framework supports automated evaluation using multiple LLM-based judges and can be used to benchmark medical note generation systems across diverse clinical conversations.

## How to run

1. - Configure your API keys in '.env' file
    - install dependencies with `pip install -r requirements.txt`.
    - Python 3.10+ is required.
    - Nvidia GPU is needed for fine-tuning or running generators locally, but not required. The evaluation framework can run with all API-based models as generators and judges, without needing to run any model locally.

2. Score your inputs. This is the whole pipeline (generate notes, judge them on every criterion, collect score sheets):

```python
from src import evaluate

sheets = evaluate(msgs)                       # msgs: a str, a dict, or a list of them
sheets = evaluate(msgs, notes=notes)          # already have notes? judge them, skip generation
sheets = evaluate(msgs,
                  generators={"Qwen-3": "qwen/qwen3-235b-a22b-thinking-2507"},   # any OpenAI-compatible model path
                  judges={"GPT": "openai/...", "my-judge": my_callable},         # or a callable: prompt -> str
                  criteria=EVALUATORS)        # {name: prompt template}; add your own dimensions

sheets[0]                 # one score sheet: judge x generator x criterion
sheets.to_df()            # long table: id, judge, generator, criterion, score, rationale
sheets.to_jsonl("score_sheets.jsonl")
```

   - An input is a conversation string (default guidelines from `src/config.py` are applied), `{"system": ..., "user": ...}`, or `{"conversation": [{"role", "content"}, ...]}` (see `data/input.jsonl`).
   - Defaults for generators/judges live in `src/config.py`; the three criteria (grounding, completeness, formatting) live in `src/evaluator.py`.
   - Calls run concurrently and are cached in `.cache/medjudge/`, so reruns and crashes are cheap. Unparseable judge replies are kept as `score=None`.
   - See the [documentation](documentation/instructions.ipynb) for the workflow step by step.

3. Analyze the scores. Under the hood the sheets form a 4D array with axes `(inputs, judges, generators, criteria)` (`sheets.to_array()`), which `JudgeGeneratorScorer` ranks:

```python
result = sheets.select(eval_weights=[2.0, 1.0, 1.0])   # hallucination weighted twice

result.best_judge                      # 'Claude-3.5'
result.best_generator                  # 'Qwen-2.5'       (highest mean)
result.best_generator_balanced         # 'DS-R1'          (strongest weakest link)
result.best_generator_per_evaluator    # {'strict_grounding': 'Qwen-2.5', ...}
result.judge_ranking                   # pd.DataFrame with all 4 signals
result.generator_ranking               # pd.DataFrame with per-eval scores
result.judge_weights                   # {'Claude-3.5': 0.502, 'Gemini-Flash': 0.0, ...}
result.summary()                       # compact human-readable printout
```

   Run the tests with `python -m pytest tests`.

## Alignment with the best generator/judge

After determining the best generator and judge, you can use their outputs to train a smaller instruction-following model with RLHF.

I fine-tuned a Qwen3-4B-Instruct model with LoRA on the generated data with the best generator and judge. The training results and analysis will be released soon.

`src/train.py` is a general prompt/completion LoRA SFT script. Give it jsonl records with `prompt` and `completion` chat messages (the format `judge_data` writes), for example:

```bash
python -m src.train --train_data your_train.jsonl --val_data your_val.jsonl --output_dir ./fine_tuned_model --model_id Qwen/Qwen3-4B-Instruct-2507
```

## Training a Qwen judge (distilling the multi-judge panel)

The panel of big API judges is accurate but slow and costly. This part trains a small Qwen model to reproduce its verdicts, so it can score notes alone. Labels come from two sources: **consensus** (cells where the judges unanimously agree) and **corruption** (notes broken in one known way, so the failing criterion is known by construction). Contested cells are held out for evaluation and never used for training. Splits are by conversation, and the official test sets of the source corpora only land in the test file.

```bash
# 1. data: ACI-Bench + MTS-Dialog (check their licenses), then build labelled records
python -m src.judge_data download --data_dir data/raw
python -m src.judge_data build --data_dir data/raw --out_dir data/judge_sft --limit 40 --dry_run   # prints the API-call budget
python -m src.judge_data build --data_dir data/raw --out_dir data/judge_sft --limit 300 --balance
#    -> train/val/test/hard.jsonl (+ score_sheets.jsonl, reusable); add --gold_labels human.jsonl for test_gold.jsonl

# 2. train (CUDA GPU; QLoRA by default). --check_only validates data + token lengths without a GPU
python -m src.train --train_data data/judge_sft/train.jsonl --val_data data/judge_sft/val.jsonl --output_dir ./qwen-judge

# 3. evaluate the student, and the big judges as a baseline, on the same held-out records
python -m src.judge_eval --test data/judge_sft/test.jsonl data/judge_sft/hard.jsonl --base_model Qwen/Qwen3-4B-Instruct-2507 --adapter ./qwen-judge --out results/qwen_ft
python -m src.judge_eval --test data/judge_sft/test.jsonl data/judge_sft/hard.jsonl --baseline_model gpt --out results/gpt
```

Then use it like any other judge:

```python
from src import evaluate
from src.judge_eval import HFJudge                    # or OpenAICompatJudge for a vLLM/Ollama server
sheets = evaluate(msgs, judges={"qwen-ft": HFJudge("Qwen/Qwen3-4B-Instruct-2507", adapter="./qwen-judge")})
```

Caveats: gold notes in ACI-Bench are not guaranteed to be grounded in the dialogue, so they are never used as positive examples, only corrupted. Corruption-based failures are easier than real generator errors, so report metrics on `hard.jsonl` and `test_gold.jsonl` as well, not just the synthetic test. Training is untested on a GPU so far.

This framework can also extend to a broader range of medical AI evaluation scenarios, such as medical question answering, diagnosis prediction, and treatment recommendation. By systematically evaluating the reliability and safety of medical AI systems, we can identify their limitations and guide future improvements to ensure they provide trustworthy support in clinical practice.

## Future steps

- We will soon release a set of example data and evaluation results. Stay tuned!
- In addition to just quantitative analysis, we will soon enable qualitative analysis of the evaluation results, to provide more detailed insights into why the judges prefer certain generators over others, and to identify specific strengths and weaknesses of different approaches. This can inform future improvements in model design and training.

## License

This repository is licensed under [Creative Commons Attribution 4.0 International (CC BY 4.0)](LICENSE).

Note: the license covers this repository's own code, documentation and results. It does not
re-license third-party material. `data/judge_pilot/` contains conversation text derived from
[ACI-Bench](https://github.com/wyim/aci-bench) (no explicit license file found) and
[MTS-Dialog](https://github.com/abachaa/MTS-Dialog) (CC BY 4.0), plus model-generated notes and
judgements; those parts remain subject to their original terms. Creative Commons does not recommend
CC licenses for software; the previous MIT license applied to commits up to `5516c51`.
