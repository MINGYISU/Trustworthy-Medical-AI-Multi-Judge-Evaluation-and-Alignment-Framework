"""Run a judge on labelled records and measure it; also the judge backends themselves.

Backends (all "structured judges": ``.structured = True``, ``.judge(criterion, model_input, note) -> str``),
so they plug straight into ``evaluate(msgs, judges={"qwen-ft": judge})``:

    HFJudge             local Qwen (+ optional LoRA adapter), needs torch + a GPU
    OpenAICompatJudge   the same model served by vLLM / SGLang / Ollama (OpenAI-compatible API)
    FullPromptJudge     any prompt->str model using the repo's long evaluator templates
                        (the baseline: how well do the big API judges do on the same records?)

CLI (score a held-out file; writes metrics + per-example predictions):

    python -m src.judge_eval --test data/judge_sft/test.jsonl data/judge_sft/hard.jsonl \\
        --base_model Qwen/Qwen3-4B-Instruct-2507 --adapter ./qwen-judge --out results/qwen_ft
    python -m src.judge_eval --test data/judge_sft/test.jsonl --baseline_model gpt --out results/gpt
    python -m src.judge_eval --test data/judge_sft/test.jsonl --endpoint http://localhost:8000/v1 --model qwen-judge

Metrics are computed on the "fail" class (label 0) because catching bad notes is the point:
accuracy, precision/recall/F1 of fail, macro-F1, MCC, Cohen's kappa, predicted vs true pass-rate,
and JSON-validity rate. Invalid replies count as wrong in ``acc_strict``.
"""

from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict
from typing import Callable, Optional

import numpy as np

from . import api
from .evaluator import EVALUATORS, render_evaluator
from .judge_data import judge_messages
from .pipeline import ScoreSheets, parse_judgement


# ---------------------------------------------------------------------------
# Judge backends
# ---------------------------------------------------------------------------

class BaseJudge:
    structured = True

    def judge(self, criterion: str, model_input: str, note: str) -> Optional[str]:
        return self.judge_many([(criterion, model_input, note)])[0]

    def judge_many(self, items: list[tuple]) -> list[Optional[str]]:
        return [self.judge(*it) for it in items]


class FullPromptJudge(BaseJudge):
    """Baseline: a ``prompt -> str`` model driven by the long evaluator templates."""

    def __init__(self, call: Callable[[str], Optional[str]], templates: Optional[dict] = None):
        self.call, self.templates = call, templates or EVALUATORS

    def judge(self, criterion, model_input, note):
        return self.call(render_evaluator(self.templates[criterion], model_input, note))


class OpenAICompatJudge(BaseJudge):
    """The fine-tuned model behind an OpenAI-compatible server (e.g. ``vllm serve``)."""

    def __init__(self, base_url: str, model: str, api_key: Optional[str] = None,
                 max_tokens: int = 400, max_workers: int = 8):
        from openai import OpenAI
        self.client = OpenAI(base_url=base_url, api_key=api_key or os.getenv("OPENAI_API_KEY") or "EMPTY")
        self.model, self.max_tokens, self.max_workers = model, max_tokens, max_workers

    def judge(self, criterion, model_input, note):
        try:
            r = self.client.chat.completions.create(
                model=self.model, messages=judge_messages(criterion, model_input, note),
                temperature=0, max_tokens=self.max_tokens)
            return r.choices[0].message.content
        except Exception as e:  # keep one bad request from killing a long run
            api.prRed(f"judge request failed: {e}")
            return None

    def judge_many(self, items):
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(self.max_workers) as ex:
            return list(ex.map(lambda it: self.judge(*it), items))


def make_openai_compatible_judge(base_url: str, model: str, **kw) -> OpenAICompatJudge:
    return OpenAICompatJudge(base_url, model, **kw)


class HFJudge(BaseJudge):
    """Local transformers inference, optionally with a LoRA adapter from ``src.train``."""

    def __init__(self, base_model: str = "Qwen/Qwen3-4B-Instruct-2507", adapter: Optional[str] = None,
                 batch_size: int = 4, max_new_tokens: int = 400, max_input_tokens: int = 8192):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(adapter or base_model, trust_remote_code=True)
        self.tok.padding_side = "left"
        self.tok.pad_token = self.tok.pad_token or self.tok.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(
            base_model, torch_dtype=torch.bfloat16, device_map="auto", trust_remote_code=True)
        if adapter:
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model, adapter)
        self.model.eval()
        self.batch_size, self.max_new_tokens, self.max_input_tokens = batch_size, max_new_tokens, max_input_tokens

    def judge_many(self, items):
        torch, out = self.torch, [None] * len(items)
        texts = [self.tok.apply_chat_template(judge_messages(*it), tokenize=False, add_generation_prompt=True)
                 for it in items]
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))  # length-bucket to limit padding
        for s in range(0, len(order), self.batch_size):
            idx = order[s:s + self.batch_size]
            enc = self.tok([texts[i] for i in idx], return_tensors="pt", padding=True, add_special_tokens=False,
                           truncation=True, max_length=self.max_input_tokens).to(self.model.device)
            with torch.no_grad():
                gen = self.model.generate(**enc, max_new_tokens=self.max_new_tokens, do_sample=False,
                                          pad_token_id=self.tok.pad_token_id)
            for row, i in zip(gen, idx):
                out[i] = self.tok.decode(row[enc["input_ids"].shape[-1]:], skip_special_tokens=True).strip()
        return out


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def binary_metrics(y_true, y_pred) -> dict:
    """``y_pred`` may contain None (invalid reply); those are excluded from the
    classification metrics and counted wrong in ``acc_strict``."""
    yt, yp = list(y_true), list(y_pred)
    n = len(yt)
    if n == 0:
        return {"n": 0}
    valid = [(t, p) for t, p in zip(yt, yp) if p is not None]
    out = {"n": n, "valid_rate": len(valid) / n,
           "acc_strict": sum(t == p for t, p in valid) / n}
    if not valid:
        return out
    t = np.array([v[0] for v in valid])
    p = np.array([v[1] for v in valid])
    tp0, fp0 = int(((p == 0) & (t == 0)).sum()), int(((p == 0) & (t == 1)).sum())   # "fail" = positive class
    fn0, tn0 = int(((p == 1) & (t == 0)).sum()), int(((p == 1) & (t == 1)).sum())
    prec0 = tp0 / (tp0 + fp0) if tp0 + fp0 else 0.0
    rec0 = tp0 / (tp0 + fn0) if tp0 + fn0 else 0.0
    f1_0 = 2 * prec0 * rec0 / (prec0 + rec0) if prec0 + rec0 else 0.0
    prec1 = tn0 / (tn0 + fn0) if tn0 + fn0 else 0.0
    rec1 = tn0 / (tn0 + fp0) if tn0 + fp0 else 0.0
    f1_1 = 2 * prec1 * rec1 / (prec1 + rec1) if prec1 + rec1 else 0.0
    m = len(valid)
    denom = np.sqrt(float((tp0 + fp0) * (tp0 + fn0) * (tn0 + fp0) * (tn0 + fn0)))
    mcc = (tp0 * tn0 - fp0 * fn0) / denom if denom else 0.0
    po = (tp0 + tn0) / m
    pe = ((tp0 + fp0) * (tp0 + fn0) + (tn0 + fn0) * (tn0 + fp0)) / (m * m)
    kappa = (po - pe) / (1 - pe) if pe < 1 else 0.0
    out.update(acc=po, precision_fail=prec0, recall_fail=rec0, f1_fail=f1_0, f1_macro=(f1_0 + f1_1) / 2,
               mcc=float(mcc), kappa=float(kappa), pass_rate_pred=float((p == 1).mean()),
               pass_rate_true=float((t == 1).mean()))
    return out


def _group(preds: list[dict], key: str) -> dict:
    g = defaultdict(list)
    for r in preds:
        g[r[key]].append(r)
    return {k: binary_metrics([x["label"] for x in v], [x["pred"] for x in v]) for k, v in sorted(g.items())}


def evaluate_judge(judge: BaseJudge, records: list[dict]) -> tuple[dict, list[dict]]:
    """Run ``judge`` on records (as written by judge_data). Returns (report, per-example predictions)."""
    replies = judge.judge_many([(r["criterion"], r["model_input"], r["note"]) for r in records])
    preds = []
    for r, reply in zip(records, replies):
        score, rationale = parse_judgement(reply)
        preds.append({"conversation_id": r["conversation_id"], "criterion": r["criterion"], "label": r["label"],
                      "label_source": r["label_source"], "kind": r["kind"].split(":")[0] if r["kind"] else "",
                      "pred": score, "pred_rationale": rationale, "raw": reply})
    report = {
        "overall": binary_metrics([p["label"] for p in preds], [p["pred"] for p in preds]),
        "by_criterion": _group(preds, "criterion"),
        "by_label_source": _group(preds, "label_source"),
        "by_kind": _group(preds, "kind"),
    }
    return report, preds


# ---------------------------------------------------------------------------
# Does the student rank generators like the big judges?
# ---------------------------------------------------------------------------

def kendall_tau(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    n, s = len(a), 0
    for i in range(n):
        for j in range(i + 1, n):
            s += np.sign(a[i] - a[j]) * np.sign(b[i] - b[j])
    return float(s / (n * (n - 1) / 2)) if n > 1 else float("nan")


def generator_rank_agreement(reference: ScoreSheets, other: ScoreSheets) -> dict:
    """Kendall tau between the per-generator mean pass rates of two ScoreSheets covering the same
    generators (e.g. big-judge ensemble vs. the fine-tuned judge on the same notes)."""
    gens = [g for g in reference.generators if g in other.generators]
    ref = reference.to_array()
    oth = other.to_array()
    ri = [reference.generators.index(g) for g in gens]
    oi = [other.generators.index(g) for g in gens]
    ref_m = ref.mean(axis=(0, 1, 3))[ri]
    oth_m = oth.mean(axis=(0, 1, 3))[oi]
    return {"generators": gens, "reference": ref_m.tolist(), "other": oth_m.tolist(),
            "kendall_tau": kendall_tau(ref_m, oth_m)}


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _fmt(m: dict) -> str:
    if not m.get("n"):
        return "n=0"
    keys = ("n", "valid_rate", "acc", "f1_fail", "f1_macro", "mcc", "kappa", "pass_rate_pred", "pass_rate_true")
    return "  ".join(f"{k}={m[k]:.3f}" if isinstance(m.get(k), float) else f"{k}={m.get(k)}" for k in keys if k in m)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--test", nargs="+", required=True, help="jsonl files from judge_data (test/hard/test_gold)")
    ap.add_argument("--out", default="results/judge_eval", help="output directory")
    ap.add_argument("--limit", type=int, default=None)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--base_model", help="local HF model id/path (add --adapter for the fine-tuned LoRA)")
    g.add_argument("--endpoint", help="OpenAI-compatible base URL serving the fine-tuned judge")
    g.add_argument("--baseline_model", help="config.MODELS key or model path: big judge with the long prompts")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--model", default=None, help="served model name for --endpoint")
    ap.add_argument("--batch_size", type=int, default=4)
    args = ap.parse_args(argv)

    if args.base_model:
        judge = HFJudge(args.base_model, args.adapter, batch_size=args.batch_size)
    elif args.endpoint:
        judge = OpenAICompatJudge(args.endpoint, args.model or "judge")
    else:
        from .config import MODELS
        client, path = api.init_client(), MODELS.get(args.baseline_model, args.baseline_model)
        judge = FullPromptJudge(lambda p: api.safe_call(client, path, p))

    os.makedirs(args.out, exist_ok=True)
    summary = {}
    for path in args.test:
        records = api.read_jsonl(path)[: args.limit]
        name = os.path.splitext(os.path.basename(path))[0]
        report, preds = evaluate_judge(judge, records)
        summary[name] = report
        api.save_jsonl(preds, os.path.join(args.out, f"{name}.predictions.jsonl"))
        print(f"\n== {name}: {_fmt(report['overall'])}")
        for crit, m in report["by_criterion"].items():
            print(f"   {crit:26s} {_fmt(m)}")
        for kind, m in report["by_kind"].items():
            print(f"   kind={kind or '-':20s} {_fmt(m)}")
    with open(os.path.join(args.out, "metrics.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nsaved to {args.out}")


if __name__ == "__main__":
    main()
