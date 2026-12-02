"""Build the training / evaluation data for the fine-tuned judge.

Labels come from two sources, in order of trust:

1. corruption  - a note deliberately broken in one known way (corruption.py).
                 The targeted criterion is 0 by construction; other criteria
                 inherit the base note's label when it is known.
2. consensus   - the multi-judge majority from ``evaluate()`` ScoreSheets. Only
                 cells where the judges agree (``--min_agreement``) go to
                 training; the contested cells are written to ``hard.jsonl`` and
                 kept for evaluation, never training.

Optionally, human labels (``--gold_labels``) become ``test_gold.jsonl``.

Splits are by CONVERSATION (never by note). Official test sets of the source
corpora (ACI-Bench test1-3, MTS test sets) only ever land in the test files.

Each record (one line of jsonl):

    prompt / completion  chat messages for TRL prompt-completion SFT
    model_input, note    raw parts, so any judge can be run on the same record
    criterion, label     0/1
    label_source         consensus | corruption | gold
    kind, agreement, conversation_id, source

CLI:
    python -m src.judge_data download --data_dir data/raw
    python -m src.judge_data build --data_dir data/raw --out_dir data/judge_sft --limit 40 --dry_run
    python -m src.judge_data build --data_dir data/raw --out_dir data/judge_sft --limit 300
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
from collections import Counter
from typing import Callable, Optional

from . import api
from .config import DEFAULT_GENERATORS, DEFAULT_JUDGES, DEFAULT_SYSTEM_PROMPT, MODELS
from .corruption import corrupt
from .evaluator import EVALUATORS
from .pipeline import ScoreSheets, evaluate
from .sources import Conversation, download, load_conversations

# ---------------------------------------------------------------------------
# The student's (short) prompt. The rubrics are distilled into the weights, so
# the long evaluator templates are NOT used for training or student inference.
# ---------------------------------------------------------------------------

STUDENT_SYSTEM = (
    "You are a strict, conservative auditor of AI-generated clinical notes. You are given the guidelines and the "
    "source conversation, a generated note, and ONE evaluation criterion. Reply with ONLY a JSON object "
    '{"rationale": "<brief explanation citing specific evidence>", "score": <0 or 1>}.'
)

CRITERION_DESCRIPTIONS = {
    "strict_grounding": (
        "STRICT GROUNDING. Score 1 only if every clinical claim in the note is explicitly supported by the "
        "conversation. Paraphrasing into clinical language is fine. Score 0 for any unsupported diagnosis, "
        "fabricated finding, invented vital or lab result, assumed-normal exam, unsupported causal claim, or "
        "added history or demographics, even if medically reasonable."),
    "information_completeness": (
        "INFORMATION COMPLETENESS. Score 1 only if the note preserves the clinically relevant information "
        "discussed: chief complaint and symptom details, relevant negatives, history, results, medications and "
        "side effects, plans and follow-up. Score 0 if any clinically important information is omitted or the "
        "note is over-compressed. Do not penalize unsupported content or formatting."),
    "formatting_adherence": (
        "FORMATTING ADHERENCE. Score 1 only if the note follows the structure and output rules in the "
        "guidelines (required sections and headings, no preamble, commentary or disclaimers outside the note). "
        "Score 0 for any violation. Do not judge clinical content."),
}


def judge_messages(criterion: str, model_input: str, note: str) -> list[dict]:
    """The student's prompt as chat messages (system + user)."""
    desc = CRITERION_DESCRIPTIONS.get(criterion, f"Evaluate the note on the criterion: {criterion}.")
    user = (f"CRITERION\n{desc}\n\n<model_input>\n{model_input}\n</model_input>\n\n"
            f"<generated_note>\n{note}\n</generated_note>")
    return [{"role": "system", "content": STUDENT_SYSTEM}, {"role": "user", "content": user}]


def completion_text(rationale: str, score: int) -> str:
    # rationale first, then score: the rationale acts as reasoning before the verdict
    return json.dumps({"rationale": rationale, "score": int(score)}, ensure_ascii=False)


def make_record(conv_id: str, source: str, criterion: str, model_input: str, note: str, label: int,
                rationale: str, label_source: str, kind: str = "", agreement: Optional[float] = None) -> dict:
    return {
        "conversation_id": conv_id, "source": source, "criterion": criterion, "label": int(label),
        "label_source": label_source, "kind": kind, "agreement": agreement,
        "model_input": model_input, "note": note,
        "prompt": judge_messages(criterion, model_input, note),
        "completion": [{"role": "assistant", "content": completion_text(rationale, label)}],
    }


# ---------------------------------------------------------------------------
# consensus labels
# ---------------------------------------------------------------------------

def _pick_rationale(rows: list[dict]) -> str:
    """Median-length non-trivial rationale among the judges that agree with the consensus."""
    rs = sorted((r["rationale"].strip() for r in rows if len(r["rationale"].strip()) >= 20), key=len)
    return rs[len(rs) // 2] if rs else ""


def consensus_records(sheets: ScoreSheets, conv_by_id: dict, min_agreement: float = 1.0,
                      min_judges: int = 2) -> tuple[list[dict], list[dict], dict]:
    """Return (train_candidates, hard, clean_notes).

    clean_notes: {(conv_id, generator): note} where every criterion has unanimous 1;
    these are the "known-good" base notes for corruption.
    """
    keep, hard, clean = [], [], {}
    for sh in sheets:
        conv = conv_by_id.get(sh.id)
        source = conv.source if conv else ""
        model_input = api.generator_prompt(sh.system, sh.user)
        by_cell: dict = {}
        for j in sh.judgements:
            if j["score"] is not None:
                by_cell.setdefault((j["generator"], j["criterion"]), []).append(j)
        for gen, note in sh.notes.items():
            if not note:
                continue
            all_unanimous_pass = True
            crits = [c for (g, c) in by_cell if g == gen]
            for crit in crits:
                rows = by_cell[(gen, crit)]
                if len(rows) < min_judges:
                    all_unanimous_pass = False
                    continue
                mean = sum(r["score"] for r in rows) / len(rows)
                label = int(mean >= 0.5)
                agreement = max(mean, 1 - mean)
                agree_rows = [r for r in rows if r["score"] == label]
                if not (label == 1 and agreement == 1.0):
                    all_unanimous_pass = False
                rec = make_record(sh.id, source, crit, model_input, note, label,
                                  _pick_rationale(agree_rows), "consensus", kind=f"gen:{gen}", agreement=agreement)
                (keep if agreement >= min_agreement else hard).append(rec)
            if crits and all_unanimous_pass and set(crits) == set(sheets.criteria):
                clean[(sh.id, gen)] = note
    return keep, hard, clean


# ---------------------------------------------------------------------------
# corruption labels
# ---------------------------------------------------------------------------

def corruption_records(bases: list[tuple], conv_by_id: dict, criteria: list[str], rng: random.Random,
                       per_criterion: int = 1, llm: Optional[Callable] = None, llm_prob: float = 0.0) -> list[dict]:
    """``bases``: [(conv_id, note, base_labels)] where base_labels maps criterion -> 0/1
    for criteria whose label on the *unmodified* note is known (empty dict if unknown).

    A corruption of criterion C asserts label[C]=0; every other criterion inherits the
    base label if known (the corruptions are designed not to affect them)."""
    out, seen = [], set()
    for conv_id, note, base_labels in bases:
        conv: Conversation = conv_by_id[conv_id]
        model_input = api.generator_prompt(DEFAULT_SYSTEM_PROMPT, f"Conversation:\n{conv.dialogue}")
        for crit in criteria:
            for _ in range(per_criterion):
                c = corrupt(note, conv.dialogue, crit, rng, llm=llm, llm_prob=llm_prob)
                if c is None:
                    continue
                labels = {**base_labels, c.criterion: 0}
                for k, v in labels.items():
                    if (conv_id, c.note, k) in seen:
                        continue
                    seen.add((conv_id, c.note, k))
                    rationale = (c.explanation if k == c.criterion else
                                 "No problem on this criterion: the note is consistent with the conversation and guidelines "
                                 "in this respect." if v == 1 else "")
                    if v == 0 and k != c.criterion:
                        continue  # inherited failures have no matching rationale; skip
                    out.append(make_record(conv_id, conv.source, k, model_input, c.note, v, rationale,
                                           "corruption", kind=c.kind))
    return out


def gold_records(path: str, conv_by_id: dict) -> list[dict]:
    """Human labels. jsonl lines: {"conversation_id", "note", "labels": {criterion: 0/1},
    optional "rationales": {criterion: str}}."""
    out = []
    for r in api.read_jsonl(path):
        conv = conv_by_id.get(r["conversation_id"])
        if conv is None:
            continue
        mi = api.generator_prompt(DEFAULT_SYSTEM_PROMPT, f"Conversation:\n{conv.dialogue}")
        for crit, label in r["labels"].items():
            out.append(make_record(conv.id, conv.source, crit, mi, r["note"], label,
                                   (r.get("rationales") or {}).get(crit, ""), "gold", kind="human"))
    return out


# ---------------------------------------------------------------------------
# splitting / balancing
# ---------------------------------------------------------------------------

def assign_split(conv: Conversation, val_pct: int = 8) -> str:
    if conv.split == "test":
        return "test"
    h = int(hashlib.sha256(conv.id.encode()).hexdigest(), 16) % 100
    return "val" if h < val_pct else "train"


def balance(records: list[dict], rng: random.Random) -> list[dict]:
    """Per criterion, downsample the majority label to the minority count."""
    out = []
    for crit in sorted({r["criterion"] for r in records}):
        rs = [r for r in records if r["criterion"] == crit]
        pos, neg = [r for r in rs if r["label"] == 1], [r for r in rs if r["label"] == 0]
        n = min(len(pos), len(neg))
        if n == 0:
            out += rs
            continue
        out += rng.sample(pos, n) + rng.sample(neg, n)
    rng.shuffle(out)
    return out


def stats(records: list[dict]) -> str:
    c = Counter((r["criterion"], r["label_source"], r["label"]) for r in records)
    lines = [f"  {k[0]:26s} {k[1]:11s} label={k[2]}: {v}" for k, v in sorted(c.items())]
    return f"{len(records)} records\n" + "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _subset(registry: dict, names: Optional[str]) -> dict:
    if not names:
        return registry
    wanted = [n.strip() for n in names.split(",")]
    missing = [n for n in wanted if n not in MODELS]
    if missing:
        raise SystemExit(f"Unknown model name(s) {missing}; known: {list(MODELS)}")
    return {n: MODELS[n] for n in wanted}


def build(args: argparse.Namespace) -> None:
    rng = random.Random(args.seed)
    convs = load_conversations(tuple(args.sources.split(",")), args.data_dir, limit=args.limit, seed=args.seed)
    conv_by_id = {c.id: c for c in convs}
    generators = _subset(DEFAULT_GENERATORS, args.generator_names)
    judges = _subset(DEFAULT_JUDGES, args.judge_names)
    n_calls_gen = len(convs) * len(generators)
    n_calls_judge = n_calls_gen * len(judges) * len(EVALUATORS)
    print(f"{len(convs)} conversations | {len(generators)} generators | {len(judges)} judges | "
          f"{len(EVALUATORS)} criteria\n=> up to {n_calls_gen} generation + {n_calls_judge} judge API calls "
          "(cached calls are free on rerun)")
    if args.dry_run:
        return

    os.makedirs(args.out_dir, exist_ok=True)
    sheets_path = args.sheets or os.path.join(args.out_dir, "score_sheets.jsonl")
    if os.path.exists(sheets_path):
        print(f"reusing {sheets_path}")
        sheets = ScoreSheets.from_jsonl(sheets_path)
    else:
        msgs = [{"id": c.id, "system": DEFAULT_SYSTEM_PROMPT, "user": f"Conversation:\n{c.dialogue}"} for c in convs]
        sheets = evaluate(msgs, generators=generators, judges=judges, max_workers=args.max_workers)
        sheets.to_jsonl(sheets_path)

    keep, hard, clean = consensus_records(sheets, conv_by_id, args.min_agreement)

    llm = None
    if args.llm_corruptor:
        llm_model = MODELS.get(args.llm_corruptor, args.llm_corruptor)
        client = api.init_client()
        llm = lambda p: api.safe_call(client, llm_model, p)  # noqa: E731

    crits = list(EVALUATORS)
    bases = [(cid, note, {c: 1 for c in crits}) for (cid, _), note in clean.items()]
    if not args.no_gold_corruption:  # also corrupt human-written notes (labels on other criteria unknown)
        bases += [(c.id, c.gold_note, {}) for c in convs]
    corr = corruption_records(bases, conv_by_id, crits, rng, per_criterion=1, llm=llm, llm_prob=args.llm_prob)

    gold = gold_records(args.gold_labels, conv_by_id) if args.gold_labels else []

    splits: dict = {"train": [], "val": [], "test": []}
    for rec in keep + corr:
        splits[assign_split(conv_by_id[rec["conversation_id"]], args.val_pct)].append(rec)
    hard_test = [r for r in hard]  # contested cells: evaluation only
    if args.balance:
        splits["train"] = balance(splits["train"], rng)
    for name in splits:
        rng.shuffle(splits[name])

    files = {**splits, "hard": hard_test, "test_gold": gold}
    for name, recs in files.items():
        api.save_jsonl(recs, os.path.join(args.out_dir, f"{name}.jsonl"))
        print(f"\n[{name}] " + stats(recs))
    # sanity: no conversation may appear in both train and test
    overlap = {r["conversation_id"] for r in splits["train"]} & {r["conversation_id"] for r in splits["test"]}
    assert not overlap, f"train/test conversation leakage: {sorted(overlap)[:5]}"
    print(f"\nwrote {len(files)} files to {args.out_dir}")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("download", help="fetch ACI-Bench and MTS-Dialog CSVs")
    d.add_argument("--data_dir", default="data/raw")
    d.add_argument("--sources", default="aci,mts")

    b = sub.add_parser("build", help="generate notes, judge them, corrupt them, write SFT jsonl")
    b.add_argument("--data_dir", default="data/raw")
    b.add_argument("--out_dir", default="data/judge_sft")
    b.add_argument("--sources", default="aci,mts")
    b.add_argument("--limit", type=int, default=None, help="max conversations PER (source, split); use ~40 for a pilot")
    b.add_argument("--generator_names", default=None, help="comma list of config.MODELS keys (default: config)")
    b.add_argument("--judge_names", default=None, help="comma list of config.MODELS keys (default: config)")
    b.add_argument("--sheets", default=None, help="reuse an existing score_sheets.jsonl")
    b.add_argument("--min_agreement", type=float, default=1.0, help="min judge agreement for a consensus cell to be used in training")
    b.add_argument("--llm_corruptor", default=None, help="config.MODELS key or model path for subtle LLM corruptions")
    b.add_argument("--llm_prob", type=float, default=0.5)
    b.add_argument("--no_gold_corruption", action="store_true", help="do not corrupt human-written gold notes")
    b.add_argument("--gold_labels", default=None, help="jsonl of human labels -> test_gold.jsonl")
    b.add_argument("--val_pct", type=int, default=8)
    b.add_argument("--balance", action="store_true", help="downsample train to 50/50 labels per criterion")
    b.add_argument("--max_workers", type=int, default=8)
    b.add_argument("--seed", type=int, default=0)
    b.add_argument("--dry_run", action="store_true", help="print the API-call budget and exit")

    args = ap.parse_args(argv)
    if args.cmd == "download":
        download(args.data_dir, tuple(args.sources.split(",")))
    else:
        build(args)


if __name__ == "__main__":
    main()
