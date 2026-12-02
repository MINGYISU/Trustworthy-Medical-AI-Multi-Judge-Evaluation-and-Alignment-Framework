import csv
import json
import random

import numpy as np
import pytest

from src import evaluate, EVALUATORS
from src import corruption, judge_data, judge_eval, sources
from src.config import DEFAULT_SYSTEM_PROMPT

DIALOGUE = ("Doctor: What brings you in?\nPatient: I have had a headache for three days and I took ibuprofen 400 mg.\n"
            "Doctor: Any nausea or vision changes?\nPatient: No nausea, no vision changes.\n"
            "Doctor: Let's start sumatriptan and follow up in two weeks.")
NOTE = ("CHIEF COMPLAINT\n\nHeadache for three days.\n\n"
        "HISTORY OF PRESENT ILLNESS\n\nThe patient reports a headache for three days and took ibuprofen 400 mg. "
        "The patient denies nausea and vision changes.\n\n"
        "PLAN\n\nStart sumatriptan. Follow up in two weeks.")


# ---------------- corruption ----------------

def test_fabrication_adds_unsupported_claim_and_respects_guards():
    c = corruption.inject_fabrication(NOTE, DIALOGUE, random.Random(0))
    assert c.criterion == "strict_grounding" and c.detail in c.note and c.detail not in DIALOGUE
    # a dialogue that discusses everything leaves nothing safe to fabricate
    everything = " ".join(["vitals exam labs family smoking allergy diagnosis anything else"] * 2)
    assert corruption.inject_fabrication(NOTE, everything, random.Random(0)) is None


def test_drop_content_removes_supported_sentences_and_keeps_headings_consistent():
    c = corruption.drop_content(NOTE, DIALOGUE, random.Random(0))
    assert c is not None and len(c.note) < len(NOTE) and c.detail
    for line in c.note.splitlines():
        if corruption.is_heading(line):
            assert line in NOTE
    assert c.detail not in c.note  # the removed text is really gone


@pytest.mark.parametrize("kind", ["preamble", "postamble", "strip_headings"])
def test_break_format(kind):
    c = corruption.break_format(NOTE, random.Random(0), kind)
    assert c.criterion == "formatting_adherence" and c.note != NOTE
    if kind == "strip_headings":
        assert "CHIEF COMPLAINT" not in c.note and "Headache for three days." in c.note
    assert corruption.break_format("just prose here", random.Random(0), "strip_headings") is None


def test_llm_corrupt_validates_reply():
    ok = lambda p: json.dumps({"note": NOTE.replace("400 mg", "800 mg"), "change": "changed ibuprofen dose"})
    c = corruption.llm_corrupt(ok, DIALOGUE, NOTE, "llm_hallucination")
    assert c.criterion == "strict_grounding" and "800 mg" in c.note
    assert corruption.llm_corrupt(lambda p: "not json", DIALOGUE, NOTE, "llm_omission") is None
    same = lambda p: json.dumps({"note": NOTE, "change": "nothing"})
    assert corruption.llm_corrupt(same, DIALOGUE, NOTE, "llm_omission") is None


# ---------------- sources ----------------

def _write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def test_loaders_and_split_assignment(tmp_path):
    _write_csv(tmp_path / "aci-bench" / "train.csv", [
        {"dataset": "x", "encounter_id": "E1", "dialogue": "[doctor] hi\n[patient] hello", "note": NOTE}])
    _write_csv(tmp_path / "aci-bench" / "clinicalnlp_taskB_test1.csv", [
        {"dataset": "x", "encounter_id": "E2", "dialogue": "[doctor] hi", "note": NOTE}])
    _write_csv(tmp_path / "mts-dialog" / "MTS-Dialog-TrainingSet.csv", [
        {"ID": "0", "section_header": "GENHX", "section_text": "text", "dialogue": "Doctor: hi"}])
    convs = sources.load_conversations(data_dir=str(tmp_path))
    by = {c.id: c for c in convs}
    assert by["aci:E1"].dialogue.startswith("Doctor: hi\nPatient: hello")
    assert by["aci:E2"].split == "test" and judge_data.assign_split(by["aci:E2"]) == "test"
    assert by["mts:t0"].gold_note == "GENHX\n\ntext"
    assert judge_data.assign_split(by["aci:E1"]) in ("train", "val")
    with pytest.raises(FileNotFoundError):
        sources.load_conversations(data_dir=str(tmp_path / "nope"))


# ---------------- judge_data ----------------

def fake_call(model, prompt):
    if model.startswith("gen"):
        return NOTE if model == "gen_good" else "Sure! " + NOTE
    pass_it = "Sure!" not in prompt.split("Note: The model input ends here.")[1]
    if model == "judge_dissent":
        return json.dumps({"rationale": "dissenting view of this note", "score": 1 - int(pass_it)})
    return json.dumps({"rationale": "fine because grounded in conversation" if pass_it else "bad: filler present in note",
                       "score": int(pass_it)})


def _sheets(judges):
    msgs = [{"id": f"aci:E{i}", "system": DEFAULT_SYSTEM_PROMPT, "user": f"Conversation:\n{DIALOGUE}"} for i in range(3)]
    return evaluate(msgs, generators={"good": "gen_good", "bad": "gen_bad"}, judges=judges, call=fake_call, progress=False)


def _convs():
    return {f"aci:E{i}": sources.Conversation(f"aci:E{i}", "aci", "train", DIALOGUE, NOTE) for i in range(3)}


def test_consensus_records_filter_by_agreement_and_find_clean_notes():
    sheets = _sheets({"a": "judge_a", "b": "judge_b", "c": "judge_dissent"})
    keep, hard, clean = judge_data.consensus_records(sheets, _convs(), min_agreement=1.0)
    assert keep == [] and len(hard) > 0 and clean == {}          # a dissenting judge -> nothing unanimous
    keep, hard, clean = judge_data.consensus_records(sheets, _convs(), min_agreement=0.6)
    assert len(keep) == 3 * 2 * len(EVALUATORS) and not hard
    r = keep[0]
    assert set(["prompt", "completion", "model_input", "note", "label"]) <= set(r)
    assert json.loads(r["completion"][0]["content"])["score"] == r["label"]

    sheets = _sheets({"a": "judge_a", "b": "judge_b"})
    keep, hard, clean = judge_data.consensus_records(sheets, _convs())
    assert set(clean) == {(f"aci:E{i}", "good") for i in range(3)}   # "bad" never passes unanimously
    assert all(r["label"] == 0 for r in keep if r["kind"] == "gen:bad")


def test_corruption_records_labels_and_inheritance():
    crits = list(EVALUATORS)
    convs = _convs()
    recs = judge_data.corruption_records(
        [("aci:E0", NOTE, {c: 1 for c in crits}), ("aci:E1", NOTE, {})], convs, crits, random.Random(0))
    for r in recs:
        assert r["label_source"] == "corruption"
        assert json.loads(r["completion"][0]["content"])["score"] == r["label"]
    e1 = [r for r in recs if r["conversation_id"] == "aci:E1"]
    assert e1 and all(r["label"] == 0 for r in e1)               # unknown base -> only the targeted 0 is asserted
    e0 = [r for r in recs if r["conversation_id"] == "aci:E0"]
    assert {r["label"] for r in e0} == {0, 1}                    # inherited passes on untouched criteria


def test_balance_and_student_prompt():
    rng = random.Random(0)
    recs = [{"criterion": "c", "label": int(i < 8)} for i in range(10)]
    out = judge_data.balance(recs, rng)
    assert sum(r["label"] for r in out) == len(out) // 2 == 2
    msgs = judge_data.judge_messages("strict_grounding", "INPUT", "NOTE")
    assert msgs[0]["role"] == "system" and "STRICT GROUNDING" in msgs[1]["content"] and "NOTE" in msgs[1]["content"]


def test_build_cli_end_to_end_no_leakage(tmp_path, monkeypatch):
    raw = tmp_path / "raw"
    _write_csv(raw / "aci-bench" / "train.csv", [
        {"dataset": "x", "encounter_id": f"T{i}", "dialogue": DIALOGUE, "note": NOTE} for i in range(12)])
    _write_csv(raw / "aci-bench" / "clinicalnlp_taskB_test1.csv", [
        {"dataset": "x", "encounter_id": f"X{i}", "dialogue": DIALOGUE, "note": NOTE} for i in range(3)])
    real_evaluate = judge_data.evaluate
    monkeypatch.setattr(judge_data, "evaluate",
                        lambda msgs, **kw: real_evaluate(msgs, **{**kw, "generators": {"good": "gen_good", "bad": "gen_bad"},
                                                                  "judges": {"a": "judge_a", "b": "judge_b"},
                                                                  "call": fake_call, "progress": False}))
    out = tmp_path / "out"
    judge_data.main(["build", "--data_dir", str(raw), "--out_dir", str(out), "--sources", "aci"])
    tr = [json.loads(l) for l in open(out / "train.jsonl")]
    te = [json.loads(l) for l in open(out / "test.jsonl")]
    assert tr and te
    assert not ({r["conversation_id"] for r in tr} & {r["conversation_id"] for r in te})
    assert all(r["conversation_id"].startswith("aci:X") for r in te)
    assert {r["label_source"] for r in tr} == {"consensus", "corruption"}
    assert (out / "score_sheets.jsonl").exists() and (out / "hard.jsonl").exists()


# ---------------- judge_eval ----------------

def test_binary_metrics_known_values():
    m = judge_eval.binary_metrics([0, 0, 1, 1], [0, 1, 1, 1])
    assert m["acc"] == 0.75 and m["precision_fail"] == 1.0 and m["recall_fail"] == 0.5
    assert m["mcc"] == pytest.approx(0.5774, abs=1e-3) and m["kappa"] == pytest.approx(0.5)
    perfect = judge_eval.binary_metrics([0, 1, 0, 1], [0, 1, 0, 1])
    assert perfect["mcc"] == 1.0 and perfect["f1_macro"] == 1.0
    inv = judge_eval.binary_metrics([0, 1], [None, 1])
    assert inv["valid_rate"] == 0.5 and inv["acc_strict"] == 0.5


class _StubJudge(judge_eval.BaseJudge):
    def judge(self, criterion, model_input, note):
        return json.dumps({"rationale": "x", "score": int("Sure!" not in note)})


def test_evaluate_judge_and_structured_judge_in_evaluate():
    recs = [judge_data.make_record("c", "aci", "formatting_adherence", "mi", n, l, "r", "corruption", kind="format_preamble")
            for n, l in [("fine", 1), ("Sure! x", 0), ("ok", 1), ("Sure! y", 0)]]
    report, preds = judge_eval.evaluate_judge(_StubJudge(), recs)
    assert report["overall"]["acc"] == 1.0 and report["by_kind"]["format_preamble"]["n"] == 4
    # the same object works as a judge inside evaluate()
    sheets = evaluate(["U"], notes=["Sure! hello"], judges={"stub": _StubJudge()}, progress=False)
    assert set(sheets.to_df()["score"]) == {0}


def test_rank_agreement():
    a = _sheets({"a": "judge_a", "b": "judge_b"})
    res = judge_eval.generator_rank_agreement(a, a)
    assert res["kendall_tau"] == 1.0
    assert judge_eval.kendall_tau([1, 2, 3], [3, 2, 1]) == -1.0
