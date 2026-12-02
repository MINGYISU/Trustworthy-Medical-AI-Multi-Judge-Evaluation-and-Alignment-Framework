import json
import warnings

import numpy as np
import pytest

from src import evaluate, EVALUATORS
from src.pipeline import normalize_items, parse_judgement


def fake_call(model, prompt):
    """Deterministic fake transport: generators return a note, judges return JSON."""
    if model.startswith("gen"):
        return f"NOTE by {model}"
    if model == "judge_bad":
        return "I refuse to output JSON"
    if model == "judge_fence":
        return '```json\n{"rationale": "ok", "score": 1}\n```'
    return json.dumps({"rationale": "r", "score": 1 if "gen_a" in prompt else 0})


GENS = {"A": "gen_a", "B": "gen_b"}
JUDGES = {"j1": "judge_1", "j2": "judge_2", "j3": "judge_fence"}


def test_one_liner_single_string():
    sheets = evaluate("Patient: I have a headache.", generators=GENS, judges=JUDGES, call=fake_call, progress=False)
    assert len(sheets) == 1
    df = sheets[0].to_df()
    assert len(df) == 3 * 2 * len(EVALUATORS)
    assert df["score"].notna().all()


def test_batch_and_array_layout():
    msgs = [{"id": "x", "system": "S", "user": "U1"}, {"conversation": [{"role": "system", "content": "S"}, {"role": "user", "content": "U2"}]}, "U3"]
    sheets = evaluate(msgs, generators=GENS, judges=JUDGES, call=fake_call, progress=False)
    arr = sheets.to_array()
    assert arr.shape == (3, 3, 2, len(EVALUATORS))
    assert set(np.unique(arr)) <= {0.0, 1.0}
    assert [s.id for s in sheets] == ["x", "1", "2"]


def test_judge_existing_notes_skips_generation():
    def no_gen(model, prompt):
        assert not model.startswith("gen")
        return fake_call(model, prompt)
    sheets = evaluate(["U"], notes=["my note"], judges={"j": "judge_1"}, call=no_gen, progress=False)
    assert sheets.generators == ["note"]


def test_unparseable_judge_is_none_and_imputed():
    judges = {"ok1": "judge_fence", "ok2": "judge_fence", "bad": "judge_bad"}
    sheets = evaluate("U", generators={"A": "gen_a"}, judges=judges, call=fake_call, progress=False)
    assert sheets[0].to_df().query("judge == 'bad'")["score"].isna().all()
    with pytest.warns(UserWarning):
        arr = sheets.to_array()
    assert not np.isnan(arr).any()
    assert (arr[:, 2] == 1).all()  # imputed from majority of the other judges


def test_select_runs_end_to_end():
    msgs = [f"conversation {i}" for i in range(6)]
    judges = {"j1": "judge_1", "j2": "judge_2", "j3": "judge_fence"}
    res = evaluate(msgs, generators=GENS, judges=judges, call=fake_call, progress=False).select()
    assert res.best_generator == "A"


def test_jsonl_roundtrip(tmp_path):
    sheets = evaluate(["U"], generators=GENS, judges=JUDGES, call=fake_call, progress=False)
    p = tmp_path / "o.jsonl"
    sheets.to_jsonl(str(p))
    again = type(sheets).from_jsonl(str(p))
    assert again.to_df().equals(sheets.to_df())


def test_conversation_with_braces_does_not_break_prompts():
    seen = []
    def spy(model, prompt):
        seen.append(prompt)
        return fake_call(model, prompt)
    evaluate("code {model_output} and {x}", generators={"A": "gen_a"}, judges={"j": "judge_1"}, call=spy, progress=False)
    assert any("code {model_output} and {x}" in p and "NOTE by gen_a" in p for p in seen)


def test_parse_judgement_variants():
    assert parse_judgement('{"rationale": "a", "score": 0}') == (0, "a")
    assert parse_judgement('text {"rationale": "a", "score": "1"} tail')[0] == 1
    assert parse_judgement('{"rationale": "cut off", "score": 1')[0] == 1
    assert parse_judgement('{"score": 7}')[0] is None
    assert parse_judgement(None) == (None, "")


def test_cache_is_used(tmp_path):
    calls = []
    def counting(model, prompt):
        calls.append(1)
        return fake_call(model, prompt)
    # `call` disables the cache, so check the default path via a patched api.safe_call
    from src import api
    orig = api.safe_call, api.init_client
    api.safe_call = lambda client, m, p, **k: (calls.append(1), fake_call(m, p))[1]
    api.init_client = lambda *a, **k: object()
    try:
        kw = dict(generators={"A": "gen_a"}, judges={"j": "judge_1"}, cache_dir=str(tmp_path), progress=False)
        evaluate("U", **kw); n = len(calls)
        evaluate("U", **kw)
        assert n > 0 and len(calls) == n
    finally:
        api.safe_call, api.init_client = orig
