"""End-to-end pipeline: messages in -> score sheets out.

    from src import evaluate

    sheets = evaluate(msgs)                                  # generate notes, then judge them
    sheets = evaluate(msgs, notes=notes)                     # judge notes you already have
    sheets = evaluate(msgs, generators=G, judges=J, criteria=EVALUATORS)

    sheets[0].to_df()          # one score sheet (long table)
    sheets.to_df()             # all of them
    sheets.to_jsonl("out.jsonl")
    sheets.select().summary()  # rank judges & generators (JudgeGeneratorScorer)
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import warnings
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Union

import numpy as np
import pandas as pd

from . import api
from .config import (CACHE_DIR, DEFAULT_GENERATORS, DEFAULT_JUDGES,
                     DEFAULT_SYSTEM_PROMPT)
from .evaluator import EVALUATORS, render_evaluator

ModelSpec = Union[str, Callable[[str], Optional[str]]]


# ---------------------------------------------------------------------------
# Input normalisation
# ---------------------------------------------------------------------------

@dataclass
class Item:
    id: str
    system: str
    user: str
    notes: Optional[dict] = None  # pre-supplied notes {generator_name: note}

    @property
    def prompt(self) -> str:
        """Full prompt sent to generators and shown to judges as the model input."""
        return api.generator_prompt(system_msg=self.system, user_msg=self.user)


def _from_chat(messages: list) -> tuple[str, str]:
    system = "\n\n".join(m["content"] for m in messages if m.get("role") == "system")
    user = "\n\n".join(m["content"] for m in messages if m.get("role") == "user")
    return system, user


def _as_notes(value: Any) -> Optional[dict]:
    if value is None:
        return None
    if isinstance(value, str):
        return {"note": value}
    if isinstance(value, dict):
        return dict(value)
    if isinstance(value, list):  # [{"gen": "note"}, ...] as in generation_resps.jsonl
        merged: dict = {}
        for d in value:
            merged.update(d)
        return merged
    raise TypeError(f"Unsupported notes value: {type(value)}")


def normalize_items(msgs: Any) -> list[Item]:
    """Accept a str, a dict, or a list of either, and return ``Item``s.

    Accepted dict forms (all may carry ``id`` and ``note``/``notes``):
      * ``{"system": ..., "user": ...}``
      * ``{"conversation": [{"role", "content"}, ...]}``  (data/input.jsonl)
      * ``{"messages": [{"role", "content"}, ...]}``
    A bare string is treated as the user message (the conversation) and gets
    ``DEFAULT_SYSTEM_PROMPT``.
    """
    if isinstance(msgs, (str, dict)):
        msgs = [msgs]
    items = []
    for i, m in enumerate(msgs):
        notes = None
        if isinstance(m, str):
            system, user, id_ = DEFAULT_SYSTEM_PROMPT, m, str(i)
        elif isinstance(m, dict):
            id_ = str(m.get("id", i))
            notes = _as_notes(m.get("notes", m.get("note", m.get("generator_resps"))))
            if "conversation" in m:
                system, user = _from_chat(m["conversation"])
            elif "messages" in m:
                system, user = _from_chat(m["messages"])
            elif "user" in m:
                system, user = m.get("system") or DEFAULT_SYSTEM_PROMPT, m["user"]
            else:
                raise ValueError(f"Item {i} has no 'user', 'conversation' or 'messages' field")
        else:
            raise TypeError(f"Item {i}: unsupported type {type(m)}")
        items.append(Item(id=id_, system=system or DEFAULT_SYSTEM_PROMPT, user=user, notes=notes))
    return items


def _attach_notes(items: list[Item], notes: Any) -> None:
    if notes is None:
        return
    if isinstance(notes, (str, dict)):
        notes = [notes]
    if len(notes) != len(items):
        raise ValueError(f"len(notes)={len(notes)} does not match len(msgs)={len(items)}")
    for item, n in zip(items, notes):
        item.notes = _as_notes(n)


# ---------------------------------------------------------------------------
# Judge output parsing
# ---------------------------------------------------------------------------

def _coerce_score(v: Any) -> Optional[int]:
    if isinstance(v, bool):
        return int(v)
    if isinstance(v, (int, float)) and v in (0, 1):
        return int(v)
    if isinstance(v, str) and v.strip() in ("0", "1"):
        return int(v.strip())
    return None


def parse_judgement(text: Optional[str]) -> tuple[Optional[int], str]:
    """Parse a judge reply into ``(score, rationale)``; ``score`` is None on failure."""
    if not text:
        return None, ""
    t = text.strip()
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t)
    candidates = [t]
    lo, hi = t.find("{"), t.rfind("}")
    if 0 <= lo < hi:
        candidates.append(t[lo:hi + 1])
    for c in candidates:
        try:
            d = json.loads(c)
        except (json.JSONDecodeError, ValueError):
            continue
        if isinstance(d, dict):
            return _coerce_score(d.get("score")), str(d.get("rationale", ""))
    m = re.search(r'"score"\s*:\s*"?([01])\b', t)  # truncated / malformed JSON
    if m:
        r = re.search(r'"rationale"\s*:\s*"(.*)', t, re.S)
        return int(m.group(1)), r.group(1).rstrip('"}\n ') if r else ""
    return None, ""


# ---------------------------------------------------------------------------
# Model calling (+ disk cache)
# ---------------------------------------------------------------------------

class _Caller:
    def __init__(self, call: Optional[Callable], cache: bool, cache_dir: str):
        self._call = call
        self._cache = cache and call is None
        self._dir = cache_dir
        self._client = None
        self._lock = threading.Lock()
        if self._cache:
            os.makedirs(self._dir, exist_ok=True)

    def _default_call(self, model: str, prompt: str) -> Optional[str]:
        with self._lock:
            if self._client is None:
                self._client = api.init_client()
        return api.safe_call(self._client, model, prompt)

    def __call__(self, spec: ModelSpec, prompt: str) -> Optional[str]:
        if callable(spec):
            return spec(prompt)
        path = None
        if self._cache:
            key = hashlib.sha256(f"{spec}\x00{prompt}".encode()).hexdigest()
            path = os.path.join(self._dir, key + ".json")
            if os.path.exists(path):
                try:
                    with open(path) as f:
                        return json.load(f)["text"]
                except Exception:
                    pass
        text = self._call(spec, prompt) if self._call else self._default_call(spec, prompt)
        if text is not None and path:
            with open(path, "w") as f:
                json.dump({"model": spec, "text": text}, f)
        return text


def _pmap(fn, args, max_workers, desc, progress):
    args = list(args)
    if not args:
        return []
    with ThreadPoolExecutor(max_workers=max(1, max_workers)) as ex:
        results = ex.map(lambda a: fn(*a), args)
        if progress:
            try:
                from tqdm import tqdm
                results = tqdm(results, total=len(args), desc=desc)
            except ImportError:
                pass
        return list(results)


# ---------------------------------------------------------------------------
# Score sheets
# ---------------------------------------------------------------------------

@dataclass
class ScoreSheet:
    """All judgements for one input. ``judgements`` is a flat list of
    ``{judge, generator, criterion, score, rationale}`` dicts; ``score`` is
    None where the judge's reply could not be parsed."""

    id: str
    system: str
    user: str
    notes: dict                       # {generator: note or None}
    judgements: list = field(default_factory=list)

    def score(self, judge: str, generator: str, criterion: str) -> Optional[int]:
        for j in self.judgements:
            if (j["judge"], j["generator"], j["criterion"]) == (judge, generator, criterion):
                return j["score"]
        raise KeyError((judge, generator, criterion))

    def to_df(self) -> pd.DataFrame:
        df = pd.DataFrame(self.judgements, columns=["judge", "generator", "criterion", "score", "rationale"])
        df.insert(0, "id", self.id)
        return df

    def consensus(self) -> pd.DataFrame:
        """Majority vote across judges per (generator x criterion); ties count as 1
        (matching ``scorer``). Also reports the agreement fraction."""
        df = self.to_df().dropna(subset=["score"])
        g = df.groupby(["generator", "criterion"])["score"]
        out = pd.DataFrame({
            "consensus": (g.mean() >= 0.5).astype(int),
            "agreement": g.apply(lambda s: max(s.mean(), 1 - s.mean())),
            "n_judges": g.count(),
        })
        return out

    def to_dict(self) -> dict:
        return {"id": self.id, "system": self.system, "user": self.user,
                "notes": self.notes, "judgements": self.judgements}

    def __str__(self) -> str:
        pivot = self.to_df().pivot_table(index=["generator", "criterion"], columns="judge",
                                         values="score", aggfunc="first", dropna=False)
        return f"ScoreSheet(id={self.id})\n{pivot.to_string()}"


class ScoreSheets(list):
    """A list of ``ScoreSheet`` with batch helpers."""

    # -- names (ordered by first appearance) -------------------------------
    def _names(self, key: str) -> list:
        seen: dict = {}
        for s in self:
            for j in s.judgements:
                seen.setdefault(j[key], None)
        return list(seen)

    @property
    def judges(self) -> list:
        return self._names("judge")

    @property
    def generators(self) -> list:
        return self._names("generator")

    @property
    def criteria(self) -> list:
        return self._names("criterion")

    # -- export -------------------------------------------------------------
    def to_df(self) -> pd.DataFrame:
        cols = ["id", "judge", "generator", "criterion", "score", "rationale"]
        if not self:
            return pd.DataFrame(columns=cols)
        return pd.concat([s.to_df() for s in self], ignore_index=True)

    def to_jsonl(self, path: str) -> None:
        api.save_jsonl([s.to_dict() for s in self], path)

    @classmethod
    def from_jsonl(cls, path: str) -> "ScoreSheets":
        return cls(ScoreSheet(**d) for d in api.read_jsonl(path))

    # -- analysis -------------------------------------------------------------
    def to_array(self, impute: bool = True) -> np.ndarray:
        """4D array ``(n_inputs, n_judges, n_generators, n_criteria)`` -- the layout
        ``JudgeGeneratorScorer`` expects. Unparseable cells are NaN, or with
        ``impute=True`` replaced by the majority of the other judges (0 if none)."""
        J, G, C = self.judges, self.generators, self.criteria
        arr = np.full((len(self), len(J), len(G), len(C)), np.nan)
        ji, gi, ci = ({n: i for i, n in enumerate(x)} for x in (J, G, C))
        for i, s in enumerate(self):
            for j in s.judgements:
                if j["score"] is not None:
                    arr[i, ji[j["judge"]], gi[j["generator"]], ci[j["criterion"]]] = j["score"]
        if impute:
            missing = np.isnan(arr)
            if missing.any():
                warnings.warn(f"{int(missing.sum())} of {arr.size} judgements were missing/unparseable; "
                              "imputing with the majority of the remaining judges (0 if none).")
                with np.errstate(invalid="ignore"):
                    fill = np.nanmean(arr, axis=1, keepdims=True)  # (I,1,G,C)
                fill = np.where(np.isnan(fill), 0.0, (fill >= 0.5).astype(float))
                arr = np.where(missing, np.broadcast_to(fill, arr.shape), arr)
        return arr

    def select(self, eval_weights=None, **scorer_kwargs):
        """Rank judges and generators. Returns a ``SelectionResult`` (see scorer.py)."""
        from .scorer import JudgeGeneratorScorer
        return JudgeGeneratorScorer(
            self.to_array(impute=True),
            judge_names=self.judges, gen_names=self.generators, eval_names=self.criteria,
            eval_weights=eval_weights, **scorer_kwargs,
        ).select()

    def __repr__(self) -> str:
        return (f"ScoreSheets(n={len(self)}, judges={self.judges}, "
                f"generators={self.generators}, criteria={self.criteria})")


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def evaluate(
    msgs: Any,
    notes: Any = None,
    generators: Optional[dict] = None,
    judges: Optional[dict] = None,
    criteria: Optional[dict] = None,
    *,
    call: Optional[Callable[[str, str], Optional[str]]] = None,
    cache: bool = True,
    cache_dir: str = CACHE_DIR,
    max_workers: int = 8,
    progress: bool = True,
) -> ScoreSheets:
    """Score one or many inputs, returning one ``ScoreSheet`` per input.

    Parameters
    ----------
    msgs : str | dict | list
        Conversation(s). See ``normalize_items`` for accepted shapes.
    notes : optional
        Notes to judge instead of generating them: a str / dict ``{generator: note}``
        for a single input, or a list aligned with ``msgs``. Notes can also be
        embedded in each msg dict under ``note`` / ``notes``. Inputs without notes
        are sent to ``generators``.
    generators, judges : ``{name: model_spec}``
        ``model_spec`` is an endpoint model path (str), a callable
        ``f(prompt) -> str``, or a *structured judge* (``.structured = True`` and
        ``.judge(criterion, model_input, note) -> str``, e.g. ``judge_eval.HFJudge``).
        Default to the registry in ``config.py``.
    criteria : ``{name: prompt_template}``
        Defaults to ``evaluator.EVALUATORS``. Templates use ``{model_input}`` / ``{model_output}``.
    call : ``f(model_path, prompt) -> str``
        Override the transport (testing, custom backends). Disables the disk cache.
    """
    items = normalize_items(msgs)
    _attach_notes(items, notes)
    judges = DEFAULT_JUDGES if judges is None else judges
    criteria = EVALUATORS if criteria is None else criteria
    need_gen = [it for it in items if not it.notes]
    generators = (DEFAULT_GENERATORS if generators is None else generators) if need_gen else (generators or {})

    caller = _Caller(call, cache, cache_dir)

    # 1) generate missing notes
    gen_jobs = [(it, gname, gspec) for it in need_gen for gname, gspec in generators.items()]
    outs = _pmap(lambda it, gname, gspec: caller(gspec, it.prompt), [(a, b, c) for a, b, c in gen_jobs],
                 max_workers, "generating", progress)
    for (it, gname, _), note in zip(gen_jobs, outs):
        it.notes = {**(it.notes or {}), gname: note}
        if note is None:
            warnings.warn(f"Generator {gname!r} failed on item {it.id}")

    # 2) judge every (item, generator, judge, criterion)
    jobs = []
    for it in items:
        for gname, note in it.notes.items():
            for jname, jspec in judges.items():
                for cname, template in criteria.items():
                    jobs.append((it, gname, note, jname, jspec, cname, template))

    def run(it, gname, note, jname, jspec, cname, template):
        if note is None:  # generator failed -> nothing to judge
            return None
        if getattr(jspec, "structured", False):
            # fine-tuned judges (see judge_eval.py) take (criterion, model_input, note) and
            # build their own short prompt instead of the long evaluator template
            return jspec.judge(cname, it.prompt, note)
        return caller(jspec, render_evaluator(template, it.prompt, note))

    replies = _pmap(run, jobs, max_workers, "judging", progress)

    sheets = {id(it): ScoreSheet(id=it.id, system=it.system, user=it.user, notes=it.notes) for it in items}
    for (it, gname, note, jname, _, cname, _), reply in zip(jobs, replies):
        score, rationale = parse_judgement(reply)
        sheets[id(it)].judgements.append({"judge": jname, "generator": gname, "criterion": cname,
                                         "score": score, "rationale": rationale})
    return ScoreSheets(sheets[id(it)] for it in items)
