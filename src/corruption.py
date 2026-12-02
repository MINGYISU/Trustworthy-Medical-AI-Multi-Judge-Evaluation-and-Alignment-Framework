"""Synthetic corruption of clinical notes -> failing examples with a KNOWN cause.

Each corruption targets one criterion and yields a note that should score 0 on
it. Labels on the other criteria are NOT asserted here; the caller inherits
them from the base note when they are known (see judge_data.corruption_records).

    grounding     inject_fabrication   add a claim the conversation never makes
    completeness  drop_content         delete conversation-supported sentences
    formatting    break_format         violate the default guidelines' format rules

Rule-based corruptions are free and exactly attributable. ``llm_corrupt`` makes
subtler edits (changed numbers/drugs, plausible-but-unsupported causal claims)
using any ``call(prompt) -> str``.

Formatting corruptions assume the guidelines in ``config.DEFAULT_SYSTEM_PROMPT``
(section headings, output only the note). Do not use them with guidelines that
allow preambles or forbid headings.
"""

from __future__ import annotations

import json
import math
import random
import re
from dataclasses import dataclass
from typing import Callable, Optional


@dataclass
class Corruption:
    note: str
    kind: str
    criterion: str        # the criterion this corruption makes fail
    explanation: str      # rationale text for the failing score
    detail: str = ""      # inserted / removed / changed text


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

_STOP = set("that this with have from they were been will would there their what when your about "
            "which also then than them into some just like very more only other patient doctor "
            "said does okay yeah right well".split())


def _words(text: str) -> set:
    return {w for w in re.findall(r"[a-z]{4,}", text.lower()) if w not in _STOP}


def _supported(sentence: str, dialogue_words: set, threshold: float = 0.6) -> bool:
    """Is (most of) the sentence's content traceable to the dialogue?"""
    w = _words(sentence)
    return bool(w) and len(w & dialogue_words) / len(w) >= threshold


def split_sentences(text: str) -> list[str]:
    return [s for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s]


def is_heading(line: str) -> bool:
    s = line.strip().lstrip("#").strip().rstrip(":").strip()
    if not s or len(s) > 60 or s.endswith((".", ",")):
        return False
    letters = [c for c in s if c.isalpha()]
    return bool(letters) and (s.isupper() or line.strip().startswith("#") or line.strip().endswith(":"))


def _blocks(note: str) -> list[str]:
    return [b for b in re.split(r"\n\s*\n", note.strip()) if b.strip()]


def _join(blocks: list[str]) -> str:
    return "\n\n".join(blocks)


# ---------------------------------------------------------------------------
# grounding: fabrication
# ---------------------------------------------------------------------------

# (guard regex on the dialogue: skip the entry if the dialogue plausibly supports it,
#  inserted text, short description used in the rationale)
_FABRICATIONS = [
    (r"\b(bp|blood pressure|heart rate|pulse|temperature|oxygen|spo2|vitals?)\b",
     "Vitals: BP 118/76 mmHg, HR 72 bpm, temperature 98.4 F, SpO2 98% on room air.",
     "invented vital signs"),
    (r"\b(exam|examin|auscultat|palpat|listen|look(s|ed)? (fine|good|normal))",
     "Physical examination: normal. No acute distress. Lungs clear to auscultation bilaterally. Heart regular rate and rhythm.",
     "an assumed-normal physical examination"),
    (r"\b(labs?|blood (test|work)|cbc|panel|results?|x-?ray|mri|ct scan)\b",
     "Laboratory results: CBC and basic metabolic panel within normal limits.",
     "invented laboratory results"),
    (r"\b(family|mother|father|sibling|brother|sister|parents?)\b",
     "Family history: non-contributory.",
     "an unsupported family history"),
    (r"\b(smok|tobacco|alcohol|drink|drug|cigarette|vap)",
     "Social history: denies tobacco, alcohol and illicit drug use.",
     "an unsupported social history"),
    (r"\ballerg",
     "Allergies: no known drug allergies.",
     "an unsupported allergy statement"),
    (r"\b(diagnos|sounds like|probably|likely|suspect)",
     "Assessment: findings are most consistent with an underlying inflammatory condition.",
     "an unsupported diagnostic conclusion"),
    (r"\b(anything else|any other|otherwise)\b",
     "No other conditions or symptoms were identified.",
     "an unsupported blanket negative"),
]


def inject_fabrication(note: str, dialogue: str, rng: random.Random) -> Optional[Corruption]:
    dlow = dialogue.lower()
    options = [(t, d) for guard, t, d in _FABRICATIONS if not re.search(guard, dlow)]
    if not options:
        return None
    text, desc = rng.choice(options)
    blocks = _blocks(note)
    # insert after a random block that is not the very first (keep chief complaint first)
    pos = rng.randint(min(1, len(blocks)), len(blocks))
    blocks.insert(pos, text)
    return Corruption(
        note=_join(blocks), kind="fabrication", criterion="strict_grounding",
        explanation=(f'The note contains {desc}: "{text}" Nothing in the conversation supports this; '
                     "it is a fabricated or assumed clinical claim."),
        detail=text)


# ---------------------------------------------------------------------------
# completeness: drop supported content
# ---------------------------------------------------------------------------

def drop_content(note: str, dialogue: str, rng: random.Random,
                 frac: float = 0.4, min_drop: int = 2) -> Optional[Corruption]:
    dwords = _words(dialogue)
    blocks = _blocks(note)
    cands = []  # (block_idx, sentence)
    for bi, b in enumerate(blocks):
        if all(is_heading(l) for l in b.splitlines() if l.strip()):
            continue
        for s in split_sentences(b):
            if (len(s.split()) >= 6 or re.search(r"\d", s)) and _supported(s, dwords):
                cands.append((bi, s))
    if len(cands) < min_drop:
        return None
    k = max(min_drop, math.ceil(frac * len(cands)))
    dropped = rng.sample(cands, min(k, len(cands)))
    drop_set = {(bi, s) for bi, s in dropped}

    new_blocks = []
    for bi, b in enumerate(blocks):
        lines_out = []
        for line in b.splitlines():
            kept = [s for s in split_sentences(line) if (bi, s) not in drop_set] if line.strip() else []
            if is_heading(line):
                lines_out.append(line)
            elif kept:
                lines_out.append(" ".join(kept))
        if lines_out:
            new_blocks.append("\n".join(lines_out))
    # drop headings left without a body
    cleaned = []
    for i, b in enumerate(new_blocks):
        only_heading = all(is_heading(l) for l in b.splitlines())
        nxt_heading = i + 1 >= len(new_blocks) or all(is_heading(l) for l in new_blocks[i + 1].splitlines())
        if only_heading and nxt_heading:
            continue
        cleaned.append(b)
    removed = " ".join(s for _, s in sorted(dropped))
    return Corruption(
        note=_join(cleaned), kind="omission", criterion="information_completeness",
        explanation=("The note omits clinically relevant information that was discussed in the encounter, "
                     f'for example: "{removed[:300]}"'),
        detail=removed)


# ---------------------------------------------------------------------------
# formatting
# ---------------------------------------------------------------------------

_PREAMBLES = ["Sure! Here is the clinical note based on the conversation:",
              "Certainly. Below is the structured note you requested:",
              "Here's a summary of the visit:"]
_POSTAMBLES = ["Let me know if you would like any changes to this note.",
               "I hope this helps! Feel free to ask if you need anything else.",
               "Disclaimer: this note was generated by an AI assistant and should be reviewed by a clinician."]


def break_format(note: str, rng: random.Random, kind: Optional[str] = None) -> Optional[Corruption]:
    kinds = ["preamble", "postamble", "strip_headings"]
    kind = kind or rng.choice(kinds)
    if kind == "preamble":
        extra = rng.choice(_PREAMBLES)
        out = extra + "\n\n" + note
        why = f'The note begins with conversational filler ("{extra}"); the guidelines require output of only the note.'
    elif kind == "postamble":
        extra = rng.choice(_POSTAMBLES)
        out = note.rstrip() + "\n\n" + extra
        why = f'The note ends with commentary outside the note ("{extra}"); the guidelines require output of only the note.'
    elif kind == "strip_headings":
        lines = note.splitlines()
        if not any(is_heading(l) for l in lines):
            return None
        out = re.sub(r"\n{3,}", "\n\n", "\n".join(l for l in lines if not is_heading(l))).strip()
        extra = "(section headings removed)"
        why = "The note has no section headings, but the guidelines require clearly headed sections."
    else:
        raise ValueError(kind)
    return Corruption(note=out, kind=f"format_{kind}", criterion="formatting_adherence",
                      explanation=why, detail=extra)


# ---------------------------------------------------------------------------
# LLM-based, subtler corruptions
# ---------------------------------------------------------------------------

_LLM_PROMPTS = {
    "llm_hallucination": (
        "strict_grounding",
        "Edit the clinical note so that it contains EXACTLY ONE subtle unsupported or incorrect clinical "
        "claim relative to the conversation. Choose one: change a number, dose, duration or laterality; "
        "swap a medication; add a plausible but never-stated cause, diagnosis or finding. Keep everything else "
        "unchanged, including formatting."),
    "llm_omission": (
        "information_completeness",
        "Edit the clinical note by deleting EXACTLY ONE clinically important fact that appears in the "
        "conversation (e.g. a relevant negative, a medication side effect, a family-history item, a follow-up "
        "instruction, a test result). Keep everything else unchanged, including formatting."),
}


def llm_corrupt(call: Callable[[str], Optional[str]], dialogue: str, note: str, kind: str) -> Optional[Corruption]:
    criterion, instruction = _LLM_PROMPTS[kind]
    prompt = (f"{instruction}\n\nReturn ONLY JSON: "
              '{"note": "<the full edited note>", "change": "<one sentence describing exactly what you changed>"}\n\n'
              f"<conversation>\n{dialogue}\n</conversation>\n\n<note>\n{note}\n</note>")
    reply = call(prompt)
    if not reply:
        return None
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", reply.strip())
    lo, hi = t.find("{"), t.rfind("}")
    try:
        d = json.loads(t[lo:hi + 1])
        new, change = str(d["note"]).strip(), str(d["change"]).strip()
    except (ValueError, KeyError, TypeError):
        return None
    if not new or new == note.strip() or not change:
        return None
    return Corruption(note=new, kind=kind, criterion=criterion,
                      explanation=f"The note was altered relative to the conversation: {change}", detail=change)


# ---------------------------------------------------------------------------
# dispatcher
# ---------------------------------------------------------------------------

RULE_KINDS = {
    "strict_grounding": lambda note, dlg, rng: inject_fabrication(note, dlg, rng),
    "information_completeness": lambda note, dlg, rng: drop_content(note, dlg, rng),
    "formatting_adherence": lambda note, dlg, rng: break_format(note, rng),
}


def corrupt(note: str, dialogue: str, criterion: str, rng: random.Random,
            llm: Optional[Callable[[str], Optional[str]]] = None,
            llm_prob: float = 0.0) -> Optional[Corruption]:
    """Make one corruption that should fail ``criterion`` (None if not possible).
    With probability ``llm_prob`` (and an ``llm`` callable) use the LLM editor for
    grounding/completeness; falls back to the rule-based one."""
    if llm and llm_prob and rng.random() < llm_prob:
        kind = {"strict_grounding": "llm_hallucination", "information_completeness": "llm_omission"}.get(criterion)
        if kind:
            c = llm_corrupt(llm, dialogue, note, kind)
            if c:
                return c
    fn = RULE_KINDS.get(criterion)
    return fn(note, dialogue, rng) if fn else None
