"""Public dialogue -> clinical-note corpora used as conversation sources.

* ACI-Bench  (https://github.com/wyim/aci-bench): 207 full encounters with
  clinician-written notes. train/valid + three official test sets.
* MTS-Dialog (https://github.com/abachaa/MTS-Dialog, CC BY 4.0): short dialogues
  paired with ONE note section each (header + text).

    python -m src.judge_data download --data_dir data/raw

fetches the CSVs. Check each dataset's license before redistributing anything.

NOTE: gold notes are NOT guaranteed to be grounded in the dialogue (ACI-Bench
notes often contain exam findings the dialogue never mentions), so they are
never used as positive examples. They are only used as realistic material to
corrupt, see ``corruption.py``.
"""

from __future__ import annotations

import csv
import os
import random
import re
import urllib.request
from dataclasses import dataclass
from typing import Optional

_ACI = "https://raw.githubusercontent.com/wyim/aci-bench/main/data/challenge_data/"
_MTS = "https://raw.githubusercontent.com/abachaa/MTS-Dialog/main/Main-Dataset/"

# local filename -> (url, split)
ACI_FILES = {
    "train.csv": (_ACI + "train.csv", "train"),
    "valid.csv": (_ACI + "valid.csv", "valid"),
    "clinicalnlp_taskB_test1.csv": (_ACI + "clinicalnlp_taskB_test1.csv", "test"),
    "clinicalnlp_taskC_test2.csv": (_ACI + "clinicalnlp_taskC_test2.csv", "test"),
    "clef_taskC_test3.csv": (_ACI + "clef_taskC_test3.csv", "test"),
}
MTS_FILES = {
    "MTS-Dialog-TrainingSet.csv": (_MTS + "MTS-Dialog-TrainingSet.csv", "train"),
    "MTS-Dialog-ValidationSet.csv": (_MTS + "MTS-Dialog-ValidationSet.csv", "valid"),
    "MTS-Dialog-TestSet-1-MEDIQA-Chat-2023.csv": (_MTS + "MTS-Dialog-TestSet-1-MEDIQA-Chat-2023.csv", "test"),
    "MTS-Dialog-TestSet-2-MEDIQA-Sum-2023.csv": (_MTS + "MTS-Dialog-TestSet-2-MEDIQA-Sum-2023.csv", "test"),
}
_REGISTRY = {"aci": ("aci-bench", ACI_FILES), "mts": ("mts-dialog", MTS_FILES)}


@dataclass
class Conversation:
    id: str
    source: str            # "aci" | "mts"
    split: str             # "train" | "valid" | "test" (official split of the corpus)
    dialogue: str
    gold_note: str


def download(data_dir: str, sources=("aci", "mts")) -> None:
    for src in sources:
        sub, files = _REGISTRY[src]
        os.makedirs(os.path.join(data_dir, sub), exist_ok=True)
        for fname, (url, _) in files.items():
            dest = os.path.join(data_dir, sub, fname)
            if os.path.exists(dest):
                continue
            print(f"downloading {url}")
            urllib.request.urlretrieve(url, dest)


def _read_csv(path: str) -> list[dict]:
    csv.field_size_limit(10 ** 9)
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


_ROLE = re.compile(r"^\[(\w+)\]\s*", re.M)


def _tidy_aci_dialogue(text: str) -> str:
    """'[doctor] hi , martha .' -> 'Doctor: hi , martha .'"""
    return _ROLE.sub(lambda m: m.group(1).capitalize() + ": ", text.strip())


def load_aci(data_dir: str) -> list[Conversation]:
    out = []
    for fname, (_, split) in ACI_FILES.items():
        path = os.path.join(data_dir, "aci-bench", fname)
        if not os.path.exists(path):
            continue
        for r in _read_csv(path):
            out.append(Conversation(
                id=f"aci:{r['encounter_id']}", source="aci", split=split,
                dialogue=_tidy_aci_dialogue(r["dialogue"]), gold_note=r["note"].strip()))
    return out


def load_mts(data_dir: str) -> list[Conversation]:
    out = []
    for fname, (_, split) in MTS_FILES.items():
        path = os.path.join(data_dir, "mts-dialog", fname)
        if not os.path.exists(path):
            continue
        tag = "T" if split == "test" else split[0]
        for r in _read_csv(path):
            note = f"{r['section_header'].strip()}\n\n{r['section_text'].strip()}"
            out.append(Conversation(
                id=f"mts:{tag}{r['ID']}", source="mts", split=split,
                dialogue=r["dialogue"].strip(), gold_note=note))
    return out


def load_conversations(sources=("aci", "mts"), data_dir: str = "data/raw",
                       limit: Optional[int] = None, seed: int = 0) -> list[Conversation]:
    """Load and (optionally) subsample conversations. ``limit`` applies per split so
    the official test sets are never starved by a small pilot run."""
    loaders = {"aci": load_aci, "mts": load_mts}
    convs: list[Conversation] = []
    for s in sources:
        convs += loaders[s](data_dir)
    if not convs:
        raise FileNotFoundError(f"No dataset files found under {data_dir}. "
                                "Run: python -m src.judge_data download --data_dir " + data_dir)
    if limit:
        rng = random.Random(seed)
        by_split: dict = {}
        for c in convs:
            by_split.setdefault((c.source, c.split), []).append(c)
        convs = []
        for key in sorted(by_split):
            group = sorted(by_split[key], key=lambda c: c.id)
            rng.shuffle(group)
            convs += group[:limit]
    return convs
