"""Readers for the files in the repository's data/ directory (see data/README.md).

`data_dir` defaults to the repository's data/ (this file sits at
src/diagnose_sae/semeval/released.py); pass it explicitly for an installed package.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import yaml

DATA_DIR = Path(__file__).resolve().parents[3] / "data"
PARTS = {"genre": "gold", "framing": "gold", "persuasion": "gold",
         "topic": "topic", "langid": "topic"}


def load_folds(task_or_part: str, data_dir: Path = DATA_DIR) -> dict[str, dict]:
    """Folds per language for a task ("genre", "framing", "persuasion", "topic", "langid")
    or a part ("gold", "topic"): {lang: {"uuids": [...], "assignments": (n_repeats, n)
    int array, "duplicate_clusters": [...]}}. Iterate with diagnose_sae.folds.iter_folds on
    assignments.T."""
    part = PARTS.get(task_or_part, task_or_part)
    folds = json.loads((Path(data_dir) / "splits/folds.json").read_text())
    if part not in ("gold", "topic"):
        raise ValueError(f"unknown task or part {task_or_part!r}")
    return {lang: {"uuids": sec["uuids"], "assignments": np.asarray(sec["assignments"], dtype=int),
                   "duplicate_clusters": sec["duplicate_clusters"]}
            for lang, sec in folds[part].items()}


def load_topic_labels(data_dir: Path = DATA_DIR) -> dict[str, str]:
    """Article id -> final topic label (LLM ensemble; see data/README.md)."""
    with open(Path(data_dir) / "topic_labels.tsv") as f:
        return {r["id"]: r["label"] for r in csv.DictReader(f, delimiter="\t")}


def load_label_words(data_dir: Path = DATA_DIR) -> dict:
    """Label sets per task, with the surface forms the prompts use."""
    return yaml.safe_load((Path(data_dir) / "label_words.yaml").read_text())


def load_span_pool(name: str, data_dir: Path = DATA_DIR) -> list[dict]:
    """A negative span pool ("random" or "deepseek_fp"): raw SemEval offsets."""
    p = Path(data_dir) / "span_pools" / f"{name}.jsonl"
    return [json.loads(line) for line in p.read_text().splitlines() if line.strip()]
