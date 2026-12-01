"""The released data files are internally consistent (no SemEval data needed)."""
import hashlib
import json

import numpy as np

from diagnose_sae.semeval.released import DATA_DIR, load_folds, load_label_words, load_topic_labels

LANGS = ["en", "fr", "de", "it", "pl", "ru"]


def test_folds_cover_each_document_once_per_repeat():
    for part, n_total in (("gold", 1592), ("topic", 1926)):
        folds = load_folds(part)
        assert sorted(folds) == sorted(LANGS)
        assert sum(len(f["uuids"]) for f in folds.values()) == n_total
        for f in folds.values():
            A = f["assignments"]
            assert A.shape == (3, len(f["uuids"])) and len(set(f["uuids"])) == len(f["uuids"])
            assert set(np.unique(A)) == {0, 1, 2, 3}


def test_gold_documents_are_a_subset_of_topic_documents():
    gold, topic = load_folds("genre"), load_folds("langid")
    for lang in LANGS:
        assert set(gold[lang]["uuids"]) <= set(topic[lang]["uuids"])


def test_duplicates_share_a_fold():
    for part in ("gold", "topic"):
        for f in load_folds(part).values():
            pos = {u: i for i, u in enumerate(f["uuids"])}
            for cluster in f["duplicate_clusters"]:
                idx = [pos[u] for u in cluster if u in pos]
                assert all((f["assignments"][:, idx] == f["assignments"][:, idx[:1]]).all(1))


def test_topic_labels_and_label_words():
    topic = load_topic_labels()
    assert set(topic) == {u for f in load_folds("topic").values() for u in f["uuids"]}
    words = load_label_words()
    assert set(topic.values()) == {w["label"] for w in words["topic"]}
    assert [len(words[t]) for t in ("genre", "topic", "framing")] == [3, 6, 14]
    assert len(words["persuasion"]["techniques"]) == 23 and len(words["persuasion"]["parents"]) == 6


def test_manifest_matches_the_files():
    manifest = json.loads((DATA_DIR / "MANIFEST.json").read_text())
    for name, entry in manifest["files"].items():
        assert hashlib.sha256((DATA_DIR / name).read_bytes()).hexdigest() == entry["sha256"], name
