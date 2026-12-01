"""The token-group rule, model profiles, Q_E with its grouped token null, the p-value interval and the
span prompt."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from diagnose_sae.concept import basis
from diagnose_sae.extract import coverage_check, top1_in_groups
from diagnose_sae.ladder.deliver import gate, gate_blocks, grouped_random_basis, ladder, readout_subspace_E
from diagnose_sae.models import GEMMA_4_E4B_IT, QWEN_3_5_4B, get_profile
from diagnose_sae.prompts import LABEL_ONLY, document_prompt
from diagnose_sae.readout import LabelReadout, final_logits, label_token_groups, pooled_token_groups
from diagnose_sae.semeval.prompts import load_manual, span_manual_block, span_question
from diagnose_sae.stats import pvalue_interval


class Tok:
    """A word-piece toy: known words are one token, others split into a first letter and a rest."""
    words = ["Doubt", " Doubt", " doubt", "Slogans", " slogans", "Red", " Red", " red", "red", "D", "S", "d", "s",
             "oubt", "logans", " Herring", " herring", "war", " war", "Flag", " Flag", " flag", "flag", "r", "R"]

    def __init__(self):
        self.v = {w: i for i, w in enumerate(self.words)}

    def __call__(self, text, add_special_tokens=False):
        for w in sorted(self.v, key=len, reverse=True):
            if text.startswith(w):
                return {"input_ids": [self.v[w]]}
        return {"input_ids": [self.v[text[0]]] if text[0] in self.v else []}

    def decode(self, ids):
        return self.words[ids[0]]


def test_one_character_first_tokens():
    tok = Tok(); t = tok.v
    tok.v = {k: i for k, i in t.items() if k not in ("Slogans",)}          # "Slogans" is written "S" + "logans"
    drop = label_token_groups(["Slogans", "Red_Herring"], tok, one_char="drop")
    listed = label_token_groups(["Slogans", "Red_Herring"], tok)                # the default
    assert t["S"] not in drop[0] and t["S"] in listed[0]                   # the written first token is kept
    assert t[" slogans"] in drop[0] and drop[1] == listed[1]               # nothing else changes
    assert t["s"] not in listed[0]                                         # a letter from a derived spelling stays out
    pooled = pooled_token_groups({"P": ["Slogans", "Red_Herring"]}, ["P"], tok, one_char="drop")
    assert pooled[0] == sorted(set(drop[0]) | set(drop[1]))
    assert LabelReadout(None, ["Slogans"], tok, rows=(torch.zeros(len(tok.words), 2), torch.ones(2))).groups == [listed[0]]


def _gemma_dir() -> Path | None:
    """model_dir from paths.yaml (repository root) when it names gemma-4-E4B-it (the test's hash is gemma's)."""
    cfg = Path(__file__).resolve().parents[1] / "paths.yaml"
    if not cfg.is_file():
        return None
    vals = {k.strip(): v.split("#")[0].strip() for k, _, v in
            (line.partition(":") for line in cfg.read_text().splitlines() if ":" in line)}
    return Path(vals["model_dir"]) if "gemma-4-E4B-it" in vals.get("model", "") and vals.get("model_dir") else None


GEMMA = _gemma_dir()


@pytest.mark.skipif(GEMMA is None or not GEMMA.exists(), reason="gemma tokenizer not available")
def test_paper_groups_unchanged_under_drop():
    """The SemEval label sets' gemma groups under one_char="drop" hash to what the former default gave."""
    from transformers import AutoTokenizer

    from diagnose_sae.semeval.hierarchy import PARENT, PARENTS
    from diagnose_sae.semeval.prompts import LANGUAGE_NAMES
    from diagnose_sae.semeval.released import load_label_words
    tok, W = AutoTokenizer.from_pretrained(GEMMA), load_label_words()
    lab = lambda t: sorted(x["label"] for x in (W[t]["techniques"] if t == "persuasion" else W[t]))
    g = {t: label_token_groups(lab(t), tok, one_char="drop") for t in ("genre", "topic", "framing", "persuasion")}
    g["parents"] = pooled_token_groups(PARENT, PARENTS, tok, one_char="drop")
    g["langid"] = label_token_groups(LANGUAGE_NAMES, tok, one_char="drop")
    assert hashlib.sha256(json.dumps(g, sort_keys=True).encode()).hexdigest()[:16] == "991e532d09386f8b"


def test_coverage_is_top1_in_any_group():
    top1 = [3, 7, 0, 9, 4]
    hit = top1_in_groups(top1, [[3, 4], [0]])
    assert hit.tolist() == [True, False, True, False, True]
    cov = coverage_check(None, None, top1, [[3, 4], [0]], None, n_miss=0)
    assert cov["coverage"] == pytest.approx(0.6) and cov["miss_examples"].size == 0

    class Echo:  # "generates" token 5 twice; the misses are items 1 and 3
        device = "cpu"
        generate = staticmethod(lambda input_ids, max_new_tokens, **kw: torch.cat(
            [input_ids, torch.full((1, 2), 5)], 1))
    dec = type("T", (), {"decode": staticmethod(lambda ids: " ".join(map(str, ids.tolist())))})
    cov = coverage_check(Echo(), dec, top1, [[3, 4], [0]], lambda k: [k, k], n_miss=1)
    assert cov["miss_examples"].tolist() == ["1: '5 5'"]


def test_profiles_and_linear_logits():
    assert get_profile() is GEMMA_4_E4B_IT and get_profile("Qwen/Qwen3.5-4B") is QWEN_3_5_4B
    g = torch.Generator().manual_seed(0)
    X, E, w = torch.randn(5, 16, generator=g), torch.randn(7, 16, generator=g), torch.rand(16, generator=g) + .5
    E, w = E.double(), w.double()
    lin, cap = final_logits(X, E, w, softcap=None), final_logits(X, E, w, softcap=30.0)
    assert torch.allclose(cap, 30 * torch.tanh(lin / 30))
    ro = LabelReadout(None, ["a", "b"], None, groups=[[0, 1], [2]], rows=(E[:3], w),
                      profile=QWEN_3_5_4B)
    z = final_logits(X, E[:3], w, softcap=None)
    assert torch.allclose(ro.class_logits(X), torch.stack([torch.logsumexp(z[:, :2], -1), z[:, 2]], -1))


def test_pvalue_interval_reads_the_bar():
    null = np.arange(2000.)
    assert pvalue_interval(null, 5000.)["reading"] == "pass"
    assert pvalue_interval(null, 1000.)["reading"] == "fail"
    near = pvalue_interval(null, 1980.5)                                   # 19 of 2,000 above: percentile 99.05
    assert near["percentile"] > 99 and near["reading"] == "undecided"
    assert near["interval"][0] < .01 < near["interval"][1]


def test_q_e_and_grouped_null():
    rng = np.random.default_rng(0); D, V = 40, 300
    E = rng.normal(size=(V, D)); groups = [[0, 1, 2], [3, 4], [5]]
    Q = readout_subspace_E(E, groups)
    assert Q.shape == (D, 3) and np.allclose(Q.T @ Q, np.eye(3))
    assert readout_subspace_E(E, [[0, 1], [0, 1], [5]]).shape[1] == 2      # identical groups share a row
    B = grouped_random_basis(E, np.arange(10, V), [3, 2, 1], rng)
    assert B.shape == (D, 3)
    n = 240; y = [i % 3 for i in range(n)]; grp = np.array([i % 2 for i in range(n)])
    A = rng.normal(size=(n, D)) + np.stack([3 * E[[0, 3, 5][c]] / np.linalg.norm(E[[0, 3, 5][c]]) for c in y])
    assign = np.stack([rng.permutation(n) % 4 for _ in range(3)], 1)
    blocks = gate_blocks(A, assign)
    assert 0 < gate(blocks, Q) < 1 and gate(blocks, basis(np.eye(D))) > .999   # a share of the held-out variance
    r = ladder(A, y, assign, False, Q, E, np.arange(10, V), grp, rng, n_gate_null=20, n_token_null=40, n_perm=40,
               group_sizes=[3, 2, 1], return_nulls=True)
    assert r["perceived"] and r["token_pctile"] == 100 and r["perm_pctile"] == 100
    assert r["delivered"] and r["delivered_interval"] == "undecided"           # 40 draws cannot settle a 1% bar
    assert len(r["nulls"]["perm"]) == 40 and r["n_perm"] == 40


def test_span_prompt_keeps_the_manual_instruction():
    spec = load_manual()["persuasion"]; m = span_manual_block(spec)
    assert "name every technique that applies" in m and "conservative approach" in m
    assert "together with the text spans" not in m
    q = span_question("technique", LABEL_ONLY)
    assert q.endswith(f"use? {LABEL_ONLY}\nAnswer:") and span_question().endswith("use?\nAnswer:")
    assert document_prompt("{article}\n\nGenre:", "x", "M", LABEL_ONLY) == f"M\n\nx\n\nGenre:\n\n{LABEL_ONLY}"
