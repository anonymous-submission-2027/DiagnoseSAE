"""Unit tests for the exact readout, the concept subspace and the set statistics.

Synthetic weights throughout; nothing here needs the model file."""
import numpy as np
import pytest
import torch

from diagnose_sae.concept import basis, contrasts
from diagnose_sae.readout import (
    EPS,
    SOFTCAP,
    LabelReadout,
    TechniqueReadout,
    final_logits,
    restricted_log_odds,
    yesno_groups,
    yesno_margin,
)
from diagnose_sae.stats import boot_ci, set_lo, set_lo_scores

rng = np.random.default_rng(0)
D = 16


def _reference_logits(x, E, w):
    """The readout written out directly for one residual vector."""
    xn = x / np.sqrt(np.mean(x ** 2) + EPS) * w
    return SOFTCAP * np.tanh(E @ xn / SOFTCAP)


def test_final_logits_matches_formula():
    X = rng.normal(size=(5, D)) * 3; E = rng.normal(size=(7, D)); w = rng.normal(size=D)
    Z = final_logits(torch.tensor(X), torch.tensor(E), torch.tensor(w)).numpy()
    for i in range(5):
        np.testing.assert_allclose(Z[i], _reference_logits(X[i], E, w), rtol=1e-12, atol=1e-12)
    assert np.abs(Z).max() < SOFTCAP


def test_restricted_log_odds_recovers_softmax():
    z = torch.tensor(rng.normal(size=(4, 6)) * 5)
    l = restricted_log_odds(z).numpy()
    p = torch.softmax(z, -1).numpy()
    np.testing.assert_allclose(1 / (1 + np.exp(-l)), p, rtol=1e-12)


def test_label_readout_pools_spellings():
    groups = [[3, 7], [1], [5, 9, 11]]
    ids = sorted({i for g in groups for i in g})
    E = rng.normal(size=(len(ids), D)); w = rng.normal(size=D)
    ro = LabelReadout(None, ["a", "b", "c"], None, groups=groups, rows=(torch.tensor(E), torch.tensor(w)))
    X = rng.normal(size=(3, D))
    got = ro.np(X)
    col = {i: n for n, i in enumerate(ids)}
    for i in range(3):
        z = _reference_logits(X[i], E, w)
        zc = np.array([np.logaddexp.reduce(z[[col[t] for t in g]]) for g in groups])
        ref = [zc[k] - np.logaddexp.reduce(np.delete(zc, k)) for k in range(3)]
        np.testing.assert_allclose(got[i], ref, rtol=1e-12, atol=1e-12)
    # differentiable: the Jacobian is finite and non-zero
    Xt = torch.tensor(X, requires_grad=True)
    ro(Xt)[:, 0].sum().backward()
    assert torch.isfinite(Xt.grad).all() and Xt.grad.abs().sum() > 0


def _technique_setup():
    # two parents; techniques 'aa' and 'ab' share their first token (10) and branch on
    # the second token (20 vs 21), like the 'Appeal to ...' family
    classes = ["aa", "ab", "b"]
    seqs = {"aa": [10, 20], "ab": [10, 21], "b": [12]}
    parent_of = {"aa": "P", "ab": "Q", "b": "Q"}
    E = rng.normal(size=(2, D)); w = rng.normal(size=D)       # rows for first ids [10, 12]
    ro = TechniqueReadout(None, classes, seqs, ["P", "Q"], parent_of, rows=(torch.tensor(E), torch.tensor(w)))
    return ro, E, w


def test_technique_readout_scores_and_parents():
    ro, E, w = _technique_setup()
    X = rng.normal(size=(2, D)); T = np.array([-0.5, -2.0, 0.0])
    S = ro.tech_scores(X, T)
    for i in range(2):
        z = _reference_logits(X[i], E, w)                    # [z10, z12]
        np.testing.assert_allclose(S[i], [z[0] - 0.5, z[0] - 2.0, z[1]], rtol=1e-12)
    P = ro.parent_scores(S)
    np.testing.assert_allclose(P[:, 0], S[:, 0])
    np.testing.assert_allclose(P[:, 1], np.logaddexp(S[:, 1], S[:, 2]))
    # the differentiable form agrees with the numpy path
    lo = ro.np(X, T)
    np.testing.assert_allclose(lo[:, 0], set_lo_scores(P, [0]), rtol=1e-10)


def test_greedy_parent_follows_first_token_then_clean_branch():
    ro, _, _ = _technique_setup()
    # first token 10 wins; the clean continuation prefers token 21 -> 'ab' -> parent Q
    assert ro.greedy_parent(np.array([5.0, 1.0]), {"aa": [-3.0], "ab": [-0.1], "b": []}) == 1
    # ... or token 20 -> 'aa' -> parent P
    assert ro.greedy_parent(np.array([5.0, 1.0]), {"aa": [-0.1], "ab": [-3.0], "b": []}) == 0
    # first token 12 wins -> 'b' -> Q, whatever the tails say
    assert ro.greedy_parent(np.array([1.0, 5.0]), {"aa": [0.0], "ab": [-9.0], "b": []}) == 1


def test_set_lo_matches_softmax_mass():
    z = rng.normal(size=(3, 5)) * 4
    l = restricted_log_odds(torch.tensor(z)).numpy()
    p = torch.softmax(torch.tensor(z), -1).numpy()
    for G in ([0], [1, 3], [0, 2, 4]):
        pg = p[:, G].sum(1)
        np.testing.assert_allclose(set_lo(l, G), np.log(pg / (1 - pg)), rtol=1e-10)
        np.testing.assert_allclose(set_lo_scores(z, G), np.log(pg / (1 - pg)), rtol=1e-10)
    np.testing.assert_allclose(set_lo(l, [2]), l[:, 2], rtol=1e-12)


def test_set_lo_is_not_clipped():
    # the old sigmoid-sum form capped |l_G| at 27.6
    l = restricted_log_odds(torch.tensor([[60.0, 0.0, 0.0]])).numpy()   # l_0 = 60 - log 2
    assert set_lo(l, [0])[0] == pytest.approx(60.0 - np.log(2.0), rel=1e-12)
    assert set_lo(l, [1, 2])[0] == pytest.approx(-(60.0 - np.log(2.0)), rel=1e-12)


def test_contrasts_single_and_multi_label():
    A = rng.normal(size=(30, D))
    lab = ["x"] * 10 + ["y"] * 10 + ["z"] * 10
    U = contrasts(A, lab, False)
    assert U.shape == (3, D)
    np.testing.assert_allclose(U.sum(0), 0, atol=1e-12)
    multi = [["x"]] * 12 + [["x", "y"]] * 12 + [["z"]] * 3 + [["y"]] * 3
    Um = contrasts(A, multi, True)                  # 'z' has only 3 positives: dropped
    assert Um.shape == (2, D)
    m = np.array(["x" in l for l in multi])
    np.testing.assert_allclose(Um[0], A[m].mean(0) - A[~m].mean(0))
    assert contrasts(A, [["x"]] * 30, True) is None


def test_basis_orthonormal_rank_and_dtype():
    U = rng.normal(size=(3, D))
    U = np.vstack([U, U[0] + U[1]])                 # rank 3
    C = basis(U)
    assert C.shape == (D, 3)
    np.testing.assert_allclose(C.T @ C, np.eye(3), atol=1e-10)
    assert basis(U, rank=2).shape == (D, 2)
    assert basis(U.astype(np.float32)).dtype == np.float32
    assert basis(U).dtype == np.float64


def test_boot_ci_brackets_the_mean():
    x = rng.normal(loc=2.0, size=500)
    lo, hi = boot_ci(x)
    assert lo < x.mean() < hi and hi - lo < 0.5


def test_yesno_groups_pool_both_cases_unspaced():
    ids = {"Yes": [7, 1], "yes": [3], "No": [9], "no": [4, 2], " Yes": [5]}
    tok = lambda f, add_special_tokens=False: {"input_ids": ids[f]}
    assert yesno_groups(tok) == [[3, 7], [4, 9]]


def test_yesno_margin_pools_each_group():
    L = rng.normal(size=(5, 6)); ids = [10, 11, 12, 13, 14, 15]
    m = yesno_margin(L, ids, [[11, 14], [12]])
    np.testing.assert_allclose(m, np.logaddexp(L[:, 1], L[:, 4]) - L[:, 2], atol=1e-12)
