"""The decide rung on synthetic data: calibration and the concept swap."""
import numpy as np
import pytest

from diagnose_sae.ladder.decide import (
    balanced_accuracy,
    calibrate,
    concept_swap,
    fit_offsets_coordinate,
    fit_offsets_coordinate_fixed,
    fit_offsets_grid2d,
)

rng0 = np.random.default_rng(3)


def biased_scores(n=600, K=3, bias=(0.0, -3.0, -3.0)):
    """Scores that rank items correctly but carry a fixed lean toward class 0."""
    y = rng0.integers(0, K, n)
    S = rng0.normal(scale=0.5, size=(n, K))
    S[np.arange(n), y] += 2.0
    return S + np.asarray(bias), y


def test_balanced_accuracy_single_and_multi_label():
    y = np.array([0, 0, 1, 1]); p = np.array([0, 1, 1, 1])
    assert balanced_accuracy(y, p, 2) == pytest.approx((0.5 + 1.0) / 2)
    G = np.array([[1, 0], [1, 1], [0, 1]], bool); p = np.array([0, 1, 1])
    assert balanced_accuracy(G, p) == pytest.approx((0.5 + 1.0) / 2)


@pytest.mark.parametrize("fit", [
    lambda S, y: fit_offsets_coordinate(S, y, 3),
    lambda S, y: fit_offsets_grid2d(S, y),
    lambda S, y: fit_offsets_coordinate_fixed(S, y, 3, -6, 6, 49, 3),
])
def test_fitted_offsets_remove_a_planted_lean(fit):
    S, y = biased_scores()
    raw = balanced_accuracy(y, S.argmax(1), 3)
    o = fit(S, y)
    assert balanced_accuracy(y, (S + o).argmax(1), 3) > raw + 0.2


def test_subtracted_offsets_match_added_ones():
    S, y = biased_scores()
    o = fit_offsets_coordinate_fixed(S, y, 3, -6, 6, 49, 3, subtract=True)
    assert balanced_accuracy(y, (S - o).argmax(1), 3) > balanced_accuracy(y, S.argmax(1), 3) + 0.2


def test_calibrate_reports_every_column():
    S, y = biased_scores()
    out = calibrate(S[:400], y[:400], S[400:], y[400:], 3, prior=[0.0, -3.0, -3.0],
                    groups_train=np.arange(400) % 2, groups_eval=np.arange(200) % 2)
    assert {"raw", "pmi", "fitted_pooled", "fitted_per_group"} <= set(out)
    assert out["fitted_pooled"]["bacc"] > out["raw"]["bacc"]
    assert out["pmi"]["bacc"] > out["raw"]["bacc"]      # here the lean *is* the prior


def planted_docs(n=240, D=12, K=3):
    y = np.repeat(np.arange(K), n // K)
    A = rng0.normal(scale=0.3, size=(n, D))
    A[np.arange(n), y] += 2.0                          # class k lives on dimension k
    assign = np.stack([rng0.permutation(np.arange(n) % 4) for _ in range(3)], 1)
    return A, [[int(k)] for k in y], assign


def test_swap_moves_the_answer_when_the_readout_reads_the_concept():
    A, gold, assign = planted_docs()
    reads_C = lambda X, i: np.log(np.exp(X[:, :3]) / np.exp(X[:, :3]).sum(1, keepdims=True)) \
        - np.log1p(-np.exp(X[:, :3]) / np.exp(X[:, :3]).sum(1, keepdims=True))
    r = concept_swap(A, gold, assign, False, reads_C, np.random.default_rng(0), n_donors=3)
    assert r["specific"] > 1.0 and r["specific_ci"][0] > 0
    assert r["into_donor_swap"] > 0.5 and r["into_donor_control"] < 0.1
    # same-class items differ less along C than items of different classes, so the
    # size-matched control is usually the smaller change (as for language ID in the paper)
    assert 0 < r["size_ratio_median"] <= 1.0


def test_swap_has_no_effect_when_the_readout_ignores_the_concept():
    A, gold, assign = planted_docs()
    ignores_C = lambda X, i: np.stack([X[:, 5], X[:, 6], X[:, 7]], 1)   # dimensions outside C
    r = concept_swap(A, gold, assign, False, ignores_C, np.random.default_rng(0), n_donors=3)
    assert abs(r["specific"]) < 0.2 and r["into_donor_swap"] < 0.1


def test_swap_with_given_bases_equals_its_own_fit():
    from diagnose_sae.concept import basis, contrasts
    A, gold, assign = planted_docs()
    Cs = [basis(contrasts(A[assign[:, 0] != s].astype(np.float32),
                          [g[0] for g, t in zip(gold, assign[:, 0] != s) if t], False)).astype(np.float64)
          for s in range(4)]
    ro = lambda X, i: X[:, :3]
    a = concept_swap(A, gold, assign, False, ro, np.random.default_rng(0), n_donors=2)
    b = concept_swap(A, gold, assign, False, ro, np.random.default_rng(0), n_donors=2, Cs=Cs)
    assert a["specific"] == b["specific"] and a["ranks"] == b["ranks"]


def test_borrowed_bases_without_borrowing_are_the_groups_own():
    from diagnose_sae.concept import basis, contrasts
    from diagnose_sae.ladder.decide import borrowed_bases
    from diagnose_sae.ladder.perceive import group_data
    A, gold, assign = planted_docs()
    g = np.arange(len(A)) % 2
    lab = [x[0] for x in gold]
    data = group_data({k: A[g == k] for k in (0, 1)}, {k: [lb for lb, t in zip(lab, g == k) if t] for k in (0, 1)},
                      {k: assign[g == k] for k in (0, 1)}, [0, 1, 2], False)
    Cs = borrowed_bases(data, 0, False, lam=0.0)
    A0, a0 = A[g == 0], assign[g == 0]
    own = basis(contrasts(A0[a0[:, 0] != 1].astype(np.float32), [lb for lb, t in zip(np.array(lab)[g == 0],
                                                                                    a0[:, 0] != 1) if t], False))
    assert np.allclose(np.abs(Cs[1].T @ own), np.eye(own.shape[1]), atol=1e-5)


def test_projecting_out_C_removes_a_readout_that_reads_it():
    from diagnose_sae.concept import basis, contrasts
    from diagnose_sae.ladder.decide import projection_auc
    A, gold, assign = planted_docs()
    y = np.array([g[0] for g in gold]); Y = np.eye(3)[y]
    Cs = [basis(contrasts(A[assign[:, 0] != s], list(y[assign[:, 0] != s]), False)) for s in range(4)]
    clean, proj = projection_auc(A, Y, assign, Cs, lambda X: X[:, :3])
    assert clean > 0.95 and abs(proj - 0.5) < 0.1


def test_fold_protocol_fit_threshold_and_gain_null():
    from diagnose_sae.ladder.decide import fit_threshold, fold_gain_null, held_out, predict_threshold, strat_boot_bacc
    n = 800
    y = rng0.integers(0, 2, n); m = 2.0 * y + rng0.normal(size=n) + 3.0   # ranks well, always says yes
    t = fit_threshold(m, y)
    assert 3.5 < t < 5.5 and balanced_accuracy(y, (m > t).astype(int), 2) > 0.8
    fold, lang = np.arange(n) % 4, np.arange(n) % 2
    pred = held_out(m, y, fold, fit_threshold, predict_threshold)
    assert (pred == held_out(m, y, fold, fit_threshold, predict_threshold, groups=lang)).mean() > 0.9
    r = fold_gain_null(m, y, fold, lang, 2, np.random.default_rng(1), 30, fit_threshold, predict_threshold)
    r2 = fold_gain_null(m, y, fold, lang, 2, np.random.default_rng(1), 30, fit_threshold, predict_threshold)
    assert r == r2 and r["observed"] > 0.25 and r["pctile"] == 100.0
    raw = predict_threshold(m, None)
    assert r["observed"] == pytest.approx(balanced_accuracy(y, pred, 2) - balanced_accuracy(y, raw, 2))
    lo, hi = strat_boot_bacc(y, pred, 2, lang, ref=raw, n=200)
    assert 0 < lo < r["observed"] < hi
