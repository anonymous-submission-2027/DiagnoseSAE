"""Perceive and deliver on synthetic activations with a planted class signal."""
import numpy as np

from diagnose_sae.concept import basis
from diagnose_sae.folds import iter_folds, residualise
from diagnose_sae.ladder.deliver import (
    grouped_random_direction,
    ladder,
    ladder_yesno,
    ladder_yesno_borrowed,
    readout_direction_E,
    transmission,
    variance_in,
)
from diagnose_sae.ladder.perceive import (
    affinity,
    direction_auc,
    fit_folds,
    fold_directions,
    fold_directions_borrowed,
    group_data,
    permute_within,
    share_in_class_span,
)

D, N, K = 40, 360, 3
rng0 = np.random.default_rng(1)


def planted(signal_dirs, strength=3.0):
    """N documents in K classes; class k is shifted along signal_dirs[k]."""
    y = np.repeat(np.arange(K), N // K)
    A = rng0.normal(size=(N, D))
    for k in range(K):
        A[y == k] += strength * signal_dirs[k]
    assign = np.stack([rng0.permutation(np.arange(N) % 4) for _ in range(3)], 1)
    return A, [f"c{k}" for k in y], assign


def unit(i):
    v = np.zeros(D); v[i] = 1.0
    return v


def test_folds_cover_every_document_once_per_repeat():
    assign = np.stack([np.arange(12) % 4, (np.arange(12) + 1) % 4], 1)
    folds = list(iter_folds(assign))
    assert len(folds) == 8
    for r in range(2):
        ho = np.sum([h for _, h in folds[4 * r: 4 * r + 4]], 0)
        assert (ho == 1).all()


def test_residualise_removes_group_means_and_covariate():
    g = np.array(["a"] * 50 + ["b"] * 50)
    x = rng0.normal(size=100)
    A = rng0.normal(size=(100, 5)) + 4 * (g == "a")[:, None] + 2 * x[:, None]
    R = residualise(A, groups=g, covariates=[x])
    assert abs(R[g == "a"].mean() - R[g == "b"].mean()) < 1e-10
    assert abs(np.corrcoef(R[:, 0], x)[0, 1]) < 1e-10


def test_stability_real_beats_permuted():
    A, labels, assign = planted([unit(0), unit(1), unit(2)])
    real = affinity([f.C for f in fit_folds(A, labels, assign, False)])
    perm = affinity([f.C for f in fit_folds(A, permute_within(labels, np.zeros(N), rng0), assign, False)])
    assert real > 0.9 and real > perm + 0.3


def test_permute_within_keeps_groups():
    labels = list("aabbccdd"); groups = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    p = permute_within(labels, groups, np.random.default_rng(0))
    assert sorted(p[:4]) == sorted(labels[:4]) and sorted(p[4:]) == sorted(labels[4:])


def test_permute_within_one_group_is_a_global_permutation():
    labels = list("abcdefgh")
    p = permute_within(labels, np.zeros(8), np.random.default_rng(0))
    assert p == [labels[i] for i in np.random.default_rng(0).permutation(8)]


def test_transmission_high_when_signal_lies_in_Q_and_low_otherwise():
    A, labels, assign = planted([unit(0), unit(1), unit(2)])
    fits = fit_folds(A, labels, assign, False)
    Q_in = basis(np.stack([unit(0), unit(1), unit(2)]))
    Q_out = basis(np.stack([unit(10), unit(11), unit(12)]))
    assert np.mean(transmission(fits, Q_in)) > 0.9
    assert np.mean(transmission(fits, Q_out)) < 0.1


def test_ladder_flags_delivered_and_not_delivered():
    A, labels, assign = planted([unit(0), unit(1), unit(2)])
    E = rng0.normal(size=(500, D)); frame = np.arange(500)
    groups = np.zeros(N)
    on = ladder(A, labels, assign, False, basis(np.stack([unit(0), unit(1), unit(2)])), E, frame, groups,
                np.random.default_rng(0), n_gate_null=50, n_token_null=50, n_perm=10)
    off = ladder(A, labels, assign, False, basis(np.stack([unit(10), unit(11), unit(12)])), E, frame,
                 groups, np.random.default_rng(0), n_gate_null=50, n_token_null=50, n_perm=10)
    assert on["perceived"] and on["delivered"] and on["gate_pctile"] == 100.0
    assert off["perceived"] and not off["delivered"]


def test_variance_in_full_space_is_total_variance():
    X = rng0.normal(size=(30, 6)); Xc = X - X.mean(0)
    assert abs(variance_in(Xc, np.eye(6)) - (Xc ** 2).sum(1).mean()) < 1e-10


def yesno(signal, strength=4.0):
    """N documents, a third with the label; those are shifted along `signal`."""
    y = (np.arange(N) % 3 == 0).astype(float)
    A = rng0.normal(size=(N, D)) + strength * y[:, None] * signal
    assign = np.stack([rng0.permutation(np.arange(N) % 4) for _ in range(3)], 1)
    return A, y, assign


def test_fold_directions_find_the_planted_direction():
    A, y, assign = yesno(unit(0))
    C = fold_directions(A, y, assign)
    assert C.shape == (12, D) and np.allclose(np.linalg.norm(C, axis=1), 1)
    assert (C[:, 0] > 0.9).all()
    trs = [tr for tr, _ in iter_folds(assign)]
    assert direction_auc(A, y, trs, C) > 0.9
    assert direction_auc(A, y, trs, C, groups=np.arange(N) % 2) > 0.9


def test_fold_directions_borrowed_without_borrowing_is_the_groups_own():
    A, y, assign = yesno(unit(0))
    g = np.arange(N) % 2
    data = group_data({k: A[g == k] for k in (0, 1)}, {k: [["x"] if v else [] for v in y[g == k]] for k in (0, 1)},
                      {k: assign[g == k] for k in (0, 1)}, ["x"], True)
    own = fold_directions(A[g == 0], y[g == 0], assign[g == 0])
    assert np.allclose(fold_directions_borrowed(data, 0, lam=0), own, atol=1e-12)
    assert (np.sum(fold_directions_borrowed(data, 0) * own, 1) > 0.9).all()


def test_readout_direction_and_its_null_draw():
    E = rng0.normal(size=(50, D))
    q = readout_direction_E(E, [[1, 2], [3, 4]])
    d = E[[1, 2]].mean(0) - E[[3, 4]].mean(0)
    assert np.allclose(q, d / np.linalg.norm(d))
    r = grouped_random_direction(E, np.arange(50), [2, 2], np.random.default_rng(0))
    assert abs(np.linalg.norm(r) - 1) < 1e-12


def test_ladder_yesno_flags_delivered_and_not_delivered():
    A, y, assign = yesno(unit(0))
    E = rng0.normal(size=(500, D)); frame = np.arange(500); groups = np.zeros(N)
    kw = dict(n_gate_null=50, n_token_null=50, n_perm=20)
    on = ladder_yesno(A, y, assign, unit(0), E, frame, groups, np.random.default_rng(0), [2, 2], **kw)
    off = ladder_yesno(A, y, assign, unit(10), E, frame, groups, np.random.default_rng(0), [2, 2], **kw)
    assert on["perceived"] and on["delivered"] and on["r_q"] == 1 and on["tau"] > 0.8
    assert off["perceived"] and not off["delivered"]
    # tau on one direction equals the subspace form with a rank-one C and Q
    fits = fit_folds(A, ["a" if v else "b" for v in y], assign, False)
    assert abs(np.mean(transmission(fits, unit(0)[:, None])) - on["tau"]) < 1e-10


def test_ladder_yesno_borrowed_runs_on_each_group():
    A, y, assign = yesno(unit(0))
    g = np.arange(N) % 2
    data = group_data({k: A[g == k] for k in (0, 1)}, {k: [["x"] if v else [] for v in y[g == k]] for k in (0, 1)},
                      {k: assign[g == k] for k in (0, 1)}, ["x"], True)
    E = rng0.normal(size=(500, D))
    r = ladder_yesno_borrowed(data, 1, unit(0), E, np.arange(500), np.random.default_rng(0),
                              np.random.default_rng(1), [2, 2], n_gate_null=20, n_token_null=20, n_perm=10)
    assert r["n"] == (g == 1).sum() and r["n_perm"] == 10 and r["delivered"]


def test_share_in_class_span_inside_and_outside():
    y = (np.arange(N) % 3 > 0).astype(float); cls = np.where(np.arange(N) % 3 == 1, "a", "b")
    cls = np.where(y == 1, cls, None)
    A = rng0.normal(size=(N, D)) * 0.1
    inside = A + 3 * (cls == "a")[:, None] * unit(1)    # presence is one type's shift
    outside = inside + 6 * y[:, None] * unit(3)          # plus a larger shift every positive shares
    assert share_in_class_span(inside, y, cls, ["a", "b"], min_n=5) > 0.99
    assert share_in_class_span(outside, y, cls, ["a", "b"], min_n=5) < 0.2
