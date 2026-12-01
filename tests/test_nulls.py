"""Within-group AUC, rank-one stability, the stratified bootstrap, the concept AUC and the
fitting-gain null, on synthetic data."""
import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from diagnose_sae.folds import make_folds
from diagnose_sae.ladder.decide import fit_gain_null
from diagnose_sae.ladder.perceive import concept_auc
from diagnose_sae.stats import fold_stability, perm_pvalue, strat_auc, strat_boot


def test_strat_auc_is_the_plain_auc_with_one_stratum():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 200); s = y + rng.normal(size=200)
    v, per = strat_auc(y, s, np.zeros(200, int))
    assert v == pytest.approx(roc_auc_score(y, s)) and list(per) == ["0"]


def test_strat_auc_ignores_cross_group_pairs():
    # within each group the score is uninformative, but group B scores higher and holds
    # most positives: the pooled AUC is inflated by the group mix, the stratified one is not
    rng = np.random.default_rng(1)
    g = np.repeat([0, 1], 500)
    y = np.r_[rng.random(500) < 0.1, rng.random(500) < 0.9].astype(int)
    s = g * 3.0 + rng.normal(size=1000)
    assert roc_auc_score(y, s) > 0.8
    v, _ = strat_auc(y, s, g)
    assert abs(v - 0.5) < 0.1


def test_fold_stability():
    d = np.array([1.0, 0.0, 0.0])
    assert fold_stability(np.stack([d, d, 2 * d])) == pytest.approx(1.0)
    assert fold_stability(np.eye(3)) == pytest.approx(0.0)
    assert fold_stability(d[None]) is None


def test_strat_boot_resamples_units():
    v = np.array([1.0, 1.0, 1.0, 5.0, 5.0, 5.0])
    m, ci = strat_boot(v, units=[0, 0, 0, 1, 1, 1], n=500)
    assert m == pytest.approx(3.0)
    assert ci[0] <= 1.0 + 1e-9 and ci[1] >= 5.0 - 1e-9          # two units: the mean is 1, 3 or 5
    m, ci = strat_boot(v, units=[0, 0, 0, 1, 1, 1], strata=[0, 0, 0, 1, 1, 1], n=200)
    assert ci == [pytest.approx(3.0), pytest.approx(3.0)]         # one unit per stratum: fixed


def test_perm_pvalue_counts_ties_against():
    assert perm_pvalue(1.0, [0.0] * 199) == pytest.approx(1 / 200)
    assert perm_pvalue(1.0, [0.0] * 198 + [1.0]) == pytest.approx(2 / 200)


def test_concept_auc_finds_a_planted_concept():
    rng = np.random.default_rng(2)
    n, D = 300, 20
    labels = list(rng.choice(["a", "b", "c"], n))
    A = rng.normal(size=(n, D))
    for k, c in enumerate("abc"):
        A[np.array(labels) == c, k] += 2.0
    assign = make_folds(labels, 4, 2, 0)
    r = concept_auc(A, labels, assign, False)
    assert r["mean"] > 0.9 and set(r["per_class"]) == {"a", "b", "c"}
    noise = concept_auc(rng.normal(size=(n, D)), labels, assign, False)
    assert abs(noise["mean"] - 0.5) < 0.1
    grouped = concept_auc(A, labels, assign, False, groups=np.arange(n) % 2)
    assert grouped["within_groups"] and grouped["mean"] > 0.9


def test_fit_gain_null_separates_a_biased_rule_from_a_good_one():
    rng = np.random.default_rng(3)
    K, n = 3, 400

    def scores(bias):
        y = rng.integers(0, K, n)
        S = rng.normal(scale=0.5, size=(n, K)); S[np.arange(n), y] += 2.0
        return S + np.asarray(bias), y

    Str, ytr = scores((0.0, -3.0, -3.0)); Sev, yev = scores((0.0, -3.0, -3.0))
    biased = fit_gain_null(Str, ytr, Sev, yev, K, np.random.default_rng(0), n_perm=40)
    assert biased["observed"] > 0.2 and biased["biased"]
    Str, ytr = scores((0.0, 0.0, 0.0)); Sev, yev = scores((0.0, 0.0, 0.0))
    good = fit_gain_null(Str, ytr, Sev, yev, K, np.random.default_rng(0), n_perm=40)
    assert abs(good["observed"]) < 0.05 and not good["biased"]
    assert good["null_median"] < 0                     # shuffled fits damage a good answer
