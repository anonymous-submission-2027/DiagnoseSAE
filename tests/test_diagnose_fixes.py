"""diagnose(): the yes/no route, the swap's document interval, within-group AUCs, calibration over
fold repeats, the label-free correction, the soft-cap note and the two-sided Deliver verdict."""
import numpy as np
import pytest
import torch

from diagnose_sae.concept import basis
from diagnose_sae.diagnose import diagnose
from diagnose_sae.folds import make_folds
from diagnose_sae.ladder.decide import balanced_accuracy, concept_swap
from diagnose_sae.ladder.deliver import ScoreSide, deliver_two_sided, ladder, readout_direction_E
from diagnose_sae.models import ModelProfile
from diagnose_sae.readout import LabelReadout, yesno_pair
from diagnose_sae.stats import auc, strat_auc

D, N = 24, 240
FAST = dict(n_gate_null=20, n_token_null=40, n_perm=20, n_cov=50, n_donors=2, n_gain_perm=20)


def toy_readout(K, scale=3.0, profile=None, groups=None, extra=None):
    """Class k is read from dimension k (or from the rows in `extra`); one token per class unless `groups`."""
    rows = torch.zeros(K if extra is None else len(extra), D, dtype=torch.float64)
    if extra is None:
        rows[:, :K] = scale * torch.eye(K, dtype=torch.float64)
    else:
        rows[:] = torch.as_tensor(np.asarray(extra))
    kw = {} if profile is None else {"profile": profile}
    ro = LabelReadout(None, [str(k) for k in range(K)], None, groups=groups or [[k] for k in range(K)],
                      rows=(rows, torch.ones(D, dtype=torch.float64)), **kw)
    E = np.concatenate([rows.numpy(), np.random.default_rng(9).normal(size=(300, D))])
    return ro, E


def binary(names=("Ja", "Nein"), seed=0, groups=False):
    """Two classes; 'yes' items shift dimension 0 (the yes token's row), 'no' items dimension 1."""
    rng = np.random.default_rng(seed)
    y = np.repeat([1, 0], N // 2)
    A = rng.normal(scale=0.3, size=(N, D))
    A[y == 1, 0] += 2.0
    A[y == 0, 1] += 2.0
    A[:, -1] += 6.0
    g = np.tile(["x", "y"], N // 2)
    if groups:
        A[g == "x", 0] += 1.0                                  # group x leans towards yes
    labels = [names[0] if v else names[1] for v in y]
    return A, labels, g


# ----------------------------------------------------------------------------- 1. yes/no routing

def test_yesno_pair_detection():
    assert yesno_pair(["Ja", "Nein"]) == 0
    assert yesno_pair(["no", "yes"]) == 1
    assert yesno_pair(["NON", "Oui"]) == 1
    assert yesno_pair(["sí", "no"]) == 0 and yesno_pair(["false", "True"]) == 1
    assert yesno_pair(["a", "b"]) is None and yesno_pair(["yes", "no", "maybe"]) is None


def test_yesno_is_read_as_one_direction():
    A, labels, _ = binary()
    ro, E = toy_readout(2)
    d = diagnose(A, labels, readout=ro, E=E, classes=["Ja", "Nein"], frame_ids=np.arange(2, len(E)),
                 swap=False, calibration=False, **FAST)
    assert d.perceive_deliver["r_q"] == 1 and "yes/no direction" in d.readout and "'Ja' group" in d.readout
    assert "yes/no direction" in d.report()
    # the same as the paper's one-direction cell
    from diagnose_sae.folds import make_folds as mf
    from diagnose_sae.ladder.deliver import ladder_yesno
    assign = mf(labels, 4, 3, 0)
    yn = ladder_yesno(A, [int(l == "Ja") for l in labels], assign, readout_direction_E(E, ro.groups), E,
                      np.arange(2, len(E)), np.zeros(N, int), np.random.default_rng(0), [1, 1],
                      n_gate_null=20, n_token_null=40, n_perm=20)
    assert d.perceive_deliver["tau"] == pytest.approx(yn["tau"], abs=1e-12)
    assert d.deliver["tau"] == pytest.approx(yn["tau"], abs=1e-12)
    # opting out reads the two classes as a rank-2 Q_E
    d2 = diagnose(A, labels, readout=ro, E=E, classes=["Ja", "Nein"], frame_ids=np.arange(2, len(E)),
                  yesno=False, swap=False, calibration=False, two_sided=False, **FAST)
    assert d2.perceive_deliver["r_q"] == 2 and "class subspace" in d2.readout


def test_yesno_forced_and_order():
    A, labels, _ = binary(names=("pos", "neg"))
    ro, E = toy_readout(2)
    kw = dict(readout=ro, E=E, frame_ids=np.arange(2, len(E)), swap=False, calibration=False, two_sided=False, **FAST)
    auto = diagnose(A, labels, classes=["pos", "neg"], **kw)
    assert auto.perceive_deliver["r_q"] == 2                    # not a known pair: two classes
    forced = diagnose(A, labels, classes=["pos", "neg"], yesno=True, **kw)
    assert forced.perceive_deliver["r_q"] == 1 and "'pos' group minus 'neg'" in forced.readout
    # a known pair in the other order: "yes" is still the pair's first name
    A2, labels2, _ = binary(names=("yes", "no"))
    d = diagnose(A2, labels2, classes=["no", "yes"], **{**kw, "readout": toy_readout(2)[0]})
    assert "'yes' group minus 'no'" in d.readout
    with pytest.raises(ValueError):
        diagnose(A, [["pos"]] * N, classes=["pos", "neg"], yesno=True, **kw)


# ----------------------------------------------------------------------------- 3. swap interval over documents

def test_swap_interval_over_documents_by_default():
    A, labels, g = binary()
    ro, E = toy_readout(2)
    d = diagnose(A, labels, readout=ro, E=E, classes=["Ja", "Nein"], frame_ids=np.arange(2, len(E)),
                 calibration=False, two_sided=False, **FAST)
    assert d.decide["ci_unit"] == "item" and "interval over documents" in d.report()
    gold = [[0] if l == "Ja" else [1] for l in labels]
    assign = make_folds(labels, 4, 3, 0)
    f = lambda X, i: ro.np(X)
    one = concept_swap(A, gold, assign, False, f, np.random.default_rng(0), n_donors=2, unit="item")
    strat = concept_swap(A, gold, assign, False, f, np.random.default_rng(0), n_donors=2, unit="item",
                         strata=np.zeros(N, int))
    assert one["specific_ci"] == strat["specific_ci"]            # one stratum: the ordinary item bootstrap
    by_g = concept_swap(A, gold, assign, False, f, np.random.default_rng(0), n_donors=2, unit="item", strata=g)
    assert by_g["specific"] == pytest.approx(one["specific"]) and by_g["specific_ci"] != one["specific_ci"]
    pair = concept_swap(A, gold, assign, False, f, np.random.default_rng(0), n_donors=2)
    assert pair["ci_unit"] == "pair"                             # the function's own default is unchanged


# ----------------------------------------------------------------------------- 4. AUCs within groups

def test_aucs_within_groups_when_groups_given():
    A, labels, g = binary(groups=True)
    ro, E = toy_readout(2)
    kw = dict(readout=ro, E=E, classes=["Ja", "Nein"], frame_ids=np.arange(2, len(E)), swap=False,
              two_sided=False, **FAST)
    d = diagnose(A, labels, groups=g, **kw)
    S = ro.np(A); y = np.array([l == "Ja" for l in labels], float)
    assert d.calibration["output_auc_within_groups"]
    assert d.calibration["output_auc"]["Ja"] == pytest.approx(strat_auc(y, S[:, 0], g)[0])
    assert d.perceive_deliver["concept_auc_within_groups"]
    d0 = diagnose(A, labels, **kw)
    assert not d0.calibration["output_auc_within_groups"]
    assert d0.calibration["output_auc"]["Ja"] == pytest.approx(auc(y, S[:, 0]))
    # the multi-class path passes auc_within_groups to the ladder
    A3, lab3, ro3, E3 = three_class()
    g3 = np.tile(["x", "y"], len(A3) // 2)
    d3 = diagnose(A3, lab3, readout=ro3, E=E3, classes=["a", "b", "c"], frame_ids=np.arange(3, len(E3)),
                  groups=g3, swap=False, calibration=False, two_sided=False, **FAST)
    assign = make_folds(lab3, 4, 3, 0)
    from diagnose_sae.folds import residualise
    ref = ladder(residualise(A3, g3), lab3, assign, False, basis(ro3.E.numpy()), E3, np.arange(3, len(E3)), g3,
                 np.random.default_rng(0), n_gate_null=1, n_token_null=1, n_perm=1, auc_within_groups=True)
    assert d3.perceive_deliver["concept_auc"] == pytest.approx(ref["concept_auc"])


def three_class(bias=0.0, seed=0, readout_kw=None):
    rng = np.random.default_rng(seed)
    y = np.repeat(np.arange(3), 300 // 3)
    A = rng.normal(scale=0.3, size=(300, D))
    A[np.arange(300), y] += 2.5
    A[:, 0] += bias
    A[:, -1] += 6.0
    ro, E = toy_readout(3, **(readout_kw or {}))
    return A, [["a", "b", "c"][k] for k in y], ro, E


# ----------------------------------------------------------------------------- 5. calibration

def test_calibration_over_repeats_and_prior():
    A, labels, ro, E = three_class(bias=3.5)
    kw = dict(readout=ro, E=E, classes=["a", "b", "c"], frame_ids=np.arange(3, len(E)), swap=False,
              two_sided=False, **FAST)
    content_free = np.zeros(D); content_free[0] = 3.5; content_free[-1] = 6.0
    prior = ro.class_logits(torch.as_tensor(content_free[None])).numpy()[0]
    d = diagnose(A, labels, prior_scores=prior, **kw)
    c = d.calibration
    assert len(c["bacc_by_repeat"]) == 3
    assert c["bacc_fitted"] == pytest.approx(np.mean(c["bacc_by_repeat"]))
    assert c["bacc_fitted_range"] == [min(c["bacc_by_repeat"]), max(c["bacc_by_repeat"])]
    assert c["fit_gain"]["observed"] == pytest.approx(c["bacc_by_repeat"][0] - c["bacc_raw"])
    # the label-free correction removes the shared lean
    assert c["pmi"]["bacc_raw"] == pytest.approx(c["bacc_raw"])
    assert c["pmi"]["bacc"] > c["bacc_raw"] + 0.3 and c["pmi"]["p_at_1"] > 0.9
    assert "label-free correction" in d.report()
    per_item = diagnose(A, labels, prior_scores=np.tile(prior, (len(A), 1)), **kw)
    assert per_item.calibration["pmi"]["bacc"] == pytest.approx(c["pmi"]["bacc"])
    with pytest.raises(ValueError):
        diagnose(A, labels, prior_scores=prior[:2], **kw)


# ----------------------------------------------------------------------------- 7. soft-cap note

def test_softcap_note():
    toy_cap = ModelProfile("toy", layer=0, softcap=3.0, norm_plus_one=False)
    A, labels, ro, E = three_class(readout_kw=dict(scale=30.0, profile=toy_cap))
    kw = dict(classes=["a", "b", "c"], swap=False, calibration=False, two_sided=False, **FAST)
    d = diagnose(A, labels, readout=ro, E=E, frame_ids=np.arange(3, len(E)), **kw)
    assert d.logit_range["near_softcap"] and d.logit_range["softcap"] == 3.0
    assert "within 10% of the soft-cap" in d.report()
    A, labels, ro, E = three_class()
    d = diagnose(A, labels, readout=ro, E=E, frame_ids=np.arange(3, len(E)), **kw)
    assert not d.logit_range["near_softcap"] and "within 10% of the soft-cap" not in d.report()
    assert d.logit_range["p5"] <= d.logit_range["p50"] <= d.logit_range["p95"]


# ----------------------------------------------------------------------------- 8. two-sided Deliver

def test_score_side_closed_form_matches_the_readout():
    A, labels, ro, E = three_class()
    assign = make_folds(labels, 4, 3, 0)
    Y = np.array([[l == c for c in "abc"] for l in labels], float)
    sc = ScoreSide(ro, A, assign, Y)
    rng = np.random.default_rng(1)
    C, _ = np.linalg.qr(rng.normal(size=(D, 2)))
    ho = assign[:, 0] == 1
    P = rng.normal(size=(ho.sum(), 2))
    s, l = sc.removed(1, C, P)
    z = ro.class_logits(torch.as_tensor(A[ho] - P @ C.T)).numpy()
    assert np.allclose(s, z - z.mean(1, keepdims=True), atol=1e-10)
    assert np.allclose(l, ro.np(A[ho] - P @ C.T), atol=1e-10)


def test_two_sided_both_sides_pass_when_the_direction_carries_the_scores():
    A, labels, ro, E = three_class()
    assign = make_folds(labels, 4, 3, 0)
    Q = basis(ro.E.numpy())
    t = deliver_two_sided(A, A, labels, assign, False, Q, ro, None, np.random.default_rng(0), n_perm=60, n_cov=60)
    assert t["reading"] == "delivered (both sides)" and t["delivered"]
    assert t["observed"]["eta_share"] > 0.8 and t["specific_tau"] == pytest.approx(t["tau"])
    ref = ladder(A, labels, assign, False, Q, E, np.arange(3, len(E)), np.zeros(len(A), int),
                 np.random.default_rng(0), n_gate_null=1, n_token_null=1, n_perm=1)
    assert t["tau"] == pytest.approx(ref["tau"], abs=1e-12)     # no other labels: specific tau is the ladder's tau
    # another labelled variable that coincides with the classes leaves nothing specific
    t2 = deliver_two_sided(A, A, labels, assign, False, Q, ro, None, np.random.default_rng(0),
                           other_labels={"same": labels}, n_perm=20, n_cov=5)
    assert t2["specific_tau"] < 0.5 * t["specific_tau"] and t2["residualised_on"] == ["same"]


def test_two_sided_concept_side_only_when_c_overlaps_the_readout_but_moves_no_score():
    """Every class's token row shares one direction (dim 3); the classes differ only along it. C lies in
    Q (concept side passes), but moving along it shifts every class score alike, so the centred class
    scores do not change (score side fails)."""
    rng = np.random.default_rng(0)
    y = np.repeat(np.arange(3), 100)
    A = rng.normal(scale=0.3, size=(300, D))
    A[:, 3] += 2.5 * y
    A[:, -1] += 6.0
    rows = np.zeros((3, D)); rows[:, :3] = 3 * np.eye(3); rows[:, 3] = 3.0
    ro, E = toy_readout(3, extra=rows)
    labels = [["a", "b", "c"][k] for k in y]
    assign = make_folds(labels, 4, 3, 0)
    t = deliver_two_sided(A, A, labels, assign, False, basis(rows), ro, None, np.random.default_rng(0),
                          n_perm=60, n_cov=60)
    assert t["concept_side"] and not t["score_side"] and t["reading"] == "concept-side only"
    assert t["observed"]["eta_share"] < t["nulls"]["eta_share"]["permutation"]["p50"]


def test_two_sided_on_a_yes_no_task():
    A, labels, _ = binary()
    ro, E = toy_readout(2)
    d = diagnose(A, labels, readout=ro, E=E, classes=["Ja", "Nein"], frame_ids=np.arange(2, len(E)),
                 swap=False, calibration=False, **FAST)
    t = d.deliver
    assert t["ranks"] == [1] * 12 and t["reading"] == "delivered (both sides)"
    assert d.verdicts["deliver"] == "delivered" and d.verdicts["deliver_tau_only"] in ("delivered", "not delivered")
    assert "tau-only rule (submitted paper)" in d.report()


def test_reading_without_calibration_does_not_claim_unbiased():
    # multi-label prompts have no calibration step: the reading must not say the rule is unbiased
    from diagnose_sae.diagnose import _reading
    v = dict(perceive="perceived", deliver="delivered", decide="decided")
    assert "not tested" in _reading(v) and "not measurably biased" not in _reading(v)
    assert "not measurably biased" in _reading(dict(v, calibrate="not measurably biased"))


def test_reading_yesno_advice():
    # a yes/no prompt already asks one question per label: do not advise asking one
    from diagnose_sae.diagnose import _reading
    v = dict(perceive="perceived", deliver="not delivered")
    assert "one yes/no question per label" in _reading(v, yesno=False)
    assert "one yes/no question per label" not in _reading(v, yesno=True)


def test_coverage_reported_first_and_marked_below_0_6():
    A, labels, _ = binary()
    ro, E = toy_readout(2)
    kw = dict(readout=ro, E=E, classes=["Ja", "Nein"], frame_ids=np.arange(2, len(E)), swap=False,
              calibration=False, **FAST)
    rep = diagnose(A, labels, **kw).report().splitlines()
    assert rep[1] == "coverage   not recorded" and "[cov<0.6]" not in "\n".join(rep)
    rep = diagnose(A, labels, coverage=0.9, **kw).report().splitlines()
    assert rep[1].startswith("coverage   readout coverage 0.900 (top-1 token in a label group)")
    assert rep[2].startswith("perceive") and "[cov<0.6]" not in "\n".join(rep)
    with pytest.warns(UserWarning, match="coverage"):
        d = diagnose(A, labels, coverage=0.4, **kw)
    rep = d.report().splitlines()
    assert "[cov<0.6]" in rep[1] and rep[-1].endswith("[cov<0.6]")
    assert all(ln.endswith("[cov<0.6]") for ln in rep if "-> " in ln) and d.coverage == 0.4


# ----------------------------------------------------------------------------- 5. balanced accuracy per group

def test_bacc_per_group_when_groups_given():
    A, labels, g = binary(groups=True)
    ro, E = toy_readout(2)
    kw = dict(readout=ro, E=E, classes=["Ja", "Nein"], frame_ids=np.arange(2, len(E)), swap=False,
              two_sided=False, **FAST)
    d = diagnose(A, labels, groups=g, **kw)
    by = d.calibration["bacc_by_group"]
    assert set(by) == set(map(str, g))
    assert sum(r["n"] for r in by.values()) == len(A)
    S = ro.np(A); y = np.array([l != "Ja" for l in labels], int); raw = S.argmax(1)
    for name, r in by.items():
        m = np.asarray(g) == name
        assert r["bacc_raw"] == pytest.approx(balanced_accuracy(y[m], raw[m], 2))
        assert 0 <= r["bacc_fitted"] <= 1 and len(r["gold_share"]) == 2
    assert "per group (raw -> fitted)" in d.report()
    assert "bacc_by_group" not in diagnose(A, labels, **kw).calibration



# ----------------------------------------------------------------------------- 6. two-sided Deliver, per-language cell

def test_two_sided_borrowed_lam0_equals_the_own_fit_and_lam5_runs():
    from diagnose_sae.ladder.perceive import group_data
    A, labels, ro, E = three_class()
    n = len(A); lang = np.array(["de"] * (n // 2) + ["ru"] * (n - n // 2))
    assign = make_folds(labels, 4, 3, 0)
    Q = basis(ro.E.numpy())
    classes = sorted(set(labels))
    ms = {lg: lang == lg for lg in ("de", "ru")}
    data = group_data({lg: A[k] for lg, k in ms.items()},
                      {lg: [l for l, t in zip(labels, k) if t] for lg, k in ms.items()},
                      {lg: assign[k] for lg, k in ms.items()}, classes, False)
    k = ms["de"]; lab_de = [l for l, t in zip(labels, k) if t]
    own = deliver_two_sided(A[k], A[k], lab_de, assign[k], False, Q, ro, None, np.random.default_rng(0),
                            n_perm=10, n_cov=10)
    b0 = deliver_two_sided(A[k], A[k], lab_de, assign[k], False, Q, ro, None, np.random.default_rng(0), n_perm=10,
                           n_cov=10, borrow=dict(data=data, target="de", rng_others=np.random.default_rng(1), lam=0.0))
    assert b0["borrowed"] and b0["tau"] == pytest.approx(own["tau"], abs=1e-12)
    for key in ("eta_share", "changed", "overturned", "auc_clean", "auc_removed"):
        assert b0["observed"][key] == pytest.approx(own["observed"][key], abs=1e-10)
    b5 = deliver_two_sided(A[k], A[k], lab_de, assign[k], False, Q, ro, None, np.random.default_rng(0), n_perm=10,
                           n_cov=10, borrow=dict(data=data, target="de", rng_others=np.random.default_rng(1)),
                           other_labels={lg: {"same": [l for l, t in zip(labels, kk) if t]} for lg, kk in ms.items()})
    assert b5["tau"] != pytest.approx(own["tau"]) and b5["n_folds"] == own["n_folds"]
    assert b5["residualised_on"] == ["same"] and b5["specific_tau"] < 0.5 * b5["tau"]
    with pytest.raises(ValueError):
        deliver_two_sided(A, A, labels, assign, False, Q, ro, None, np.random.default_rng(0), n_perm=1, n_cov=1,
                          borrow=dict(data=data, target="de", rng_others=np.random.default_rng(1)))
