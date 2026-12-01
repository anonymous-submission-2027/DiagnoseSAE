"""diagnose() on synthetic activations with a planted failure."""
import numpy as np
import torch

from diagnose_sae.concept import basis
from diagnose_sae.diagnose import diagnose
from diagnose_sae.readout import LabelReadout

D, N, K = 24, 300, 3
CLASSES = ["a", "b", "c"]


def setup(signal_dims, bias=0.0, seed=0):
    """Class k shifts dimension signal_dims[k]; the label words are read from dims 0-2
    (after the final norm, whose rms is kept near-constant by a large offset elsewhere)."""
    rng = np.random.default_rng(seed)
    y = np.repeat(np.arange(K), N // K)
    A = rng.normal(scale=0.3, size=(N, D))
    A[np.arange(N), [signal_dims[k] for k in y]] += 2.5
    A[:, 0] += bias                                        # a constant lean towards class a
    A[:, -1] += 6.0
    rows = torch.zeros(K, D, dtype=torch.float64)
    rows[:, :K] = 3 * torch.eye(K, dtype=torch.float64)
    ro = LabelReadout(None, CLASSES, None, groups=[[k] for k in range(K)],
                      rows=(rows, torch.ones(D, dtype=torch.float64)))
    E = np.concatenate([rows.numpy(), rng.normal(size=(400, D))])     # label rows + other tokens
    Q = basis(rows.numpy())
    return A, [CLASSES[k] for k in y], ro, E, Q


def run(A, labels, ro, E, Q):
    return diagnose(A, labels, readout=ro, E=E, Q=Q, classes=CLASSES, frame_ids=np.arange(K, len(E)),
                    n_gate_null=30, n_token_null=60, n_perm=10, n_donors=2, n_gain_perm=20)


def test_a_delivered_used_unbiased_concept():
    d = run(*setup(signal_dims=[0, 1, 2]))
    assert d.verdicts["perceive"] == "perceived" and d.verdicts["deliver"] == "delivered"
    assert d.verdicts["decide"] == "decided" and d.verdicts["calibrate"] == "not measurably biased"
    assert d.calibration["bacc_raw"] > 0.9
    assert "No failure found" in d.report()


def test_a_concept_the_readout_cannot_see():
    d = run(*setup(signal_dims=[10, 11, 12]))
    assert d.verdicts["perceive"] == "perceived" and d.verdicts["deliver"] == "not delivered"
    assert abs(d.decide["specific"]) < 0.5
    assert "does not reach the directions" in d.report()


def test_a_biased_decision_rule():
    d = run(*setup(signal_dims=[0, 1, 2], bias=3.5))
    assert d.verdicts["deliver"] == "delivered" and d.verdicts["decide"] == "decided"
    assert d.verdicts["calibrate"] == "biased"
    assert d.calibration["bacc_fitted"] > d.calibration["bacc_raw"] + 0.2
    assert d.calibration["modal_share_raw"] > 0.5
