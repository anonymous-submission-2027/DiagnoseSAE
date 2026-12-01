"""The reason rung and the SAE loader on a synthetic SAE.

Features 0-2 each write one class's label direction; features 3.. write elsewhere.
A readout that reads the label directions should credit features 0-2."""
import json

import numpy as np
import pytest
import torch
from scipy import sparse

from diagnose_sae.ladder.reason import BoundReadout, ablation_excess, completeness, consensus, decoys
from diagnose_sae.readout import LabelReadout
from diagnose_sae.sae import load_sae

D, K, N, M = 24, 3, 240, 40
rng0 = np.random.default_rng(5)


def synthetic():
    y = np.repeat(np.arange(K), N // K)
    W = np.zeros((M, D))
    W[:K, :K] = np.eye(K)                                       # class writers
    W[K:, K:] = rng0.normal(size=(M - K, D - K)) / np.sqrt(D - K)
    Z = np.zeros((N, M))
    Z[np.arange(N), y] = 2.0 + 0.2 * rng0.random(N)
    Z[:, K:] = (rng0.random((N, M - K)) < 0.5) * (1.0 + rng0.random((N, M - K)))
    A = Z @ W + 0.05 * rng0.normal(size=(N, D))
    A[:, K:] += 3.0                                              # keep rms away from zero
    E = torch.zeros(K, D, dtype=torch.float64); E[:, :K] = 4 * torch.eye(K, dtype=torch.float64)
    ro = LabelReadout(None, [f"c{k}" for k in range(K)], None, groups=[[k] for k in range(K)],
                      rows=(E, torch.ones(D, dtype=torch.float64)))
    assign = np.stack([rng0.permutation(np.arange(N) % 4) for _ in range(3)], 1)
    return A, sparse.csr_matrix(Z), W, [[int(k)] for k in y], assign, BoundReadout(ro)


def test_completeness_credits_the_writers():
    A, Z, W, gold, assign, ro = synthetic()
    r = completeness(A, Z, W, np.zeros(D), gold, assign, False, ro, np.random.default_rng(0),
                     K=5, n_donors=3)
    assert r["concept_specific"] > 1.0 and r["concept_specific_ci"][0] > 0
    for m in ("attrib", "writer", "compose"):
        assert all(sorted(o[:K]) == [0, 1, 2] for o in r["fold_orders"][m]), m
        assert r["completeness"][m][K - 1] > 0.8, m
    assert abs(r["completeness"]["random"][K - 1]) < 0.1
    assert r["dict_part_rel"] > 0.9 and abs(r["err_part_rel"]) < 0.1


def test_ablation_real_beats_decoys():
    A, Z, W, gold, assign, ro = synthetic()
    orders = {"writers": [0, 1, 2], "others": [3, 4, 5]}
    res = ablation_excess(A, Z, W, gold, assign[:, 0], orders, ro, K=3)
    assert res["writers"]["excess"] > 1.0 and res["writers"]["excess_ci"][0] > 0
    assert abs(res["others"]["excess"]) < res["writers"]["excess"] / 5


def test_decoys_are_active_closest_and_distinct():
    z = np.array([0.0, 1.0, 1.1, 3.0, 2.9, 0.0, 1.05])
    assert decoys(z, [3, 1]) == [4, 6]
    assert decoys(np.array([0.0, 1.0]), [1]) == []


def test_consensus_counts_folds():
    top, cnt = consensus([[1, 2, 3], [2, 1, 4], [2, 5, 6]], top=3)
    assert top[0] == 2 and cnt[2] == 3 and cnt[1] == 2


def _checkpoint(tmp_path, rescale=True):
    g = torch.Generator().manual_seed(0)
    d, m = 6, 10
    st = {"W_enc": torch.randn(d, m, generator=g), "b_enc": torch.randn(m, generator=g) * 0.1,
          "W_dec": torch.randn(m, d, generator=g) * torch.linspace(0.2, 1.5, m)[:, None],
          "b_dec": torch.randn(d, generator=g) * 0.1, "topk_threshold": torch.tensor(0.5, dtype=torch.float64)}
    from safetensors.torch import save_file
    p = tmp_path / "sae_weights.safetensors"
    save_file(st, str(p))
    (tmp_path / "cfg.json").write_text(json.dumps({"apply_b_dec_to_input": True,
                                                   "rescale_acts_by_decoder_norm": rescale}))
    return p, st


def test_load_sae_conventions(tmp_path):
    p, st = _checkpoint(tmp_path)
    x = torch.randn(50, 6, generator=torch.Generator().manual_seed(1)).double()
    pre = (x - st["b_dec"].double()) @ st["W_enc"].double() + st["b_enc"].double()
    n = st["W_dec"].double().norm(dim=1)
    paper = load_sae(p, threshold=0.3, dtype=torch.float64)
    z = paper.encode(x)
    assert torch.equal(z > 0, pre > 0.3)
    torch.testing.assert_close(z[z > 0], pre[pre > 0.3])
    trained = load_sae(p, convention="trained", dtype=torch.float64)
    zt = trained.encode(x)
    assert torch.equal(zt > 0, pre * n > 0.5)                    # sae_lens's training-time gate
    torch.testing.assert_close(trained.W_dec.norm(dim=1), torch.ones(10, dtype=torch.float64))
    # where both gates are open, each feature adds the same vector to the reconstruction
    both = (z > 0) & (zt > 0)
    torch.testing.assert_close((z * both) @ paper.W_dec, (zt * both) @ trained.W_dec)
    with pytest.raises(ValueError):
        load_sae(p)                                              # unregistered, no threshold


def test_calibrate_threshold_hits_the_target_sparsity(tmp_path):
    from diagnose_sae.sae import calibrate_threshold
    p, _ = _checkpoint(tmp_path)
    sae = load_sae(p, threshold=0.3, dtype=torch.float64)
    X = torch.randn(400, 6, generator=torch.Generator().manual_seed(2)).double()
    r = calibrate_threshold(sae, X, target_l0=3.0)
    assert abs(r["l0"] - 3.0) < 0.05 and float(sae.threshold[0]) == r["threshold"]
    sae.threshold.fill_(r["threshold"] * 0.999)           # just below: more active than the target
    assert float((sae.encode(X) > 0).sum(1).float().mean()) > 3.0


def test_decoys_stop_when_the_pool_runs_out():
    assert decoys(np.array([0.0, 1.0, 2.0, 0.5]), [1, 2]) == [3]


def test_ablation_skips_items_short_of_decoys():
    A, Z, W, gold, assign, ro = synthetic()
    Zs = Z.tolil(); Zs[0, K:] = 0; Zs = Zs.tocsr()                # item 0: only its writer is active
    res = ablation_excess(A, Zs, W, gold, assign[:, 0], {"writers": [0, 1, 2]}, ro, K=3)
    assert res["writers"]["n_short"] >= 1 and 0 not in res["writers"]["items"]["item"]


def test_completeness_takes_a_probe_order_per_split():
    A, Z, W, gold, assign, ro = synthetic()
    per = [[0, 1, 2, 3, 4], [3, 4, 5, 6, 7], [0, 1, 2, 3, 4], [0, 1, 2, 3, 4]]
    r = completeness(A, Z, W, np.zeros(D), gold, assign, False, ro, np.random.default_rng(0), K=5, n_donors=2,
                     probe=per)
    assert "probe" in r["completeness"] and 0.4 < r["completeness"]["probe"][K - 1] < 0.95


def test_lens_and_label_rank():
    from diagnose_sae.sae import label_rank, lens_scores
    E = torch.eye(4)
    s = lens_scores(np.array([[0.0, 3.0, 1.0, 2.0]]), E)
    assert s.tolist() == [[0.0, 3.0, 1.0, 2.0]]
    assert lens_scores(np.array([[1.0, 1, 1, 1]]), E, torch.tensor([1.0, 2, 3, 4])).tolist() == [[1, 2, 3, 4]]
    assert label_rank(s[0], {"a": [2], "b": [3, 0]}) == {"class": "b", "rank": 1, "logit": 2.0}
    assert label_rank(s[0], {"a": [0]}, depth=2) is None


def test_independent_ablation_of_one_feature_equals_cumulative():
    A, Z, W, gold, assign, ro = synthetic()
    c = ablation_excess(A, Z, W, gold, assign[:, 0], {"w": [0, 1, 2]}, ro, K=1)["w"]
    i = ablation_excess(A, Z, W, gold, assign[:, 0], {"w": [0, 1, 2]}, ro, K=1, independent=True)["w"]
    assert c["excess"] == pytest.approx(i["excess"]) and i["excess_per_rank"] == pytest.approx(c["excess_k"])
    r = ablation_excess(A, Z, W, gold, assign[:, 0], {"w": [0, 1, 2]}, ro, K=3, independent=True)["w"]
    assert r["excess_k"] == pytest.approx(np.cumsum(r["excess_per_rank"]).tolist())


def test_release_layout_unfolds_to_the_checkpoint(tmp_path):
    from safetensors.torch import save_file
    p, st = _checkpoint(tmp_path)
    n = st["W_dec"].norm(dim=1); t = 0.9308
    rel = tmp_path / "it-chat"; rel.mkdir()                       # the hub folder: threshold registered by name
    save_file({"W_enc": st["W_enc"] * n, "b_enc": st["b_enc"] * n, "W_dec": st["W_dec"] / n[:, None],
               "b_dec": st["b_dec"], "threshold": torch.full((10,), 0.5)}, str(rel / "sae_weights.safetensors"))
    save_file({"threshold": t * n}, str(rel / "threshold_calibrated.safetensors"))
    (rel / "cfg.json").write_text(json.dumps({"apply_b_dec_to_input": True}))
    a, b = load_sae(p, threshold=t, dtype=torch.float64), load_sae(rel, dtype=torch.float64)
    x = torch.randn(50, 6, generator=torch.Generator().manual_seed(3)).double()
    za, zb = a.encode(x), b.encode(x)
    assert (za > 0).any() and torch.equal(za > 0, zb > 0)
    for k in ("W_enc", "b_enc", "W_dec", "threshold"):
        torch.testing.assert_close(getattr(b, k), getattr(a, k), rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(zb, za, rtol=1e-6, atol=1e-6)
    tr = load_sae(rel, convention="trained", dtype=torch.float64)     # the release is already folded
    assert torch.equal(tr.encode(x) > 0, ((x - st["b_dec"]) @ st["W_enc"].double() + st["b_enc"]) * n > 0.5)
    other = tmp_path / "other"; other.mkdir()                     # another folder: calibration.json or threshold=
    for f in rel.iterdir():
        (other / f.name).write_bytes(f.read_bytes())
    with pytest.raises(ValueError):
        load_sae(other)
    (other / "calibration.json").write_text(json.dumps({"threshold_unfolded": t}))
    torch.testing.assert_close(load_sae(other, dtype=torch.float64).encode(x), za, rtol=1e-6, atol=1e-6)
