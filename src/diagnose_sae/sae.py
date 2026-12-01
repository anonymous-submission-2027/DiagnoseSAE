"""The sparse autoencoder: loading, encoding, decoder rows, logit lens and label ranks.

The released SAE (IT-chat, block 41, 65,536 features) was trained with
sae_lens as a Matryoshka BatchTopK SAE (k = 100) with `rescale_acts_by_decoder_norm`,
and is used at inference as a JumpReLU:

    z = pre * [gate],   pre = (x - b_dec) @ W_enc + b_enc,   x_hat = z @ W_dec + b_dec

Two gating conventions exist for this checkpoint (docs/apply_to_your_task.md, "The SAE"):

  "paper"    gate = pre > t with one threshold t for every feature, calibrated to a
             mean L0 of 100 on held-out article tokens (t = 0.9308 for the released
             SAE). Every number in the paper uses this convention.
  "trained"  the encoding the SAE was trained with: gate = pre * ||W_dec[f]|| > t_topk,
             t_topk the running top-k threshold stored in the checkpoint (0.679).
             Implemented by folding the decoder norms into the encoder, so W_dec rows
             have unit norm and z is on the training scale.

Both reconstruct identically where both gates are open (z_f W_dec[f] is the same);
they differ in which features are open (about 80% of active features are shared).

Two file layouts load: the Hugging Face release (sae_lens's standard format: decoder norms n_f
folded in, W_dec rows of unit norm; threshold_calibrated.safetensors = t * n_f) and the training
checkpoint (unfolded). Under "paper" the release is unfolded with n_f = threshold_calibrated / t_file,
t_file the number that file encodes (its calibration.json), so latents are on the paper's scale either way.
The Qwen3.5-4B SAE (`btk-mat/`, block 31) has no threshold_calibrated file: it is used folded, with its
registered paper threshold (1.5400; the trained threshold in its files is 1.3971).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

# Paper-convention thresholds, keyed by consecutive path parts: the training checkpoint, the hub folder.
CALIBRATED_THRESHOLDS: dict[str, float] = {
    "73170944": 0.9308,
    "it-chat": 0.9308,
    # Qwen3.5-4B, the btk-mat/ folder of its SAE release: used folded, calibrated to mean L0 = 100 as for gemma
    "btk-mat": 1.5399833321571421,
}


class JumpReLUSAE(nn.Module):
    """JumpReLU SAE with one threshold per feature."""

    def __init__(self, W_enc, b_enc, W_dec, b_dec, threshold, apply_b_dec_to_input: bool = True):
        super().__init__()
        self.W_enc, self.b_enc = nn.Parameter(W_enc), nn.Parameter(b_enc)
        self.W_dec, self.b_dec = nn.Parameter(W_dec), nn.Parameter(b_dec)
        self.threshold = nn.Parameter(threshold)
        self.apply_b_dec_to_input = apply_b_dec_to_input
        self.d_in, self.d_sae = W_enc.shape

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        x = x.to(self.W_enc.dtype)
        if self.apply_b_dec_to_input:
            x = x - self.b_dec
        pre = x @ self.W_enc + self.b_enc
        return pre * (pre > self.threshold)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return z @ self.W_dec + self.b_dec


def _checkpoint_key(path: Path) -> str | None:
    for key in CALIBRATED_THRESHOLDS:
        k = tuple(key.split("/"))
        if any(path.parts[i:i + len(k)] == k for i in range(len(path.parts))):
            return key
    return None


def _file_threshold(path: Path) -> float | None:
    """The number threshold_calibrated.safetensors encodes (t * n_f), from calibration.json
    ("threshold"; older files "threshold_experiments" / "threshold_unfolded")."""
    cal = path.with_name("calibration.json")
    if not cal.is_file():
        return None
    c = json.loads(cal.read_text())
    return float(c.get("threshold", c.get("threshold_experiments", c.get("threshold_unfolded"))))


def _paper_threshold(path: Path) -> float:
    key = _checkpoint_key(path.parent)   # the paper's value first: a hub file may state another calibration
    if key is not None:
        return CALIBRATED_THRESHOLDS[key]
    t = _file_threshold(path)
    if t is None:
        raise ValueError("no registered threshold for this SAE; pass threshold=")
    return t


def load_sae(path: str | Path, *, convention: str = "paper", threshold: float | None = None,
             device: str | torch.device = "cpu", dtype: torch.dtype = torch.float32) -> JumpReLUSAE:
    """Load a sae_lens JumpReLU / BatchTopK SAE: a folder or its `sae_weights.safetensors`, with
    `cfg.json` next to it (the release's folder, or a training checkpoint; module docstring).

    convention  "paper" (default) or "trained", see the module docstring
    threshold   paper convention: the uniform threshold; default the registered one
                (CALIBRATED_THRESHOLDS), else calibration.json's, or for another SAE a value you
                calibrate yourself (docs/apply_to_your_task.md). Ignored for "trained".
    """
    from safetensors.torch import load_file
    path = Path(path)
    path = path / "sae_weights.safetensors" if path.is_dir() else path
    st = load_file(str(path))
    cfg_path = path.with_name("cfg.json")
    cfg = json.loads(cfg_path.read_text()) if cfg_path.is_file() else {}
    W_enc, b_enc, W_dec, b_dec = (st[k].double() for k in ("W_enc", "b_enc", "W_dec", "b_dec"))
    if W_dec.shape != W_enc.shape[::-1]:
        raise ValueError(f"W_enc {tuple(W_enc.shape)} and W_dec {tuple(W_dec.shape)} do not match")
    # a final sae_lens save carries a per-feature `threshold`; a training checkpoint the
    # scalar `topk_threshold` (sae_lens broadcasts it to every feature on the final save)
    native = st["threshold"].double() if "threshold" in st else \
        torch.full_like(b_enc, float(st["topk_threshold"]))
    if convention == "trained":
        if cfg.get("rescale_acts_by_decoder_norm", False) and "topk_threshold" in st:
            n = W_dec.norm(dim=1).clamp(min=1e-8)
            W_enc, b_enc, W_dec = W_enc * n, b_enc * n, W_dec / n[:, None]
        thr = native
    elif convention == "paper":
        threshold = _paper_threshold(path) if threshold is None else threshold
        tc = path.with_name("threshold_calibrated.safetensors")
        if tc.is_file():   # the release: unfold to the paper's scale
            n = load_file(str(tc))["threshold"].double() / (_file_threshold(path) or threshold)
            W_enc, b_enc, W_dec = W_enc / n, b_enc / n, W_dec * n[:, None]
        thr = torch.full_like(b_enc, float(threshold))
    else:
        raise ValueError(f"convention must be 'paper' or 'trained', got {convention!r}")
    sae = JumpReLUSAE(W_enc, b_enc, W_dec, b_dec, thr,
                      apply_b_dec_to_input=bool(cfg.get("apply_b_dec_to_input", True)))
    return sae.to(device=device, dtype=dtype).eval().requires_grad_(False)


@torch.no_grad()
def encode(sae: JumpReLUSAE, X, batch_size: int = 1024):
    """Latents of residual rows X (n, d) as a scipy CSR matrix (float32)."""
    from scipy import sparse
    X = torch.as_tensor(np.asarray(X))
    dev = sae.W_enc.device
    blocks = [sparse.csr_matrix(sae.encode(X[a:a + batch_size].to(dev)).float().cpu().numpy())
              for a in range(0, len(X), batch_size)]
    return sparse.vstack(blocks).tocsr()


def decoder_matrix(sae: JumpReLUSAE) -> tuple[np.ndarray, np.ndarray]:
    """(W_dec (d_sae, d), b_dec (d,)) as float64 numpy, for the CPU analyses."""
    return sae.W_dec.detach().double().cpu().numpy(), sae.b_dec.detach().double().cpu().numpy()


def lens_scores(W_dec_rows: np.ndarray, E: torch.Tensor, w: torch.Tensor | None = None) -> torch.Tensor:
    """E . (w * W_dec[f]) per decoder row (rows, vocab), E the full unembedding (vocab, d) and w the
    final norm's weight; w=None leaves the weight out (the plain decoder lens)."""
    D = torch.as_tensor(np.atleast_2d(W_dec_rows), dtype=E.dtype)
    return (D if w is None else D * w.to(E.dtype)) @ E.T


def logit_lens(W_dec_rows: np.ndarray, E: torch.Tensor, w: torch.Tensor | None, tok, n: int = 8) -> list[list[str]]:
    """Top tokens each decoder row promotes (lens_scores). The norm's 1/rms scale is a positive
    constant per position and does not change the ranking; its per-dimension weight can."""
    top = torch.topk(lens_scores(W_dec_rows, E, w), n, dim=1).indices.tolist()
    return [[tok.decode([t]) for t in row] for row in top]


def label_rank(scores: torch.Tensor, groups: dict[str, list[int]], depth: int = 5000) -> dict | None:
    """Where a feature's lens (one row of lens_scores) puts the label tokens: the best rank (0 = top)
    of any class's tokens among its top `depth`, with that class and the token's score; None if none
    is there. A low rank marks a label writer."""
    rank = {int(t): r for r, t in enumerate(torch.argsort(scores, descending=True)[:depth].tolist())}
    best = None                                   # a token shared by two classes goes to the first listed
    for c, ids in groups.items():
        for t in ids:
            if t in rank and (best is None or rank[t] < best[1]):
                best = (c, rank[t], t)
    return None if best is None else {"class": best[0], "rank": best[1], "logit": float(scores[best[2]])}


def load_unembedding(model_dir: str | Path, profile=None) -> tuple[torch.Tensor, torch.Tensor]:
    """The full unembedding (vocab, d) and the final norm's multiplier (d,) of a model with tied
    embeddings, float32 (single-file or sharded checkpoint; `profile`: models.ModelProfile)."""
    from .models import get_profile
    from .readout import _open_tensor
    profile = get_profile(profile)
    with _open_tensor(Path(model_dir), profile.embed_key) as f:
        E = f.get_tensor(profile.embed_key).float()
    with _open_tensor(Path(model_dir), profile.norm_key) as f:
        w = f.get_tensor(profile.norm_key).float()
    return E, (1 + w if profile.norm_plus_one else w)


@torch.no_grad()
def calibrate_threshold(sae: JumpReLUSAE, X: torch.Tensor, target_l0: float = 100.0,
                        n_iter: int = 40) -> dict:
    """The paper-convention threshold: one threshold for all features at which the mean
    number of active features per token on X is `target_l0` (bisection; L0 falls
    monotonically as the threshold rises). X: token activations, e.g. from
    extract.calibration_activations. Sets the SAE's threshold and returns
    {threshold, l0, fvu}."""
    X = X.to(sae.W_enc.device, sae.W_enc.dtype)
    den = ((X - X.mean(0)) ** 2).sum()

    def meas(t: float) -> tuple[float, float]:
        sae.threshold.fill_(t)
        z = sae.encode(X)
        return float((z != 0).float().sum(1).mean()), float(((X - sae.decode(z)) ** 2).sum() / den)

    start = float(sae.threshold.reshape(-1)[0])
    lo = hi = start
    if meas(start)[0] > target_l0:
        while meas(hi)[0] > target_l0 and hi < start * 50:
            lo, hi = hi, hi * 1.5
    else:
        while meas(lo)[0] < target_l0 and lo > start / 50:
            lo, hi = lo / 1.5, lo
    for _ in range(n_iter):
        mid = (lo + hi) / 2
        if meas(mid)[0] > target_l0:
            lo = mid
        else:
            hi = mid
    l0, fvu = meas(hi)
    return {"threshold": hi, "l0": l0, "fvu": fvu}
