"""Exact readout of the model's answer from the output of its last block.

The read block is the last one, so a change delta to its output at the answer position reaches
the answer only through the final norm and the unembedding:

    logits(h - delta) = softcap(W_U . norm(h - delta)),
    norm(x) = x / rms(x) * w          (Gemma; (1 + w) for Qwen)
    softcap(z) = c * tanh(z / c)      (Gemma 4: c = 30; Qwen: none)
    W_U = the token embedding matrix  (tied embeddings)

Every causal test at this layer is therefore a CPU computation on stored activations; for
gemma-4-E4B-it it agrees with replays on the GPU at slope 0.993-1.007 and for Qwen3.5-4B at
0.9997-1.0002 (docs/apply_to_your_task.md, Implementation notes). Everything here is float64. The model-specific constants come from
a `models.ModelProfile`; the default is gemma-4-E4B-it.

  label_token_groups  the tokens a label can start with (its spellings' first tokens)
  yesno_groups      the same for a yes/no question: {Yes, yes} against {No, no}
  yesno_margin      the yes/no answer margin from stored logits
  LabelReadout      single-token label answers (genre, topic, framing, language):
                    per-class restricted log-odds; a class owns several spellings,
                    pooled by log-sum-exp.
  TechniqueReadout  persuasion span answers, 23 technique names of several tokens:
                    technique score = exact first-token logit + the clean
                    log-probabilities of its later tokens ("tails"), which no change
                    at the last block can move; parent score = log-sum-exp of its
                    techniques (the paper, Section 3).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from .models import DEFAULT, ModelProfile

SOFTCAP = DEFAULT.softcap      # gemma-4-E4B-it; other models pass their profile
EPS = DEFAULT.eps


def label_token_groups(classes: list[str], tok, one_char: str = "listed",
                       listed: dict[str, str] | None = None) -> list[list[int]]:
    """First-token ids of each class's spellings: the name, with underscores as spaces,
    lower-case and capitalised, each with and without a leading space.

    one_char  what to do with a first token of a single character:
              "listed" (default): kept when it is the first token of the label as the prompt lists
                it (the name, or the name with underscores as spaces, with or without a leading
                space); still dropped when only a derived spelling produces it. A label written
                with such a token (Qwen's "L" + "oyalität", "D" + "oubt") is invisible under
                "drop"; any non-label mass the kept token brings is measured by the score side
                (eta) and the decide/calibrate rungs.
              "drop" (the paper's published numbers): never a candidate. Lower-casing can split a
                label into a bare letter ('russia-ukraine war' -> 'r') that fires on unrelated
                continuations.
    listed    {class: the name as the prompt lists it}, when it differs from the class name
              with underscores as spaces."""
    assert one_char in ("drop", "listed")
    first = lambda f: tok(f, add_special_tokens=False)["input_ids"][:1]
    groups = []
    for c in classes:
        base = (listed or {}).get(c, c.replace("_", " "))
        own = {base if c in (listed or {}) else c, base}
        forms = own | {" " + base, base.lower(), " " + base.lower(), base.capitalize(), " " + base.capitalize()}
        cand = {i for f in forms for i in first(f)}
        keep = {i for f in own | {" " + f for f in own} for i in first(f)} if one_char == "listed" else set()
        short = lambda i: len(tok.decode([i]).strip()) < 2
        groups.append(sorted({i for i in cand if not short(i)} | {i for i in keep if short(i)}))
    return groups


def pooled_token_groups(members: dict[str, list[str]], classes: list[str], tok, **kw) -> list[list[int]]:
    """Token groups for classes that the prompt does not name but whose members it lists (a
    persuasion parent and its techniques): the union of the members' groups."""
    return [sorted({i for g in label_token_groups(list(members[c]), tok, **kw) for i in g}) for c in classes]


YES_NO = (("Yes", "yes"), ("No", "no"))


# Class-name pairs that diagnose() reads as one yes/no question (lower-cased; the first is "yes").
# The one place this list is kept; docs/apply_to_your_task.md (Implementation notes) refers to it.
YESNO_PAIRS = (("yes", "no"), ("ja", "nein"), ("oui", "non"), ("sí", "no"), ("true", "false"))


def yesno_pair(classes: list[str]) -> int | None:
    """Index of the "yes" class when `classes` are exactly two names forming a known yes/no pair
    (YESNO_PAIRS, case-insensitive, either order); None otherwise."""
    if len(classes) != 2:
        return None
    low = [str(c).strip().lower() for c in classes]
    for yes, no in YESNO_PAIRS:
        if sorted(low) == sorted([yes, no]):
            return low.index(yes)
    return None


def yesno_groups(tok) -> list[list[int]]:
    """Token groups of a yes/no answer: {Yes, yes} and {No, no}, unspaced (the answer opens a new
    chat turn). Both cases count: the capitalised pair alone shifts the margin by about 1 nat."""
    return [sorted({tok(f, add_special_tokens=False)["input_ids"][0] for f in forms}) for forms in YES_NO]


def yesno_margin(logits: np.ndarray, logit_ids: list[int], groups: list[list[int]]) -> np.ndarray:
    """The answer margin log P(yes group) - log P(no group) from stored logits (n, m) over the
    vocabulary ids `logit_ids`, each group pooled by log-sum-exp."""
    from scipy.special import logsumexp
    cols = [[list(logit_ids).index(i) for i in g] for g in groups]
    return logsumexp(logits[..., cols[0]], axis=-1) - logsumexp(logits[..., cols[1]], axis=-1)


def _open_tensor(model_dir: Path, key: str):
    """(safetensors handle, key) for a tensor in a single-file or sharded checkpoint folder."""
    import json

    from safetensors import safe_open
    model_dir = Path(model_dir)
    index = model_dir / "model.safetensors.index.json"
    name = json.loads(index.read_text())["weight_map"][key] if index.exists() else "model.safetensors"
    return safe_open(str(model_dir / name), "pt")


def load_output_rows(model_dir: Path, ids: list[int],
                     profile: ModelProfile = DEFAULT) -> tuple[torch.Tensor, torch.Tensor]:
    """Unembedding rows for `ids` (n, d) and the final norm's multiplier (d,), float64: the
    stored weight w, or 1 + w for a model whose norm multiplies by (1 + w)."""
    with _open_tensor(model_dir, profile.embed_key) as f:
        E = f.get_slice(profile.embed_key)
        rows = torch.stack([E[i] for i in ids]).double()
    with _open_tensor(model_dir, profile.norm_key) as f:
        w = f.get_tensor(profile.norm_key).double()
    return rows, (1 + w if profile.norm_plus_one else w)


def final_logits(X: torch.Tensor, E: torch.Tensor, w: torch.Tensor, softcap: float | None = SOFTCAP,
                 eps: float = EPS) -> torch.Tensor:
    """softcap(E . norm(X)) for residual rows X (n, d), unembedding rows E (m, d) and the norm's
    multiplier w (load_output_rows). softcap=None: linear logits."""
    X = X.double()
    Z = (X * torch.pow(X.pow(2).mean(-1, keepdim=True) + eps, -0.5) * w) @ E.T
    return Z if softcap is None else softcap * torch.tanh(Z / softcap)


def restricted_log_odds(Zc: torch.Tensor) -> torch.Tensor:
    """l_k = z_k - logsumexp_{j != k} z_j over the last axis. sigmoid(l_k) is the
    softmax probability of class k within the class set."""
    K = Zc.shape[-1]
    return torch.stack([Zc[..., k] - torch.logsumexp(torch.cat([Zc[..., :k], Zc[..., k + 1:]], -1), -1)
                        for k in range(K)], -1)


class LabelReadout(torch.nn.Module):
    """Residual rows (n, d) -> per-class restricted log-odds (n, K). Differentiable."""

    def __init__(self, model_dir: Path | None, classes: list[str], tok, *, groups=None, rows=None,
                 profile: ModelProfile = DEFAULT, one_char: str = "listed"):
        """`groups` (token ids per class) and `rows` ((E over the sorted ids, w)) replace
        the tokenizer and the model file, e.g. in tests."""
        super().__init__()
        self.profile = profile
        self.groups = groups if groups is not None else label_token_groups(classes, tok, one_char)
        ids = sorted({i for g in self.groups for i in g})
        col = {i: n for n, i in enumerate(ids)}
        self.E, self.w = rows if rows is not None else load_output_rows(model_dir, ids, profile)
        self.idx = [torch.tensor([col[i] for i in g]) for g in self.groups]
        # per-class label row (mean over the class's tokens), for writer scores
        self.E_cls = torch.stack([self.E[ix].mean(0) for ix in self.idx])

    def class_logits(self, X: torch.Tensor) -> torch.Tensor:
        Z = final_logits(X, self.E, self.w, self.profile.softcap, self.profile.eps)
        return torch.stack([torch.logsumexp(Z[..., ix], -1) for ix in self.idx], -1)

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        return restricted_log_odds(self.class_logits(X))

    def np(self, X) -> np.ndarray:
        with torch.no_grad():
            return self(torch.as_tensor(np.atleast_2d(X))).numpy()


class TechniqueReadout(torch.nn.Module):
    """Persuasion span answers scored as full technique names.

    `classes` are the 23 technique names, `seqs` their token ids (candidate form
    " " + name), `parent_of` maps a technique to its parent. Tails (n, 23) are the
    summed clean log-probabilities of each name's tokens after the first."""

    def __init__(self, model_dir: Path | None, classes: list[str], seqs: dict, parents: list[str],
                 parent_of: dict[str, str], *, rows=None, profile: ModelProfile = DEFAULT):
        """`rows` ((E over the sorted distinct first-token ids, w)) replaces the model
        file, e.g. in tests."""
        super().__init__()
        self.profile = profile
        self.classes, self.parents = list(classes), list(parents)
        self.parent_of = dict(parent_of)
        self.seqs = {c: list(seqs[c]) for c in classes}
        self.first_ids = sorted({self.seqs[c][0] for c in classes})
        col = {t: n for n, t in enumerate(self.first_ids)}
        self.cfirst = torch.tensor([col[self.seqs[c][0]] for c in classes])
        self.E, self.w = rows if rows is not None else load_output_rows(model_dir, self.first_ids, profile)
        self.pidx = [torch.tensor([k for k, c in enumerate(classes) if parent_of[c] == p]) for p in parents]
        # per-parent label row (mean over its techniques' first-token rows), for writer scores
        self.E_cls = torch.stack([self.E[self.cfirst[ix]].mean(0) for ix in self.pidx])

    def first_logits(self, X) -> np.ndarray:
        """Exact logits of the candidates' distinct first tokens (n, n_first)."""
        with torch.no_grad():
            return final_logits(torch.as_tensor(np.atleast_2d(X)), self.E, self.w,
                                self.profile.softcap, self.profile.eps).numpy()

    def tech_scores(self, X, tails) -> np.ndarray:
        """Technique scores (n, 23): first-token logit + tail."""
        return self.first_logits(X)[:, self.cfirst.numpy()] + np.atleast_2d(tails)

    def parent_scores(self, S: np.ndarray) -> np.ndarray:
        """Parent scores (n, 6): log-sum-exp of the parent's technique scores."""
        return np.stack([np.logaddexp.reduce(S[:, ix.numpy()], axis=1) for ix in self.pidx], 1)

    def forward(self, X: torch.Tensor, T: torch.Tensor) -> torch.Tensor:
        """Parent restricted log-odds (n, 6), differentiable in X."""
        S = final_logits(X, self.E, self.w, self.profile.softcap, self.profile.eps)[..., self.cfirst] + T.double()
        P = torch.stack([torch.logsumexp(S[..., ix], -1) for ix in self.pidx], -1)
        return restricted_log_odds(P)

    def np(self, X, tails) -> np.ndarray:
        X = np.atleast_2d(X)
        T = np.broadcast_to(np.atleast_2d(tails), (len(X), len(self.classes)))
        with torch.no_grad():
            return self(torch.as_tensor(X), torch.tensor(T)).numpy()

    def greedy_parent(self, first_row: np.ndarray, token_lp: dict) -> int:
        """The model's answer as a parent index: the argmax first token among the
        candidates' first tokens under `first_row` (intervened logits), then at each
        branching point the continuation with the higher clean log-probability
        (`token_lp[name]` = log-probs of the name's tokens after the first). No gold
        label enters."""
        best = int(np.argmax(first_row))
        cand = [c for c in self.classes if self.seqs[c][0] == self.first_ids[best]]
        j = 1
        while len(cand) > 1:
            longer = [c for c in cand if len(self.seqs[c]) > j]
            if not longer:
                break
            groups: dict[int, list[str]] = {}
            for c in longer:
                groups.setdefault(self.seqs[c][j], []).append(c)
            tok_best = max(groups, key=lambda t: token_lp[groups[t][0]][j - 1])
            cand = groups[tok_best]; j += 1
        return self.parents.index(self.parent_of[cand[0]])
