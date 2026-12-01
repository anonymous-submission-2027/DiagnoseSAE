"""Extract activations at the read position (GPU).

For every prompt (prompts.py) the output of block `layer` at the LAST prompt token, and the
next-token logits of the same forward pass (what the model is about to answer).

Span prompts share one long manual prefix; `PrefixCache` encodes it once and each call
continues from a copy of its KV cache, which gives the same activations as a full forward
pass on prefix + suffix.
"""
from __future__ import annotations

import copy

import numpy as np
import torch


def load_model(name: str = "google/gemma-4-E4B-it", device: str = "cuda:0", dtype=torch.bfloat16):
    """Model and tokenizer; the paper ran bfloat16 on one 40 GB GPU."""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype, device_map=device).eval()
    return model, tok


def block(model, layer: int):
    """The decoder block whose output is read (Gemma multimodal and text-only layouts)."""
    inner = model.model.language_model if hasattr(model.model, "language_model") else model.model
    return inner.layers[layer]


class PrefixCache:
    """A KV cache of a shared prompt prefix, copied per call."""

    def __init__(self, model, prefix_ids: list[int]):
        from transformers import DynamicCache
        self.model, self.n = model, len(prefix_ids)
        # linear-attention layers (Qwen3.5) need the typed cache layers that only the config gives
        self.stateful = "linear_attention" in (getattr(model.config.get_text_config(), "layer_types", None) or [])
        self.cache = DynamicCache(config=model.config) if self.stateful else DynamicCache()
        dev = next(model.parameters()).device
        with torch.no_grad():
            model(input_ids=torch.tensor([prefix_ids], device=dev), past_key_values=self.cache, use_cache=True)

    def fresh(self):
        from transformers import DynamicCache
        if self.stateful:
            # conv and recurrent states are updated in place: a shallow copy would leak one call into the next
            return copy.deepcopy(self.cache)
        c = DynamicCache()
        c.layers = [copy.copy(layer) for layer in self.cache.layers]
        c.layer_class_to_replicate = getattr(self.cache, "layer_class_to_replicate", None)
        c.offloading = getattr(self.cache, "offloading", False)
        return c


@torch.no_grad()
def read_last(model, ids: list[int], layer: int = 41, prefix: PrefixCache | None = None):
    """(activation (d,) float32 on CPU, next-token logits (vocab,) float32 on CPU) at the
    last token of `ids`; with `prefix`, `ids` is the part after the cached prefix."""
    got: list[torch.Tensor] = []
    h = block(model, layer).register_forward_hook(
        lambda m, i, o: got.append((o[0] if isinstance(o, tuple) else o)[:, -1, :].detach()))
    dev = next(model.parameters()).device
    try:
        kw = {"past_key_values": prefix.fresh(), "use_cache": True} if prefix is not None else {}
        out = model(input_ids=torch.tensor([ids], device=dev), **kw)
    finally:
        h.remove()
    return got[0][0].float().cpu(), out.logits[0, -1].float().cpu()


@torch.no_grad()
def token_activations(model, ids: list[int], layer: int = 41) -> torch.Tensor:
    """Block-`layer` output at every position of `ids` (n_tokens, d), float32 on CPU."""
    got: list[torch.Tensor] = []
    h = block(model, layer).register_forward_hook(
        lambda m, i, o: got.append((o[0] if isinstance(o, tuple) else o)[0].detach()))
    dev = next(model.parameters()).device
    try:
        model(input_ids=torch.tensor([ids], device=dev))
    finally:
        h.remove()
    return got[0].float().cpu()


def calibration_activations(model, tok, texts_by_group: dict[str, list[str]], layer: int = 41,
                            per_group_tokens: int = 4000, max_tokens_per_text: int = 1024) -> torch.Tensor:
    """Unprompted document tokens for threshold calibration (sae.calibrate_threshold), as
    the paper collected them: per group (language), documents in the given order, each
    truncated to `max_tokens_per_text` tokens and read after a <bos> that is then dropped,
    until the group has at least `per_group_tokens` tokens."""
    banks = []
    for texts in texts_by_group.values():
        got = 0
        for text in texts:
            if got >= per_group_tokens:
                break
            ids = tok(text, add_special_tokens=False)["input_ids"][:max_tokens_per_text]
            a = token_activations(model, [tok.bos_token_id] + ids, layer)[1:]
            banks.append(a); got += a.shape[0]
    return torch.cat(banks)


def top1_in_groups(top1, groups) -> np.ndarray:
    """Per item: is the top-1 next token in any label group? Its mean is the readout's coverage."""
    ids = {i for g in groups for i in g}
    return np.array([int(t) in ids for t in top1], dtype=bool)


@torch.no_grad()
def coverage_check(model, tok, top1, groups, ids_of, n_miss: int = 5, max_new_tokens: int = 12) -> dict:
    """npz fields `top1_in_groups`, `coverage` and `miss_examples`: greedy continuations of the first
    `n_miss` items whose top-1 token misses every group (ids_of(k): item k's prompt ids), so one
    sees what the model writes instead of a label. Printed as well."""
    hit = top1_in_groups(top1, groups)
    miss = []
    for k in np.flatnonzero(~hit)[:n_miss]:
        x = torch.tensor([ids_of(int(k))], device=model.device)
        y = model.generate(input_ids=x, attention_mask=torch.ones_like(x), max_new_tokens=max_new_tokens,
                           do_sample=False)
        miss.append(f"{k}: {tok.decode(y[0, x.shape[1]:])!r}")
    print(f"readout coverage {hit.mean():.3f} (top-1 token in a label group)", *miss, sep="\n  miss ", flush=True)
    return {"top1_in_groups": hit, "coverage": float(hit.mean()), "miss_examples": np.array(miss, dtype=str)}
