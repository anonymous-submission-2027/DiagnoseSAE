"""Model profiles: what differs between models at the read position and in the final-layer readout.

Everything in this library reads the output of the model's LAST decoder block at the last prompt
token, and scores label tokens through the final norm and the unembedding. Four facts about a model
decide how:

  layer          index of the last decoder block
  chat_kwargs    extra arguments for the tokenizer's chat template. Qwen3.5 opens a reasoning block
                 by default; with enable_thinking=False the prompt ends with an empty one, and the
                 answer starts at the last prompt token, as for Gemma.
  softcap        final logit soft-cap c in c * tanh(z / c) (Gemma 4: 30); None = linear logits
  norm_plus_one  the final RMSNorm multiplies by (1 + w) (Qwen) instead of w (Gemma)

Both profiles have tied input and output embeddings. For another model, check these four in its
configuration and modelling code, add a profile, and verify it with `readout.check_readout`
(logits recomputed from the stored activation against a forward pass).
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class ModelProfile:
    name: str
    layer: int
    softcap: float | None
    norm_plus_one: bool
    chat_kwargs: dict = field(default_factory=dict)
    embed_key: str = "model.language_model.embed_tokens.weight"
    norm_key: str = "model.language_model.norm.weight"
    eps: float = 1e-6


GEMMA_4_E4B_IT = ModelProfile("google/gemma-4-E4B-it", layer=41, softcap=30.0, norm_plus_one=False)
QWEN_3_5_4B = ModelProfile("Qwen/Qwen3.5-4B", layer=31, softcap=None, norm_plus_one=True,
                           chat_kwargs={"enable_thinking": False})
PROFILES = {p.name: p for p in (GEMMA_4_E4B_IT, QWEN_3_5_4B)}
DEFAULT = GEMMA_4_E4B_IT


def get_profile(model: str | ModelProfile | None = None) -> ModelProfile:
    """A profile by Hugging Face id (or the profile itself; None = the paper's main model)."""
    if model is None:
        return DEFAULT
    if isinstance(model, ModelProfile):
        return model
    if model not in PROFILES:
        raise KeyError(f"no profile for {model!r}; known: {sorted(PROFILES)} (see models.py to add one)")
    return PROFILES[model]
