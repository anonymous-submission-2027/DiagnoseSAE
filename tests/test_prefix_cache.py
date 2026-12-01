"""PrefixCache on tiny random models: cached prefix + suffix equals the full pass, call after call."""
import pytest
import torch

from diagnose_sae.extract import PrefixCache, read_last


def tiny(kind):
    torch.manual_seed(0)
    if kind == "qwen3_5":
        from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig
        cfg = Qwen3_5TextConfig(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=4,
                                num_attention_heads=2, num_key_value_heads=1, head_dim=16, linear_num_key_heads=2,
                                linear_num_value_heads=2, linear_key_head_dim=8, linear_value_head_dim=8,
                                layer_types=["linear_attention"] * 3 + ["full_attention"])
        return Qwen3_5ForCausalLM(cfg).eval()
    from transformers import LlamaConfig, LlamaForCausalLM
    return LlamaForCausalLM(LlamaConfig(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                        num_attention_heads=2, num_key_value_heads=1)).eval()


@pytest.mark.parametrize("kind", ["qwen3_5", "llama"])
def test_cached_calls_match_full_passes(kind):
    model = tiny(kind).float()
    last = model.config.num_hidden_layers - 1
    prefix = list(range(1, 21))
    pc = PrefixCache(model, prefix)
    for sfx in ([30, 31, 32], [40, 41, 42, 43, 44], [30, 31, 32]):   # repeats: no state carried between calls
        a1, l1 = read_last(model, prefix + sfx, layer=last)
        a2, l2 = read_last(model, sfx, layer=last, prefix=pc)
        assert torch.allclose(a1, a2, atol=1e-4) and torch.allclose(l1, l2, atol=1e-4)
