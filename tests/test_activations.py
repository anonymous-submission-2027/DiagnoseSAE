"""The activation readers on synthetic files."""
import numpy as np
import pytest
import torch

from diagnose_sae.semeval.activations import load_langid_activations, load_span_activations


def write(d, lang, split, tag, n, ids=(3, 5)):
    torch.save(dict(activations=torch.randn(n, 4), ids=[f"{tag}-{lang}-{split}-{i}" for i in range(n)],
                    article_uuid=[str(i) for i in range(n)], char_span=[(0, 10 * (i + 1)) for i in range(n)],
                    label_logit_ids=torch.tensor(ids), label_logits=torch.randn(n, len(ids))),
               d / f"semeval_{lang}_{split}_spanread_layer41_{tag}.pt")


def test_span_reader_orders_tags_within_language_and_split(tmp_path):
    write(tmp_path, "en", "train", "a", 2); write(tmp_path, "en", "train", "b", 1)
    write(tmp_path, "de", "dev", "a", 3)
    S = load_span_activations(tmp_path, ["a", "b"], logits=True)
    assert S["ids"] == ["a-en-train-0", "a-en-train-1", "b-en-train-0"] + [f"a-de-dev-{i}" for i in range(3)]
    assert S["A"].shape == (6, 4) and S["logits"].shape == (6, 2) and S["logit_ids"] == [3, 5]
    assert list(S["lang"]) == ["en"] * 3 + ["de"] * 3 and np.isclose(S["log_length"][1], np.log(20))
    assert "logits" not in load_span_activations(tmp_path, "a")


def test_span_reader_refuses_mismatched_logit_columns(tmp_path):
    write(tmp_path, "en", "train", "a", 2); write(tmp_path, "en", "train", "b", 1, ids=(3, 6))
    with pytest.raises(ValueError):
        load_span_activations(tmp_path, ["a", "b"], logits=True)


def test_langid_reader_joins_splits_by_id(tmp_path):
    for lang, split, n in (("en", "train", 2), ("en", "test", 1), ("ru", "dev", 2)):
        torch.save(dict(activations=torch.randn(n, 4), ids=[f"{lang}{split}{i}" for i in range(n)]),
                   tmp_path / f"semeval_{lang}_{split}_langidread_layer41.pt")
    A = load_langid_activations(tmp_path)
    assert sorted(A) == ["entest0", "entrain0", "entrain1", "rudev0", "rudev1"] and A["rudev1"].shape == (4,)
    with pytest.raises(FileNotFoundError):
        load_langid_activations(tmp_path, layer=40)


def test_span_question_reader_picks_one_question(tmp_path):
    from diagnose_sae.semeval.activations import load_span_question_activations
    tids = ["persuasion_q_yn_Doubt", "persuasion_q_yn_Repetition"]
    for lang, split, n in (("en", "train", 2), ("de", "dev", 3)):
        torch.save(dict(activations=torch.randn(n, 2, 4).half(), template_id=tids, techniques=["Doubt", "Repetition"],
                        questions={"Doubt": "q1", "Repetition": "q2"}, margin=torch.randn(n, 2),
                        ids=[f"{lang}-{i}" for i in range(n)], article_uuid=[str(i) for i in range(n)],
                        char_span=[(0, 10 * (i + 1)) for i in range(n)]),
                   tmp_path / f"semeval_{lang}_{split}_spanread_layer41_spanmark-full-chat-yn.pt")
    S = load_span_question_activations(tmp_path, "Repetition")
    assert S["A"].shape == (5, 4) and S["margin"].shape == (5,) and S["ids"][:2] == ["en-0", "en-1"]
    assert list(S["lang"]) == ["en"] * 2 + ["de"] * 3 and S["questions"]["Doubt"] == "q1"
    d = torch.load(tmp_path / "semeval_de_dev_spanread_layer41_spanmark-full-chat-yn.pt", weights_only=False)
    assert np.allclose(S["A"][2:], d["activations"][:, 1, :].float().numpy())
    assert np.allclose(load_span_question_activations(tmp_path, "persuasion_q_yn_Doubt")["A"][:2],
                       torch.load(tmp_path / "semeval_en_train_spanread_layer41_spanmark-full-chat-yn.pt",
                                  weights_only=False)["activations"][:, 0, :].float().numpy())
    with pytest.raises(KeyError):
        load_span_question_activations(tmp_path, "Slogans")
