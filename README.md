# DiagnoseSAE

## What's new

##### 2026-11-30
- [`docs/qa.md`](docs/qa.md) answers FAQ with the measurements behind them.
- [`examples/worked_example.ipynb`](examples/worked_example.ipynb) walks one article up ladder on a CPU.
- [`docs/results.md`](docs/results.md) holds every ladder result for both models.

---

**Where does an LLM annotator fail?** When a language model labels documents for an
interpretive category (genre, framing, persuasion technique) and gets it wrong, the
failure can sit at different places inside the model. It may not perceive the
distinction at all. It may perceive it without routing it to its answer. It may route
it and still decide against it. Or it may rely on the wrong cues. This repository
implements the diagnosis from the paper (title and citation to be added on publication). The diagnosis is a ladder of four
measurements, taken at the position where the model reads out its answer:

| rung | question | needs |
|---|---|---|
| **perceive** | Does the model's internal state distinguish the classes? | activations, gold labels |
| **deliver** | Does that distinction reach the directions the label words are scored from? | activations, gold labels, the label words |
| **decide** | Does it determine the answer, or does a fixed lean override it? | the model's answers, gold labels |
| **reason** | Which features carry the concept into the answer? | a sparse autoencoder (SAE) |

![The ladder](docs/figs/fig_schematic.png)

The paper's Figure 1: every rung taps the path the answer takes, from the last prompt token through the
unembedding to the logits and the answer. Deliver is read from both sides, the concept side (τ) and the
score side (η); the SAE enters only at Select.

The method needs white-box access to an open-weights model and gold labels for a sample
of documents. The paper (Section 3) defines every quantity; `docs/glossary.md` explains the interpretability terms and the symbols, and `docs/apply_to_your_task.md` ends with the implementation notes.

## Install

Requires Python ≥ 3.11 and [uv](https://docs.astral.sh/uv/) (or pip).

```bash
git clone <this repository> && cd DiagnoseSAE
uv sync
cp paths.example.yaml paths.yaml   # then fill in your paths
```

Extracting activations needs a GPU. For gemma-4-E4B-it the weights alone take 15 GB in
bfloat16, and prompts that include a full annotation manual run to several thousand
tokens; the paper's extractions ran on 40 GB GPUs. Every other step runs on a CPU from
the extracted activations.

## How to use this repository

### 1. Reproduce the paper

- **Data.** The paper uses SemEval-2023 Task 3 (news in English, French, German,
  Italian, Polish and Russian). Its licence does not allow redistribution, so obtain it
  from the task organisers and set `semeval_dir` in `paths.yaml`. This repository
  ships only what we built on top of it: the cross-validation folds, the topic labels
  and the negative span pools, as document ids and character offsets.
- **Models and SAEs.** `google/gemma-4-E4B-it` and `Qwen/Qwen3.5-4B` from Hugging Face, and our SAEs
  for their last blocks, released on the Hugging Face Hub (`anonymous-submission-2027/gemma-4-E4B-layer41-saes`,
  `anonymous-submission-2027/qwen3.5-4B-layer31-saes`) together with the code and settings that trained them
  (the `training/` folders).
- **Activations.** The read-position activations behind every table, without gold labels, one dataset
  repository per model on the Hub: `anonymous-submission-2027/DiagnoseSAE-activations-gemma-4-E4B` and
  `anonymous-submission-2027/DiagnoseSAE-activations-qwen3.5-4B`.
- **Steps.** `experiments/` holds one script per table or figure, named by paper section;
  `docs/reproduce.md` lists them with their expected outputs and run times.
- **Worked example.** `examples/worked_example.ipynb` takes one outside article (a Wikinews
  article whose activations are in the dataset's `wikinews/` folder) up the four rungs on a
  CPU in a few minutes. Install with `uv sync --extra notebooks` and run it from `examples/`
  (`uv run jupyter lab`, or `uv run jupyter nbconvert --to notebook --execute worked_example.ipynb`).
  It needs `paths.yaml`, the SemEval copy, the model's tokenizer and unembedding, the genre-prompt
  activation files (`semeval_*_promptread_layer41_full-chat.pt`) and the `it-chat/` SAE.
- **Results.** `docs/results.md`: every ladder result (the paper's rows, a label-only prompt, the second
  model Qwen3.5-4B); `docs/qa.md`: reviewer questions and the measurements that
  answer them; `docs/two_sides.md`, `docs/ksweep.md`, `docs/depth.md`, `docs/sae_quality.md`: the tables behind them.

### 2. Diagnose your own annotation task

You need an open-weights chat model, a prompt that asks for one of your labels, the
label words, and gold labels for a few hundred documents.
`docs/apply_to_your_task.md` walks through:
1. extracting activations at the read position;
2. running the ladder;
3. reading the result: whether your annotator perceives, delivers or decides, and what
   to do about each.

`docs/moralization.md` shows this on a second dataset: the ladder run with the library on a public
German corpus of moralising speech acts (three tasks; scripts in `examples/moralization/`, numbers in `docs/moralization.md`).

## Repository layout

```
src/diagnose_sae/   the library: the `diagnose-sae` runner, prompts (YAML), readout, SAE, concept subspace, statistics, the ladder (task-free)
src/diagnose_sae/semeval/   the paper's data and prompts: SemEval loader, persuasion hierarchy, released folds and labels, activations
experiments/        one script per paper table or figure
data/               folds, topic labels, span pools (ids and offsets, no text) and the paper's prompts
docs/               glossary, results, reproduction guide, how to apply the method
examples/           the worked-example notebook (one article up the ladder); the Moralization Corpus trial
tests/
results/            outputs of the example scripts (activations, results, logs); not tracked
paths.example.yaml  copy to paths.yaml and fill in your paths
```

## Citation

To be added on publication.

## Licence

Code: MIT (see `LICENSE`). The SemEval-2023 Task 3 data is not included and remains
under its own terms.
