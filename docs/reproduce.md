# Reproducing the paper

What the public code reproduces, and what it needs. Every script below has been run on the released
activations: the point estimates (stability, concept AUC, gate, τ, balanced accuracies, swap effects,
completeness, ablation excess) equal the stored values; percentiles and intervals depend on the random
stream and agree within Monte Carlo error.

## What you need

- **SemEval-2023 Task 3** from the task organisers (`semeval_dir` in `paths.yaml`). It
  cannot be redistributed.
- **The model's weights and tokenizer** (`model`, `model_dir`). Everything except extraction runs
  on a CPU: the unembedding matrix and the tokenizer are read, the model is not run.
- **Read-position activations** (`activations_dir`; format in `diagnose_sae/semeval/activations.py`).
  Extract them with `diagnose_sae.extract` (one 40 GB GPU for gemma-4-E4B-it), or use the released
  files: `huggingface_hub.snapshot_download("anonymous-submission-2027/DiagnoseSAE-activations-gemma-4-E4B",
  repo_type="dataset", local_dir=<activations_dir>)`. The span yes/no files (tag
  `spanmark-full-chat-yn`, 4.3 GB) are needed only for the span one-vs-rest rows.
- **The SAE** for the reason rung (`sae`): the `it-chat/` folder of `anonymous-submission-2027/gemma-4-E4B-layer41-saes`
  (`huggingface_hub.snapshot_download(..., allow_patterns="it-chat/*")`); `sae.load_sae` reads it on the paper's scale.
- **This repository's `data/`**: fold assignments, topic labels, label words, prompt templates and
  questions, negative span pools, the probe's feature orders.
- **Qwen3.5-4B rows**: the same scripts with `model: Qwen/Qwen3.5-4B` in `paths.yaml` (layer 31 follows from the
  model profile), `model_dir` the model's snapshot, `activations_dir` the files of
  `anonymous-submission-2027/DiagnoseSAE-activations-qwen3.5-4B`, and `sae` the `btk-mat/` folder of
  `anonymous-submission-2027/qwen3.5-4B-layer31-saes`.

No released file carries SemEval gold labels. Document labels and span labels are read from your
SemEval copy; the span activation files are joined to it by span id (`article:start:end`).

## Experiments

| paper element | script | notes |
|---|---|---|
| Ladder table, document rows: genre, topic, framing, document persuasion (23 techniques and 6 parents), pooled and per language | `experiments/10_ladder_table.py` | |
| Ladder table, span rows: readout per parent or per technique, concept on parents or techniques, pooled and per language | `experiments/11_ladder_spans.py` | a pooled cell with 23 techniques takes about 130 CPU-hours at 2,000 draws; run cells separately (`--scopes`) |
| One question per label (yes/no), document rows: genre (3 questions), framing (14), pooled and per language | `experiments/12_ladder_yesno.py` | |
| One question per label (yes/no), span rows: persuasion (23 technique questions), pooled and per language | `experiments/12_ladder_yesno.py --tasks persuasion` | reads the span yes/no files; a pooled cell takes a few hours per technique at 2,000 draws; run cells separately (`--labels`, `--scopes`) |
| Presence of persuasion (gold spans against negative pools: random, DeepSeek), pooled and per language | `experiments/13_presence.py` | `data/span_pools/deepseek_fp.jsonl` lacks 681 of the pool's 2,945 spans, so the DeepSeek pool's per-parent answer AUCs differ slightly from the paper's |
| Language identification (instrument control): the document's language, asked (language-ID prompt) and not asked (genre prompt), pooled | `experiments/14_language_id.py` | |
| Label-count control: the framing rows with the number of gold frames regressed out, pooled and per language | `experiments/15_label_count.py` | |
| Calibration and the decision rule: genre (three-way and yes/no), framing yes/no (14 frames), topic (without and with Other); balanced accuracy raw, PMI, fitted on folds, and the fitting-gain null | `experiments/16_calibration.py` | PMI needs the label-free prior (`--prior`, or `--compute-prior`: one forward pass per template). The paper's prior was computed on a GPU; on a CPU the label logits differ by up to 0.7 (correlation 0.9998), so PMI can differ slightly |
| Concept swap: genre, topic, framing per language and pooled, language ID | `experiments/17_concept_swap.py` | language ID: the paper's cell has one donor, the script's protocol several; the effects agree within error |
| Deliver from both sides, every row: the concept side (specific τ) and the score side (η) with their nulls, for the document rows, the one-question rows, the span rows, presence and language ID | `experiments/19_deliver_two_sided.py` | one kind of row per call (`--kind`); a pooled span cell takes a few hours |
| Reason rung: completeness, feature orders, feature ablation (cumulative and independent, k = 12 and 25) with the pooled excess, logit lens | `experiments/18_reason.py` | encodes the released activations with the SAE (`sae.load_sae`); the Hugging Face folder's unfolded weights agree with the training checkpoint's to 1e-5. The probe orders are released (`data/probe_orders/fold_probes.json`), the probes themselves are not |

## Running the ladder table

```bash
cp paths.example.yaml paths.yaml      # fill in
python experiments/10_ladder_table.py --paths paths.yaml
```

Each cell draws 2,000 permutations. A pooled cell takes from minutes (genre) to a few hours
(23 techniques) on one core; cells are independent, write one file each and are skipped when
present, so the script can be run once per cell in parallel
(`--tasks genre --scopes pooled`).

Options that change what is measured, each recorded in the output's `_spec`:
`--tag` (prompt condition of the activation files), `--template TASK=ID`, and `--one-char listed`
(the paper, Section 3, Deliver).

## Another model

The ladder reads the last block's output and the final-layer readout, so a model needs a profile
(`diagnose_sae/models.py`): the index of its last block, its chat-template options, whether its
final norm multiplies by `w` or `1 + w`, and its logit soft-cap if any. Profiles are included for
gemma-4-E4B-it and Qwen3.5-4B. The token frame and the label tokens depend on the tokenizer and
are rebuilt per model.
