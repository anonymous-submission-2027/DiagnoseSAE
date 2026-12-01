# Moralization Corpus: the ladder on a second dataset

The trial described in `docs/moralization.md`: the ladder run with this library, as a user would run it, on a public
German corpus of moralising speech acts (Becker et al., *The Moralization Corpus*, LREC 2026; CC BY 4.0; the
`data/testset_LREC2026.json` file of its public repository). Three tasks, two models (gemma-4-E4B-it,
Qwen3.5-4B), German prompts built from the corpus's own annotation manual.

What a new dataset needs is what this folder holds: a **data loader** (`loader.py`, one function per task returning
`{id, text, label, group, ...}` items), the **prompts** as YAML (`prompts/*.yaml`, read by
`diagnose_sae.prompts.load_prompts`) and one **task file** per task (`*.yaml`: loader, prompt file, unit, model,
ladder settings, output folder). `diagnose-sae extract` and `diagnose-sae ladder` do the rest (`docs/apply_to_your_task.md`).

| task file | task | items | prompt arms |
|---|---|---|---|
| `binary.yaml` | does the snippet contain a moralisation (Ja / Nein) | 1,584 test snippets | `manual` (definition + checklist), `basic` (definition) |
| `foundations_document.yaml` | which moral foundations the snippet invokes | 538 moralising snippets | `multi` (six-way, multi-label gold), `yn_<Foundation>` (six yes/no) |
| `foundations_span.yaml` | the foundation of one marked value expression | 1,237 expressions in the 538 snippets | `multi` (and its single-label run), `yn_<Foundation>`, `multi_q` / `multi_qonly` (the expression quoted in the question) |

Outputs (activations, results, logs) go to `results/moralization/<model>/<task>/` at the repository root, which git
ignores; the numbers are summarised in `docs/moralization.md`. Everything is rebuilt from the corpus file
(`data/testset_LREC2026.json` of the corpus repository) and the model.

`analysis/` is not part of that recipe. It holds the questions `docs/moralization.md` asks of this corpus beyond the
ladder's verdicts (section 4 and the localisation table), answered on the stored npz files; a dataset without those
questions needs nothing of the kind. The per-genre balanced accuracy of section 1 is part of the ladder's own output
(`calibration.bacc_by_group` in the result JSON, one line of the report) whenever items carry a `group`.

## Running

Install the library (`uv sync` at the repository root; it installs the `diagnose-sae` command) and have the model
weights at hand. Extraction ran on a laptop GPU (Apple MPS, bfloat16; `--device cuda:0` on a CUDA machine); the
ladders run on the CPU. The readout on the stored activations reproduces the class logits the model gave on MPS
within 0.15 logits.

```bash
cd examples/moralization
export CORPUS=<path>/Paper-TheMoralizationCorpus/data/testset_LREC2026.json
export MODEL_DIR=<folder or Hugging Face id of google/gemma-4-E4B-it>

# 1. binary detection (about 2 min per arm for the ladder)
diagnose-sae extract binary.yaml                       # -> results/moralization/gemma/binary/npz/{manual,basic}.npz
diagnose-sae ladder  binary.yaml                       # -> .../binary/results/{manual,basic}.json

# 2. moral foundations, document level (extraction about 14 min per arm on MPS; seven arms)
diagnose-sae extract foundations_document.yaml
diagnose-sae ladder  foundations_document.yaml

# 3. moral foundations, span level (extraction about 52 min for the nine arms, prefix cache)
diagnose-sae extract foundations_span.yaml
diagnose-sae ladder  foundations_span.yaml             # multi, multi_q, multi_qonly and the six yes/no arms
diagnose-sae ladder  foundations_span.yaml --arms multi --single --out-name multi_single   # first-annotated label only
```

`--arms`, `--limit` (a smoke test on the first items), `--model-dir`, `--profile`, `--device` and `--out` override the
task file. Qwen3.5-4B: `run_qwen.sh extract` (GPU) then `run_qwen.sh ladder` (CPU) runs the three tasks with
`--profile Qwen/Qwen3.5-4B` into `results/moralization/qwen/`.

Every ladder call uses `diagnose()` with the paper's draw counts (permutation null 2,000, covariance null 1,000,
token null 500, gate null 300, 5 swap donors, 200 shuffled-label refits for the fitting gain), folds 4 × 3 with
seed 0, groups = genre, genre and log token count regressed out for perceive and deliver. The span task keeps the
spans of one snippet in one fold (`make_folds(..., groups=instance)`) and draws swap donors from another snippet.

Extraction uses the library's default one-character rule (`one_char="listed"`) and stores it in the npz; the ladders
read it from there. For gemma-4-E4B-it the token groups of the six foundations, Ja and Nein are identical under both
rules, so gemma's results do not depend on it; for Qwen3.5-4B Loyalität gains "L" / " L". Extraction also stores the
readout coverage (`coverage`, `top1_in_groups`, `miss_examples`), and the ladders report it first (`[cov<0.6]` below 0.6).

## The extra readings of the write-up (optional)

Run on the stored npz files after the ladders; each answers one question of `docs/moralization.md` about this corpus.

```bash
S=../../results/moralization/gemma/foundations_span
python analysis/localisation.py $S/npz multi                                    # same-snippet pairs (section 3)
python analysis/bundle_test.py  $S; python analysis/bundle_test2.py $S          # the marked expression reads the passage (section 4)
python analysis/check_cache.py  $S/npz $MODEL_DIR                               # prefix cache against full passes (Limits)
```
