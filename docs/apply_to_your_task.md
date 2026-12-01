# Diagnosing your own annotation task

You have an open-weights chat model that labels documents, a label set, and gold labels
for some of the documents. This guide finds out *where* the model's annotation goes wrong:
whether it does not represent the distinction, represents it but cannot express it in its
answer, expresses it but does not act on it, or acts on it with a biased decision rule.
Each failure has a different fix (see [Reading the result](#reading-the-result)).
The paper (Section 3) defines every quantity; the [Implementation notes](#implementation-notes) below cover what the library adds.

## What you need

- **Gold labels for a few hundred documents**, at least about 50 per class. More items
  make the permutation and bootstrap tests sharper; the paper used 1,592 documents.
- **The model's weights.** The steps below read the model's last block, where the answer
  depends on the activations only through the final norm and the unembedding, so every
  test after extraction runs on a CPU. The readout in `readout.py` implements this for
  the two profiles in `models.py`, gemma-4-E4B-it (RMSNorm with weight w, final soft-cap,
  tied embeddings) and Qwen3.5-4B; another architecture needs its own profile.
- **A GPU for extraction only**: gemma-4-E4B-it takes 15 GB in bfloat16, plus room for
  long prompts.

## 1. Write the prompt

A prompt is an optional manual (instruction and label definitions), your template with an
`{article}` slot, and the chat template. End the template where the answer starts, so the
last prompt token is the read position. Write it as a YAML file:

```yaml
# stance.yaml
manual:
  instruction: Classify the stance of the review towards the product.
  labels:
    positive: {definition: The reviewer recommends the product.}
    negative: {definition: The reviewer advises against it.}
    neutral:  {definition: No recommendation either way.}
  level: definitions          # none | names | definitions | full (full adds the examples)
template: |-
  {article}

  Stance:
classes: [positive, negative, neutral]
```

```python
from diagnose_sae.prompts import load_prompts
spec = load_prompts("stance.yaml")["default"]     # .manual, .template, .classes, .prompt(article), .ids(tok, article)
```

The manual can also be a literal text, and a file can hold several `arms` (variants that
override any key, for example two manuals or one yes/no question per label; see
`examples/moralization/prompts/`).

Label names are scored by their first token in several spellings (with and without a
leading space, lower-case and capitalised; `readout.label_token_groups`). Prefer label
names whose first tokens differ between classes; two labels that share a first token
cannot be told apart by the answer's first token.

## 2. Write the data loader

A function that returns your items as a list of dicts, `{id, text, label, group}`: `label` is a class name
as the prompt lists it, or a list of class names for a multi-label item; `group` (optional) names a
variable you do not want the concept confused with (language, source, genre): it is regressed out before
the perceive and deliver tests, and label permutations stay within it. Any other scalar field (a split, a
source id) is stored alongside. For a span task add `start` and `end` (character offsets into `text`): the
text is shown with the span between `[[` and `]]`, and `{span}` in the template is the span's text.

```python
# my_loader.py
import json

def reviews(data, split="test"):
    rows = [r for r in json.load(open(data)) if r["split"] == split]
    return [{"id": r["id"], "text": r["text"], "label": r["stance"], "group": r["product_category"]} for r in rows]
```

## 3. Write the task file and run

```yaml
# stance_task.yaml
loader: my_loader.py:reviews          # <file.py>:<function> (relative to this file) or <module>:<function>
loader_args:
  data: ${CORPUS}                     # ${VAR} is read from the environment
prompts: stance.yaml                  # step 1; `arms: [...]` restricts the arms
unit: document                        # or span
model:
  profile: google/gemma-4-E4B-it      # models.PROFILES key (also Qwen/Qwen3.5-4B)
  dir: ${MODEL_DIR}                   # local folder or Hugging Face id
  device: cuda:0
ladder: {n_perm: 2000, n_cov: 1000, n_gain_perm: 200, seed: 0}
out: results/stance                   # npz/ and results/ go here
```

```bash
diagnose-sae extract stance_task.yaml          # GPU: the model once per document and arm -> results/stance/npz/<arm>.npz
diagnose-sae ladder  stance_task.yaml          # CPU: the ladder on the stored activations -> results/stance/results/<arm>.json
```

`extract` prints the readout coverage (the share of documents whose top-1 next token is in a
label group) and a few greedy continuations of documents that miss, so you see what the model
writes instead of a label. Below 0.6 the readout misses much of what the model answers: fix
the prompt or the label names first (Implementation notes, "First tokens of one character").
Documents are never truncated: a label that depends on the end of a document cannot be read
from a truncated one. `ladder` prints the report (`Diagnosis.report()`) and writes the verdicts,
every statistic and the report to the JSON. `--arms`, `--limit` (a smoke test on the first items),
`--model-dir`, `--profile`, `--device` and `--out` override the task file (`ladder` also takes `--n-perm`,
`--n-cov`, `--n-gain-perm`, `--seed` and `--single`); `examples/moralization/` is a complete
instance (three tasks, two models).

A run with the default nulls takes minutes on a CPU for a few thousand documents. The ladder reads
a two-class task whose classes are a yes/no pair (`readout.YESNO_PAIRS`) as one yes/no question, as
in the paper; `yesno` in the prompt file forces it either way. A span task keeps the spans of one
`id` in the same fold and takes swap donors from other ids.

## Using the library directly

The two commands are thin: `runner.extract` wraps `extract.load_model`, `prompts.PromptSpec.ids`,
`extract.read_last` and `extract.coverage_check`; `runner.ladder` wraps `readout.LabelReadout`,
`sae.load_unembedding` and `diagnose.diagnose`. From Python:

```python
from huggingface_hub import snapshot_download
from diagnose_sae.diagnose import diagnose
from diagnose_sae.readout import LabelReadout
from diagnose_sae.sae import load_unembedding

model_dir = snapshot_download("google/gemma-4-E4B-it")
readout = LabelReadout(model_dir, classes, tok)          # exact answer scores from activations
E, _ = load_unembedding(model_dir)                       # for the token null
frame = np.unique(np.concatenate([tok(t, add_special_tokens=False)["input_ids"] for t in texts]))

d = diagnose(A, labels, readout=readout, E=E.numpy(), tok=tok, classes=classes,
             frame_ids=frame,                  # the token null draws from your corpus's tokens
             groups=languages,                 # optional: confound to regress out and permute within
             covariates=[np.log(n_tokens)],    # optional: e.g. document length
             coverage=cov["coverage"])         # reported first; below 0.6 readings are marked [cov<0.6]
print(d.report())
```

Folds are made with `folds.make_folds` (stratified, 4 folds × 3 repeats); pass `assign=` to use your
own, and group items that must not be split with `make_folds(labels, groups=ids)`. Optional arguments:
`other_labels={name: labels per item}` for every other labelled variable of your corpus (regressed out
for the concept side of Deliver), and `prior_scores=` the class logits on the prompt with the article
slot empty (`PromptSpec.prior`; one forward pass per template) for the label-free correction.

## Reading the result

| verdict | what it means | what to do |
|---|---|---|
| not perceived | the distinction is not stable in the activations | clearer definitions, another model, or fine-tuning; changing the answer format will not help |
| perceived, not delivered | represented, but its component does not reach the label scores on both sides (specific τ and the delivered amount η; the report says which side fails) | ask in a form the readout carries (one yes/no question per label), or train a probe on the activations |
| delivered, not decided | the concept reaches the readout, but swapping it does not change the answer's scores | something else sets the answer: check label priors and the prompt's wording |
| decided, biased | the concept sets the scores, but the decision rule leans towards some labels | correct the answer with per-label offsets fitted on labelled data; do not rewrite the prompt |

`d.perceive_deliver`, `d.decide` and `d.calibration` hold every number; the swap reports
its class-specific effect in log-odds with a bootstrap interval, and calibration the
balanced accuracy raw and with offsets fitted on training folds and evaluated held out,
also per group (`bacc_by_group`: the same held-out predictions read within each language,
source or genre, with the gold and answer shares per class) when the items carry a group.
Every pass is read at the 99th percentile of its null, and the percentile is reported
(`affinity_pctile`, `token_pctile`, `perm_pctile`, `fit_gain.pctile`, and for Deliver
`d.deliver["specific_tau_null"]["pctile"]` and `d.deliver["nulls"]["eta_share"]`). The τ-only
Deliver verdict of the submitted paper stays in `d.verdicts["deliver_tau_only"]`. "Biased" needs the
fitting gain's interval above zero and the gain above what the same fit buys on shuffled
labels; a value just above 99 is worth re-running with more draws (`n_perm`,
`n_gain_perm`).

## Which features carry it (optional)

With a sparse autoencoder for the same block, pass the SAE and the items' latents:

```python
from diagnose_sae.sae import load_sae, encode
sae = load_sae("sae_weights.safetensors", threshold=...)   # your SAE and its threshold
d = diagnose(..., sae=sae, Z=encode(sae, A))
```

The reason rung reports how much of the swap's effect the SAE can reach and how
much the top features of four selection orders recover (the paper, Section 6).

## Implementation notes

What the library does that the paper does not spell out. The quantities themselves are defined in the paper (Section 3 and the appendix "PASS/FAIL criteria").

**Data.** Three properties of the SemEval-2023 Task 3 release change results silently if missed; `diagnose_sae.semeval.articles` handles them. The train/dev split differs between subtasks: an article can be subtask-1 train but subtask-2/3 dev, so labels are looked up in both splits' files (reading one file loses 37% of the non-English framing and persuasion labels and 28% of the gold spans). Span offsets count carriage returns: about half of the non-English articles use CRLF line endings, the text shown to the model has them removed, and offsets are converted. Non-English span ends are often one character short before punctuation (24–38% of spans): the loader extends them by one character and keeps the released end alongside. An article whose persuasion label set is empty is a negative, not a missing label. Topic uses 1,926 train+dev+test articles with folds stratified on topic (train+dev lacks whole topic classes); the other tasks use the 1,592 train+dev articles with article-grouped folds.

**First tokens of one character.** The default `one_char="listed"` keeps a one-character first token only when it starts the label exactly as the prompt lists it (Qwen writes "L" + "oyalität"; "Doubt" can be "D" + "oubt") and drops one that only a derived spelling produces (lower-casing can split a label into a bare letter that unrelated continuations share). Under `one_char="drop"` such a label is not read at all. The paper's line-1 numbers use `"drop"`, and every script that reproduces them passes it explicitly.

**Coverage.** `extract.coverage_check` records per item whether the top-1 next token lies in any label group (`top1_in_groups`, mean `coverage`) and a few greedy continuations of the misses (`miss_examples`). `diagnose(coverage=...)` states it before Perceive; below 0.6 it warns and marks every reading `[cov<0.6]` but runs all rungs.

**The readout.** The readout subspace is built from the unembedding rows without the final norm's per-dimension weights; for gemma-4-E4B-it those weights have a coefficient of variation of 0.14, and the subspace built with or without them shares 97% of its span (mean squared cosine of the principal angles 0.971–0.975 across the paper's tasks). The class-name pairs read as one yes/no question are listed once, in `readout.YESNO_PAIRS`; `yesno=False` reads the two classes as a rank-2 subspace. Scores are computed exactly on the CPU from stored activations (`diagnose_sae.readout`): the final normalisation, the label rows of the unembedding and, for Gemma, the soft-cap \(g(z) = 30\tanh(z/30)\); this agrees with replays on the GPU at slope 0.996–1.007. Qwen3.5-4B has no soft-cap and a final norm that multiplies by \(1 + w\) (slope 0.9997–1.0002); the constants live in `diagnose_sae.models`. Near the soft-cap, \(\tanh\) compresses the logits, so an effect in log-odds is smaller than the same change would give in the linear range; `Diagnosis.report()` prints the 5th / 50th / 95th percentile of the winning class's logit and notes when the median is within 10% of the soft-cap.

**The two-sided verdict** (`ladder.deliver.deliver_two_sided`). Specific τ: the activations are regressed (least squares with an intercept, one fit per cell) on the one-hot gold of every other labelled variable (`other_labels`; a "missing" column where an item has none) and \(C\) is refitted; the null permutes the labels within groups and refits \(C\) (2,000 draws). η: per fold, the \(C\) component is removed from the raw activation and both states are scored through the exact readout. η can exceed 1 because the readout of the mean is not the mean readout (`eta_offset_share` carries that part). The covariance null draws directions of the same rank from \(N(0, \mathrm{Cov}(r(A_{tr})))\) per fold, orthonormalised (1,000 draws); the readout of the reduced state is in closed form (`ScoreSide`), so these draws are cheap. `n_perm` and `n_cov` can be lowered for a quick look, not for a verdict. Reported with no verdict: `changed` (the share of held-out items whose answer changes when the component is removed), `overturned` (the share whose top-minus-second margin is overturned) and `auc_*` (output AUCs with and without the component).

**Decide.** The offsets are fitted on every fold repeat; the reported balanced accuracy is the mean over repeats with its range (`bacc_by_repeat`), while the gain's paired interval and its fitting-gain null are taken on repeat 0, as in the paper. A label-free correction (the class scores on the prompt with the article slot empty subtracted, then the argmax) is reported beside it when `diagnose()` is given `prior_scores`: `readout.LabelReadout.class_logits` of the activation at the last token of `prompts.prior_prompt(template, manual)`, shape (K,), or (n, K) when items use different templates. The concept swap's interval resamples documents within each language (`stats.strat_boot`): `diagnose()` uses `swap_unit="item"` (per document the mean over its donors, then a bootstrap over documents within `groups`), while `concept_swap`'s own default stays `unit="pair"`, with which the stored per-language cells were made. The swap fits \(C\) on the raw activations, as the paper does; Perceive and Deliver run on the residualised activations.

**The SAE.** The released Gemma SAE (IT-chat, block 41, 65,536 features) was trained with sae_lens as a Matryoshka BatchTopK SAE (k = 100) and is read as a JumpReLU: a feature's activation is its encoder pre-activation where a gate is open, else zero. The checkpoint admits two gates (`sae.load_sae(convention=...)`). **paper** (the default, every number in the paper): one threshold for all features on the unscaled pre-activation, 0.9308, calibrated to a mean of 100 active features per token on held-out article tokens; `sae.calibrate_threshold` reproduces it from the same 26,970 tokens. **trained**: the gate the SAE was trained with, pre-activation × decoder norm > 0.679 (the stored top-k threshold). A feature adds the same vector under both; on held-out tokens the two share about 80% of active features (Jaccard 0.78–0.85), firing rates correlate at 0.98–0.99, and the trained gate is slightly less sparse (L0 110–116 against 103–112). The Hub release stores the weights in sae_lens's standard form (decoder norms folded into the encoder, unit-norm decoder rows) with the paper's threshold per feature on that scale (`threshold_calibrated.safetensors` = 0.9308 × decoder norm); `load_sae` unfolds them, so latents are on the paper's scale whichever copy is loaded (at the genre prompt's read position the active features are identical and the latents agree to 1.3e-6 relative).
