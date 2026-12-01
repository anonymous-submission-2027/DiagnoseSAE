# The ladder on a second dataset: the Moralization Corpus

A trial of the method with this library on a public German corpus, with the paper's two models (sections 1–4 gemma-4-E4B-it, section 5 Qwen3.5-4B). One language, one pooled cell
per prompt, n = 538–1,584: a trial of the method, not a study of the corpus. Scripts: `examples/moralization/`; the outputs are written to `results/moralization/` (not tracked) and summarised here.

**Setup.** Moralization Corpus (Becker et al., LREC 2026; CC BY 4.0): five-sentence snippets from seven genres,
annotated for moralising speech acts and the moral foundations their value expressions invoke; the twelve poles are
merged into six foundations (Fürsorge, Fairness, Loyalität, Autorität, Reinheit, Freiheit). gemma-4-E4B-it, chat
template, last block, last prompt token; German prompts built from the corpus's annotation manual; extraction on a
laptop GPU (MPS, bfloat16; the CPU readout reproduces the logits within 0.15). `diagnose()` with the paper's draw counts
(permutation 2,000, covariance 1,000, token 500), groups = genre, folds 4 × 3, yes/no read as one direction, Deliver
from both sides (specific τ, η). No SAE.

## 1. Does the snippet contain a moralisation? (1,584 snippets, 489 positive)

| rung | definition + checklist | definition only |
|---|---|---|
| Perceive: stability (p99) / concept AUC | 0.998 (0.92) / 0.79 | 0.998 (0.93) / 0.79 |
| Deliver, concept side: τ, percentile | 0.025, 92.3 | 0.031, 95.4 |
| Deliver, score side: η, percentile (permutation; covariance) | 0.87, 99.95; 100 | 0.89, 100; 100 |
| two sides | score side only | score side only |
| Decide: swap, log-odds [95%] | +0.93 [+0.82, +1.03] | +0.75 [+0.67, +0.83] |
| answer: yes-rate (gold 0.31); macro F1 | 0.18; 0.70 | 0.21; 0.72 |
| balanced accuracy raw → fitted (gain's null percentile) | 0.68 → 0.74 (62) | 0.70 → 0.74 (82) |

Perceived; the concept carries most of the Ja − Nein score variance but its share inside the readout is not above
shuffled labels; the swap moves the answer; the answer defaults to Nein in every genre (yes 7–39% against gold 14–48%),
and offsets lift balanced accuracy no more than shuffled-label offsets do. Macro F1 0.70–0.72 sits between the corpus
paper's Mistral-Small-3.2 (0.69) and Claude 3.5 Haiku (0.70), below its three strongest models (0.75–0.78); not like
for like.

## 2. Which foundations? Document level (538 snippets, gold = the set of their expressions' foundations)

| | six-way prompt | yes/no, six questions |
|---|---|---|
| Perceive | perceived (0.88, concept AUC 0.66) | 5 of 6 (Autorität 0.940 vs p99 0.941) |
| Deliver | neither (τ 94.7th; η 97.9th / 100th) | 0 of 6 both; Fürsorge, Loyalität, Reinheit score side only; the others neither |
| Decide: swap | +5.33 [+5.01, +5.66]; 36% into the donor's class (control 15%) | +0.2 to +0.7; Reinheit none |
| answer | Fürsorge and Fairness 83% of top answers; output AUC 0.70 | Reinheit biased (0.57 → 0.63); others not |

## 3. Which foundation at a marked expression? Span level (1,237 expressions, `[[ ]]` marked; folds and donors by snippet)

| | six-way prompt | yes/no, six questions |
|---|---|---|
| Perceive | perceived (0.88, 0.70) | 6 of 6 |
| Deliver | both (τ 100th; η 0.97 at the 100th / 100th) | Fairness both; Freiheit concept side only; Fürsorge, Loyalität, Reinheit score side only; Autorität neither |
| Decide: swap | +4.87 [+4.66, +5.07]; 38% (control 14%) | +0.16 to +0.88 |
| answer | Fairness 38% of top answers (gold 28%), Fürsorge 36% (46%); output AUC 0.76; single-label calibration 0.37 → 0.41 (98.5th) | no question biased |

Document → span: the six-way readout goes from neither to both sides (τ 0.026 → 0.030 while the null falls; η 0.84 →
0.97), concept AUC 0.66 → 0.70, output AUC 0.70 → 0.76. This is the paper's persuasion pattern (23-way document prompt
not delivered, span prompt delivered) on another corpus and language. The decision side is the same in every form: a
lean to Fairness, away from Fürsorge and Reinheit.

## 4. The marked expression reads the passage

721 of the 1,237 expressions share their snippet with an expression of another foundation. For each foundation f, over
expressions whose own foundation is not f, a direction fitted on "f annotated elsewhere in the snippet" vs "f nowhere"
separates held-out expressions above its null in every yes/no cell (AUC 0.59–0.69) and in 4 of 6 six-way cells, also
with the own foundation held fixed in the strata; the direction fitted on f itself transfers to this contrast (AUC
0.53–0.70). The answer follows: Ja about twice as often when f is elsewhere in the snippet (Fürsorge 0.21 vs 0.13,
Fairness 0.31 vs 0.19, Freiheit 0.29 vs 0.10). The gold does not bundle foundations (pair lift mostly below 1), and the
f direction does not follow gold co-occurrence among snippets without f (no consistent Spearman sign): the state and the
answer carry what the passage invokes elsewhere, as the annotators read it.

Localisation on the 863 same-snippet pairs with different foundations (identical text, only the mark moves):

| | marked `[[ ]]` | marked and quoted | quoted only |
|---|---|---|---|
| top answer = gold, all expressions | 0.51 | 0.57 | 0.59 |
| pairs: answers differ / both right | 0.36 / 0.09 | 0.54 / 0.19 | 0.58 / 0.26 |
| per-expression accuracy on pairs (snippet majority 0.43) | 0.38 | 0.48 | 0.53 |
| wrong answer is a foundation present elsewhere (chance) | 0.68 (0.38) | 0.65 (0.37) | 0.61 (0.34) |
| concept AUC / output AUC / swap | 0.70 / 0.76 / +4.9 | 0.75 / 0.79 / +6.9 | 0.74 / 0.80 / +7.4 |

Quoting the expression reduces the passage's pull without removing it; the ladder's reading does not change. Whether
reading the passage is a failure depends on the unit the task is scored at; the ladder shows where the answer comes
from.

## 5. Qwen3.5-4B on the same data

Same scripts and draw counts, extraction on an A100, drop rule (Qwen writes Loyalität as "L" + "oyalität"; under the
listed rule τ rises about 15% in every six-way arm, η falls 0.01–0.04, no verdict changes).

| | 1. moralisation: checklist / definition only | 2. foundations, document, six-way | 3. foundations, span, six-way |
|---|---|---|---|
| Perceive: stability (p99) / concept AUC | 0.998 (0.94) / 0.75; 0.998 (0.93) / 0.75 | 0.83 (0.63) / 0.66 | 0.90 (0.64) / 0.73 |
| Deliver: τ percentile; η (permutation; covariance) | 93.5; 1.15 (99.85; 100) / 97.1; 1.15 (100; 100) | 94.7; 0.54 (100; 100) | 99.0, equal to the p99; 0.73 (100; 100) |
| two sides | score side only / score side only | score side only | score side only |
| Decide: swap log-odds; into the donor's class (control) | +0.45; 0.47 (0.38) / +0.48; 0.50 (0.41) | +1.47; 26% (13%) | +1.63; 27% (14%) |
| answer | yes-rate 0.31 (gold 0.31), per genre 0.17–0.52 (gold 0.14–0.48); balanced accuracy 0.67 → 0.70 (100th) / yes 0.40; 0.69 → 0.69 (97th) | output AUC 0.66 | output AUC 0.71; single-label calibration 0.34 → 0.36 (98th) |

Yes/no per foundation (document / span): both sides Fairness, Freiheit / Fairness, Freiheit, Loyalität; score side only
Autorität, Loyalität / Fürsorge; neither Fürsorge, Reinheit / Reinheit; Autorität not perceived (stability 0.93 vs
p99 0.96 / 0.90 vs 0.93) and concept side only at the span. Swaps +0.15 to +0.40, all decided; no question measurably
biased.

Span variants: marked and quoted τ 97.4th, η 0.81, swap +2.72; quoted only 95.6th, 0.81, +2.84. Localisation on the
863 pairs: per-expression accuracy 0.31 / 0.39 / 0.40 (marked / marked and quoted / quoted only) against the snippet
majority 0.43; a wrong answer names a foundation present elsewhere 0.43–0.49 (chance 0.35–0.36). Section 4's contrast:
the elsewhere-vs-nowhere direction is above its null in 6 of 6 yes/no cells (AUC 0.61–0.68) and 3 of 6 six-way cells;
Ja about twice as often when f is elsewhere (Fürsorge 0.20 vs 0.09, Fairness 0.67 vs 0.35, Freiheit 0.36 vs 0.11); no
consistent Spearman sign with gold co-occurrence.

Against gemma: Perceive, Decide and the yes/no verdicts fall in the same places; η is lower throughout (six-way
documents 0.54 vs 0.84, spans 0.73 vs 0.97), and the six-way span readout stops at the concept-side bar (τ at the
99.0th, gemma 100th), so it is score side only where gemma's is both. Document → span moves the same way (τ 0.036 →
0.050, η 0.54 → 0.73, concept AUC 0.66 → 0.73, output AUC 0.66 → 0.71). Outputs under `results/moralization/qwen/`.

## Limits

One language; two models; rare foundations (Autorität 42 expressions, Loyalität 77); several cells within a point of the
bar (Qwen's six-way span τ sits on it); the span null shuffles expressions within genre, not snippets; MPS bfloat16 with a prefix cache (checked against
full passes); logits within 10% of the soft-cap; six-way prompts read the first answer token only; manual blocks are
condensations of the corpus manual, no few-shot examples.
