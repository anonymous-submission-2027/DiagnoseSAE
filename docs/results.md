# Results: both models, all rows

Every ladder result. Table 1 is the paper's ladder table (Gemma, the paper's prompt); Table 2 the same rows under
a label-only prompt (line 2); Tables 3 and 4 Qwen3.5-4B under both. Other pages: `glossary.md` (terms), `qa.md` (reviewer questions), `two_sides.md`, `ksweep.md`,
`depth.md`, `sae_quality.md`, `moralization.md`.

Line 1 = the paper's prompt and one-character rule (a one-character first token is dropped). Line 2 adds "Answer with
the label only and do not output anything else." and keeps single-character first tokens as listed. Qwen's framing and
document-persuasion answers under line 1 rarely start with a label token (coverage < 0.01), so those rows are read in
line 2 and the line-1 values are shown without a verdict ([cov<0.6]).

## Figures

Interactive versions (`.html`, hover shows every number) are beside the images in `docs/figs/`.

**Depth.** Per block, pooled: concept AUC (◆ peak), τ against its permutation null, τ's percentile (● delivered), and
the concept swap replayed from each block (solid) against the same-class control (dotted); A100.

![Depth](figs/fig_layers.png)

**Deliver from both sides.** Concept-side share (specific τ ÷ its null's p99) against score-side effect (η ÷ the larger
of its two nulls' p99); delivered = both above 1. Left: the 105 document cells. Right: the 801 other cells.

![Two sides](figs/fig_two_sides.png)

**Mixing test.** A share p of the presence negatives replaced by gold spans relabelled as negatives: τ and its
percentile are flat, the concept AUC falls; right: per language, 500 permutations, 20 draws.

![Mixing](figs/fig_mixing.png)

**Decide-side corrections.** Balanced accuracy raw, label-free prior (PMI), contextual calibration (three fillers
averaged) and fitted offsets; both models, A100.

![Corrections](figs/fig_cc.png)

**Feature selection over k** (the paper's Figure 6, both models). Completeness (k = 1–50) and cumulative ablation
excess over matched decoys (k = 1–25), attribution against the probe order, mean over languages; dotted lines at
k = 12 and 25. Gemma solid, Qwen dashed.

![Feature selection](figs/fig_k.png)

**The three AUCs** per row (concept directions held out; a linear probe; the model's label scores), within language,
pair-weighted, submission prompt. Where the probe is far above the output, the state carries more than the answer
shows.

![AUCs](figs/fig_auc.png)

The same under the label-only prompt (line 2).

![AUCs, line 2](figs/fig_auc_line2.png)

## The four tables

Line 2 adds "Answer with the label only and do not output anything else." (activation tag `full-chat-lo`).

Conventions:
- Deliver "x of 7" = pooled + six languages; delivered = permutation and token percentiles both > 99. Cell: x of 7 (pooled permutation percentile; tok if < 100; pooled τ).
- At 500 draws a percentile of 99.8 or lower is undecided under the interval rule ("undecided at 500 draws"); 100 passes.
- Perceive: pooled stability (its permutation percentile) / concept AUC. Decide bacc: raw -> fitted pooled, gain with 95% interval. TV: total variation vs the null's p99 (pass: TV <= p99).
- Swap: into donor % (same-class control %), mean over 6 languages; count of languages whose class-specific effect interval is above 0. Spans: into donor (control).
- Reason (the paper prints it under Select; shown as its own columns): excess per language = languages with an excess interval above 0, attrib and probe_fold, independent / cumulative (cumulative is the ladder's mode), k = 12; pooled excess = probe_fold / attrib, cumulative unless stated, with intervals; completeness = k = 12, probe_fold / attrib, mean over 6 languages; lens = writer-rank summary (rank of the task's best label first token among each ordered feature's promoted tokens, features with best order rank <= 12): count with rank < 10 / n (median rank).
- Qwen markers: [G-scale] a fixed number set on gemma (k = 12 features; the 1-nat bar on the swap), compare signs not sizes; [G-reg] a prediction registered for gemma, tested out of sample on Qwen; [cov<0.6] readout coverage under the paper's rule below 0.6 (the answer does not begin with a label token), line-1 values shown without a verdict, the verdict read in line 2.
- *not computed* = no run exists for the cell.

Footnotes: (a) gemma line 2 topic / genre / framing Deliver: the token groups are identical under both one-character rules, so the label-only run is the listed-rule result. (b) Qwen line 2 topic / genre Deliver: no listed-rule run exists; Qwen's audited coverage is 1.00 under both rules for these tasks, consistent with identical groups (not otherwise verified). (c) Persuasion swap / excess score full technique names and do not depend on the one-character rule.

## Table 1. gemma-4-E4B-it, line 1: the paper's prompt and one-character rule

| row | cov | Perceive | Deliver | Decide: bacc | Decide: TV | Select: swap | Reason: excess per language | Reason: pooled excess | Reason: completeness | Reason: lens |
|---|---|---|---|---|---|---|---|---|---|---|
| language, asked | 1.00 / 1.00 | 1.000 (100) / 1.000 | 1 of 1 (100; τ 0.0814) pooled | 0.999 -> 0.999 | 0.001 vs 0.037, pass | 100.0% (2.8%), pooled; specific +32.72 [+32.40, +33.05] | attrib 1/1 of 1 (+6.58 / +6.89); probe_fold 1/1 of 1 (+3.62 / +4.63) (ind / cum) | +4.634 [+4.434, +4.828] / +6.893 [+6.798, +6.987] | 0.31 / 0.51 | rank < 10 / n (median rank): attrib 9/18 (7.5); probe_fold 4/14 (180); writer 8/13 (1) (language-name groups of the language-ID readout) |
| language, not asked | n/a | 0.981 (100) / 0.792 | 1 of 1 (100; τ 0.0137) | not in ladder | not in ladder | not in ladder | not in ladder | n/a | n/a | n/a |
| topic (Decide: no Other) | 1.00 / 1.00 | 0.999 (100) / 0.945 | 5 of 7 (99.70; τ 0.0464) | 0.984 -> 0.985, +0.001 [-0.004, +0.006]; fitting-gain null 100 (500 draws) | 0.026 vs 0.046, pass; 6 classes 0.070 vs 0.035, fail | 85.6% (25.2%); 6 of 6 [mean over 6 languages] | attrib 6/6, probe_fold 6/6 of 6 (ind / cum) | +1.595 [+1.505, +1.695] / +3.548 [+3.333, +3.753] | 0.14 / 0.34 | rank < 10 / n (median rank): attrib 11/32 (1038); probe_fold 8/119 (3369); writer 11/20 (5) |
| genre, 3-way | 1.00 / 1.00 | 0.989 (100) / 0.766 | 5 of 7 (99.45; τ 0.0564) | 0.459 -> 0.616, +0.157 [+0.122, +0.195]; fitting-gain null 99.45 (2000 draws) | 0.191 vs 0.030, fail | 16.2% (9.6%); 6 of 6 [mean over 6 languages] | attrib 5/5, probe_fold 0/0 of 6 (ind / cum) | -0.036 [-0.058, -0.013] / +0.665 [+0.560, +0.772] | 0.01 / 0.30 | rank < 10 / n (median rank): attrib 6/37 (1163); probe_fold 3/100 (5000); writer 7/19 (28) |
| genre, one-vs-rest (3 questions) | 1.00 / 1.00 | stability 0.987-0.997, pctile min 100; concept AUC 0.727 / 0.785 / 0.781 (opinion / reporting / satire) | pooled 1 of 3; 7 of 21 cells | 0.462 -> 0.639, +0.177 [+0.135, +0.212]; fitting-gain null 100 (500 draws) | as yes/no 0.170 vs 0.030, fail | 24.7% (23.2%); 18 of 18 [mean over 18 cells] | attrib 16/15, probe_fold 3/3 of 18 (ind / cum) | -0.018 [-0.029, -0.006] / +0.826 [+0.762, +0.895] | 0.05 / 0.25 (mean over 18 cells) | rank < 10 / n (median rank): attrib 5/92 (2948); probe_fold 3/794 (5000); writer 5/25 (241) (Yes / No answer tokens) |
| framing, short cue | n/a | 0.715 (100) / 0.569 | 0 of 7 (65.80; tok 54.8; τ 0.0084) | not in ladder | not in ladder | 4.0% (3.2%); 4 of 6 [mean over 6 languages] | attrib 1/1, probe_fold 1/1 of 6 (ind / cum) | +0.034 [+0.014, +0.055] / +0.061 [+0.030, +0.090] | 0.43 / 1.32 | rank < 10 / n (median rank): attrib 4/65 (3461); probe_fold 3/197 (4457); writer 4/41 (403) (framing label groups) |
| framing, 14-way | 0.59 / 0.59 | 0.867 (100) / 0.708 | 7 of 7 (100; τ 0.0932) | n/a (multi-label) | n/a | 62.8% (8.3%); 6 of 6 [mean over 6 languages] | attrib 6/6, probe_fold 6/6 of 6 (ind / cum) | +0.497 [+0.443, +0.553] / +1.120 [+1.027, +1.210] | 0.13 / 0.25 | rank < 10 / n (median rank): attrib 5/30 (270.5); probe_fold 7/123 (2396); writer 11/26 (19) |
| framing, one-vs-rest (14 questions) | 1.00 / 1.00 | stability 0.993-0.999, pctile min 100; concept AUC 0.632-0.873 | pooled 11 of 14; 61 of 98 cells | mean raw 0.723 -> 0.745; gain interval > 0 in 5 of 14, < 0 in 2; fitting-gain null > 99 in 7 of 14 (500 draws; 3 of them <= 99.8) | 1 of 14 questions pass (Health_and_safety) | 51.5% (49.1%); 84 of 84 [mean over 84 cells] | attrib 57/65, probe_fold 33/33 of 84 (ind / cum); probe_fold has an interval in 82 of 84 | +0.086 [+0.077, +0.096] / +0.806 [+0.773, +0.837] | 0.11 (20 cells non-finite) / 0.66 (mean over 84 cells) | rank < 10 / n (median rank): attrib 6/87 (2291); probe_fold 6/817 (5000); writer 5/28 (253) (Yes / No answer tokens) |
| persuasion, document, 23 | 0.004 / 0.004 (statement template); question template 0.12 / 0.12 | 0.674 (100) / 0.589 | 0 of 7 (25.05; tok 38.4; τ 0.0096) | n/a | n/a | n/a (no donor) | n/a | n/a | n/a | n/a |
| persuasion, document, 6 parents | as above | 0.732 (100) / 0.640 | 0 of 7 (3.35; tok 37.6; τ 0.0022) | n/a | n/a | n/a (no donor) | attrib 1/1, probe_fold 1/1 of 6 (ind / cum) | +0.021 [+0.003, +0.040] / +0.014 [-0.048, +0.080] | not computed | rank < 10 / n (median rank): attrib 2/48 (1525); probe_fold 2/172 (2482); writer 3/18 (176.5) (technique-name first token) |
| persuasion, span, per parent | 0.93 / 1.00 | 0.963 (100) / 0.668 | 5 of 7 (100; τ 0.0148); listed rule: 6 of 7 (100; τ 0.0163) | n/a (answer is a set) | unspaced 0.360 vs 0.044, fail; spaced 0.398 vs 0.044, fail | unspaced 18.7% (8.6%); 6 of 6; P2 holds (4 of 6); spaced 18.2% (9.0%); 6 of 6; P2 holds (4 of 6) | unspaced 1 of 6, spaced 1 of 6 (independent; attrib order) | +0.108 [-0.017, +0.230] / +0.220 [+0.051, +0.403] | unspaced 0.05 / 0.33; spaced 0.09 / 0.41 | rank < 10 / n (median rank): attrib 8/41 (408); probe_fold 6/77 (1311); writer 7/16 (52.5) (technique-name first token; spaced-name span orders) |
| persuasion, span, per technique | as above | 0.930 (100) / 0.698 | 6 of 7 (100; τ 0.0257); listed rule: 7 of 7 (100; τ 0.0302) | n/a | (as above) | (as above) | (as above) | (as above) | (as above) | (as above) |
| persuasion, span, one-vs-rest (23 questions) | 1.00 / 1.00 | stability 0.80-1.00, pctile min 97.85; concept AUC 0.58-0.87, mean over 23 0.708 | pooled 14 of 23; 84 of 157 cells | not in ladder | not in ladder | 19.0% (16.3%), pooled; effect +0.60 [+0.59, +0.60] | attrib 80/92, probe_fold 26/26 of 134 (ind / cum); probe_fold has an interval in 76 of 134; attrib < 0: de -0.04 [-0.06, -0.01], it -0.08 [-0.11, -0.06], ru -0.10 [-0.13, -0.06], de -0.02 [-0.04, -0.01], de -0.06 [-0.09, -0.04], ru -0.08 [-0.10, -0.05], fr -0.04 [-0.06, -0.02], de -0.10 [-0.13, -0.08], en -0.14 [-0.15, -0.12], fr -0.11 [-0.13, -0.09], it -0.12 [-0.14, -0.10], pl -0.03 [-0.06, -0.01], ru -0.15 [-0.19, -0.12], ru -0.03 [-0.06, -0.00], de -0.13 [-0.14, -0.11], fr -0.05 [-0.07, -0.02], it -0.06 [-0.09, -0.03], pl -0.16 [-0.20, -0.12], fr -0.02 [-0.05, -0.00], it -0.05 [-0.07, -0.03], ru -0.08 [-0.10, -0.06], ru -0.03 [-0.05, -0.01], de -0.02 [-0.03, -0.00], it -0.04 [-0.06, -0.02], de -0.02 [-0.03, -0.00], de -0.03 [-0.05, -0.01], ru -0.05 [-0.07, -0.02], de -0.07 [-0.09, -0.05], en -0.10 [-0.11, -0.08], fr -0.08 [-0.10, -0.06], it -0.08 [-0.09, -0.06], ru -0.09 [-0.12, -0.06], de -0.12 [-0.14, -0.11], fr -0.03 [-0.05, -0.00], pl -0.10 [-0.13, -0.07], it -0.03 [-0.04, -0.01], ru -0.07 [-0.09, -0.05], ru -0.03 [-0.05, -0.01] (ind, cum) | -0.018 [-0.019, -0.017] / +0.044 [+0.042, +0.045] | 0.03 (85 cells non-finite) / 0.12 (mean over 134 cells) | rank < 10 / n (median rank): attrib 5/127 (5000); probe_fold 5/748 (5000); writer 5/26 (270) (Yes / No answer tokens) |
| persuasion, span, presence (DeepSeek pool) | 0.99 / 0.99 | 0.993 (100) / 0.583 | 0 of 7 (71.90; tok 98.6; τ 0.0047); random pool 0 of 7 (79.20; tok 99.6; τ 0.0050) | 0.547 -> 0.543, -0.004 [-0.009, +0.000] | n/a by design (PD `_spec.tvd`) | 27.8% (24.6%), pooled | attrib 6/6, probe_fold 4/4 of 6 (ind / cum) | +0.019 [+0.015, +0.023] / +0.309 [+0.295, +0.324] | 0.07 / 1.04 | rank < 10 / n (median rank): attrib 6/51 (3958); probe_fold 3/254 (5000); writer 5/20 (253) (Yes / No answer tokens) |

Pooled swap (Select; as the paper's ladder table prints: into donor (control); effect [interval]). Pooled excess is in the Reason columns above:

| row | pooled swap |
|---|---|
| topic | 86.3 (24.2); +22.16 [+21.76, +22.58], interval > 1 |
| genre | 15.9 (10.7); +3.95 [+3.75, +4.16], interval > 1 |
| framing | 64.1 (8.1); +10.43 [+10.21, +10.66], interval > 1 |
| langid | see the language row above |
| span, unspaced | 18.6 (8.6); +1.90 [+1.81, +1.99], interval > 1 |
| span, spaced | 18.2 (8.9); +3.74 [+3.52, +3.95], interval > 1 |
| yes/no (genre + framing) | specific: interval > 0 in 17 of 17; into_diff: interval > 0 in 17 of 17 |

## Table 2. gemma-4-E4B-it, line 2: label-only prompt (`full-chat-lo`), listed one-character rule

| row | cov | Perceive | Deliver | Decide: bacc | Decide: TV | Select: swap | Reason: excess per language | Reason: pooled excess | Reason: completeness | Reason: lens |
|---|---|---|---|---|---|---|---|---|---|---|
| language, asked | single prompt (answer is a language name); see line 1 | single prompt (answer is a language name); see line 1 | single prompt (answer is a language name); see line 1 | single prompt (answer is a language name); see line 1 | single prompt (answer is a language name); see line 1 | single prompt (answer is a language name); see line 1 | single prompt (answer is a language name); see line 1 | single prompt (answer is a language name); see line 1 | single prompt (answer is a language name); see line 1 | single prompt (answer is a language name); see line 1 |
| language, not asked | single prompt (answer is a language name); see line 1 | single prompt (answer is a language name); see line 1 | single prompt (answer is a language name); see line 1 | single prompt (answer is a language name); see line 1 | single prompt (answer is a language name); see line 1 | single prompt (answer is a language name); see line 1 | single prompt (answer is a language name); see line 1 | single prompt (answer is a language name); see line 1 | single prompt (answer is a language name); see line 1 | single prompt (answer is a language name); see line 1 |
| topic (Decide: no Other) | proxy: top token a candidate 0.99 (listed; no answer audit) | 0.999 (100) / 0.948 | 6 of 7 (99.90; τ 0.0428) (a) | folds (n 1043) 0.984 -> 0.985, +0.001 [-0.003, +0.007]; fitting-gain null 100 (500 draws); dev (n 358, 6 classes) 0.930 [0.908, 0.948] -> 0.945 [0.922, 0.964], per language 0.934 [0.905, 0.960] | 0.026 vs 0.046, pass; 6 classes 0.085 vs 0.035, fail | 85.3% (25.8%); 6 of 6 [mean over 6 languages] | attrib 6/6, probe_fold 6/6 of 6 (ind / cum) | +2.142 [+2.029, +2.258] / +4.017 [+3.779, +4.263] | 0.16 / 0.36 | rank < 10 / n (median rank): attrib 11/29 (337); probe_fold 8/117 (5000); writer 10/16 (2.5) |
| genre, 3-way | proxy: top token a candidate 1.00 (listed; no answer audit) | 0.989 (100) / 0.765 | 1 of 7 (95.40; τ 0.0268) (a) | folds (n 1592) 0.488 -> 0.652, +0.164 [+0.121, +0.193]; fitting-gain null 100 (500 draws); dev (n 358) 0.567 [0.505, 0.629] -> 0.656 [0.594, 0.720], per language 0.688 [0.624, 0.748] | 0.168 vs 0.030, fail | 17.8% (13.6%); 6 of 6 [mean over 6 languages] | attrib 5/5, probe_fold 3/3 of 6 (ind / cum); attrib < 0: en -0.21 [-0.38, -0.05] (ind, cum) | +0.064 [+0.045, +0.083] / +0.422 [+0.326, +0.518] | 0.03 / 0.32 | rank < 10 / n (median rank): attrib 6/32 (593); probe_fold 3/130 (5000); writer 6/19 (44) |
| genre, one-vs-rest (3 questions) | single prompt (answer starts with Yes/No); see line 1 | single prompt (answer starts with Yes/No); see line 1 | single prompt (answer starts with Yes/No); see line 1 | single prompt (answer starts with Yes/No); see line 1 | single prompt (answer starts with Yes/No); see line 1 | single prompt (answer starts with Yes/No); see line 1 | single prompt (answer starts with Yes/No); see line 1 | single prompt (answer starts with Yes/No); see line 1 | single prompt (answer starts with Yes/No); see line 1 | single prompt (answer starts with Yes/No); see line 1 |
| framing, short cue | single prompt (short-cue prompt); see line 1 | single prompt (short-cue prompt); see line 1 | single prompt (short-cue prompt); see line 1 | single prompt (short-cue prompt); see line 1 | single prompt (short-cue prompt); see line 1 | single prompt (short-cue prompt); see line 1 | single prompt (short-cue prompt); see line 1 | single prompt (short-cue prompt); see line 1 | single prompt (short-cue prompt); see line 1 | single prompt (short-cue prompt); see line 1 |
| framing, 14-way | 1.00 | 0.909 (100) / 0.717 | 7 of 7 (100; τ 0.0603) (a) | n/a (multi-label) | n/a | 69.3% (8.2%); 6 of 6 [mean over 6 languages] | attrib 6/6, probe_fold 6/6 of 6 (ind / cum) | +0.820 [+0.747, +0.893] / +1.505 [+1.396, +1.607] | 0.21 / 0.36 | rank < 10 / n (median rank): attrib 6/34 (270.5); probe_fold 7/110 (1300.5); writer 9/19 (10) |
| framing, one-vs-rest (14 questions) | single prompt (answer starts with Yes/No); see line 1 | single prompt (answer starts with Yes/No); see line 1 | single prompt (answer starts with Yes/No); see line 1 | single prompt (answer starts with Yes/No); see line 1 | single prompt (answer starts with Yes/No); see line 1 | single prompt (answer starts with Yes/No); see line 1 | single prompt (answer starts with Yes/No); see line 1 | single prompt (answer starts with Yes/No); see line 1 | single prompt (answer starts with Yes/No); see line 1 | single prompt (answer starts with Yes/No); see line 1 |
| persuasion, document, 23 | 0.98 (statement) / 0.97 (question) | 0.721 (100) / 0.582 | 2 of 7 (100; tok 96.8; τ 0.0183) | n/a | n/a | n/a (no donor) | n/a | n/a | n/a | n/a |
| persuasion, document, 6 parents | as above | 0.809 (100) / 0.632 | 0 of 7 (70.55; tok 97.6; τ 0.0065) | n/a | n/a | n/a (no donor) | attrib 3/3, probe_fold 1/1 of 6 (ind / cum) | cumulative -0.016 [-0.050, +0.014] / +0.077 [+0.006, +0.155]; independent -0.014 [-0.047, +0.016] / +0.051 [-0.021, +0.128] | not computed | rank < 10 / n (median rank): attrib 6/26 (1259); probe_fold 6/144 (5000); writer 10/16 (3) (unspaced readout first token); casing-complete groups (as line 1): attrib 7/26 (219.5); probe_fold 10/144 (1537); writer 12/16 (1.5) |
| persuasion, span, per parent | 1.00 | 0.961 (100) / 0.674 | 6 of 7 (100; τ 0.0192) | n/a (answer is a set) | unspaced 0.374 vs 0.044, fail | unspaced 19.0% (8.6%); 6 of 6; P2 fails (3 of 6) | unspaced attrib 1/1, probe_fold 1/2 of 6 (ind / cum) | +0.037 [-0.014, +0.085] / +0.183 [+0.096, +0.274] | 0.07 / 0.33 | rank < 10 / n (median rank): attrib 8/28 (731.5); probe_fold 6/53 (3021); writer 10/13 (2) (unspaced readout first token); casing-complete groups (as line 1): attrib 9/28 (219.5); probe_fold 8/53 (1053); writer 11/13 (1) |
| persuasion, span, per technique | as above | 0.932 (100) / 0.705 | 7 of 7 (100; τ 0.0308) | n/a | (as above) | (as above) | (as above) | (as above) | (as above) | (as above) |
| persuasion, span, one-vs-rest (23 questions) | single prompt (answer starts with Yes/No); see line 1 | single prompt (answer starts with Yes/No); see line 1 | single prompt (answer starts with Yes/No); see line 1 | single prompt (answer starts with Yes/No); see line 1 | single prompt (answer starts with Yes/No); see line 1 | single prompt (answer starts with Yes/No); see line 1 | single prompt (answer starts with Yes/No); see line 1 | single prompt (answer starts with Yes/No); see line 1 | single prompt (answer starts with Yes/No); see line 1 | single prompt (answer starts with Yes/No); see line 1 |
| persuasion, span, presence (DeepSeek pool) | single prompt (answer starts with Yes/No); see line 1 | single prompt (answer starts with Yes/No); see line 1 | single prompt (answer starts with Yes/No); see line 1 | single prompt (answer starts with Yes/No); see line 1 | single prompt (answer starts with Yes/No); see line 1 | single prompt (answer starts with Yes/No); see line 1 | single prompt (answer starts with Yes/No); see line 1 | single prompt (answer starts with Yes/No); see line 1 | single prompt (answer starts with Yes/No); see line 1 | single prompt (answer starts with Yes/No); see line 1 |

Pooled swap (Select; as the paper's ladder table prints: into donor (control); effect [interval]). Pooled excess is in the Reason columns above:

| row | pooled swap |
|---|---|
| topic | 86.1 (25.1); +25.03 [+24.56, +25.50], interval > 1 |
| genre | 15.8 (12.1); +3.20 [+3.01, +3.38], interval > 1 |
| framing | 71.6 (8.0); +14.07 [+13.81, +14.32], interval > 1 |
| document parents | n/a (no donor) |
| span, unspaced | 19.0 (8.6); +1.96 [+1.88, +2.04], interval > 1 |

## Table 3. Qwen3.5-4B, line 1: the paper's prompt and one-character rule

| row | cov | Perceive | Deliver | Decide: bacc | Decide: TV | Select: swap | Reason: excess per language | Reason: pooled excess | Reason: completeness | Reason: lens |
|---|---|---|---|---|---|---|---|---|---|---|
| language, asked | n/a (mass 0.989, top token a candidate 1.000) | 1.000 (100) / 1.000 | 0 of 1 pooled (97.05; tok 100; τ 0.0715) | 0.994 -> 0.997 | 0.004 vs 0.037, pass | 99.8% (12.1%), pooled; specific +15.49 [+15.32, +15.65]; registered 'same-language control <= 5%' **fails** (12.1%) [G-reg] | attrib 1/1 of 1 (+3.47 / +3.46); probe_fold 1/1 of 1 (+0.39 / +0.39) (ind / cum) [G-scale: k = 12] | +0.394 [+0.334, +0.453] / +3.459 [+3.400, +3.521] [G-scale] | 0.13 / 0.45 [G-scale] | rank < 10 / n (median rank): attrib 8/12 (2); probe_fold 1/13 (314); writer 9/12 (1.5) (language-name groups of the language-ID readout) |
| language, not asked | n/a | genre prompt 0.999 (100) / 1.000; topic prompt 0.998 (100) / 1.000 | genre prompt 0 of 1 (97.85; tok 100); topic prompt 0 of 1 (58.35; tok 100) | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| topic (Decide: no Other) | 0.99 / 0.99 | 0.994 (100) / 0.947 | 7 of 7 (99.85; τ 0.0693) | 0.944 -> 0.968, +0.024 [+0.010, +0.034]; fitting-gain null 100 (500 draws) | 0.036 vs 0.046, pass; 6 classes 0.169 vs 0.035, fail | 72.5% (19.7%); 6 of 6 [mean over 6 languages] | attrib 6/6, probe_fold 6/6 of 6 (ind / cum) [G-scale: k = 12] | +0.194 [+0.166, +0.225] / +0.814 [+0.751, +0.879] [G-scale] | 0.12 / 0.46 [G-scale] | rank < 10 / n (median rank): attrib 7/24 (90); probe_fold 8/127 (4456); writer 9/16 (5) |
| genre, 3-way | 1.00 / 1.00 | 0.990 (100) / 0.780 | 0 of 7 (93.95; τ 0.0359) | 0.511 -> 0.673, +0.163 [+0.121, +0.191]; fitting-gain null 100 (500 draws) | 0.099 vs 0.030, fail | 32.7% (19.8%); 6 of 6 [mean over 6 languages] | attrib 3/5, probe_fold 0/0 of 6 (ind / cum); attrib < 0: en -0.31 [-0.49, -0.12], en -0.24 [-0.42, -0.07] (ind, cum) [G-scale: k = 12] | -0.016 [-0.036, +0.005] / +0.350 [+0.240, +0.451] [G-scale] | 0.02 / 0.55 [G-scale] | rank < 10 / n (median rank): attrib 7/24 (37); probe_fold 0/172 (5000); writer 6/14 (12) |
| genre, one-vs-rest (3 questions) | n/a (mass 0.975, top token a candidate 0.999) | pooled stability 0.988-0.995, pctile min 100; concept AUC 0.722 (opinion) / 0.785 (reporting) / 0.808 (satire) | pooled 2 of 3 (not: opinion 96.65); 15 of 21 cells | 0.448 -> 0.655, +0.207 [+0.175, +0.250]; fitting-gain null 100 (500 draws) | as yes/no 0.182 vs 0.030, fail | 22.7% (18.7%); 18 of 18 [mean over 18 cells] | attrib 16/16, probe_fold 8/8 of 18 (ind / cum) [G-scale: k = 12] | probe_fold: interval > 0 in 2 of 2; attrib: interval > 0 in 2 of 2 | 0.10 / 0.81 (mean over 18 cells) [G-scale] | rank < 10 / n (median rank): attrib 5/45 (3682); probe_fold 6/373 (5000); writer 7/20 (21) (Yes / No answer tokens) |
| framing, short cue | **0.001 / 0.001** (!) | 0.758 (100) / 0.662 | 3 of 7 (99.15; τ 0.0851) | n/a | n/a | 21.8% (5.0%); 6 of 6 [mean over 6 languages] | attrib 6/6, probe_fold 4/4 of 6 (ind / cum) [G-scale: k = 12] | +0.156 [+0.128, +0.185] / +0.307 [+0.266, +0.349] [G-scale] | 0.45 / 0.81 [G-scale] | rank < 10 / n (median rank): attrib 15/37 (15); probe_fold 6/205 (2640); writer 12/17 (1) (framing label groups) |
| framing, 14-way | **0.003 / 0.009** (!); mass 0.054, top token a candidate 0.003 | 0.816 (100) / 0.728 | line-1 values 7 of 7 (100; τ 0.1434) [cov<0.6]; label-only (listed) 7 of 7 (100; τ 0.1218), see line 2 | n/a (multi-label) | n/a | line-1 values 44.2% (6.2%); 6 of 6 [mean over 6 languages] [cov<0.6]; verdict in line 2 | line-1 values attrib 6/6, probe_fold 5/5 of 6 (ind / cum) [G-scale: k = 12] [cov<0.6]; verdict in line 2 | +0.317 [+0.279, +0.355] / +0.587 [+0.534, +0.641] [G-scale] [cov<0.6] | 0.30 / 0.58 [G-scale] [cov<0.6] | rank < 10 / n (median rank): attrib 13/29 (11); probe_fold 12/150 (1762.5); writer 12/16 (0.5) |
| framing, one-vs-rest (14 questions) | n/a (mass 0.967, top token a candidate 1.000) | pooled stability 0.974-0.997, pctile min 100; concept AUC 0.637-0.864 | pooled 14 of 14; 83 of 98 cells | mean raw 0.710 -> 0.732; gain interval > 0 in 7 of 14, < 0 in 0; fitting-gain null > 99 in 9 of 14 (500 draws; 5 of them <= 99.8) | 3 of 14 questions pass (Crime_and_punishment, External_regulation_and_reputation, Health_and_safety) | 50.1% (44.2%); 84 of 84 [mean over 84 cells] | attrib 83/83, probe_fold 33/33 of 84 (ind / cum) [G-scale: k = 12] | probe_fold: interval > 0 in 2 of 2; attrib: interval > 0 in 2 of 2 | 0.13 (1 cells non-finite) / 1.10 (mean over 84 cells) [G-scale] | rank < 10 / n (median rank): attrib 6/52 (5000); probe_fold 5/448 (5000); writer 6/22 (67.5) (Yes / No answer tokens) |
| persuasion, document, 23 | **0.000 / 0.000** (!); mass 0.000, top token a candidate 0.000 | 0.645 (100) / 0.595 | line-1 values 0 of 7 (98.20; τ 0.0259) [cov<0.6]; verdict in line 2 | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| persuasion, document, 6 parents | as above (!) | 0.703 (100) / 0.648 | line-1 values 0 of 7 (97.10; τ 0.0193) [cov<0.6]; verdict in line 2 | n/a | n/a | n/a | line-1 values attrib 3/2, probe_fold 0/0 of 6 (ind / cum) [cov<0.6]; verdict in line 2 | line-1 values -0.004 [-0.016, +0.009] / +0.045 [+0.015, +0.072] [G-scale] [cov<0.6]; verdict in line 2 | n/a: document-level orders only (no swap) | rank < 10 / n (median rank): attrib 10/47 (296); probe_fold 4/143 (2849); writer 8/22 (77) (technique-name first token) [cov<0.6]; verdict in line 2 |
| persuasion, span, per parent | **0.64 / 0.81** (!); mass 0.517, top token a candidate 0.609 | 0.950 (100) / 0.704 | paper's rule 4 of 7 (99.80; τ 0.0444); draws [500]; fr 99.80 (undecided at 500 draws); de 99.80 (undecided at 500 draws); ru 99.80 (undecided at 500 draws); pooled 99.80 (undecided at 500 draws); note, listed rule 5 of 7 (99.95; τ 0.0550) | n/a (answer is a set) | unspaced 0.289 vs 0.044, fail; spaced 0.613, fail | unspaced 17.8% (8.5%); 6 of 6; P2 holds (4 of 6); spaced 2.0% (0.9%); 6 of 6; P2 holds (6 of 6) | unspaced attrib 1/2, probe_fold 0/0 of 6 (ind / cum); spaced attrib 2/2, probe_fold 0/0 of 6 (ind / cum) [G-scale: k = 12] | unspaced +0.000 [-0.020, +0.021] / +0.085 [+0.041, +0.129]; spaced -0.023 [-0.041, -0.004] / +0.092 [+0.058, +0.123] [G-scale] | unspaced 0.07 / 0.46; spaced 0.10 / 0.41 [G-scale] | rank < 10 / n (median rank): attrib 14/36 (74.5); probe_fold 6/110 (1231); writer 6/12 (18) (technique-name first token; spaced-name span orders) |
| persuasion, span, per technique | as above (!) | 0.881 (100) / 0.735 | paper's rule 6 of 7 (100; τ 0.0753); draws [250, 500]; de 99.40 (undecided at 500 draws); pl 99.80 (undecided at 500 draws); ru 99.80 (undecided at 500 draws); note, listed rule 7 of 7 (100; τ 0.0943) | n/a | (as above) | (as above) | (as above) | (as above) | (as above) | (as above) |
| persuasion, span, one-vs-rest (23 questions) | 1.00 / 1.00 | stability 0.93-1.00, pctile min 100; concept AUC 0.62-0.92, mean over 23 0.737 | pooled 22 of 23; 141 of 157 cells (500 draws, τ_E); interval rule: pass 120, undecided 26, fail 11; Obfuscation-Vagueness-Confusion at 2,000 draws: τ_E 99.00, tok 99.80, not delivered (τ_J 99.15, delivered) | not in ladder | not in ladder | 25.0% (20.5%), pooled; effect +0.401 [+0.399, +0.403] [G-scale] | pending | pending | pending | pending |
| persuasion, span, presence (DeepSeek pool) | 1.00 / 1.00 | 0.942 (100) / 0.567 | DeepSeek pool: delivered in 1 of 7 cells (de, en, fr, it, pl, pooled, ru); pooled 99.45; random pool: delivered in 0 of 7 cells (de, en, fr, it, pl, pooled, ru); pooled 99.20 | 0.544 -> 0.543, -0.001 [-0.003, +0.002] | n/a by design | 20.2% (17.1%), pooled; effect +0.12 [+0.12, +0.12] [G-scale] | attrib 2/2, probe_fold 0/0 of 6 (ind / cum); attrib < 0: en -0.02 [-0.04, -0.00], en -0.02 [-0.04, -0.00] (ind, cum) | -0.018 [-0.020, -0.016] / +0.006 [-0.003, +0.015] [G-scale] | 0.16 / -0.27 [G-scale] | rank < 10 / n (median rank): attrib 6/50 (4597); probe_fold 4/260 (5000); writer 7/18 (111.5) (Yes / No answer tokens) |

Pooled swap (Select; as the paper's ladder table prints: into donor (control); effect [interval]). Pooled excess is in the Reason columns above:

| row | pooled swap |
|---|---|
| topic | 73.0 (19.1); +4.54 [+4.44, +4.64], interval > 1 [G-scale] |
| genre | 31.3 (19.7); +1.96 [+1.88, +2.04], interval > 1 [G-scale] |
| framing | 49.2 (6.7); +2.88 [+2.81, +2.95], interval > 1 [G-scale] [cov<0.6] |
| langid | see Table row (LCq) |
| span, unspaced | 17.8 (8.5); +0.73 [+0.70, +0.76], interval excludes 0, below 1 [G-scale] |
| span, spaced | 2.0 (0.9); +0.56 [+0.53, +0.59], interval excludes 0, below 1 [G-scale] |
| yes/no (genre + framing) | specific: interval > 0 in 2 of 2; into_diff: interval > 0 in 2 of 2 |

## Table 4. Qwen3.5-4B, line 2: label-only prompt (`full-chat-lo`), listed one-character rule

| row | cov | Perceive | Deliver | Decide: bacc | Decide: TV | Select: swap | Reason: excess per language | Reason: pooled excess | Reason: completeness | Reason: lens |
|---|---|---|---|---|---|---|---|---|---|---|
| language, asked | single prompt (answer is a language name); see line 1 | single prompt (answer is a language name); see line 1 | single prompt (answer is a language name); see line 1 | single prompt (answer is a language name); see line 1 | single prompt (answer is a language name); see line 1 | single prompt (answer is a language name); see line 1 | single prompt (answer is a language name); see line 1 | single prompt (answer is a language name); see line 1 | single prompt (answer is a language name); see line 1 | single prompt (answer is a language name); see line 1 |
| language, not asked | single prompt (answer is a language name); see line 1 | single prompt (answer is a language name); see line 1 | single prompt (answer is a language name); see line 1 | single prompt (answer is a language name); see line 1 | single prompt (answer is a language name); see line 1 | single prompt (answer is a language name); see line 1 | single prompt (answer is a language name); see line 1 | single prompt (answer is a language name); see line 1 | single prompt (answer is a language name); see line 1 | single prompt (answer is a language name); see line 1 |
| topic (Decide: no Other) | 1.00 | 0.996 (100) / 0.950 | 4 of 7 (99.45; τ 0.0689) (b) | folds (n 1043) 0.967 -> 0.977, +0.010 [+0.001, +0.017]; fitting-gain null 100 (500 draws); dev (n 358, 6 classes) 0.876 [0.836, 0.912] -> 0.881 [0.845, 0.912], per language 0.878 [0.833, 0.917] | 0.031 vs 0.046, pass; 6 classes 0.062 vs 0.035, fail | 81.6% (20.6%); 6 of 6 [mean over 6 languages] | attrib 6/6, probe_fold 6/6 of 6 (ind / cum) [G-scale: k = 12] | +0.206 [+0.176, +0.233] / +1.049 [+0.980, +1.118] [G-scale] | 0.10 / 0.43 [G-scale] | rank < 10 / n (median rank): attrib 8/22 (35); probe_fold 12/120 (4549.5); writer 8/13 (2) |
| genre, 3-way | 1.00 | 0.991 (100) / 0.784 | 0 of 7 (81.60; τ 0.0471) (b) | folds (n 1592) 0.551 -> 0.654, +0.103 [+0.061, +0.134]; fitting-gain null 100 (500 draws); dev (n 358) 0.597 [0.528, 0.663] -> 0.681 [0.619, 0.737], per language 0.703 [0.640, 0.760] | 0.035 vs 0.030, fail | 43.3% (27.2%); 6 of 6 [mean over 6 languages] | attrib 5/5, probe_fold 1/1 of 6 (ind / cum) [G-scale: k = 12] | +0.009 [-0.012, +0.030] / +0.642 [+0.522, +0.759] [G-scale] | 0.03 / 0.69 [G-scale] | rank < 10 / n (median rank): attrib 6/21 (114); probe_fold 1/137 (5000); writer 6/13 (12) |
| genre, one-vs-rest (3 questions) | single prompt (answer starts with Yes/No); see line 1 | single prompt (answer starts with Yes/No); see line 1 | single prompt (answer starts with Yes/No); see line 1 | single prompt (answer starts with Yes/No); see line 1 | single prompt (answer starts with Yes/No); see line 1 | single prompt (answer starts with Yes/No); see line 1 | single prompt (answer starts with Yes/No); see line 1 | single prompt (answer starts with Yes/No); see line 1 | single prompt (answer starts with Yes/No); see line 1 | single prompt (answer starts with Yes/No); see line 1 |
| framing, short cue | single prompt (short-cue prompt); see line 1 | single prompt (short-cue prompt); see line 1 | single prompt (short-cue prompt); see line 1 | single prompt (short-cue prompt); see line 1 | single prompt (short-cue prompt); see line 1 | single prompt (short-cue prompt); see line 1 | single prompt (short-cue prompt); see line 1 | single prompt (short-cue prompt); see line 1 | single prompt (short-cue prompt); see line 1 | single prompt (short-cue prompt); see line 1 |
| framing, 14-way | 1.00 | 0.865 (100) / 0.740 | 7 of 7 (100; τ 0.1218) | n/a (multi-label) | n/a | 58.2% (7.8%); 6 of 6 [mean over 6 languages] | attrib 6/6, probe_fold 6/6 of 6 (ind / cum) [G-scale: k = 12] | +0.269 [+0.233, +0.306] / +0.638 [+0.578, +0.698] [G-scale] | 0.21 / 0.46 [G-scale] | rank < 10 / n (median rank): attrib 14/29 (10); probe_fold 13/126 (790.5); writer 10/12 (0) |
| framing, one-vs-rest (14 questions) | single prompt (answer starts with Yes/No); see line 1 | single prompt (answer starts with Yes/No); see line 1 | single prompt (answer starts with Yes/No); see line 1 | single prompt (answer starts with Yes/No); see line 1 | single prompt (answer starts with Yes/No); see line 1 | single prompt (answer starts with Yes/No); see line 1 | single prompt (answer starts with Yes/No); see line 1 | single prompt (answer starts with Yes/No); see line 1 | single prompt (answer starts with Yes/No); see line 1 | single prompt (answer starts with Yes/No); see line 1 |
| persuasion, document, 23 | 1.00 (statement) / 1.00 (question) | 0.700 (100) / 0.620 | 1 of 7 (98.20; τ 0.0761) | n/a | n/a | n/a (no donor) | n/a | n/a | n/a | n/a |
| persuasion, document, 6 parents | as above | 0.785 (100) / 0.662 | 0 of 7 (91.30; τ 0.0483) | n/a | n/a | n/a (no donor) | attrib 4/4, probe_fold 0/0 of 6 (ind / cum) [G-scale: k = 12] | cumulative +0.006 [-0.004, +0.015] / +0.083 [+0.063, +0.103]; independent +0.005 [-0.004, +0.014] / +0.084 [+0.064, +0.106] [G-scale] | not computed | rank < 10 / n (median rank): attrib 15/42 (31); probe_fold 6/142 (5000); writer 10/15 (3) (unspaced readout first token); casing-complete groups (as line 1): attrib 23/42 (7); probe_fold 11/142 (1305); writer 11/15 (0) |
| persuasion, span, per parent | 1.00 | 0.965 (100) / 0.713 | 4 of 7 (99.40; τ 0.0617); pooled interval rule: undecided | n/a (answer is a set) | unspaced 0.262 vs 0.044, fail; spaced 0.610 vs 0.044, fail | unspaced 20.5% (9.5%); 6 of 6; P2 fails (1 of 6) (batch 1) | unspaced attrib 0/2, probe_fold 0/0 of 6 (ind / cum) [G-scale: k = 12] | +0.002 [-0.019, +0.023] / +0.088 [+0.046, +0.130] [G-scale] | 0.06 / 0.44 [G-scale] | rank < 10 / n (median rank): attrib 14/27 (5); probe_fold 2/60 (4404); writer 9/12 (2.5) (unspaced readout first token); casing-complete groups (as line 1): attrib 20/27 (1); probe_fold 6/60 (515); writer 10/12 (0) |
| persuasion, span, per technique | as above | 0.917 (100) / 0.748 | 3 of 7 (99.85; τ 0.0986); pooled interval rule: pass | n/a | (as above) | (as above) | (as above) | (as above) | (as above) | (as above) |
| persuasion, span, one-vs-rest (23 questions) | single prompt (answer starts with Yes/No); see line 1 | single prompt (answer starts with Yes/No); see line 1 | single prompt (answer starts with Yes/No); see line 1 | single prompt (answer starts with Yes/No); see line 1 | single prompt (answer starts with Yes/No); see line 1 | single prompt (answer starts with Yes/No); see line 1 | single prompt (answer starts with Yes/No); see line 1 | single prompt (answer starts with Yes/No); see line 1 | single prompt (answer starts with Yes/No); see line 1 | single prompt (answer starts with Yes/No); see line 1 |
| persuasion, span, presence (DeepSeek pool) | single prompt (answer starts with Yes/No); see line 1 | single prompt (answer starts with Yes/No); see line 1 | single prompt (answer starts with Yes/No); see line 1 | single prompt (answer starts with Yes/No); see line 1 | single prompt (answer starts with Yes/No); see line 1 | single prompt (answer starts with Yes/No); see line 1 | single prompt (answer starts with Yes/No); see line 1 | single prompt (answer starts with Yes/No); see line 1 | single prompt (answer starts with Yes/No); see line 1 | single prompt (answer starts with Yes/No); see line 1 |

Pooled swap (Select; as the paper's ladder table prints: into donor (control); effect [interval]). Pooled excess is in the Reason columns above:

| row | pooled swap |
|---|---|
| topic | 81.9 (19.6); +6.26 [+6.14, +6.38], interval > 1 [G-scale] |
| genre | 41.4 (27.0); +1.82 [+1.74, +1.90], interval > 1 [G-scale] |
| framing | 61.6 (7.8); +4.02 [+3.93, +4.11], interval > 1 [G-scale] |
| document parents | n/a (no donor) |
| span, unspaced | 20.5 (9.5); +0.78 [+0.74, +0.81], interval excludes 0, below 1 [G-scale] |

## Table 5. AUCs: concept / probe / output (per-class one-vs-rest, within language, pair-weighted)

| row | gemma line 1 | Qwen line 1 | gemma line 2 | Qwen line 2 |
|---|---|---|---|---|
| topic | 0.943 / 0.982 / 0.989 | 0.947 / 0.980 / 0.974 | 0.936 / 0.984 / 0.989 | 0.950 / 0.983 / 0.984 |
| genre, 3-way | 0.766 / 0.815 / 0.757 | 0.780 / 0.828 / 0.782 | 0.765 / 0.818 / 0.767 | 0.784 / 0.808 / 0.781 |
| framing, 14-way | 0.708 / 0.767 / 0.727 | 0.728 / 0.740 / 0.731 | 0.717 / 0.778 / 0.751 | 0.740 / 0.758 / 0.726 |
| language, asked | 1.000 / 1.000 / 1.000 | 1.000 / 1.000 / 1.000 | single prompt; see line 1 | single prompt; see line 1 |
| language, not asked (genre prompt) | 0.792 / 0.998 / 0.890 | 1.000 / 1.000 / 0.974 | single prompt; see line 1 | single prompt; see line 1 |
| framing, short cue | 0.569 / 0.630 / 0.535 | 0.662 / 0.669 / 0.641 | single prompt; see line 1 | single prompt; see line 1 |
| genre, one-vs-rest | 0.764 / 0.818 / 0.781 | 0.772 / 0.824 / 0.769 | single prompt; see line 1 | single prompt; see line 1 |
| framing, one-vs-rest | 0.776 / 0.826 / 0.820 | 0.773 / 0.820 / 0.807 | single prompt; see line 1 | single prompt; see line 1 |
| persuasion, document, parents | 0.640 / 0.753 / 0.575 | 0.648 / 0.752 / 0.527 | 0.632 / 0.760 / 0.567 | 0.662 / 0.758 / 0.520 |
| persuasion, span, parents | 0.668 / 0.790 / 0.642 | 0.704 / 0.752 / 0.629 | 0.674 / 0.795 / 0.718 | 0.713 / 0.778 / 0.702 |
| persuasion, span, one-vs-rest (parents) | 0.707 / 0.746 / 0.647 | 0.737 / 0.737 / 0.680 | single prompt; see line 1 | single prompt; see line 1 |
| presence | 0.584 / 0.730 / 0.561 | 0.567 / 0.689 / 0.563 | single prompt; see line 1 | single prompt; see line 1 |

## Further measurements

### AUC tables, Qwen and line 2

Probe AUC (within language, pair-weighted; mean over folds, pooled in brackets):

| row | Gemma line 1 (paper) | Qwen line 1 | Qwen line 2 | Gemma line 2 |
|---|---|---|---|---|
| topic | 0.982 | 0.980 (0.975) | 0.983 (0.978) | 0.984 (0.981) |
| genre | 0.815 | 0.828 (0.848) | 0.808 (0.838) | 0.818 (0.860) |
| framing | 0.767 | 0.740 (0.723) | 0.758 (0.743) | 0.778 (0.753) |
| persuasion spans (parents) | 0.790 | 0.752 (0.739) | 0.778 (0.770) | 0.795 (0.790) |
| persuasion documents (parents) | 0.753 | 0.752 (0.732) | 0.758 (0.742) | 0.760 (0.744) |

Line-2 output AUC (first-token readout, listed rule), Gemma / Qwen: topic 0.989 / 0.984, genre 0.767 / 0.781, framing
0.751 / 0.726, document parents 0.567 / 0.520. Qwen line 1 only: language ID 1.000, framing short cue 0.669, presence 0.689.
Gemma line 1, rows with no concept AUC in the table: language not asked 0.792, framing short cue 0.569 (the Perceive values). Concept AUC, pooled (Qwen line 1 / Qwen
line 2 / Gemma line 2): topic 0.947 / 0.950 / 0.936; genre 0.780 / 0.784 / 0.765; framing 0.728 / 0.740 / 0.717;
document persuasion 23-way 0.595 / 0.620 / 0.582; span persuasion 0.704 / 0.713 / 0.674; document parents 0.648 /
0.662 / 0.632. Output AUC, Qwen line 1: topic 0.974, genre 0.782, framing 0.731, short cue 0.641, language ID 1.000,
document persuasion 0.527; genre questions 0.772 / 0.769 (concept / output), framing questions 0.773 / 0.807, presence
0.567 / 0.563.

### Qwen, span one-vs-rest (23 questions)

500 permutation draws (2,000 for cells at the bar). Perceive: stability 0.935–0.998, concept AUC
0.616–0.919 (mean 0.737). Deliver pooled 22 of 23 (Gemma 14 of 23), cells 141 of 157 (Gemma 84). Obfuscation at 2,000
draws: τ on the yes/no direction at the 99.00th percentile, not above, so not delivered; plain τ 99.15. Answer AUC
within language: techniques 0.748, parents 0.680; yes answers per span 2.56 (gold 1.02).

### Line 2: Decide

Genre 3-way (dev, n = 358), Gemma / Qwen: raw 0.567 / 0.597, fitted pooled 0.656 / 0.681, per language 0.688 / 0.703;
raw opinion share 0.863 / 0.743 (gold 0.587). Topic 6-way: raw 0.930 / 0.876, fitted 0.945 / 0.881. Folds protocol
(as line 1): Gemma genre 0.488 → 0.652, Qwen genre 0.551 → 0.654, Qwen topic without Other 0.967 → 0.977. Fitting-gain
nulls (500 permutations): genre gain Gemma +0.157 (p99 +0.126), Qwen +0.096 (+0.069); topic at the 100th percentile.
Total variation vs gold: topic without Other 0.026 / 0.031 (bar 0.046) pass; six classes 0.085 / 0.062 (0.035) fail.

### Line 2: Select and Reason

Swap, class-specific effect [95%]: Gemma topic 25.03 [24.56, 25.50], framing 14.07 [13.81, 14.32], genre 3.20 [3.01,
3.38]; Qwen framing 4.02 [3.93, 4.11]; spans Gemma 1.96 [1.88, 2.04], Qwen 0.78 [0.74, 0.81]. Qwen line-2 span test:
effect interval > 0 in 6 of 6 languages; answer moves to the donor's parent < 10 points above control in 5 of 6
(fails); language swap within 2 points of control (passes).

Pooled ablation excess, k = 12, cumulative (probe_fold / attrib):

| row | value |
|---|---|
| Qwen topic | +0.206 [+0.176, +0.233] / +1.049 [+0.980, +1.118] |
| Qwen framing, paper's / listed rule | +0.286 [+0.250, +0.322] / +0.530 [+0.480, +0.581]; +0.269 [+0.233, +0.306] / +0.638 [+0.578, +0.698] |
| Qwen genre | +0.009 [−0.012, +0.030] / +0.642 [+0.522, +0.759] |
| Qwen spans, line 1 spaced names (the submission readout) | probe −0.026 [−0.046, −0.007], probe_fold −0.023 [−0.041, −0.004] / +0.092 [+0.058, +0.123] |
| Qwen spans, line 1 unspaced | +0.000 [−0.020, +0.021] / +0.085 [+0.041, +0.129] |
| Qwen spans, line 2 unspaced | +0.002 [−0.019, +0.023] / +0.088 [+0.046, +0.130] |
| Gemma spans, line 2 unspaced | +0.037 [−0.014, +0.085] / +0.183 [+0.096, +0.274] |
| document persuasion, 6 parents (n 1,394), A100: Qwen | +0.006 [−0.004, +0.015] / +0.083 [+0.063, +0.103] |
| same, Gemma (independent: attrib +0.051 [−0.021, +0.128]) | −0.016 [−0.050, +0.014] / +0.077 [+0.006, +0.155] |
| Qwen yes/no rows: framing; genre | +0.099 [+0.092, +0.107] / +1.121 [+1.089, +1.153]; +0.011 [+0.004, +0.019] / +0.499 [+0.457, +0.539] |
| Qwen language ID | +0.394 [+0.334, +0.453] / +3.459 [+3.400, +3.521] |
| Qwen document persuasion, line 1, 6 parents (cumulative; independent attrib +0.063 [+0.033, +0.092]) | −0.004 [−0.016, +0.009] / +0.045 [+0.015, +0.072] |

Spaced and unspaced names select different Qwen features (Jaccard of the top-12 orders 0.16–0.29). Qwen yes/no swap,
grouped: framing specific 0.689 [0.672, 0.706], genre 0.483 [0.462, 0.506]. Independent ablation (pooled, k = 12; close to
the cumulative values): Qwen yes/no framing attrib +1.124, genre +0.500;
Qwen line-2 documents topic +1.103, framing +0.675, genre +0.527 (genre probe includes zero); Gemma line-2 spans attrib
+0.171 [+0.085, +0.260].

Line-2 logit lens (features whose promoted tokens include a label first token at rank < 10 / features, Qwen / Gemma):
topic attrib 8/22 / 11/29, writer 8/13 / 10/16, probe_fold 12/120 / 8/117; genre attrib 6/21 / 6/32, probe_fold 1/137 /
3/130; framing attrib 14/29 / 6/34; document persuasion attrib 15/42 / 6/26; spans attrib 14/27 / 8/28. As on line 1:
writer and attribution features write label tokens, probe-chosen features mostly do not.

### The choice of k

k has no theoretical value; its range is set by the design. k = 12 sits at the lower end of the measured localisation
range (11–35 features carry 80% of the probe's discriminative mass). Decoys are drawn without replacement from the ~100
latents active at the position, so k = 25 is the deepest budget at which every arm keeps all its documents (the k = 50
run drops documents from k = 15). Verdicts at every k: `ksweep.md`. Gemma topic, framing and language ID never change;
genre's probe (negative at 12, zero at 25) and persuasion (span attribution positive to k = 14, zero from 15) do. With
every k = 25 set available, rows whose verdict differs between k = 12 and 25: Qwen 83 of 642, Gemma 117 of 663. Qwen
presence over k: attribution positive for k ≤ 10, zero at 11–13, negative from 14.

### Qwen: retention and the second SAE

See `sae_quality.md`.

### Deliver from both sides, every row

906 cells; counts per row in `two_sides.md`. Gemma per language (308): both 164, score side only 51, neither 78,
concept side only 15; pooled (54): 35 / 11 / 7 / 1. Pooled verdicts of the paper's ladder that change, Gemma, all in the
span one-vs-rest row: Appeal_to_Popularity and Loaded_Language → both, Appeal_to_Hypocrisy → score side only, Repetition →
concept side only (14 of 23 unchanged). Qwen: framing, short cue → score side only (τ 0.0822 at the 97.05th, η 0.227 at
the 100th); language, not asked → both (τ 0.0152 at the 99.10th, η 0.805). Gemma label-only, listed (7 pooled): both 5,
score side only 1 (genre), neither 1 (6 parents); persuasion, document (23) changes to both. Language identification,
asked: Gemma both (τ 0.0901 at the 100th, η 1.011); Qwen score side only (τ 0.0741 at the 96.95th, η 0.947 at the
100th); not asked: both on both models (Gemma τ 0.0124 at the 100th, η 2.396).

### Depth: the readout share per block (Q_J)

Q_J per block, up to 50,000 null draws; "delivered from" = every later block passes. Qwen topic 15 (all 7 cells); Qwen
framing 17–19; Qwen genre pl 28; Gemma framing pooled and ru 24; Gemma topic 22–23; Gemma genre de, it 41, en 39. Persuasion:
no passing block except Qwen fr under the listed rule (block 31). Blocks at the bar even at 50,000 draws (read as not
passing; none moves a delivered-from block): Gemma genre en 37–38, pooled 24, pl 30, ru 40; Qwen genre de 20. The per-block τ figure (`depth.md`, Q&A Q1) is a different statistic. Qwen's concept AUC peaks at the last
block only for framing (topic 29, genre 21).

### Remaining rows

Gemma line-1 spans, unspaced, pooled: swap 18.6% (8.6%), specific +1.90 [+1.81, +1.99]; excess k = 12 probe_fold −0.013
[−0.066, +0.038], attrib +0.158 [+0.066, +0.250] (independent +0.149). Gemma span one-vs-rest, independent ablation per
language: attrib 80 of 134 cells (cumulative 92), probe_fold 26 / 26; pooled probe_fold −0.018 [−0.019, −0.017]. Gemma
line-2 topic Deliver on all 1,926 documents: pooled τ 0.0428 at the 99.90th, 6 of 7. Qwen language ID, not asked, two
sides: specific τ at the 99.10th (plain τ 97.85), so both sides pass.
Qwen presence: Decide 0.544 → 0.543, swap 20.2% (17.1%), specific +0.12. Coverage audits, Gemma: language asked 1.00,
genre and framing one-vs-rest 1.00, span one-vs-rest 1.00, presence 0.99; Qwen: span one-vs-rest 1.00, presence 1.00, framing short cue 0.001 (answers open with
"Based on …"). Line-1 lens for the remaining rows (label tokens at rank < 10 / features):
yes/no rows almost never write Yes/No (writer median rank 21–270) unlike the label-list rows; language asked attrib 9/18
(Gemma) / 8/12 (Qwen); the per-row values are in Tables 1 and 3.

### Qwen: span Decide and presence Reason

Span Decide (6 parents, dev): balanced accuracy / P@1 raw 0.227 / 0.292, PMI 0.213 /
0.449, contextual calibration 0.238 / 0.452 (marked span; bare 0.223 / 0.453), fitted pooled 0.320 / 0.344; constant
baseline 0.451; per-parent AUC 0.553–0.682. Presence Reason (pooled, k = 12,
39,730 spans): probe −0.023 [−0.025, −0.021], probe_fold −0.018 [−0.020, −0.016], attrib +0.006 [−0.003, +0.015].

### Qwen: the first token under line 1

Share of items whose top first token is a label candidate (Gemma / Qwen, paper's rule): topic 0.991 / 0.993, genre
1.000 / 1.000, framing 0.999 / 0.832, document persuasion 0.957 / 0.932 (statement) and 0.979 / 0.810 (question), spans
0.927 / 0.842. Under the listed rule Qwen is 0.995–1.000 everywhere; the listed rule adds no shared tokens between
classes. Qwen's document-persuasion output under line 1 (full label sequence): mean AUC parents 0.530, techniques 0.557;
exact match near zero.
