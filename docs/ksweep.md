# Verdicts over k

Cumulative (cum) and independent (ind) ablation excess over matched decoys, one k = 25 run per set, read at every k = 1..25: `+` interval above zero, `-` below, `0` includes zero. Pooled rows; the per-language count of rows whose verdict differs between k = 12 and 25 is given under each model.

## Feature orders over k

Completeness (k = 1–50) and cumulative ablation excess over matched decoys (k = 1–25) for the attribution, writers
(the class spread of the label logit the normed decoder row writes; formula in `qa.md`, Q6) and probe orders, mean
over languages; Gemma solid, Qwen dashed; the frequency-matched random order as the grey floor; dotted verticals at
k = 12 and 25.

![Feature orders over k](figs/fig_k_orders.png)

| model | task | order | completeness k = 12 / 25 / 50 | excess k = 12 / 25 |
|---|---|---|---|---|
| Gemma-4-E4B-it | language ID | attribution | 0.51 / 0.61 / 0.70 | +7.08 / +9.39 |
| Gemma-4-E4B-it | language ID | writers | 0.46 / 0.65 / 0.69 | +5.53 / +9.21 |
| Gemma-4-E4B-it | language ID | probe | 0.31 / 0.50 / 0.69 | +4.64 / +6.88 |
| Gemma-4-E4B-it | topic | attribution | 0.34 / 0.46 / 0.54 | +4.04 / +4.42 |
| Gemma-4-E4B-it | topic | writers | 0.34 / 0.42 / 0.46 | +2.61 / +2.93 |
| Gemma-4-E4B-it | topic | probe | 0.14 / 0.23 / 0.32 | +1.75 / +2.35 |
| Gemma-4-E4B-it | genre | attribution | 0.30 / 0.40 / 0.43 | +0.84 / +1.06 |
| Gemma-4-E4B-it | genre | writers | 0.25 / 0.33 / 0.38 | +0.43 / +0.62 |
| Gemma-4-E4B-it | genre | probe | 0.01 / 0.05 / 0.11 | -0.04 / -0.04 |
| Gemma-4-E4B-it | framing | attribution | 0.25 / 0.35 / 0.39 | +1.02 / +1.26 |
| Gemma-4-E4B-it | framing | writers | 0.28 / 0.30 / 0.32 | +1.07 / +1.01 |
| Gemma-4-E4B-it | framing | probe | 0.13 / 0.18 / 0.24 | +0.47 / +0.48 |
| Gemma-4-E4B-it | persuasion (spans) | attribution | 0.41 / 0.49 / 0.54 | +0.23 / +0.13 |
| Gemma-4-E4B-it | persuasion (spans) | writers | 0.34 / 0.34 / 0.41 | +0.33 / +0.39 |
| Gemma-4-E4B-it | persuasion (spans) | probe | 0.09 / 0.16 / 0.25 | +0.13 / +0.24 |
| Qwen3.5-4B | language ID | attribution | 0.45 / 0.69 / 0.77 | +3.59 / +5.58 |
| Qwen3.5-4B | language ID | writers | 0.38 / 0.50 / 0.70 | +3.10 / +3.21 |
| Qwen3.5-4B | language ID | probe | 0.13 / 0.34 / 0.53 | +0.52 / +1.95 |
| Qwen3.5-4B | topic | attribution | 0.46 / 0.66 / 0.80 | +0.99 / +1.46 |
| Qwen3.5-4B | topic | writers | 0.38 / 0.54 / 0.67 | +0.57 / +0.83 |
| Qwen3.5-4B | topic | probe | 0.12 / 0.23 / 0.38 | +0.23 / +0.49 |
| Qwen3.5-4B | genre | attribution | 0.55 / 0.70 / 0.84 | +0.52 / +0.61 |
| Qwen3.5-4B | genre | writers | 0.53 / 0.58 / 0.69 | +0.58 / +0.48 |
| Qwen3.5-4B | genre | probe | 0.02 / 0.06 / 0.13 | -0.02 / -0.03 |
| Qwen3.5-4B | framing | attribution | 0.58 / 0.77 / 0.91 | +0.57 / +0.85 |
| Qwen3.5-4B | framing | writers | 0.31 / 0.64 / 0.79 | +0.21 / +0.53 |
| Qwen3.5-4B | framing | probe | 0.30 / 0.44 / 0.59 | +0.28 / +0.35 |
| Qwen3.5-4B | persuasion (spans) | attribution | 0.41 / 0.58 / 0.71 | +0.10 / +0.18 |
| Qwen3.5-4B | persuasion (spans) | writers | 0.23 / 0.38 / 0.56 | +0.16 / +0.18 |
| Qwen3.5-4B | persuasion (spans) | probe | 0.10 / 0.14 / 0.23 | -0.03 / -0.03 |

## Gemma

Per language: 97 of 582 rows differ between k = 12 and k = 25.

| set | row / order | k = 12 | k = 25 | settled from | k = 1 … 25 |
|---|---|---|---|---|---|
| docs (cum) | framing/attrib | + | + | 1 | `+++++++++++++++++++++++++` |
| docs (cum) | framing/probe | + | + | 1 | `+++++++++++++++++++++++++` |
| docs (cum) | framing/probe_fold | + | + | 1 | `+++++++++++++++++++++++++` |
| docs (cum) | genre/attrib | + | + | 1 | `+++++++++++++++++++++++++` |
| docs (cum) | genre/probe | - | 0 | 15 | `000--0--------00000000000` |
| docs (cum) | genre/probe_fold | - | 0 | 21 | `000000---00-0-------00000` |
| docs (cum) | langid/attrib | + | + | 1 | `+++++++++++++++++++++++++` |
| docs (cum) | langid/probe | + | + | 1 | `+++++++++++++++++++++++++` |
| docs (cum) | langid/probe_fold | + | + | 1 | `+++++++++++++++++++++++++` |
| docs (cum) | persuasion/attrib | + | 0 | 15 | `++++++++++++++00000000000` |
| docs (cum) | persuasion/probe | + | + | 10 | `000000+00++++++++++++++++` |
| docs (cum) | persuasion/probe_fold | + | + | 14 | `00000000000+0++++++++++++` |
| docs (cum) | topic/attrib | + | + | 1 | `+++++++++++++++++++++++++` |
| docs (cum) | topic/probe | + | + | 1 | `+++++++++++++++++++++++++` |
| docs (cum) | topic/probe_fold | + | + | 1 | `+++++++++++++++++++++++++` |
| docs (ind) | framing/attrib | + | + | 1 | `+++++++++++++++++++++++++` |
| docs (ind) | framing/probe | + | + | 1 | `+++++++++++++++++++++++++` |
| docs (ind) | framing/probe_fold | + | + | 1 | `+++++++++++++++++++++++++` |
| docs (ind) | genre/attrib | + | + | 1 | `+++++++++++++++++++++++++` |
| docs (ind) | genre/probe | - | 0 | 14 | `000--0-------000000000000` |
| docs (ind) | genre/probe_fold | - | 0 | 21 | `000000---00-0-------00000` |
| docs (ind) | langid/attrib | + | + | 1 | `+++++++++++++++++++++++++` |
| docs (ind) | langid/probe | + | + | 1 | `+++++++++++++++++++++++++` |
| docs (ind) | langid/probe_fold | + | + | 1 | `+++++++++++++++++++++++++` |
| docs (ind) | persuasion/attrib | + | 0 | 15 | `++++++++++0+0+00000000000` |
| docs (ind) | persuasion/probe | + | + | 10 | `000000000++++++++++++++++` |
| docs (ind) | persuasion/probe_fold | 0 | + | 16 | `000000000000000++++++++++` |
| docs (ind) | topic/attrib | + | + | 1 | `+++++++++++++++++++++++++` |
| docs (ind) | topic/probe | + | + | 1 | `+++++++++++++++++++++++++` |
| docs (ind) | topic/probe_fold | + | + | 1 | `+++++++++++++++++++++++++` |
| l2_docs (cum) | framing/attrib | + | + | 1 | `+++++++++++++++++++++++++` |
| l2_docs (cum) | framing/probe | + | + | 1 | `+++++++++++++++++++++++++` |
| l2_docs (cum) | framing/probe_fold | + | + | 1 | `+++++++++++++++++++++++++` |
| l2_docs (cum) | genre/attrib | + | + | 1 | `+++++++++++++++++++++++++` |
| l2_docs (cum) | genre/probe | + | + | 1 | `+++++++++++++++++++++++++` |
| l2_docs (cum) | genre/probe_fold | + | + | 1 | `+++++++++++++++++++++++++` |
| l2_docs (cum) | topic/attrib | + | + | 1 | `+++++++++++++++++++++++++` |
| l2_docs (cum) | topic/probe | + | + | 1 | `+++++++++++++++++++++++++` |
| l2_docs (cum) | topic/probe_fold | + | + | 1 | `+++++++++++++++++++++++++` |
| l2_docs (ind) | framing/attrib | + | + | 1 | `+++++++++++++++++++++++++` |
| l2_docs (ind) | framing/probe | + | + | 1 | `+++++++++++++++++++++++++` |
| l2_docs (ind) | framing/probe_fold | + | + | 1 | `+++++++++++++++++++++++++` |
| l2_docs (ind) | genre/attrib | + | + | 1 | `+++++++++++++++++++++++++` |
| l2_docs (ind) | genre/probe | + | + | 1 | `+++++++++++++++++++++++++` |
| l2_docs (ind) | genre/probe_fold | + | + | 1 | `+++++++++++++++++++++++++` |
| l2_docs (ind) | topic/attrib | + | + | 1 | `+++++++++++++++++++++++++` |
| l2_docs (ind) | topic/probe | + | + | 1 | `+++++++++++++++++++++++++` |
| l2_docs (ind) | topic/probe_fold | + | + | 1 | `+++++++++++++++++++++++++` |
| l2_persdoc (cum) | persuasion_doc/attrib | + | + | 11 | `-000000000+++++++++++++++` |
| l2_persdoc (cum) | persuasion_doc/probe | 0 | 0 | 1 | `0000000000000000000000000` |
| l2_persdoc (cum) | persuasion_doc/probe_fold | 0 | - | 24 | `00000000000000---00---0--` |
| l2_persdoc (ind) | persuasion_doc/attrib | 0 | + | 14 | `-000000000000++++++++++++` |
| l2_persdoc (ind) | persuasion_doc/probe | 0 | 0 | 1 | `0000000000000000000000000` |
| l2_persdoc (ind) | persuasion_doc/probe_fold | 0 | - | 24 | `000000000000000--00---0--` |
| l2_span (cum) | persuasion/attrib | + | + | 1 | `+++++++++++++++++++++++++` |
| l2_span (cum) | persuasion/probe | + | + | 12 | `000000000+0++++++++++++++` |
| l2_span (cum) | persuasion/probe_fold | 0 | 0 | 1 | `0000000000000000000000000` |
| l2_span (ind) | persuasion/attrib | + | + | 1 | `+++++++++++++++++++++++++` |
| l2_span (ind) | persuasion/probe | + | + | 10 | `000000000++++++++++++++++` |
| l2_span (ind) | persuasion/probe_fold | 0 | 0 | 1 | `0000000000000000000000000` |
| names (cum) | framing_names/attrib | + | 0 | 25 | `0+++++++++++++++++++++++0` |
| names (cum) | framing_names/probe | + | + | 23 | `+++++++++++++++++00000+++` |
| names (cum) | framing_names/probe_fold | + | + | 1 | `+++++++++++++++++++++++++` |
| names (ind) | framing_names/attrib | + | 0 | 25 | `0+++++++++++++++++++++++0` |
| names (ind) | framing_names/probe | + | + | 23 | `+++++++++++++++++00000+++` |
| names (ind) | framing_names/probe_fold | + | + | 1 | `+++++++++++++++++++++++++` |
| persdoc (cum) | persuasion_doc/attrib | 0 | 0 | 1 | `0000000000000000000000000` |
| persdoc (cum) | persuasion_doc/probe | 0 | + | 20 | `0++++++++++0000+++0++++++` |
| persdoc (cum) | persuasion_doc/probe_fold | + | + | 24 | `000++++++++++++00000++0++` |
| persdoc (ind) | persuasion_doc/attrib | 0 | + | 24 | `00000000000000000000000++` |
| persdoc (ind) | persuasion_doc/probe | 0 | + | 20 | `0++++++++++0000+++0++++++` |
| persdoc (ind) | persuasion_doc/probe_fold | + | + | 25 | `000++++++++++++00000+000+` |
| persuasion_yn (cum) | persuasion_yn/attrib | + | None | 3 | `--++++++++++` |
| persuasion_yn (cum) | persuasion_yn/probe | - | None | 1 | `------------` |
| persuasion_yn (cum) | persuasion_yn/probe_fold | - | None | 1 | `------------` |
| persuasion_yn (cum) | persuasion_yn/attrib | + | + | 3 | `--+++++++++++++++++++++++` |
| persuasion_yn (cum) | persuasion_yn/probe | - | + | 25 | `-----------------------0+` |
| persuasion_yn (cum) | persuasion_yn/probe_fold | - | + | 19 | `----------------00+++++++` |
| presence (cum) | presence/attrib | + | + | 1 | `+++++++++++++++++++++++++` |
| presence (cum) | presence/probe | + | + | 10 | `+-----++0++++++++++++++++` |
| presence (cum) | presence/probe_fold | + | + | 3 | `0-+++++++++++++++++++++++` |
| presence (ind) | presence/attrib | + | + | 1 | `+++++++++++++++++++++++++` |
| presence (ind) | presence/probe | + | + | 10 | `+-----++0++++++++++++++++` |
| presence (ind) | presence/probe_fold | + | + | 3 | `0-+++++++++++++++++++++++` |
| spanv2 (cum) | persuasion/attrib | + | 0 | 15 | `++++++++++++++00000000000` |
| spanv2 (cum) | persuasion/probe | + | + | 10 | `000000000++++++++++++++++` |
| spanv2 (cum) | persuasion/probe_fold | + | + | 12 | `00000000000++++++++++++++` |
| spanv2 (ind) | persuasion/attrib | + | 0 | 15 | `++++++++++0+++00000000000` |
| spanv2 (ind) | persuasion/probe | + | + | 10 | `000000000++++++++++++++++` |
| spanv2 (ind) | persuasion/probe_fold | 0 | + | 15 | `00000000000000+++++++++++` |
| yn (cum) | framing_yn/attrib | + | + | 1 | `+++++++++++++++++++++++++` |
| yn (cum) | framing_yn/probe | + | + | 4 | `--0++++++++++++++++++++++` |
| yn (cum) | framing_yn/probe_fold | + | + | 4 | `--0++++++++++++++++++++++` |
| yn (cum) | genre_yn/attrib | + | + | 1 | `+++++++++++++++++++++++++` |
| yn (cum) | genre_yn/probe | 0 | 0 | 21 | `----0-00000000---00-00000` |
| yn (cum) | genre_yn/probe_fold | - | - | 21 | `000-0--------0---0-0-----` |
| yn (ind) | framing_yn/attrib | + | + | 1 | `+++++++++++++++++++++++++` |
| yn (ind) | framing_yn/probe | + | + | 4 | `--0++++++++++++++++++++++` |
| yn (ind) | framing_yn/probe_fold | + | + | 4 | `--0++++++++++++++++++++++` |
| yn (ind) | genre_yn/attrib | + | + | 1 | `+++++++++++++++++++++++++` |
| yn (ind) | genre_yn/probe | 0 | 0 | 21 | `----0-00000000------00000` |
| yn (ind) | genre_yn/probe_fold | - | - | 19 | `000-0------------0-------` |

## Qwen

Per language: 73 of 546 rows differ between k = 12 and k = 25.

| set | row / order | k = 12 | k = 25 | settled from | k = 1 … 25 |
|---|---|---|---|---|---|
| docs (cum) | framing/attrib | + | + | 1 | `+++++++++++++++++++++++++` |
| docs (cum) | framing/probe | + | + | 1 | `+++++++++++++++++++++++++` |
| docs (cum) | framing/probe_fold | + | + | 1 | `+++++++++++++++++++++++++` |
| docs (cum) | genre/attrib | + | + | 1 | `+++++++++++++++++++++++++` |
| docs (cum) | genre/probe | 0 | - | 25 | `+00000000000000000000000-` |
| docs (cum) | genre/probe_fold | 0 | 0 | 4 | `00+0000000000000000000000` |
| docs (cum) | topic/attrib | + | + | 1 | `+++++++++++++++++++++++++` |
| docs (cum) | topic/probe | + | + | 1 | `+++++++++++++++++++++++++` |
| docs (cum) | topic/probe_fold | + | + | 1 | `+++++++++++++++++++++++++` |
| docs (ind) | framing/attrib | + | + | 1 | `+++++++++++++++++++++++++` |
| docs (ind) | framing/probe | + | + | 1 | `+++++++++++++++++++++++++` |
| docs (ind) | framing/probe_fold | + | + | 1 | `+++++++++++++++++++++++++` |
| docs (ind) | genre/attrib | + | + | 1 | `+++++++++++++++++++++++++` |
| docs (ind) | genre/probe | 0 | 0 | 2 | `+000000000000000000000000` |
| docs (ind) | genre/probe_fold | 0 | 0 | 4 | `00+0000000000000000000000` |
| docs (ind) | topic/attrib | + | + | 1 | `+++++++++++++++++++++++++` |
| docs (ind) | topic/probe | + | + | 1 | `+++++++++++++++++++++++++` |
| docs (ind) | topic/probe_fold | + | + | 1 | `+++++++++++++++++++++++++` |
| l2_docs (cum) | framing/attrib | + | + | 1 | `+++++++++++++++++++++++++` |
| l2_docs (cum) | framing/probe | + | + | 1 | `+++++++++++++++++++++++++` |
| l2_docs (cum) | framing/probe_fold | + | + | 1 | `+++++++++++++++++++++++++` |
| l2_docs (cum) | genre/attrib | + | + | 1 | `+++++++++++++++++++++++++` |
| l2_docs (cum) | genre/probe | 0 | - | 23 | `++000+0++0000000000000---` |
| l2_docs (cum) | genre/probe_fold | 0 | 0 | 1 | `0000000000000000000000000` |
| l2_docs (cum) | topic/attrib | + | + | 1 | `+++++++++++++++++++++++++` |
| l2_docs (cum) | topic/probe | + | + | 2 | `0++++++++++++++++++++++++` |
| l2_docs (cum) | topic/probe_fold | + | + | 1 | `+++++++++++++++++++++++++` |
| l2_docs (ind) | framing/attrib | + | + | 1 | `+++++++++++++++++++++++++` |
| l2_docs (ind) | framing/probe | + | + | 1 | `+++++++++++++++++++++++++` |
| l2_docs (ind) | framing/probe_fold | + | + | 1 | `+++++++++++++++++++++++++` |
| l2_docs (ind) | genre/attrib | + | + | 1 | `+++++++++++++++++++++++++` |
| l2_docs (ind) | genre/probe | 0 | - | 25 | `++000++++000000000000000-` |
| l2_docs (ind) | genre/probe_fold | 0 | 0 | 1 | `0000000000000000000000000` |
| l2_docs (ind) | topic/attrib | + | + | 1 | `+++++++++++++++++++++++++` |
| l2_docs (ind) | topic/probe | + | + | 2 | `0++++++++++++++++++++++++` |
| l2_docs (ind) | topic/probe_fold | + | + | 1 | `+++++++++++++++++++++++++` |
| l2_persdoc (cum) | persuasion_doc/attrib | + | + | 1 | `+++++++++++++++++++++++++` |
| l2_persdoc (cum) | persuasion_doc/probe | + | + | 12 | `00000000000++++++++++++++` |
| l2_persdoc (cum) | persuasion_doc/probe_fold | 0 | 0 | 21 | `0000000000000+++0+++00000` |
| l2_persdoc (ind) | persuasion_doc/attrib | + | + | 1 | `+++++++++++++++++++++++++` |
| l2_persdoc (ind) | persuasion_doc/probe | 0 | + | 13 | `000000000000+++++++++++++` |
| l2_persdoc (ind) | persuasion_doc/probe_fold | 0 | 0 | 22 | `0000000000000+000++++0000` |
| l2_span (cum) | persuasion/attrib | + | + | 2 | `0++++++++++++++++++++++++` |
| l2_span (cum) | persuasion/probe | 0 | 0 | 2 | `+000000000000000000000000` |
| l2_span (cum) | persuasion/probe_fold | 0 | 0 | 1 | `0000000000000000000000000` |
| l2_span (ind) | persuasion/attrib | + | 0 | 14 | `0++++++++++++000000000000` |
| l2_span (ind) | persuasion/probe | 0 | 0 | 2 | `+000000000000000000000000` |
| l2_span (ind) | persuasion/probe_fold | 0 | 0 | 1 | `0000000000000000000000000` |
| langid (cum) | langid/attrib | + | + | 1 | `+++++++++++++++++++++++++` |
| langid (cum) | langid/probe | + | + | 6 | `+-+00++++++++++++++++++++` |
| langid (cum) | langid/probe_fold | + | + | 6 | `+--00++++++++++++++++++++` |
| langid (ind) | langid/attrib | + | + | 1 | `+++++++++++++++++++++++++` |
| langid (ind) | langid/probe | + | + | 6 | `+-+00++++++++++++++++++++` |
| langid (ind) | langid/probe_fold | + | + | 6 | `+--00++++++++++++++++++++` |
| names (cum) | framing_names/attrib | + | + | 1 | `+++++++++++++++++++++++++` |
| names (cum) | framing_names/probe | + | + | 1 | `+++++++++++++++++++++++++` |
| names (cum) | framing_names/probe_fold | + | + | 1 | `+++++++++++++++++++++++++` |
| names (ind) | framing_names/attrib | + | + | 1 | `+++++++++++++++++++++++++` |
| names (ind) | framing_names/probe | + | + | 1 | `+++++++++++++++++++++++++` |
| names (ind) | framing_names/probe_fold | + | + | 1 | `+++++++++++++++++++++++++` |
| persdoc (cum) | persuasion_doc/attrib | + | + | 2 | `0++++++++++++++++++++++++` |
| persdoc (cum) | persuasion_doc/probe | 0 | - | 23 | `0000+00000000000000000---` |
| persdoc (cum) | persuasion_doc/probe_fold | 0 | 0 | 1 | `0000000000000000000000000` |
| persdoc (ind) | persuasion_doc/attrib | + | + | 2 | `0++++++++++++++++++++++++` |
| persdoc (ind) | persuasion_doc/probe | 0 | - | 22 | `000000000000000000000----` |
| persdoc (ind) | persuasion_doc/probe_fold | 0 | 0 | 1 | `0000000000000000000000000` |
| presence (cum) | presence/attrib | 0 | - | 14 | `++++++++++000------------` |
| presence (cum) | presence/probe | - | - | 5 | `-+00---------------------` |
| presence (cum) | presence/probe_fold | - | - | 1 | `-------------------------` |
| presence (ind) | presence/attrib | 0 | - | 15 | `+++++++++++000-----------` |
| presence (ind) | presence/probe | - | - | 5 | `-+00---------------------` |
| presence (ind) | presence/probe_fold | - | - | 1 | `-------------------------` |
| span_spaced (cum) | persuasion/attrib | + | + | 1 | `+++++++++++++++++++++++++` |
| span_spaced (cum) | persuasion/probe | - | - | 19 | `0-----------000000-------` |
| span_spaced (cum) | persuasion/probe_fold | - | - | 2 | `0------------------------` |
| span_spaced (ind) | persuasion/attrib | + | + | 1 | `+++++++++++++++++++++++++` |
| span_spaced (ind) | persuasion/probe | - | - | 17 | `0------------0-0---------` |
| span_spaced (ind) | persuasion/probe_fold | - | - | 2 | `0------------------------` |
| span_unspaced (cum) | persuasion/attrib | + | + | 1 | `+++++++++++++++++++++++++` |
| span_unspaced (cum) | persuasion/probe | 0 | 0 | 1 | `0000000000000000000000000` |
| span_unspaced (cum) | persuasion/probe_fold | 0 | 0 | 1 | `0000000000000000000000000` |
| span_unspaced (ind) | persuasion/attrib | + | 0 | 19 | `++++++++++++++++++0000000` |
| span_unspaced (ind) | persuasion/probe | 0 | 0 | 1 | `0000000000000000000000000` |
| span_unspaced (ind) | persuasion/probe_fold | 0 | 0 | 1 | `0000000000000000000000000` |
| yn (cum) | framing_yn/attrib | + | + | 1 | `+++++++++++++++++++++++++` |
| yn (cum) | framing_yn/probe | + | + | 1 | `+++++++++++++++++++++++++` |
| yn (cum) | framing_yn/probe_fold | + | + | 1 | `+++++++++++++++++++++++++` |
| yn (cum) | genre_yn/attrib | + | + | 1 | `+++++++++++++++++++++++++` |
| yn (cum) | genre_yn/probe | + | + | 7 | `0++++0+++++++++++++++++++` |
| yn (cum) | genre_yn/probe_fold | + | + | 23 | `000++0++++++++++000++0+++` |
| yn (ind) | framing_yn/attrib | + | + | 1 | `+++++++++++++++++++++++++` |
| yn (ind) | framing_yn/probe | + | + | 1 | `+++++++++++++++++++++++++` |
| yn (ind) | framing_yn/probe_fold | + | + | 1 | `+++++++++++++++++++++++++` |
| yn (ind) | genre_yn/attrib | + | + | 1 | `+++++++++++++++++++++++++` |
| yn (ind) | genre_yn/probe | + | + | 7 | `0++++0+++++++++++++++++++` |
| yn (ind) | genre_yn/probe_fold | + | + | 20 | `000++0++++++++++000++++++` |

