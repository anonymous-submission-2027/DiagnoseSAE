# Questions and answers


## Q1. In which block is the concept direction formed?

The concept is present well before the last block and, in Gemma, strongest a few blocks before it; Deliver passes only
in the last third, and the concept swap moves the answer only from there. The last block is not where Perceive is
strongest; it is where the readout is defined. Pooled, submission prompt (Gemma 42 blocks, Qwen 32):

| | Gemma genre | Gemma topic | Gemma framing | Qwen genre | Qwen topic | Qwen framing |
|---|---|---|---|---|---|---|
| concept AUC: at peak / at last | 0.80 / 0.77 | 0.97 / 0.95 | 0.74 / 0.71 | 0.80 / 0.78 | 0.95 / 0.95 | 0.73 / 0.73 |
| concept AUC: peak block | 28 | 31 | 33 | 21 | 29 | 31 |
| Deliver passes from block | 41 | 32 | 35 | never | 23 | 23 |
| swap moves the answer from block | 28 | 28 | 28 | 16 | 16 | 16 |

Qwen's genre passes Deliver only at blocks 26–29 and fails again at the last two. Every language: `depth.md`.

![Per-block curves](figs/fig_layers.png)


## Q2. τ is a geometric overlap. Does it show the concept reaches the label scores?

Not on its own. Some overlap next to the output is expected and is accounted for by the nulls. τ tests whether the
concept component overlaps the label readout; η tests whether removing it changes the relative label scores; Deliver
requires both to pass. The **concept-side share** (specific τ: the share of the concept
component inside the readout, other tasks' gold regressed out) and the **score-side effect** η (the mean squared change of the label scores when the component is removed,
relative to their total variation; rescored through the exact readout), each against the
99th percentile of its nulls (η: labels permuted and random directions of the same rank). Delivered = both.

![Two sides](figs/fig_two_sides.png)

- Document cells (105, both models and prompts): both 56, score side only 32, neither 17, concept side only 0; 5
  per-language verdicts change against the paper's τ-only rule, no pooled one.
- Qwen genre is the row τ misses: concept side 0 of 7, score side 7 of 7 (η 0.63–0.91 against bars 0.35–0.60).
- Three pooled cells where the sides disagree: Gemma's span persuasion one-vs-rest passes on the concept side only (τ at
  the 100th, η 0.53 at the 96th); Qwen's genre on the score side only (τ 94th, η 0.73 at the 100th); Gemma's framing
  with a short cue on neither (τ 66th, η 0.17 at the 97th).
- All other rows (743 cells): both 465, score side only 120, concept side only 23, neither 135. Concept side only
  occurs in one-question rows only (e.g. Repetition on Gemma); Qwen's language identification is the mirror case.
  Every row: `two_sides.md`.
- Flipped decisions are reported as a description, not a verdict: they depend on the class margins (random directions
  flip 6% of genre and about half of framing decisions), and across cells their ratio to the null median tracks how far
  the answers already are from gold (ρ = −0.72 documents, −0.73 spans).

## Q3. Could Perceive pick up length, formatting or another label instead of the concept?

Tested with stricter nulls: labels shuffled within language × one attribute (another task's gold, length quintile, each
formatting feature, all formatting, all attributes). The concept AUC holds in every genre, topic and framing cell of
both models; flips occur only in document persuasion (Gemma pl, ru; Qwen de, pl). Length and formatting explain none
of it. The null's median rises (Gemma genre pooled, concept AUC: 0.50 under the language-only null, 0.64 under all
attributes) and the observed value stays above its 99th. What changes is one Deliver cell: Gemma topic τ with framing
held fixed drops from the 99.70th to the 73.15th percentile (English survives at 98.25, where the two labels co-occur
least); Qwen's topic mostly survives (pooled 99.85 → 87.1 with framing held fixed and 99.40 under all attributes; en 100 and 99.9);
Gemma genre weakens (pooled 99.45 → 98.25 under framing, 82.45 under all attributes). Hence Deliver's concept side is the residualised τ (Q2). Weak
Perceive cells (AUC < 0.60 or interval containing 0.55): Gemma 67 of 444, Qwen 5 of 94, mostly in the short-prompt,
label-only, presence and span one-question arms. Camera-ready: Perceive = concept AUC against the stratified null, with
stability as precondition.

## Q4. Could generated negative persuasion spans explain the presence result?

No. Replacing a share p of the presence negatives with gold spans relabelled as negatives leaves τ and the verdict
unchanged; only the AUCs fall.

![Mixing test](figs/fig_mixing.png)

| p | random: τ | concept / answer AUC | DeepSeek: τ | concept / answer AUC |
|---|---|---|---|---|
| 0 | 0.0050 | 0.775 / 0.788 | 0.0047 | 0.583 / 0.588 |
| 0.5 | 0.0052 | 0.635 / 0.644 | 0.0048 | 0.542 / 0.545 |

τ's permutation percentile stays at 50–88 (bar 99; the token percentile 98–100); stability ≥ 0.987. The random pool with
half its negatives replaced (0.635) stays above the DeepSeek pool untouched (0.583): that pool is harder because its
spans resemble persuasion. Per language (500 permutations, 20 draws, p = 0 and 0.5) no language or draw clears the
bar. Limits: whole gold spans as the noise model; one cell.

## Q5. How good is the SAE, and does it explain any failure?

The SAE enters only at Select; no verdict of the first three rungs depends on it. There it names what carries a
delivered concept: the probe's genre features are formatting symbols that do not reach the answer, the attribution
features write label tokens. A direction in the residual stream has no activating tokens to read; an SAE feature has.

Quality: the fraction of variance the SAE does not reconstruct is 0.17 on held-out text of its training stream and 0.53
at the read position. The second number is a real limitation; the template dominates the last prompt token and the
variation between documents is small. Its consequence for Select is measured: 65–88% of the concept component's energy
survives the reconstruction, probes on the features retain 74–100% of the residual probe's above-chance AUC, and 31–64%
of the concept swap's effect travels through the reconstruction. Select's findings are statements about that part.
Numbers: `sae_quality.md`.

## Q6. Attribution finds label writers. Is that not expected at the last block?

Partly. At the last block the gradient of a label logit is the label token's unembedding direction, so attribution
favours features whose decoder directions have a large dot product with the label unembeddings; that dot product is one
of our orders ("writers"): with $\bar{e}_y$ the mean unembedding row of label $y$'s tokens, $w$ the final norm's weight
and $\rho$ the root mean square of the training activations, feature $f$ scores the label logit its normed decoder row
would write, and the order ranks the spread of that logit across labels,

$$\ell_{f,y} = \bar{e}_y \cdot \frac{w \odot W_{\mathrm{dec}}[f]}{\rho}, \qquad
\mathrm{writer}(f) = \max_y \ell_{f,y} - \min_y \ell_{f,y},$$

over the features active on at least 1% of the training items; it reads the decoder and the unembedding only, no
activations beyond the scale. Attribution adds the activation and recovers more of the effect (median over cells, k = 12):

| order | completeness | ablation excess |
|---|---|---|
| attribution (gradient × activation) | 0.36 | +0.84 |
| writers (decoder · label unembedding) | 0.25 | +0.64 |
| probe | 0.03 | −0.01 |

About half of the attribution set are not label writers (suffix, punctuation and special-token features), and the
probe's features, which decode genre, have no effect when ablated.

![Feature orders over k](figs/fig_k_orders.png)

Completeness (k = 1–50) and cumulative ablation excess over matched decoys (k = 1–25) for the three orders, mean over
languages; Gemma solid, Qwen dashed; dotted verticals at k = 12 and 25. Writers sit between attribution and the probe
on completeness in every cell. On the excess they match attribution on Gemma's language ID and framing and on Qwen's
genre, stay below it on topic, Gemma's genre and Qwen's framing, and exceed it on Gemma's spans, where attribution's
excess peaks at k ≈ 3 and falls after. Numbers at k = 12, 25 and 50: `ksweep.md`.

## Q7. Why k = 12?

k has no theoretical value; its range is set by the design. Upper bound: each ablated feature needs a matched decoy
drawn without replacement from the features active at the same position (about 100), and a document drops out when
its order or decoy pool is shorter than k; k = 25 is the largest depth at which the main arms keep their documents.
Lower bound: 80% of the probe's discriminative mass lies in 11–35 features. k = 12 sits at the lower end of that range.
Verdicts at every k ≤ 25: `ksweep.md`.

![Verdicts by k](figs/fig_k.png)

## Q8. Contextual calibration instead of fitted offsets?

Done in its defined form (fillers "N/A", "", "[MASK]", averaged) for every Decide row of both models. It changes no
row's reading: within 0.03 of raw or PMI everywhere but one Qwen row; the filler matters as much as the method (Gemma
genre 0.43–0.51 across fillers, raw 0.46); Gemma's content-free prompt answers "Please" (a request for the article),
not a label prior. Fitted offsets remain the correction that lifts genre (0.46 → 0.62); the label-free prior lifts span
precision at 1 most (Gemma 0.38 → 0.52, Qwen 0.29 → 0.45; CC does the same); on Qwen topic every prior correction lowers
precision sharply.

![Calibration methods](figs/fig_cc.png)

| row | raw | PMI | CC (3 fillers) | fitted offsets |
|---|---|---|---|---|
| Gemma genre, 3-way | 0.459 | 0.422 | 0.470 (0.437 / 0.425 / 0.510) | 0.616 |
| Gemma genre, one question per label | 0.462 | 0.506 | 0.497 | 0.639 |
| Gemma framing, one question per frame | 0.723 | 0.656 | 0.676 | 0.745 |
| Gemma topic, without Other | 0.984 | 0.979 | 0.988 | 0.985 |
| Gemma topic, 6 classes | 0.935 | 0.916 | 0.923 | 0.932 |
| Gemma span, 6 parents (P@1) | 0.288 (0.376) | 0.342 (0.517) | 0.342 (0.480) | 0.329 (0.334) |
| Qwen genre, 3-way | 0.511 | 0.559 | 0.582 | 0.673 |
| Qwen genre, one question per label | 0.448 | 0.592 | 0.548 | 0.655 |
| Qwen framing, one question per frame | 0.710 | 0.713 | 0.711 | 0.732 |
| Qwen topic, without Other | 0.944 | 0.874 | 0.942 | 0.968 |
| Qwen topic, 6 classes | 0.863 | 0.728 | 0.785 | 0.885 |
| Qwen span, 6 parents (P@1) | 0.227 (0.292) | 0.213 (0.449) | 0.238 (0.452) | 0.320 (0.344) |

Balanced accuracy; A100.

## Q9. A second model or dataset?

Qwen3.5-4B runs through the whole ladder (`results.md`). From the output alone the two models behave alike (concept AUC
0.67–0.95 against 0.70–0.95); the ladder places the difference inside:

| | Gemma | Qwen |
|---|---|---|
| genre | delivered on both τ and η; biased decision | τ fails (94th), η passes (0.73, 100th); biased decision |
| framing, manual | delivered, swap passes | same; answers open with "Based", so the row is read before the answer begins |
| span persuasion | delivered, overridden by a label prior | delivered; a different label prior |

*Prompt sensitivity.* The paper's prompt was designed for Gemma. With it Qwen writes a label first for topic and genre
(coverage 0.99–1.00) and for two thirds of the spans (0.64), but almost never for framing (0.003). A label-only clause
lifts coverage to 0.84–1.00 in every row; framing is then delivered in 7 of 7 cells; topic and genre verdicts do not
change.

*A second dataset.* A trial on a public German corpus of moralising speech acts with the released library
(`moralization.md`): binary detection is perceived and score-side delivered with a Nein default; the six-way
moral-foundation category is not delivered when asked for the whole snippet and delivered when the expression is
marked, the paper's persuasion pattern on another corpus and language. One language, one pooled cell per arm.

## Q10. Does the token null depend on how it is built?

No. Besides the paper's construction (rows drawn from the corpus's tokens, as many per class group as the group has
label tokens, the basis of the group means), six others were run with 2,000 draws each, on both models and both
one-character rules: word-initial tokens only; frequency-matched; unembedding-norm-matched; one row per class; all
rows of the drawn tokens; rank and group sizes unmatched. No verdict changes in any of them (Gemma 35 + 14 cells, Qwen
35 + 21), and in every delivered cell the permutation null, not the token null, is the binding one. The null medians of
the matched constructions lie within 0.83–1.14 of the paper's; unmatched rank moves them by 0.28–3.23, all rows by 2–16
times (more rows, more overlap), without a verdict changing.

## Q11. The topic labels are pseudo-gold. Does the verdict depend on the disagreements?

Topic has no SemEval gold: three models that are not the analysed ones labelled the 1,926 articles (data/README.md);
where they disagreed (162 of the 1,926 fold documents), the label is a fourth model's proposal, each checked by the
first author from an English summary. Rerun on the unanimous documents only (1,764), with the folds kept:

| τ percentile, pooled | documents | Gemma | Qwen |
|---|---|---|---|
| all topic labels | 1,926 | 99.70 | 99.85 |
| unanimous only | 1,764 | 99.70 | 99.85 |

Every verdict stays (Gemma τ 0.0464 → 0.0461, Qwen 0.0693 → 0.0691; per language the same cells). The adjudicated
documents alone (162) are harder (concept AUC 0.81) and still delivered pooled (Gemma 99.65, Qwen 100); per language
they are too few for a verdict. Gemma's Decide reading "no correction needed" holds on both subsets.

