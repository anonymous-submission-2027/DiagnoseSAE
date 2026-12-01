# Glossary

Plain-word definitions of the interpretability terms this repository relies on, then the
symbols the paper uses. Refer the paper (Section 3 and the appendix "PASS/FAIL criteria") for the exact definitions.

## General terms

- **Transformer block (layer).** One of the repeated units of the model. Gemma-4-E4B-it has 42, Qwen3.5-4B has 32. Each block reads the current state, adds something to it, and passes it on.
- **Residual stream.** The running vector that the blocks add to. It is the same width everywhere in the model, so a direction in it means the same thing before and after a block adds to it.
- **Activation, hidden state.** The value of the residual stream at one token position after one block: one vector of a few thousand numbers. "The state" here means this vector at the read position after the last block.
- **Read position.** The token position from which the answer is produced. For a model that answers right after the prompt it is the last prompt token; for answers of several tokens it is the step at which the label starts.
- **Token, first token.** A model reads and writes text in tokens, pieces of words. A label such as "Loyalty" may be one token or several; its first token is what the model writes first when it answers with that label, and where its score is read.
- **Logit, label score.** The number the model assigns to each possible next token before it is turned into a probability. A label's score is the logit of its token(s). Differences of logits are **log-odds**.
- **Unembedding matrix (W_U).** The last weight matrix. It has one row per vocabulary item; the logit of a token is the dot product of the final state (after a last normalisation) with that token's row. A token's row is its **output direction**.
- **Readout.** How label scores are produced from the state: final norm, then the label tokens' rows of the unembedding. The readout is **exact** when it reproduces the model's own scores, not an approximation of them.
- **Linear probe.** A linear classifier trained to predict a label from activations. A probe that works shows that the label is linearly decodable from the state; it does not show that the model reads it out.
- **Linear representation, concept direction.** A direction in the state along which one class differs from another. Projecting a state on such directions gives its **concept component**.
- **Subspace, projection.** A set of directions; projecting a vector onto it keeps the part of the vector that lies in those directions and drops the rest.
- **AUC.** Area under the ROC curve: the probability that a randomly chosen positive is scored above a randomly chosen negative. 0.5 is chance, 1 is perfect. It depends on ranking only, not on a threshold.
- **Cross-fitting, folds, held-out.** Directions and probes are fitted on one part of the documents (training folds) and every number is read on the rest (held-out). Nothing is scored on the documents it was fitted on.
- **Null distribution, permutation test.** To ask whether a value is larger than chance would give, the same computation is repeated many times with the gold labels shuffled; the shuffled values form the null. The observed value is reported as a **percentile** of that null, and a rung passes above the null's 99th percentile (the **p99 bar**). A **stratified** permutation shuffles labels only within groups (within a language, within a length band), so what the groups share is kept out of the comparison.
- **Bootstrap interval.** An interval for a statistic obtained by resampling the documents with replacement and recomputing it.
- **Logit lens.** Reading a direction in the residual stream through the unembedding to see which tokens it would raise if it were the final state. Used here to name what a feature writes.
- **Attribution.** Scoring parts of the model (here, SAE features) by how much they contribute to an output, to first order: the gradient of the output with respect to the part, times the part's activation.
- **Ablation.** Removing a part (here, setting features to their mean activation) and measuring how the output changes. Causal evidence, in contrast with a probe, which is correlational.
- **Decoy, matched control.** A comparison intervention of the same size that should have no effect: other features matched in activation, or a swap that changes the vector by the same amount in another direction. The effect of interest is read as an **excess** over the control.
- **Activation patching, interchange intervention.** Replacing part of a state with the corresponding part from another input and reading how the output moves. The **concept swap** here is one: a document's concept component is replaced by a **donor** document's.
- **Sparse autoencoder (SAE).** A model trained to rewrite each activation vector as a sum of a few directions out of many learned ones. Its **encoder** decides which directions are active and how much, its **decoder** holds the directions. The goal is that each direction corresponds to something readable.
- **Feature, latent.** One of the SAE's learned directions. Its **activation** on a token is how strongly it fires there; its **decoder direction** is what it adds to the state. Features are named by the tokens or inputs on which they fire.
- **L0.** The number of features active on a token; a measure of the SAE's sparsity (about 100 here).
- **JumpReLU, BatchTopK.** Two ways an SAE decides which features are active: a per-feature threshold, or keeping the top-k features per batch. The SAEs here were trained as Matryoshka BatchTopK (nested feature groups trained together) and are read with a threshold, as a JumpReLU.
- **Reconstruction, reconstruction error.** The SAE's rewrite of a vector, and what it misses. **FVU** (fraction of variance unexplained, 1 − explained variance) is the standard measure of how much is missed.
- **Calibration, label prior.** A model can lean toward some labels regardless of the input. **Contextual calibration** estimates the lean from content-free inputs and subtracts it from the scores.
- **Balanced accuracy.** The mean of the per-class recalls; insensitive to class imbalance.
- **Total variation (distance).** Between two distributions over labels, half the sum of the absolute differences of their probabilities.

## Symbols

| symbol | meaning |
|---|---|
| \(a_d\), \(a\) | the activation vector of document \(d\) at the read position |
| \(D\) | the width of the residual stream (2,560 for Gemma-4-E4B-it) |
| \(A\) | the held-out activation vectors as columns, centred |
| \(S\), \(U_S\), \(P_S\) | a subspace, an orthonormal basis of it, the projection onto it |
| \(C\), \(c\) | the concept subspace (one contrast direction per class, fitted on training folds); a single such direction |
| \(P_C a_d\) | the concept component of a document |
| \(r(a)\) | the activation after the other tasks' gold labels are regressed out ("specific") |
| \(Q\), \(Q_E\), \(q_E\) | the readout subspace: the label words' output directions, orthonormalised; for a yes/no task the single direction yes minus no |
| \(W_U\) | the unembedding matrix |
| \(G\) | the gate: the share of all between-document variation that lies in \(Q\) |
| \(\tau\) | concept side of Deliver: the share of the concept component lying in \(Q\); **specific \(\tau\)** is \(\tau\) after the other tasks' gold is regressed out |
| \(s(a)\) | the label scores (class logits, centred across classes) of a state through the exact readout |
| \(a^-\) | the state with its concept component removed |
| \(\eta\) | score side of Deliver: \(\mathbb{E}\lVert s(a) - s(a^-)\rVert^2 / \mathbb{E}\lVert s(a) - \bar s\rVert^2\), a normalised score effect; it can exceed 1 |
| p99 | the 99th percentile of a null; the pass bar |
| \(k\) | the number of features taken from an order (Table 2: k = 12); in the paper also the dimension of a subspace |
| bacc, TV | balanced accuracy; total variation between the answer and gold distributions |
| [G-scale], [G-reg] | Qwen read with a number fixed on Gemma; a prediction registered on Gemma before the Qwen run |
