# SAE quality

The SAE is used only at Select. Gemma: the IT-chat SAE of the paper (block 41); Qwen: its own Matryoshka BatchTopK SAE.

| quantity | Gemma | Qwen |
|---|---|---|
| training stream: FVU / L0 (held-out news tokens); explained variance | 0.166 / 100; 0.853 | 0.165 / — |
| read position (last prompt token, full manual): FVU / L0 / cosine | 0.528 / 101 / 0.948 | 0.636 / — |
| FVU within template, per document: topic / genre / framing / persuasion spans | 0.40–0.47 / 0.58–0.69 / 0.58–0.62 / 0.83–0.99 | |
| concept component's energy kept by the reconstruction: genre / topic / framing / language ID | 0.72–0.83 / 0.86–0.88 / 0.65–0.72 / 0.73 | |
| probe retention (AUC_SAE − 0.5) / (AUC_dense − 0.5), within language: topic / genre / framing / persuasion spans / language | 100% / 74% / 92% / 85% / 100% | — / 84% / 101% / 97% / 100% |
| SAE part of the concept swap's effect: genre / topic / framing / language ID | 0.34–0.59 / 0.53–0.64 / 0.31–0.40 / 0.52 | |
| Deliver on the reconstructed state (τ, both nulls) | only framing passes | |

The read-position FVU is high because the template fixes most of the vector there, so the between-document variation
the fraction is measured against is small (cosine 0.948); it is largest where the task separates documents least
(persuasion spans). Where the paper says a concept is not delivered or not decided, the statement is made on the
residual stream, before any SAE.
