# Deliver from both sides, every row

Per cell: concept side = specific τ above the 99th percentile of its permutation null; score side = η above the 99th of both its nulls; delivered = both. Counts over the cells of a row (pooled + six languages; one-question rows: one cell per question and language). Pooled: the pooled cell's verdict with τ's percentile and η's two percentiles (one-question rows: how many pooled questions pass on both sides).

Prompt: the paper's (paper) or label-only; rule: the paper's one-character rule (paper) or listed; results.md line 1 = paper, paper; line 2 = label-only, listed.

| model | prompt, rule | row | both | score side only | concept side only | neither | pooled |
|---|---|---|---|---|---|---|---|
| Gemma | label-only, listed | genre | 3 | 3 | 0 | 1 | score-side only (τ 94.8; η 99.8 / 100.0) |
| Gemma | label-only, listed | topic | 7 | 0 | 0 | 0 | both (τ 99.9; η 100.0 / 100.0) |
| Gemma | label-only, listed | framing | 7 | 0 | 0 | 0 | both (τ 100.0; η 100.0 / 100.0) |
| Gemma | label-only, listed | persuasion, document (23) | 3 | 2 | 0 | 2 | both (τ 99.8; η 100.0 / 100.0) |
| Gemma | label-only, listed | persuasion, document (6 parents) | 0 | 0 | 0 | 7 | neither (τ 66.6; η 98.2 / 100.0) |
| Gemma | label-only, listed | persuasion, span (parents) | 7 | 0 | 0 | 0 | both (τ 100.0; η 100.0 / 100.0) |
| Gemma | label-only, listed | persuasion, span (techniques) | 7 | 0 | 0 | 0 | both (τ 100.0; η 100.0 / 100.0) |
| Gemma | paper, listed | persuasion, document (23) | 0 | 0 | 0 | 7 | neither (τ 50.0; η 74.7 / 92.7) |
| Gemma | paper, listed | persuasion, document (6 parents) | 0 | 0 | 0 | 7 | neither (τ 4.6; η 90.6 / 99.8) |
| Gemma | paper, listed | persuasion, span (parents) | 6 | 1 | 0 | 0 | both (τ 100.0; η 100.0 / 100.0) |
| Gemma | paper, listed | persuasion, span (techniques) | 7 | 0 | 0 | 0 | both (τ 100.0; η 100.0 / 100.0) |
| Gemma | paper, paper | genre | 6 | 1 | 0 | 0 | both (τ 99.6; η 100.0 / 100.0) |
| Gemma | paper, paper | topic | 6 | 1 | 0 | 0 | both (τ 99.4; η 100.0 / 100.0) |
| Gemma | paper, paper | framing | 7 | 0 | 0 | 0 | both (τ 100.0; η 100.0 / 100.0) |
| Gemma | paper, paper | persuasion, document (23) | 0 | 0 | 0 | 7 | neither (τ 30.2; η 88.7 / 99.8) |
| Gemma | paper, paper | persuasion, document (6 parents) | 0 | 0 | 0 | 7 | neither (τ 5.4; η 92.8 / 100.0) |
| Gemma | paper, paper | persuasion, span (parents) | 6 | 1 | 0 | 0 | both (τ 100.0; η 100.0 / 100.0) |
| Gemma | paper, paper | persuasion, span (techniques) | 7 | 0 | 0 | 0 | both (τ 100.0; η 100.0 / 100.0) |
| Gemma | paper, paper | language ID, asked | 1 | 0 | 0 | 0 | both (τ 100.0; η 100.0 / 100.0) |
| Gemma | paper, paper | language ID, not asked | 1 | 0 | 0 | 0 | both (τ 100.0; η 100.0 / 100.0) |
| Gemma | paper, paper | presence, random pool | 0 | 3 | 0 | 4 | score-side only (τ 73.4; η 99.1 / 100.0) |
| Gemma | paper, paper | presence, DeepSeek pool | 0 | 1 | 0 | 6 | neither (τ 78.6; η 98.7 / 100.0) |
| Gemma | paper, paper | genre, short cue | 5 | 2 | 0 | 0 | both (τ 100.0; η 100.0 / 100.0) |
| Gemma | paper, paper | topic, short cue | 7 | 0 | 0 | 0 | both (τ 100.0; η 100.0 / 100.0) |
| Gemma | paper, paper | framing, short cue | 1 | 0 | 0 | 6 | neither (τ 66.3; η 96.9 / 100.0) |
| Gemma | paper, paper | genre, one question per label | 8 | 10 | 0 | 3 | 1 of 3 questions both |
| Gemma | paper, paper | framing, one question per frame | 59 | 24 | 7 | 8 | 11 of 14 questions both |
| Gemma | paper, paper | persuasion, one question per technique (spans) | 85 | 19 | 9 | 44 | 14 of 23 questions both |
| Qwen | label-only, listed | framing | 7 | 0 | 0 | 0 | both (τ 100.0; η 100.0 / 100.0) |
| Qwen | label-only, listed | persuasion, document (23) | 2 | 3 | 0 | 2 | score-side only (τ 97.9; η 100.0 / 100.0) |
| Qwen | label-only, listed | persuasion, document (6 parents) | 0 | 0 | 0 | 7 | neither (τ 88.9; η 97.6 / 100.0) |
| Qwen | label-only, listed | persuasion, span (parents) | 3 | 4 | 0 | 0 | both (τ 99.1; η 100.0 / 100.0) |
| Qwen | label-only, listed | persuasion, span (techniques) | 4 | 3 | 0 | 0 | both (τ 100.0; η 100.0 / 100.0) |
| Qwen | label-only, paper | genre | 0 | 7 | 0 | 0 | score-side only (τ 80.3; η 100.0 / 100.0) |
| Qwen | label-only, paper | topic | 3 | 4 | 0 | 0 | both (τ 99.6; η 100.0 / 100.0) |
| Qwen | label-only, paper | framing | 7 | 0 | 0 | 0 | both (τ 100.0; η 100.0 / 100.0) |
| Qwen | label-only, paper | persuasion, document (23) | 0 | 7 | 0 | 0 | score-side only (τ 97.1; η 100.0 / 100.0) |
| Qwen | label-only, paper | persuasion, document (6 parents) | 0 | 0 | 0 | 7 | neither (τ 84.5; η 96.5 / 100.0) |
| Qwen | label-only, paper | persuasion, span (parents) | 2 | 5 | 0 | 0 | score-side only (τ 98.6; η 100.0 / 100.0) |
| Qwen | label-only, paper | persuasion, span (techniques) | 3 | 4 | 0 | 0 | both (τ 100.0; η 100.0 / 100.0) |
| Qwen | paper, listed | framing | 7 | 0 | 0 | 0 | both (τ 100.0; η 100.0 / 100.0) |
| Qwen | paper, listed | persuasion, document (23) | 0 | 2 | 0 | 5 | neither (τ 90.8; η 98.8 / 100.0) |
| Qwen | paper, listed | persuasion, document (6 parents) | 0 | 0 | 0 | 7 | neither (τ 69.7; η 75.6 / 94.1) |
| Qwen | paper, listed | persuasion, span (parents) | 5 | 2 | 0 | 0 | both (τ 100.0; η 100.0 / 100.0) |
| Qwen | paper, listed | persuasion, span (techniques) | 7 | 0 | 0 | 0 | both (τ 100.0; η 100.0 / 100.0) |
| Qwen | paper, paper | genre | 0 | 7 | 0 | 0 | score-side only (τ 93.5; η 100.0 / 100.0) |
| Qwen | paper, paper | topic | 7 | 0 | 0 | 0 | both (τ 100.0; η 100.0 / 100.0) |
| Qwen | paper, paper | framing | 7 | 0 | 0 | 0 | both (τ 100.0; η 100.0 / 100.0) |
| Qwen | paper, paper | persuasion, document (23) | 0 | 3 | 0 | 4 | neither (τ 91.6; η 99.0 / 100.0) |
| Qwen | paper, paper | persuasion, document (6 parents) | 0 | 0 | 0 | 7 | neither (τ 70.9; η 90.6 / 100.0) |
| Qwen | paper, paper | persuasion, span (parents) | 4 | 3 | 0 | 0 | both (τ 100.0; η 100.0 / 100.0) |
| Qwen | paper, paper | persuasion, span (techniques) | 7 | 0 | 0 | 0 | both (τ 100.0; η 100.0 / 100.0) |
| Qwen | paper, paper | language ID, asked | 0 | 1 | 0 | 0 | score-side only (τ 97.0; η 100.0 / 100.0) |
| Qwen | paper, paper | language ID, not asked | 1 | 0 | 0 | 0 | both (τ 99.1; η 100.0 / 100.0) |
| Qwen | paper, paper | presence, random pool | 4 | 2 | 0 | 1 | both (τ 99.6; η 100.0 / 100.0) |
| Qwen | paper, paper | presence, DeepSeek pool | 1 | 3 | 0 | 3 | score-side only (τ 97.9; η 100.0 / 100.0) |
| Qwen | paper, paper | framing, short cue | 1 | 6 | 0 | 0 | score-side only (τ 97.0; η 100.0 / 100.0) |
| Qwen | paper, paper | genre, one question per label | 16 | 4 | 0 | 1 | 2 of 3 questions both |
| Qwen | paper, paper | framing, one question per frame | 74 | 20 | 1 | 3 | 14 of 14 questions both |
| Qwen | paper, paper | persuasion, one question per technique (spans) | 140 | 5 | 6 | 6 | 23 of 23 questions both |
