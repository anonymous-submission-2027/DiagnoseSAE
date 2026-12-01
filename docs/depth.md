# Per block

Concept AUC per block (peak block, value at the peak and at the last block, first block at 95% of the peak) and Deliver per block (τ on the logit-lens readout; delivered = permutation and token percentiles both above 99; "from" = every later block passes). Submission prompt.

## Gemma (42 blocks)

| task | scope | AUC peak (block) | AUC last | 95% of peak from | delivered blocks | delivered from |
|---|---|---|---|---|---|---|
| genre | pooled | 0.803 (28) | 0.766 | 24 | 1 (41) | 41 |
| genre | en | 0.764 (1) | 0.663 | 0 | 0 | none |
| genre | fr | 0.883 (28) | 0.792 | 24 | 1 (41) | 41 |
| genre | de | 0.827 (28) | 0.733 | 27 | 4 (37, 38, 39, 40) | none |
| genre | it | 0.861 (28) | 0.830 | 24 | 1 (41) | 41 |
| genre | pl | 0.925 (24) | 0.876 | 23 | 3 (38, 40, 41) | 40 |
| genre | ru | 0.792 (25) | 0.762 | 24 | 1 (41) | 41 |
| topic | pooled | 0.967 (31) | 0.945 | 27 | 10 | 32 |
| topic | en | 0.996 (39) | 0.984 | 23 | 10 | 32 |
| topic | fr | 0.980 (31) | 0.950 | 25 | 10 | 32 |
| topic | de | 0.992 (31) | 0.971 | 23 | 9 | none |
| topic | it | 0.985 (35) | 0.970 | 23 | 10 | none |
| topic | pl | 0.994 (31) | 0.977 | 27 | 10 | 32 |
| topic | ru | 0.973 (29) | 0.945 | 27 | 10 | 32 |
| framing | pooled | 0.735 (33) | 0.708 | 29 | 14 | 35 |
| framing | en | 0.789 (34) | 0.764 | 28 | 8 | 35 |
| framing | fr | 0.765 (29) | 0.733 | 29 | 12 | 35 |
| framing | de | 0.734 (32) | 0.700 | 29 | 9 | 35 |
| framing | it | 0.722 (32) | 0.690 | 29 | 13 | 30 |
| framing | pl | 0.714 (31) | 0.693 | 29 | 10 | 35 |
| framing | ru | 0.744 (33) | 0.708 | 29 | 12 | 35 |
| persuasion | pooled | 0.616 (6) | 0.589 | 5 | 0 | none |
| persuasion | en | 0.638 (5) | 0.594 | 5 | 0 | none |
| persuasion | fr | 0.647 (25) | 0.629 | 24 | 0 | none |
| persuasion | de | 0.607 (11) | 0.575 | 11 | 0 | none |
| persuasion | it | 0.639 (5) | 0.620 | 5 | 0 | none |
| persuasion | pl | 0.627 (7) | 0.603 | 7 | 0 | none |
| persuasion | ru | 0.606 (24) | 0.600 | 24 | 0 | none |

## Qwen (32 blocks)

| task | scope | AUC peak (block) | AUC last | 95% of peak from | delivered blocks | delivered from |
|---|---|---|---|---|---|---|
| genre | pooled | 0.798 (21) | 0.780 | 13 | 4 (26, 27, 28, 29) | none |
| genre | en | 0.796 (4) | 0.721 | 4 | 1 (28) | none |
| genre | fr | 0.880 (21) | 0.865 | 18 | 4 (26, 27, 28, 29) | none |
| genre | de | 0.843 (6) | 0.760 | 4 | 2 (25, 26) | none |
| genre | it | 0.866 (17) | 0.844 | 16 | 4 (25, 26, 28, 29) | none |
| genre | pl | 0.949 (21) | 0.937 | 17 | 6 (23, 24, 25, 26, 28, 29) | none |
| genre | ru | 0.814 (13) | 0.729 | 12 | 4 (26, 27, 28, 29) | none |
| topic | pooled | 0.954 (29) | 0.947 | 22 | 9 | 23 |
| topic | en | 0.985 (31) | 0.985 | 22 | 9 | 23 |
| topic | fr | 0.975 (26) | 0.975 | 22 | 10 | 23 |
| topic | de | 0.987 (30) | 0.986 | 22 | 9 | 23 |
| topic | it | 0.979 (30) | 0.976 | 22 | 9 | 23 |
| topic | pl | 0.985 (31) | 0.985 | 22 | 9 | 23 |
| topic | ru | 0.976 (30) | 0.973 | 22 | 9 | 23 |
| framing | pooled | 0.728 (31) | 0.728 | 29 | 10 | 23 |
| framing | en | 0.798 (31) | 0.798 | 29 | 10 | 23 |
| framing | fr | 0.716 (31) | 0.716 | 31 | 9 | 23 |
| framing | de | 0.715 (31) | 0.715 | 31 | 9 | 23 |
| framing | it | 0.670 (23) | 0.662 | 23 | 10 | 23 |
| framing | pl | 0.662 (23) | 0.661 | 19 | 9 | 23 |
| framing | ru | 0.751 (31) | 0.751 | 31 | 9 | 23 |
| persuasion | pooled | 0.618 (13) | 0.595 | 13 | 0 | none |
| persuasion | en | 0.644 (31) | 0.644 | 2 | 0 | none |
| persuasion | fr | 0.637 (17) | 0.620 | 13 | 0 | none |
| persuasion | de | 0.582 (6) | 0.529 | 4 | 0 | none |
| persuasion | it | 0.647 (14) | 0.619 | 13 | 0 | none |
| persuasion | pl | 0.638 (14) | 0.563 | 13 | 0 | none |
| persuasion | ru | 0.610 (9) | 0.601 | 7 | 0 | none |

