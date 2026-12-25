# Phase 1: script output (numbers only)

95 answers, 24 questions; 95% bootstrap intervals over questions, 10,000 draws, seed 20261216.

| Grader | Lawyer: Spearman | Lawyer: same-question pairs | Trainee: Spearman |
|---|---|---|---|
| Holistic | 0.134 [-0.08, 0.35] | 0.611 [0.52, 0.70] | 0.693 [0.56, 0.80] |
| LLM-written rubric | 0.293 [0.09, 0.48] | 0.582 [0.45, 0.71] | 0.372 [0.12, 0.61] |
| LLM-written rubric, partial = 0.5 | 0.370 [0.17, 0.53] | 0.577 [0.46, 0.69] | 0.413 [0.14, 0.64] |
| Expert rubric | 0.164 [-0.03, 0.35] | 0.611 [0.53, 0.70] | 0.032 [-0.24, 0.31] |
| Expert rubric, partial = 0.5 | 0.330 [0.12, 0.50] | 0.635 [0.52, 0.75] | 0.203 [-0.07, 0.48] |
| Expert rubric, equal points | 0.198 [0.00, 0.38] | 0.611 [0.53, 0.70] | 0.069 [-0.18, 0.33] |
| Answer length | 0.564 [0.36, 0.72] | 0.798 [0.71, 0.88] | 0.102 [-0.13, 0.34] |
| Other human rater | 0.220 [0.01, 0.42] | | 0.220 [0.01, 0.42] |

Differences vs. the lawyer (Spearman): expert rubric - holistic +0.030 [-0.25, 0.29]; LLM-written - holistic +0.159 [-0.04, 0.34];
expert - LLM-written -0.129 [-0.37, 0.10].

| Items (judge vs. trainee, met vs. other) | n | Cohen's kappa |
|---|---|---|
| All | 602 | 0.620 [0.50, 0.72] |
| Accuracy | 259 | 0.716 [0.55, 0.85] |
| Completeness | 177 | 0.501 [0.15, 0.75] |
| Context awareness | 166 | 0.538 [0.26, 0.78] |

## Where the expert rubric loses agreement (trainee's own item labels, no judge involved)

| Score | vs. trainee's overall score | Within a question |
|---|---|---|
| Expert rubric, trainee's labels, partial = 0 | 0.34 [0.09, 0.58] | 0.50 [0.30, 0.66] |
| Expert rubric, trainee's labels, partial = 0.5 | 0.49 [0.27, 0.69] | 0.61 [0.44, 0.75] |
| Expert rubric, judge's labels, partial = 0 | 0.03 [-0.24, 0.31] | |
| Judge, holistic | 0.69 [0.56, 0.80] | |

47% of answers score exactly 0 with partial = 0. Items longer than the median (54 characters) are labelled partial in 53% of
cases, shorter ones in 38% (difference 0.15 [0.06, 0.24]).

Contamination check on the 25 questions: 21 pass, 3 review (L03, L11, L14), 1 fail (L01).

| Reward per training answer, first 20 -> last 20 steps | Seed 0 | Seed 1 |
|---|---|---|
| Holistic, all answers | 0.325 -> 0.372 | 0.330 -> 0.385 |
| Holistic, complete answers only | 0.347 -> 0.390 | 0.339 -> 0.396 |
| Share cut at the token limit | 0.542 -> 0.228 | 0.541 -> 0.287 |
| Rubric, all | 0.226 -> 0.249 | 0.228 -> 0.274 |
| Rubric, part from met items | 0.120 -> 0.132 | 0.119 -> 0.135 |
| Rubric, part from partial items | 0.225 -> 0.235 | 0.223 -> 0.246 |
| Rubric, part from negative items | -0.148 -> -0.147 | -0.149 -> -0.124 |
