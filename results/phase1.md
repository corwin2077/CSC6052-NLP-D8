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

## Output of `label_diagnosis.py` (exploratory)

```
[n] 95 answers, 24 questions
[score] judge holistic: rho 0.69 [0.55, 0.80]; within question 0.64 [0.46, 0.79]; pairs right/tied/wrong 70/30/9
[score] judge labels, partial=0: rho 0.03 [-0.23, 0.31]; within question 0.35 [0.13, 0.54]; pairs right/tied/wrong 31/69/9
[score] human labels, partial=0: rho 0.34 [0.09, 0.58]; within question 0.50 [0.31, 0.66]; pairs right/tied/wrong 51/51/7
[score] judge labels, partial=0.5: rho 0.20 [-0.08, 0.48]; within question 0.49 [0.30, 0.65]; pairs right/tied/wrong 65/25/19
[score] human labels, partial=0.5: rho 0.49 [0.27, 0.69]; within question 0.61 [0.45, 0.75]; pairs right/tied/wrong 77/17/15
[paired] rho(judge holistic) - rho(human labels, partial=0): 0.35 [0.16, 0.56]
[paired] rho(human labels, partial=0) - rho(judge labels, partial=0): 0.31 [0.10, 0.53]
[paired] rho(human labels, partial=0.5) - rho(human labels, partial=0): 0.15 [-0.02, 0.34]
[paired] rho(human labels, partial=0.5) - rho(judge labels, partial=0.5): 0.29 [0.11, 0.47]
[zero] human-label score is 0 for 45/95 answers; with at least one partial: 45; questions with only zeros: 7
[labels] 574 labels, judge minus human in steps (met 2, partial 1, other 0): {-1: 86, 0: 456, 1: 32}
[boundary] judge withholds met: 27 (mean human score 5.56); both met: 42 (4.64); judge adds met: 17 (4.12); all answers 4.34
[random errors] same number of met/partial flips at random: rho 0.26 [0.11, 0.40]; real judge 0.03; share of simulations at or below it 0.0020
```

## Question source (spearman vs. the trainee, 95 answers)

| Questions | Judge, holistic | Expert rubric, trainee's labels | Expert rubric, judge's labels |
|---|---|---|---|
| All (24) | 0.69 | 0.34 | 0.03 |
| New, written by lawyer C (10) | 0.56 | 0.35 | 0.07 |
| From LexRubric (14) | 0.75 | 0.35 | 0.06 |
| Contamination check passed (21) | 0.68 | 0.23 | -0.13 |

## Reasoning judge (`rejudge.py`, one run; reading fixed before the run)

| Setting | Off: lawyer | Off: trainee | On: lawyer | On: trainee |
|---|---|---|---|---|
| Holistic | 0.13 | 0.69 | 0.14 [-0.11, 0.36] | 0.71 [0.57, 0.80] |
| LLM-written rubric | 0.29 | 0.37 | 0.18 [-0.04, 0.40] | 0.30 [0.04, 0.52] |
| Expert rubric | 0.16 | 0.03 | 0.11 [-0.06, 0.27] | 0.03 [-0.27, 0.34] |
| Expert rubric, partial = 0.5 | 0.33 | 0.20 | 0.31 [0.17, 0.42] | 0.25 [-0.03, 0.52] |

With reasoning on: same label as the trainee 83% of 574 (off: 79%), kappa on "met" 0.59 of 602 (off: 0.62), met never against
not met, 36 "met" withheld and 6 added (off: 27 and 17). Same number of flips at random: rho 0.24 [0.08, 0.39].

