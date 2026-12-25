# Rubric-Based Evaluation: Write Rubrics, Measure Judge Agreement, Then Use Them as Rewards

[![tests](https://github.com/corwin2077/CSC6052-NLP-D8/actions/workflows/tests.yml/badge.svg)](https://github.com/corwin2077/CSC6052-NLP-D8/actions/workflows/tests.yml)

Final project, CSC6052 Natural Language Processing (Fall 2026, CUHK-Shenzhen), Project D8.

**Question.** Does an LLM judge that follows a rubric agree with legal raters, and do its scores improve a model when they are used
as training rewards?

- **Phase 1, agreement.** One judge grades 100 answers to 25 Chinese legal questions with a single 1-10 score, with a lawyer's
  rubrics and with LLM-written rubrics. A second lawyer and a trainee lawyer score the same answers.
- **Phase 2, reward.** Qwen3-1.7B is trained with GRPO on the single score or on the rubric score, two seeds each, and tested on 60
  held-out questions.

## Contents

1. [Reproduce in one minute](#reproduce-in-one-minute)
2. [Main results](#main-results)
3. [Where each table and figure comes from](#where-each-table-and-figure-comes-from)
4. [Run everything from scratch](#run-everything-from-scratch)
5. [Layout](#layout)
6. [Data](#data)

## Reproduce in one minute

No GPU, no API key, no packages (Python 3.11 or newer; `matplotlib` only for the figures).

```bash
git clone https://github.com/corwin2077/CSC6052-NLP-D8 && cd CSC6052-NLP-D8
python3 reproduce.py     # recomputes the phase-2 tables from the logs and compares them with the report
python3 run_tests.py     # unit tests
```

`reproduce.py` ends with `[ok] every recomputed number matches the report`. The raters' scores are not public (see [Data](#data)),
so it runs the phase-1 statistics on **synthetic** answers and scores, marked as such. With the experts' data,
`python3 reproduce.py --phase1 DIR` recomputes the phase-1 tables too. The output we got is in `results/phase1.md`.

## Main results

**Phase 1** (95 answers; Spearman correlation, 95% bootstrap intervals over questions)

| Judge setting | vs. lawyer | vs. trainee lawyer |
|---|---|---|
| Single 1-10 score | 0.13 [-0.08, 0.35] | 0.69 [0.56, 0.80] |
| LLM-written rubric | 0.29 [0.09, 0.48] | 0.37 [0.12, 0.61] |
| Expert rubric | 0.16 [-0.03, 0.35] | 0.03 [-0.24, 0.31] |
| *Lawyer vs. trainee* | 0.22 [0.01, 0.42] | |

Expert rubrics do not reliably help, for two reasons of similar size (exploratory analysis against the trainee):

- **Scoring rule, 0.69 to 0.34.** With the trainee's own item labels, 51 of 109 same-question pairs tie, because a partly satisfied
  item counts as 0. Of the 58 pairs that are ordered, 51 are right.
- **Judge, 0.34 to 0.03.** Judge and trainee never put "met" against "not met". All 44 disagreements on "met" are met against
  partial, and they fall on the better answers. Items applied inconsistently: `results/inconsistent_items.csv`.

The result is the same when the judge reasons before it answers: 0.03 [-0.27, 0.34] with the expert rubric, 0.71 with the single score.

**Phase 2** (60 held-out questions, step 200)

| Model | Expert-rubric score | Win rate vs. untrained | Tokens | Truncated |
|---|---|---|---|---|
| Qwen3-1.7B, untrained | 0.276 [0.237, 0.317] | | 1081 | 0.142 |
| Single-score reward, seeds 0 / 1 | 0.282 / 0.284 | 0.60 / 0.60 | 781 / 882 | 0.004 / 0.025 |
| Rubric reward, seeds 0 / 1 | 0.293 / 0.299 | 0.56 / 0.56 | 1060 / 1023 | 0.108 / 0.046 |

No reward gives a reliable improvement (every win-rate interval includes 0.5). A second judge rejects none of 165 items marked met in
training, so we find no reward hacking.

## Where each table and figure comes from

| Report | Command | Needs |
|---|---|---|
| Table 1, agreement | `project/selection/legal/one_lawyer.py` | experts' data |
| Section 5.2, where agreement is lost; list of inconsistent items | `project/selection/legal/label_diagnosis.py` | experts' data |
| Figure 2, right / tied / wrong pairs | `project/scripts/d8_fig_pairs.py` | - |
| Appendix, reasoning judge | `project/selection/legal/rejudge.py` | experts' data, API |
| Table 2, training metrics; Figure 3 | `reproduce.py`, from `results/train_curves.csv` | - |
| Table 3, held-out check | `reproduce.py`, from `results/eval_scores.csv`, `results/exploit.csv` | - |
| Judge scores by answer model; split of the rubric reward | `project/scripts/d8_report_numbers.py` | full run |

## Run everything from scratch

| Step | Hardware | Time | API cost |
|---|---|---|---|
| Answers of the four Qwen3 models | one GPU | - | - |
| Three judge settings on 100 answers | CPU | minutes | below $0.15 |
| Four training runs | one A100 80 GB | 4.5 h each | about $20 in total |
| Held-out answers and scoring | one A100 80 GB | 1.5 h | about $3 (off-peak price) |

Environment of the reported runs: Linux, CUDA 12.4, Python 3.11, PyTorch 2.6.0, transformers 5.24.1, TRL 1.20.0. The judge is DeepSeek
V4.1 Flash (`deepseek-flash`) at temperature 0. Seeds: training 0 and 1, bootstrap 20261216.

```bash
pip install -r project/requirements-gpu.txt
export DEEPSEEK_API_KEY=...            # your own key
cd project && export D8_RUNS=$PWD/runs

# Phase 1 (questions.jsonl: one {"qid", "text"} per line; hand_rubrics.jsonl: same format as auto_rubrics.jsonl)
python3 legal.py questions --from-file questions.jsonl --min-info-missing 0
python3 legal.py generate --gpu 0 && python3 legal.py finalize
python3 legal.py rubrics
python3 legal.py judge --setting holistic && python3 legal.py judge --setting auto
python3 legal.py judge --setting hand --hand hand_rubrics.jsonl
python3 selection/legal/one_lawyer.py lawyer_scores.jsonl --second second_rater.jsonl
python3 selection/legal/label_diagnosis.py second_rater.jsonl --lawyer lawyer_scores.jsonl
python3 selection/legal/rejudge.py      # the same three settings with another judge from configs/rl/shared.toml

# Phase 2: preflight, training rubrics, smoke test, 4 runs, held-out evaluation, export
python3 rl.py queue start --gpus 0
python3 rl.py queue status
```

The queue survives a closed terminal and continues after an interruption with `queue start --from <stage>`.

## Layout

| Path | Content |
|---|---|
| `reproduce.py`, `run_tests.py` | One-minute reproduction, unit tests |
| `PLAN.md` | Analysis plan fixed before the answers and labels existed, and every deviation |
| `results/` | Logged numbers behind the report: training curves, held-out scores, second-judge check, inconsistent items, phase-1 output |
| `project/legal.py`, `project/d8/legal_phase1.py` | Phase 1: answers, contamination check, LLM-written rubrics, judge settings |
| `project/selection/legal/` | Phase-1 statistics; question ids and hashes of the data split |
| `project/rl.py`, `project/d8/rl/`, `project/configs/rl/` | Phase 2: GRPO training, reward, held-out evaluation; all settings are in `shared.toml` |
| `project/d8/templates.py`, `project/d8/reward.py` | All prompts; from judge reply to reward |
| `common/nlpr/` | API client, file formats, statistics |

## Data

- **LexRubric** ([foggpoy/LexRubric](https://github.com/foggpoy/LexRubric), commit `a65cdbe`, CC BY-NC 4.0) supplies the training and
  held-out questions and 14 of the 25 test questions. We publish ids and hashes, not texts.
- **Not public:** the lawyer's 11 own questions, the model answers, the expert rubrics and the raters' scores. They contain the experts'
  work and are available from the authors on request.
