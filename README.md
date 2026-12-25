# Rubric-Based Evaluation: Write Rubrics, Measure Judge Agreement, Then Use Them as Rewards

Final project, CSC6052 Natural Language Processing (Fall 2026, CUHK-Shenzhen), Project D8.

We use one LLM judge twice on Chinese legal consultation. **Phase 1 (agreement)** compares its scores on 100 answers with a
lawyer and a trainee lawyer. **Phase 2 (reward)** trains Qwen3-1.7B with GRPO on the same judge, once with a single
1-10 score and once with a rubric score.

## Main result (phase 1, 95 answers)

| Judge setting | Spearman vs. lawyer | Spearman vs. trainee lawyer |
|---|---|---|
| Holistic 1-10 | 0.13 [-0.08, 0.35] | 0.69 [0.56, 0.80] |
| LLM-written rubric | 0.29 [0.09, 0.48] | 0.37 [0.12, 0.61] |
| Expert rubric | 0.16 [-0.03, 0.35] | 0.03 [-0.24, 0.31] |
| *Lawyer vs. trainee* | 0.22 [0.01, 0.42] | |

Item labels, judge vs. trainee: Cohen's kappa 0.62 [0.50, 0.72] over 602 labels. Full output: `results/phase1.md`.

**Where the expert rubric loses agreement (vs. the trainee).** 0.69 -> 0.34 when the trainee's own item labels go through the
rubric: partial counts as 0, so 51 of 109 same-question pairs end in a tie (58 are ordered, 51 of them correctly).
0.34 -> 0.03 when the judge's labels replace the trainee's: all 44 disagreements on "met" are met vs. partial, and they fall on
the better answers. This analysis is exploratory. Items the judge applies inconsistently: `results/inconsistent_items.csv`.

## Main result (phase 2, 60 held-out questions, step 200)

| Model | Expert-rubric score | Win rate vs. untrained | Tokens | Truncated |
|---|---|---|---|---|
| Qwen3-1.7B, untrained | 0.276 [0.237, 0.317] | | 1081 | 0.142 |
| Holistic reward, seeds 0 / 1 | 0.282 / 0.284 | 0.60 / 0.60 | 781 / 882 | 0.004 / 0.025 |
| Rubric reward, seeds 0 / 1 | 0.293 / 0.299 | 0.56 / 0.56 | 1060 / 1023 | 0.108 / 0.046 |

No trained model is reliably better than the untrained one (every win-rate interval includes 0.5). A second judge rejects none of
165 items marked met in training, so we find no reward hacking. All values: `results/eval_scores.csv`, `results/exploit.csv`.

## Layout

| Path | Content |
|---|---|
| `project/legal.py`, `project/d8/legal_phase1.py` | Phase 1: answers, contamination check, LLM-written rubrics, three judge settings |
| `project/selection/legal/one_lawyer.py` | Phase-1 statistics: agreement table of the report |
| `project/selection/legal/label_diagnosis.py` | Rubric or judge: where agreement is lost; list of inconsistent items |
| `project/scripts/d8_fig_pairs.py` | Figure of right / tied / wrong pairs |
| `project/scripts/d8_report_numbers.py` | Scores by answer model, contamination counts, split of the training rewards |
| `project/rl.py`, `project/d8/rl/`, `project/configs/rl/` | Phase 2: reward, GRPO training, held-out evaluation |
| `project/d8/templates.py` | All prompts |
| `project/selection/legal/rl_*` | Ids and hashes of the 216 training and 60 held-out questions |
| `common/nlpr/` | API client, file formats, statistics |
| `PLAN.md` | Analysis plan and deviations |

`project/run.py`, `project/d8/stages.py` and `project/medical.py` belong to an earlier pipeline and to a medical set that
is not analysed in the report.

## Environment

- Tests and phase-1 statistics: Python 3.11+, no packages (`openpyxl` for the spreadsheet tools).
- Answers and training: Linux, CUDA 12.4, one A100 80 GB; PyTorch 2.6.0, transformers 5.24.1, TRL 1.20.0 (`project/requirements-gpu.txt`).
- Judge: DeepSeek V4.1 Flash (`deepseek-flash`) through its API; set `DEEPSEEK_API_KEY`.

```bash
python3 run_tests.py        # no GPU, no API key
```

## Reproduce

Run from `project/`. `D8_RUNS` is the folder for all outputs.

```bash
export D8_RUNS=$PWD/runs

# Phase 1
python3 legal.py questions --from-file /path/to/questions.jsonl --min-info-missing 0
python3 legal.py generate --gpu 0 && python3 legal.py finalize
python3 legal.py rubrics
python3 legal.py judge --setting holistic && python3 legal.py judge --setting auto && python3 legal.py judge --setting hand
python3 selection/legal/one_lawyer.py lawyer_scores.jsonl --second second_rater.jsonl   # agreement table
python3 selection/legal/label_diagnosis.py second_rater.jsonl --lawyer lawyer_scores.jsonl --items ../results/inconsistent_items.csv
python3 scripts/d8_report_numbers.py                                                   # scores by model, reward split

# Phase 2: preflight -> training rubrics -> smoke test -> 4 runs -> held-out evaluation
python3 rl.py queue start --gpus 0
python3 rl.py queue status
```

## Data

- **LexRubric** ([foggpoy/LexRubric](https://github.com/foggpoy/LexRubric), commit `a65cdbe`, CC BY-NC 4.0) supplies the
  training and held-out questions and 14 of the 25 test questions. We publish ids and hashes, not texts.
- **Not published:** the lawyer's 11 own questions, the model answers, the expert rubrics and the raters' scores. They
  contain the experts' work and are available from the authors on request for checking the results.
- With other questions, answers and rubrics in the same format, every command above runs unchanged.
