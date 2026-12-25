# Rubrics as Rulers and Rewards: Checking an LLM Judge Before Training on It

Final project, CSC6052 Natural Language Processing (Fall 2026, CUHK-Shenzhen), Project D8.

We use one LLM judge twice on Chinese legal consultation. **Phase 1 (ruler)** compares its scores on 100 answers with a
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

## Layout

| Path | Content |
|---|---|
| `project/legal.py`, `project/d8/legal_phase1.py` | Phase 1: answers, contamination check, LLM-written rubrics, three judge settings |
| `project/selection/legal/one_lawyer.py` | Phase-1 statistics: the numbers in Table 2 |
| `project/scripts/d8_report_numbers.py` | Table 1, contamination counts, split of the training rewards |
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
python3 selection/legal/one_lawyer.py lawyer_scores.jsonl --second second_rater.jsonl   # Table 2
python3 scripts/d8_report_numbers.py                                                   # Table 1, reward split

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
