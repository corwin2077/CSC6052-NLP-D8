# Analysis plan and deviations (phase 1)

English summary of the plan frozen on 16 December 2026, before the final 100 answers were generated and before any
human label was received. The working copy, kept in Chinese in the authors' private repository, has the full log
(commit `326d7d1`); this file covers the same design and every deviation that affects a reported number.

## Plan

- 25 Chinese legal consultation questions x 4 answer models (Qwen3-14B / 8B / 4B / 1.7B, one answer each) = 100 answers.
- One judge (DeepSeek V4.1 Flash, thinking off, temperature 0), three settings: holistic 1-10; expert rubric; LLM-written rubric.
- Rubric score = sum(points x value) / sum(positive points), clipped to [0, 1]. Main coding: partial = 0. Sensitivity: partial = 0.5.
- H1: expert-rubric judging has a higher Spearman correlation with experts than holistic judging.
- H2: LLM-written rubrics fall between the two.
- H3: in at least one dimension the judge-expert kappa is below the expert-expert kappa.
- Intervals: 10,000 bootstrap draws over questions, seed 20261216.

## Deviations

| Deviation | Consequence |
|---|---|
| Questions replaced by 25 finalised by lawyer C (11 new, 14 from LexRubric) before any final answer existed | Results on the first set are discarded |
| No minimum number of under-specified questions; no dev/test split | All 25 questions are analysed; none was used for tuning |
| Raters see answers grouped by question, without hidden repeats, and may see the rubrics | No self-consistency check; overall scores may be anchored |
| Expert points are 3-5 and follow the item's dimension; none is negative | Equal points reported as a sensitivity check |
| Three expert rubrics have 5 items (plan: 6-10); one item without points was set to 4 / completeness by us | Kept as written |
| The second rater is a trainee lawyer, who scored by hand and used an AI tool to tidy the sheets | Raters are reported separately, not averaged |
| Only the trainee's item labels match the rubric items | Item kappa is judge vs. trainee; H3 is not tested |
| L01 excluded from the overall-score comparison (the lawyer's sheet held example scores filled in by an AI assistant); one answer excluded because its text was cut | 95 answers, 24 questions |
| A medical set was prepared but never scored by doctors | No medical result |
| `label_diagnosis.py` (rubric or judge, random-error simulation) was designed after the first results were seen | Exploratory; it explains H1 and does not change its outcome |
| No lay (classmate) baseline, decided on 15 December before any score arrived | Judging legal answers takes legal training; the human reference is a lawyer and a trainee lawyer |
| Phase 1 repeated with the judge's reasoning switched on | Reading fixed before the run: if the expert-rubric correlation with the trainee moves from 0.03 towards 0.34, the loss is specific to the non-reasoning judge. It stayed at 0.03 |
