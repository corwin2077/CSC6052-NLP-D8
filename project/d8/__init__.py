"""D8: rubric-based judges vs. expert raters (phase 1) and rubric rewards (phase 2 interface).

Stages (run in order, each reads the previous stage's files under run_dir):
  generate -> rubrics-hand -> rubrics-auto -> judge -> panel -> export-annotation
  -> [experts fill CSVs] -> import-annotation -> agreement
"""
