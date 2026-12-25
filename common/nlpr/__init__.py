"""nlpr: shared interfaces for the NLP research projects (B1, B6, D8).

Standard library only. Modules:
  schemas  - record types exchanged between stages and projects (JSONL)
  io       - read/write JSONL with schema checks
  ledger   - budget ledger: one RunRecord per training / generation / judging run
  llm      - LLM backend protocol, OpenAI-compatible HTTP backend, mock and cache wrappers
  stats    - Cohen's kappa, Spearman, bootstrap CI, unbiased pass@k
"""
__all__ = ["schemas", "io", "ledger", "llm", "stats"]
