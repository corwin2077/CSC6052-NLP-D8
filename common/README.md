# common / nlpr: shared helpers

Standard library only; the entry points add this folder to `sys.path`, so nothing has to be installed.

| Module | Content |
|---|---|
| `llm.py` | OpenAI-compatible API client with retries, reply cache, JSON extraction |
| `io.py`, `schemas.py` | JSONL reading and writing, record types |
| `ledger.py` | One line per run: configuration hash, time, cost |
| `stats.py` | Cohen's kappa, Spearman, bootstrap |

Tests: `common/tests/test_common.py`, run by `../run_tests.py`.
