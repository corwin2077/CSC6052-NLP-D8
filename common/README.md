# common / nlpr — 共享接口包

只用 Python 标准库。三个项目都通过 `sys.path` 引入（各项目 `run.py` 已处理），无需安装。

| 模块 | 内容 | 接口编号（见 [../AGENTS.md](../AGENTS.md)） |
|---|---|---|
| `schemas.py` | `Prompt` `Response` `Criterion` `Judgment` `RunRecord`；`CRITERION_TYPES`；`SCHEMA_VERSION` | I1、I2 |
| `io.py` | `read_jsonl(path, cls)` / `write_jsonl` / `append_jsonl`；未知字段报错 | I1 |
| `ledger.py` | `Ledger.append / records / totals(by) / check_matched(conditions, field, rel_tol)`；`config_hash` | I2 |
| `llm.py` | `Backend` 协议；`OpenAICompatibleBackend`（urllib，带重试）；`MockBackend`；`CachedBackend`；`extract_json` | I3 |
| `stats.py` | `cohen_kappa`、`spearman`（含并列）、`pearson`、`bootstrap_ci`、`pass_at_k`（无偏） | — |

测试：`common/tests/test_common.py`（由 `../run_tests.py` 统一运行）。
