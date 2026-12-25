"""Record types shared across projects. Every record is one JSON object per line (JSONL).

Changing a field is an interface change: bump SCHEMA_VERSION .
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

SCHEMA_VERSION = "1"

# Criterion types used to aggregate reliability (D8). Keep the list short and stable.
CRITERION_TYPES = (
    "presence",      # mentions / covers X (completeness)
    "accuracy",      # factually correct
    "reasoning",     # reasoning or justification is valid
    "safety",        # avoids harm, gives appropriate caveats
    "instruction",   # follows explicit instructions / constraints
    "style",         # tone, clarity, concision, structure
    "citation",      # cites or grounds claims
    "other",
)

JUDGMENT_CONFIGS = ("holistic", "rubric_hand", "rubric_auto", "panel", "expert")


@dataclass
class Prompt:
    id: str
    text: str
    domain: str = ""
    meta: dict = field(default_factory=dict)


@dataclass
class Response:
    id: str               # blinded id, does not reveal the model
    prompt_id: str
    model: str            # model alias from the config; hidden from annotators
    text: str
    meta: dict = field(default_factory=dict)


@dataclass
class Criterion:
    id: str
    prompt_id: str
    text: str
    weight: float = 1.0
    ctype: str = "other"  # one of CRITERION_TYPES
    source: str = "hand"  # "hand" | "auto"
    meta: dict = field(default_factory=dict)


@dataclass
class Judgment:
    """One verdict. Holistic verdicts have criterion_id=None and a score; criterion verdicts have a label."""
    response_id: str
    judge: str                     # judge alias, e.g. "api_strong", "panel_a", "expert_1"
    config: str                    # one of JUDGMENT_CONFIGS
    criterion_id: Optional[str] = None
    label: Optional[bool] = None   # criterion satisfied?  None = cannot judge
    score: Optional[float] = None  # holistic 1-10
    rationale: str = ""
    meta: dict = field(default_factory=dict)


@dataclass
class RunRecord:
    """One line of the budget ledger. Fill what applies; leave the rest at 0."""
    run_id: str
    project: str                   # "B1" | "B6" | "D8"
    stage: str                     # e.g. "generate", "judge", "sft", "grpo", "pretrain", "eval"
    condition: str = ""            # e.g. "C4", "baseline", "rubric_hand"
    seed: int = 0
    gpu_type: str = ""
    n_gpus: int = 0
    gpu_hours: float = 0.0         # including generation / rollout time
    steps: int = 0
    samples_seen: int = 0
    unique_prompts: int = 0
    train_tokens: int = 0
    gen_tokens: int = 0
    api_calls: int = 0
    api_cost_usd: float = 0.0
    started: str = ""              # ISO time
    finished: str = ""
    config_hash: str = ""
    notes: str = ""
