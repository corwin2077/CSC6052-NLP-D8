"""Phase-2 data contract (R0). Training, evaluation and the reward read ONLY these records.

One JSON object per line:

    {"id": "lex-8881", "prompt": "<question text>",
     "rubric": [{"criterion": "...", "points": 5, "dimension": "accuracy"}, ...],
     "rubric_source": "auto", "meta": {...}}

- `points`: non-zero number in [-10, 10]. Negative = something a good answer must not do.
  At least one positive item (the explicit aggregate divides by the positive total).
- `rubric_source`: where the rubric came from. Training uses "auto" (M5) or, before M5 is ready,
  "placeholder". Evaluation uses "hand" (expert C) or the fallback "lexrubric_expert"; it must never
  share a source with the training reward, otherwise the evaluation is not independent.
- Question text never goes into the git repo: these files live under runs/ (gitignored) and are
  rebuilt on the server from the dataset + the id lists in selection/legal/.
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field

CONTRACT_VERSION = "rl-data-v1"
RUBRIC_SOURCES = ("auto", "placeholder", "lexrubric_expert", "hand")
TRAIN_SOURCES = ("auto", "placeholder", "lexrubric_expert")
EVAL_SOURCES = ("hand", "lexrubric_expert", "placeholder")


class ContractError(ValueError):
    pass


@dataclass
class RubricItem:
    criterion: str
    points: float
    dimension: str = ""

    def validate(self, where: str = "") -> None:
        if not isinstance(self.criterion, str) or not self.criterion.strip():
            raise ContractError(f"{where}: empty criterion")
        if isinstance(self.points, bool) or not isinstance(self.points, (int, float)) or not math.isfinite(self.points):
            raise ContractError(f"{where}: points must be a finite number, got {self.points!r}")
        if self.points == 0 or abs(self.points) > 10:
            raise ContractError(f"{where}: points must be non-zero and within [-10, 10], got {self.points}")
        if not isinstance(self.dimension, str):
            raise ContractError(f"{where}: dimension must be a string")


@dataclass
class Sample:
    id: str
    prompt: str
    rubric: list[RubricItem]
    rubric_source: str
    meta: dict = field(default_factory=dict)

    def validate(self, allowed_sources=RUBRIC_SOURCES) -> None:
        if not isinstance(self.id, str) or not self.id:
            raise ContractError("sample id must be a non-empty string")
        if not isinstance(self.prompt, str) or not self.prompt.strip():
            raise ContractError(f"{self.id}: empty prompt")
        if self.rubric_source not in allowed_sources:
            raise ContractError(f"{self.id}: rubric_source {self.rubric_source!r} not in {allowed_sources}")
        if not self.rubric:
            raise ContractError(f"{self.id}: empty rubric")
        for i, item in enumerate(self.rubric, 1):
            item.validate(f"{self.id} item {i}")
        if positive_total(self.rubric) <= 0:
            raise ContractError(f"{self.id}: rubric needs at least one positive item")

    def to_json(self) -> dict:
        return asdict(self)


def positive_total(rubric: list[RubricItem]) -> float:
    return float(sum(it.points for it in rubric if it.points > 0))


def rubric_from_obj(obj) -> list[RubricItem]:
    """Accept a list of dicts / RubricItem, or its JSON string (how it travels through HF datasets)."""
    if isinstance(obj, str):
        obj = json.loads(obj)
    out = []
    for d in obj:
        if isinstance(d, RubricItem):
            out.append(d)
            continue
        unknown = set(d) - {"criterion", "points", "dimension"}
        if unknown:
            raise ContractError(f"rubric item: unknown fields {sorted(unknown)}")
        out.append(RubricItem(criterion=d["criterion"], points=d["points"], dimension=d.get("dimension", "")))
    return out


def sample_from_obj(d: dict) -> Sample:
    unknown = set(d) - {"id", "prompt", "rubric", "rubric_source", "meta"}
    if unknown:
        raise ContractError(f"sample: unknown fields {sorted(unknown)}")
    missing = {"id", "prompt", "rubric", "rubric_source"} - set(d)
    if missing:
        raise ContractError(f"sample: missing fields {sorted(missing)}")
    return Sample(id=d["id"], prompt=d["prompt"], rubric=rubric_from_obj(d["rubric"]),
                  rubric_source=d["rubric_source"], meta=d.get("meta") or {})


def read_samples(path: str, allowed_sources=RUBRIC_SOURCES) -> list[Sample]:
    out, seen = [], set()
    with open(path, encoding="utf-8") as f:
        for ln, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                s = sample_from_obj(json.loads(line))
                s.validate(allowed_sources)
            except (ContractError, json.JSONDecodeError, KeyError, TypeError) as e:
                raise ContractError(f"{path}:{ln}: {e}") from e
            if s.id in seen:
                raise ContractError(f"{path}:{ln}: duplicate id {s.id}")
            seen.add(s.id)
            out.append(s)
    if not out:
        raise ContractError(f"{path}: no samples")
    return out


def write_samples(path: str, samples: list[Sample], allowed_sources=RUBRIC_SOURCES) -> int:
    import os
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    ids = set()
    with open(path, "w", encoding="utf-8") as f:
        for s in samples:
            s.validate(allowed_sources)
            if s.id in ids:
                raise ContractError(f"duplicate id {s.id}")
            ids.add(s.id)
            f.write(json.dumps(s.to_json(), ensure_ascii=False) + "\n")
    return len(ids)


def check_independent(train: list[Sample], evaluation: list[Sample], allow_same_source: bool = False) -> None:
    """Eval prompts must not appear in training, and eval rubrics must come from a different source."""
    overlap = {s.id for s in train} & {s.id for s in evaluation}
    if overlap:
        raise ContractError(f"train/eval id overlap: {sorted(overlap)[:5]}")
    texts = {s.prompt.strip() for s in train}
    dup = [s.id for s in evaluation if s.prompt.strip() in texts]
    if dup:
        raise ContractError(f"eval prompts found verbatim in train: {dup[:5]}")
    if not allow_same_source:
        both = {s.rubric_source for s in train} & {s.rubric_source for s in evaluation}
        if both:
            raise ContractError(f"train and eval share rubric source(s) {sorted(both)}; evaluation is not independent")


def messages(s: Sample, system_prompt: str | None) -> list[dict]:
    return ([{"role": "system", "content": system_prompt}] if system_prompt else []) + \
           [{"role": "user", "content": s.prompt}]


def to_trl_row(s: Sample, system_prompt: str | None, render=None) -> dict:
    """Row for trl.GRPOTrainer; extra columns (id, question, rubric) reach the reward as kwargs.

    render: optional fn(messages) -> str. The trainer passes the tokenizer's chat template with
    enable_thinking=False, so the prompt is plain text and does not depend on the TRL version's
    chat-template options. Without it the prompt stays conversational.
    """
    msgs = messages(s, system_prompt)
    return {"prompt": render(msgs) if render else msgs, "id": s.id, "question": s.prompt,
            "rubric": json.dumps([asdict(r) for r in s.rubric], ensure_ascii=False),
            "rubric_source": s.rubric_source}
