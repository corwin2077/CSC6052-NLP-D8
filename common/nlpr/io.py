"""JSONL read/write with strict field checks (unknown or missing required fields raise)."""
from __future__ import annotations

import dataclasses
import json
import os
from typing import Iterable, Type, TypeVar

T = TypeVar("T")


def to_dict(rec) -> dict:
    return dataclasses.asdict(rec) if dataclasses.is_dataclass(rec) else dict(rec)


def from_dict(cls: Type[T], d: dict) -> T:
    names = {f.name for f in dataclasses.fields(cls)}
    unknown = set(d) - names
    if unknown:
        raise ValueError(f"{cls.__name__}: unknown fields {sorted(unknown)}")
    return cls(**d)


def write_jsonl(path: str, records: Iterable) -> int:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    n = 0
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(to_dict(r), ensure_ascii=False) + "\n")
            n += 1
    return n


def append_jsonl(path: str, record) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(to_dict(record), ensure_ascii=False) + "\n")


def read_jsonl(path: str, cls: Type[T] | None = None) -> list:
    out = []
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                d = json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f"{path}:{i}: bad JSON: {e}") from e
            out.append(from_dict(cls, d) if cls else d)
    return out
