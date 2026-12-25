"""Load a TOML config and build backends. See configs/example.toml for every key."""
from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass

from nlpr import llm


@dataclass
class Endpoint:
    alias: str
    backend: object
    model: str


class Config:
    def __init__(self, path: str):
        self.config_path = os.path.abspath(path)
        with open(path, "rb") as f:
            self.raw = tomllib.load(f)
        self.base = os.path.dirname(os.path.dirname(self.config_path))  # project dir (configs/..)
        p = self.raw["project"]
        self.domain = p.get("domain", "")
        self.seed = int(p.get("seed", 0))
        self.run_dir = self._abs(p["run_dir"])
        self.data_dir = self._abs(p.get("data_dir", "data"))
        self.results_dir = self._abs(p.get("results_dir", "results"))
        self.cache = bool(p.get("cache", True))
        self._backends: dict = {}

    def _abs(self, rel: str) -> str:
        return rel if os.path.isabs(rel) else os.path.join(self.base, rel)

    def path(self, name: str) -> str:
        return os.path.join(self.run_dir, name)

    def backend(self, name: str):
        if name not in self._backends:
            spec = self.raw["backends"][name]
            if spec["type"] == "mock":
                from .mock import mock_fn
                b = llm.MockBackend(mock_fn)
            elif spec["type"] == "openai":
                b = llm.OpenAICompatibleBackend(spec["base_url"], spec.get("api_key_env", ""))
            else:
                raise ValueError(f"unknown backend type {spec['type']}")
            if self.cache:
                b = llm.CachedBackend(b, os.path.join(self.run_dir, "cache", f"{name}.jsonl"))
            self._backends[name] = b
        return self._backends[name]

    def endpoints(self, section: str) -> list[Endpoint]:
        out = []
        for alias, spec in self.raw.get(section, {}).items():
            out.append(Endpoint(alias, self.backend(spec["backend"]), spec["model"]))
        return out

    def endpoint(self, section: str, alias: str) -> Endpoint:
        spec = self.raw[section][alias]
        return Endpoint(alias, self.backend(spec["backend"]), spec["model"])

    def get(self, section: str, key: str, default=None):
        return self.raw.get(section, {}).get(key, default)

    def real_calls(self) -> int:
        return sum(getattr(b, "calls", 0) for b in self._backends.values())
