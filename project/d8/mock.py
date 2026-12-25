"""Deterministic fake model used by configs/mock.toml and the tests. Never used for results."""
import hashlib
import json
import re


def _h(*parts) -> int:
    return int(hashlib.md5("|".join(parts).encode()).hexdigest(), 16)


def mock_fn(messages, model):
    system = messages[0]["content"]
    user = messages[-1]["content"]
    task = re.search(r"\[TASK:(\w+)\]", system).group(1)
    quality = _h(model) % 3  # pretend some models are better
    if task == "generate":
        return f"[{model}] answer (quality {quality}) to: {user[:40]}"
    if task == "rubric_gen":
        return json.dumps([{"text": f"auto criterion {i} for {user[10:30]}", "weight": 1 + i, "ctype": t}
                           for i, t in enumerate(["presence", "accuracy", "style"])])
    if task == "holistic":
        q = int(re.search(r"quality (\d)", user).group(1)) if "quality" in user else 1
        return json.dumps({"score": 3 + 3 * q - (_h(model, user) % 2), "rationale": "mock"})
    if task == "criterion":
        q = int(re.search(r"quality (\d)", user).group(1)) if "quality" in user else 1
        yes = (_h(model, user) % 4) < q + 1
        return json.dumps({"label": "yes" if yes else "no", "quote": "", "rationale": "mock"})
    raise ValueError(task)
