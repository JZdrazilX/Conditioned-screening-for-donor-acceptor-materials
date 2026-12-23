from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path
from typing import Any, Iterable, Sequence

import yaml


def ensure_python_paths(paths: Sequence[Path | str]) -> None:
    for path in paths:
        if path is None:
            continue
        p = str(path)
        if p and p not in sys.path:
            sys.path.insert(0, p)


def load_yaml_or_json(path: str | Path) -> Any:
    path = Path(path)
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".json":
        return json.loads(text)
    return yaml.safe_load(text)


def dump_json(path: str | Path, payload: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def clamp(value: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, value))


def exp_confidence_penalty(x: float, scale: float = 1.0) -> float:
    if scale <= 0:
        return 0.0
    return float(math.exp(-max(0.0, x) / scale))


def compact_text(text: str, max_chars: int = 500) -> str:
    text = re.sub(r"\s+", " ", text or "").strip()
    if len(text) <= max_chars:
        return text
    return text[: max(0, max_chars - 1)].rstrip() + "…"


def sentence_head(text: str, max_chars: int = 280) -> str:
    text = re.sub(r"\s+", " ", text or "").strip()
    if not text:
        return ""
    m = re.search(r"(?<=[.!?])\s", text)
    head = text[: m.start() + 1] if m else text
    return compact_text(head, max_chars=max_chars)


def rrf_fuse(rankings: Sequence[Sequence[int]], k: int = 60) -> list[int]:
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, idx in enumerate(ranking, start=1):
            scores[int(idx)] = scores.get(int(idx), 0.0) + 1.0 / float(k + rank)
    return [idx for idx, _ in sorted(scores.items(), key=lambda item: item[1], reverse=True)]


def extract_first_json_object(text: str) -> str:
    start = text.find("{")
    if start < 0:
        raise ValueError("No JSON object start found in model output.")
    depth = 0
    in_string = False
    escaped = False
    for i in range(start, len(text)):
        ch = text[i]
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start : i + 1]
    raise ValueError("Could not find a complete JSON object in model output.")


def stable_request_id(prefix: str = "case") -> str:
    import uuid

    return f"{prefix}_{uuid.uuid4().hex[:12]}"


def feature_overlap(local_names: Iterable[str], global_names: Iterable[str]) -> float:
    local_set = {str(x) for x in local_names if str(x)}
    global_set = {str(x) for x in global_names if str(x)}
    if not local_set:
        return 0.0
    return len(local_set & global_set) / float(len(local_set))
