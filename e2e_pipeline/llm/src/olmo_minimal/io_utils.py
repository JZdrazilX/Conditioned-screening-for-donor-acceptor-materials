from __future__ import annotations

import json
import logging
import os
import tempfile
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List

LOGGER = logging.getLogger(__name__)


def iter_jsonl_objects(path: str | Path) -> Iterator[Dict[str, Any]]:
    decoder = json.JSONDecoder()
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line_no, raw_line in enumerate(f, start=1):
            line = raw_line.strip()
            if not line:
                continue

            idx = 0
            n = len(line)
            found_any = False

            while idx < n:
                while idx < n and line[idx].isspace():
                    idx += 1
                if idx >= n:
                    break

                try:
                    obj, end = decoder.raw_decode(line, idx)
                    if isinstance(obj, dict):
                        yield obj
                        found_any = True
                    else:
                        LOGGER.warning(
                            "Skipping non-object JSON value at %s line %d offset %d: %r",
                            path,
                            line_no,
                            idx,
                            type(obj).__name__,
                        )
                    idx = end
                except json.JSONDecodeError:
                    next_obj = line.find("{", idx + 1)
                    if next_obj == -1:
                        break
                    idx = next_obj

            if not found_any:
                LOGGER.warning("No JSON object recovered from %s line %d; skipping line.", path, line_no)


def read_jsonl(path: str | Path) -> List[Dict[str, Any]]:
    return list(iter_jsonl_objects(path))


def write_jsonl(path: str | Path, rows: Iterable[Dict[str, Any]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    fd, tmp_name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
            for row in rows:
                if not isinstance(row, dict):
                    raise TypeError(f"write_jsonl expects dict rows, got {type(row).__name__}")
                payload = json.dumps(row, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
                f.write(payload)
                f.write("\n")
        os.replace(tmp_name, path)
    finally:
        if os.path.exists(tmp_name):
            os.remove(tmp_name)


def validate_jsonl(path: str | Path, max_bad_lines: int = 10) -> Dict[str, Any]:
    decoder = json.JSONDecoder()
    total_lines = 0
    recovered_objects = 0
    bad_lines: List[Dict[str, Any]] = []

    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line_no, raw_line in enumerate(f, start=1):
            total_lines += 1
            line = raw_line.strip()
            if not line:
                continue

            idx = 0
            n = len(line)
            line_objs = 0

            while idx < n:
                while idx < n and line[idx].isspace():
                    idx += 1
                if idx >= n:
                    break
                try:
                    obj, end = decoder.raw_decode(line, idx)
                    if isinstance(obj, dict):
                        recovered_objects += 1
                        line_objs += 1
                    idx = end
                except json.JSONDecodeError:
                    next_obj = line.find("{", idx + 1)
                    if next_obj == -1:
                        break
                    idx = next_obj

            if line_objs == 0 and len(bad_lines) < max_bad_lines:
                bad_lines.append({"line_no": line_no, "preview": line[:240]})

    return {
        "path": str(path),
        "total_lines": total_lines,
        "recovered_objects": recovered_objects,
        "bad_lines": bad_lines,
    }
