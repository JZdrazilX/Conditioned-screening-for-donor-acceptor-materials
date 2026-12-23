from __future__ import annotations

import argparse
import hashlib
import logging
import re
from typing import Dict, List

from olmo_minimal.io_utils import read_jsonl, write_jsonl
from olmo_minimal.logging_utils import configure_logging

LOGGER = logging.getLogger(__name__)

REFERENCE_PATTERNS = [r"(?im)^references\s*$", r"(?im)^bibliography\s*$"]
TABLE_PATTERNS = [r"(?im)^\s*table\s+\d+", r"(?im)^\s*fig(?:ure)?\s+\d+"]
MULTISPACE_RE = re.compile(r"[ \t]+")
MULTIBLANK_RE = re.compile(r"\n{3,}")
PAGE_BREAK_RE = re.compile(r"(?im)^\s*<!-- PAGE BREAK -->\s*$")


def clean_text(text: str, remove_references: bool, remove_tables: bool) -> str:
    text = text.replace("\x00", " ").replace("\u0001", " ")
    text = text.replace("\r", "\n")
    text = MULTISPACE_RE.sub(" ", text)
    text = MULTIBLANK_RE.sub("\n\n", text)

    if remove_references:
        for pat in REFERENCE_PATTERNS:
            match = re.search(pat, text)
            if match:
                text = text[:match.start()].strip()
                break

    if remove_tables:
        kept_lines = []
        for line in text.splitlines():
            if any(re.search(p, line) for p in TABLE_PATTERNS):
                continue
            kept_lines.append(line)
        text = "\n".join(kept_lines)

    return text.strip()


def split_markdown_blocks(text: str) -> List[str]:
    blocks: List[str] = []
    current: List[str] = []

    for line in text.splitlines():
        if PAGE_BREAK_RE.match(line):
            if current:
                blocks.append("\n".join(current).strip())
                current = []
            continue

        if line.startswith("# "):
            if current:
                blocks.append("\n".join(current).strip())
                current = []
            current.append(line)
            continue

        if not line.strip():
            if current:
                current.append("")
            continue

        current.append(line)

    if current:
        blocks.append("\n".join(current).strip())

    return [b for b in blocks if b]


def pack_blocks(blocks: List[str], chars_per_chunk: int, chunk_overlap: int, min_chars: int) -> List[str]:
    chunks: List[str] = []
    current = ""

    for block in blocks:
        block = block.strip()
        if not block:
            continue

        candidate = (current + "\n\n" + block).strip() if current else block
        if len(candidate) <= chars_per_chunk:
            current = candidate
        else:
            if current and len(current) >= min_chars:
                chunks.append(current)
            current = block

    if current and len(current) >= min_chars:
        chunks.append(current)

    if not chunk_overlap or len(chunks) < 2:
        return chunks

    overlapped: List[str] = []
    for i, chunk in enumerate(chunks):
        if i == 0:
            overlapped.append(chunk)
            continue
        prev_tail = chunks[i - 1][-chunk_overlap:].strip()
        merged = (prev_tail + "\n\n" + chunk).strip() if prev_tail else chunk
        overlapped.append(merged)

    return overlapped


def select_source_text(row: Dict[str, object]) -> str:
    markdown = str(row.get("markdown", "") or "").strip()
    text = str(row.get("text", "") or "").strip()
    return markdown if markdown else text


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-jsonl", required=True)
    parser.add_argument("--output-jsonl", required=True)
    parser.add_argument("--chars-per-chunk", type=int, default=1800)
    parser.add_argument("--chunk-overlap", type=int, default=200)
    parser.add_argument("--min-chars", type=int, default=400)
    parser.add_argument("--remove-references", action="store_true")
    parser.add_argument("--remove-tables", action="store_true")
    args = parser.parse_args()

    configure_logging()
    rows = read_jsonl(args.input_jsonl)

    out_rows: List[Dict[str, object]] = []
    seen_hashes = set()

    for row in rows:
        source_text = select_source_text(row)
        if not source_text:
            continue

        cleaned = clean_text(source_text, args.remove_references, args.remove_tables)
        if len(cleaned) < args.min_chars:
            continue

        blocks = split_markdown_blocks(cleaned)
        if not blocks:
            blocks = [cleaned]

        chunks = pack_blocks(blocks, args.chars_per_chunk, args.chunk_overlap, args.min_chars)

        for idx, chunk in enumerate(chunks):
            if len(chunk) < args.min_chars:
                continue
            sha = hashlib.sha256(chunk.encode("utf-8")).hexdigest()
            if sha in seen_hashes:
                continue
            seen_hashes.add(sha)
            out_rows.append(
                {
                    "text": chunk,
                    "chunk_id": f"{row.get('source', 'unknown')}::c{idx}",
                    "source": row.get("source", "unknown"),
                    "backend": row.get("backend", "unknown"),
                    "page_count": row.get("page_count", 0),
                    "sha256": sha,
                }
            )

    write_jsonl(args.output_jsonl, out_rows)
    LOGGER.info("Wrote %d unique chunks to %s", len(out_rows), args.output_jsonl)


if __name__ == "__main__":
    main()
