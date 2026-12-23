from __future__ import annotations

import argparse
import logging
import re
from pathlib import Path
from typing import Any, Dict, List, Tuple

from olmo_minimal.io_utils import write_jsonl
from olmo_minimal.logging_utils import configure_logging

LOGGER = logging.getLogger(__name__)

CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")
SOFT_HYPHEN_RE = re.compile("\u00ad")
MULTISPACE_RE = re.compile(r"[ \t]+")
MULTIBLANK_RE = re.compile(r"\n{3,}")
PAGE_BREAK_TOKEN = "\n\n<!-- PAGE BREAK -->\n\n"


def normalize_text(text: str) -> str:
    text = text.replace("\r", "\n")
    text = SOFT_HYPHEN_RE.sub("", text)
    text = CONTROL_CHARS_RE.sub(" ", text)
    text = MULTISPACE_RE.sub(" ", text)
    text = MULTIBLANK_RE.sub("\n\n", text)
    return text.strip()


def quality_score(text: str) -> int:
    text = text or ""
    alnum = sum(ch.isalnum() for ch in text)
    lines = text.count("\n") + 1
    return alnum + min(lines * 3, 300)


def extract_docling(pdf_path: Path) -> Tuple[str, str, Dict[str, Any]]:
    from docling.document_converter import DocumentConverter

    converter = DocumentConverter()
    result = converter.convert(str(pdf_path))
    doc = result.document

    try:
        markdown = doc.export_to_markdown(page_break_placeholder=PAGE_BREAK_TOKEN)
    except TypeError:
        markdown = doc.export_to_markdown()

    try:
        text = doc.export_to_text(page_break_placeholder=PAGE_BREAK_TOKEN)
    except TypeError:
        text = doc.export_to_text()

    page_count = None
    try:
        pages = getattr(doc, "pages", None)
        if pages is not None:
            page_count = len(pages)
    except Exception:
        page_count = None

    meta = {"backend": "docling", "page_count": page_count}
    return normalize_text(text), normalize_text(markdown), meta


def extract_pymupdf4llm(pdf_path: Path) -> Tuple[str, str, Dict[str, Any]]:
    import pymupdf4llm

    markdown = pymupdf4llm.to_markdown(str(pdf_path))
    try:
        plain = pymupdf4llm.to_text(str(pdf_path))
    except Exception:
        plain = markdown

    page_count = None
    try:
        import fitz
        page_count = fitz.open(str(pdf_path)).page_count
    except Exception:
        page_count = None

    meta = {"backend": "pymupdf4llm", "page_count": page_count}
    return normalize_text(plain), normalize_text(markdown), meta


def extract_pypdf(pdf_path: Path) -> Tuple[str, str, Dict[str, Any]]:
    from pypdf import PdfReader

    reader = PdfReader(str(pdf_path))
    pages_txt: List[str] = []
    for page in reader.pages:
        try:
            txt = page.extract_text(extraction_mode="layout") or ""
        except TypeError:
            txt = page.extract_text() or ""
        pages_txt.append(normalize_text(txt))

    text = PAGE_BREAK_TOKEN.join(pages_txt)
    markdown = text
    meta = {"backend": "pypdf", "page_count": len(reader.pages)}
    return text, markdown, meta


def extract_auto(pdf_path: Path) -> Tuple[str, str, Dict[str, Any]]:
    errors: List[str] = []
    for name, fn in (("docling", extract_docling), ("pymupdf4llm", extract_pymupdf4llm), ("pypdf", extract_pypdf)):
        try:
            text, markdown, meta = fn(pdf_path)
            score = max(quality_score(text), quality_score(markdown))
            meta["quality_score"] = score
            if score > 200:
                return text, markdown, meta
            errors.append(f"{name}: low_quality(score={score})")
        except Exception as e:
            errors.append(f"{name}: {type(e).__name__}: {e}")
    raise RuntimeError("All extractors failed or produced low-quality output: " + " | ".join(errors))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--output-jsonl", required=True)
    parser.add_argument("--backend", default="auto", choices=["auto", "docling", "pymupdf4llm", "pypdf"])
    args = parser.parse_args()

    configure_logging()
    input_dir = Path(args.input_dir)
    pdf_paths = sorted(input_dir.glob("*.pdf"))
    if not pdf_paths:
        raise FileNotFoundError(f"No PDFs found in {input_dir}")

    out_rows: List[Dict[str, Any]] = []
    for pdf_path in pdf_paths:
        LOGGER.info("Extracting %s with backend=%s", pdf_path.name, args.backend)
        if args.backend == "auto":
            text, markdown, meta = extract_auto(pdf_path)
        elif args.backend == "docling":
            text, markdown, meta = extract_docling(pdf_path)
        elif args.backend == "pymupdf4llm":
            text, markdown, meta = extract_pymupdf4llm(pdf_path)
        else:
            text, markdown, meta = extract_pypdf(pdf_path)

        out_rows.append(
            {
                "source": pdf_path.name,
                "backend": meta.get("backend"),
                "page_count": meta.get("page_count"),
                "quality_score": meta.get("quality_score", quality_score(text)),
                "text": text,
                "markdown": markdown,
            }
        )

    write_jsonl(args.output_jsonl, out_rows)
    LOGGER.info("Wrote %d document records to %s", len(out_rows), args.output_jsonl)


if __name__ == "__main__":
    main()
