#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hybrid_pipeline.literature_retriever import LocalHybridRetriever
from hybrid_pipeline.settings import ProjectSettings


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build the dense embedding cache for literature retrieval.")
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--force", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    settings = ProjectSettings.from_yaml(args.config)
    retriever = LocalHybridRetriever(settings)
    cache_path = retriever.build_dense_cache(force=args.force)
    if cache_path is None:
        print("[OK] no dense cache requested by config")
    else:
        print(f"[OK] wrote {cache_path}")


if __name__ == "__main__":
    main()
