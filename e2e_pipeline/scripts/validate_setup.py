#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hybrid_pipeline.global_context import GlobalContextRuntime
from hybrid_pipeline.settings import ProjectSettings
from hybrid_pipeline.surrogate_runtime import SurrogateRuntime


def require_path(path: Path, label: str, *, directory: bool = False) -> None:
    if directory and not path.is_dir():
        raise FileNotFoundError(f"{label} directory not found: {path}")
    if not directory and not path.is_file():
        raise FileNotFoundError(f"{label} file not found: {path}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Validate paths and bootstrap the surrogate + global context stack.")
    p.add_argument("--config", type=Path, required=True)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    settings = ProjectSettings.from_yaml(args.config)
    require_path(settings.surrogate.codes_dir, "surrogate codes", directory=True)
    require_path(settings.surrogate.monomer_dir, "monomer input", directory=True)
    require_path(settings.surrogate.output_path, "surrogate target table")
    require_path(settings.surrogate.ckpt_path, "surrogate checkpoint")
    require_path(settings.global_context.background_json_path, "global XAI background")
    if settings.literature.enabled:
        require_path(settings.literature.corpus_jsonl, "literature corpus")
    surrogate = SurrogateRuntime(settings)
    global_ctx = GlobalContextRuntime(settings)

    summary = surrogate.bootstrap_summary()
    print("[OK] surrogate loaded")
    for key, value in summary.items():
        print(f"- {key}: {value}")
    print("[OK] global XAI background loaded")
    print(f"- metadata: {global_ctx.payload.get('metadata', {})}")
    print(f"- available global targets: {sorted(global_ctx.payload.get('global_top_features_by_target', {}).keys())}")


if __name__ == "__main__":
    main()
