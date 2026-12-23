#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hybrid_pipeline.orchestrator import HybridReportPipeline
from hybrid_pipeline.schemas import PairInputAdapter
from hybrid_pipeline.settings import ProjectSettings
from hybrid_pipeline.utils import dump_json, load_yaml_or_json


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run the hybrid surrogate + XAI + LLM report pipeline.")
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--input", type=Path, required=True, help="YAML or JSON request payload.")
    p.add_argument("--output-md", type=Path, required=True)
    p.add_argument("--output-json", type=Path, required=False, default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    settings = ProjectSettings.from_yaml(args.config)
    pipeline = HybridReportPipeline(settings)
    payload = load_yaml_or_json(args.input)
    request = PairInputAdapter.validate_python(payload)
    response = pipeline.run(request)

    args.output_md.parent.mkdir(parents=True, exist_ok=True)
    args.output_md.write_text(response.markdown, encoding="utf-8")
    if args.output_json is not None:
        dump_json(args.output_json, response.model_dump())
    print(f"[OK] wrote {args.output_md}")
    if args.output_json is not None:
        print(f"[OK] wrote {args.output_json}")


if __name__ == "__main__":
    main()
