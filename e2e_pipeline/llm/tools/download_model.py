from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from huggingface_hub import snapshot_download

from olmo_minimal.logging_utils import configure_logging

LOGGER = logging.getLogger(__name__)

def patch_olmo_rope_config(config_path: Path) -> None:
    if not config_path.exists():
        return
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    changed = False
    rope = cfg.get("rope_parameters")
    if isinstance(rope, dict):
        for key in ("beta_fast", "beta_slow"):
            if key in rope and isinstance(rope[key], int):
                rope[key] = float(rope[key])
                changed = True
    if changed:
        with open(config_path, "w", encoding="utf-8") as f:
            json.dump(cfg, f, indent=2)
            f.write("\n")
        LOGGER.info("Patched rope_parameters in %s", config_path)

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    configure_logging()
    out = snapshot_download(repo_id=args.model_id, local_dir=args.output_dir)
    patch_olmo_rope_config(Path(args.output_dir) / "config.json")
    LOGGER.info("Model downloaded to %s", out)

if __name__ == "__main__":
    main()
