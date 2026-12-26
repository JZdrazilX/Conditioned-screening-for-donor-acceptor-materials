#!/usr/bin/env bash
# usage: run_global.sh CKPT DATA OUT [SPLIT]   (val, default: validation pairs only; holdout: validation and test pairs)
set -euo pipefail
P=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd); C=$P/e2e_pipeline/surrogate/codes
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=3
python3 "$C"/pair_surrogate_xai_global_export.py --project-root "$(dirname "$C")" --monomer-dir "$P/data/Monomer_Inputs" --output-path "$2" --ckpt-path "$1" --analysis-split ${4:-val} --device cpu --num-workers 0 --out-dir "$3"
