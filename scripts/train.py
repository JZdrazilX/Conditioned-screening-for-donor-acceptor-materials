"""Train the surrogate with the settings of the paper (configs/train_DFT_N.json). Extra arguments override them, e.g. --epochs 5 --run-name test"""
import json, os, subprocess, sys
from pathlib import Path
P = Path(__file__).resolve().parents[1]
cfg = json.loads((P / "configs/train_DFT_N.json").read_text()); args = []
for k, v in cfg.items():
    if isinstance(v, bool): args.append(f"--{k}" if v else f"--no-{k}")
    else: args += [f"--{k.replace('_', '-')}", str(P / v) if k in ("save_dir", "monomer_dir", "output_path") else str(v)]
codes = P / "e2e_pipeline/surrogate/codes"
sys.exit(subprocess.call([sys.executable, str(codes / "train_surrogate.py"), *args, *sys.argv[1:]], cwd=codes, env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}))
