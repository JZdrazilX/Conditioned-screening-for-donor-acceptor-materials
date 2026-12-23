"""Local explanation record and panels of Figure 2: runs notebooks/local_xai.ipynb for one pair on the CPU."""
import argparse, json, re, sys
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import torch
P = Path(__file__).resolve().parents[1]
a = argparse.ArgumentParser()
for k in ("ckpt", "data", "out"): a.add_argument(f"--{k}", type=Path, required=True)
a.add_argument("--seed", type=int, default=123); a.add_argument("--pair", type=int, nargs=2, default=[3, 5]); a = a.parse_args(); QA, QB = a.pair
torch.set_num_threads(2); torch.manual_seed(a.seed)
a.out.mkdir(parents=True, exist_ok=True)
nb = json.loads((P / "notebooks/local_xai.ipynb").read_text())
src = "\n\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
src = re.sub(r"^%.*$", "", src, flags=re.M)
def sub(pat, new):
    global src
    src, n = re.subn(pat, lambda m: new, src, flags=re.M)
    assert n == 1, (pat, n)
sub(r"^PROJECT_ROOT = .*$", f"PROJECT_ROOT = Path({str(P / 'e2e_pipeline/surrogate')!r})")
sub(r"^CKPT_PATH = .*$", f"CKPT_PATH = Path({str(a.ckpt.resolve())!r})")
sub(r"^QUERY_A = \d+$", f"QUERY_A = {QA}"); sub(r"^QUERY_B = \d+$", f"QUERY_B = {QB}"); sub(r"^EXPECTED_QUERY = .*$", f"EXPECTED_QUERY = ({QA}, {QB})")
sub(r"^NUM_WORKERS = .*$", "NUM_WORKERS = 0")
sub(r'^DEVICE = .*$', 'DEVICE = "cpu"')
sub(r"^OUT_JSON = .*$", f"OUT_JSON = Path({str((a.out / f'local_xai_bundle_A{QA}_B{QB}.json').resolve())!r})")
sub(r"^FIGURE_OUT_DIR = .*$", f"FIGURE_OUT_DIR = Path({str(a.out.resolve())!r})")
sub(r"^MONOMER_DIR = .*$", f"MONOMER_DIR = Path({str(P / 'data/Monomer_Inputs')!r})")
sub(r"^OUTPUT_PATH = .*$", f"OUTPUT_PATH = Path({str(a.data.resolve())!r})")
exec(compile(src, "local_xai.ipynb", "exec"), {"__name__": "__main__"})
