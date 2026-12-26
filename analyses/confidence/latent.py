"""Distance from each training pair to its nearest other training pair in the shared representation (scale for the latent-neighbour check)."""
import sys
from pathlib import Path
import numpy as np, torch, yaml
P = Path(__file__).resolve().parents[2]; R = P / "main_results"; CFGDIR = R / "screen"; C = P / "e2e_pipeline/surrogate/codes"; sys.path[:0] = [str(C)]
import xai_surrogate_utils as X
s = yaml.safe_load((R / "screen/config_used.yaml").read_text())["surrogate"]; torch.set_num_threads(3)
ctx = X.load_xai_context(codes_dir=C, monomer_dir=(CFGDIR / s["monomer_dir"]).resolve(), output_path=(CFGDIR / s["output_path"]).resolve(), ckpt_path=(CFGDIR / s["ckpt_path"]).resolve(), split="monomer_disjoint", val_frac=.23, test_frac=.02, seed=123, batch_size=128, num_workers=0, device=torch.device("cpu"))
ctx.model.eval(); e = np.asarray(X.build_train_embedding_index(ctx)["embedding"], float); d = np.sqrt(np.maximum(0, (e**2).sum(1)[:, None] + (e**2).sum(1)[None] - 2 * e @ e.T)); np.fill_diagonal(d, np.inf)
np.savez_compressed(R / "analyses/latent.npz", train_nn=d.min(1), train_median=np.array([np.median(r[np.isfinite(r)]) for r in d])); print("training pairs", len(e), "nearest distance quantiles", np.quantile(d.min(1), [0, .25, .5, .75, 1]).round(3))
