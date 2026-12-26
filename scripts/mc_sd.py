"""Dropout standard deviations of the 126 test pairs for independent seeds (16 passes each). They depend on the surrogate only, not on the global background.
usage: mc_sd.py SCREEN_DIR OUT.npz FIRST N"""
import sys
from pathlib import Path
import numpy as np, torch, yaml
P = Path(__file__).resolve().parents[1]; C = P / "e2e_pipeline/surrogate/codes"; sys.path[:0] = [str(C.parent), str(C)]
import xai_surrogate_utils as X
scr, out, s0, n = Path(sys.argv[1]), sys.argv[2], int(sys.argv[3]), int(sys.argv[4]); torch.set_num_threads(2)
s = yaml.safe_load((scr / "config_used.yaml").read_text())["surrogate"]
ctx = X.load_xai_context(codes_dir=C, monomer_dir=(scr / s["monomer_dir"]).resolve(), output_path=(scr / s["output_path"]).resolve(), ckpt_path=(scr / s["ckpt_path"]).resolve(),
    split="monomer_disjoint", val_frac=.23, test_frac=.02, seed=123, batch_size=126, num_workers=0, device=torch.device("cpu"))
b = X.move_batch(ctx, next(iter(ctx.bundle.test_loader)), ctx.device); keys = [f"d{a}_a{c}" for a, c in b["pair_idx"].tolist()]; D = []
ctx.model.eval()
with torch.no_grad(): pr = X.inverse_transform_reg(ctx, ctx.model(b["x"], b["A"], b["B"])["y_reg"]).numpy()
X._set_dropout_train_only(ctx.model, True)
for sd in range(s0, s0 + n):
    torch.manual_seed(1000 + sd)
    with torch.no_grad(): D.append(np.std(np.stack([X.inverse_transform_reg(ctx, ctx.model(b["x"], b["A"], b["B"])["y_reg"]).numpy() for _ in range(16)]), axis=0))
    print("seed", sd, flush=True)
np.savez_compressed(out, sd=np.stack(D), keys=np.array(keys), pred=pr, names=np.array(ctx.y_reg_cols), tstd=ctx.bundle.y_scaler.std_.numpy().ravel(), seeds=np.arange(s0, s0 + n))
