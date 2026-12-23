"""All parts of the confidence score for the 1,069 holdout pairs (validation + test), model DFT_N, unmodified project formulas.
Graph embeddings do not depend on the descriptors, so they are cached for integrated gradients. usage: features.py det|mc SEED0 NSEEDS"""
import json, math, sys
from pathlib import Path
import numpy as np, torch, yaml
P = Path(__file__).resolve().parents[2]; R = P / "results"; C = P / "e2e_pipeline/surrogate/codes"; sys.path[:0] = [str(C)]
import xai_surrogate_utils as X
O = Path(__file__).parent; torch.set_num_threads(3)
s = yaml.safe_load((R / "screen/config_used.yaml").read_text())["surrogate"]
ctx = X.load_xai_context(codes_dir=C, monomer_dir=(R / "screen" / s["monomer_dir"]).resolve(), output_path=(R / "screen" / s["output_path"]).resolve(), ckpt_path=(R / "screen" / s["ckpt_path"]).resolve(), split="monomer_disjoint", val_frac=.23, test_frac=.02, seed=123, batch_size=128, num_workers=0, device=torch.device("cpu"))
m = ctx.model.eval(); B = [(k, X.move_batch(ctx, b, ctx.device)) for k, l in (("val", ctx.bundle.val_loader), ("test", ctx.bundle.test_loader)) for b in l]
if sys.argv[1] == "mc":
    s0, n = int(sys.argv[2]), int(sys.argv[3]); X._set_dropout_train_only(m, True); D = []
    for sd in range(s0, s0 + n):
        torch.manual_seed(1000 + sd); row = []
        with torch.no_grad():
            for _, b in B:
                Y = np.stack([X.inverse_transform_reg(ctx, m(b["x"], b["A"], b["B"])["y_reg"]).numpy() for _ in range(16)]); row.append(np.stack([Y.std(0), Y.mean(0)], -1))
        D.append(np.concatenate(row)); print("seed", sd, flush=True)
    np.savez_compressed(O / f"mc_{s0}.npz", std=np.stack(D)[..., 0], mean=np.stack(D)[..., 1]); sys.exit()
specs = X.build_target_specs(ctx); out = {k: [] for k in ("split", "pair", "reg", "pm", "pb", "yr", "ym", "yb", "ood", "z")}; IG = []
ti = X.build_train_embedding_index(ctx); enc = m._encode_graph_pair
for k, b in B:
    with torch.no_grad():
        o = m(b["x"], b["A"], b["B"]); z = X.encode_shared(ctx, b).numpy(); hg = enc(b["A"], b["B"])
    out["split"] += [k] * len(z); out["pair"].append(b["pair_idx"].numpy()); out["reg"].append(X.inverse_transform_reg(ctx, o["y_reg"]).numpy()); out["pm"].append(torch.softmax(o["y_cls_multi_logits"], -1).numpy()); out["pb"].append(torch.sigmoid(o["y_cls_bin_logits"]).numpy())
    out["yr"].append(X.inverse_transform_reg(ctx, b["y_reg"]).numpy()); out["ym"].append(b["y_cls_multi"].numpy()); out["yb"].append(b["y_cls_bin"].numpy()); out["z"].append(z)
    d = np.sqrt(((ti["embedding"][None] - z[:, None]) ** 2).sum(-1)); out["ood"].append(np.c_[d.min(1), np.median(d, 1), np.quantile(d, .9, axis=1)])
    m._encode_graph_pair = lambda A, Bb, hg=hg: hg.repeat(cur, 1)      # noqa: F821
    ig = []
    for sp in specs:
        def f(x, sp=sp):
            global cur; cur = x.shape[0] // hg.shape[0]; r = m(x, b["A"], b["B"])
            return r["y_reg"][:, sp.idx] if sp.kind == "reg" else (r["y_cls_bin_logits"][:, sp.idx] if sp.kind == "bin" else r["y_cls_multi_logits"][:, sp.idx].max(-1).values)
        class F(torch.nn.Module):
            def forward(self, x): return f(x)
        ig.append(X.integrated_gradients(F(), b["x"], n_steps=64, step_chunk_size=8).detach().numpy())
    IG.append(np.stack(ig, 1)); m._encode_graph_pair = enc; print(k, len(z), flush=True)
np.savez_compressed(O / "det.npz", split=np.array(out.pop("split")), ig=np.concatenate(IG).astype("float32"), names=np.array([x.name for x in specs]), feats=np.array(ctx.feature_names), tstd=ctx.bundle.y_scaler.std_.numpy().ravel(), train_n=len(ti["embedding"]), **{k: np.concatenate(v) for k, v in out.items()})
