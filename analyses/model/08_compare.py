"""Collect baselines and the surrogate: principal split (seed 123) with node bootstrap, and the two completed extra monomer-disjoint splits (seeds 1 and 2)."""
from common import *
import glob
tr, va, te, m = split(); sd = df[REG].iloc[tr].std(ddof=0); lab = df.set_index(["Mol_A_idx", "Mol_B_idx"])
def load(f): p = pd.read_csv(f); y = lab.loc[list(zip(p.A, p.B))].reset_index(drop=True); return p, y
S = pd.read_csv("surrogate_predictions.csv"); S = S[S.partition != "train"].reset_index(drop=True); S["model"] = "neural surrogate DFT_N"; S["seed"] = 123
# splits 1 and 2 are the only complete extra splits; the run was stopped during split 3, whose files are not used
F = [(S, lab.loc[list(zip(S.A, S.B))].reset_index(drop=True))] + [load(f) for x in (123, 1, 2) for f in sorted(glob.glob(f"baseline_preds/s{x}_*.csv"))]; ep, su = [], []
for p, y in F:
    s = int(p.seed[0]); t0, _, _, mm = split(s); sds = df[REG].iloc[t0].std(ddof=0); U = set(mm["val_monomers"]) | set(mm["test_monomers"]); un = p.A.isin(U).astype(int) + p.B.isin(U).astype(int); hc = "p|S1_Character" in p
    for k, q in {"val": p.partition == "val", "test": p.partition == "test", "holdout": p.partition != "x", "holdout_two_unseen": un == 2}.items():
        q = q.to_numpy(); r = {t: reg_metrics(y[t].to_numpy(float)[q], p["p|" + t].to_numpy(float)[q]) for t in REG}; c = {t: cls_metrics(y[t].to_numpy(int)[q], p["p|" + t].to_numpy(int)[q]) for t in CLS} if hc else {}
        ep += [dict(seed=s, model=p.model[0], partition=k, n=int(q.sum()), endpoint=t, unit=UNIT[t], **v) for t, v in r.items()] + [dict(seed=s, model=p.model[0], partition=k, n=int(q.sum()), endpoint=t, **v) for t, v in c.items()]
        su.append(dict(seed=s, model=p.model[0], partition=k, n=int(q.sum()), mean_MAE=np.mean([v["MAE"] for v in r.values()]), mean_MAE_over_SD=np.mean([r[t]["MAE"] / sds[t] for t in REG]), mean_R2=np.mean([v["R2"] for v in r.values()]), **({"mean_" + z: np.mean([v[z] for v in c.values()]) for z in ("accuracy", "balanced_accuracy", "macro_F1")} if hc else {})))
E_ = pd.DataFrame(ep).round(4); E_.to_csv("baselines_per_endpoint_all_splits.csv", index=False); U_ = pd.DataFrame(su); U_.round(4).to_csv("baselines_summary_all_splits.csv", index=False)
a = U_[U_.seed == 123].sort_values(["partition", "mean_MAE"]).round(3); a.to_csv("baselines_paper_split.csv", index=False); print(a.drop(columns="seed").to_string(index=False))
e = E_[E_.seed == 123]
for k in ("val", "test", "holdout"):
    print("\nMAE", k); print(e[(e.partition == k) & e.MAE.notna()].pivot(index="model", columns="endpoint", values="MAE")[REG].round(3).to_string())
    for z in ("accuracy", "balanced_accuracy", "macro_F1"): print(z, k); print(e[(e.partition == k) & e.accuracy.notna()].pivot(index="model", columns="endpoint", values=z)[CLS].round(3).to_string())
# node (pigeonhole) bootstrap of the paired difference surrogate - baseline: monomers resampled with replacement, pair weight = product of its two counts
rng = np.random.default_rng(0); W = np.array([np.bincount(rng.integers(0, 76, 76), minlength=76) for _ in range(4000)]); B = []
p0, y0 = F[0]
for p, y in F[1:]:
    if p.seed[0] != 123 or p.model[0].startswith("training"): continue
    assert (p.A.values == p0.A.values).all() and (p.B.values == p0.B.values).all()
    dr = np.mean([(abs(p0["p|" + t] - y0[t]) - abs(p["p|" + t] - y0[t])).to_numpy() for t in REG], axis=0); drs = np.mean([((abs(p0["p|" + t] - y0[t]) - abs(p["p|" + t] - y0[t])) / sd[t]).to_numpy() for t in REG], axis=0)
    D = {"mean MAE": dr, "mean MAE/SD": drs}
    if "p|S1_Character" in p: D["mean accuracy (sign reversed: >0 = baseline better)"] = np.mean([(p["p|" + t] == y0[t]).astype(float).to_numpy() - (p0["p|" + t] == y0[t]).astype(float).to_numpy() for t in CLS], axis=0)
    for k in ("val", "test"):
        q = (p.partition == k).to_numpy(); w = W[:, p.A[q]] * W[:, p.B[q]]; w = w[w.sum(1) > 0]
        for n, d in D.items(): b = (w @ d[q]) / w.sum(1); lo, hi = np.percentile(b, [2.5, 97.5]); B.append(dict(model=p.model[0], partition=k, quantity=n, surrogate_minus_baseline=d[q].mean(), ci95_low=lo, ci95_high=hi))
B = pd.DataFrame(B).round(4); B.to_csv("baselines_bootstrap_vs_surrogate.csv", index=False); print(B[B.quantity != "mean MAE/SD"].to_string(index=False))
# split-to-split variation of cheap baselines
o = U_[U_.seed != 123]; print("seeds", sorted(o.seed.unique()))
if len(o):
    z = ["mean_MAE", "mean_MAE_over_SD", "mean_accuracy", "mean_balanced_accuracy", "mean_macro_F1"]; g = o.groupby(["partition", "model"])[z].agg(["mean", "std", "min", "max"]).round(3); g.columns = ["_".join(c) for c in g.columns]; g["n_splits"] = o.groupby(["partition", "model"]).seed.nunique(); g.reset_index().to_csv("baselines_split_variation.csv", index=False); print(g[[c for c in g if c.endswith(("_mean", "_std")) and "SD_" not in c] + ["n_splits"]].to_string())
    print(o[o.model.str.startswith("ExtraTrees (80 descriptors)") & (o.partition != "holdout_two_unseen")].pivot(index="seed", columns="partition", values=["n", "mean_MAE", "mean_accuracy"]).round(3).to_string())
    q = E_[(E_.seed != 123) & (E_.partition == "holdout") & (E_.model == "ExtraTrees (80 descriptors)")]; qq = q.groupby("endpoint")[["MAE", "R2", "accuracy", "balanced_accuracy", "macro_F1"]].agg(["mean", "std"]).round(3).loc[[*REG, *CLS]]; qq.columns = ["_".join(c) for c in qq.columns]; qq.reset_index().to_csv("baselines_split_variation_ExtraTrees_per_endpoint.csv", index=False); print(qq.to_string())
