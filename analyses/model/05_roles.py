"""Role assignment: is side A the donor by vacuum frontier orbitals, how close are the calls, and what happens when A and B are swapped at the input."""
from common import *
import json
g = lambda s, c: M.loc[df[f"Mol_{s}_idx"], c].to_numpy(float); H, U = "HOMO(QM,{})", "LUMO(QM,{})"; d = df[["Mol_A_idx", "Mol_B_idx"]].copy(); part = np.empty(len(df), object)
for n, i in zip(("train", "val", "test"), split()[:3]): part[i] = n
d["partition"] = part
for ph in ("vac", "dcm"):
    d[f"dHOMO_{ph}"] = g("A", H.format(ph)) - g("B", H.format(ph)); d[f"dLUMO_{ph}"] = g("A", U.format(ph)) - g("B", U.format(ph))
    d[f"dIP_{ph}"] = g("B", f"IP(QM,{ph})") - g("A", f"IP(QM,{ph})"); d[f"dEA_{ph}"] = g("B", f"EA(QM,{ph})") - g("A", f"EA(QM,{ph})")   # >0: A easier to oxidise / B easier to reduce
for ph in ("vac", "dcm"): d[f"dMID_{ph}"] = (d[f"dHOMO_{ph}"] + d[f"dLUMO_{ph}"]) / 2   # >0 means LUMO_B-HOMO_A < LUMO_A-HOMO_B, i.e. A->B charge transfer has the smaller orbital gap
d.round(4).to_csv("roles_pair_gaps.csv", index=False)
print("A higher than B (share of 2440):", {c: round((d[c] > 0).mean(), 4) for c in d if c[0] == "d"}); print("exact zeros", {c: int((d[c] == 0).sum()) for c in d if c[0] == "d"})
print("mid-gap (HOMO+LUMO)/2 higher on A, vac:", ((d.dHOMO_vac + d.dLUMO_vac) > 0).mean(), "| both HOMO and LUMO higher on A, vac:", ((d.dHOMO_vac > 0) & (d.dLUMO_vac > 0)).mean())
print(d[[c for c in d if c[0] == "d"]].describe(percentiles=[.05, .25, .5, .75, .95]).round(3).T.to_string())
ho = d.partition != "train"; r = []
for c in ("dHOMO_vac", "dLUMO_vac", "dMID_vac", "dHOMO_dcm", "dLUMO_dcm", "dMID_dcm"):
    for t in (.05, .1, .2): r.append(dict(quantity=c, criterion=f"|gap|<{t} eV", all_pairs=int((abs(d[c]) < t).sum()), all_share=round((abs(d[c]) < t).mean(), 4), holdout=int((abs(d[c][ho]) < t).sum()), test=int((abs(d[c][d.partition == "test"]) < t).sum())))
for a, b in (("dHOMO_vac", "dHOMO_dcm"), ("dLUMO_vac", "dLUMO_dcm"), ("dMID_vac", "dMID_dcm")): f = np.sign(d[a]) != np.sign(d[b]); r.append(dict(quantity=a[:5], criterion="order differs vac vs dcm", all_pairs=int(f.sum()), all_share=round(f.mean(), 4), holdout=int(f[ho].sum()), test=int(f[d.partition == "test"].sum())))
f = np.sign(d.dHOMO_vac) != np.sign(d.dLUMO_vac); r.append(dict(quantity="HOMO vs LUMO, vac", criterion="HOMO and LUMO orderings disagree", all_pairs=int(f.sum()), all_share=round(f.mean(), 4), holdout=int(f[ho].sum()), test=int(f[d.partition == "test"].sum())))
G = pd.DataFrame(r); G.to_csv("roles_gap_counts.csv", index=False); print(G.to_string(index=False))
# input swap
p = pd.read_csv("surrogate_predictions.csv").merge(d, left_on=["A", "B"], right_on=["Mol_A_idx", "Mol_B_idx"], suffixes=("", "_d")); h = p[p.partition != "train"]; sdv = {t: p.loc[p.partition == "train", "y|" + t].std(ddof=0) for t in REG}
fl = np.sign(h.dHOMO_vac) != np.sign(h.dHOMO_dcm)
S = {"all holdout": h, "holdout |dMID vac|<0.1": h[h.dMID_vac.abs() < .1], "holdout |dMID vac|<0.2": h[h.dMID_vac.abs() < .2], "holdout |dHOMO vac|<0.05": h[h.dHOMO_vac.abs() < .05], "holdout |dHOMO vac|<0.1": h[h.dHOMO_vac.abs() < .1], "holdout |dHOMO vac|<0.2": h[h.dHOMO_vac.abs() < .2], "holdout HOMO order flips in dcm": h[fl], "holdout 0.2-0.5": h[h.dHOMO_vac.abs().between(.2, .5)], "holdout >=0.5": h[h.dHOMO_vac.abs() >= .5], "test all": h[h.partition == "test"], "test |dHOMO vac|<0.2": h[(h.partition == "test") & (h.dHOMO_vac.abs() < .2)]}
o = []
for n, q in S.items():
    if not len(q): print("empty", n); continue
    for t in REG: y, a, b = q["y|" + t], q["p|" + t], q["s|" + t]; o.append(dict(subset=n, n=len(q), endpoint=t, unit=UNIT[t], original=abs(a - y).mean(), swapped=abs(b - y).mean(), mean_abs_change=abs(a - b).mean(), change_over_train_SD=abs(a - b).mean() / sdv[t], metric="MAE"))
    for t in CLS: y, a, b = q["y|" + t], q["p|" + t], q["s|" + t]; o.append(dict(subset=n, n=len(q), endpoint=t, unit="", original=(a == y).mean(), swapped=(b == y).mean(), mean_abs_change=(a != b).mean(), metric="accuracy (change = share of labels that differ)"))
W = pd.DataFrame(o).round(4); W.to_csv("roles_swap_test.csv", index=False)
for n in S:
    w = W[W.subset == n]
    if len(w): a = w[w.metric == "MAE"]; c = w[w.metric != "MAE"]; print(f"{n:34s} n={w.n.iloc[0]:4d} mean MAE {a.original.mean():.4f}->{a.swapped.mean():.4f} change/SD {a.change_over_train_SD.mean():.3f} | mean acc {c.original.mean():.3f}->{c.swapped.mean():.3f} labels changed {c.mean_abs_change.mean():.3f}")
print(W[W.subset.isin(["all holdout", "holdout |dHOMO vac|<0.1"])].drop(columns="metric").to_string(index=False))

# are the 410 absent pairs the near-degenerate ones?
import itertools
have = {tuple(sorted(t)) for t in zip(df.Mol_A_idx, df.Mol_B_idx)}; q = (M["HOMO(QM,vac)"] + M["LUMO(QM,vac)"]) / 2
ab = [t for t in itertools.combinations(range(76), 2) if t not in have]; ga = np.array([abs(q[i] - q[j]) for i, j in ab]); gp = d.dMID_vac.abs()
print("absent pairs", len(ab), "median |dMID| %.3f share <0.1 %.3f <0.2 %.3f" % (np.median(ga), (ga < .1).mean(), (ga < .2).mean()), "| present median %.3f share <0.1 %.3f <0.2 %.3f" % (np.median(gp), (gp < .1).mean(), (gp < .2).mean()))
