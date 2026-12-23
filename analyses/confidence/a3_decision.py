"""Decision value against reference labels. Good pair = S1 class 2 and S1 oscillator strength in the lowest quarter of its partition."""
from common import *; import pandas as pd
ov = overlap(GREF); rows = []; yo = Z["yr"][:, OSC]; yc = Z["ym"][:, MN.index("S1_Character")] == 2; pc = Z["pm"][:, MN.index("S1_Character")].argmax(1) == 1
def orders(sel, s):
    C = conf(MC[s], ov); o, p = osc[sel], P2[sel]; u = np.exp(-(MC[s] / Z["tstd"]) / .5)[sel][:, CORE].mean(1); f, S = screen(sel, C); f2, _ = screen(sel, C, obj=(0, 1)); eps = 1e-3
    fu = front(np.c_[-o, p, u]); a, b, c, d = mm(o, False), mm(p, True), mm(u, True), mm(C[sel][:, CORE].mean(1), True)
    return {"framework (front, compromise score)": S + 10 * f, "compromise score without front": S, "oscillator strength only": -o, "class 2 predicted, then oscillator strength": -o + 10 * pc[sel], "property Pareto (2 objectives), equal weights": (a + b) / 2 + 10 * f2, "properties + dropout uncertainty Pareto": (.35 * a + .35 * b + .3 * c) + 10 * fu, "weighted geometric mean (properties)": ((a + eps) * (b + eps)) ** .5, "weighted geometric mean (properties + confidence)": (a + eps) ** .4 * (b + eps) ** .4 * (d + eps) ** .2, "confidence only": C[sel][:, CORE].mean(1)}
for part, sel in (("validation", val), ("test", test)):
    y, c = yo[sel], yc[sel]; q = np.quantile(y, .25); good = c & (y <= q); best = np.sort(np.where(c, y, np.inf)); n = sel.sum(); acc = {}
    for s in range(len(MC)):
        for k, v in orders(sel, s).items():
            i = np.argsort(-v, kind="stable"); acc.setdefault(k, []).append([x for K in (5, 10, 20, 50) for x in (good[i[:K]].mean(), c[i[:K]].mean(), y[i[:K]].mean(), y[i[:K]].mean() - best[:K].mean())])
    rows.append([part, "all pairs (random choice)"] + [x for K in (5, 10, 20, 50) for x in (good.mean(), c.mean(), y.mean(), y.mean() - best[:K].mean())])
    for k, v in acc.items(): rows.append([part, k] + list(np.mean(v, 0)))
    print(part, "n", n, "lowest-quarter limit %.4f" % q, "good pairs", int(good.sum()), "base rate %.3f" % good.mean())
D = pd.DataFrame(rows, columns=["part", "rule"] + [f"{m}@{K}" for K in (5, 10, 20, 50) for m in ("hit", "class2", "osc", "regret")]); D.to_csv(O / "a3_decision.csv", index=False)
print(D[["part", "rule"] + [f"{m}@{K}" for K in (5, 10, 20, 50) for m in ("hit", "osc")]].round(3).to_string(index=False))
# paired bootstrap over held-out monomers, validation, hit rate@20: framework minus simple rules
hv = set(range(76)); u = Z["pair"][val].astype(int); 
from collections import Counter
import sys; sys.path.insert(0, str(R.parent / "e2e_pipeline/surrogate/codes")); import loader as LD
df = LD.load_output_df(R.parent / "data/Output-data-v2.dat"); sp = LD.make_monomer_disjoint_split(df, .23, .02, 123); vm = sorted(int(x) for x in sp[3]["val_monomers"]); print("validation monomers", len(vm))
idx = np.where(val)[0]; mem = {m: np.where((u == m).any(1))[0] for m in vm}; rng = np.random.default_rng(1); O0 = orders(val, 0); base_ = "framework (front, compromise score)"; dif = {k: [] for k in O0 if k != base_}; g = (yc[val] & (yo[val] <= np.quantile(yo[val], .25)))
for _ in range(1000):
    j = np.unique(np.concatenate([mem[m] for m in rng.choice(vm, 11, replace=False)])); h = {k: g[j[np.argsort(-v[j], kind="stable")[:20]]].mean() for k, v in O0.items()}
    for k in dif: dif[k].append(h[base_] - h[k])
print("hit@20, framework minus rule, random 11 of the validation monomers (median, 5-95%)"); [print("  ", k, np.quantile(v, [.5, .05, .95]).round(2).tolist()) for k, v in dif.items()]
