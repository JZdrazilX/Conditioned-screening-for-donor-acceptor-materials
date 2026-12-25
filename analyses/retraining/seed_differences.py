"""What changes between training seeds: objectives, d3_a5, and a consensus over five surrogates."""
import itertools, numpy as np, pandas as pd
from summary import *
S = ["published"] + [f"full_s{i}" for i in range(124, 128)]; R = [Run(n) for n in S]; m = R[0].sel["test"]; ids = R[0].pairs[m]; i5 = list(ids).index("d3_a5")
def obj(r, k, part="test"):
    m = r.sel[part]; b = np.c_[.75 * np.exp(-(r.MC[k] / r.Z["tstd"]) / .5), r.Z["pm"].max(2), np.abs(r.Z["pb"] - .5) * 2]; C = (.45 * b + .25 * r.ood[:, None] + .20 * r.ov)[m]; return np.c_[r.osc[m], r.P2[m], C[:, r.core].mean(1), (C < .5).sum(1)]
O5 = {p: np.array([np.mean([obj(r, k, p) for k in range(10)], 0) for r in R]) for p in ("val", "test")}
yo, yc = R[0].yo[m], R[0].yc[m]; print("d3_a5 reference: f =", yo[i5], "class 2:", yc[i5], "percentile of f %.2f" % (yo < yo[i5]).mean(), "| cutoff lowest quarter", np.quantile(yo, .25).round(4))
for n, o in zip(S, O5["test"]): print(n, "d3_a5: f %.3f (rank %d) P2 %.2f core %.3f (rank %d) low %.1f" % (o[i5, 0], (o[:, 0] < o[i5, 0]).sum() + 1, o[i5, 1], o[i5, 2], (o[:, 2] > o[i5, 2]).sum() + 1, o[i5, 3]))
for j, n in enumerate(("oscillator strength", "class-2 score", "core confidence", "low count")): print(n, "rho between seeds", np.mean([pd.Series(a[:, j]).corr(pd.Series(b[:, j]), method="spearman") for a, b in itertools.combinations(O5["test"], 2)]).round(2))
top = [set(ids[np.argsort(-R[a].screen("test", 0)[2]["framework"])[:20]]) for a in range(5)]
def score(M): return .35 * mm(M[:, 0], False) + .35 * mm(M[:, 1], True) + .20 * mm(M[:, 2], True) + .10 * mm(M[:, 3], False)
for p in ("test", "val"):
    mm_ = R[0].sel[p]; y, c = R[0].yo[mm_], R[0].yc[mm_]; good = c & (y <= np.quantile(y, .25)); idp = R[0].pairs[mm_]
    M = O5[p].mean(0); F = front(np.c_[-M[:, 0], M[:, 1], M[:, 2], -M[:, 3]]); s = score(M) + 10 * F; i = np.argsort(-s)[:20]; print(p, "consensus of five: front", F.sum(), "hit20 %.2f class2 %.2f f %.3f" % (good[i].mean(), c[i].mean(), y[i].mean()), "| random hit %.3f" % good.mean(), "top5", list(idp[i[:5]]), "d3_a5 rank", list(idp[np.argsort(-s)]).index("d3_a5") + 1 if p == "test" else "")
    L = []                                              # leave-one-out: how close is a consensus of four to the omitted seed, and of four to another four
    C4 = [set(idp[np.argsort(-(score(O5[p][list(x)].mean(0)) + 10 * front(np.c_[-O5[p][list(x)].mean(0)[:, 0], O5[p][list(x)].mean(0)[:, 1:3], -O5[p][list(x)].mean(0)[:, 3]])))[:20]]) for x in itertools.combinations(range(5), 4)]
    print("   top-20 shared between consensus sets of four (they share three seeds):", np.mean([len(a & b) for a, b in itertools.combinations(C4, 2)]))
D = pd.read_csv("decision_runs.csv"); P = D.pivot_table(index=["part", "run"], columns="rule", values=["hit", "class2", "osc"]); f, r = "framework", "random choice"
print("framework better than random: hit", (P["hit"][f] > P["hit"][r]).sum(), "class2", (P["class2"][f] > P["class2"][r]).sum(), "osc", (P["osc"][f] < P["osc"][r]).sum(), "of", len(P))
for x in ("class 2, then oscillator strength", "oscillator strength only", "weighted geometric mean"): print("framework hit > / = / <", x, (P["hit"][f] > P["hit"][x] + 1e-9).sum(), (abs(P["hit"][f] - P["hit"][x]) < 1e-9).sum(), (P["hit"][f] < P["hit"][x] - 1e-9).sum())
n = [17.2, 15.4, 24.4, 16.9, 26.7]; rg = np.random.default_rng(0); SL = [len(r.shortlist()["short"]) for r in R]; print("chance Jaccard", np.mean([[len(set(a) & set(b)) / len(set(a) | set(b)) for a, b in [(rg.choice(126, x, False), rg.choice(126, y, False)) for x, y in itertools.combinations(SL, 2)]] for _ in range(300)]).round(3), "chance shared top 20", round(400 / 126, 1))
sl = [r.shortlist()["short"] for r in R]; cnt = pd.Series([x for s in sl for x in s]).value_counts(); print("on shortlist of >=3 of 5:", dict(cnt[cnt >= 3])); g = pd.Series(yc & (yo <= np.quantile(yo, .25)), ids); print("their hits:", g[cnt[cnt >= 3].index].mean().round(2), g[cnt[cnt >= 3].index].sum(), "| d3 share", np.mean([x.startswith("d3_") for x in cnt.index]))
