"""Training seeds, data splits and single-branch networks. Reads eval/*.npz and runs/*/log.jsonl.
Confidence formula, Pareto rule, compromise score and hit definition are those of analyses/confidence/common.py and a3_decision.py."""
import json, sys, itertools
from pathlib import Path
import numpy as np, pandas as pd
O = Path(__file__).resolve().parent; W = (.35, .35, .20, .10)
CORE_N = ("S1_Excitation_Energy", "BS_Excitation_Energy", "S1_Oscillator_Strength", "BS_Oscillator_Strength", "EA", "IP")
def mm(v, hi): r = v.max() - v.min(); u = (v - v.min()) / r if r > 1e-12 else np.ones_like(v); return u if hi else 1 - u
def front(M): return np.array([not np.any(np.all(M >= m, 1) & np.any(M > m, 1)) for m in M])
class Run:
    def __init__(s, name):
        s.name = name; Z = s.Z = dict(np.load(O / f"eval/{name}.npz")); nm = [str(x) for x in Z["names"]]; bf = np.array([str(f).split("::", 1)[1] for f in Z["feats"]])
        s.pairs = np.array([f"d{int(a)}_a{int(b)}" for a, b in Z["pair"]]); s.core = [nm.index(t) for t in CORE_N]; s.io = nm.index("S1_Oscillator_Strength"); ic = nm[8:10].index("S1_Character")
        s.osc = Z["reg"][:, s.io]; pm = Z["pm"][:, ic]; s.pc = pm.argmax(1) == 1; s.P2 = .85 * s.pc + .15 * pm[:, 1]; s.yo = Z["yr"][:, s.io]; s.yc = Z["ym"][:, ic] == 2
        A = np.abs(Z["ig"]); L = np.argsort(-A, 2, kind="stable")[:, :, :3]; G = np.argsort(-A[Z["split"] == "val"].mean(0), 1, kind="stable")[:, :3]      # global background: validation pairs only
        s.ov = np.array([[len(set(bf[L[i, t]]) & set(bf[G[t]])) / len(set(bf[L[i, t]])) for t in range(13)] for i in range(len(L))])
        s.ood = np.exp(-np.maximum(0, Z["ood"][:, 0] / Z["ood"][:, 1] - 1) / .75); s.MC = Z["mcstd"]; s.sel = {"val": Z["split"] == "val", "test": Z["split"] == "test"}
        s.mae = {p: np.abs(Z["reg"] - Z["yr"])[m].mean() for p, m in s.sel.items()}
        cls = np.c_[Z["pm"].argmax(2) + 1 == Z["ym"], (Z["pb"] >= .5) == (Z["yb"] > .5)]; s.acc = {p: cls[m].mean() for p, m in s.sel.items()}
    def screen(s, part, k):
        m = s.sel[part]; b = np.c_[.75 * np.exp(-(s.MC[k] / s.Z["tstd"]) / .5), s.Z["pm"].max(2), np.abs(s.Z["pb"] - .5) * 2]; C = (.45 * b + .25 * s.ood[:, None] + .20 * s.ov)[m]
        o, p, cm, lo = s.osc[m], s.P2[m], C[:, s.core].mean(1), (C < .5).sum(1).astype(float); f = front(np.c_[-o, p, cm, -lo]); S = W[0] * mm(o, False) + W[1] * mm(p, True) + W[2] * mm(cm, True) + W[3] * mm(lo, False)
        a, b2 = mm(o, False), mm(p, True); eps = 1e-3
        return f, S, {"framework": S + 10 * f, "oscillator strength only": -o, "class 2, then oscillator strength": -o + 10 * s.pc[m], "weighted geometric mean": ((a + eps) * (b2 + eps)) ** .5}
    def shortlist(s, part="test"):
        R = [s.screen(part, k) for k in range(len(s.MC))]; ids = s.pairs[s.sel[part]]; inc = np.mean([r[0] for r in R], 0); sc = np.mean([r[1] for r in R], 0)
        first = [ids[np.argmax(r[2]["framework"])] for r in R]; order = [ids[i] for i in np.argsort(-(sc + 10 * (inc >= .5)))]
        return dict(short=set(ids[inc >= .5]), order=order, inc=dict(zip(ids, inc)), score=dict(zip(ids, sc)), first=pd.Series(first).value_counts(normalize=True).to_dict(), size=np.mean([r[0].sum() for r in R]))
    def decision(s, part, K=20):
        m = s.sel[part]; y, c = s.yo[m], s.yc[m]; good = c & (y <= np.quantile(y, .25)); acc = {}
        for k in range(len(s.MC)):
            for r, v in s.screen(part, k)[2].items(): i = np.argsort(-v, kind="stable")[:K]; acc.setdefault(r, []).append((good[i].mean(), c[i].mean(), y[i].mean()))
        out = {r: np.mean(v, 0) for r, v in acc.items()}; out["random choice"] = np.array([good.mean(), c.mean(), y.mean()]); return out
def logs(name):
    p = O / f"runs/{name}/log.jsonl"; L = [json.loads(l) for l in p.open()]; E = [d for d in L if "epoch" in d]; b = min(E, key=lambda d: d["reg_mae"]); t = [d for d in L if "test_best_reg_reg_mae" in d]
    return dict(epochs=len(E), best_epoch=b["epoch"], val_mae=b["reg_mae"], val_acc=b["cls_acc_mean"], test_mae=t[-1]["test_best_reg_reg_mae"] if t else np.nan, test_acc=t[-1]["test_best_reg_cls_acc_mean"] if t else np.nan)
if __name__ == "__main__":
    have = [n for n in ["published", *[f"full_s{i}" for i in range(124, 128)], *[f"split_{i}" for i in range(124, 128)]] if (O / f"eval/{n}.npz").exists()]; R = {n: Run(n) for n in have}
    seeds = [n for n in have if not n.startswith("split")]; SL = {n: R[n].shortlist() for n in have}
    print("== accuracy"); [print(n, {k: (round(R[n].mae[k], 4), round(R[n].acc[k], 4)) for k in ("val", "test")}) for n in have]
    print("== shortlist by training seed"); 
    for n in seeds:
        s = SL[n]; print(n, "front", round(s["size"], 1), "short", len(s["short"]), "first", s["first"], "top5", s["order"][:5], "d3_a5 rank", s["order"].index("d3_a5") + 1, "incl", round(s["inc"]["d3_a5"], 2))
    if len(seeds) > 1:
        J = [len(SL[a]["short"] & SL[b]["short"]) / len(SL[a]["short"] | SL[b]["short"]) for a, b in itertools.combinations(seeds, 2)]; k20 = [len(set(SL[a]["order"][:20]) & set(SL[b]["order"][:20])) for a, b in itertools.combinations(seeds, 2)]
        k = list(SL[seeds[0]]["score"]); rho = [pd.Series([SL[a]["score"][x] for x in k]).corr(pd.Series([SL[b]["score"][x] for x in k]), method="spearman") for a, b in itertools.combinations(seeds, 2)]
        cnt = pd.Series([x for a in seeds for x in SL[a]["short"]]).value_counts(); t5 = pd.Series([x for a in seeds for x in SL[a]["order"][:5]]).value_counts()
        print("Jaccard mean/min/max", np.mean(J).round(3), min(J), max(J), "| top20 shared", np.mean(k20), "| score rho", np.mean(rho).round(3), min(rho)); print("in all shortlists:", list(cnt[cnt == len(seeds)].index)); print("ever", len(cnt)); print("top5 counts", t5.head(12).to_dict())
    print("== decision (hit, class 2, oscillator strength) top 20"); rows = []
    for n in have:
        for p in ("val", "test"):
            for r, v in R[n].decision(p).items(): rows.append([n, p, r, *v])
    D = pd.DataFrame(rows, columns=["run", "part", "rule", "hit", "class2", "osc"]); D.to_csv(O / "decision_runs.csv", index=False); print(D.pivot_table(index=["part", "run"], columns="rule", values=["hit", "osc", "class2"]).round(3).to_string())
    print("== logs"); rows = {p.parent.name: logs(p.parent.name) for p in sorted(O.glob("runs/*/log.jsonl"))}
    if rows: L = pd.DataFrame(rows).T; L.to_csv(O / "accuracy_runs.csv"); print(L.round(4).to_string())
