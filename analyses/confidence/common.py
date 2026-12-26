"""Shared: load holdout parts, project confidence formula, project Pareto rule and compromise score (weights 0.35/0.35/0.20/0.10)."""
from pathlib import Path
import glob, json, numpy as np
O = Path(__file__).parent; R = O.resolve().parents[1] / "main_results"
Z = dict(np.load(O / "det.npz", allow_pickle=False)); names = [str(n) for n in Z["names"]]; feats = [str(f) for f in Z["feats"]]; basef = np.array([f.split("::", 1)[1] for f in feats])
val, test = Z["split"] == "val", Z["split"] == "test"; pairs = np.array([f"d{int(a)}_a{int(b)}" for a, b in Z["pair"]]); RN, MN, BN = names[:8], names[8:10], names[10:]
fs = sorted(glob.glob(str(O / "mc_*.npz"))); MC = np.concatenate([np.load(f)["std"] for f in fs]) if fs else None      # seeds x pairs x 8
CORE = [names.index(t) for t in ("S1_Excitation_Energy", "BS_Excitation_Energy", "S1_Oscillator_Strength", "BS_Oscillator_Strength", "EA", "IP")]
OSC = names.index("S1_Oscillator_Strength"); osc = Z["reg"][:, OSC]; PM = Z["pm"][:, MN.index("S1_Character")]; P2 = .85 * (PM.argmax(1) == 1) + .15 * PM[:, 1]      # project class-2 score
A = np.abs(Z["ig"]); L3 = np.argsort(-A, 2, kind="stable")[:, :, :3]                                                    # local top 3 per pair and target
def gtop(mask): return np.argsort(-A[mask].mean(0), 1, kind="stable")[:, :3]
_bg = json.load(open(R / "global_xai/global_xai_background.json"))["global_top_features_by_target"]
GREF = np.array([[feats.index(r["feature"]) for r in _bg[t][:3]] for t in names])      # background used in the screen: validation pairs only
def overlap(G):
    return np.array([[len(set(basef[L3[i, t]]) & set(basef[G[t]])) / len(set(basef[L3[i, t]])) for t in range(len(names))] for i in range(len(pairs))])
def base(std): return np.c_[.75 * np.exp(-(std / Z["tstd"]) / .5), Z["pm"].max(2), np.abs(Z["pb"] - .5) * 2]
oodf = np.exp(-np.maximum(0, Z["ood"][:, 0] / Z["ood"][:, 1] - 1) / .75)
def conf(std, ov, w=(.45, .25, .20)): return w[0] * base(std) + w[1] * oodf[:, None] + w[2] * ov
def mm(v, hi): r = v.max() - v.min(); u = (v - v.min()) / r if r > 1e-12 else np.ones_like(v); return u if hi else 1 - u
def front(M):  # columns: larger is better
    return np.array([not np.any(np.all(M >= m, 1) & np.any(M > m, 1)) for m in M])
def screen(sel, C, thr=.5, w=(.35, .35, .20, .10), obj=(0, 1, 2, 3), o=None, p=None):
    o = osc[sel] if o is None else o; p = P2[sel] if p is None else p; cm = C[sel][:, CORE].mean(1); lo = (C[sel] < thr).sum(1).astype(float)
    M = np.c_[-o, p, cm, -lo][:, list(obj)]; S = w[0] * mm(o, False) + w[1] * mm(p, True) + w[2] * mm(cm, True) + w[3] * mm(lo, False); return front(M), S
def top(sel, C, k=5, **a): f, S = screen(sel, C, **a); ids = pairs[sel]; i = np.where(f)[0]; return [str(x) for x in ids[i[np.argsort(-S[i])]][:k]], set(ids[f].tolist())
