"""Shortlist (126 test pairs) under validation-only background, dropout seeds, prediction error, objectives, weights, thresholds, confidence formulas."""
from common import *; from collections import Counter
rng = np.random.default_rng(0); G = GREF; ov = overlap(G); ovv = overlap(gtop(val)); N = len(MC); T5 = ["d3_a5", "d3_a6", "d3_a23", "d3_a7", "d3_a75"]
runs = lambda f: [f(s) for s in range(N)]; jac = lambda a, b: len(a & b) / len(a | b)
ref = runs(lambda s: top(test, conf(MC[s], ov)))
def show(n, L, paired=True):
    J = np.mean([jac(a[1], r[1]) for a, r in zip(L, ref)]) if paired else np.mean([jac(a[1], r[1]) for a in L for r in ref]); c5, c1, ci = Counter(k for a in L for k in a[0]), Counter(a[0][0] for a in L), Counter(k for a in L for k in a[1]); m = len(L)
    print(f"{n:52s} front {np.mean([len(a[1]) for a in L]):5.1f}  J {J:.2f}  same top5 shared {np.mean([len(set(a[0]) & set(r[0])) for a, r in zip(L, ref)]) if paired else np.mean([len(set(a[0]) & set(T5)) for a in L]):.1f}  first {[(k, round(v / m, 2)) for k, v in c1.most_common(3)]}  a5/a6/a23 on front {[round(ci[k] / m, 2) for k in T5[:3]]} in top5 {[round(c5[k] / m, 2) for k in T5]}"); return ci
print("dropout seeds:", N); ci = show("reference", ref); print("pairwise Jaccard between seeds %.2f" % np.mean([jac(a[1], b[1]) for i, a in enumerate(ref) for b in ref[i + 1:]]))
show("background from validation pairs only", runs(lambda s: top(test, conf(MC[s], ovv))))
print("-- objectives"); 
for n, o in (("no oscillator strength", (1, 2, 3)), ("no S1 class probability", (0, 2, 3)), ("no confidence", (0, 1, 3)), ("no low-confidence count", (0, 1, 2)), ("properties only", (0, 1))):
    w = np.array((.35, .35, .2, .1)); w = np.where(np.isin(range(4), o), w, 0); show(n, runs(lambda s: top(test, conf(MC[s], ov), obj=o, w=w / w.sum())))
print("-- low-confidence threshold"); [show(f"threshold {t}", runs(lambda s: top(test, conf(MC[s], ov), thr=t))) for t in (.45, .55, .6)]
print("-- confidence formula")
for n, w in (("base term only", (1, 0, 0)), ("base + latent (no overlap)", (.45, .25, 0)), ("equal weights", (1 / 3,) * 3)): show(n, runs(lambda s: top(test, conf(MC[s], ov, w), thr=.5)))
L = [top(test, conf(MC[i % N], ov, w=np.r_[rng.dirichlet([1, 1, 1]) * .9])) for i in range(300)]; show("random confidence weights (300)", L, False)
L = [top(test, conf(MC[i % N], ov), w=rng.dirichlet([1, 1, 1, 1])) for i in range(300)]; show("random compromise weights (300)", L, False)
print("-- prediction error carried into the screen (300 draws)"); r = Z["reg"][val, OSC] - Z["yr"][val, OSC]; sd = MC.mean(0)[test, OSC]
show("oscillator strength: dropout SD", [top(test, conf(MC[i % N], ov), o=np.maximum(0, osc[test] + rng.normal(0, sd))) for i in range(300)], False)
show("oscillator strength: validation residuals", [top(test, conf(MC[i % N], ov), o=np.maximum(0, osc[test] + rng.choice(r, test.sum()))) for i in range(300)], False)
