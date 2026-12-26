"""Shortlist (126 test pairs) under another global background, dropout seeds, prediction error, objectives, weights, thresholds, confidence formulas."""
from common import *; from collections import Counter
rng = np.random.default_rng(0); G = GREF; ov = overlap(G); N = len(MC); LT = np.load(R / "analyses/latent.npz"); tr_nn = LT["train_nn"]
_h = json.load(open(R.parent / "results/global_xai/global_xai_background.json"))["global_top_features_by_target"]; ovh = overlap(np.array([[feats.index(r["feature"]) for r in _h[t][:3]] for t in names]))
runs = lambda f: [f(s) for s in range(N)]; jac = lambda a, b: len(a & b) / len(a | b)
ref = runs(lambda s: top(test, conf(MC[s], ov)))
def show(n, L):      # L[i] uses dropout seed i % N and is compared with the reference of the same seed, so only the named change differs
    rf = [ref[i % N] for i in range(len(L))]; J = np.mean([jac(a[1], r[1]) for a, r in zip(L, rf)]); c5, c1, ci = Counter(k for a in L for k in a[0]), Counter(a[0][0] for a in L), Counter(k for a in L for k in a[1]); m = len(L)
    print(f"{n:52s} front {np.mean([len(a[1]) for a in L]):5.1f}  J {J:.2f}  same top5 shared {np.mean([len(set(a[0]) & set(r[0])) for a, r in zip(L, rf)]):.1f}  first {[(k, round(v / m, 2)) for k, v in c1.most_common(5)]}  a5/a6/a23 on front {[round(ci[k] / m, 2) for k in T5[:3]]} in top5 {[round(c5[k] / m, 2) for k in T5]}"); return ci
from collections import Counter as _C; T5 = [k for k, _ in _C(k for r in ref for k in r[0]).most_common(5)]; print("dropout seeds:", N, "most frequent top five", T5); ci = show("reference", ref); print("pairwise Jaccard between seeds %.2f" % np.mean([jac(a[1], b[1]) for i, a in enumerate(ref) for b in ref[i + 1:]]))
show("background from validation and test pairs", runs(lambda s: top(test, conf(MC[s], ovh))))
print("-- objectives"); 
for n, o in (("no oscillator strength", (1, 2, 3)), ("no S1 class probability", (0, 2, 3)), ("no confidence", (0, 1, 3)), ("no low-confidence count", (0, 1, 2)), ("properties only", (0, 1))):
    w = np.array((.35, .35, .2, .1)); w = np.where(np.isin(range(4), o), w, 0); show(n, runs(lambda s: top(test, conf(MC[s], ov), obj=o, w=w / w.sum())))
print("-- low-confidence threshold"); [show(f"threshold {t}", runs(lambda s: top(test, conf(MC[s], ov), thr=t))) for t in (.45, .55, .6)]
print("-- confidence formula")
for n, w in (("base term only", (1, 0, 0)), ("base + latent (no overlap)", (.45, .25, 0)), ("equal weights", (1 / 3,) * 3)): show(n, runs(lambda s: top(test, conf(MC[s], ov, w), thr=.5)))
L = [top(test, conf(MC[i % N], ov, w=np.r_[rng.dirichlet([1, 1, 1]) * .9])) for i in range(300)]; show("random confidence weights (300)", L)
L = [top(test, conf(MC[i % N], ov), w=rng.dirichlet([1, 1, 1, 1])) for i in range(300)]; show("random compromise weights (300)", L)
print("-- prediction error carried into the screen (300 draws)"); r = Z["reg"][val, OSC] - Z["yr"][val, OSC]; sd = MC.mean(0)[test, OSC]
show("oscillator strength: dropout SD", [top(test, conf(MC[i % N], ov), o=np.maximum(0, osc[test] + rng.normal(0, sd))) for i in range(300)])
show("oscillator strength: validation residuals", [top(test, conf(MC[i % N], ov), o=np.maximum(0, osc[test] + rng.choice(r, test.sum()))) for i in range(300)])
print("-- latent-neighbour term: constant 0.25"); W0 = (.45, 0, .20)
A0 = runs(lambda s: top(test, conf(MC[s], ov, W0), thr=.25)); print("without the term, thresholds lowered by 0.25: identical fronts and top five in all repeats:", all(a[1] == r[1] and a[0] == r[0] for a, r in zip(A0, ref)))
print("bands identical:", all(np.array_equal(np.digitize(conf(MC[s], ov).round(12), [.5, .75]), np.digitize((conf(MC[s], ov, W0) + 0).round(12), [.25, .5])) for s in range(N)))
show("without the term, thresholds kept at 0.50 and 0.75", runs(lambda s: top(test, conf(MC[s], ov, W0))))
sh_ = lambda w: np.mean([np.bincount(np.digitize(conf(MC[s], ov, w)[test].round(12), [.5, .75]).ravel(), minlength=3) / (13 * test.sum()) for s in range(N)], 0).round(3)
print("share of low/medium/high labels, test pairs, thresholds 0.50 and 0.75: with the term", sh_((.45, .25, .20)), "without", sh_(W0))
q = Z["ood"][:, 0] / np.median(tr_nn); print("nearest distance / median nearest distance of training pairs: test %.2f-%.2f median %.2f, validation median %.2f" % (q[test].min(), q[test].max(), np.median(q[test]), np.median(q[val])))
lt = np.exp(-np.maximum(0, q - 1) / .75); print("term with this scale: test mean %.2f range %.2f-%.2f" % (lt[test].mean(), lt[test].min(), lt[test].max()))
cl = lambda s: .45 * base(MC[s]) + .25 * lt[:, None] + .20 * ov
show("latent term scaled by training neighbour distances", runs(lambda s: top(test, cl(s)))); show("same, low-confidence threshold lowered by the mean change", runs(lambda s: top(test, cl(s), thr=.5 - .25 * (1 - lt[test].mean()))))
from scipy.stats import spearmanr; E_ = np.abs(Z["reg"] - Z["yr"]) / Z["tstd"]
for n, m in (("validation", val), ("test", test)): print(n, "rho with low error: latent distance alone %.2f, composite %.2f, composite with scaled term %.2f" % tuple(np.mean([spearmanr(v[m, t], -E_[m, t])[0] for t in range(8)]) for v in (np.repeat(lt[:, None], 13, 1), conf(MC[0], ov), cl(0))))
