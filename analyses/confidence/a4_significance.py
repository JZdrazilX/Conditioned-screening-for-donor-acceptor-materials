"""One-sided P values of the 20 top-ranked pairs against random choice, and the origin of the longer lists (pairs on the front come first)."""
from common import *; from scipy.stats import hypergeom
ov = overlap(GREF); yo = Z["yr"][:, OSC]; yc = Z["ym"][:, MN.index("S1_Character")] == 2; rng = np.random.default_rng(0)
for part, sel in (("validation", val), ("test", test)):
    y, c = yo[sel], yc[sel]; n = len(y); good = c & (y <= np.quantile(y, .25)); T, F = [], []
    for s in range(len(MC)): f, S = screen(sel, conf(MC[s], ov)); F.append(f.sum()); T.append(np.argsort(-(S + 10 * f), kind="stable")[:20])
    k, h, m = (np.mean([v[i].sum() for i in T]) for v in (c, good, y / 20)); R_ = np.array([y[rng.choice(n, 20, False)].mean() for _ in range(50000)])
    p = lambda K, x: np.mean([hypergeom.sf(v[i].sum() - 1, n, K, 20) for i in T for v in (x,)])
    print(f"{part}: n {n}, front size {np.mean(F):.1f} ({min(F)}-{max(F)}), from outside the front in top 50: {np.mean([max(0, 50 - f) for f in F]):.1f}, in top 20: {np.mean([max(0, 20 - f) for f in F]):.1f}")
    print(f"   class 2 {k:.2f} of 20, P {hypergeom.sf(round(k) - 1, n, c.sum(), 20):.4f} (mean over seeds {p(c.sum(), c):.4f}); oscillator strength {m:.4f}, P {(R_ <= m).mean():.4f}; hits {h:.2f}, P {hypergeom.sf(round(h) - 1, n, good.sum(), 20):.4f} (mean over seeds {p(good.sum(), good):.4f})")
