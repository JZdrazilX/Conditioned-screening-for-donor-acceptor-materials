"""Does the confidence score track real error? Holdout pairs; intervals resample held-out monomers (validation) ."""
from common import *; import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
ov = overlap(GREF); std = MC[0]; b = base(std); C = conf(std, ov); E = np.abs(Z["reg"] - Z["yr"]) / Z["tstd"]
ok = np.c_[Z["pm"].argmax(2) + 1 == Z["ym"], (Z["pb"] > .5) == (Z["yb"] > .5)]
tr = {int(x) for x in Z["pair"][test].ravel()}; cnt = pd.Series(Z["pair"][val].ravel()).value_counts(); 
SC = {"composite": C, "base term only": b, "overlap only": ov, "composite without overlap": .45 * b + .25 * oodf[:, None], "latent distance (raw)": np.repeat(-(Z["ood"][:, 0] / Z["ood"][:, 1])[:, None], 13, 1)}
def aurc_gain(score, err):                     # selective prediction: share of the possible gain over random (1 = oracle, 0 = random)
    f = lambda s: np.mean(np.cumsum(err[np.argsort(-s, kind="stable")]) / np.arange(1, len(err) + 1)); return (err.mean() - f(score)) / (err.mean() - f(-err))
rows = []
for part, m in (("validation", val), ("test", test)):
    for n, S in SC.items():
        r = [spearmanr(S[m, t], -E[m, t])[0] if np.ptp(S[m, t]) > 0 else np.nan for t in range(8)]; g = [aurc_gain(S[m, t], E[m, t]) for t in range(8)]; a = [roc_auc_score(ok[m, t], S[m, 8 + t]) for t in range(5)]
        ps = S[m][:, CORE].mean(1); pe = E[m][:, CORE].mean(1)
        rows.append([part, n, np.nanmean(r), np.mean(g), np.mean(a), spearmanr(ps, -pe)[0]] + [round(x, 2) for x in r] + [round(x, 2) for x in a])
D = pd.DataFrame(rows, columns=["part", "score", "mean rho (8 reg)", "mean selective gain", "mean AUROC (5 cls)", "pair-level rho (core)"] + ["rho " + n for n in RN] + ["auc " + n for n in MN + BN]); D.to_csv(O / "a1_scores.csv", index=False)
print(D.iloc[:, :6].round(3).to_string(index=False)); print(D[D.score.isin(["composite", "base term only"])].iloc[:, [0, 1] + list(range(6, 19))].T.to_string(header=False))
print("\nBands (composite): error in training-SD units and accuracy"); B = np.digitize(C, [.5, .75]); rows = []
for part, m in (("validation", val), ("test", test)):
    for k, n in enumerate(("low", "medium", "high")):
        q = (B == k) & m[:, None]; rows.append([part, n, q[:, :8].sum(), E[q[:, :8]].mean() if q[:, :8].any() else np.nan, q[:, 8:].sum(), ok[q[:, 8:]].mean() if q[:, 8:].any() else np.nan])
T = pd.DataFrame(rows, columns=["part", "band", "n reg", "mean |err|/SD", "n cls", "accuracy"]); T.to_csv(O / "a1_bands.csv", index=False); print(T.round(3).to_string(index=False))
# within-endpoint band contrast, so that differences between endpoints cannot create the trend
for part, m in (("validation", val), ("test", test)):
    print(part, "low vs medium+high within endpoint, reg:", [(RN[t], round(E[m & (B[:, t] == 0), t].mean(), 2), round(E[m & (B[:, t] > 0), t].mean(), 2), int((m & (B[:, t] == 0)).sum())) for t in range(8) if (m & (B[:, t] == 0)).sum() > 9])
print("\nCalibration"); Y = np.abs(Z["reg"] - Z["yr"])
for part, m in (("validation", val), ("test", test)):
    print(part, "coverage of +-1.96 MC SD (nominal 0.95):", round((Y[m] <= 1.96 * std[m]).mean(), 3), "| per endpoint", (Y[m] <= 1.96 * std[m]).mean(0).round(2).tolist())
sc = np.quantile(Y[val] / std[val], .95, axis=0); print("factor on MC SD for 95% on validation:", sc.round(1).tolist(), "-> test coverage", round((Y[test] <= sc * std[test]).mean(), 3), "per endpoint", (Y[test] <= sc * std[test]).mean(0).round(2).tolist())
def ece(p, o, k=10): i = np.minimum((p * k).astype(int), k - 1); return sum(abs(p[i == j].mean() - o[i == j].mean()) * (i == j).mean() for j in range(k) if (i == j).any())
pc = np.c_[Z["pm"].max(2), np.maximum(Z["pb"], 1 - Z["pb"])]
for part, m in (("validation", val), ("test", test)): print(part, "ECE and mean confidence vs accuracy:", {n: (round(ece(pc[m, t], ok[m, t]), 3), round(pc[m, t].mean(), 2), round(ok[m, t].mean(), 2)) for t, n in enumerate(MN + BN)})
