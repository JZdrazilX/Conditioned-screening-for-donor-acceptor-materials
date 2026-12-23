"""Leakage by name and by value, proxy strength, and simple monomer rules against the surrogate. Rules see only monomer descriptors; '+ fit' = slope and intercept fitted on training pairs."""
from common import *
from scipy.stats import spearmanr
tr, va, te, _ = split(); part = {"val": va, "test": te, "holdout": np.r_[va, te]}; X = Xdesc(df); N = [f"{s}::{c}" for s in "AB" for c in DESC]; Y = df[REG].to_numpy(float); print("constant descriptors in training:", [N[i] for i in range(80) if X[tr][:, i].std() == 0])
# name: exact match with a target, and same quantity on the monomer
print("identical names:", set(DESC) & set([*REG, *CLS]))
r = []
for j, t in enumerate(REG):
    near = [(np.mean(abs(X[:, i] - Y[:, j]) < 1e-3), np.mean(abs(X[:, i] - Y[:, j]) < 1e-2), np.abs(X[:, i] - Y[:, j]).mean(), N[i]) for i in range(80)]
    cc = np.array([np.corrcoef(X[:, i], Y[:, j])[0, 1] if X[:, i].std() > 0 else 0 for i in range(80)]); i = int(np.abs(cc).argmax()); k = min(near, key=lambda z: z[2]); e = max(near, key=lambda z: z[1])
    b = np.polyfit(X[tr, i], Y[tr, j], 1); rk = np.array([spearmanr(X[:, q], Y[:, j])[0] if X[:, q].std() > 0 else 0 for q in range(80)])
    r.append(dict(target=t, strongest_descriptor=N[i], pearson_r=cc[i], spearman_of_it=rk[i], holdout_MAE_of_linear_fit=abs(np.polyval(b, X[part["holdout"], i]) - Y[part["holdout"], j]).mean(), closest_in_value=k[3], its_mean_abs_diff=k[2], share_within_0p001=[z[0] for z in near if z[3] == k[3]][0], most_near_equal=e[3], share_within_0p01=e[1]))
    top = np.argsort(-abs(cc))[:3]; print(t, [(N[q], round(cc[q], 3)) for q in top])
A = pd.DataFrame(r).round(4); A.to_csv("leakage_value_and_correlation.csv", index=False); print(A.T.to_string())
# simple rules
a = lambda c: M.loc[df.Mol_A_idx, c].to_numpy(float); b = lambda c: M.loc[df.Mol_B_idx, c].to_numpy(float); Rl = {}
for ph in ("dcm", "vac"):
    q = f"(QM,{ph})"; s1a, s1b, ba, bb = a("S1_Excitation_energy" + q), b("S1_Excitation_energy" + q), a("BS_Excitation_energy" + q), b("BS_Excitation_energy" + q); fa, fb, ga, gb = a("S1_Oscillator_Strength" + q), b("S1_Oscillator_Strength" + q), a("BS_Oscillator_Strength" + q), b("BS_Oscillator_Strength" + q)
    ct = a("IP" + q) - b("EA" + q); gap = b("LUMO" + q) - a("HOMO" + q)
    Rl.update({("IP", f"min(IP_A, IP_B) {ph}"): np.minimum(a("IP" + q), b("IP" + q)), ("IP", f"-max(HOMO_A, HOMO_B) {ph}"): -np.maximum(a("HOMO" + q), b("HOMO" + q)), ("EA", f"max(EA_A, EA_B) {ph}"): np.maximum(a("EA" + q), b("EA" + q)), ("EA", f"-min(LUMO_A, LUMO_B) {ph}"): -np.minimum(a("LUMO" + q), b("LUMO" + q)),
      ("S1_Excitation_Energy", f"min(S1_A, S1_B) {ph}"): np.minimum(s1a, s1b), ("S1_Excitation_Energy", f"IP_A - EA_B {ph}"): ct, ("S1_Excitation_Energy", f"LUMO_B - HOMO_A {ph}"): gap,
      ("BS_Excitation_Energy", f"min(BS_A, BS_B) {ph}"): np.minimum(ba, bb), ("BS_Oscillator_Strength", f"f_BS of monomer with lower BS energy {ph}"): np.where(ba < bb, ga, gb), ("BS_Oscillator_Strength", f"max(f_BS) {ph}"): np.maximum(ga, gb), ("S1_Oscillator_Strength", f"f_S1 of monomer with lower S1 energy {ph}"): np.where(s1a < s1b, fa, fb), ("S1_Oscillator_Strength", f"LUMO_B - HOMO_A {ph}"): gap, ("S1_Dominant_Omega", f"LUMO_B - HOMO_A {ph}"): gap, ("BS_Dominant_Omega", f"LUMO_B - HOMO_A {ph}"): gap})
p = pd.read_csv("surrogate_predictions.csv").set_index(["A", "B"]).loc[list(zip(df.Mol_A_idx, df.Mol_B_idx))]; ET = pd.read_csv("baseline_preds/s123_ExtraTrees__80_descriptors_.csv").set_index(["A", "B"]); r = []
for (t, n), v in Rl.items():
    y = df[t].to_numpy(float); f = np.polyval(np.polyfit(v[tr], y[tr], 1), v); d = dict(target=t, rule=n, r_all=np.corrcoef(v, y)[0, 1])
    for k, i in part.items():
        e = ET.loc[list(zip(df.Mol_A_idx.iloc[i], df.Mol_B_idx.iloc[i])), "p|" + t].to_numpy(); d.update({f"raw_MAE_{k}": abs(v[i] - y[i]).mean(), f"fit_MAE_{k}": abs(f[i] - y[i]).mean(), f"fit_R2_{k}": reg_metrics(y[i], f[i])["R2"], f"surrogate_MAE_{k}": abs(p["p|" + t].to_numpy()[i] - y[i]).mean(), f"ExtraTrees_MAE_{k}": abs(e - y[i]).mean()})
    r.append(d)
# two-variable linear for S1 energy: competition of local and CT states
for ph in ("dcm", "vac"):
    q = f"(QM,{ph})"; Z = np.column_stack([np.ones(len(df)), np.minimum(a("S1_Excitation_energy" + q), b("S1_Excitation_energy" + q)), b("LUMO" + q) - a("HOMO" + q)]); y = df.S1_Excitation_Energy.to_numpy(); f = Z @ np.linalg.lstsq(Z[tr], y[tr], rcond=None)[0]
    r.append(dict(target="S1_Excitation_Energy", rule=f"linear in min(S1) and LUMO_B - HOMO_A {ph}", r_all=np.corrcoef(f, y)[0, 1], **{f"fit_MAE_{k}": abs(f[i] - y[i]).mean() for k, i in part.items()}, **{f"fit_R2_{k}": reg_metrics(y[i], f[i])["R2"] for k, i in part.items()}, **{f"surrogate_MAE_{k}": abs(p["p|S1_Excitation_Energy"].to_numpy()[i] - y[i]).mean() for k, i in part.items()}))
W = pd.DataFrame(r).round(4); W.to_csv("leakage_simple_rules.csv", index=False); print(W[["target", "rule", "r_all", "raw_MAE_holdout", "fit_MAE_val", "fit_MAE_test", "fit_MAE_holdout", "fit_R2_holdout", "surrogate_MAE_holdout", "ExtraTrees_MAE_holdout"]].sort_values(["target", "fit_MAE_holdout"]).to_string(index=False))
# rule for the state classes: lowest of LE(D)=E_A, LE(A)=E_B, CT=LUMO_B-HOMO_A-shift; shift chosen on training pairs (accuracy)
for t, e in (("S1_Character", "S1"), ("BS_Character", "BS")):
    y = df[t].to_numpy(int); best = None
    for ph in ("dcm", "vac"):
        q = f"(QM,{ph})"; g = b("LUMO" + q) - a("HOMO" + q)
        for sh in np.arange(-1, 6, .05):
            q_ = np.array([1, 2, 4])[np.argmin(np.column_stack([a(f"{e}_Excitation_energy{q}"), g - sh, b(f"{e}_Excitation_energy{q}")]), 1)]; s = (q_[tr] == y[tr]).mean()
            if best is None or s > best[0]: best = (s, ph, sh, q_)
    print(t, "rule train acc %.3f phase %s shift %.2f" % best[:3], {k: {m: round(float(z), 3) for m, z in cls_metrics(y[i], best[3][i]).items()} for k, i in part.items()})
