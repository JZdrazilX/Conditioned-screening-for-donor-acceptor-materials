"""Independently trained predictive baselines. usage: 03_baselines.py SEED [MODEL ...]
Same split function as the surrogate. Hyperparameters: 4-fold CV on TRAINING monomers only (fit = pairs with no held-out monomer, score = pairs with at least one).
Regression criterion: mean MAE / training SD. Classification criterion: macro-F1. Validation and test pairs are never used for tuning."""
from common import *
import time, json, itertools
from sklearn.base import clone
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import VarianceThreshold
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.kernel_ridge import KernelRidge
from sklearn.neural_network import MLPRegressor, MLPClassifier
from sklearn.ensemble import ExtraTreesRegressor, ExtraTreesClassifier, HistGradientBoostingRegressor, HistGradientBoostingClassifier
from sklearn.multioutput import MultiOutputRegressor
from sklearn.metrics import f1_score
SEED = int(sys.argv[1]); WANT = sys.argv[2:]; (OUT / "baseline_preds").mkdir(exist_ok=True)

# ---------- monomer feature sets ----------
def graph_features():
    from rdkit import Chem, RDLogger; from rdkit.Chem import Descriptors, rdFingerprintGenerator as G; RDLogger.DisableLog("rdApp.*")
    gen = G.GetMorganGenerator(radius=2, fpSize=1024); fp, noqm, allq, smi = [], [], [], []
    for i in range(76):
        a = L.read_whitespace_table_with_header(MON / f"AMol-{i}-atominfo-fin.dat"); b = L.read_whitespace_table_with_header(MON / f"AMol-{i}-bondinfo-fin.dat")
        m = Chem.RWMol()                                       # same rebuild as scripts/draw_monomers.py
        for z, ar in zip(a.atomic_num, a.aromatic):
            t = Chem.Atom(int(z)); t.SetIsAromatic(int(ar) == 1 and int(z) > 1); t.SetNoImplicit(True); m.AddAtom(t)
        for u, v, bt in zip(b.atom1, b.atom2, b.bond_type):
            t = {1.: "SINGLE", 2.: "DOUBLE", 3.: "TRIPLE", 1.5: "AROMATIC", 12.: "AROMATIC"}[float(bt)]; m.AddBond(int(u), int(v), getattr(Chem.BondType, t)); m.GetBondBetweenAtoms(int(u), int(v)).SetIsAromatic(t == "AROMATIC")
        m = m.GetMol(); Chem.SanitizeMol(m); assert abs(Descriptors.MolWt(m) - M.MolWt[i]) < .05; h = Chem.MolFromSmiles(Chem.MolToSmiles(Chem.RemoveHs(m)))
        smi.append(Chem.MolToSmiles(h)); fp.append(gen.GetCountFingerprintAsNumPy(h).astype(float))
        a = a.drop(columns="idx"); b = b.drop(columns=["idx", "atom1", "atom2"]); qa = [c for c in a if "QM" in c]; qb = [c for c in b if "QM" in c]
        pool = lambda t: np.concatenate([t.mean(), t.std(ddof=0), t.min(), t.max()])
        el = [(a.atomic_num == z).sum() for z in (1, 6, 7, 8, 9, 16, 17, 35)]; base = [len(a), len(b), *el]
        noqm.append(np.concatenate([base, pool(a.drop(columns=qa)), pool(b.drop(columns=qb))])); allq.append(np.concatenate([base, pool(a), pool(b)]))
    pd.DataFrame(dict(monomer=range(76), smiles_rebuilt_from_graph=smi)).to_csv(OUT / "monomer_smiles_rebuilt.csv", index=False)
    return np.array(fp), np.array(noqm), np.array(allq)
FP, PN, PQ = graph_features(); D80 = M.to_numpy(float); A_, B_ = df.Mol_A_idx.to_numpy(), df.Mol_B_idx.to_numpy()
pair = lambda F: np.hstack([F[A_], F[B_]]); FEAT = dict(desc=pair(D80), fp=pair(FP), pool_noQM=pair(PN), pool_QM=pair(PQ), desc_pool=pair(np.hstack([D80, PQ])))
YR = df[REG].to_numpy(float); YC = df[CLS].to_numpy(int)

# ---------- models: name -> (features, regression grid, classification grid) ----------
g = lambda **k: [dict(zip(k, v)) for v in itertools.product(*k.values())]; small = SEED != 123
std = lambda e: make_pipeline(VarianceThreshold(), StandardScaler(), e)
ETg = g(max_features=[.3, 1.0], min_samples_leaf=[1, 3]) if small else g(max_features=[.2, .5, 1.0], min_samples_leaf=[1, 2, 5])
ETf = g(max_features=["sqrt", .3], min_samples_leaf=[1, 3]) if small else g(max_features=["sqrt", .1, .3], min_samples_leaf=[1, 2, 5])
NT = 150 if small else 300
etr = lambda **k: ExtraTreesRegressor(NT, random_state=0, n_jobs=3, **k); etc = lambda **k: ExtraTreesClassifier(NT, random_state=0, n_jobs=3, class_weight="balanced", **k)
GBg = g(learning_rate=[.05], max_leaf_nodes=[7, 31], min_samples_leaf=[10, 40]) if not small else g(learning_rate=[.05], max_leaf_nodes=[7, 31], min_samples_leaf=[20])
hgr = lambda **k: HistGradientBoostingRegressor(max_iter=200, random_state=0, early_stopping=False, max_features=.5, **k)
hgc = lambda **k: HistGradientBoostingClassifier(max_iter=100, random_state=0, early_stopping=False, max_features=.5, class_weight="balanced", **k)
lin = g(alpha=[1, 10, 100, 1e3, 1e4]); lgr = lambda alpha: std(LogisticRegression(C=1 / alpha, class_weight="balanced", max_iter=300))
MODELS = {
 "ridge/logistic (80 descriptors)": ("desc", lambda **k: std(Ridge(**k)), lin, lgr, g(alpha=[1, 10, 100, 1e3])),
 "kernel ridge RBF (80 descriptors)": ("desc", lambda **k: std(KernelRidge(kernel="rbf", **k)), g(alpha=[.01, .1, 1], gamma=[3e-4, 1e-3, 3e-3, 1e-2]), None, None),
 "ExtraTrees (80 descriptors)": ("desc", etr, ETg, etc, ETg),
 "gradient boosting (80 descriptors)": ("desc", hgr, GBg, hgc, GBg),
 "MLP on concatenated pair (80 descriptors)": ("desc", lambda **k: std(MLPRegressor(max_iter=200, random_state=0, **k)), g(hidden_layer_sizes=[(64,), (128, 64)], alpha=[.1, 3, 30]), lambda **k: std(MLPClassifier(max_iter=200, random_state=0, **k)), g(hidden_layer_sizes=[(64,)], alpha=[.1, 3, 30])),
 "ExtraTrees (Morgan fingerprint, no QM)": ("fp", etr, ETf, etc, ETf),
 "ExtraTrees (pooled graph, no QM)": ("pool_noQM", etr, ETg, etc, ETg),
 "ExtraTrees (pooled graph incl. QM atom/bond columns)": ("pool_QM", etr, ETg, etc, ETg),
 "ExtraTrees (80 descriptors + pooled graph)": ("desc_pool", etr, ETg, etc, ETg)}
tr, va, te, mm = split(SEED); rng = np.random.default_rng(1000 + SEED); tm = np.array(mm["train_monomers"]); rng.shuffle(tm); folds = np.array_split(tm, 4)
def inner():
    for f in folds:
        h = np.isin(A_[tr], f) | np.isin(B_[tr], f); yield tr[~h], tr[h]
IN = list(inner()); mu, sd = YR[tr].mean(0), YR[tr].std(0); ho = np.r_[va, te]
def fit_reg(mk, X, a, b, k):
    e = mk(**k); m0, s0 = YR[a].mean(0), YR[a].std(0); Z = (YR[a] - m0) / s0
    if isinstance(e, HistGradientBoostingRegressor): return np.column_stack([clone(e).fit(X[a], Z[:, j]).predict(X[b]) for j in range(8)]) * s0 + m0
    return e.fit(X[a], Z).predict(X[b]) * s0 + m0
summary = []
def save(name, PR, PC, cfg, t):
    o = pd.DataFrame(dict(seed=SEED, model=name, partition=["val"] * len(va) + ["test"] * len(te), A=A_[ho], B=B_[ho]))
    for j, c in enumerate(REG): o["p|" + c] = PR[:, j]
    if PC is not None:
        for j, c in enumerate(CLS): o["p|" + c] = PC[:, j]
    tag = "".join(ch if ch.isalnum() else "_" for ch in name); o.to_csv(OUT / f"baseline_preds/s{SEED}_{tag}.csv", index=False, float_format="%.6g")
    (OUT / f"baseline_preds/s{SEED}_{tag}.json").write_text(json.dumps(dict(model=name, seed=SEED, config=cfg, seconds=round(t, 1)), default=str, indent=1))
    e = abs(PR - YR[ho]); n = len(va); print(f"s{SEED} {name:55s} val {e[:n].mean():.4f} test {e[n:].mean():.4f} | acc val {np.nan if PC is None else (PC[:n] == YC[va]).mean():.3f} test {np.nan if PC is None else (PC[n:] == YC[te]).mean():.3f} | {t:.0f}s {cfg}", flush=True)
if not WANT or "trivial" in WANT:
    maj = np.array([np.bincount(YC[tr][:, j]).argmax() for j in range(5)]); save("training mean / majority class", np.tile(mu, (len(ho), 1)), np.tile(maj, (len(ho), 1)), {}, 0)
for name, (fs, mr, gr, mc, gc) in MODELS.items():
    if WANT and not any(w in name for w in WANT): continue
    t0 = time.time(); X = FEAT[fs]; cfg = {}
    sc = [np.mean([(abs(fit_reg(mr, X, a, b, k) - YR[b]) / sd).mean(0) for a, b in IN], axis=0).mean() for k in gr]; kb = gr[int(np.argmin(sc))]; cfg["regression"] = [kb, round(min(sc), 4)]
    PR = fit_reg(mr, X, tr, ho, kb); PC = None
    if mc:
        PC = np.zeros((len(ho), 5), int)
        for j, c in enumerate(CLS):
            s = [np.mean([f1_score(YC[b, j], mc(**k).fit(X[a], YC[a, j]).predict(X[b]), average="macro", labels=np.unique(YC[b, j]), zero_division=0) for a, b in IN]) for k in gc]
            kc = gc[int(np.argmax(s))]; cfg[c] = [kc, round(max(s), 4)]; PC[:, j] = mc(**kc).fit(X[tr], YC[tr, j]).predict(X[ho])
    save(name, PR, PC, cfg, time.time() - t0)
