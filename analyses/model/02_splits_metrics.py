"""Splits and endpoint metrics of DFT_N/best_reg."""
from common import *
from sklearn.metrics import precision_recall_fscore_support, confusion_matrix
import json
pd.set_option("display.width", 220); pd.set_option("display.max_columns", 30); pd.set_option("display.max_rows", 200)
tr, va, te, m = split(); T, V, E = map(set, (m["train_monomers"], m["val_monomers"], m["test_monomers"])); D = {"train": df.iloc[tr], "val": df.iloc[va], "test": df.iloc[te]}
D["holdout"] = pd.concat([D["val"], D["test"]])
print("monomers", len(T), len(V), len(E), "| val", sorted(V), "test", sorted(E)); assert not (T & V or T & E or V & E) and len(T | V | E) == 76
print("possible unordered pairs 2850, present", len(df), "self", (df.Mol_A_idx == df.Mol_B_idx).sum(), "both orders", len(df) - len({tuple(sorted(t)) for t in zip(df.Mol_A_idx, df.Mol_B_idx)}))
r = []
for n, d in D.items():
    un = d.Mol_A_idx.isin(V | E).astype(int) + d.Mol_B_idx.isin(V | E).astype(int); assert (un > 0).all() == (n != "train")
    r.append(dict(partition=n, assigned_monomers={"train": len(T), "val": len(V), "test": len(E), "holdout": len(V | E)}[n], monomers_appearing_in_pairs=len(set(d.Mol_A_idx) | set(d.Mol_B_idx)), pairs=len(d), pair_share=round(len(d) / len(df), 4),
        pairs_one_unseen=int((un == 1).sum()), pairs_two_unseen=int((un == 2).sum()),
        two_unseen_test_plus_val_monomer=int(((d.Mol_A_idx.isin(E) & d.Mol_B_idx.isin(V)) | (d.Mol_B_idx.isin(E) & d.Mol_A_idx.isin(V))).sum()), two_unseen_both_test=int((d.Mol_A_idx.isin(E) & d.Mol_B_idx.isin(E)).sum()), two_unseen_both_val=int((d.Mol_A_idx.isin(V) & d.Mol_B_idx.isin(V)).sum())))
S = pd.DataFrame(r); S.to_csv("splits_summary.csv", index=False); print(S.T)
print("test pairs per test monomer", {i: int(((D["test"].Mol_A_idx == i) | (D["test"].Mol_B_idx == i)).sum()) for i in E}, "as donor/acceptor", {i: (int((D["test"].Mol_A_idx == i).sum()), int((D["test"].Mol_B_idx == i).sum())) for i in E})
pd.DataFrame([dict(monomer=i, partition="train" if i in T else "val" if i in V else "test", pairs_as_A=int((df.Mol_A_idx == i).sum()), pairs_as_B=int((df.Mol_B_idx == i).sum())) for i in range(76)]).to_csv("splits_monomers.csv", index=False)
r = [dict(endpoint=c, partition=n, cls=k, class_name=CLASSNAMES[c][k], count=int((d[c] == k).sum()), share=round((d[c] == k).mean(), 4)) for c in CLS for n, d in D.items() for k in CLASSNAMES[c]]
CD = pd.DataFrame(r); CD.to_csv("splits_class_distribution.csv", index=False); print(CD.pivot_table(index=["endpoint", "class_name"], columns="partition", values="count", sort=False)[["train", "val", "test", "holdout"]].astype(int))
# metrics
p = pd.read_csv("surrogate_predictions.csv"); un = p.A.isin(V | E).astype(int) + p.B.isin(V | E).astype(int)
Q = {"train": p[p.partition == "train"], "val": p[p.partition == "val"], "test": p[p.partition == "test"], "holdout": p[p.partition != "train"], "holdout_one_unseen": p[un == 1], "holdout_two_unseen": p[un == 2], "val_one_unseen": p[(p.partition == "val") & (un == 1)], "val_two_unseen": p[(p.partition == "val") & (un == 2)]}
R = pd.DataFrame([dict(partition=n, n=len(q), endpoint=t, unit=UNIT[t], **reg_metrics(q["y|" + t].to_numpy(), q["p|" + t].to_numpy()), target_SD=q["y|" + t].std(ddof=0)) for n, q in Q.items() for t in REG]).round(6)
K = pd.DataFrame([dict(partition=n, n=len(q), endpoint=t, **cls_metrics(q["y|" + t].to_numpy(), q["p|" + t].to_numpy()), majority_share=round(q["y|" + t].value_counts(normalize=True).iloc[0], 4)) for n, q in Q.items() for t in CLS]).round(6)
R.to_csv("metrics_regression.csv", index=False); K.to_csv("metrics_classification.csv", index=False)
pc, cm = [], []
for n in ("val", "test", "holdout"):
    for t in CLS:
        k = list(CLASSNAMES[t]); y, q = Q[n]["y|" + t], Q[n]["p|" + t]; a = precision_recall_fscore_support(y, q, labels=k, zero_division=0)
        for i, c in enumerate(k): s = int(a[3][i]); npred = int((q == c).sum()); pc.append(dict(partition=n, endpoint=t, cls=c, class_name=CLASSNAMES[t][c], precision=round(a[0][i], 4) if npred else np.nan, recall=round(a[1][i], 4) if s else np.nan, F1=round(a[2][i], 4) if s else np.nan, support=s, predicted=npred))
        Z = confusion_matrix(y, q, labels=k); cm += [dict(partition=n, endpoint=t, true=CLASSNAMES[t][c], **{"pred " + CLASSNAMES[t][e]: int(Z[i, j]) for j, e in enumerate(k)}) for i, c in enumerate(k)]
PC = pd.DataFrame(pc); PC.to_csv("metrics_per_class.csv", index=False); pd.DataFrame(cm).to_csv("metrics_confusion_matrices.csv", index=False)
for n in ("val", "test", "holdout", "holdout_one_unseen", "holdout_two_unseen"): print("\n", n, len(Q[n]), "mean MAE %.4f" % R[R.partition == n].MAE.mean()); print(R[R.partition == n][["endpoint", "MAE", "RMSE", "R2", "bias", "target_SD"]].to_string(index=False)); print(K[K.partition == n][["endpoint", "accuracy", "balanced_accuracy", "macro_F1", "majority_share", "n_classes_present"]].to_string(index=False))
print(PC[PC.partition != "val"].to_string(index=False)); print(pd.DataFrame(cm).query("partition!='val'").to_string(index=False))
# checkpoint selection optimism
log = [json.loads(l) for l in open(P / "checkpoints/DFT_N/log.jsonl")]; e = [x for x in log if "epoch" in x]; g = np.array([x["reg_mae"] for x in e]); print("best epoch", g.argmin(), g.min(), "median MAE epochs 200-499", np.median(g[200:]), "min-max", g[200:].min(), g[200:].max(), "last", g[-1])
