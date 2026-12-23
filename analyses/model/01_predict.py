"""Predict all 2,440 pairs with DFT_N/best_reg, original order and with sides A and B swapped at the input. Swapped outputs are mapped back to the original A/B frame."""
from common import *
import torch, time; torch.set_num_threads(3)
import xai_surrogate_utils as X
ctx = X.load_xai_context(codes_dir=C, monomer_dir=MON, output_path=LAB, ckpt_path=CKPT, split="monomer_disjoint", val_frac=.23, test_frac=.02, seed=123, batch_size=128, num_workers=0, device=torch.device("cpu"))
ctx.model.eval(); xs = ctx.bundle.x_scaler; ys = ctx.bundle.y_scaler; n = 40
def run(x, A, B):
    with torch.no_grad(): o = ctx.model(x, A, B)
    return ys.inverse_transform(o["y_reg"]).numpy(), torch.softmax(o["y_cls_multi_logits"], -1).numpy(), torch.sigmoid(o["y_cls_bin_logits"]).numpy()
rows = []; tr, va, te, _ = split()
for name, ld, idx in (("train", ctx.bundle.train_loader, tr), ("val", ctx.bundle.val_loader, va), ("test", ctx.bundle.test_loader, te)):
    ld = torch.utils.data.DataLoader(ld.dataset, batch_size=128, shuffle=False, collate_fn=L.graph_pair_collate)
    for b in ld:
        raw = xs.inverse_transform(b["x"]); sw = xs.transform(torch.cat([raw[:, n:], raw[:, :n]], 1))
        r, m, z = run(b["x"], b["A"], b["B"]); r2, m2, z2 = run(sw, b["B"], b["A"])
        m2 = m2[:, :, ::-1]; z2 = z2[:, [0, 2, 1]]                       # class 1<->4, 2<->3; D-rich <-> A-rich
        for i, (a, c) in enumerate(b["pair_idx"].tolist()):
            d = dict(partition=name, A=a, B=c)
            for tag, (R_, M_, Z_) in dict(p=(r, m, z), s=(r2, m2, z2)).items():
                d.update({f"{tag}|{t}": R_[i, j] for j, t in enumerate(REG)})
                for j, t in enumerate(MULTI): d.update({f"{tag}|{t}|{k+1}": M_[i, j, k] for k in range(4)}); d[f"{tag}|{t}"] = int(M_[i, j].argmax()) + 1
                for j, t in enumerate(BIN): d[f"{tag}|{t}|prob"] = Z_[i, j]; d[f"{tag}|{t}"] = int(Z_[i, j] >= .5)
            rows.append(d)
p = pd.DataFrame(rows).merge(df.rename(columns={c: "y|" + c for c in [*REG, *CLS]}), left_on=["A", "B"], right_on=["Mol_A_idx", "Mol_B_idx"]).drop(columns=["Mol_A_idx", "Mol_B_idx"])
assert len(p) == len(df) == 2440; p.to_csv(OUT / "surrogate_predictions.csv", index=False, float_format="%.6g")
q = p[p.partition != "train"]; print(len(q), {t: round(abs(q["p|" + t] - q["y|" + t]).mean(), 4) for t in REG}, {t: round((q["p|" + t] == q["y|" + t]).mean(), 4) for t in CLS})
v = p[p.partition == "val"]; print("val mean MAE", np.mean([abs(v["p|" + t] - v["y|" + t]).mean() for t in REG]), "stored", ctx.ckpt["val_metrics"]["reg_mae"])
