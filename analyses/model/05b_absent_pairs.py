"""Which pairs are absent from the 2,850 possible ones? Absent pairs are oriented by the mid-gap rule before comparing."""
from common import *
import itertools
have = {tuple(sorted(t)) for t in zip(df.Mol_A_idx, df.Mol_B_idx)}; r = []
for ph in ("vac", "dcm"):
    H, U = M[f"HOMO(QM,{ph})"], M[f"LUMO(QM,{ph})"]
    for i, j in itertools.combinations(range(76), 2):
        a, b = (i, j) if H[i] + U[i] > H[j] + U[j] else (j, i); r.append(dict(phase=ph, A=a, B=b, present=(i, j) in have, dHOMO=H[a] - H[b], dLUMO=U[a] - U[b]))
t = pd.DataFrame(r); t["dMID"] = (t.dHOMO + t.dLUMO) / 2; t["staggered"] = (t.dHOMO > 0) & (t.dLUMO > 0)   # both levels of A above B
o = t.groupby(["phase", "present"]).agg(n=("dMID", "size"), median_dMID=("dMID", "median"), share_dMID_below_0p1=("dMID", lambda x: (x < .1).mean()), share_dMID_below_0p2=("dMID", lambda x: (x < .2).mean()), staggered_share=("staggered", "mean"), median_dHOMO=("dHOMO", "median"), median_dLUMO=("dLUMO", "median")).round(4).reset_index(); o.to_csv("roles_absent_pairs.csv", index=False); print(o.to_string())
v = t[t.phase == "vac"]; print("vacuum, staggered vs present"); print(pd.crosstab(v.staggered, v.present)); print("near-degenerate vs present"); print(pd.crosstab(pd.cut(v.dMID, [0, .05, .1, .2, .5, 9]), v.present))
w = v[v.staggered]; print("staggered and absent", (~w.present).sum(), "min(dHOMO,dLUMO) of staggered: present/absent quantiles", w.assign(m=w[["dHOMO", "dLUMO"]].min(axis=1)).groupby("present").m.describe().round(3).to_string())
