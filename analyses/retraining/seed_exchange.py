"""Which objectives make the ranking differ between training seeds: exchange the confidence objectives (or the properties) between models."""
import itertools, numpy as np
from summary import *
S = ["published"] + [f"full_s{i}" for i in range(124, 128)]; R = [Run(n) for n in S]; m = R[0].sel["test"]
def obj(r, k):
    b = np.c_[.75 * np.exp(-(r.MC[k] / r.Z["tstd"]) / .5), r.Z["pm"].max(2), np.abs(r.Z["pb"] - .5) * 2]; C = (.45 * b + .25 * r.ood[:, None] + .20 * r.ov)[m]; return np.c_[-r.osc[m], r.P2[m], C[:, r.core].mean(1), -(C < .5).sum(1)]
O = [[obj(r, k) for k in range(10)] for r in R]
def short(f): return set(np.where(np.mean([front(f(k)) for k in range(10)], 0) >= .5)[0])
def J(L): return np.mean([len(a & b) / len(a | b) for a, b in itertools.combinations(L, 2)]).round(3)
print("reference", J([short(lambda k: O[i][k]) for i in range(5)]))
print("same confidence (from model c), own properties", [J([short(lambda k: np.c_[O[i][k][:, :2], O[c][k][:, 2:]]) for i in range(5)]) for c in range(5)])
print("same properties (from model c), own confidence", [J([short(lambda k: np.c_[O[c][k][:, :2], O[i][k][:, 2:]]) for i in range(5)]) for c in range(5)])
i5 = list(R[0].pairs[m]).index("d3_a5"); print("d3_a5 on shortlist, own properties + confidence of the published model", [i5 in short(lambda k: np.c_[O[i][k][:, :2], O[0][k][:, 2:]]) for i in range(5)], "| published properties + own confidence", [i5 in short(lambda k: np.c_[O[0][k][:, :2], O[i][k][:, 2:]]) for i in range(5)])
