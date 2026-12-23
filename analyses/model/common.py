"""Shared paths, data, split and metrics. Model of record: DFT_N/best_reg.pt; labels: Output-data-v2.dat; split seed 123."""
import os, sys
os.environ.setdefault("OMP_NUM_THREADS", "3"); os.environ["PYTHONDONTWRITEBYTECODE"] = "1"; sys.dont_write_bytecode = True
from pathlib import Path
import numpy as np, pandas as pd, warnings
warnings.filterwarnings("ignore")
OUT = Path(__file__).resolve().parent; P = OUT.parents[1]; C = P / "e2e_pipeline/surrogate/codes"; MON = P / "data/Monomer_Inputs"
LAB = P / "data/Output-data-v2.dat"; CKPT = P / "checkpoints/DFT_N/best_reg.pt"
sys.path.insert(0, str(C))
import loader as L
df = L.load_output_df(LAB); REG, MULTI, BIN = L.target_columns(df); CLS = [*MULTI, *BIN]
M = pd.concat([L.read_whitespace_table_with_header(MON / f"AMol-{i}-molinfo-fin.dat") for i in range(76)]).set_index("MolIdx"); DESC = list(M.columns)
UNIT = {"S1_Excitation_Energy": "eV", "S1_Oscillator_Strength": "dimensionless", "S1_Dominant_Omega": "dimensionless", "BS_Excitation_Energy": "eV",
        "BS_Oscillator_Strength": "dimensionless", "BS_Dominant_Omega": "dimensionless", "EA": "eV", "IP": "eV"}
CLASSNAMES = {**{m: {1: "LE(D) A->A", 2: "CT(D->A) A->B", 3: "CT(A->D) B->A", 4: "LE(A) B->B"} for m in MULTI}, **{b: {0: "Unfavorable", 1: "Favorable"} for b in BIN}}
SHORT = {"AB+AB_AA+BB": "DA stacking", "AB+AB+A_AB+AA+B": "D-rich stacking", "AB+AB+B_AB+BB+A": "A-rich stacking"}
def split(seed=123):
    tr, va, te, m = L.make_monomer_disjoint_split(df, .23, .02, seed); return tr, va, te, m
def Xdesc(d): return np.hstack([M.loc[d.Mol_A_idx].to_numpy(float), M.loc[d.Mol_B_idx].to_numpy(float)])
def reg_metrics(y, p):
    e = p - y; ss = ((y - y.mean()) ** 2).sum(); return dict(MAE=np.abs(e).mean(), RMSE=np.sqrt((e ** 2).mean()), R2=1 - (e ** 2).sum() / ss, bias=e.mean())
def cls_metrics(y, p):
    from sklearn.metrics import accuracy_score, f1_score
    k = np.unique(y); rec = np.array([(p[y == c] == c).mean() for c in k])   # balanced accuracy over classes present in y
    return dict(accuracy=accuracy_score(y, p), balanced_accuracy=rec.mean(), macro_F1=f1_score(y, p, labels=k, average="macro", zero_division=0), n_classes_present=len(k))
