"""Size of the quantum-chemical problems (basis functions) for monomers and for the 2,440 pairs."""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "model")); sys.dont_write_bytecode = True
from common import *
TZ = {1: 6, 6: 31, 7: 31, 8: 31, 9: 31}; SV = {1: 5, 6: 14, 7: 14, 8: 14, 9: 14}      # def2-TZVP, def2-SVP (benzene: 222 and 114)
assert 6 * TZ[6] + 6 * TZ[1] == 222 and 6 * SV[6] + 6 * SV[1] == 114
at = [L.read_whitespace_table_with_header(MON / f"AMol-{i}-atominfo-fin.dat").atomic_num.astype(int).tolist() for i in range(76)]
t = np.array([sum(TZ[z] for z in a) for a in at]); s = np.array([sum(SV[z] for z in a) for a in at]); n = np.array([len(a) for a in at]); A, B = df.Mol_A_idx.to_numpy(), df.Mol_B_idx.to_numpy()
for nm, v in (("atoms", n), ("def2-TZVP", t), ("def2-SVP", s)): print(nm, "monomer mean %.0f (%d-%d)" % (v.mean(), v.min(), v.max()), "pair mean %.0f (%d-%d)" % ((v[A] + v[B]).mean(), (v[A] + v[B]).min(), (v[A] + v[B]).max()), "ratio of summed cost, cubic %.0f, quartic %.0f" % (((v[A] + v[B]).astype(float) ** 3).sum() / (v.astype(float) ** 3).sum(), ((v[A] + v[B]).astype(float) ** 4).sum() / (v.astype(float) ** 4).sum()), "per calculation %.1f / %.1f" % (((v[A] + v[B]).astype(float) ** 3).mean() / (v.astype(float) ** 3).mean(), ((v[A] + v[B]).astype(float) ** 4).mean() / (v.astype(float) ** 4).mean()))
