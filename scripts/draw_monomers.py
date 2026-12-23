"""Rebuild monomers from the atom/bond tables (no other source) and draw them. usage: draw_monomers.py MONOMER_DIR OUT_DIR IDX:COLOR..."""
import sys
from pathlib import Path
from rdkit import Chem
from rdkit.Chem import Descriptors, rdDepictor, rdMolDescriptors
from rdkit.Chem.Draw import rdMolDraw2D
D, O = Path(sys.argv[1]), Path(sys.argv[2]); O.mkdir(parents=True, exist_ok=True); rdDepictor.SetPreferCoordGen(True)
rows = lambda f: [l.split() for l in f.read_text().splitlines() if l.strip() and not l.startswith("#")]
def build(i):
    m = Chem.RWMol(); ix = {}
    for r in rows(D / f"AMol-{i}-atominfo-fin.dat"):
        a = Chem.Atom(int(float(r[1]))); a.SetIsAromatic(int(float(r[3])) == 1 and a.GetAtomicNum() > 1); a.SetNoImplicit(True); ix[int(r[0])] = m.AddAtom(a)
    for r in rows(D / f"AMol-{i}-bondinfo-fin.dat"):
        bt = float(r[3]); t = {1.0: "SINGLE", 2.0: "DOUBLE", 3.0: "TRIPLE", 1.5: "AROMATIC", 12.0: "AROMATIC"}[bt]
        m.AddBond(ix[int(r[1])], ix[int(r[2])], getattr(Chem.BondType, t)); m.GetBondBetweenAtoms(ix[int(r[1])], ix[int(r[2])]).SetIsAromatic(t == "AROMATIC")
    m = m.GetMol(); Chem.SanitizeMol(m); mw = float(rows(D / f"AMol-{i}-molinfo-fin.dat")[0][3])
    h = Chem.RemoveHs(m); print(i, Chem.MolToSmiles(h), rdMolDescriptors.CalcMolFormula(m), "MW %.3f table %.3f" % (Descriptors.MolWt(m), mw)); assert abs(Descriptors.MolWt(m) - mw) < .05
    return h
for a in sys.argv[3:]:
    i, c = a.split(":"); m = Chem.MolFromSmiles(Chem.MolToSmiles(build(int(i)))); rgb = tuple(int(c[k:k + 2], 16) / 255 for k in (0, 2, 4))
    for ext, C in (("png", rdMolDraw2D.MolDraw2DCairo), ("svg", rdMolDraw2D.MolDraw2DSVG)):
        d = C(1500, 1200); o = d.drawOptions(); o.updateAtomPalette({-1: rgb}); o.setAtomPalette({-1: rgb}); o.addStereoAnnotation = False; o.explicitMethyl = True; o.bondLineWidth = 9; o.clearBackground = ext == "svg"; o.minFontSize = 72; o.maxFontSize = 80; o.padding = .06
        rdMolDraw2D.PrepareAndDrawMolecule(d, m); d.FinishDrawing(); t = d.GetDrawingText(); (O / f"mol_{i}.{ext}").write_bytes(t if isinstance(t, bytes) else t.encode())
