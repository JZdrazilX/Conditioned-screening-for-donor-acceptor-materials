"""Figure 3 b-f: runs notebooks/global_xai_panels.ipynb on a global explanation export. usage: fig3.py XAI_DIR OUT_DIR"""
import json, re, sys, zipfile
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
src_dir, out = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve(); out.mkdir(parents=True, exist_ok=True)
z = out / "xai_background_json.zip"
with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as f:
    for p in sorted(src_dir.glob("*.*")): f.write(p, p.name)
nb = json.loads((Path(__file__).resolve().parents[1] / "notebooks/global_xai_panels.ipynb").read_text())
s = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
def sub(p, r):
    global s
    s, n = re.subn(p, lambda m: r, s, flags=re.M); assert n == 1, (p, n)
sub(r"^ZIP_PATH = .*$", f"ZIP_PATH = Path({str(z)!r})"); sub(r"^OUTDIR = .*$", f"OUTDIR = Path({str(out)!r})")
# panel letters as in the paper (b, c, d, e, f)
sub(r'add_panel_label\(ax_gap, "e"', 'add_panel_label(ax_gap, "f"'); sub(r'add_panel_label\(ax_regime, "d"', 'add_panel_label(ax_regime, "e"')
sub(r'add_panel_label\(ax_stress, "c"', 'add_panel_label(ax_stress, "d"')
sub(r"^    # Side responsibility belongs to panel b;.*$", '    add_panel_label(ax_side, "c", x=-0.12, y=1.07)')
exec(compile(s, "global_xai_panels.ipynb", "exec"), {"__name__": "__main__", "display": print})
