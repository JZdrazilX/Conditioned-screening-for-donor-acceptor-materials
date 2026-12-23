"""Figure 2 panels b-e from a local explanation folder. usage: fig2.py LOCAL_DIR OUT_STEM [A3_B5]"""
import json, sys
from pathlib import Path
import matplotlib as mpl; mpl.use("Agg")
import matplotlib.pyplot as plt, numpy as np, pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch
d, stem = Path(sys.argv[1]), Path(sys.argv[2]); stem.parent.mkdir(parents=True, exist_ok=True); tag = sys.argv[3] if len(sys.argv) > 3 else "A3_B5"
mpl.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "pdf.fonttype": 42, "svg.fonttype": "none", "savefig.dpi": 300})
side = pd.read_csv(d / f"figure2_side_modality_{tag}.csv"); rel = pd.read_csv(d / f"figure2_reliance_{tag}.csv")
fam = pd.read_csv(d / f"figure2_family_summary_{tag}.csv").sort_values("share", ascending=False).head(10)[::-1]
ns = json.loads((d / f"local_xai_bundle_{tag}.json").read_text())["neighbor_support"]
BAL = LinearSegmentedColormap.from_list("b", ["#A3D2EE", "#E1EDF5", "#EDEAE1", "#FBE3C8", "#FF8C00"])
fig = plt.figure(figsize=(14, 9.8)); gs = fig.add_gridspec(2, 2, height_ratios=[1.28, 1], wspace=.36, hspace=.33, left=.08, right=.95, top=.94, bottom=.07)
def title(ax, l, t): ax.text(-.14, 1.07, l, transform=ax.transAxes, fontsize=16, fontweight="bold"); ax.text(-.07, 1.07, t, transform=ax.transAxes, fontsize=15, fontweight="bold")
def heat(ax, m, rows, cols, cmap, white, bold, lab):
    im = ax.imshow(m, aspect="auto", cmap=cmap, vmin=0, vmax=1)
    for (i, j), v in np.ndenumerate(m):
        ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=9, fontweight="bold" if v >= bold else None, color="white" if v >= white else "#222")
    ax.set_xticks(range(4), cols); ax.set_yticks(range(len(rows)), rows)
    ax.set_xticks(np.arange(.5, 3), minor=True); ax.set_yticks(np.arange(.5, len(rows) - 1), minor=True)
    ax.grid(which="minor", color="white", lw=1.3); ax.tick_params(which="both", length=0); ax.spines[:].set_visible(False)
    fig.colorbar(im, ax=ax, fraction=.032, pad=.03).set_label(lab)
a = fig.add_subplot(gs[0, 0]); title(a, "b", "Molecular side local explanations")
heat(a, side.iloc[:, 2:6].to_numpy(float), side.label, ["descriptor\nA", "descriptor\nB", "graph\nA", "graph\nB"], BAL, 9, .75, "relative side share")
a = fig.add_subplot(gs[0, 1]); title(a, "c", "Reliance across local perturbations")
heat(a, rel.iloc[:, 2:6].to_numpy(float), rel.label, ["remove\ndescriptors", "remove\ngraph", "mask\nside A", "mask\nside B"], "Blues", .6, .8, "relative score change")
a = fig.add_subplot(gs[1, 0]); title(a, "d", "Local feature families")
col = {"descriptor": "#0B5CB5", "graph": "#0A9018"}
a.barh(fam.family, fam.share, color=fam.source.map(col), height=.7, zorder=2)
for i, v in enumerate(fam.share): a.text(v + .006, i, f"{v:.2f}", va="center", color="#555")
a.set_xlim(0, fam.share.max() * 1.14); a.set_xlabel("mean share across endpoints"); a.grid(axis="x", color="#CCC", zorder=0); a.set_axisbelow(True); a.spines[["top", "right"]].set_visible(False)
a.legend(handles=[Patch(color=col["descriptor"], label="descriptor IG"), Patch(color=col["graph"], label="graph saliency")], frameon=False, loc="lower right")
a = fig.add_subplot(gs[1, 1]); title(a, "e", "Support in learned space")
v = [ns["distance_summary"][k] for k in ("nearest_distance", "median_distance", "q90_distance")]
a.plot(range(3), v, color="#5B6490", lw=2); a.scatter(range(3), v, s=75, c=["#0A9472", "#808080", "#808080"], edgecolors="white", zorder=3)
a.set_xticks(range(3), ["nearest", "median", "90th pct."]); a.set_ylabel("latent distance"); a.set_ylim(0, max(v) * 1.18); a.set_xlim(-.12, 2.12)
a.text(.03, .92, f"OOD score = {ns['ood_score']:.2f}", transform=a.transAxes, fontsize=11, fontweight="bold", va="center", bbox=dict(fc="white", ec="#BBB"))
a.text(.97, .05, "nearest pairs\n" + "\n".join(f"{i}: A={r['pair_A_idx']}, B={r['pair_B_idx']}" for i, r in enumerate(ns["nearest_examples"][:3], 1)), transform=a.transAxes, ha="right", multialignment="left", bbox=dict(fc="white", ec="#BBB"))
for e in ("png", "pdf", "svg"): fig.savefig(f"{stem}.{e}", facecolor="white", bbox_inches="tight")
