"""Figure 4 data panels (b table, d, e) drawn from the result files. Panels d and e use the mean over the MC-dropout repeats in SCREEN_DIR/mc_stability.json. usage: fig4_panels.py SCREEN_DIR REPORT_JSON OUT_STEM"""
import json, sys
from pathlib import Path
import matplotlib as mpl; mpl.use("Agg")
import matplotlib.pyplot as plt
mpl.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "pdf.fonttype": 42, "svg.fonttype": "none", "savefig.dpi": 300})
scr, rep, stem = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]; Path(stem).parent.mkdir(parents=True, exist_ok=True)
mc = json.loads((scr / "mc_stability.json").read_text()); inc = mc["front_inclusion"]
C = {c["pair_key"]: c for c in json.loads((scr / "all_candidates.json").read_text())}
for k, (cf, lo, sc) in mc["mean_conf_low_score"].items():
    C[k]["metrics"].update(core_confidence_mean=cf, low_confidence_count=lo); C[k]["compromise_score"] = sc; C[k]["inc"] = inc.get(k, 0)
front = sorted((c for c in C.values() if c["inc"] >= .5), key=lambda c: -c["compromise_score"]); top = front[:5]
r = json.loads(rep.read_text()); pred, conf = r["predictions"]["flat"], r["confidence"]
BAND = {"high": "#1A8F3C", "medium": "#F5B400", "low": "#C8102E"}
fig = plt.figure(figsize=(15, 9)); gs = fig.add_gridspec(2, 2, width_ratios=[1.75, 1], hspace=.32, wspace=.2, left=.03, right=.97, top=.92, bottom=.08)
def head(ax, l, t, s): ax.text(0, 1.07, l, transform=ax.transAxes, fontsize=16, fontweight="bold"); ax.text(.045 if l != "e" else .07, 1.07, t, transform=ax.transAxes, fontsize=13, fontweight="bold"); ax.text(1, 1.07, s, transform=ax.transAxes, ha="right", color="#444")
def table(ax, cols, rows, w):
    ax.axis("off"); t = ax.table(cellText=rows, colLabels=cols, colWidths=w, cellLoc="center", bbox=[0, 0, 1, 1]); t.auto_set_font_size(False); t.set_fontsize(9.5)
    for (i, _), c in t.get_celld().items(): c.set_edgecolor("#D5DAE3"); c.set_facecolor("#F3F6FB" if i == 0 else "white"); (i == 0) and c.set_text_props(fontweight="bold")
    return t
a = fig.add_subplot(gs[0, 0]); head(a, "b", "Single-pair report", f"pair: {rep.stem}")
T = [("S1 excitation energy (eV)", "S1_Excitation_Energy"), ("BS excitation energy (eV)", "BS_Excitation_Energy"), ("EA (eV)", "EA"), ("IP (eV)", "IP"), ("S1 oscillator strength", "S1_Oscillator_Strength"), ("BS oscillator strength", "BS_Oscillator_Strength"), ("S1 character", "S1_Character"), ("BS character", "BS_Character"), ("AB+AB_AA+BB", "AB+AB_AA+BB"), ("AB+AB+A_AB+AA+B", "AB+AB+A_AB+AA+B"), ("AB+AB+B_AB+BB+A", "AB+AB+B_AB+BB+A")]
def side(k):
    s = r["global_context"][k]["side_responsibility"]; return max(s, key=s.get)
val = lambda p: f"{p['value']:.3f}" if p["kind"] == "regression" else p["display_value"]
t = table(a, ["Property", "Prediction", "Type", "Confidence", "Global side"], [[n, val(pred[k]), pred[k]["kind"], f"{conf[k]['band']} ({conf[k]['score']:.3f})", side(k)] for n, k in T], [.28, .21, .14, .2, .17])
for i, (_, k) in enumerate(T, 1): t[i, 3].set_text_props(color=BAND[conf[k]["band"]], fontweight="bold")
a = fig.add_subplot(gs[0, 1]); head(a, "", "Confidence profile", "all 13 outputs")
o = sorted(((k, v) for k, v in conf.items()), key=lambda x: x[1]["score"])
a.barh([k.replace("_", " ") for k, _ in o], [v["score"] for _, v in o], color=[BAND[v["band"]] for _, v in o], height=.68)
for x in (.5, .75): a.axvline(x, color="#777", ls="--", lw=1)
a.set_xlim(0, 1); a.set_xlabel("confidence score"); a.spines[["top", "right"]].set_visible(False); a.tick_params(axis="y", length=0, labelsize=8)
m = lambda c, k: c["metrics"][k]
a = fig.add_subplot(gs[1, 0]); head(a, "d", "Batch recommendation", f"top 5 of {len(front)} pairs on the Pareto front in ≥50% of {mc['n_seeds']} repeats")
table(a, ["Rank", "Pair", "S1 osc.\nstrength (↓)", "P(S1 char = 2)\n(↑)", "Core confidence\nmean (↑)", "Low-conf.\ncount (↓)", "Compromise\nscore (↑)", "On front\n(% repeats)"], [[i, c["pair_key"], f"{m(c,'s1_oscillator_strength'):.4f}", f"{m(c,'s1_character_class2_probability'):.4f}", f"{m(c,'core_confidence_mean'):.3f}", f"{m(c, 'low_confidence_count'):.1f}", f"{c['compromise_score']:.3f}", f"{100 * c['inc']:.0f}"] for i, c in enumerate(top, 1)], [.07, .12, .14, .16, .17, .11, .13, .13])
a = fig.add_subplot(gs[1, 1]); head(a, "e", "Trade-off map", "number = rank in panel d")
for c in front:
    f = c in top; a.scatter(m(c, "s1_oscillator_strength"), m(c, "core_confidence_mean"), s=40 + 55 * m(c, "low_confidence_count"), color="#2D6CB5" if f else "#C9D3E2", edgecolors="#1F4E87" if f else "#9AA8BD", alpha=.8, zorder=3 if f else 2)
    if f: a.annotate(str(top.index(c) + 1), (m(c, "s1_oscillator_strength"), m(c, "core_confidence_mean")), xytext={3: (-13, 3), 4: (7, -11), 5: (-3, 9)}.get(top.index(c) + 1, (7, 5)), textcoords="offset points", fontsize=10, fontweight="bold", color="#1637A8")
a.set_xlabel("S1 oscillator strength (↓)"); a.set_ylabel("core confidence mean (↑)"); a.grid(color="#E6E6E6"); a.set_axisbelow(True); a.margins(.12); a.spines[["top", "right"]].set_visible(False)
a.text(.98, .03, "mean of repeats; marker size: low-confidence count", transform=a.transAxes, ha="right", fontsize=8, color="#555")
for e in ("png", "pdf", "svg"): fig.savefig(f"{stem}.{e}", facecolor="white", bbox_inches="tight")
