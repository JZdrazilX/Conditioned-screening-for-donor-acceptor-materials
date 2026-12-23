"""Exact preservation of numbers and confidence labels: every number and band printed in a report (.md)
is parsed WITHOUT the project's renderer and compared with the structured record (.json) of the same report.
A printed number matches when it equals the stored value at the printed precision (half a unit in the last digit)."""
import csv, json, re, sys
from pathlib import Path
P = Path(__file__).resolve().parents[2]; OUT = Path(__file__).resolve().parent
SETS = {"reports": sorted((P / "results/reports").glob("d*.md"))}
NUM = r"-?\d+(?:\.\d+)?(?:e-?\d+)?"
rows, unclassified = [], []

def close(txt, val):
    if val is None: return False
    m = re.fullmatch(r"-?\d+(?:\.(\d+))?(?:e(-?\d+))?", txt); d = len(m[1] or ""); e = int(m[2] or 0)
    return abs(float(txt) - float(val)) <= 0.5 * 10 ** (e - d) * (1 + 1e-6) + 1e-12

def check(path):
    j = json.loads(path.with_suffix(".json").read_text()); md = path.read_text().split("\n")
    flat, conf, G, hits = j["predictions"]["flat"], j["confidence"], j["global_context"], j["literature_hits"]
    loc, nb = j["local_xai"]["tabular_ig"], j["local_xai"]["neighbor_support"]
    req = path.stem; grp = kind = None; sec = tgt = None; cnt = dict(feat=0, gfeat=0, audit=0, ale=0)
    def add(field, txt, val, k="number", t=None):
        ok = close(txt, val) if k == "number" else str(txt).lower() == str(val).lower()
        rows.append(dict(set=setname, report=path.stem, section=sec, target=t or tgt or "", field=field, kind=k, printed=txt, stored=val, match=int(ok)))
    def pred(txt, t, field):                       # "class 2 (p=0.999)" | "label 0 (p=0.02)" | number
        r = flat[t]; m = re.fullmatch(rf"(class|label) (\d+) \(p=({NUM})\)", txt)
        if m:
            add(field + " class/label", m[2], r.get("predicted_class", r.get("predicted_label")), "label", t)
            add(field + " probability", m[3], r["probability"] if r["kind"] == "binary" else r["confidence"], t=t)
        else: add(field, txt, r["value"], t=t)
    def badge(txt, t, field="badge"):
        m = re.search(rf"(high|medium|low) \(({NUM})\)", txt); add(field + " band", m[1], conf[t]["band"], "label", t); add(field + " score", m[2], conf[t]["score"], t=t)
    names = sorted(flat, key=len, reverse=True); T = "|".join(map(re.escape, names)); bands = [c["band"] for c in conf.values()]
    for ln in md:
        if ln.startswith("## "): sec, tgt = ln[3:], None; continue
        if ln.startswith("#### "): tgt = ln[5:].strip(); cnt = dict.fromkeys(cnt, 0); continue
        s = ln.strip()
        if not re.search(r"\d", s) and not re.search(r"\b(high|medium|low)\b", s): continue
        if sec in (None, "Literature context") or "Request ID" in s: continue      # model text is judged in table 03
        if m := re.fullmatch(rf"\| ({T}) \| (.+?) \| (\w+) \| (.+?) \| ([AB—]) \|", s):
            pred(m[2], m[1], "table output"); badge(m[4], m[1], "table"); sr = G[m[1]]["side_responsibility"]
            add("table side", m[5], "A" if sr["A"] >= sr["B"] else "B", "label", m[1]); continue
        if m := re.fullmatch(r"\*\*Estimated output:\*\* (.+)", s): pred(m[1].strip(), tgt, "estimated output"); continue
        if s.startswith("**Confidence:**"): badge(s, tgt, "target"); continue
        if m := re.fullmatch(rf"\*\*Headline:\*\* ({T}): (.+) with (\w+) confidence\.", s):
            pred(m[2], m[1], "headline"); add("headline band", m[3], conf[m[1]]["band"], "label"); continue
        if m := re.match(rf"For ({T}), the model (?:estimates|assigns|predicts) (.+?)\. Confidence is (\w+) \(score ({NUM})\)\.", s):
            pred(m[2], m[1], "sentence"); add("sentence band", m[3], conf[m[1]]["band"], "label"); add("sentence score", m[4], conf[m[1]]["score"]); continue
        if m := re.fullmatch(rf"- `([AB])::(.+)` \(attr=({NUM}), raw=({NUM})\)", s):
            f = loc[tgt]["top_features"][cnt["feat"]]; cnt["feat"] += 1
            add("local feature", f"{m[1]}::{m[2]}", f"{f['side']}::{f['base_feature']}", "label"); add("local attribution", m[3], f["attribution"]); add("local raw value", m[4], f["raw_value"]); continue
        if m := re.fullmatch(rf"- `([AB])::(.+)` \(mean \|attr\|=({NUM})\)", s):
            f = G[tgt]["top_global_features"][cnt["gfeat"]]; cnt["gfeat"] += 1
            add("global feature", f"{m[1]}::{m[2]}", f"{f['side']}::{f['base_feature']}", "label"); add("global attribution", m[3], f["mean_abs_attr"]); continue
        if m := re.fullmatch(rf"- Dominant side responsibility: \*\*([AB])\*\* \(A=({NUM}), B=({NUM})\)", s):
            sr = G[tgt]["side_responsibility"]; add("dominant side", m[1], "A" if sr["A"] >= sr["B"] else "B", "label"); add("side A", m[2], sr["A"]); add("side B", m[3], sr["B"]); continue
        if m := re.fullmatch(rf"- (.+): mean absolute prediction delta = ({NUM})", s):
            a = G[tgt]["audit_summary"][cnt["audit"]]; cnt["audit"] += 1; add("audit group", m[1], a["audit_group"], "label"); add("audit delta", m[2], a["mean_abs_prediction_delta"]); continue
        if m := re.fullmatch(rf"- `(.+)` in \[({NUM}), ({NUM})\], ALE=({NUM}), local distance=({NUM})", s):
            a = G[tgt]["ale_support"][cnt["ale"]]; cnt["ale"] += 1
            for lab, x, k in (("ALE left", m[2], "bin_left"), ("ALE right", m[3], "bin_right"), ("ALE", m[4], "ale"), ("ALE distance", m[5], "distance_to_local_value")): add(lab, x, a[k])
            continue
        # confidence reasons: values recomputed from the stored components, not from the stored sentence
        c = conf.get(tgt, {}).get("components", {}) if tgt else {}
        if re.search(r"MC-dropout std/train-std|Multiclass max probability|Binary probability margin|Latent OOD factor|feature overlap|Literature support factor|side asymmetry", s):
            import math
            for pat, val in ((r"std/train-std ratio = (%s)", -0.5 * math.log(c["base_model"] / 0.75) if flat[tgt]["kind"] == "regression" else None), (r"max probability = (%s)", c["base_model"]),
                             (r"margin from 0\.5 = (%s)", c["base_model"]), (r"OOD factor = (%s)", c["ood"]), (r"overlap = (%s)", c["local_global_overlap"]),
                             (r"support factor = (%s)", c["literature"]), (r"from (\d+) retrieved", len(hits)), (r"fraction = (%s)", c["side_dominance"])):
                if m := re.search((pat % NUM) if "%s" in pat else pat, s): add("reason: " + pat[:18].split("(")[0].strip(" ="), m[1], val)
            continue
        if sec == "Input summary":
            if m := re.search(r"(Donor|Acceptor) index:\*\* (\d+)", s): add(m[1].lower() + " index", m[2], j.get("_d" if m[1] == "Donor" else "_a", re.findall(r"\d+", req)[0 if m[1] == "Donor" else 1] if req != "report" else m[2]))
            continue
        if sec == "Confidence profile":
            if m := re.search(r"(High|Medium|Low) confidence targets:\*\* (\d+)", s): add("band count", m[2], bands.count(m[1].lower())); continue
            m = re.search(rf"\*\*(Most|Least) certain target:\*\* ({T}) \(", s); f = max if m[1] == "Most" else min
            add(m[1] + " certain", m[2], f(conf, key=lambda k: conf[k]["score"]), "label"); badge(s, m[2], "profile"); continue
        if sec == "Chemist-facing summary":
            R = lambda t: flat[t]["value"]; rest = s
            m = re.search(r"main estimated values are (.+?)\. The main", s)
            for part in m[1].split(", "): t, v = part.rsplit(" ", 1); add("summary value", v, R(t), t=t)
            m = re.search(r"categorical outcomes are (.+?)\. Taken", s)
            for part in m[1].split("; "): t = next(n for n in names if part.startswith(n + " ")); pred(part[len(t) + 1:], t, "summary")
            m = re.search(rf"excitation energ(?:y|ies).*?\(({NUM}) vs ({NUM})\)", s); o = ("S1", "BS") if "relatively close" in s else ("BS", "S1")
            for x, k in zip(m.groups(), o): add("summary excitation", x, R(k + "_Excitation_Energy"))
            if m := re.search(rf"non-negligible \(({NUM}) and ({NUM})\)", s):
                for x, k in zip(m.groups(), ("S1", "BS")): add("summary oscillator", x, R(k + "_Oscillator_Strength"))
            m = re.search(rf"omega metrics \(({NUM}) and ({NUM})\)", s)
            for x, k in zip(m.groups(), ("S1", "BS")): add("summary omega", x, R(k + "_Dominant_Omega"))
            m = re.search(rf"predicted EA \(({NUM})\) and IP \(({NUM})\)", s); add("summary EA", m[1], R("EA")); add("summary IP", m[2], R("IP"))
            m = re.search(r"mixed: (\d+) target\(s\) are high confidence, (\d+) are medium confidence, and (\d+) are low", s)
            for x, b in zip(m.groups(), ("high", "medium", "low")): add("summary count", x, bands.count(b))
            continue
        if sec == "Retrieved literature evidence":
            if m := re.fullmatch(rf"\| (\d+) \| (.+?) \| (.+?) \| ({NUM}) \|", s):
                h = hits[int(m[1]) - 1]; add("hit source", m[2], h["source"], "label"); add("hit chunk", m[3], h["chunk_id"], "label"); add("hit score", m[4], h["fused_score"])
            continue
        if sec == "Technical appendix":
            if m := re.search(rf"nearest distance=({NUM}), median distance=({NUM}), q90 distance=({NUM})", s):
                for x, k in zip(m.groups(), ("nearest_distance", "median_distance", "q90_distance")): add(k, x, nb["distance_summary"][k]); 
                continue
            if m := re.fullmatch(rf"- rank (\d+): A=(\d+), B=(\d+), distance=({NUM})", s):
                e = nb["nearest_examples"][int(m[1]) - 1]
                for x, k in zip(m.groups(), ("rank", "pair_A_idx", "pair_B_idx", "distance")): add("neighbour " + k, x, e[k])
                continue
        if sec in ("Quick takeaways", "Recommended next actions") or "Confidence is low, so" in s:
            low = [t for t in conf if conf[t]["band"] == "low"]
            for t in names:
                if ("especially" in s or "low-confidence targets:" in s) and re.search(re.escape(t) + r"(?=[,.])", s): add("listed as low", "low", conf[t]["band"], "label", t)
            if "Confidence is low, so" in s: add("caveat band", "low", conf[tgt]["band"], "label")
            if "Most targets fall in the medium" in s: add("no low band claimed", "0", len(low))
            continue
        if re.search(NUM, re.sub("|".join(map(re.escape, names)) + r"|S1|BS|0\.5|`[^`]*`", "", s)): unclassified.append((setname, path.stem, sec, s[:150]))
for setname, files in SETS.items():
    for f in files: check(f)
with open(OUT / "01_number_fidelity_all.csv", "w", newline="") as f: w = csv.DictWriter(f, rows[0]); w.writeheader(); w.writerows(rows)
agg = {}
for r in rows:
    for key in ((r["set"], r["report"]), (r["set"], "TOTAL")):
        a = agg.setdefault(key, dict(numbers=0, numbers_mismatch=0, labels=0, labels_mismatch=0, bands=0, bands_mismatch=0))
        k = "numbers" if r["kind"] == "number" else "labels"; a[k] += 1; a[k + "_mismatch"] += 1 - r["match"]
        if "band" in r["field"] and r["kind"] == "label": a["bands"] += 1; a["bands_mismatch"] += 1 - r["match"]
with open(OUT / "01_number_fidelity_summary.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["set", "report", *next(iter(agg.values()))])
    for k, a in sorted(agg.items()): w.writerow([*k, *a.values()]); print(k, a)
print("mismatches:", [r for r in rows if not r["match"]][:20]); print("numeric lines not covered:", len(unclassified), unclassified[:10])
