"""Batch screen with another global background. Predictions, local explanations and the dropout draw come from the stored screen,
because they do not depend on the background; global context, confidence, Pareto rule and compromise score are the project functions.
usage: rescreen.py STORED_SCREEN BACKGROUND_JSON OUT_DIR"""
import json, math, os, sys
from pathlib import Path
import yaml
os.environ["HYBRID_DISABLE_LITERATURE"] = "1"
P = Path(__file__).resolve().parents[1]; E = P / "e2e_pipeline"
for p in (E / "surrogate/codes", E / "src", E / "scripts"): sys.path.insert(0, str(p))
import run_testset_recommendation as R
from hybrid_pipeline.confidence import ConfidenceRuntime
from hybrid_pipeline.global_context import GlobalContextRuntime
src, bg, out = Path(sys.argv[1]), Path(sys.argv[2]).resolve(), Path(sys.argv[3]); out.mkdir(parents=True, exist_ok=True)
c = yaml.safe_load((src / "config_used.yaml").read_text()); c["global_context"]["background_json_path"] = str(bg); c["surrogate"]["analysis_split"] = json.loads(bg.read_text())["metadata"].get("analysis_split", "val")
(out / "config_used.yaml").write_text(yaml.safe_dump(c, sort_keys=False)); st = R.ProjectSettings.from_yaml(out / "config_used.yaml")
class Unit:
    def train_target_scale(self, t): return 1.0
G, F = GlobalContextRuntime(st), ConfidenceRuntime(Unit(), st); cand, dmax, dov = [], 0, 0
for z in json.loads((src / "all_candidates.json").read_text()):
    z = R.CandidateEval(**z); old = z.confidence; names = list(z.predictions)
    std = [{"target": t, "std": -.5 * math.log(old[t]["components"]["base_model"] / .75)} for t in names if z.predictions[t]["kind"] == "regression"]
    args = dict(flat_predictions=z.predictions, prediction_bundle={"uncertainty": {"regression_std": std}}, local_compact=z.local_compact, literature_hits=[])
    chk = F.assess(global_context=z.global_context, **args); dmax = max(dmax, max(abs(chk[t].score - old[t]["score"]) for t in names))
    z.global_context = G.summarize(names, z.local_compact); z.confidence = {t: v.model_dump() for t, v in F.assess(global_context=z.global_context, **args).items()}
    dov += sum(abs(z.confidence[t]["components"]["local_global_overlap"] - old[t]["components"]["local_global_overlap"]) > 1e-9 for t in names)
    z.metrics.update(confidence_mean=R._mean_confidence(z.confidence), core_confidence_mean=R._mean_confidence(z.confidence, sum((R.KEY_TARGET_GROUPS[k] for k in ("excitation_energy", "oscillator_strength", "redox")), [])), low_confidence_count=R._band_counts(z.confidence)["low"])
    z.pareto_objectives.update(maximize_confidence=float(z.metrics["core_confidence_mean"]), minimize_low_conf_count=float(z.metrics["low_confidence_count"])); cand.append(z)
print("stored scores reproduced with the stored background, max diff %.1e" % dmax); print("changed overlap values:", dov, "of", len(cand) * 13)
R.assign_compromise_scores(cand); front = R.pareto_front(cand); short = sorted(front, key=lambda z: z.compromise_score, reverse=True)
R.write_candidates_csv(out / "all_candidates.csv", cand); R._dump_json(out / "all_candidates.json", [z.__dict__ for z in cand]); R._dump_json(out / "pareto_shortlist.json", [z.__dict__ for z in front]); R._dump_json(out / "recommendations.json", R.deterministic_rank(short[:R.SHORTLIST_DEFAULT], R.FINAL_RECOMMEND_DEFAULT))
print("pairs", len(cand), "pareto", len(front)); print([(z.pair_key, round(z.compromise_score, 4)) for z in short[:8]])
