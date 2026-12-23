"""Batch screen of the test pairs (Pareto front and compromise score)."""
import argparse, os, sys, random
from pathlib import Path
os.environ["HYBRID_DISABLE_LITERATURE"] = "1"          # literature is not used in the batch screen
os.environ["HYBRID_DISABLE_STRUCTURED_REPORT"] = "1"
import numpy as np, torch, yaml
P = Path(__file__).resolve().parents[1]; E2E = P / "e2e_pipeline"
sys.path.insert(0, str(E2E / "scripts"))
import run_testset_recommendation as R
a = argparse.ArgumentParser()
for k in ("ckpt", "data", "background", "out"): a.add_argument(f"--{k}", type=Path, required=True)
a.add_argument("--seed", type=int, default=123); a.add_argument("--threads", type=int, default=3)
a = a.parse_args(); torch.set_num_threads(a.threads)
c = yaml.safe_load((E2E / "configs/project.yaml").read_text())
C = E2E / "surrogate/codes"
c["bootstrap"]["python_paths"] = [str(C.parent), str(C), str(E2E / "src")]
c["surrogate"].update(project_root=str(C.parent), codes_dir=str(C), monomer_dir=str(P / "data/Monomer_Inputs"),
    output_path=str(a.data.resolve()), ckpt_path=str(a.ckpt.resolve()), num_workers=0, device="cpu")
c["global_context"]["background_json_path"] = str(a.background.resolve())
c["report"]["protocol_yaml"] = str(E2E / "configs/report_protocol.yaml")
a.out.mkdir(parents=True, exist_ok=True)
cfg = a.out / "config_used.yaml"; cfg.write_text(yaml.safe_dump(c, sort_keys=False))
random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
pl = R.HybridReportPipeline(R.ProjectSettings.from_yaml(cfg))
pay, truth = R.discover_pairs_and_truth(pl, "test", None, None)
cand = [R.evaluate_case(pl, p, use_literature=False, truth=truth.get(f"d{p['donor_idx']}_a{p['acceptor_idx']}")) for p in pay]
R.assign_compromise_scores(cand); front = R.pareto_front(cand)
short = sorted(front, key=lambda z: z.compromise_score, reverse=True)
ranked = R.deterministic_rank(short[:R.SHORTLIST_DEFAULT], R.FINAL_RECOMMEND_DEFAULT)
R.write_candidates_csv(a.out / "all_candidates.csv", cand)
R._dump_json(a.out / "all_candidates.json", [z.__dict__ for z in cand])
R._dump_json(a.out / "pareto_shortlist.json", [z.__dict__ for z in front])
R._dump_json(a.out / "recommendations.json", ranked)
print("pairs", len(cand), "pareto", len(front)); print([(z.pair_key, round(z.compromise_score, 4)) for z in short[:8]])
