"""Repeat the MC-dropout part of the screen with 50 seeds; all deterministic parts come from results/screen."""
import copy, json, math, sys
from pathlib import Path
import numpy as np, torch, yaml
P = Path(__file__).resolve().parents[1]; E = P / "e2e_pipeline"; C = E / "surrogate/codes"
for p in (C.parent, C, E / "src", E / "scripts"): sys.path.insert(0, str(p))
import xai_surrogate_utils as X, run_testset_recommendation as R
out = P / "results/screen"; torch.set_num_threads(6); N = 50; M = 16
base = [R.CandidateEval(**c) for c in json.loads((out / "all_candidates.json").read_text())]
s = yaml.safe_load((out / "config_used.yaml").read_text())["surrogate"]
ctx = X.load_xai_context(codes_dir=C, monomer_dir=(out / s["monomer_dir"]).resolve(), output_path=(out / s["output_path"]).resolve(), ckpt_path=(out / s["ckpt_path"]).resolve(),
    split="monomer_disjoint", val_frac=.23, test_frac=.02, seed=123, batch_size=126, num_workers=0, device=torch.device("cpu"))
b = X.move_batch(ctx, next(iter(ctx.bundle.test_loader)), ctx.device)
keys = [f"d{a}_a{c}" for a, c in b["pair_idx"].tolist()]; ix = {k: i for i, k in enumerate(keys)}; assert set(ix) == {c.pair_key for c in base}
ctx.model.eval(); names = list(ctx.y_reg_cols); tstd = ctx.bundle.y_scaler.std_.numpy()
with torch.no_grad(): pr = X.inverse_transform_reg(ctx, ctx.model(b["x"], b["A"], b["B"])["y_reg"]).numpy()
print("prediction check, max diff %.1e" % max(abs(pr[ix[c.pair_key], j] - c.predictions[n]["value"]) for c in base for j, n in enumerate(names)))
CORE = ["S1_Excitation_Energy", "BS_Excitation_Energy", "S1_Oscillator_Strength", "BS_Oscillator_Strength", "EA", "IP"]
g = lambda t, k: t[k] if isinstance(t, dict) else getattr(t, k)
chk = max(abs(np.mean([g(c.confidence[t], "score") for t in CORE]) - c.metrics["core_confidence_mean"]) for c in base); print("core mean check %.1e" % chk)
X._set_dropout_train_only(ctx.model, True); fr, tops, rows = [], [], {c.pair_key: [] for c in base}; per = {c.pair_key: [] for c in base}
for seed in range(N):
    torch.manual_seed(1000 + seed)
    with torch.no_grad(): sd = np.std(np.stack([X.inverse_transform_reg(ctx, ctx.model(b["x"], b["A"], b["B"])["y_reg"]).numpy() for _ in range(M)]), axis=0)
    cs = []
    for c0 in base:
        c = copy.copy(c0); c.metrics = dict(c0.metrics); c.pareto_objectives = dict(c0.pareto_objectives)
        sc = {t: g(v, "score") for t, v in c0.confidence.items()}
        for j, n in enumerate(names):
            old = g(c0.confidence[n], "components")["base_model"]; new = .75 * math.exp(-(sd[ix[c.pair_key], j] / tstd[j]) / .5)
            sc[n] += .45 * (new - old)
        per[c.pair_key].append(sc); c.metrics["core_confidence_mean"] = float(np.mean([sc[t] for t in CORE])); c.metrics["low_confidence_count"] = sum(v < .5 for v in sc.values())
        c.pareto_objectives["maximize_confidence"] = c.metrics["core_confidence_mean"]; c.pareto_objectives["minimize_low_conf_count"] = float(c.metrics["low_confidence_count"]); cs.append(c)
    R.assign_compromise_scores(cs); f = sorted(R.pareto_front(cs), key=lambda c: -c.compromise_score); [rows[c.pair_key].append((c.metrics["core_confidence_mean"], c.metrics["low_confidence_count"], c.compromise_score)) for c in cs]; fr.append({c.pair_key for c in f}); tops.append([c.pair_key for c in f[:5]])
J = [len(a & z) / len(a | z) for i, a in enumerate(fr) for z in fr[i + 1:]]
from collections import Counter
inc, t5, t1 = (Counter(k for f in L for k in f) for L in (fr, tops, [t[:1] for t in tops]))
print(f"front size {np.mean([len(f) for f in fr]):.1f} ({min(map(len, fr))}-{max(map(len, fr))}), mean Jaccard {np.mean(J):.2f}; never/always on front: always {sum(v == N for v in inc.values())}, ever {len(inc)}")
print("rank 1:", {k: v / N for k, v in t1.most_common()}); print("top 5:", {k: v / N for k, v in t5.most_common()}); print("d48_a13 on front", inc["d48_a13"] / N, "in top 5", t5["d48_a13"] / N)
(out / "mc_stability.json").write_text(json.dumps({"n_seeds": N, "mc_passes": M, "front_inclusion": {k: v / N for k, v in inc.most_common()}, "top5_inclusion": {k: v / N for k, v in t5.most_common()}, "rank1": {k: v / N for k, v in t1.items()}, "mean_conf_by_target": {k: {t: float(np.mean([r[t] for r in v])) for t in v[0]} for k, v in per.items()}, "mean_conf_low_score": {k: np.mean(v, axis=0).tolist() for k, v in rows.items()}, "sd_conf_low_score": {k: np.std(v, axis=0).tolist() for k, v in rows.items()}, "front_size": [len(f) for f in fr], "mean_jaccard": float(np.mean(J))}, indent=1))
