"""Single-pair reports in deterministic mode, with literature retrieval if the corpus is present. usage: run_report.py SCREEN_DIR OUT_DIR PAIR [PAIR ...]
Uses SCREEN_DIR/config_used.yaml, so model, data and background equal those of the screen."""
import json, os, random, sys
from pathlib import Path
os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
import numpy as np, torch, yaml
P = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(P / "e2e_pipeline/src"))
from hybrid_pipeline.orchestrator import HybridReportPipeline
from hybrid_pipeline.schemas import PairInput
from hybrid_pipeline.settings import ProjectSettings
from pydantic import TypeAdapter
screen, out, pairs = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:]; out.mkdir(parents=True, exist_ok=True)
c = yaml.safe_load((screen / "config_used.yaml").read_text())
corpus = P / "e2e_pipeline/llm/data/corpus_chunks.jsonl"
cache = out / "retrieval_cache"; cache.mkdir(exist_ok=True)
c["literature"].update(enabled=corpus.exists(), llm_summary_chunks=0, corpus_jsonl=str(corpus), cache_dir=str(cache))
for k in ("monomer_dir", "output_path", "ckpt_path", "project_root", "codes_dir"): c["surrogate"][k] = str((screen / c["surrogate"][k]).resolve())
c["bootstrap"]["python_paths"] = [str((screen / x).resolve()) for x in c["bootstrap"]["python_paths"]]
c["global_context"]["background_json_path"] = str((screen / c["global_context"]["background_json_path"]).resolve()); c["report"]["protocol_yaml"] = str((screen / c["report"]["protocol_yaml"]).resolve())
cfg = out / "config_used.yaml"; cfg.write_text(yaml.safe_dump(c, sort_keys=False))
torch.set_num_threads(3); random.seed(123); np.random.seed(123); torch.manual_seed(123)
pl = HybridReportPipeline(ProjectSettings.from_yaml(cfg))
pl._maybe_summarize_literature = lambda q, h: None
def _no_llm(*a, **k): raise RuntimeError("deterministic mode")
pl.llm._generate_text = _no_llm      # deterministic mode: templates write the report
for p in (q for q in pairs if q[0] == "d"):
    d, a = (int(x[1:]) for x in p.split("_"))
    r = pl.run(TypeAdapter(PairInput).validate_python({"mode": "indices", "donor_idx": d, "acceptor_idx": a, "request_notes": "test-split evaluation"}))
    (out / f"{p}.md").write_text(r.markdown); (out / f"{p}.json").write_text(json.dumps(r.model_dump(), indent=1, default=str))
    print(p, len(r.literature_hits), {k: round(v.score, 3) for k, v in r.confidence.items()})
