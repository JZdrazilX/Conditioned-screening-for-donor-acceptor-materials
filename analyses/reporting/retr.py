import json, os, re, sys, types
from pathlib import Path
os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", OMP_NUM_THREADS="2", TOKENIZERS_PARALLELISM="false")
ROOT = OUT = Path(__file__).resolve().parent; P = ROOT.parents[1]
sys.path.insert(0, str(P / "e2e_pipeline/src"))
import numpy as np, torch; torch.set_num_threads(2)
from hybrid_pipeline.literature_retriever import LocalHybridRetriever, build_case_query
from hybrid_pipeline.settings import ProjectSettings
from hybrid_pipeline.utils import rrf_fuse
from hybrid_pipeline.xai_runtime import LocalXAIRuntime
S = ProjectSettings.from_yaml(P / "e2e_pipeline/configs/project.yaml")
def retriever(lex=8, dense=8, final=2):
    c = S.literature.model_copy(update=dict(enabled=True, top_k_lexical=lex, top_k_dense=dense, top_k_final=final, cache_dir=ROOT / "cache",
        corpus_jsonl=P / "e2e_pipeline/llm/data/corpus_chunks.jsonl"))
    return LocalHybridRetriever(S.model_copy(update=dict(literature=c)))
short = lambda cid: re.sub(r"(?s)^(.{28}).*(::c\d+)$", r"\1..\2", cid)
def ranks(r, q, gold):
    """1-based rank of the known chunk, for BM25, dense, and the fused list built from top-8/top-8 (used in the paper) and top-10/top-10."""
    n = len(r.rows); lex, den = r.lexical_search(q, n), r.dense_search(q, n)
    f = lambda L: L.index(gold) + 1 if gold in L else 10**6
    return dict(bm25=f(lex), dense=f(den), hybrid_8_8=f(rrf_fuse([lex[:8], den[:8]])), hybrid_10_10=f(rrf_fuse([lex[:10], den[:10]])))
def summary(rows, k): v = np.array([x[k] for x in rows]); return dict(n=len(v), **{f"recall@{c}": round(float((v <= c).mean()), 3) for c in (1, 2, 5, 8)}, MRR=round(float((1 / v).mean()), 3), median_rank=float(np.median(v)) if np.median(v) < 1e6 else "not found")
