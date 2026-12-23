from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from hybrid_pipeline.schemas import RetrievedChunk
from hybrid_pipeline.settings import ProjectSettings
from hybrid_pipeline.utils import compact_text, rrf_fuse


@dataclass
class _CorpusRow:
    chunk_id: str
    source: str
    text: str
    payload: dict[str, Any]


class LocalHybridRetriever:
    def __init__(self, settings: ProjectSettings):
        self.settings = settings
        self.cfg = settings.literature
        self.rows = self._load_rows(self.cfg.corpus_jsonl)
        self._bm25 = None
        self._bm25_tokens: list[list[str]] | None = None
        self._dense_model = None
        self._dense_embeddings: np.ndarray | None = None
        self._reranker = None
        if self.cfg.cache_dir is not None:
            Path(self.cfg.cache_dir).mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _load_rows(path: Path) -> list[_CorpusRow]:
        rows: list[_CorpusRow] = []
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                payload = json.loads(line)
                rows.append(
                    _CorpusRow(
                        chunk_id=str(payload.get("chunk_id")),
                        source=str(payload.get("source")),
                        text=str(payload.get("text", "")),
                        payload=payload,
                    )
                )
        return rows

    @staticmethod
    def tokenize(text: str) -> list[str]:
        return [tok for tok in text.lower().replace("/", " ").replace("_", " ").split() if tok]

    def _ensure_bm25(self) -> None:
        if self._bm25 is not None:
            return
        try:
            from rank_bm25 import BM25Okapi
        except Exception as exc:
            raise RuntimeError("rank-bm25 is required for lexical retrieval. Install the 'retrieval' extra.") from exc
        self._bm25_tokens = [self.tokenize(row.text) for row in self.rows]
        self._bm25 = BM25Okapi(self._bm25_tokens)

    def _embedding_cache_path(self) -> Path | None:
        if self.cfg.cache_dir is None or not self.cfg.dense_model_name:
            return None
        model_slug = self.cfg.dense_model_name.replace("/", "__")
        return Path(self.cfg.cache_dir) / f"dense_cache__{model_slug}.npz"

    def _ensure_dense_model(self) -> None:
        if self._dense_model is not None:
            return
        if not self.cfg.dense_model_name:
            raise RuntimeError("dense_model_name is empty but dense retrieval was requested.")
        try:
            from sentence_transformers import SentenceTransformer
        except Exception as exc:
            raise RuntimeError("sentence-transformers is required for dense retrieval. Install the 'retrieval' extra.") from exc
        self._dense_model = SentenceTransformer(self.cfg.dense_model_name)

    def _ensure_dense_embeddings(self) -> None:
        if self._dense_embeddings is not None:
            return
        cache_path = self._embedding_cache_path()
        if cache_path is not None and cache_path.exists():
            arr = np.load(cache_path)
            self._dense_embeddings = arr["embeddings"].astype(np.float32)
            return
        self._ensure_dense_model()
        texts = [row.text for row in self.rows]
        embeddings = self._dense_model.encode(texts, normalize_embeddings=True, convert_to_numpy=True)
        self._dense_embeddings = np.asarray(embeddings, dtype=np.float32)
        if cache_path is not None:
            np.savez_compressed(cache_path, embeddings=self._dense_embeddings)

    def build_dense_cache(self, force: bool = False) -> Path | None:
        cache_path = self._embedding_cache_path()
        if cache_path is None:
            return None
        if force and cache_path.exists():
            cache_path.unlink()
        self._dense_embeddings = None
        self._ensure_dense_embeddings()
        return cache_path

    def lexical_search(self, query: str, top_k: int | None = None) -> list[int]:
        top_k = int(top_k or self.cfg.top_k_lexical)
        self._ensure_bm25()
        assert self._bm25 is not None
        scores = self._bm25.get_scores(self.tokenize(query))
        order = np.argsort(scores)[::-1][:top_k]
        return [int(i) for i in order]

    def dense_search(self, query: str, top_k: int | None = None) -> list[int]:
        top_k = int(top_k or self.cfg.top_k_dense)
        self._ensure_dense_embeddings()
        assert self._dense_embeddings is not None
        self._ensure_dense_model()
        q = self._dense_model.encode([query], normalize_embeddings=True, convert_to_numpy=True)[0].astype(np.float32)
        scores = self._dense_embeddings @ q
        order = np.argsort(scores)[::-1][:top_k]
        return [int(i) for i in order]

    def _maybe_rerank(self, query: str, candidate_ids: list[int]) -> list[int]:
        if not self.cfg.use_reranker or not self.cfg.reranker_model_name or not candidate_ids:
            return candidate_ids
        try:
            from sentence_transformers import CrossEncoder
        except Exception as exc:
            raise RuntimeError("sentence-transformers is required for reranking. Install the 'retrieval' extra.") from exc
        if self._reranker is None:
            self._reranker = CrossEncoder(self.cfg.reranker_model_name)
        pairs = [(query, self.rows[i].text) for i in candidate_ids]
        scores = self._reranker.predict(pairs)
        ranked = sorted(zip(candidate_ids, scores), key=lambda item: float(item[1]), reverse=True)
        return [int(i) for i, _ in ranked]

    def retrieve(self, query: str) -> list[RetrievedChunk]:
        rankings = []
        lexical_order: list[int] = []
        dense_order: list[int] = []

        if self.cfg.use_lexical:
            lexical_order = self.lexical_search(query, self.cfg.top_k_lexical)
            rankings.append(lexical_order)
        if self.cfg.use_dense and self.cfg.dense_model_name:
            dense_order = self.dense_search(query, self.cfg.top_k_dense)
            rankings.append(dense_order)
        if not rankings:
            raise RuntimeError("No retrieval backend is enabled.")

        fused = rrf_fuse(rankings)[: int(self.cfg.top_k_final)]
        fused = self._maybe_rerank(query, fused)[: int(self.cfg.top_k_final)]

        lexical_rank_map = {idx: rank + 1 for rank, idx in enumerate(lexical_order)}
        dense_rank_map = {idx: rank + 1 for rank, idx in enumerate(dense_order)}

        hits = []
        for rank, idx in enumerate(fused, start=1):
            row = self.rows[idx]
            lexical_score = None if idx not in lexical_rank_map else 1.0 / float(60 + lexical_rank_map[idx])
            dense_score = None if idx not in dense_rank_map else 1.0 / float(60 + dense_rank_map[idx])
            fused_score = (lexical_score or 0.0) + (dense_score or 0.0)
            hits.append(
                RetrievedChunk(
                    chunk_id=row.chunk_id,
                    source=row.source,
                    text=compact_text(row.text, max_chars=1300),
                    lexical_score=lexical_score,
                    dense_score=dense_score,
                    fused_score=fused_score,
                    rank=rank,
                )
            )
        return hits


def build_case_query(
    *,
    flat_predictions: dict[str, dict[str, Any]],
    local_compact: dict[str, Any],
    request_notes: str | None = None,
) -> str:
    target_bits = []
    for target_name, row in flat_predictions.items():
        if row.get("kind") == "multiclass":
            target_bits.append(f"{target_name} class {row.get('predicted_class')}")
        elif row.get("kind") == "binary":
            target_bits.append(f"{target_name} label {row.get('predicted_label')}")
        else:
            target_bits.append(str(target_name))

    feature_bits = []
    for target_name, target_view in local_compact.items():
        if target_name == "neighbor_support":
            continue
        for item in target_view.get("top_features", [])[:3]:
            base_feature = str(item.get("base_feature"))
            if base_feature:
                feature_bits.append(base_feature)

    seed_terms = [
        "donor acceptor stacked polycyclic aromatic hydrocarbon",
        "charge transfer excitations redox frontier orbitals",
    ]
    if request_notes:
        seed_terms.append(str(request_notes))
    if target_bits:
        seed_terms.append("targets: " + ", ".join(target_bits[:8]))
    if feature_bits:
        seed_terms.append("features: " + ", ".join(sorted(set(feature_bits))[:10]))
    return " | ".join(seed_terms)
