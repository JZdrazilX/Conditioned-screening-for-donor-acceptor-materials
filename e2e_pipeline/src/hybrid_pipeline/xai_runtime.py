from __future__ import annotations

from typing import Any

from hybrid_pipeline.settings import ProjectSettings
from hybrid_pipeline.surrogate_runtime import SurrogateRuntime


class LocalXAIRuntime:
    def __init__(self, surrogate: SurrogateRuntime, settings: ProjectSettings):
        self.surrogate = surrogate
        self.settings = settings
        self._train_index: dict[str, Any] | None = None

    def _neighbor_index(self) -> dict[str, Any]:
        if self._train_index is None:
            self._train_index = self.surrogate.xai_utils.build_train_embedding_index(self.surrogate.ctx)
        return self._train_index

    def run_all(self, batch: dict[str, Any]) -> dict[str, Any]:
        cfg = self.settings.xai
        tabular_ig = self.surrogate.xai_utils.compute_local_tabular_ig(
            self.surrogate.ctx,
            batch,
            ig_steps=int(cfg.local_ig_steps),
            top_k=int(cfg.local_top_k_features),
        )
        graph_saliency = self.surrogate.xai_utils.compute_local_graph_saliency(
            self.surrogate.ctx,
            batch,
            top_k_nodes=int(cfg.local_top_k_nodes),
            top_k_edges=int(cfg.local_top_k_edges),
        )
        branch_reliance = self.surrogate.xai_utils.compute_local_branch_reliance(self.surrogate.ctx, batch)
        neighbor_support = self.surrogate.xai_utils.compute_neighbor_support(
            self.surrogate.ctx,
            batch,
            train_index=self._neighbor_index(),
            k=int(cfg.neighbor_k),
        )
        return {
            "tabular_ig": tabular_ig,
            "graph_saliency": graph_saliency,
            "branch_reliance": branch_reliance,
            "neighbor_support": neighbor_support,
        }

    def compact_for_llm(self, local_bundle: dict[str, Any]) -> dict[str, Any]:
        compact: dict[str, Any] = {}
        tab = local_bundle.get("tabular_ig", {})
        graph = local_bundle.get("graph_saliency", {})
        branch = local_bundle.get("branch_reliance", {})

        for target, target_payload in tab.items():
            top_features = []
            for item in target_payload.get("top_features", [])[: self.settings.xai.local_top_k_features]:
                top_features.append(
                    {
                        "feature": item.get("feature"),
                        "base_feature": item.get("base_feature"),
                        "side": item.get("side"),
                        "raw_value": float(item.get("raw_value", 0.0)),
                        "attribution": float(item.get("attribution", 0.0)),
                        "abs_attribution": float(item.get("abs_attribution", 0.0)),
                    }
                )

            graph_payload = graph.get(target, {}).get("graphs", {})
            graph_compact = {}
            for side in ("A", "B"):
                side_payload = graph_payload.get(side, {})
                graph_compact[side] = {
                    "top_node_families": list(side_payload.get("node_family_importance", [])[:3]),
                    "top_edge_families": list(side_payload.get("edge_family_importance", [])[:3]),
                    "top_nodes": list(side_payload.get("top_nodes", [])[:3]),
                    "top_edges": list(side_payload.get("top_edges", [])[:3]),
                }

            compact[target] = {
                "target_kind": target_payload.get("target_kind"),
                "top_features": top_features,
                "graph_signal": graph_compact,
                "branch_reliance": branch.get(target, {}),
            }
        compact["neighbor_support"] = local_bundle.get("neighbor_support", {})
        return compact

    @staticmethod
    def top_base_features(compact_bundle: dict[str, Any], target_name: str, limit: int = 5) -> list[str]:
        rows = compact_bundle.get(target_name, {}).get("top_features", [])[:limit]
        return [str(r.get("base_feature")) for r in rows if r.get("base_feature")]
