from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from hybrid_pipeline.settings import ProjectSettings


class GlobalContextRuntime:
    def __init__(self, settings: ProjectSettings):
        self.settings = settings
        self.payload = json.loads(Path(settings.global_context.background_json_path).read_text(encoding="utf-8"))

    def summarize_target(self, target_name: str, local_target_view: dict[str, Any] | None = None) -> dict[str, Any]:
        local_target_view = local_target_view or {}
        max_global = int(self.settings.global_context.max_global_features_per_target)
        max_audit = int(self.settings.global_context.max_audit_rows_per_target)
        max_ale = int(self.settings.global_context.max_ale_rows_per_target)

        top_global = list(self.payload.get("global_top_features_by_target", {}).get(target_name, []))[:max_global]

        side_rows = [
            row
            for row in self.payload.get("side_responsibility", [])
            if str(row.get("target_name")) == str(target_name)
        ]
        total_side = sum(float(r.get("mean_abs_attr", 0.0)) for r in side_rows) or 1.0
        side_fraction = {
            str(r.get("side")): float(r.get("mean_abs_attr", 0.0)) / total_side
            for r in side_rows
        }

        audit_rows = [
            row
            for row in self.payload.get("multimodal_audit", [])
            if str(row.get("target_name")) == str(target_name)
        ]
        audit_rows = sorted(audit_rows, key=lambda row: float(row.get("mean_abs_prediction_delta", 0.0)), reverse=True)[:max_audit]

        local_feature_map = {
            str(item.get("base_feature")): float(item.get("raw_value", 0.0))
            for item in local_target_view.get("top_features", [])
            if item.get("base_feature")
        }
        ale_rows = []
        for row in self.payload.get("ale_curves", []):
            if str(row.get("target_name")) != str(target_name):
                continue
            base_feature = str(row.get("base_feature"))
            if base_feature not in local_feature_map:
                continue
            raw_value = local_feature_map[base_feature]
            dist = abs(float(row.get("bin_mid", 0.0)) - raw_value)
            ale_rows.append({**row, "distance_to_local_value": dist})
        ale_rows = sorted(ale_rows, key=lambda row: float(row.get("distance_to_local_value", 0.0)))[:max_ale]

        return {
            "top_global_features": top_global,
            "side_responsibility": side_fraction,
            "audit_summary": audit_rows,
            "ale_support": ale_rows,
        }

    def summarize(self, target_names: list[str], local_compact: dict[str, Any]) -> dict[str, Any]:
        out = {}
        for target_name in target_names:
            out[target_name] = self.summarize_target(target_name, local_compact.get(target_name, {}))
        out["metadata"] = self.payload.get("metadata", {})
        out["selected_ale_base_features"] = self.payload.get("selected_ale_base_features", [])
        return out
