from __future__ import annotations

from typing import Any

from hybrid_pipeline.schemas import RetrievedChunk, TargetConfidence
from hybrid_pipeline.settings import ProjectSettings
from hybrid_pipeline.surrogate_runtime import SurrogateRuntime
from hybrid_pipeline.utils import clamp, exp_confidence_penalty, feature_overlap


class ConfidenceRuntime:
    def __init__(self, surrogate: SurrogateRuntime, settings: ProjectSettings):
        self.surrogate = surrogate
        self.settings = settings

    def _band(self, score: float) -> str:
        thresholds = self.settings.report.confidence_thresholds
        if score >= float(thresholds.high):
            return "high"
        if score >= float(thresholds.medium):
            return "medium"
        return "low"

    @staticmethod
    def _literature_factor(hits: list[RetrievedChunk]) -> float:
        if not hits:
            return 0.0
        return clamp(len(hits) / 6.0)

    def _regression_base(self, target_name: str, prediction_bundle: dict[str, Any]) -> tuple[float, list[str], dict[str, float]]:
        reasons: list[str] = []
        components: dict[str, float] = {}
        base = 0.55
        unc = prediction_bundle.get("uncertainty", {})
        std_rows = unc.get("regression_std", []) if isinstance(unc, dict) else []
        std_value = None
        for row in std_rows:
            if str(row.get("target")) == str(target_name):
                std_value = float(row.get("std", 0.0))
                break
        train_std = self.surrogate.train_target_scale(target_name)
        if std_value is not None and train_std is not None and train_std > 1e-12:
            rel = std_value / train_std
            base = 0.75 * exp_confidence_penalty(rel, scale=0.50)
            reasons.append(f"MC-dropout std/train-std ratio = {rel:.3f}.")
            components["epistemic"] = clamp(base)
        else:
            reasons.append("Regression confidence uses fallback prior because calibrated target-scale uncertainty was unavailable.")
            components["epistemic"] = base
        return clamp(base), reasons, components

    def _classification_base(self, row: dict[str, Any]) -> tuple[float, list[str], dict[str, float]]:
        reasons: list[str] = []
        components: dict[str, float] = {}
        if row.get("kind") == "multiclass":
            conf = float(row.get("confidence", 0.0))
            reasons.append(f"Multiclass max probability = {conf:.3f}.")
            components["probability"] = clamp(conf)
            return clamp(conf), reasons, components
        if row.get("kind") == "binary":
            prob = float(row.get("probability", 0.0))
            margin = abs(prob - 0.5) * 2.0
            reasons.append(f"Binary probability margin from 0.5 = {margin:.3f}.")
            components["probability"] = clamp(margin)
            return clamp(margin), reasons, components
        return 0.50, ["Used neutral classification prior."], {"probability": 0.50}

    def assess(
        self,
        *,
        flat_predictions: dict[str, dict[str, Any]],
        prediction_bundle: dict[str, Any],
        local_compact: dict[str, Any],
        global_context: dict[str, Any],
        literature_hits: list[RetrievedChunk],
    ) -> dict[str, TargetConfidence]:
        results: dict[str, TargetConfidence] = {}
        ood_score = float(local_compact.get("neighbor_support", {}).get("ood_score", 1.0))
        ood_factor = exp_confidence_penalty(max(0.0, ood_score - 1.0), scale=0.75)
        literature_factor = self._literature_factor(literature_hits)

        for target_name, row in flat_predictions.items():
            if row.get("kind") == "regression":
                base, reasons, components = self._regression_base(target_name, prediction_bundle)
            else:
                base, reasons, components = self._classification_base(row)

            local_features = [item.get("base_feature") for item in local_compact.get(target_name, {}).get("top_features", [])[:4]]
            global_features = [item.get("base_feature") for item in global_context.get(target_name, {}).get("top_global_features", [])[:6]]
            overlap = feature_overlap(local_features, global_features)
            side_resp = global_context.get(target_name, {}).get("side_responsibility", {})
            dominance = max((float(v) for v in side_resp.values()), default=0.5)

            reasons.append(f"Latent OOD factor = {ood_factor:.3f} from nearest-neighbor support.")
            reasons.append(f"Local/global feature overlap = {overlap:.3f}.")
            if literature_hits:
                reasons.append(f"Literature support factor = {literature_factor:.3f} from {len(literature_hits)} retrieved chunks.")
            if dominance >= 0.65:
                reasons.append(f"Global XAI shows side asymmetry (dominant side fraction = {dominance:.3f}).")

            components["base_model"] = base
            components["ood"] = clamp(ood_factor)
            components["local_global_overlap"] = clamp(overlap)
            components["literature"] = clamp(literature_factor)
            components["side_dominance"] = clamp(dominance)

            score = (
                0.45 * components["base_model"]
                + 0.25 * components["ood"]
                + 0.20 * components["local_global_overlap"]
                + 0.10 * components["literature"]
            )
            score = clamp(score)
            results[target_name] = TargetConfidence(
                score=score,
                band=self._band(score),
                rationale=reasons,
                components=components,
            )
        return results
