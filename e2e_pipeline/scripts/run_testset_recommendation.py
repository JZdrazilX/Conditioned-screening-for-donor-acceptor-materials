
#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hybrid_pipeline.orchestrator import HybridReportPipeline
from hybrid_pipeline.schemas import PairInputAdapter
from hybrid_pipeline.settings import ProjectSettings

KEY_TARGET_GROUPS = {
    "excitation_energy": ["S1_Excitation_Energy", "BS_Excitation_Energy"],
    "oscillator_strength": ["S1_Oscillator_Strength", "BS_Oscillator_Strength"],
    "redox": ["EA", "IP"],
    "character": ["S1_Character", "BS_Character"],
}

# Batch-screening target requested by Tom/Miro:
#   1) S1_Oscillator_Strength should be as low as possible.
#   2) S1_Character should be equal to class 2.
#
# We use the predicted class as a hard-visible flag and the class-2
# probability as a smooth ranking signal. This keeps the screen stable even
# when several candidates are predicted as class 2 with different confidence.
BATCH_S1_OSCILLATOR_TARGET = "S1_Oscillator_Strength"
BATCH_S1_CHARACTER_TARGET = "S1_Character"
BATCH_S1_CHARACTER_DESIRED_CLASS = 2

SHORTLIST_DEFAULT = 8
FINAL_RECOMMEND_DEFAULT = 5
EMIT_DETAILED_REPORTS_DEFAULT = 3


@dataclass
class CandidateEval:
    pair_payload: dict[str, Any]
    pair_key: str
    donor_idx: int | None
    acceptor_idx: int | None
    predictions: dict[str, dict[str, Any]]
    confidence: dict[str, dict[str, Any]]
    local_compact: dict[str, Any]
    global_context: dict[str, Any]
    literature_hits: list[dict[str, Any]]
    literature_summary: dict[str, Any] | None
    truth: dict[str, Any] | None
    metrics: dict[str, float | int | None]
    pareto_objectives: dict[str, float]
    compromise_score: float = 0.0


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate a full split and recommend promising donor-acceptor pairs.")
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--split", type=str, default="test", choices=["test", "holdout", "val", "validation", "train"])
    p.add_argument("--pairs-file", type=Path, default=None)
    p.add_argument("--max-cases", type=int, default=None)
    p.add_argument("--shortlist-k", type=int, default=SHORTLIST_DEFAULT)
    p.add_argument("--final-k", type=int, default=FINAL_RECOMMEND_DEFAULT)
    p.add_argument("--emit-detailed-reports", type=int, default=EMIT_DETAILED_REPORTS_DEFAULT)
    p.add_argument("--use-literature-finalists", action="store_true")
    return p.parse_args()


def _split_alias(split: str) -> str:
    split = str(split).strip().lower()
    if split == "validation":
        return "val"
    return split


def _free_gpu() -> None:
    try:
        import gc
        import torch
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _cpuify(value: Any) -> Any:
    try:
        import torch
        if torch.is_tensor(value):
            detached = value.detach()
            if detached.device.type != "cpu":
                detached = detached.cpu()
            if detached.ndim == 0:
                return detached.item()
            return detached.tolist()
    except Exception:
        pass

    if hasattr(value, "model_dump"):
        try:
            return _cpuify(value.model_dump())
        except Exception:
            pass

    if isinstance(value, dict):
        return {k: _cpuify(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_cpuify(v) for v in value]
    if isinstance(value, tuple):
        return [_cpuify(v) for v in value]
    return value


def _load_yaml_or_json(path: Path) -> Any:
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".json":
        return json.loads(text)
    import yaml
    return yaml.safe_load(text)


def _dump_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _pair_payload_from_obj(obj: Any) -> dict[str, Any] | None:
    if hasattr(obj, "model_dump"):
        obj = obj.model_dump()

    if isinstance(obj, dict):
        if obj.get("mode") in {"indices", "payload"}:
            return PairInputAdapter.validate_python(obj).model_dump()
        for dk, ak in [("donor_idx", "acceptor_idx"), ("left_index", "right_index"), ("pair_A_idx", "pair_B_idx"), ("A_idx", "B_idx")]:
            if dk in obj and ak in obj:
                return PairInputAdapter.validate_python(
                    {
                        "mode": "indices",
                        "donor_idx": int(obj[dk]),
                        "acceptor_idx": int(obj[ak]),
                        "request_notes": str(obj.get("request_notes", "test-set evaluation")),
                    }
                ).model_dump()
        return None

    if isinstance(obj, (list, tuple)) and len(obj) >= 2:
        try:
            donor_idx = int(obj[0])
            acceptor_idx = int(obj[1])
        except Exception:
            return None
        return PairInputAdapter.validate_python(
            {"mode": "indices", "donor_idx": donor_idx, "acceptor_idx": acceptor_idx, "request_notes": "test-set evaluation"}
        ).model_dump()
    return None


def _iterable_from_maybe_nested(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, dict):
        for key in ("pairs", "items", "payloads", "records", "samples"):
            if key in value:
                return _iterable_from_maybe_nested(value[key])
        return [value]
    if isinstance(value, (list, tuple)):
        return list(value)
    return [value]


def _truth_from_single_batch(pipeline: HybridReportPipeline, batch: dict[str, Any], row_idx: int) -> dict[str, Any]:
    xai_utils = pipeline.surrogate.xai_utils
    ctx = pipeline.surrogate.ctx

    truth: dict[str, Any] = {
        "regression": {},
        "multiclass": {},
        "binary": {},
    }

    y_reg = batch.get("y_reg")
    if y_reg is not None and len(ctx.y_reg_cols) > 0:
        reg_raw = xai_utils.inverse_transform_reg(ctx, y_reg).detach().cpu().numpy()[row_idx]
        for name, value in zip(ctx.y_reg_cols, reg_raw):
            truth["regression"][str(name)] = float(value)

    y_multi = batch.get("y_cls_multi")
    if y_multi is not None and len(ctx.y_cls_multi_cols) > 0:
        raw = y_multi.detach().cpu().numpy()[row_idx]
        for name, value in zip(ctx.y_cls_multi_cols, raw):
            truth["multiclass"][str(name)] = int(value)

    y_bin = batch.get("y_cls_bin")
    if y_bin is not None and len(ctx.y_cls_bin_cols) > 0:
        raw = y_bin.detach().cpu().numpy()[row_idx]
        for name, value in zip(ctx.y_cls_bin_cols, raw):
            truth["binary"][str(name)] = int(round(float(value)))

    return truth


def discover_pairs_and_truth(
    pipeline: HybridReportPipeline,
    split: str,
    pairs_file: Path | None,
    max_cases: int | None,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    if pairs_file is not None:
        raw = _load_yaml_or_json(pairs_file)
        payloads = []
        for item in _iterable_from_maybe_nested(raw):
            payload = _pair_payload_from_obj(item)
            if payload is not None:
                payloads.append(payload)
        if not payloads:
            raise RuntimeError(f"No valid pair payloads were found in {pairs_file}.")
        return (payloads[:max_cases] if max_cases else payloads), {}

    split_name = _split_alias(split)
    xai_utils = pipeline.surrogate.xai_utils
    ctx = pipeline.surrogate.ctx

    payloads: list[dict[str, Any]] = []
    truth_map: dict[str, dict[str, Any]] = {}
    seen: set[str] = set()

    try:
        loaders = xai_utils.loader_sequence(ctx, split_name)
    except Exception as exc:
        raise RuntimeError(f"Could not load split '{split_name}' from xai_surrogate_utils.loader_sequence: {exc}") from exc

    n_seen = 0
    for loader_ in loaders:
        for batch in loader_:
            pair_idx = batch.get("pair_idx")
            if pair_idx is None:
                continue
            pair_idx_cpu = pair_idx.detach().cpu().numpy()
            for row_idx in range(pair_idx_cpu.shape[0]):
                donor_idx = int(pair_idx_cpu[row_idx, 0])
                acceptor_idx = int(pair_idx_cpu[row_idx, 1])
                pair_key = f"d{donor_idx}_a{acceptor_idx}"
                if pair_key in seen:
                    continue
                seen.add(pair_key)

                payload = PairInputAdapter.validate_python(
                    {
                        "mode": "indices",
                        "donor_idx": donor_idx,
                        "acceptor_idx": acceptor_idx,
                        "request_notes": f"{split_name}-split evaluation",
                    }
                ).model_dump()
                payloads.append(payload)
                truth_map[pair_key] = _truth_from_single_batch(pipeline, batch, row_idx)

                n_seen += 1
                if max_cases is not None and n_seen >= max_cases:
                    return payloads, truth_map

    if not payloads:
        raise RuntimeError(f"No pair indices were found in split '{split_name}'.")
    return payloads, truth_map


def _mean(values: list[float]) -> float | None:
    return float(sum(values) / len(values)) if values else None


def _float_or_none(value: Any) -> float | None:
    try:
        return None if value is None else float(value)
    except Exception:
        return None


def _prediction_value(preds: dict[str, dict[str, Any]], key: str) -> float | None:
    row = preds.get(key)
    if not row:
        return None
    return _float_or_none(row.get("value")) if "value" in row else None


def _predicted_class(preds: dict[str, dict[str, Any]], key: str) -> int | None:
    row = preds.get(key)
    if not row:
        return None
    try:
        return int(row.get("predicted_class"))
    except Exception:
        return None


def _class_probability(preds: dict[str, dict[str, Any]], key: str, desired_class: int) -> float | None:
    row = preds.get(key)
    if not row:
        return None
    probs = row.get("class_probabilities") or {}
    if not isinstance(probs, dict):
        return None

    # Serialized outputs often use string keys, while in-memory outputs may use
    # integers. Try both to keep this robust across both representations.
    for cls_key in (desired_class, str(desired_class)):
        if cls_key in probs:
            return _float_or_none(probs.get(cls_key))
    return None


def _mean_confidence(conf: dict[str, dict[str, Any]], keys: list[str] | None = None) -> float:
    vals = []
    for name, row in conf.items():
        if keys is not None and name not in keys:
            continue
        v = _float_or_none(row.get("score"))
        if v is not None:
            vals.append(v)
    return float(sum(vals) / len(vals)) if vals else 0.0


def _band_counts(conf: dict[str, dict[str, Any]]) -> dict[str, int]:
    out = {"high": 0, "medium": 0, "low": 0}
    for row in conf.values():
        band = str(row.get("band", "")).lower()
        if band in out:
            out[band] += 1
    return out


def _dominant_side_summary(global_context: dict[str, Any]) -> dict[str, int]:
    out = {"A": 0, "B": 0}
    for key, row in global_context.items():
        if key in {"metadata", "selected_ale_base_features"}:
            continue
        sides = row.get("side_responsibility", {}) if isinstance(row, dict) else {}
        if "A" in sides and "B" in sides:
            out["A" if float(sides["A"]) >= float(sides["B"]) else "B"] += 1
    return out


def _truth_metrics(preds: dict[str, dict[str, Any]], truth: dict[str, Any] | None) -> dict[str, float | None]:
    if not truth:
        return {
            "mae_excitation_mean": None,
            "mae_oscillator_mean": None,
            "mae_redox_mean": None,
            "multiclass_accuracy_mean": None,
            "binary_accuracy_mean": None,
        }

    def mae_for(keys: list[str], truth_group: str = "regression") -> float | None:
        vals = []
        truth_rows = truth.get(truth_group, {})
        for key in keys:
            p = _prediction_value(preds, key)
            t = _float_or_none(truth_rows.get(key))
            if p is not None and t is not None:
                vals.append(abs(p - t))
        return _mean(vals)

    def acc_multi(keys: list[str]) -> float | None:
        vals = []
        truth_rows = truth.get("multiclass", {})
        for key in keys:
            row = preds.get(key)
            if not row:
                continue
            pred_class = row.get("predicted_class")
            true_class = truth_rows.get(key)
            if pred_class is None or true_class is None:
                continue
            vals.append(1.0 if int(pred_class) == int(true_class) else 0.0)
        return _mean(vals)

    def acc_bin() -> float | None:
        vals = []
        truth_rows = truth.get("binary", {})
        for key, row in preds.items():
            if row.get("kind") != "binary":
                continue
            pred_label = row.get("predicted_label")
            true_label = truth_rows.get(key)
            if pred_label is None or true_label is None:
                continue
            vals.append(1.0 if int(pred_label) == int(true_label) else 0.0)
        return _mean(vals)

    return {
        "mae_excitation_mean": mae_for(KEY_TARGET_GROUPS["excitation_energy"]),
        "mae_oscillator_mean": mae_for(KEY_TARGET_GROUPS["oscillator_strength"]),
        "mae_redox_mean": mae_for(KEY_TARGET_GROUPS["redox"]),
        "multiclass_accuracy_mean": acc_multi(KEY_TARGET_GROUPS["character"]),
        "binary_accuracy_mean": acc_bin(),
    }


def evaluate_case(
    pipeline: HybridReportPipeline,
    pair_payload: dict[str, Any],
    *,
    use_literature: bool,
    truth: dict[str, Any] | None = None,
) -> CandidateEval:
    pair_input = PairInputAdapter.validate_python(pair_payload)
    request_payload = pair_input.model_dump()

    batch = pipeline.surrogate.build_batch(pair_input)
    prediction_bundle_raw = pipeline.surrogate.predict(batch)
    flat_predictions_raw = pipeline.surrogate.flatten_predictions(prediction_bundle_raw)
    local_bundle_raw = pipeline.xai.run_all(batch)
    local_compact_raw = pipeline.xai.compact_for_llm(local_bundle_raw)
    target_names = list(flat_predictions_raw.keys())
    global_context_raw = pipeline.global_context.summarize(target_names, local_compact_raw)

    literature_hits = []
    literature_summary = None
    if use_literature and getattr(pipeline, "retriever", None) is not None:
        from hybrid_pipeline.literature_retriever import build_case_query
        query = build_case_query(
            flat_predictions=_cpuify(flat_predictions_raw),
            local_compact=_cpuify(local_compact_raw),
            request_notes=request_payload.get("request_notes"),
        )
        literature_hits = pipeline.retriever.retrieve(query)
        try:
            if hasattr(pipeline, "_maybe_summarize_literature"):
                literature_summary = pipeline._maybe_summarize_literature(query, literature_hits)
        except Exception:
            literature_summary = None

    confidence = pipeline.confidence.assess(
        flat_predictions=_cpuify(flat_predictions_raw),
        prediction_bundle=_cpuify(prediction_bundle_raw),
        local_compact=_cpuify(local_compact_raw),
        global_context=_cpuify(global_context_raw),
        literature_hits=_cpuify(literature_hits),
    )

    preds = _cpuify(flat_predictions_raw)
    conf = {k: (v.model_dump() if hasattr(v, "model_dump") else _cpuify(v)) for k, v in confidence.items()}
    local_compact = _cpuify(local_compact_raw)
    global_context = _cpuify(global_context_raw)
    lit_hits = _cpuify(literature_hits)
    lit_summary = None if literature_summary is None else (literature_summary.model_dump() if hasattr(literature_summary, "model_dump") else _cpuify(literature_summary))

    donor_idx = request_payload.get("donor_idx")
    acceptor_idx = request_payload.get("acceptor_idx")
    pair_key = f"d{donor_idx}_a{acceptor_idx}"

    osc_vals = [v for v in [_prediction_value(preds, name) for name in KEY_TARGET_GROUPS["oscillator_strength"]] if v is not None]
    exc_vals = [v for v in [_prediction_value(preds, name) for name in KEY_TARGET_GROUPS["excitation_energy"]] if v is not None]
    redox_vals = [v for v in [_prediction_value(preds, name) for name in KEY_TARGET_GROUPS["redox"]] if v is not None]

    s1_oscillator_strength = _prediction_value(preds, BATCH_S1_OSCILLATOR_TARGET)
    s1_excitation_energy = _prediction_value(preds, "S1_Excitation_Energy")
    s1_character_predicted_class = _predicted_class(preds, BATCH_S1_CHARACTER_TARGET)
    s1_character_class2_probability = _class_probability(
        preds,
        BATCH_S1_CHARACTER_TARGET,
        BATCH_S1_CHARACTER_DESIRED_CLASS,
    )
    s1_character_is_class2 = int(s1_character_predicted_class == BATCH_S1_CHARACTER_DESIRED_CLASS)
    s1_character_class2_score = (
        0.85 * float(s1_character_is_class2)
        + 0.15 * float(s1_character_class2_probability or 0.0)
    )

    neighbor_support = local_compact.get("neighbor_support", {}) if isinstance(local_compact, dict) else {}
    ood_score = _float_or_none((neighbor_support or {}).get("ood_score"))
    bands = _band_counts(conf)
    truth_eval = _truth_metrics(preds, truth)

    metrics = {
        # New batch-screening metrics requested by Tom/Miro.
        "s1_oscillator_strength": s1_oscillator_strength,
        "s1_character_predicted_class": s1_character_predicted_class,
        "s1_character_class2_probability": s1_character_class2_probability,
        "s1_character_is_class2": s1_character_is_class2,
        "s1_character_class2_score": s1_character_class2_score,
        # Kept for reporting/backwards compatibility; no longer used as the
        # first two batch-screening objectives.
        "brightness_mean": _mean(osc_vals),
        "excitation_mean": _mean(exc_vals),
        "s1_excitation_energy": s1_excitation_energy,
        "redox_mean": _mean(redox_vals),
        "confidence_mean": _mean_confidence(conf),
        "core_confidence_mean": _mean_confidence(conf, KEY_TARGET_GROUPS["excitation_energy"] + KEY_TARGET_GROUPS["oscillator_strength"] + KEY_TARGET_GROUPS["redox"]),
        "low_confidence_count": bands["low"],
        "ood_score": ood_score,
        "literature_hits": len(lit_hits),
        **truth_eval,
    }

    pareto_objectives = {
        "minimize_s1_oscillator_strength": float(s1_oscillator_strength if s1_oscillator_strength is not None else 1e9),
        "maximize_s1_character_class2_score": float(s1_character_class2_score),
        "maximize_confidence": float(metrics["core_confidence_mean"] or metrics["confidence_mean"] or 0.0),
        "minimize_low_conf_count": float(metrics["low_confidence_count"]),
    }

    _free_gpu()

    return CandidateEval(
        pair_payload=request_payload,
        pair_key=pair_key,
        donor_idx=donor_idx,
        acceptor_idx=acceptor_idx,
        predictions=preds,
        confidence=conf,
        local_compact=local_compact,
        global_context=global_context,
        literature_hits=lit_hits,
        literature_summary=lit_summary,
        truth=truth,
        metrics=metrics,
        pareto_objectives=pareto_objectives,
    )


def dominates(a: CandidateEval, b: CandidateEval) -> bool:
    better_or_equal = True
    strictly_better = False
    for key in ("maximize_s1_character_class2_score", "maximize_confidence"):
        if a.pareto_objectives[key] < b.pareto_objectives[key]:
            better_or_equal = False
            break
        if a.pareto_objectives[key] > b.pareto_objectives[key]:
            strictly_better = True
    if better_or_equal:
        for key in ("minimize_s1_oscillator_strength", "minimize_low_conf_count"):
            if a.pareto_objectives[key] > b.pareto_objectives[key]:
                better_or_equal = False
                break
            if a.pareto_objectives[key] < b.pareto_objectives[key]:
                strictly_better = True
    return better_or_equal and strictly_better


def pareto_front(candidates: list[CandidateEval]) -> list[CandidateEval]:
    out = []
    for i, cand in enumerate(candidates):
        if not any(dominates(other, cand) for j, other in enumerate(candidates) if i != j):
            out.append(cand)
    return out


def _normalized(values: list[float], *, higher_is_better: bool) -> list[float]:
    if not values:
        return []
    vmin, vmax = min(values), max(values)
    if math.isclose(vmin, vmax):
        return [1.0 for _ in values]
    out = []
    for value in values:
        score = (value - vmin) / (vmax - vmin)
        out.append(score if higher_is_better else 1.0 - score)
    return out


def assign_compromise_scores(candidates: list[CandidateEval]) -> None:
    if not candidates:
        return
    s1_osc = [float(c.metrics.get("s1_oscillator_strength") if c.metrics.get("s1_oscillator_strength") is not None else 1e9) for c in candidates]
    s1_char2 = [float(c.metrics.get("s1_character_class2_score") or 0.0) for c in candidates]
    confidence = [float(c.metrics["core_confidence_mean"] or c.metrics["confidence_mean"] or 0.0) for c in candidates]
    low_conf = [float(c.metrics["low_confidence_count"] or 0.0) for c in candidates]
    on = _normalized(s1_osc, higher_is_better=False)
    sn = _normalized(s1_char2, higher_is_better=True)
    cn = _normalized(confidence, higher_is_better=True)
    ln = _normalized(low_conf, higher_is_better=False)
    for i, cand in enumerate(candidates):
        cand.compromise_score = 0.35 * on[i] + 0.35 * sn[i] + 0.20 * cn[i] + 0.10 * ln[i]


def compact_candidate_packet(cand: CandidateEval) -> dict[str, Any]:
    preds, conf = cand.predictions, cand.confidence
    regression_targets = []
    for key in KEY_TARGET_GROUPS["excitation_energy"] + KEY_TARGET_GROUPS["oscillator_strength"] + KEY_TARGET_GROUPS["redox"]:
        row = preds.get(key)
        if row:
            regression_targets.append(
                {
                    "target": key,
                    "value": row.get("value"),
                    "display": row.get("display_value"),
                    "confidence": conf.get(key, {}).get("score"),
                    "band": conf.get(key, {}).get("band"),
                    "truth": None if not cand.truth else cand.truth.get("regression", {}).get(key),
                }
            )
    categorical_targets = []
    for key in KEY_TARGET_GROUPS["character"]:
        row = preds.get(key)
        if row:
            categorical_targets.append(
                {
                    "target": key,
                    "predicted_class": row.get("predicted_class"),
                    "confidence": row.get("confidence"),
                    "band": conf.get(key, {}).get("band"),
                    "truth": None if not cand.truth else cand.truth.get("multiclass", {}).get(key),
                }
            )
    binary_targets = []
    for key, row in preds.items():
        if row.get("kind") == "binary":
            binary_targets.append(
                {
                    "target": key,
                    "predicted_label": row.get("predicted_label"),
                    "probability": row.get("probability"),
                    "band": conf.get(key, {}).get("band"),
                    "truth": None if not cand.truth else cand.truth.get("binary", {}).get(key),
                }
            )

    top_local, top_global = {}, {}
    for target_name in preds.keys():
        local_rows = list(((cand.local_compact or {}).get(target_name, {}) or {}).get("top_features", []))[:2]
        global_rows = list(((cand.global_context or {}).get(target_name, {}) or {}).get("top_global_features", []))[:2]
        if local_rows:
            top_local[target_name] = [f"{r.get('side')}::{r.get('base_feature')}" for r in local_rows]
        if global_rows:
            top_global[target_name] = [f"{r.get('side')}::{r.get('base_feature')}" for r in global_rows]

    return {
        "pair_key": cand.pair_key,
        "donor_idx": cand.donor_idx,
        "acceptor_idx": cand.acceptor_idx,
        "metrics": cand.metrics,
        "regression_targets": regression_targets,
        "categorical_targets": categorical_targets,
        "binary_targets": binary_targets,
        "dominant_side_counts": _dominant_side_summary(cand.global_context),
        "top_local_xai": top_local,
        "top_global_xai": top_global,
        "literature_hit_count": len(cand.literature_hits),
        "literature_summary": cand.literature_summary,
    }


def _extract_tag(text: str, tag: str) -> str:
    m = re.search(rf"<{tag}>\s*(.*?)\s*</{tag}>", text, flags=re.DOTALL | re.IGNORECASE)
    return m.group(1).strip() if m else ""


def _clean(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def deterministic_rank(finalists: list[CandidateEval], final_k: int) -> list[dict[str, Any]]:
    ordered = sorted(finalists, key=lambda c: c.compromise_score, reverse=True)[:final_k]
    out = []
    for rank, cand in enumerate(ordered, start=1):
        out.append(
            {
                "pair_key": cand.pair_key,
                "rank": rank,
                "verdict": "recommended" if rank == 1 else "secondary",
                "rationale": (
                    f"This pair stays attractive after the Pareto screen because it combines "
                    f"low S1_Oscillator_Strength={cand.metrics.get('s1_oscillator_strength')}, "
                    f"S1_Character class-2 support={cand.metrics.get('s1_character_class2_probability')} "
                    f"(predicted_class={cand.metrics.get('s1_character_predicted_class')}), "
                    f"and core_confidence_mean={cand.metrics.get('core_confidence_mean')} without being dominated on the updated screening/reliability objectives."
                ),
                "caveat": "This is the deterministic fallback ranking and should be checked against application-specific chemistry constraints.",
                "compromise_score": cand.compromise_score,
            }
        )
    return out


def llm_rank_finalists(pipeline: HybridReportPipeline, finalists: list[CandidateEval], final_k: int) -> list[dict[str, Any]]:
    if not finalists:
        return []
    llm = getattr(pipeline, "llm", None)
    if llm is None or not hasattr(llm, "_generate_text"):
        return deterministic_rank(finalists, final_k)

    packets = [compact_candidate_packet(c) for c in finalists]
    system = (
        "You are a rigorous computational-chemistry reviewer selecting promising donor-acceptor pairs from a screened shortlist. "
        "For this batch screen, prefer candidates with the lowest possible S1_Oscillator_Strength and S1_Character equal to class 2. "
        "Use the S1_Character class-2 probability to break ties between candidates that are predicted as class 2. "
        "Also consider strong confidence, low obvious OOD risk, coherent redox behaviour, and chemically interpretable XAI patterns. "
        "Use all provided evidence. Do not choose solely on one scalar target. Do not output placeholder text."
    )
    user = (
        "<candidate_packets>\n"
        + json.dumps(packets, ensure_ascii=False, indent=2)
        + "\n</candidate_packets>\n\n"
        + "<instructions>\n"
        + "Return only XML with this structure:\n"
        + "<ranking>\n"
        + "  <item>\n"
        + "    <pair_key>candidate identifier</pair_key>\n"
        + "    <rank>1</rank>\n"
        + "    <verdict>recommended / secondary / exploratory</verdict>\n"
        + "    <rationale>2-4 sentences in technical chemistry language.</rationale>\n"
        + "    <caveat>1 sentence caveat.</caveat>\n"
        + "  </item>\n"
        + "</ranking>\n"
        + f"Rank exactly the best {final_k} candidates from the shortlist.\n"
        + "</instructions>"
    )
    try:
        text = llm._generate_text(
            [{"role": "system", "content": system}, {"role": "user", "content": user}],
            desc="LLM finalist ranking",
            max_new_tokens=max(320, min(int(pipeline.settings.llm.max_tokens), 640)),
        )
    except Exception:
        return deterministic_rank(finalists, final_k)

    items = re.findall(r"<item>\s*(.*?)\s*</item>", text, flags=re.DOTALL | re.IGNORECASE)
    key_to_cand = {c.pair_key: c for c in finalists}
    parsed = []
    for item in items:
        pair_key = _extract_tag(item, "pair_key")
        if pair_key not in key_to_cand:
            continue
        rationale = _clean(_extract_tag(item, "rationale"))
        if not rationale:
            continue
        try:
            rank = int(_extract_tag(item, "rank"))
        except Exception:
            rank = len(parsed) + 1
        parsed.append(
            {
                "pair_key": pair_key,
                "rank": rank,
                "verdict": _extract_tag(item, "verdict") or "recommended",
                "rationale": rationale,
                "caveat": _clean(_extract_tag(item, "caveat")),
                "compromise_score": key_to_cand[pair_key].compromise_score,
            }
        )
    if not parsed:
        return deterministic_rank(finalists, final_k)

    parsed.sort(key=lambda x: (x["rank"], -x["compromise_score"]))
    seen, uniq = set(), []
    for item in parsed:
        if item["pair_key"] in seen:
            continue
        seen.add(item["pair_key"])
        uniq.append(item)
    return uniq[:final_k]


def write_candidates_csv(path: Path, candidates: list[CandidateEval]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pareto_keys = {c.pair_key for c in pareto_front(candidates)}
    fieldnames = [
        "pair_key",
        "donor_idx",
        "acceptor_idx",
        "s1_oscillator_strength",
        "s1_character_predicted_class",
        "s1_character_class2_probability",
        "s1_character_is_class2",
        "s1_character_class2_score",
        "s1_excitation_energy",
        "brightness_mean",
        "excitation_mean",
        "redox_mean",
        "confidence_mean",
        "core_confidence_mean",
        "low_confidence_count",
        "ood_score",
        "literature_hits",
        "mae_excitation_mean",
        "mae_oscillator_mean",
        "mae_redox_mean",
        "multiclass_accuracy_mean",
        "binary_accuracy_mean",
        "compromise_score",
        "is_pareto",
    ]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for cand in candidates:
            writer.writerow(
                {
                    "pair_key": cand.pair_key,
                    "donor_idx": cand.donor_idx,
                    "acceptor_idx": cand.acceptor_idx,
                    "s1_oscillator_strength": cand.metrics.get("s1_oscillator_strength"),
                    "s1_character_predicted_class": cand.metrics.get("s1_character_predicted_class"),
                    "s1_character_class2_probability": cand.metrics.get("s1_character_class2_probability"),
                    "s1_character_is_class2": cand.metrics.get("s1_character_is_class2"),
                    "s1_character_class2_score": cand.metrics.get("s1_character_class2_score"),
                    "s1_excitation_energy": cand.metrics.get("s1_excitation_energy"),
                    "brightness_mean": cand.metrics.get("brightness_mean"),
                    "excitation_mean": cand.metrics.get("excitation_mean"),
                    "redox_mean": cand.metrics.get("redox_mean"),
                    "confidence_mean": cand.metrics.get("confidence_mean"),
                    "core_confidence_mean": cand.metrics.get("core_confidence_mean"),
                    "low_confidence_count": cand.metrics.get("low_confidence_count"),
                    "ood_score": cand.metrics.get("ood_score"),
                    "literature_hits": cand.metrics.get("literature_hits"),
                    "mae_excitation_mean": cand.metrics.get("mae_excitation_mean"),
                    "mae_oscillator_mean": cand.metrics.get("mae_oscillator_mean"),
                    "mae_redox_mean": cand.metrics.get("mae_redox_mean"),
                    "multiclass_accuracy_mean": cand.metrics.get("multiclass_accuracy_mean"),
                    "binary_accuracy_mean": cand.metrics.get("binary_accuracy_mean"),
                    "compromise_score": cand.compromise_score,
                    "is_pareto": int(cand.pair_key in pareto_keys),
                }
            )


def build_markdown(split: str, candidates: list[CandidateEval], pareto_candidates: list[CandidateEval], finalists: list[CandidateEval], ranked: list[dict[str, Any]]) -> str:
    lines = [
        "# Test-set evaluation and candidate recommendation",
        "",
        f"Evaluated split: **{split}**",
        f"Number of evaluated pairs: **{len(candidates)}**",
        f"Pareto-screen survivors: **{len(pareto_candidates)}**",
        "",
        "## How this ranking was constructed",
        "",
        "The split was evaluated with the existing surrogate, local XAI, global XAI, and confidence stack.",
        "Candidates were screened using a Pareto front over the updated batch objectives: low `S1_Oscillator_Strength`, `S1_Character` equal to class 2, confidence, and low-confidence burden.",
        "The old aggregate `brightness_mean` and `excitation_mean` values are still exported for traceability, but they are no longer the first two screening objectives.",
        "A compromise score was used only to form a shortlist. The final recommendation was then made by the local fine-tuned LLM from compact candidate packets using predicted properties, reliability signals, and XAI evidence.",
        "If ground-truth labels are present in the split loaders, they are exported for paper-side evaluation but are not used to choose the recommended finalists.",
        "",
        "## Final recommendations",
        "",
    ]
    finalist_map = {c.pair_key: c for c in finalists}
    for item in ranked:
        cand = finalist_map.get(item["pair_key"])
        if cand is None:
            continue
        lines.append(f"### Rank {item['rank']}: {item['pair_key']}")
        lines.append(f"- **Donor index:** {cand.donor_idx}")
        lines.append(f"- **Acceptor index:** {cand.acceptor_idx}")
        lines.append(f"- **Verdict:** {item['verdict']}")
        lines.append(f"- **S1 oscillator strength:** {cand.metrics.get('s1_oscillator_strength')}")
        lines.append(f"- **S1 character predicted class:** {cand.metrics.get('s1_character_predicted_class')}")
        lines.append(f"- **P(S1 character = 2):** {cand.metrics.get('s1_character_class2_probability')}")
        lines.append(f"- **S1 character is class 2:** {bool(cand.metrics.get('s1_character_is_class2'))}")
        lines.append(f"- **Core confidence mean:** {cand.metrics.get('core_confidence_mean')}")
        lines.append(f"- **Low-confidence targets:** {cand.metrics.get('low_confidence_count')}")
        lines.append(f"- **Compromise score:** {cand.compromise_score:.4f}")
        lines.append("")
        lines.append(item["rationale"])
        lines.append("")
        if item.get("caveat"):
            lines.append(f"**Caveat:** {item['caveat']}")
            lines.append("")

    lines += [
        "## Shortlist overview",
        "",
        "| Pair | Donor | Acceptor | S1 oscillator strength | S1 character class | P(class 2) | Core confidence mean | Low-confidence count | Pareto |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    pareto_keys = {c.pair_key for c in pareto_candidates}
    for cand in sorted(candidates, key=lambda c: c.compromise_score, reverse=True)[: max(10, len(finalists))]:
        lines.append(
            f"| {cand.pair_key} | {cand.donor_idx} | {cand.acceptor_idx} | "
            f"{cand.metrics.get('s1_oscillator_strength')} | {cand.metrics.get('s1_character_predicted_class')} | "
            f"{cand.metrics.get('s1_character_class2_probability')} | "
            f"{cand.metrics.get('core_confidence_mean')} | {cand.metrics.get('low_confidence_count')} | "
            f"{'yes' if cand.pair_key in pareto_keys else 'no'} |"
        )

    lines += [
        "",
        "## Notes",
        "",
        "- This script uses the actual split loaders from `xai_surrogate_utils.loader_sequence(...)` when `--pairs-file` is not supplied.",
        "- The expensive narrative step is reserved for the shortlist rather than the full split.",
        "- Full chemist-facing reports can still be emitted for the top-ranked finalists.",
        "",
    ]
    return "\n".join(lines)


def maybe_emit_detailed_reports(pipeline: HybridReportPipeline, ranked: list[dict[str, Any]], candidates: list[CandidateEval], out_dir: Path, limit: int) -> None:
    if limit <= 0:
        return
    key_to_payload = {c.pair_key: c.pair_payload for c in candidates}
    reports_dir = out_dir / "detailed_reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    for item in ranked[:limit]:
        payload = key_to_payload.get(item["pair_key"])
        if payload is None:
            continue
        response = pipeline.run(PairInputAdapter.validate_python(payload))
        (reports_dir / f"{item['pair_key']}.md").write_text(response.markdown, encoding="utf-8")
        _dump_json(reports_dir / f"{item['pair_key']}.json", response.model_dump())


def main() -> None:
    args = parse_args()
    settings = ProjectSettings.from_yaml(args.config)
    pipeline = HybridReportPipeline(settings)

    payloads, truth_map = discover_pairs_and_truth(
        pipeline,
        split=args.split,
        pairs_file=args.pairs_file,
        max_cases=args.max_cases,
    )

    candidates = []
    for idx, payload in enumerate(payloads, start=1):
        pair_key = f"d{payload.get('donor_idx')}_a{payload.get('acceptor_idx')}"
        print(f"[{idx}/{len(payloads)}] evaluating donor={payload.get('donor_idx')} acceptor={payload.get('acceptor_idx')}")
        candidates.append(
            evaluate_case(
                pipeline,
                payload,
                use_literature=False,
                truth=truth_map.get(pair_key),
            )
        )

    assign_compromise_scores(candidates)
    pareto_candidates = pareto_front(candidates)

    shortlist = sorted(pareto_candidates, key=lambda c: c.compromise_score, reverse=True)[: args.shortlist_k]
    if len(shortlist) < args.shortlist_k:
        used = {c.pair_key for c in shortlist}
        filler = [c for c in sorted(candidates, key=lambda c: c.compromise_score, reverse=True) if c.pair_key not in used]
        shortlist.extend(filler[: max(0, args.shortlist_k - len(shortlist))])

    finalists = shortlist
    if args.use_literature_finalists:
        shortlist_keys = {c.pair_key for c in shortlist}
        finalists = []
        for payload in payloads:
            pair_key = f"d{payload.get('donor_idx')}_a{payload.get('acceptor_idx')}"
            if pair_key in shortlist_keys:
                finalists.append(
                    evaluate_case(
                        pipeline,
                        payload,
                        use_literature=True,
                        truth=truth_map.get(pair_key),
                    )
                )
        assign_compromise_scores(finalists)
        finalists = sorted(finalists, key=lambda c: c.compromise_score, reverse=True)

    ranked = llm_rank_finalists(pipeline, finalists, args.final_k)

    out_dir = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    write_candidates_csv(out_dir / "all_candidates.csv", candidates)
    _dump_json(out_dir / "all_candidates.json", [c.__dict__ for c in candidates])
    _dump_json(out_dir / "pareto_shortlist.json", [c.__dict__ for c in pareto_candidates])
    _dump_json(out_dir / "finalists.json", [c.__dict__ for c in finalists])
    _dump_json(out_dir / "recommendations.json", ranked)
    (out_dir / "recommendations.md").write_text(
        build_markdown(args.split, candidates, pareto_candidates, finalists, ranked),
        encoding="utf-8",
    )
    maybe_emit_detailed_reports(pipeline, ranked, candidates, out_dir, args.emit_detailed_reports)

    print(f"[OK] wrote {out_dir / 'all_candidates.csv'}")
    print(f"[OK] wrote {out_dir / 'recommendations.md'}")
    print(f"[OK] wrote {out_dir / 'recommendations.json'}")
    if truth_map:
        print("[OK] embedded ground-truth labels from split loaders into candidate outputs")
    if args.emit_detailed_reports > 0:
        print(f"[OK] wrote detailed reports to {out_dir / 'detailed_reports'}")


if __name__ == "__main__":
    main()
