from __future__ import annotations

import json
from typing import Any, Sequence

from hybrid_pipeline.settings import ProjectSettings


NOISY_KEYS = {
    "adjacency",
    "atom_features",
    "bond_features",
    "edge_attr",
    "edge_index",
    "embedding",
    "embeddings",
    "features",
    "fingerprint",
    "graph",
    "left_payload",
    "matrix",
    "node_features",
    "payload",
    "right_payload",
    "tensor",
    "vector",
}

PRIORITY_KEYS = [
    "mode",
    "request_notes",
    "pair_id",
    "sample_id",
    "left_index",
    "right_index",
    "left_name",
    "right_name",
    "monomer_a",
    "monomer_b",
    "dataset",
    "split",
]


def _trim_text(value: Any, max_chars: int = 500) -> str:
    text = "" if value is None else str(value)
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 3] + "..."


def _is_scalar(value: Any) -> bool:
    return value is None or isinstance(value, (str, int, float, bool))


def _priority_sort(keys: Sequence[str]) -> list[str]:
    lookup = {key: idx for idx, key in enumerate(PRIORITY_KEYS)}
    return sorted(keys, key=lambda key: (lookup.get(key, 10_000), key))


def _compact_obj(value: Any, *, depth: int = 0, max_depth: int = 3, max_items: int = 8) -> Any:
    if hasattr(value, "model_dump"):
        value = value.model_dump()

    if _is_scalar(value):
        return _trim_text(value, 300) if isinstance(value, str) else value

    if depth >= max_depth:
        if isinstance(value, dict):
            return {"_summary": f"dict[{len(value)}]"}
        if isinstance(value, (list, tuple, set)):
            return {"_summary": f"list[{len(value)}]"}
        return _trim_text(value, 200)

    if isinstance(value, dict):
        keys = [str(key) for key in value.keys() if str(key) not in NOISY_KEYS]
        compact: dict[str, Any] = {}
        for key in _priority_sort(keys)[:max_items]:
            compact[key] = _compact_obj(value[key], depth=depth + 1, max_depth=max_depth, max_items=max_items)
        if len(keys) > max_items:
            compact["_truncated_keys"] = len(keys) - max_items
        return compact

    if isinstance(value, (list, tuple, set)):
        seq = list(value)
        compact_items = [
            _compact_obj(item, depth=depth + 1, max_depth=max_depth, max_items=max_items)
            for item in seq[:max_items]
        ]
        if len(seq) > max_items:
            compact_items.append({"_truncated_items": len(seq) - max_items})
        return compact_items

    return _trim_text(value, 200)


def _json_block(payload: Any) -> str:
    return json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=False)


def _compact_request_payload(request_payload: dict[str, Any]) -> dict[str, Any]:
    compact = _compact_obj(request_payload, max_depth=2, max_items=10)
    if isinstance(compact, dict):
        return compact
    return {"request": compact}


def _compact_flat_predictions(flat_predictions: dict[str, dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for target_name, row in flat_predictions.items():
        compact_row = {
            key: row.get(key)
            for key in [
                "kind",
                "predicted_class",
                "predicted_label",
                "probability",
                "confidence",
                "value",
                "units",
            ]
            if key in row
        }
        if not compact_row:
            compact_row = _compact_obj(row, max_depth=2, max_items=8)
        out[str(target_name)] = compact_row
    return out


def _compact_confidence(confidence: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for target_name, row in confidence.items():
        if hasattr(row, "model_dump"):
            row = row.model_dump()
        out[str(target_name)] = {
            "score": row.get("score"),
            "band": row.get("band"),
            "rationale": list(row.get("rationale", []))[:2],
            "components": _compact_obj(row.get("components", {}), max_depth=2, max_items=6),
        }
    return out


def _compact_local_compact(local_compact: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    neighbor_support = local_compact.get("neighbor_support")
    if neighbor_support is not None:
        out["neighbor_support"] = _compact_obj(neighbor_support, max_depth=2, max_items=6)

    for target_name, row in local_compact.items():
        if target_name == "neighbor_support":
            continue
        out[str(target_name)] = {
            "top_features": list(row.get("top_features", []))[:3],
            "top_nodes": list(row.get("top_nodes", []))[:2],
            "top_edges": list(row.get("top_edges", []))[:2],
        }
    return out


def _compact_global_context(global_context: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {
        "metadata": _compact_obj(global_context.get("metadata", {}), max_depth=2, max_items=8),
        "selected_ale_base_features": list(global_context.get("selected_ale_base_features", []))[:6],
    }
    for target_name, row in global_context.items():
        if target_name in {"metadata", "selected_ale_base_features"}:
            continue
        out[str(target_name)] = {
            "top_global_features": list(row.get("top_global_features", []))[:3],
            "side_responsibility": row.get("side_responsibility", {}),
            "audit_summary": list(row.get("audit_summary", []))[:1],
            "ale_support": list(row.get("ale_support", []))[:1],
        }
    return out


def _compact_literature_hits(hits: Sequence[Any], *, max_hits: int = 2, max_chars: int = 650) -> list[dict[str, Any]]:
    compact_hits: list[dict[str, Any]] = []
    for hit in list(hits)[:max_hits]:
        row = hit.model_dump() if hasattr(hit, "model_dump") else dict(hit)
        compact_hits.append(
            {
                "chunk_id": row.get("chunk_id"),
                "source": row.get("source"),
                "rank": row.get("rank"),
                "fused_score": row.get("fused_score"),
                "text": _trim_text(row.get("text", ""), max_chars),
            }
        )
    return compact_hits


def build_literature_summary_messages(
    settings: ProjectSettings,
    query: str,
    hits: Sequence[Any],
) -> list[dict[str, str]]:
    compact_hits = _compact_literature_hits(
        hits,
        max_hits=int(min(3, getattr(settings.literature, "top_k_final", 3) or 3)),
        max_chars=700,
    )

    system_prompt = (
        "You are a careful scientific evidence summarizer. "
        "Use only the retrieved text. "
        "Prefer short, evidence-grounded claims. "
        "If evidence is weak, incomplete, or contradictory, say so explicitly."
    )

    user_prompt = (
        "<retrieved_chunks>\n"
        f"{_json_block(compact_hits)}\n"
        "</retrieved_chunks>\n\n"
        "<retrieval_query>\n"
        f"{_trim_text(query, 1000)}\n"
        "</retrieval_query>\n\n"
        "<instructions>\n"
        "Write only XML with this structure:\n"
        "<literature_summary>\n"
        "  <claims>\n"
        "    <item>short claim</item>\n"
        "  </claims>\n"
        "  <uncertainties>\n"
        "    <item>short limitation or uncertainty</item>\n"
        "  </uncertainties>\n"
        "</literature_summary>\n"
        "</instructions>\n\n"
        "<task>\n"
        "Summarize only the evidence directly supported by the retrieved chunks. "
        "Keep the summary compact, uncertainty-aware, and non-redundant.\n"
        "</task>"
    )

    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


def build_report_packet(
    *,
    settings: ProjectSettings,
    request_payload: dict[str, Any],
    flat_predictions: dict[str, dict[str, Any]],
    confidence: dict[str, Any],
    local_compact: dict[str, Any],
    global_context: dict[str, Any],
    literature_summary: dict[str, Any] | None,
    literature_hits: Sequence[Any],
) -> dict[str, Any]:
    return {
        "request": _compact_request_payload(request_payload),
        "predictions": _compact_flat_predictions(flat_predictions),
        "confidence": _compact_confidence(confidence),
        "local_xai": _compact_local_compact(local_compact),
        "global_xai": _compact_global_context(global_context),
        "literature_summary": _compact_obj(literature_summary, max_depth=3, max_items=8) if literature_summary else None,
        "literature_hits": _compact_literature_hits(literature_hits),
        "system_prompt_style": str(getattr(settings.llm, "system_prompt_style", "reviewer") or "reviewer").lower(),
    }


def build_report_overview_messages(
    *,
    settings: ProjectSettings,
    packet: dict[str, Any],
) -> list[dict[str, str]]:
    style = str(getattr(settings.llm, "system_prompt_style", "reviewer") or "reviewer").lower()
    if style == "reviewer":
        system_prompt = (
            "You are a rigorous reviewer writing an uncertainty-aware technical assessment. "
            "Use only the supplied case packet. "
            "Do not invent mechanisms, literature claims, or evidence that are not present. "
            "Prefer short, precise statements over verbose prose."
        )
    else:
        system_prompt = (
            "You are a careful scientific reporting assistant. "
            "Use only the supplied case packet and keep the report concise and evidence-grounded."
        )

    user_prompt = (
        "<case_packet>\n"
        f"{_json_block(packet)}\n"
        "</case_packet>\n\n"
        "<instructions>\n"
        "Write only XML with this structure:\n"
        "<report_overview>\n"
        "  <executive_summary>\n"
        "    <item>short summary bullet</item>\n"
        "  </executive_summary>\n"
        "  <key_findings>\n"
        "    <item>short finding bullet</item>\n"
        "  </key_findings>\n"
        "  <limitations>\n"
        "    <item>short limitation bullet</item>\n"
        "  </limitations>\n"
        "</report_overview>\n"
        "Keep every bullet short, specific, and evidence-grounded.\n"
        "</instructions>\n\n"
        "<task>\n"
        "Produce the compact report overview for this single case. "
        "If literature support is absent or weak, rely on the model/XAI evidence and explicitly note the limitation.\n"
        "</task>"
    )

    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


def build_target_discussion_messages(
    *,
    settings: ProjectSettings,
    packet: dict[str, Any],
    target_name: str,
) -> list[dict[str, str]]:
    style = str(getattr(settings.llm, "system_prompt_style", "reviewer") or "reviewer").lower()
    if style == "reviewer":
        system_prompt = (
            "You are a rigorous reviewer writing a target-specific assessment. "
            "Use only the supplied target packet. "
            "Be compact, uncertainty-aware, and avoid speculative mechanistic claims."
        )
    else:
        system_prompt = (
            "You are a careful scientific reporting assistant writing a target-specific assessment. "
            "Use only the supplied target packet and be concise."
        )

    target_packet = {
        "request": packet.get("request", {}),
        "target_name": target_name,
        "prediction": packet.get("predictions", {}).get(target_name, {}),
        "confidence": packet.get("confidence", {}).get(target_name, {}),
        "local_xai": packet.get("local_xai", {}).get(target_name, {}),
        "global_xai": packet.get("global_xai", {}).get(target_name, {}),
        "literature_summary": packet.get("literature_summary"),
        "literature_hits": packet.get("literature_hits", []),
    }

    user_prompt = (
        "<target_packet>\n"
        f"{_json_block(target_packet)}\n"
        "</target_packet>\n\n"
        "<instructions>\n"
        "Write only XML with this structure:\n"
        "<target_report>\n"
        f"  <target_name>{target_name}</target_name>\n"
        "  <summary>5-10 sentences describing the prediction and the strongest supporting evidence.</summary>\n"
        "  <mechanistic_rationale>3-6 sentences connecting local and global XAI only if warranted.</mechanistic_rationale>\n"
        "  <confidence_note>1-2 sentences about confidence and uncertainty.</confidence_note>\n"
        "  <evidence_items>\n"
        "    <item>short evidence bullet</item>\n"
        "  </evidence_items>\n"
        "</target_report>\n"
        "Keep every section short and evidence-grounded.\n"
        "</instructions>\n\n"
        "<task>\n"
        "Produce the compact target-specific assessment for this one target.\n"
        "</task>"
    )

    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
