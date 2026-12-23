from __future__ import annotations

import re
from collections import Counter, defaultdict
from typing import Any, Iterable

from hybrid_pipeline.schemas import LiteratureEvidenceSummary, RetrievedChunk, StructuredLLMReport, TargetConfidence


SUMMARY_TARGET_ORDER = [
    "S1_Excitation_Energy",
    "BS_Excitation_Energy",
    "EA",
    "IP",
    "S1_Oscillator_Strength",
    "BS_Oscillator_Strength",
    "S1_Dominant_Omega",
    "BS_Dominant_Omega",
]


def _get(obj: Any, key: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _clean_text(value: Any) -> str:
    text = "" if value is None else str(value)
    return re.sub(r"\s+", " ", text).strip()


def _nonempty(value: Any) -> bool:
    if value is None:
        return False
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, (list, tuple, set, dict)):
        return len(value) > 0
    return True


def _looks_bad_llm_text(text: str) -> bool:
    low = _clean_text(text).lower()
    if not low:
        return True
    bad_tokens = (
        "2-4 sentences describing",
        "1-3 sentences connecting",
        "write only xml",
        "prediction summary {",
        "confidence {",
        "<target_report>",
    )
    return any(tok in low for tok in bad_tokens)


def _fmt_float(value: Any, digits: int = 3) -> str:
    try:
        return f"{float(value):.{digits}f}"
    except Exception:
        return "n/a"


def _fmt_output(row: dict[str, Any]) -> str:
    display = row.get("display_value")
    if _nonempty(display):
        return str(display)
    if "value" in row:
        return _fmt_float(row.get("value"), 4)
    if "probability" in row and "predicted_label" in row:
        return f"label {row.get('predicted_label')} (p={_fmt_float(row.get('probability'), 3)})"
    if "predicted_class" in row:
        return f"class {row.get('predicted_class')} (p={_fmt_float(row.get('confidence'), 3)})"
    return "n/a"


def _confidence_badge(conf: TargetConfidence | dict[str, Any] | None) -> str:
    if conf is None:
        return "⚪ n/a"
    band = str(_get(conf, "band", "n/a")).lower()
    score = _fmt_float(_get(conf, "score"), 3)
    icon = {"high": "🟢", "medium": "🟡", "low": "🔴"}.get(band, "⚪")
    return f"{icon} {band} ({score})"


def _kind_group(kind: str | None) -> str:
    kind = str(kind or "").lower()
    if kind == "regression":
        return "Regression targets"
    if kind == "multiclass":
        return "Multiclass targets"
    if kind == "binary":
        return "Binary outcomes"
    return "Other targets"


def _render_input_header(request_payload: dict[str, Any]) -> list[str]:
    lines = ["## Input summary"]
    mode = request_payload.get("mode")
    if mode == "indices":
        lines.append(f"- **Mode:** {mode}")
        lines.append(f"- **Donor index:** {request_payload.get('donor_idx')}")
        lines.append(f"- **Acceptor index:** {request_payload.get('acceptor_idx')}")
    else:
        donor = request_payload.get("donor", {}) or {}
        acceptor = request_payload.get("acceptor", {}) or {}
        lines.append("- **Mode:** payload")
        lines.append(f"- **Donor:** {donor.get('name') or 'n/a'}")
        lines.append(f"- **Acceptor:** {acceptor.get('name') or 'n/a'}")
    if request_payload.get("request_notes"):
        lines.append(f"- **Notes:** {request_payload.get('request_notes')}")
    return lines


def _estimated_values_table(flat_predictions: dict[str, dict[str, Any]], confidence: dict[str, TargetConfidence], global_context: dict[str, Any]) -> list[str]:
    order = [name for name in SUMMARY_TARGET_ORDER if name in flat_predictions] + [name for name in flat_predictions if name not in SUMMARY_TARGET_ORDER]
    lines = [
        "## Estimated values at a glance",
        "| Target | Output | Kind | Confidence | Dominant side |",
        "|---|---:|---|---|---|",
    ]
    for target_name in order:
        row = flat_predictions[target_name]
        conf = confidence.get(target_name)
        ctx = global_context.get(target_name, {}) if isinstance(global_context, dict) else {}
        sides = ctx.get("side_responsibility", {}) if isinstance(ctx, dict) else {}
        dominant = "—"
        if "A" in sides and "B" in sides:
            dominant = "A" if float(sides["A"]) >= float(sides["B"]) else "B"
        lines.append(f"| {target_name} | {_fmt_output(row)} | {row.get('kind')} | {_confidence_badge(conf)} | {dominant} |")
    return lines


def _confidence_snapshot(confidence: dict[str, TargetConfidence]) -> list[str]:
    counter = Counter(str(_get(item, "band", "n/a")).lower() for item in confidence.values())
    lines = ["## Confidence profile"]
    lines.append(f"- 🟢 **High confidence targets:** {counter.get('high', 0)}")
    lines.append(f"- 🟡 **Medium confidence targets:** {counter.get('medium', 0)}")
    lines.append(f"- 🔴 **Low confidence targets:** {counter.get('low', 0)}")
    if confidence:
        most_certain = max(confidence.items(), key=lambda kv: float(_get(kv[1], "score", 0.0)))
        least_certain = min(confidence.items(), key=lambda kv: float(_get(kv[1], "score", 0.0)))
        lines.append(f"- **Most certain target:** {most_certain[0]} ({_confidence_badge(most_certain[1])})")
        lines.append(f"- **Least certain target:** {least_certain[0]} ({_confidence_badge(least_certain[1])})")
    return lines


def _summary_paragraphs(structured_report: StructuredLLMReport | None) -> list[str]:
    paragraphs: list[str] = []
    if structured_report is None:
        return paragraphs
    global_text = _clean_text(_get(structured_report, "global_interpretation"))
    if global_text and not _looks_bad_llm_text(global_text):
        parts = [part.strip() for part in re.split(r"\n\s*\n", global_text) if part.strip()]
        if parts:
            paragraphs.extend(parts)
        else:
            sentences = re.split(r"(?<=[.!?])\s+", global_text)
            chunk: list[str] = []
            for sent in sentences:
                if not sent.strip():
                    continue
                chunk.append(sent.strip())
                if len(chunk) >= 3:
                    paragraphs.append(" ".join(chunk))
                    chunk = []
            if chunk:
                paragraphs.append(" ".join(chunk))
    return paragraphs


def _quick_takeaways(structured_report: StructuredLLMReport | None) -> list[str]:
    lines = ["## Quick takeaways"]
    bullets = list(getattr(structured_report, "executive_summary", []) or []) if structured_report is not None else []
    clean_bullets = [_clean_text(item) for item in bullets if _clean_text(item)]
    if not clean_bullets:
        return []
    for bullet in clean_bullets[:4]:
        lines.append(f"- {bullet}")
    return lines


def _top_feature_rows(target_view: dict[str, Any], limit: int = 3) -> list[str]:
    rows = []
    for feat in list((target_view or {}).get("top_features", []))[:limit]:
        rows.append(f"- `{feat.get('side')}::{feat.get('base_feature')}` (attr={_fmt_float(feat.get('attribution'), 3)}, raw={_fmt_float(feat.get('raw_value'), 3)})")
    return rows


def _global_feature_rows(target_context: dict[str, Any], limit: int = 3) -> list[str]:
    rows = []
    for feat in list((target_context or {}).get("top_global_features", []))[:limit]:
        rows.append(f"- `{feat.get('side')}::{feat.get('base_feature')}` (mean |attr|={_fmt_float(feat.get('mean_abs_attr'), 3)})")
    return rows


def _side_responsibility_line(target_context: dict[str, Any]) -> str | None:
    sides = target_context.get("side_responsibility", {}) if isinstance(target_context, dict) else {}
    if not sides or "A" not in sides or "B" not in sides:
        return None
    a = float(sides["A"])
    b = float(sides["B"])
    dominant = "A" if a >= b else "B"
    return f"Dominant side responsibility: **{dominant}** (A={_fmt_float(a, 3)}, B={_fmt_float(b, 3)})"


def _audit_rows(target_context: dict[str, Any], limit: int = 2) -> list[str]:
    rows = []
    for item in list((target_context or {}).get("audit_summary", []))[:limit]:
        rows.append(f"- {item.get('audit_group')}: mean absolute prediction delta = {_fmt_float(item.get('mean_abs_prediction_delta'), 3)}")
    return rows


def _ale_rows(target_context: dict[str, Any], limit: int = 2) -> list[str]:
    rows = []
    for item in list((target_context or {}).get("ale_support", []))[:limit]:
        rows.append(f"- `{item.get('feature')}` in [{_fmt_float(item.get('bin_left'), 3)}, {_fmt_float(item.get('bin_right'), 3)}], ALE={_fmt_float(item.get('ale'), 3)}, local distance={_fmt_float(item.get('distance_to_local_value'), 3)}")
    return rows


def _clean_evidence_refs(evidence: Iterable[Any]) -> list[str]:
    refs = []
    for ev in evidence or []:
        source = _clean_text(_get(ev, "source"))
        chunk_id = _get(ev, "chunk_id")
        note = _clean_text(_get(ev, "note"))
        if not source and not chunk_id and not note:
            continue
        ref = source or "source"
        if chunk_id:
            ref += f"::{chunk_id}"
        if note:
            ref += f" — {note}"
        refs.append(ref)
    return refs


def _extract_target_hint(text: str, target_names: list[str]) -> str | None:
    text = _clean_text(text)
    if not text:
        return None
    for target_name in sorted(target_names, key=len, reverse=True):
        if text.startswith(f"{target_name}:"):
            return target_name
        if re.search(rf"\b{re.escape(target_name)}\b", text[:120]):
            return target_name
    return None


def _map_discussions(structured_report: StructuredLLMReport | None, target_names: list[str]) -> dict[str, Any]:
    mapping = {}
    if structured_report is None:
        return mapping
    used = set()
    leftovers = []
    for item in structured_report.per_target_discussion:
        explicit_target = _clean_text(_get(item, "target"))
        headline = _clean_text(_get(item, "headline"))
        interp = _clean_text(_get(item, "scientific_interpretation"))
        hint = explicit_target or _extract_target_hint(headline, target_names) or _extract_target_hint(interp, target_names)
        if hint and hint in target_names and hint not in used:
            mapping[hint] = item
            used.add(hint)
        else:
            leftovers.append(item)
    remaining = [name for name in target_names if name not in used]
    for target_name, item in zip(remaining, leftovers):
        mapping[target_name] = item
    return mapping


def _derive_headline(target_name: str, row: dict[str, Any], conf: TargetConfidence | None, item: Any | None) -> str:
    given = _clean_text(_get(item, "headline")) if item is not None else ""
    if given and not _looks_bad_llm_text(given):
        return given
    band = str(_get(conf, "band", "uncertain")).lower() if conf is not None else "uncertain"
    return f"{target_name}: {_fmt_output(row)} with {band} confidence."


def _literature_summary_lines(summary: LiteratureEvidenceSummary | None) -> list[str]:
    lines = ["## Literature context"]
    if summary is None:
        lines.append("> No validated LLM literature summary was produced.")
        return lines
    overview = _clean_text(_get(summary, "overview"))
    if overview:
        lines.append(overview)
    claims = list(_get(summary, "claims", []) or [])
    if claims:
        lines.append("")
        lines.append("### Supported literature claims")
        for claim in claims:
            claim_text = _clean_text(_get(claim, "claim"))
            support_strength = _clean_text(_get(claim, "support_strength"))
            relation = _clean_text(_get(claim, "relation_to_case"))
            lead = f"- {claim_text}"
            suffix = []
            if support_strength:
                suffix.append(f"support={support_strength}")
            if relation:
                suffix.append(f"relation={relation}")
            if suffix:
                lead += f" ({'; '.join(suffix)})"
            lines.append(lead)
    uncertainties = list(_get(summary, "uncertainties", []) or [])
    if uncertainties:
        lines.append("")
        lines.append("### Literature uncertainties")
        for item in uncertainties:
            lines.append(f"- {_clean_text(item)}")
    return lines


def _literature_sources(hits: list[RetrievedChunk], limit: int = 5) -> list[str]:
    lines = ["## Retrieved literature evidence"]
    if not hits:
        lines.append("> No literature chunks were retrieved.")
        return lines
    lines.append("| Rank | Source | Chunk | Score |")
    lines.append("|---:|---|---|---:|")
    for hit in hits[:limit]:
        rank = _get(hit, "rank", "n/a")
        source = _clean_text(_get(hit, "source", "n/a"))
        chunk_id = _get(hit, "chunk_id", "n/a")
        fused_score = _get(hit, "fused_score", None)
        score = _fmt_float(fused_score, 3) if fused_score is not None else "—"
        lines.append(f"| {rank} | {source} | {chunk_id} | {score} |")
    return lines


def _detail_block(title: str, body_lines: list[str]) -> list[str]:
    if not body_lines:
        return []
    lines = [f"<details><summary>{title}</summary>", ""]
    lines.extend(body_lines)
    lines.append("")
    lines.append("</details>")
    return lines


def render_markdown(
    *,
    request_id: str,
    request_payload: dict[str, Any],
    flat_predictions: dict[str, dict[str, Any]],
    confidence: dict[str, TargetConfidence],
    structured_report: StructuredLLMReport | None,
    literature_summary: LiteratureEvidenceSummary | None,
    literature_hits: list[RetrievedChunk],
    local_compact: dict[str, Any],
    global_context: dict[str, Any],
) -> str:
    target_names = list(flat_predictions.keys())
    discussion_map = _map_discussions(structured_report, target_names)

    lines = ["# Hybrid surrogate + XAI + literature report", "", f"Request ID: `{request_id}`", ""]
    lines.extend(_render_input_header(request_payload))
    lines.append("")
    lines.extend(_estimated_values_table(flat_predictions, confidence, global_context))
    lines.append("")

    lines.append("## Chemist-facing summary")
    paragraphs = _summary_paragraphs(structured_report)
    if paragraphs:
        for para in paragraphs:
            lines.append(para)
            lines.append("")
    else:
        lines.append("No chemist-facing narrative summary was available.")
        lines.append("")

    quick = _quick_takeaways(structured_report)
    if quick:
        lines.extend(quick)
        lines.append("")

    lines.extend(_confidence_snapshot(confidence))
    lines.append("")

    grouped_targets = defaultdict(list)
    for target_name, row in flat_predictions.items():
        grouped_targets[_kind_group(row.get("kind"))].append(target_name)

    lines.append("## Detailed interpretation by target")
    for group_name in ["Regression targets", "Multiclass targets", "Binary outcomes", "Other targets"]:
        names = grouped_targets.get(group_name, [])
        if not names:
            continue
        lines.append("")
        lines.append(f"### {group_name}")
        for target_name in names:
            row = flat_predictions[target_name]
            conf = confidence.get(target_name)
            item = discussion_map.get(target_name)
            local_view = local_compact.get(target_name, {}) if isinstance(local_compact, dict) else {}
            global_view = global_context.get(target_name, {}) if isinstance(global_context, dict) else {}

            headline = _derive_headline(target_name, row, conf, item)
            interp = _clean_text(_get(item, "scientific_interpretation")) if item is not None else ""
            if _looks_bad_llm_text(interp):
                interp = ""
            xai_takeaway = _clean_text(_get(item, "xai_takeaway")) if item is not None else ""
            confidence_reason = _clean_text(_get(item, "confidence_reason")) if item is not None else ""
            literature_alignment = _clean_text(_get(item, "literature_alignment")) if item is not None else ""
            caveat = _clean_text(_get(item, "caveat")) if item is not None else ""
            evidence_refs = _clean_evidence_refs(_get(item, "evidence", []) if item is not None else [])

            lines.append("")
            lines.append(f"#### {target_name}")
            lines.append(f"**Estimated output:** {_fmt_output(row)}  ")
            lines.append(f"**Confidence:** {_confidence_badge(conf)}")
            lines.append("")
            lines.append(f"**Headline:** {headline}")
            lines.append("")
            if interp:
                lines.append(interp)
                lines.append("")
            if xai_takeaway:
                lines.append(f"**What seems to drive it:** {xai_takeaway}")
                lines.append("")
            if confidence_reason:
                lines.append(f"**How much to trust it:** {confidence_reason}")
                lines.append("")
            if literature_alignment:
                lines.append(f"**Literature context:** {literature_alignment}")
                lines.append("")
            if caveat:
                lines.append(f"**Main caveat:** {caveat}")
                lines.append("")

            detail_lines: list[str] = []
            local_rows = _top_feature_rows(local_view)
            if local_rows:
                detail_lines.append("**Local XAI drivers**")
                detail_lines.extend(local_rows)
                detail_lines.append("")
            global_rows = _global_feature_rows(global_view)
            if global_rows:
                detail_lines.append("**Global XAI context**")
                detail_lines.extend(global_rows)
                side_line = _side_responsibility_line(global_view)
                if side_line:
                    detail_lines.append(f"- {side_line}")
                detail_lines.append("")
            if conf is not None:
                rationale = list(_get(conf, "rationale", []) or [])
                if rationale:
                    detail_lines.append("**Confidence drivers**")
                    for reason in rationale[:4]:
                        detail_lines.append(f"- {_clean_text(reason)}")
                    detail_lines.append("")
            if evidence_refs:
                detail_lines.append("**Evidence references**")
                for ref in evidence_refs:
                    detail_lines.append(f"- {ref}")
                detail_lines.append("")
            audit_rows = _audit_rows(global_view)
            ale_rows = _ale_rows(global_view)
            if audit_rows:
                detail_lines.append("**Audit checks**")
                detail_lines.extend(audit_rows)
                detail_lines.append("")
            if ale_rows:
                detail_lines.append("**ALE support**")
                detail_lines.extend(ale_rows)
                detail_lines.append("")
            top_nodes = list((local_view or {}).get("top_nodes", []))[:2]
            if top_nodes:
                detail_lines.append("**Top graph nodes**")
                for node in top_nodes:
                    detail_lines.append(f"- node {node.get('node_index')}: importance={_fmt_float(node.get('importance'), 3)}")
                detail_lines.append("")
            top_edges = list((local_view or {}).get("top_edges", []))[:2]
            if top_edges:
                detail_lines.append("**Top graph edges**")
                for edge in top_edges:
                    detail_lines.append(f"- edge ({edge.get('src')}→{edge.get('dst')}): importance={_fmt_float(edge.get('importance'), 3)}")
                detail_lines.append("")

            lines.extend(_detail_block(f"Technical evidence for {target_name}", detail_lines))

    lines.append("")
    lines.extend(_literature_summary_lines(literature_summary))
    lines.append("")
    lines.extend(_literature_sources(literature_hits))
    lines.append("")

    if structured_report is not None and _nonempty(structured_report.recommended_actions):
        lines.append("## Recommended next actions")
        for item in structured_report.recommended_actions:
            lines.append(f"- {_clean_text(item)}")
        lines.append("")

    if structured_report is not None and _nonempty(structured_report.limitations):
        lines.append("## Limitations")
        for item in structured_report.limitations:
            lines.append(f"- {_clean_text(item)}")
        lines.append("")

    neighbor = local_compact.get("neighbor_support", {}) if isinstance(local_compact, dict) else {}
    if neighbor:
        appendix_lines = []
        distance_summary = neighbor.get("distance_summary", {}) or {}
        nearest_examples = list(neighbor.get("nearest_examples", []))[:5]
        if distance_summary:
            appendix_lines.append("**Latent neighborhood summary**")
            appendix_lines.append(
                f"- nearest distance={_fmt_float(distance_summary.get('nearest_distance'), 3)}, "
                f"median distance={_fmt_float(distance_summary.get('median_distance'), 3)}, "
                f"q90 distance={_fmt_float(distance_summary.get('q90_distance'), 3)}"
            )
            appendix_lines.append("")
        if nearest_examples:
            appendix_lines.append("**Nearest support examples**")
            for item in nearest_examples:
                appendix_lines.append(
                    f"- rank {item.get('rank')}: A={item.get('pair_A_idx')}, B={item.get('pair_B_idx')}, distance={_fmt_float(item.get('distance'), 3)}"
                )
            appendix_lines.append("")
        lines.append("## Technical appendix")
        lines.extend(_detail_block("Neighborhood support diagnostics", appendix_lines))

    return "\n".join(lines).strip() + "\n"
