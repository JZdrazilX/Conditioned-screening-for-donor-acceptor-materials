from __future__ import annotations

import gc
import os
from typing import Any

import torch

from hybrid_pipeline.confidence import ConfidenceRuntime
from hybrid_pipeline.global_context import GlobalContextRuntime
from hybrid_pipeline.literature_retriever import LocalHybridRetriever, build_case_query
from hybrid_pipeline.llm_runtime import LLMRuntime
from hybrid_pipeline.prompting import build_literature_summary_messages, build_report_packet
from hybrid_pipeline.report_renderer import render_markdown
from hybrid_pipeline.schemas import (
    LiteratureEvidenceSummary,
    PairInput,
    PipelineResponse,
    StructuredLLMReport,
)
from hybrid_pipeline.settings import ProjectSettings
from hybrid_pipeline.surrogate_runtime import SurrogateRuntime
from hybrid_pipeline.utils import stable_request_id
from hybrid_pipeline.xai_runtime import LocalXAIRuntime

try:
    from tqdm.auto import tqdm
except Exception:  # pragma: no cover
    tqdm = None


class HybridReportPipeline:
    def __init__(self, settings: ProjectSettings):
        self.settings = settings
        self.surrogate = SurrogateRuntime(settings)
        self.xai = LocalXAIRuntime(self.surrogate, settings)
        self.global_context = GlobalContextRuntime(settings)
        self.retriever = LocalHybridRetriever(settings) if self._literature_enabled() else None
        self.llm = LLMRuntime(settings)
        self.confidence = ConfidenceRuntime(self.surrogate, settings)

    @staticmethod
    def _disable_literature() -> bool:
        return str(os.environ.get("HYBRID_DISABLE_LITERATURE", "")).strip().lower() in {"1", "true", "yes", "on"}

    def _literature_enabled(self) -> bool:
        return bool(self.settings.literature.enabled) and not self._disable_literature()

    @staticmethod
    def _disable_structured_report() -> bool:
        return str(os.environ.get("HYBRID_DISABLE_STRUCTURED_REPORT", "")).strip().lower() in {"1", "true", "yes", "on"}

    @staticmethod
    def _deep_cpuify(value: Any) -> Any:
        if torch.is_tensor(value):
            detached = value.detach()
            if detached.device.type != "cpu":
                detached = detached.cpu()
            if detached.ndim == 0:
                return detached.item()
            return detached.tolist()

        if hasattr(value, "model_dump"):
            try:
                return HybridReportPipeline._deep_cpuify(value.model_dump())
            except Exception:
                pass

        if isinstance(value, dict):
            return {key: HybridReportPipeline._deep_cpuify(item) for key, item in value.items()}
        if isinstance(value, list):
            return [HybridReportPipeline._deep_cpuify(item) for item in value]
        if isinstance(value, tuple):
            return tuple(HybridReportPipeline._deep_cpuify(item) for item in value)
        if isinstance(value, set):
            return {HybridReportPipeline._deep_cpuify(item) for item in value}
        return value

    @staticmethod
    def _free_gpu() -> None:
        gc.collect()
        if torch.cuda.is_available():
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass

    def _maybe_summarize_literature(self, query: str, hits: list[Any]) -> LiteratureEvidenceSummary | None:
        if not hits or not self._literature_enabled():
            return None
        messages = build_literature_summary_messages(settings=self.settings, query=query, hits=hits)
        try:
            return self.llm.summarize_literature(messages, hits)
        except Exception as exc:
            if tqdm is not None:
                tqdm.write(f"[WARN] literature summary failed: {exc}")
            return None

    def _maybe_generate_report(
        self,
        *,
        packet: dict[str, Any],
        literature_hits: list[Any],
    ) -> StructuredLLMReport | None:
        if self._disable_structured_report():
            return None
        try:
            return self.llm.generate_report_from_packet(packet=packet, literature_hits=literature_hits)
        except Exception as exc:
            if tqdm is not None:
                tqdm.write(f"[WARN] structured report generation failed: {exc}")
            self._free_gpu()
            return None

    def run(self, pair_input: PairInput) -> PipelineResponse:
        request_id = stable_request_id("pair")
        request_payload = pair_input.model_dump()

        stages = [
            "Build surrogate batch",
            "Run surrogate prediction",
            "Run local XAI",
            "Build global XAI context",
            "Retrieve literature",
            "Summarize literature with LLM",
            "Compute confidence",
            "Generate structured report with LLM",
            "Render markdown",
        ]
        bar = tqdm(total=len(stages), desc="Hybrid pipeline", unit="stage", dynamic_ncols=True) if tqdm is not None else None

        batch = None
        prediction_bundle = None
        flat_predictions = None
        local_bundle = None
        local_compact = None
        global_summary = None
        literature_hits: list[Any] = []
        literature_summary = None
        confidence = None
        structured_report = None
        markdown = ""

        try:
            batch = self.surrogate.build_batch(pair_input)
            if bar is not None:
                bar.update(1)
                bar.set_postfix_str("batch ready")

            prediction_bundle_raw = self.surrogate.predict(batch)
            flat_predictions_raw = self.surrogate.flatten_predictions(prediction_bundle_raw)
            prediction_bundle = self._deep_cpuify(prediction_bundle_raw)
            flat_predictions = self._deep_cpuify(flat_predictions_raw)
            del prediction_bundle_raw, flat_predictions_raw
            self._free_gpu()
            if bar is not None:
                bar.update(1)
                bar.set_postfix_str("predictions ready")

            local_bundle_raw = self.xai.run_all(batch)
            local_compact_raw = self.xai.compact_for_llm(local_bundle_raw)
            local_bundle = self._deep_cpuify(local_bundle_raw)
            local_compact = self._deep_cpuify(local_compact_raw)
            del local_bundle_raw, local_compact_raw, batch
            batch = None
            self._free_gpu()
            if bar is not None:
                bar.update(1)
                bar.set_postfix_str("local XAI ready")

            target_names = list(flat_predictions.keys())
            global_summary_raw = self.global_context.summarize(target_names, local_compact)
            global_summary = self._deep_cpuify(global_summary_raw)
            del global_summary_raw
            self._free_gpu()
            if bar is not None:
                bar.update(1)
                bar.set_postfix_str("global context ready")

            query = build_case_query(
                flat_predictions=flat_predictions,
                local_compact=local_compact,
                request_notes=request_payload.get("request_notes"),
            )
            if self._literature_enabled() and self.retriever is not None:
                literature_hits = self.retriever.retrieve(query)
            if bar is not None:
                bar.update(1)
                bar.set_postfix_str("literature retrieved")

            literature_summary = self._maybe_summarize_literature(query, literature_hits)
            self._free_gpu()
            if bar is not None:
                bar.update(1)
                bar.set_postfix_str("literature ready")

            confidence = self.confidence.assess(
                flat_predictions=flat_predictions,
                prediction_bundle=prediction_bundle,
                local_compact=local_compact,
                global_context=global_summary,
                literature_hits=literature_hits,
            )
            self._free_gpu()
            if bar is not None:
                bar.update(1)
                bar.set_postfix_str("confidence ready")

            packet = build_report_packet(
                settings=self.settings,
                request_payload=request_payload,
                flat_predictions=flat_predictions,
                confidence=confidence,
                local_compact=local_compact,
                global_context=global_summary,
                literature_summary=None if literature_summary is None else literature_summary.model_dump(),
                literature_hits=literature_hits,
            )

            structured_report = self._maybe_generate_report(
                packet=packet,
                literature_hits=literature_hits,
            )
            self._free_gpu()
            if bar is not None:
                bar.update(1)
                bar.set_postfix_str("structured report done")

            markdown = render_markdown(
                request_id=request_id,
                request_payload=request_payload,
                flat_predictions=flat_predictions,
                confidence=confidence,
                structured_report=structured_report,
                literature_summary=literature_summary,
                literature_hits=literature_hits,
                local_compact=local_compact,
                global_context=global_summary,
            )
            if bar is not None:
                bar.update(1)
                bar.set_postfix_str("markdown rendered")
        finally:
            batch = None
            self._free_gpu()
            if bar is not None:
                bar.close()

        return PipelineResponse(
            request_id=request_id,
            markdown=markdown,
            predictions={
                "raw": prediction_bundle,
                "flat": flat_predictions,
            },
            confidence=confidence,
            structured_report=structured_report,
            literature_summary=literature_summary,
            literature_hits=literature_hits,
            local_xai=local_bundle,
            global_context=global_summary,
        )
