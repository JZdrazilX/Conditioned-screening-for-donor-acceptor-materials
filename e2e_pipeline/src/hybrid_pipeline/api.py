from __future__ import annotations

import os
from typing import Annotated

from pydantic import Field, TypeAdapter

from hybrid_pipeline.orchestrator import HybridReportPipeline
from hybrid_pipeline.schemas import PairByIndicesInput, PairByPayloadInput, PipelineResponse
from hybrid_pipeline.settings import ProjectSettings

try:
    from fastapi import FastAPI, HTTPException
except Exception as exc:  # pragma: no cover - optional dependency
    raise RuntimeError("FastAPI is required to run the API. Install the 'serve' extra.") from exc


PairRequest = Annotated[PairByIndicesInput | PairByPayloadInput, Field(discriminator="mode")]
PairRequestAdapter = TypeAdapter(PairRequest)

app = FastAPI(title="Hybrid XAI + LLM pipeline", version="0.1.0")
_pipeline: HybridReportPipeline | None = None


@app.on_event("startup")
def startup() -> None:
    global _pipeline
    config_path = os.environ.get("HYBRID_PIPELINE_CONFIG")
    if not config_path:
        raise RuntimeError("Set HYBRID_PIPELINE_CONFIG before starting the API.")
    settings = ProjectSettings.from_yaml(config_path)
    _pipeline = HybridReportPipeline(settings)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/v1/report", response_model=PipelineResponse)
def generate_report(payload: dict) -> PipelineResponse:
    if _pipeline is None:
        raise HTTPException(status_code=503, detail="Pipeline not initialized.")
    try:
        request = PairRequestAdapter.validate_python(payload)
    except Exception as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return _pipeline.run(request)
