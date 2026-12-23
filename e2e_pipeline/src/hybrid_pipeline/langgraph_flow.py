from __future__ import annotations

from typing import Any, TypedDict

from hybrid_pipeline.orchestrator import HybridReportPipeline
from hybrid_pipeline.schemas import PairInput, PipelineResponse


class PipelineState(TypedDict, total=False):
    request: PairInput
    response: PipelineResponse


def build_langgraph_app(pipeline: HybridReportPipeline):
    try:
        from langgraph.graph import END, START, StateGraph
    except Exception as exc:
        raise RuntimeError("LangGraph is not installed. Install the 'graph' extra.") from exc

    def run_pipeline(state: PipelineState) -> PipelineState:
        req = state["request"]
        resp = pipeline.run(req)
        return {"response": resp}

    graph = StateGraph(PipelineState)
    graph.add_node("run_pipeline", run_pipeline)
    graph.add_edge(START, "run_pipeline")
    graph.add_edge("run_pipeline", END)
    return graph.compile()
