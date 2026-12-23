from __future__ import annotations

from typing import Annotated, Any, Literal, Union

from pydantic import BaseModel, Field, TypeAdapter, field_validator, model_validator


class MonomerPayload(BaseModel):
    name: str | None = None
    molinfo_features: list[float]
    atom_x: list[list[float]]
    edge_index: list[list[int]]
    edge_attr: list[list[float]]

    @field_validator("edge_index")
    @classmethod
    def validate_edge_index(cls, value: list[list[int]]) -> list[list[int]]:
        if len(value) != 2:
            raise ValueError("edge_index must have shape [2, E].")
        if len(value[0]) != len(value[1]):
            raise ValueError("edge_index rows must have equal length.")
        return value

    @model_validator(mode="after")
    def validate_shapes(self) -> "MonomerPayload":
        n_edges = len(self.edge_index[0])
        if self.edge_attr and len(self.edge_attr) != n_edges:
            raise ValueError("edge_attr row count must match number of edges.")
        if not self.atom_x:
            raise ValueError("atom_x must contain at least one node.")
        return self


class PairByIndicesInput(BaseModel):
    mode: Literal["indices"]
    donor_idx: int
    acceptor_idx: int
    request_notes: str | None = None


class PairByPayloadInput(BaseModel):
    mode: Literal["payload"]
    donor: MonomerPayload
    acceptor: MonomerPayload
    request_notes: str | None = None


PairInput = Annotated[Union[PairByIndicesInput, PairByPayloadInput], Field(discriminator="mode")]
PairInputAdapter = TypeAdapter(PairInput)


class RetrievedChunk(BaseModel):
    chunk_id: str
    source: str
    text: str
    lexical_score: float | None = None
    dense_score: float | None = None
    fused_score: float | None = None
    rank: int | None = None


class EvidenceRef(BaseModel):
    source: str
    chunk_id: str | None = None
    note: str


class LiteratureClaim(BaseModel):
    claim: str
    relation_to_case: str
    support_strength: Literal["strong", "moderate", "weak"]
    evidence: list[EvidenceRef] = Field(default_factory=list)


class LiteratureEvidenceSummary(BaseModel):
    overview: str
    claims: list[LiteratureClaim] = Field(default_factory=list)
    uncertainties: list[str] = Field(default_factory=list)


class TargetConfidence(BaseModel):
    score: float
    band: Literal["high", "medium", "low"]
    rationale: list[str] = Field(default_factory=list)
    components: dict[str, float] = Field(default_factory=dict)


class PredictionNarrative(BaseModel):
    target: str
    headline: str
    scientific_interpretation: str
    xai_takeaway: str
    confidence_reason: str
    literature_alignment: str
    caveat: str
    evidence: list[EvidenceRef] = Field(default_factory=list)


class StructuredLLMReport(BaseModel):
    executive_summary: list[str] = Field(default_factory=list)
    global_interpretation: str
    per_target_discussion: list[PredictionNarrative] = Field(default_factory=list)
    multimodal_diagnostics: list[str] = Field(default_factory=list)
    recommended_actions: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)


class PipelineResponse(BaseModel):
    request_id: str
    markdown: str
    predictions: dict[str, Any]
    confidence: dict[str, TargetConfidence]
    structured_report: StructuredLLMReport | None = None
    literature_summary: LiteratureEvidenceSummary | None = None
    literature_hits: list[RetrievedChunk] = Field(default_factory=list)
    local_xai: dict[str, Any] = Field(default_factory=dict)
    global_context: dict[str, Any] = Field(default_factory=dict)
