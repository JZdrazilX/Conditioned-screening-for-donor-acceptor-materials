from __future__ import annotations

import os
from pathlib import Path
from typing import Any
import yaml
from pydantic import BaseModel, Field, ConfigDict



class BootstrapConfig(BaseModel):
    python_paths: list[Path] = Field(default_factory=list)


class SurrogateConfig(BaseModel):
    project_root: Path
    codes_dir: Path
    monomer_dir: Path
    output_path: Path
    ckpt_path: Path
    split: str = "monomer_disjoint"
    analysis_split: str = "holdout"
    seed: int = 123
    val_frac: float = 0.23
    test_frac: float = 0.02
    batch_size: int = 128
    num_workers: int = 4
    device: str = "cuda"
    mc_dropout_passes: int = 16


class XAIConfig(BaseModel):
    local_ig_steps: int = 64
    local_top_k_features: int = 6
    local_top_k_nodes: int = 8
    local_top_k_edges: int = 8
    neighbor_k: int = 5


class GlobalContextConfig(BaseModel):
    background_json_path: Path
    max_global_features_per_target: int = 6
    max_audit_rows_per_target: int = 4
    max_ale_rows_per_target: int = 4


class LiteratureConfig(BaseModel):
    enabled: bool = True
    corpus_jsonl: Path
    backend: str = "local_hybrid"
    cache_dir: Path | None = None
    dense_model_name: str = ""
    reranker_model_name: str = ""
    top_k_lexical: int = 10
    top_k_dense: int = 10
    top_k_final: int = 8
    use_dense: bool = True
    use_lexical: bool = True
    use_reranker: bool = False
    llm_summary_chunks: int = 5


class VLLMConfig(BaseModel):
    base_url: str = "http://127.0.0.1:8000/v1"
    api_key: str = "dummy"
    guided_decoding_backend: str = "xgrammar"


class HFConfig(BaseModel):
    model_config = ConfigDict(protected_namespaces=())
    model_path: Path | None = None
    base_model: Path | None = None
    device: str = "cuda"

class LLMConfig(BaseModel):
    model_config = ConfigDict(protected_namespaces=())
    backend: str
    model_name: str
    temperature: float = 0.10
    top_p: float = 0.90
    max_tokens: int = 128
    system_prompt_style: str = "reviewer"
    vllm: VLLMConfig
    hf: HFConfig


class ConfidenceThresholds(BaseModel):
    high: float = 0.75
    medium: float = 0.50


class ReportConfig(BaseModel):
    protocol_yaml: Path
    output_format: str = "markdown"
    include_raw_payload: bool = False
    confidence_thresholds: ConfidenceThresholds = Field(default_factory=ConfidenceThresholds)


class ProjectSettings(BaseModel):
    bootstrap: BootstrapConfig = Field(default_factory=BootstrapConfig)
    surrogate: SurrogateConfig
    xai: XAIConfig = Field(default_factory=XAIConfig)
    global_context: GlobalContextConfig
    literature: LiteratureConfig
    llm: LLMConfig = Field(default_factory=LLMConfig)
    report: ReportConfig
    config_source: Path | None = None

    @classmethod
    def from_yaml(cls, path: str | Path) -> "ProjectSettings":
        path = Path(os.path.expandvars(os.path.expanduser(str(path))))
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        obj = cls.model_validate(data)
        obj = obj.with_resolved_paths(path.parent)
        return obj.model_copy(update={"config_source": path.resolve()})

    def with_resolved_paths(self, base_dir: Path) -> "ProjectSettings":
        def _r(p: Path | str | None) -> Path | None:
            if p is None:
                return None
            p = Path(os.path.expandvars(os.path.expanduser(str(p))))
            return p if p.is_absolute() else (base_dir / p).resolve()

        return self.model_copy(
            update={
                "bootstrap": self.bootstrap.model_copy(
                    update={"python_paths": [_r(p) for p in self.bootstrap.python_paths]}
                ),
                "surrogate": self.surrogate.model_copy(
                    update={
                        "project_root": _r(self.surrogate.project_root),
                        "codes_dir": _r(self.surrogate.codes_dir),
                        "monomer_dir": _r(self.surrogate.monomer_dir),
                        "output_path": _r(self.surrogate.output_path),
                        "ckpt_path": _r(self.surrogate.ckpt_path),
                    }
                ),
                "global_context": self.global_context.model_copy(
                    update={"background_json_path": _r(self.global_context.background_json_path)}
                ),
                "literature": self.literature.model_copy(
                    update={
                        "corpus_jsonl": _r(self.literature.corpus_jsonl),
                        "cache_dir": _r(self.literature.cache_dir),
                    }
                ),
                "llm": self.llm.model_copy(
                    update={
                        "hf": self.llm.hf.model_copy(
                            update={
                                "model_path": _r(self.llm.hf.model_path),
                                "base_model": _r(self.llm.hf.base_model),
                            }
                        )
                    }
                ),
                "report": self.report.model_copy(update={"protocol_yaml": _r(self.report.protocol_yaml)}),
            }
        )

    def protocol_config(self) -> dict[str, Any]:
        return yaml.safe_load(self.report.protocol_yaml.read_text(encoding="utf-8"))
