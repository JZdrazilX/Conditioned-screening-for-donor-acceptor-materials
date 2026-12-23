from __future__ import annotations

import gc
import json
import os
import re
from pathlib import Path
from typing import Any, Sequence, Type

import torch
from pydantic import BaseModel

from hybrid_pipeline.schemas import LiteratureEvidenceSummary, RetrievedChunk, StructuredLLMReport
from hybrid_pipeline.settings import ProjectSettings

try:
    from packaging.version import Version
except Exception:  # pragma: no cover
    Version = None

try:
    from tqdm.auto import tqdm
except Exception:  # pragma: no cover
    tqdm = None


class LLMRuntime:
    """Local-first runtime tuned for chemist-facing reporting."""

    BAD_TEXT_PATTERNS = (
        "2-4 sentences describing",
        "1-3 sentences connecting",
        "write only xml",
        "keep every section short",
        "keep every bullet short",
        "prediction summary {",
        "confidence {",
        "<target_report>",
        "<report_overview>",
        "placeholder",
    )

    PRIORITY_REGRESSION_TARGETS = [
        "S1_Excitation_Energy",
        "BS_Excitation_Energy",
        "EA",
        "IP",
        "S1_Oscillator_Strength",
        "BS_Oscillator_Strength",
        "S1_Dominant_Omega",
        "BS_Dominant_Omega",
    ]

    HUMAN_FEATURE_RULES = [
        ("homolumo", "frontier-orbital alignment and HOMO-LUMO gap behavior"),
        ("lumo", "electron-accepting orbital energy (LUMO)"),
        ("homo", "electron-donating orbital energy (HOMO)"),
        ("excitationenergy", "excitation energy"),
        ("oscillatorstrength", "transition intensity or oscillator strength"),
        ("dominantomega", "excited-state mixing character"),
        ("ea", "electron affinity"),
        ("ip", "ionization potential"),
        ("numrotbonds", "conformational flexibility"),
        ("numhdonors", "hydrogen-bond donor character"),
        ("numhacceptors", "hydrogen-bond acceptor character"),
        ("isplanar", "planarity"),
    ]

    def __init__(self, settings: ProjectSettings):
        self.settings = settings
        self.backend = str(settings.llm.backend)
        self._client = None
        self._hf_tokenizer = None
        self._hf_model = None

    def _pick_dtype(self, device: torch.device) -> torch.dtype:
        if device.type == "cuda":
            try:
                if torch.cuda.is_bf16_supported():
                    return torch.bfloat16
            except Exception:
                pass
            return torch.float16
        if device.type == "mps":
            return torch.float16
        return torch.float32

    def _pick_device(self) -> torch.device:
        requested = str(self.settings.llm.hf.device).lower()
        if requested == "cpu":
            return torch.device("cpu")
        if requested == "mps":
            if torch.backends.mps.is_available():
                return torch.device("mps")
            return torch.device("cpu")
        if requested == "cuda":
            if torch.cuda.is_available():
                return torch.device("cuda")
            return torch.device("cpu")
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")

    @staticmethod
    def _server_enabled(backend: str) -> bool:
        return backend == "vllm_openai"

    def _server_base_url(self) -> str:
        env_value = os.environ.get("HYBRID_OPENAI_BASE_URL")
        if env_value:
            return env_value.rstrip("/")
        return str(self.settings.llm.vllm.base_url).rstrip("/")

    def _server_api_key(self) -> str:
        env_value = os.environ.get("HYBRID_OPENAI_API_KEY")
        if env_value:
            return env_value
        return str(self.settings.llm.vllm.api_key or "dummy")

    def _ensure_openai_client(self) -> Any:
        if self._client is not None:
            return self._client
        try:
            from openai import OpenAI
        except Exception as exc:  # pragma: no cover
            raise RuntimeError("openai is required for the vllm_openai backend. Install the 'serve' extra.") from exc
        self._client = OpenAI(base_url=self._server_base_url(), api_key=self._server_api_key())
        return self._client

    @staticmethod
    def _transformers_supports_dtype_kwarg(transformers_module: Any) -> bool:
        if Version is None:
            return False
        try:
            return Version(str(transformers_module.__version__)) >= Version("4.56.0")
        except Exception:
            return False

    def _ensure_hf_model(self) -> tuple[Any, Any]:
        if self._hf_model is not None and self._hf_tokenizer is not None:
            return self._hf_model, self._hf_tokenizer

        try:
            from peft import PeftModel
            import transformers
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except Exception as exc:  # pragma: no cover
            raise RuntimeError("transformers + peft are required for the hf backend.") from exc

        model_path = self.settings.llm.hf.model_path
        base_model = self.settings.llm.hf.base_model
        if model_path is None:
            raise ValueError("llm.hf.model_path must be configured for the hf backend.")

        model_path = Path(model_path)
        adapter_cfg = model_path / "adapter_config.json"
        device = self._pick_device()
        dtype = self._pick_dtype(device)

        common_kwargs: dict[str, Any] = {"trust_remote_code": False, "low_cpu_mem_usage": True}
        if self._transformers_supports_dtype_kwarg(transformers):
            common_kwargs["dtype"] = dtype
        else:
            common_kwargs["torch_dtype"] = dtype

        if adapter_cfg.exists():
            if base_model is None:
                raise ValueError("llm.hf.base_model is required when llm.hf.model_path points to a LoRA adapter.")
            tokenizer = AutoTokenizer.from_pretrained(base_model, use_fast=True)
            try:
                base = AutoModelForCausalLM.from_pretrained(base_model, attn_implementation="sdpa", **common_kwargs)
            except Exception:
                base = AutoModelForCausalLM.from_pretrained(base_model, **common_kwargs)
            model = PeftModel.from_pretrained(base, model_path)
        else:
            tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=True)
            try:
                model = AutoModelForCausalLM.from_pretrained(model_path, attn_implementation="sdpa", **common_kwargs)
            except Exception:
                model = AutoModelForCausalLM.from_pretrained(model_path, **common_kwargs)

        if tokenizer.pad_token is None and tokenizer.eos_token is not None:
            tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "left"

        model.to(device)
        model.eval()
        self._hf_model = model
        self._hf_tokenizer = tokenizer
        return model, tokenizer

    @staticmethod
    def _free_gpu() -> None:
        gc.collect()
        if torch.cuda.is_available():
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass

    @staticmethod
    def _normalize_messages(messages: Sequence[dict[str, str]]) -> list[dict[str, str]]:
        out: list[dict[str, str]] = []
        for message in messages:
            role = str(message.get("role", "user"))
            content = message.get("content", "")
            if not isinstance(content, str):
                content = json.dumps(content, ensure_ascii=False)
            out.append({"role": role, "content": content})
        return out

    def _render_prompt(self, messages: Sequence[dict[str, str]], tokenizer: Any | None = None) -> str:
        if tokenizer is not None and hasattr(tokenizer, "apply_chat_template"):
            try:
                rendered = tokenizer.apply_chat_template(list(messages), tokenize=False, add_generation_prompt=True)
                if isinstance(rendered, str) and rendered.strip():
                    return rendered
            except Exception:
                pass
        parts = []
        for message in messages:
            parts.append(f"[{message['role'].upper()}]\n{message['content']}")
        parts.append("[ASSISTANT]\n")
        return "\n\n".join(parts)

    @staticmethod
    def _context_limit(model: Any, tokenizer: Any) -> int | None:
        candidates = [
            getattr(model.config, "max_position_embeddings", None),
            getattr(model.config, "max_sequence_length", None),
            getattr(model.config, "seq_length", None),
            getattr(tokenizer, "model_max_length", None),
        ]
        valid: list[int] = []
        for value in candidates:
            if isinstance(value, int) and 0 < value < 10000000:
                valid.append(value)
        return min(valid) if valid else None

    def _log_prompt_stats(self, *, prompt: str, tokenizer: Any, model: Any, desc: str) -> tuple[dict[str, Any], int]:
        enc = tokenizer(prompt, return_tensors="pt")
        device = next(model.parameters()).device
        enc = {key: value.to(device) for key, value in enc.items()}
        prompt_tokens = int(enc["input_ids"].shape[1])
        if tqdm is not None:
            tqdm.write(f"{desc}: prompt tokens={prompt_tokens}")
        context_limit = self._context_limit(model, tokenizer)
        if context_limit is not None and prompt_tokens >= context_limit:
            raise RuntimeError(f"{desc} prompt too long: {prompt_tokens} >= {context_limit}")
        return enc, prompt_tokens

    def _hf_generation_kwargs(self, *, max_new_tokens: int, prompt_tokens: int) -> dict[str, Any]:
        return {
            "max_new_tokens": int(max_new_tokens),
            "do_sample": False,
            "use_cache": prompt_tokens < 4096,
            "repetition_penalty": 1.02,
        }

    def _generate_text_hf(self, messages: Sequence[dict[str, str]], *, desc: str, max_new_tokens: int) -> str:
        if self._server_enabled(self.backend):
            raise RuntimeError("Use _generate_text for server-backed generation.")

        model, tokenizer = self._ensure_hf_model()
        normalized = self._normalize_messages(messages)
        prompt = self._render_prompt(normalized, tokenizer)
        enc, prompt_tokens = self._log_prompt_stats(prompt=prompt, tokenizer=tokenizer, model=model, desc=desc)

        kwargs = self._hf_generation_kwargs(max_new_tokens=max_new_tokens, prompt_tokens=prompt_tokens)
        kwargs["pad_token_id"] = tokenizer.pad_token_id
        if tokenizer.eos_token_id is not None:
            kwargs["eos_token_id"] = tokenizer.eos_token_id

        with torch.inference_mode():
            output_ids = model.generate(**enc, **kwargs)

        text = tokenizer.decode(output_ids[0][enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        self._free_gpu()
        return text

    def _generate_text_server(self, messages: Sequence[dict[str, str]], *, desc: str, max_new_tokens: int) -> str:
        client = self._ensure_openai_client()
        normalized = self._normalize_messages(messages)
        if tqdm is not None:
            tqdm.write(f"{desc}: requesting vLLM/OpenAI-compatible completion")
        response = client.chat.completions.create(
            model=str(self.settings.llm.model_name),
            messages=normalized,
            temperature=float(self.settings.llm.temperature),
            top_p=float(self.settings.llm.top_p),
            max_tokens=int(max_new_tokens),
        )
        message = response.choices[0].message
        content = getattr(message, "content", None)
        if isinstance(content, str):
            return content.strip()
        if isinstance(content, list):
            parts = []
            for item in content:
                if isinstance(item, dict):
                    parts.append(str(item.get("text") or item.get("content") or ""))
                else:
                    parts.append(str(item))
            return "".join(parts).strip()
        return str(content or "").strip()

    def _generate_text(self, messages: Sequence[dict[str, str]], *, desc: str, max_new_tokens: int) -> str:
        if self._server_enabled(self.backend):
            return self._generate_text_server(messages, desc=desc, max_new_tokens=max_new_tokens)
        return self._generate_text_hf(messages, desc=desc, max_new_tokens=max_new_tokens)

    @staticmethod
    def _extract_tag(text: str, tag: str) -> str:
        pattern = re.compile(rf"<{tag}>\s*(.*?)\s*</{tag}>", re.IGNORECASE | re.DOTALL)
        match = pattern.search(text)
        return match.group(1).strip() if match else ""

    @staticmethod
    def _extract_items_from_block(text: str, tag: str) -> list[str]:
        block = LLMRuntime._extract_tag(text, tag)
        if not block:
            return []
        items = re.findall(r"<item>\s*(.*?)\s*</item>", block, flags=re.IGNORECASE | re.DOTALL)
        if items:
            return [re.sub(r"\s+", " ", item).strip() for item in items if item.strip()]
        return []

    @staticmethod
    def _split_sentences(text: str, max_items: int = 4) -> list[str]:
        cleaned = re.sub(r"\s+", " ", text or "").strip()
        if not cleaned:
            return []
        pieces = re.split(r"(?<=[.!?])\s+", cleaned)
        return [piece.strip() for piece in pieces[:max_items] if piece.strip()]

    @staticmethod
    def _clean_text(text: Any) -> str:
        return re.sub(r"\s+", " ", "" if text is None else str(text)).strip()

    @staticmethod
    def _normalize_id(text: str) -> str:
        return re.sub(r"[^a-z0-9]+", "", text.lower())

    def _looks_like_bad_text(self, text: str, *, target_name: str | None = None) -> bool:
        low = self._clean_text(text).lower()
        if not low:
            return True
        if any(pattern in low for pattern in self.BAD_TEXT_PATTERNS):
            return True
        if target_name is not None and self._normalize_id(low) == self._normalize_id(target_name):
            return True
        words = re.findall(r"[a-zA-Z][a-zA-Z0-9_+\-]*", low)
        if len(words) <= 2:
            return True
        return False

    def _sanitize_generated_section(self, text: str, *, fallback: str, target_name: str | None = None) -> str:
        text = self._clean_text(text)
        if self._looks_like_bad_text(text, target_name=target_name):
            return fallback
        return text

    @staticmethod
    def _fmt_num(value: Any, digits: int = 3) -> str:
        try:
            return f"{float(value):.{digits}f}"
        except Exception:
            return "n/a"

    def _prediction_phrase(self, row: dict[str, Any]) -> str:
        kind = str(row.get("kind", "output"))
        if kind == "regression":
            return self._fmt_num(row.get("value"), 3)
        if kind == "multiclass":
            return f"class {row.get('predicted_class')} (p={self._fmt_num(row.get('confidence'), 3)})"
        if kind == "binary":
            return f"label {row.get('predicted_label')} (p={self._fmt_num(row.get('probability'), 3)})"
        return row.get("display_value") or "n/a"

    def _humanize_feature(self, raw_name: str) -> str:
        text = str(raw_name or "")
        normalized = re.sub(r"[^a-z0-9]+", "", text.lower())
        for key, label in self.HUMAN_FEATURE_RULES:
            if key in normalized:
                return label
        return text.replace("_", " ")

    def _top_local_features(self, packet: dict[str, Any], target_name: str, limit: int = 3) -> list[str]:
        rows = list(((packet.get("local_xai") or {}).get(target_name, {}) or {}).get("top_features", []))[:limit]
        return [f"{feat.get('side')}::{feat.get('base_feature')}" for feat in rows if feat.get("base_feature")]

    def _top_global_features(self, packet: dict[str, Any], target_name: str, limit: int = 3) -> list[str]:
        rows = list(((packet.get("global_xai") or {}).get(target_name, {}) or {}).get("top_global_features", []))[:limit]
        return [f"{feat.get('side')}::{feat.get('base_feature')}" for feat in rows if feat.get("base_feature")]

    def _top_conf_rationale(self, packet: dict[str, Any], target_name: str, limit: int = 2) -> list[str]:
        return list(((packet.get("confidence") or {}).get(target_name, {}) or {}).get("rationale", []))[:limit]

    def _literature_line_for_target(self, packet: dict[str, Any]) -> str:
        if packet.get("literature_summary"):
            return "Retrieved literature was available, but it is treated as supporting context rather than as proof."
        hits = packet.get("literature_hits", []) or []
        if hits:
            return "Literature hits were retrieved, but no validated chemistry-focused literature synthesis was available."
        return "No literature support was available for this target-specific interpretation."

    def _dominant_side(self, packet: dict[str, Any], target_name: str) -> str | None:
        side_resp = (((packet.get("global_xai") or {}).get(target_name, {}) or {}).get("side_responsibility", {}) or {})
        if "A" in side_resp and "B" in side_resp:
            return "A" if float(side_resp["A"]) >= float(side_resp["B"]) else "B"
        return None

    def _deterministic_target_sections(self, packet: dict[str, Any], target_name: str) -> dict[str, Any]:
        pred_row = (packet.get("predictions") or {}).get(target_name, {}) or {}
        conf_row = (packet.get("confidence") or {}).get(target_name, {}) or {}
        band = str(conf_row.get("band", "unknown")).lower()
        score = float(conf_row.get("score", 0.0) or 0.0)
        local_feats = self._top_local_features(packet, target_name)
        global_feats = self._top_global_features(packet, target_name)
        conf_rationale = self._top_conf_rationale(packet, target_name)
        dominant_side = self._dominant_side(packet, target_name)

        kind = str(pred_row.get("kind", "output"))
        if kind == "regression":
            lead = f"For {target_name}, the model estimates {self._prediction_phrase(pred_row)}."
        elif kind == "multiclass":
            lead = f"For {target_name}, the model assigns {self._prediction_phrase(pred_row)}."
        else:
            lead = f"For {target_name}, the model predicts {self._prediction_phrase(pred_row)}."

        local_human = [self._humanize_feature(name.split("::", 1)[-1]) for name in local_feats]
        global_human = [self._humanize_feature(name.split("::", 1)[-1]) for name in global_feats]

        support = (
            f"The strongest local drivers point to {', '.join(local_human[:3])}."
            if local_human else
            "Local feature-level support is limited for this target."
        )
        context = (
            f"Across the broader case, the same target is repeatedly associated with {', '.join(global_human[:3])}."
            if global_human else
            "Global cross-target support is limited for this target."
        )
        confidence_sentence = f"Confidence is {band} (score {self._fmt_num(score, 3)})."
        summary_text = " ".join([lead, confidence_sentence, support, context]).strip()

        if dominant_side and global_human:
            rationale = f"Taken together, the local and global patterns suggest stronger responsibility from side {dominant_side}, especially through {', '.join(global_human[:2])}."
        elif local_human and global_human:
            rationale = f"Local and global explanations are directionally consistent, particularly around {', '.join((local_human + global_human)[:2])}."
        elif local_human:
            rationale = f"The explanation relies mainly on local chemical descriptors such as {', '.join(local_human[:2])}."
        else:
            rationale = "The interpretation relies mainly on the model output and its confidence pattern because detailed XAI support is limited."

        if conf_rationale:
            confidence_text = "Confidence is moderated mainly by " + " and ".join([item.rstrip(".") for item in conf_rationale[:2]]) + "."
        else:
            confidence_text = f"The confidence assignment is {band}, with score {self._fmt_num(score, 3)}."

        literature_alignment = self._literature_line_for_target(packet)
        caveat = "This interpretation is descriptive and should be used as a case-specific decision aid rather than as mechanistic proof."
        if band == "low":
            caveat = "Confidence is low, so this target should be prioritized for manual review or higher-fidelity validation."
        elif not packet.get("literature_summary"):
            caveat = "No validated literature synthesis was available, so the interpretation is grounded mainly in model, XAI, and confidence evidence."

        evidence_items = [
            f"Prediction: {self._prediction_phrase(pred_row)}.",
            f"Local XAI: {', '.join(local_feats[:3]) if local_feats else 'no compact local features available'}.",
            f"Global XAI: {', '.join(global_feats[:3]) if global_feats else 'no compact global features available'}.",
        ]
        return {
            "headline": f"{target_name}: {self._prediction_phrase(pred_row)} with {band} confidence.",
            "summary_text": summary_text,
            "rationale_text": rationale,
            "confidence_text": confidence_text,
            "literature_alignment": literature_alignment,
            "caveat": caveat,
            "evidence_items": evidence_items,
        }

    def _case_summary_packet(self, packet: dict[str, Any]) -> dict[str, Any]:
        preds = packet.get("predictions") or {}
        conf = packet.get("confidence") or {}
        regression_bits = []
        for name in self.PRIORITY_REGRESSION_TARGETS:
            if name in preds:
                regression_bits.append({"target": name, "value": preds[name].get("value"), "display": preds[name].get("display_value")})

        categorical_bits = []
        for name, row in preds.items():
            kind = row.get("kind")
            if kind == "multiclass":
                categorical_bits.append({"target": name, "predicted_class": row.get("predicted_class"), "confidence": row.get("confidence")})
            elif kind == "binary":
                categorical_bits.append({"target": name, "predicted_label": row.get("predicted_label"), "probability": row.get("probability")})

        band_counts = {"high": 0, "medium": 0, "low": 0}
        feature_counter: dict[str, int] = {}
        local_feature_counter: dict[str, int] = {}
        side_counts = {"A": 0, "B": 0}
        for row in conf.values():
            band = str((row or {}).get("band", "")).lower()
            if band in band_counts:
                band_counts[band] += 1
        for target_name in preds.keys():
            global_ctx = ((packet.get("global_xai") or {}).get(target_name, {}) or {})
            for feat in list(global_ctx.get("top_global_features", []))[:3]:
                label = f"{feat.get('side')}::{feat.get('base_feature')}"
                feature_counter[label] = feature_counter.get(label, 0) + 1
            local_ctx = ((packet.get("local_xai") or {}).get(target_name, {}) or {})
            for feat in list(local_ctx.get("top_features", []))[:2]:
                label = f"{feat.get('side')}::{feat.get('base_feature')}"
                local_feature_counter[label] = local_feature_counter.get(label, 0) + 1
            dominant = self._dominant_side(packet, target_name)
            if dominant in side_counts:
                side_counts[dominant] += 1

        return {
            "regression_targets": regression_bits,
            "categorical_targets": categorical_bits,
            "band_counts": band_counts,
            "top_global_features": sorted(feature_counter.items(), key=lambda kv: (-kv[1], kv[0]))[:6],
            "top_local_features": sorted(local_feature_counter.items(), key=lambda kv: (-kv[1], kv[0]))[:6],
            "side_counts": side_counts,
            "literature_available": bool(packet.get("literature_hits")),
            "validated_literature_summary": bool(packet.get("literature_summary")),
        }

    def _regression_value(self, packet: dict[str, Any], name: str) -> float | None:
        row = (packet.get("predictions") or {}).get(name)
        if not row:
            return None
        try:
            return float(row.get("value"))
        except Exception:
            return None

    def _deterministic_case_paragraphs(self, packet: dict[str, Any]) -> list[str]:
        summary = self._case_summary_packet(packet)

        reg_items = summary["regression_targets"][:8]
        reg_text = ", ".join(
            f"{item['target']} {item.get('display') or self._fmt_num(item.get('value'), 3)}"
            for item in reg_items if item.get("value") is not None or item.get("display")
        )
        cat_parts = []
        for item in summary["categorical_targets"][:5]:
            if "predicted_class" in item:
                cat_parts.append(f"{item['target']} class {item['predicted_class']} (p={self._fmt_num(item.get('confidence'), 3)})")
            else:
                cat_parts.append(f"{item['target']} label {item['predicted_label']} (p={self._fmt_num(item.get('probability'), 3)})")

        p1 = "For this donor-acceptor pair, the model predicts a coherent set of optical and electronic outputs."
        if reg_text:
            p1 += " The main estimated values are " + reg_text + "."
        if cat_parts:
            p1 += " The main categorical outcomes are " + "; ".join(cat_parts) + "."
        p1 += " Taken together, this reads less like a random collection of targets and more like a connected excited-state and redox profile for the pair."

        s1e = self._regression_value(packet, "S1_Excitation_Energy")
        bse = self._regression_value(packet, "BS_Excitation_Energy")
        s1f = self._regression_value(packet, "S1_Oscillator_Strength")
        bsf = self._regression_value(packet, "BS_Oscillator_Strength")
        s1o = self._regression_value(packet, "S1_Dominant_Omega")
        bso = self._regression_value(packet, "BS_Dominant_Omega")
        excited_clauses = []
        if s1e is not None and bse is not None:
            delta = bse - s1e
            if abs(delta) < 0.25:
                excited_clauses.append(f"S1 and BS excitation energies are relatively close ({self._fmt_num(s1e, 3)} vs {self._fmt_num(bse, 3)}), suggesting limited energetic separation between the two modeled excited-state regimes")
            elif delta > 0:
                excited_clauses.append(f"the BS excitation energy sits above the S1 excitation energy ({self._fmt_num(bse, 3)} vs {self._fmt_num(s1e, 3)}), indicating a somewhat harder-to-reach BS state")
            else:
                excited_clauses.append(f"the BS excitation energy sits below the S1 excitation energy ({self._fmt_num(bse, 3)} vs {self._fmt_num(s1e, 3)}), indicating a relatively accessible BS state")
        if s1f is not None and bsf is not None:
            if max(s1f, bsf) < 0.1:
                excited_clauses.append("both modeled oscillator strengths are low, so the brightest transitions are not especially intense")
            else:
                excited_clauses.append(f"the oscillator strengths remain modest but non-negligible ({self._fmt_num(s1f, 3)} and {self._fmt_num(bsf, 3)}), which suggests weak-to-moderate transition intensity")
        if s1o is not None and bso is not None:
            excited_clauses.append(f"the dominant omega metrics ({self._fmt_num(s1o, 3)} and {self._fmt_num(bso, 3)}) place the excited-state character in an intermediate rather than extreme regime")
        p2 = "From a chemist's perspective, the excited-state picture is fairly consistent."
        if excited_clauses:
            p2 += " Specifically, " + "; ".join(excited_clauses) + "."
        p2 += " The character classifiers should therefore be read as qualitative state labels that complement the scalar outputs rather than replace them."

        ea = self._regression_value(packet, "EA")
        ip = self._regression_value(packet, "IP")
        p3 = "The explanation pattern is dominated by a compact family of chemically interpretable descriptors."
        human_global = [self._humanize_feature(name.split('::', 1)[-1]) for name, _ in summary["top_global_features"][:5]]
        human_local = [self._humanize_feature(name.split('::', 1)[-1]) for name, _ in summary["top_local_features"][:5]]
        if human_global:
            p3 += " Across targets, the model repeatedly returns to " + ", ".join(human_global[:4]) + " as global drivers."
        if human_local:
            p3 += " At the local level, the current case is most strongly influenced by " + ", ".join(human_local[:4]) + "."
        if ea is not None and ip is not None:
            p3 += f" The predicted EA ({self._fmt_num(ea, 3)}) and IP ({self._fmt_num(ip, 3)}) reinforce that frontier-orbital placement and redox balance are central to how the model is interpreting this pair."

        side_a = summary["side_counts"]["A"]
        side_b = summary["side_counts"]["B"]
        if side_b > side_a:
            side_text = "Across the target set, side B carries more of the explanatory weight than side A."
        elif side_a > side_b:
            side_text = "Across the target set, side A carries more of the explanatory weight than side B."
        else:
            side_text = "Across the target set, explanatory responsibility is fairly balanced between the two sides."
        band_counts = summary["band_counts"]
        if not summary["validated_literature_summary"]:
            lit_text = (
                "Literature retrieval was incomplete or could not be validated into a chemistry-focused synthesis, "
                "so the report should be read mainly as a model-plus-XAI interpretation rather than as a literature-backed mechanistic claim."
            )
        else:
            lit_text = "A validated literature summary was available, but it is still treated as supportive context rather than as proof."
        p4 = (
            f"{side_text} Confidence is mixed: {band_counts['high']} target(s) are high confidence, "
            f"{band_counts['medium']} are medium confidence, and {band_counts['low']} are low confidence. "
            f"{lit_text} For a chemist, the safest use case is prioritization: the report is most useful for screening pairs, "
            "framing hypotheses, and identifying which properties deserve higher-level calculation or experiment."
        )

        return [p1, p2, p3, p4]

    def _build_overview_messages(self, packet: dict[str, Any]) -> list[dict[str, str]]:
        summary_packet = self._case_summary_packet(packet)
        system = (
            "You are writing a chemist-facing scientific briefing. "
            "Use active voice, concrete language, and readable prose. "
            "Do not mention prompts, XML, JSON, schemas, or internal model mechanics."
        )
        user = (
            "<case_summary_packet>\n"
            + json.dumps(summary_packet, ensure_ascii=False, indent=2)
            + "\n</case_summary_packet>\n\n"
            + "<instructions>\n"
            + "Return only XML with this structure:\n"
            + "<chemist_summary>\n"
            + "  <paragraph>One paragraph reporting the main estimated values and categorical outcomes.</paragraph>\n"
            + "  <paragraph>One paragraph describing the excited-state and electronic picture in chemist language.</paragraph>\n"
            + "  <paragraph>One paragraph translating the recurring XAI drivers into chemistry language.</paragraph>\n"
            + "  <paragraph>One paragraph explaining confidence, limitations, and how to use the report.</paragraph>\n"
            + "</chemist_summary>\n"
            + "Each paragraph should contain 3-5 sentences and should read like a short scientific note for chemists.\n"
            + "</instructions>"
        )
        return [{"role": "system", "content": system}, {"role": "user", "content": user}]

    @staticmethod
    def _resolve_schema(schema: dict[str, Any], defs: dict[str, Any]) -> dict[str, Any]:
        if "$ref" in schema:
            ref = str(schema["$ref"])
            if ref.startswith("#/$defs/"):
                return LLMRuntime._resolve_schema(defs.get(ref.split("/")[-1], {}), defs)
        if "anyOf" in schema:
            for candidate in schema["anyOf"]:
                resolved = LLMRuntime._resolve_schema(candidate, defs)
                if resolved.get("type") != "null":
                    return resolved
            return LLMRuntime._resolve_schema(schema["anyOf"][0], defs)
        if "oneOf" in schema:
            for candidate in schema["oneOf"]:
                resolved = LLMRuntime._resolve_schema(candidate, defs)
                if resolved.get("type") != "null":
                    return resolved
            return LLMRuntime._resolve_schema(schema["oneOf"][0], defs)
        if "allOf" in schema:
            merged: dict[str, Any] = {}
            for candidate in schema["allOf"]:
                resolved = LLMRuntime._resolve_schema(candidate, defs)
                for key, value in resolved.items():
                    if key == "properties":
                        merged.setdefault("properties", {}).update(value)
                    elif key == "required":
                        merged.setdefault("required", [])
                        merged["required"].extend(value)
                    else:
                        merged[key] = value
            return merged
        return schema

    @classmethod
    def _default_from_schema(cls, schema: dict[str, Any], defs: dict[str, Any], *, force_fill: bool = False) -> Any:
        schema = cls._resolve_schema(schema, defs)
        schema_type = schema.get("type")
        if schema_type == "object" or "properties" in schema:
            out: dict[str, Any] = {}
            props = schema.get("properties", {})
            required = set(schema.get("required", []))
            for key, prop_schema in props.items():
                if force_fill or key in required:
                    value = cls._default_from_schema(prop_schema, defs)
                    if value is not None:
                        out[key] = value
            return out
        if schema_type == "array":
            return []
        if schema_type == "string":
            return ""
        if schema_type == "integer":
            return 0
        if schema_type == "number":
            return 0.0
        if schema_type == "boolean":
            return False
        return None

    @classmethod
    def _coerce_value(cls, value: Any, schema: dict[str, Any], defs: dict[str, Any]) -> Any:
        schema = cls._resolve_schema(schema, defs)
        schema_type = schema.get("type")
        if value is None:
            return cls._default_from_schema(schema, defs)
        if schema_type == "array":
            item_schema = cls._resolve_schema(schema.get("items", {}), defs)
            if isinstance(value, str):
                value = cls._split_sentences(value)
            if not isinstance(value, list):
                value = [value]
            return [cls._coerce_value(item, item_schema, defs) for item in value]
        if schema_type == "object" or "properties" in schema:
            if not isinstance(value, dict):
                value = {"value": value}
            base = cls._default_from_schema(schema, defs) or {}
            props = schema.get("properties", {})
            for key, prop_schema in props.items():
                if key in value:
                    base[key] = cls._coerce_value(value[key], prop_schema, defs)
            return base
        if schema_type == "string":
            if isinstance(value, list):
                return "; ".join(str(item) for item in value if item is not None)
            if isinstance(value, dict):
                return json.dumps(value, ensure_ascii=False)
            return str(value)
        if schema_type == "integer":
            try:
                return int(value)
            except Exception:
                return 0
        if schema_type == "number":
            try:
                return float(value)
            except Exception:
                return 0.0
        if schema_type == "boolean":
            return bool(value)
        return value

    @staticmethod
    def _support_strength_from_text(text: str) -> str:
        low = text.lower()
        if any(tok in low for tok in ["strong", "clear", "consistent", "well supported"]):
            return "strong"
        if any(tok in low for tok in ["moderate", "partial", "some support", "suggest"]):
            return "moderate"
        return "weak"

    def _make_literature_payload(self, model_cls: Type[BaseModel], claims: list[str], uncertainties: list[str], hits: Sequence[RetrievedChunk]) -> BaseModel:
        schema = model_cls.model_json_schema()
        defs = schema.get("$defs", {})
        payload = self._default_from_schema(schema, defs) or {}
        compact_hits = []
        for hit in list(hits)[:2]:
            row = hit.model_dump() if hasattr(hit, "model_dump") else dict(hit)
            compact_hits.append({"source": row.get("source"), "chunk_id": row.get("chunk_id"), "note": "retrieved supporting chunk"})

        props = self._resolve_schema(schema, defs).get("properties", {})
        for key, prop_schema in props.items():
            low = key.lower()
            if low == "overview":
                overview = " ".join(claims[:2]) if claims else "Retrieved literature provides only limited contextual support."
                payload[key] = self._coerce_value(overview, prop_schema, defs)
            elif "uncertaint" in low:
                payload[key] = self._coerce_value(uncertainties or ["Retrieved literature support is limited and indirect for this case."], prop_schema, defs)
            elif "claim" in low:
                resolved = self._resolve_schema(prop_schema, defs)
                if resolved.get("type") == "array":
                    item_schema = self._resolve_schema(resolved.get("items", {}), defs)
                    rows = []
                    for claim_text in claims[:3]:
                        item = self._default_from_schema(item_schema, defs) or {}
                        for item_key, item_prop in item_schema.get("properties", {}).items():
                            item_low = item_key.lower()
                            if item_low == "claim" or "claim" in item_low or "summary" in item_low or "text" in item_low:
                                item[item_key] = self._coerce_value(claim_text, item_prop, defs)
                            elif "support_strength" in item_low:
                                item[item_key] = self._coerce_value(self._support_strength_from_text(claim_text), item_prop, defs)
                            elif "relation_to_case" in item_low:
                                item[item_key] = self._coerce_value("contextual", item_prop, defs)
                            elif "evidence" in item_low:
                                item[item_key] = self._coerce_value(compact_hits, item_prop, defs)
                        rows.append(item)
                    payload[key] = rows
        return model_cls.model_validate(payload)

    def summarize_literature(self, messages: Sequence[dict[str, str]], hits: Sequence[RetrievedChunk]) -> LiteratureEvidenceSummary:
        text = self._generate_text(messages, desc="LLM literature summary", max_new_tokens=min(int(self.settings.llm.max_tokens), 160))
        claims = [self._clean_text(item) for item in self._extract_items_from_block(text, "claims") if not self._looks_like_bad_text(item)]
        uncertainties = [self._clean_text(item) for item in self._extract_items_from_block(text, "uncertainties") if not self._looks_like_bad_text(item)]
        if not claims:
            claims = [item for item in self._split_sentences(text, max_items=3) if not self._looks_like_bad_text(item)]
        return self._make_literature_payload(LiteratureEvidenceSummary, claims, uncertainties, hits)

    def _make_target_item(self, *, item_schema: dict[str, Any], defs: dict[str, Any], target_name: str, headline: str, summary_text: str, rationale_text: str, confidence_text: str, literature_alignment: str, caveat: str, evidence_items: list[str]) -> Any:
        item_schema = self._resolve_schema(item_schema, defs)
        item = self._default_from_schema(item_schema, defs) or {}
        props = item_schema.get("properties", {})
        for key, prop_schema in props.items():
            low = key.lower()
            if low == "target" or ("target" in low and ("name" in low or "id" in low)):
                item[key] = self._coerce_value(target_name, prop_schema, defs)
            elif low == "headline":
                item[key] = self._coerce_value(headline, prop_schema, defs)
            elif "scientific_interpretation" in low or ("interpret" in low and "global" not in low):
                item[key] = self._coerce_value(summary_text, prop_schema, defs)
            elif "xai_takeaway" in low:
                item[key] = self._coerce_value(rationale_text, prop_schema, defs)
            elif "confidence_reason" in low:
                item[key] = self._coerce_value(confidence_text, prop_schema, defs)
            elif "literature_alignment" in low:
                item[key] = self._coerce_value(literature_alignment, prop_schema, defs)
            elif low == "caveat":
                item[key] = self._coerce_value(caveat, prop_schema, defs)
            elif "evidence" in low:
                resolved = self._resolve_schema(prop_schema, defs)
                if resolved.get("type") == "array":
                    inner = self._resolve_schema(resolved.get("items", {}), defs)
                    if inner.get("type") == "string":
                        item[key] = evidence_items
                    else:
                        item[key] = []
        return item

    def generate_report_from_packet(self, *, packet: dict[str, Any], literature_hits: Sequence[RetrievedChunk]) -> StructuredLLMReport:
        deterministic_paragraphs = self._deterministic_case_paragraphs(packet)
        overview_messages = self._build_overview_messages(packet)
        try:
            overview_text = self._generate_text(
                overview_messages,
                desc="LLM chemist summary",
                max_new_tokens=min(max(int(self.settings.llm.max_tokens), 320), 384),
            )
        except Exception as exc:
            if tqdm is not None:
                tqdm.write(f"[WARN] LLM chemist summary failed, using deterministic fallback: {exc}")
            overview_text = ""

        paras = [self._clean_text(p) for p in self._extract_items_from_block(overview_text, "chemist_summary") if not self._looks_like_bad_text(p)]
        total_chars = sum(len(p) for p in paras)
        if len(paras) < 4 or total_chars < 900:
            paras = deterministic_paragraphs
        else:
            while len(paras) < 4:
                paras.append(deterministic_paragraphs[len(paras)])

        summary_packet = self._case_summary_packet(packet)
        most_common_features = [name for name, _ in summary_packet["top_global_features"][:3]]
        dominant_side_text = (
            "side B is more influential across targets"
            if summary_packet["side_counts"]["B"] > summary_packet["side_counts"]["A"]
            else "side A is more influential across targets"
            if summary_packet["side_counts"]["A"] > summary_packet["side_counts"]["B"]
            else "explanatory responsibility is mixed between the two sides"
        )
        low_conf_targets = [name for name, row in (packet.get("confidence") or {}).items() if str((row or {}).get("band", "")).lower() == "low"]

        exec_items = [
            "The report points to a linked optical and redox profile rather than to isolated target-by-target behavior.",
            f"Recurring drivers include {', '.join(most_common_features) if most_common_features else 'a compact set of frontier-orbital and excited-state descriptors'}, and {dominant_side_text}.",
            (
                "Low-confidence outputs remain and should be treated cautiously, especially " + ", ".join(low_conf_targets[:3]) + "."
                if low_conf_targets else
                "Most targets fall in the medium-confidence range, so the report is most useful for prioritization rather than proof."
            ),
        ]

        global_interp = "\n\n".join(paras)
        limitations = []
        if not packet.get("literature_summary"):
            limitations.append("Validated literature support was unavailable or could not be structured reliably for this case.")
        limitations.append("The report remains case-specific and should be interpreted together with chemical domain knowledge and verification experiments.")

        recommended_actions = []
        if low_conf_targets:
            recommended_actions.append(f"Prioritize manual review or higher-fidelity validation for low-confidence targets: {', '.join(low_conf_targets[:4])}.")
        recommended_actions.append("Use the local and global XAI patterns to guide chemical interpretation, but avoid treating them as standalone mechanistic proof.")
        if not packet.get("literature_summary"):
            recommended_actions.append("Treat the literature retrieval as contextual support only until a validated chemistry-focused literature synthesis is available.")

        schema = StructuredLLMReport.model_json_schema()
        defs = schema.get("$defs", {})
        root = self._default_from_schema(schema, defs) or {}
        props = self._resolve_schema(schema, defs).get("properties", {})

        target_items = []
        target_items_key = None
        target_item_schema = None
        for key, prop_schema in props.items():
            low = key.lower()
            if "per_target" in low or ("target" in low and self._resolve_schema(prop_schema, defs).get("type") == "array"):
                resolved = self._resolve_schema(prop_schema, defs)
                if resolved.get("type") == "array":
                    target_items_key = key
                    target_item_schema = self._resolve_schema(resolved.get("items", {}), defs)
                    break

        for target_name in (packet.get("predictions") or {}).keys():
            det = self._deterministic_target_sections(packet, target_name)
            if target_item_schema is not None and target_items_key is not None:
                target_items.append(
                    self._make_target_item(
                        item_schema=target_item_schema,
                        defs=defs,
                        target_name=target_name,
                        headline=det["headline"],
                        summary_text=det["summary_text"],
                        rationale_text=det["rationale_text"],
                        confidence_text=det["confidence_text"],
                        literature_alignment=det["literature_alignment"],
                        caveat=det["caveat"],
                        evidence_items=det["evidence_items"],
                    )
                )

        for key, prop_schema in props.items():
            low = key.lower()
            if key == target_items_key:
                root[key] = target_items
            elif "executive" in low or low in {"summary", "abstract", "overview"}:
                root[key] = self._coerce_value(exec_items, prop_schema, defs)
            elif "global_interpretation" in low or ("global" in low and "interpret" in low):
                root[key] = self._coerce_value(global_interp, prop_schema, defs)
            elif "multimodal" in low:
                root[key] = self._coerce_value([], prop_schema, defs)
            elif "recommended" in low or ("action" in low and self._resolve_schema(prop_schema, defs).get("type") == "array"):
                root[key] = self._coerce_value(recommended_actions, prop_schema, defs)
            elif "limitation" in low or "caveat" in low or "uncertaint" in low:
                root[key] = self._coerce_value(limitations, prop_schema, defs)
            elif "literature" in low and packet.get("literature_summary") is not None:
                root[key] = self._coerce_value(packet.get("literature_summary"), prop_schema, defs)

        try:
            return StructuredLLMReport.model_validate(root)
        except Exception:
            hardened = self._default_from_schema(schema, defs) or {}
            for key, value in root.items():
                if value not in (None, "", [], {}):
                    hardened[key] = value
            return StructuredLLMReport.model_validate(hardened)
