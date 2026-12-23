from __future__ import annotations

import argparse
import logging
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from olmo_minimal.logging_utils import configure_logging

LOGGER = logging.getLogger(__name__)


def pick_dtype() -> torch.dtype:
    if torch.cuda.is_available():
        try:
            if torch.cuda.is_bf16_supported():
                return torch.bfloat16
        except Exception:
            pass
    return torch.float32


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", required=True)
    parser.add_argument("--adapter-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--save-pth", action="store_true", help="Also export a raw PyTorch state_dict .pth for legacy workflows.")
    args = parser.parse_args()

    configure_logging()
    dtype = pick_dtype()

    LOGGER.info("Loading base model from %s", args.base_model)
    base = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        dtype=dtype,
        trust_remote_code=False,
        attn_implementation="eager",
    )
    model = PeftModel.from_pretrained(base, args.adapter_dir)
    merged = model.merge_and_unload()

    tokenizer = AutoTokenizer.from_pretrained(args.base_model, use_fast=True)
    if tokenizer.pad_token is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    merged.save_pretrained(output_dir, safe_serialization=True)
    tokenizer.save_pretrained(output_dir)
    LOGGER.info("Merged model saved to %s", output_dir)

    if args.save_pth:
        pth_path = output_dir / "model_state_dict.pth"
        torch.save(merged.state_dict(), pth_path)
        LOGGER.info("Raw PyTorch state_dict exported to %s", pth_path)


if __name__ == "__main__":
    main()
