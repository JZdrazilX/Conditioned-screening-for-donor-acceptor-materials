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
    parser.add_argument("--model-path", required=True, help="Adapter dir or merged model dir.")
    parser.add_argument("--base-model", default=None, help="Required if model-path is a LoRA adapter.")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--top-p", type=float, default=0.95)
    args = parser.parse_args()

    configure_logging()
    dtype = pick_dtype()

    model_path = Path(args.model_path)
    adapter_cfg = model_path / "adapter_config.json"
    is_adapter = adapter_cfg.exists()

    if is_adapter:
        if not args.base_model:
            raise ValueError("--base-model is required when model-path is a LoRA adapter.")
        tokenizer = AutoTokenizer.from_pretrained(args.base_model, use_fast=True)
        base = AutoModelForCausalLM.from_pretrained(
            args.base_model,
            dtype=dtype,
            trust_remote_code=False,
            attn_implementation="eager",
        )
        model = PeftModel.from_pretrained(base, args.model_path)
    else:
        tokenizer = AutoTokenizer.from_pretrained(args.model_path, use_fast=True)
        model = AutoModelForCausalLM.from_pretrained(
            args.model_path,
            dtype=dtype,
            trust_remote_code=False,
            attn_implementation="eager",
        )

    if tokenizer.pad_token is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    enc = tokenizer(args.prompt, return_tensors="pt")
    enc = {k: v.to(device) for k, v in enc.items()}

    with torch.no_grad():
        out = model.generate(
            **enc,
            max_new_tokens=args.max_new_tokens,
            do_sample=args.temperature > 0,
            temperature=args.temperature,
            top_p=args.top_p,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

    print(tokenizer.decode(out[0], skip_special_tokens=True))

if __name__ == "__main__":
    main()
