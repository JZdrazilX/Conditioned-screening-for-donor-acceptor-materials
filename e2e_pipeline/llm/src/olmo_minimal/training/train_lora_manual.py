from __future__ import annotations

import argparse
import json
import logging
import math
import random
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    get_cosine_schedule_with_warmup,
)

from olmo_minimal.config import load_yaml
from olmo_minimal.io_utils import read_jsonl, write_jsonl
from olmo_minimal.logging_utils import configure_logging

LOGGER = logging.getLogger(__name__)


class JsonlTextDataset(Dataset):
    def __init__(self, rows: List[Dict[str, Any]], tokenizer, max_length: int):
        self.features: List[Dict[str, List[int]]] = []
        for row in rows:
            text = str(row.get("text", "")).strip()
            if not text:
                continue
            enc = tokenizer(
                text,
                truncation=True,
                max_length=max_length,
                padding=False,
                return_attention_mask=True,
            )
            if len(enc["input_ids"]) < 8:
                continue
            self.features.append(
                {
                    "input_ids": enc["input_ids"],
                    "attention_mask": enc["attention_mask"],
                }
            )

    def __len__(self) -> int:
        return len(self.features)

    def __getitem__(self, idx: int) -> Dict[str, List[int]]:
        return self.features[idx]


class CausalLMCollator:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def __call__(self, batch: List[Dict[str, List[int]]]) -> Dict[str, torch.Tensor]:
        max_len = max(len(x["input_ids"]) for x in batch)
        pad_id = self.tokenizer.pad_token_id

        input_ids, attention_mask, labels = [], [], []
        for x in batch:
            ids = list(x["input_ids"])
            mask = list(x["attention_mask"])
            pad_n = max_len - len(ids)

            ids = ids + [pad_id] * pad_n
            mask = mask + [0] * pad_n

            lab = ids.copy()
            for i, m in enumerate(mask):
                if m == 0:
                    lab[i] = -100

            input_ids.append(ids)
            attention_mask.append(mask)
            labels.append(lab)

        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def supports_bf16() -> bool:
    try:
        return bool(torch.cuda.is_available() and torch.cuda.is_bf16_supported())
    except Exception:
        return False


def resolve_runtime_dtype(mode: str) -> torch.dtype:
    mode = mode.lower().strip()
    if mode == "bf16":
        return torch.bfloat16
    if mode == "fp32":
        return torch.float32
    if supports_bf16():
        return torch.bfloat16
    return torch.float32


def make_bnb_config(load_in_4bit: bool, quant_type: str, use_double_quant: bool, compute_dtype: torch.dtype) -> BitsAndBytesConfig:
    return BitsAndBytesConfig(
        load_in_4bit=load_in_4bit,
        bnb_4bit_quant_type=quant_type,
        bnb_4bit_use_double_quant=use_double_quant,
        bnb_4bit_compute_dtype=compute_dtype,
    )


def estimate_total_optimizer_steps(n_examples: int, micro_batch_size: int, grad_accum: int, epochs: int) -> int:
    steps_per_epoch = math.ceil(n_examples / micro_batch_size)
    opt_steps_per_epoch = math.ceil(steps_per_epoch / grad_accum)
    return max(1, opt_steps_per_epoch * max(1, epochs))


def evaluate(model, dataloader, device, runtime_dtype: torch.dtype) -> float:
    model.eval()
    losses = []
    use_amp = device.type == "cuda" and runtime_dtype in (torch.bfloat16, torch.float16)
    amp_dtype = runtime_dtype if runtime_dtype in (torch.bfloat16, torch.float16) else torch.float32

    with torch.no_grad():
        for batch in dataloader:
            batch = {k: v.to(device) for k, v in batch.items()}
            if use_amp:
                with torch.autocast(device_type="cuda", dtype=amp_dtype):
                    outputs = model(**batch)
            else:
                outputs = model(**batch)

            loss = float(outputs.loss.detach().float().item())
            if not math.isfinite(loss):
                return float("nan")
            losses.append(loss)

    if not losses:
        return float("nan")
    return float(sum(losses) / len(losses))


def save_json(path: Path, obj: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def save_rng_state(path: Path) -> None:
    payload: Dict[str, Any] = {
        "python_random_state": random.getstate(),
        "numpy_random_state": np.random.get_state(),
        "torch_cpu_rng_state": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        payload["torch_cuda_rng_state_all"] = torch.cuda.get_rng_state_all()
    torch.save(payload, path)


def load_rng_state(path: Path) -> None:
    payload = torch.load(path, map_location="cpu")
    random.setstate(payload["python_random_state"])
    np.random.set_state(payload["numpy_random_state"])
    torch.set_rng_state(payload["torch_cpu_rng_state"])
    if torch.cuda.is_available() and "torch_cuda_rng_state_all" in payload:
        torch.cuda.set_rng_state_all(payload["torch_cuda_rng_state_all"])


def append_metrics_jsonl(path: Path, row: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(path, list(read_jsonl(path)) + [row] if path.exists() else [row])


def latest_checkpoint_dir(output_dir: Path) -> Optional[Path]:
    candidates = []
    for p in output_dir.glob("checkpoint-step-*"):
        try:
            step = int(p.name.split("-")[-1])
            candidates.append((step, p))
        except Exception:
            continue
    if not candidates:
        return None
    candidates.sort(key=lambda x: x[0])
    return candidates[-1][1]


def save_training_checkpoint(
    checkpoint_dir: Path,
    model,
    tokenizer,
    optimizer,
    scheduler,
    train_state: Dict[str, Any],
) -> None:
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    adapter_dir = checkpoint_dir / "adapter"
    model.save_pretrained(adapter_dir, safe_serialization=True)
    tokenizer.save_pretrained(adapter_dir)

    torch.save(optimizer.state_dict(), checkpoint_dir / "optimizer.pt")
    torch.save(scheduler.state_dict(), checkpoint_dir / "scheduler.pt")
    save_rng_state(checkpoint_dir / "rng_state.pt")
    save_json(checkpoint_dir / "train_state.json", train_state)


def load_training_checkpoint(
    checkpoint_dir: Path,
    optimizer,
    scheduler,
) -> Dict[str, Any]:
    train_state = json.loads((checkpoint_dir / "train_state.json").read_text(encoding="utf-8"))
    optimizer.load_state_dict(torch.load(checkpoint_dir / "optimizer.pt", map_location="cpu"))
    scheduler.load_state_dict(torch.load(checkpoint_dir / "scheduler.pt", map_location="cpu"))
    load_rng_state(checkpoint_dir / "rng_state.pt")
    return train_state


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--train-jsonl", required=True)
    parser.add_argument("--val-jsonl", required=True)
    parser.add_argument("--base-model", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--resume-from", default="auto", help="'auto' to resume latest checkpoint if present, or explicit checkpoint dir, or 'none'")
    args = parser.parse_args()

    configure_logging()
    cfg = load_yaml(args.config)
    seed = int(cfg.raw.get("seed", 42))
    set_seed(seed)

    train_cfg = cfg.training
    qlora_cfg = cfg.qlora
    precision_cfg = cfg.precision
    optim_cfg = cfg.optimizer
    save_cfg = cfg.save

    runtime_dtype = resolve_runtime_dtype(str(precision_cfg.get("mode", "auto")))
    attn_impl = str(precision_cfg.get("attn_implementation", "eager"))

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(args.base_model, use_fast=True)
    if tokenizer.eos_token is None:
        raise ValueError("Tokenizer must have eos_token.")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    quant_config = make_bnb_config(
        load_in_4bit=bool(qlora_cfg.get("load_in_4bit", True)),
        quant_type=str(qlora_cfg.get("quant_type", "nf4")),
        use_double_quant=bool(qlora_cfg.get("use_double_quant", True)),
        compute_dtype=runtime_dtype,
    )

    LOGGER.info("Loading model from %s", args.base_model)
    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        quantization_config=quant_config,
        dtype=runtime_dtype,
        trust_remote_code=False,
        attn_implementation=attn_impl,
    )
    model.config.use_cache = False
    model.config.pad_token_id = tokenizer.pad_token_id
    if hasattr(model, "generation_config") and model.generation_config is not None:
        model.generation_config.pad_token_id = tokenizer.pad_token_id

    if bool(train_cfg.get("gradient_checkpointing", True)):
        try:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        except TypeError:
            model.gradient_checkpointing_enable()

    model = prepare_model_for_kbit_training(
        model,
        use_gradient_checkpointing=bool(train_cfg.get("gradient_checkpointing", True)),
    )

    lora_config = LoraConfig(
        r=int(qlora_cfg.get("lora_r", 8)),
        lora_alpha=int(qlora_cfg.get("lora_alpha", 16)),
        lora_dropout=float(qlora_cfg.get("lora_dropout", 0.1)),
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=qlora_cfg.get("target_modules", "all-linear"),
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    train_rows = read_jsonl(args.train_jsonl)
    val_rows = read_jsonl(args.val_jsonl)

    max_seq_length = int(train_cfg.get("max_seq_length", 1024))
    train_ds = JsonlTextDataset(train_rows, tokenizer, max_seq_length)
    val_ds = JsonlTextDataset(val_rows, tokenizer, max_seq_length)

    collator = CausalLMCollator(tokenizer)
    micro_batch_size = int(train_cfg.get("micro_batch_size", 1))
    grad_accum = int(train_cfg.get("gradient_accumulation_steps", 16))
    train_loader = DataLoader(train_ds, batch_size=micro_batch_size, shuffle=True, collate_fn=collator)
    val_loader = DataLoader(val_ds, batch_size=micro_batch_size, shuffle=False, collate_fn=collator)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=float(train_cfg.get("learning_rate", 1e-5)),
        betas=tuple(float(x) for x in optim_cfg.get("betas", [0.9, 0.999])),
        eps=float(optim_cfg.get("eps", 1e-8)),
        weight_decay=float(train_cfg.get("weight_decay", 0.01)),
    )

    total_opt_steps = estimate_total_optimizer_steps(
        n_examples=len(train_ds),
        micro_batch_size=micro_batch_size,
        grad_accum=grad_accum,
        epochs=int(train_cfg.get("num_train_epochs", 1)),
    )
    max_steps = int(train_cfg.get("max_steps", 0))
    if max_steps > 0:
        total_opt_steps = min(total_opt_steps, max_steps)

    scheduler = get_cosine_schedule_with_warmup(
        optimizer=optimizer,
        num_warmup_steps=int(train_cfg.get("warmup_steps", 0)),
        num_training_steps=max(1, total_opt_steps),
    )

    save_json(
        output_dir / "run_metadata.json",
        {
            "base_model": args.base_model,
            "runtime_dtype": str(runtime_dtype),
            "attn_implementation": attn_impl,
            "train_rows": len(train_rows),
            "val_rows": len(val_rows),
            "tokenized_train_rows": len(train_ds),
            "tokenized_val_rows": len(val_ds),
            "total_opt_steps": total_opt_steps,
            "config": cfg.raw,
        },
    )

    logging_steps = int(train_cfg.get("logging_steps", 1))
    eval_steps = int(train_cfg.get("eval_steps", 10))
    save_steps = int(train_cfg.get("save_steps", 10))
    max_grad_norm = float(train_cfg.get("max_grad_norm", 1.0))
    num_epochs = int(train_cfg.get("num_train_epochs", 1))
    save_best_only = bool(save_cfg.get("save_best_only", True))
    save_last_n = int(save_cfg.get("save_last_n", 3))

    use_amp = device.type == "cuda" and runtime_dtype in (torch.bfloat16, torch.float16)
    amp_dtype = runtime_dtype if runtime_dtype in (torch.bfloat16, torch.float16) else torch.float32

    global_step = 0
    running_loss = 0.0
    best_eval = float("inf")
    starting_epoch = 0
    best_step = 0
    steps_in_epoch = 0

    resume_arg = str(args.resume_from).lower().strip()
    resume_dir: Optional[Path] = None
    if resume_arg == "auto":
        resume_dir = latest_checkpoint_dir(output_dir)
    elif resume_arg not in ("none", ""):
        resume_dir = Path(args.resume_from)

    if resume_dir is not None and resume_dir.exists():
        LOGGER.info("Resuming from checkpoint %s", resume_dir)
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, resume_dir / "adapter", is_trainable=True)
        model.to(device)
        state = load_training_checkpoint(resume_dir, optimizer, scheduler)
        global_step = int(state.get("global_step", 0))
        best_eval = float(state.get("best_eval", best_eval))
        best_step = int(state.get("best_step", 0))
        starting_epoch = int(state.get("epoch", 0))
        steps_in_epoch = int(state.get("steps_in_epoch", 0))

    LOGGER.info("Starting training | total_opt_steps=%d | epochs=%d", total_opt_steps, num_epochs)
    model.train()

    metrics_path = output_dir / "metrics.jsonl"
    if not metrics_path.exists():
        write_jsonl(metrics_path, [])

    stop_training = False
    for epoch in range(starting_epoch, num_epochs):
        for step_idx, batch in enumerate(train_loader, start=1):
            if epoch == starting_epoch and step_idx <= steps_in_epoch:
                continue

            batch = {k: v.to(device) for k, v in batch.items()}
            if use_amp:
                with torch.autocast(device_type="cuda", dtype=amp_dtype):
                    outputs = model(**batch)
                    loss = outputs.loss
            else:
                outputs = model(**batch)
                loss = outputs.loss

            loss_value = float(loss.detach().float().item())
            if not math.isfinite(loss_value):
                raise RuntimeError(f"Non-finite training loss detected at optimizer step {global_step + 1}: {loss_value}")

            (loss / grad_accum).backward()
            running_loss += loss_value

            if step_idx % grad_accum == 0:
                grad_norm = torch.nn.utils.clip_grad_norm_(trainable_params, max_grad_norm)
                grad_norm_val = float(grad_norm.detach().float().item()) if torch.is_tensor(grad_norm) else float(grad_norm)

                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

                log_row = {
                    "type": "train",
                    "global_step": global_step,
                    "epoch": epoch + 1,
                    "loss": running_loss / max(1, logging_steps * grad_accum) if global_step % logging_steps == 0 else None,
                    "grad_norm": grad_norm_val,
                    "lr": float(scheduler.get_last_lr()[0]),
                }

                if global_step % logging_steps == 0:
                    LOGGER.info(
                        "step=%d epoch=%d loss=%.6f grad_norm=%.6f lr=%.8g",
                        global_step,
                        epoch + 1,
                        log_row["loss"],
                        grad_norm_val,
                        log_row["lr"],
                    )
                    running_loss = 0.0

                append_metrics_jsonl(metrics_path, [log_row][-1:][0])

                train_state = {
                    "global_step": global_step,
                    "epoch": epoch,
                    "steps_in_epoch": step_idx,
                    "best_eval": best_eval,
                    "best_step": best_step,
                }

                if global_step % eval_steps == 0:
                    eval_loss = evaluate(model, val_loader, device, runtime_dtype)
                    LOGGER.info("step=%d eval_loss=%s", global_step, eval_loss)
                    append_metrics_jsonl(
                        metrics_path,
                        {
                            "type": "eval",
                            "global_step": global_step,
                            "epoch": epoch + 1,
                            "eval_loss": eval_loss,
                        },
                    )
                    if not math.isfinite(eval_loss):
                        raise RuntimeError(f"Non-finite eval_loss detected at step {global_step}: {eval_loss}")

                    if eval_loss < best_eval:
                        best_eval = eval_loss
                        best_step = global_step
                        best_path = output_dir / "best_adapter"
                        model.save_pretrained(best_path, safe_serialization=True)
                        tokenizer.save_pretrained(best_path)
                        save_json(
                            output_dir / "best_adapter" / "best_metrics.json",
                            {"best_eval_loss": best_eval, "best_step": best_step},
                        )
                        LOGGER.info("Saved new best adapter to %s", best_path)

                if global_step % save_steps == 0:
                    ckpt_dir = output_dir / f"checkpoint-step-{global_step}"
                    train_state = {
                        "global_step": global_step,
                        "epoch": epoch,
                        "steps_in_epoch": step_idx,
                        "best_eval": best_eval,
                        "best_step": best_step,
                    }
                    save_training_checkpoint(ckpt_dir, model, tokenizer, optimizer, scheduler, train_state)
                    LOGGER.info("Saved training checkpoint to %s", ckpt_dir)

                    checkpoints = sorted(output_dir.glob("checkpoint-step-*"), key=lambda p: int(p.name.split("-")[-1]))
                    if save_last_n > 0 and len(checkpoints) > save_last_n:
                        for old in checkpoints[:-save_last_n]:
                            for child in old.rglob("*"):
                                if child.is_file():
                                    child.unlink()
                            for child in sorted(old.rglob("*"), reverse=True):
                                if child.is_dir():
                                    child.rmdir()
                            if old.exists():
                                old.rmdir()

                if max_steps > 0 and global_step >= max_steps:
                    stop_training = True
                    break

        if stop_training:
            break

    final_adapter_dir = output_dir / "final_adapter"
    model.save_pretrained(final_adapter_dir, safe_serialization=True)
    tokenizer.save_pretrained(final_adapter_dir)
    torch.save({k: v.detach().cpu() for k, v in model.state_dict().items() if "lora_" in k}, final_adapter_dir / "adapter_state_dict.pt")
    save_json(
        final_adapter_dir / "final_metrics.json",
        {"best_eval_loss": best_eval, "best_step": best_step, "final_global_step": global_step},
    )
    LOGGER.info("Saved final adapter to %s", final_adapter_dir)


if __name__ == "__main__":
    main()
