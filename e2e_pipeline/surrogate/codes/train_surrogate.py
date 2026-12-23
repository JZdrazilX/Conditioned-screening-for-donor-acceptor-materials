from __future__ import annotations

import argparse
import copy
import inspect
import json
import os
import time
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP

import loader
from models.pair_ft_transformer_dual import PairFTTransformer, PairFTTransformerConfig

SCRIPT_DIR = Path(__file__).resolve().parent


# -------------------------
# Repro / perf knobs
# -------------------------
def seed_all(seed: int) -> None:
    if hasattr(loader, "seed_everything"):
        loader.seed_everything(seed, deterministic=True)
        return
    import random

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def ddp_setup() -> Tuple[bool, int, int, int, torch.device]:
    ddp = int(os.environ.get("RANK", -1)) != -1
    if ddp:
        assert torch.cuda.is_available(), "DDP expects CUDA (NCCL)."
        torch.distributed.init_process_group(backend="nccl")
        rank = int(os.environ["RANK"])
        local_rank = int(os.environ["LOCAL_RANK"])
        world = int(os.environ["WORLD_SIZE"])
        device = torch.device(f"cuda:{local_rank}")
        torch.cuda.set_device(device)
        return True, rank, local_rank, world, device
    rank = local_rank = 0
    world = 1
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    return False, rank, local_rank, world, device


def ddp_cleanup(ddp: bool) -> None:
    if ddp:
        torch.distributed.destroy_process_group()


def is_master(rank: int) -> bool:
    return rank == 0


# -------------------------
# Optimizers
# -------------------------
def make_param_groups(model: nn.Module, wd: float) -> List[Dict[str, Any]]:
    param_dict = {n: p for n, p in model.named_parameters() if p.requires_grad}
    decay = [p for _, p in param_dict.items() if p.dim() >= 2]
    nodecay = [p for _, p in param_dict.items() if p.dim() < 2]
    return [
        {"params": decay, "weight_decay": wd},
        {"params": nodecay, "weight_decay": 0.0},
    ]


def build_adamw(groups: List[Dict[str, Any]], lr: float, betas=(0.9, 0.95), eps=1e-8) -> torch.optim.Optimizer:
    fused_available = "fused" in inspect.signature(torch.optim.AdamW).parameters
    use_fused = fused_available and torch.cuda.is_available()
    return torch.optim.AdamW(groups, lr=lr, betas=betas, eps=eps, fused=use_fused)


class SAM:
    def __init__(self, base_optimizer: torch.optim.Optimizer, rho: float = 0.05, adaptive: bool = False):
        self.base_optimizer = base_optimizer
        self.param_groups = self.base_optimizer.param_groups
        self.defaults = getattr(self.base_optimizer, "defaults", {})
        self.rho = float(rho)
        self.adaptive = bool(adaptive)
        self._perturbed: Dict[torch.Tensor, torch.Tensor] = {}

    @torch.no_grad()
    def _grad_norm(self) -> torch.Tensor:
        shared_device = None
        norms = []
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                if shared_device is None:
                    shared_device = p.device
                grad = p.grad
                if self.adaptive:
                    grad = grad * p.abs()
                norms.append(torch.norm(grad, p=2))
        if not norms:
            if shared_device is None:
                shared_device = torch.device("cpu")
            return torch.zeros((), device=shared_device)
        return torch.norm(torch.stack(norms), p=2)

    @torch.no_grad()
    def first_step(self, zero_grad: bool = False) -> None:
        grad_norm = self._grad_norm()
        if torch.isnan(grad_norm) or torch.isinf(grad_norm) or grad_norm <= 0:
            self._perturbed = {}
            if zero_grad:
                self.zero_grad(set_to_none=True)
            return
        scale = self.rho / (grad_norm + 1e-12)
        self._perturbed = {}
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                if self.adaptive:
                    e_w = (p.abs() * p.grad) * scale.to(p)
                else:
                    e_w = p.grad * scale.to(p)
                p.add_(e_w)
                self._perturbed[p] = e_w
        if zero_grad:
            self.zero_grad(set_to_none=True)

    @torch.no_grad()
    def restore_weights(self) -> None:
        for group in self.param_groups:
            for p in group["params"]:
                e_w = self._perturbed.get(p)
                if e_w is not None:
                    p.sub_(e_w)
        self._perturbed = {}

    def zero_grad(self, set_to_none: bool = False) -> None:
        self.base_optimizer.zero_grad(set_to_none=set_to_none)

    def state_dict(self) -> Dict[str, Any]:
        return {
            "base_optimizer": self.base_optimizer.state_dict(),
            "rho": self.rho,
            "adaptive": self.adaptive,
        }

    def load_state_dict(self, state_dict: Dict[str, Any]) -> None:
        self.base_optimizer.load_state_dict(state_dict["base_optimizer"])
        self.rho = float(state_dict.get("rho", self.rho))
        self.adaptive = bool(state_dict.get("adaptive", self.adaptive))


def make_optimizer(model: nn.Module, cfg: "TrainConfig") -> torch.optim.Optimizer | SAM:
    groups = make_param_groups(model, cfg.weight_decay)
    base = build_adamw(groups=groups, lr=cfg.lr)
    if cfg.optimizer == "sam":
        return SAM(base_optimizer=base, rho=cfg.sam_rho, adaptive=cfg.sam_adaptive)
    return base


def get_optimizer_param_groups(opt: torch.optim.Optimizer | SAM) -> List[Dict[str, Any]]:
    if isinstance(opt, SAM):
        return opt.base_optimizer.param_groups
    return opt.param_groups


# -------------------------
# LR schedule
# -------------------------
def cosine_warmup_lr(step: int, warmup: int, total: int, base_lr: float, min_lr: float) -> float:
    if step < warmup:
        return base_lr * (step + 1) / max(1, warmup)
    t = (step - warmup) / max(1, total - warmup)
    cos = 0.5 * (1.0 + np.cos(np.pi * t))
    return min_lr + (base_lr - min_lr) * cos


# -------------------------
# Logging helpers
# -------------------------
def _jsonable(x: Any) -> Any:
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    if torch.is_tensor(x):
        if x.numel() == 1:
            return x.detach().cpu().item()
        return None
    return x


def append_jsonl(path: Path, row: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    safe = {k: _jsonable(v) for k, v in row.items()}
    with path.open("a") as f:
        f.write(json.dumps(safe) + "\n")


# -------------------------
# Classification helpers
# -------------------------
def get_multiclass_targets(y_cls_multi: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    y0 = (y_cls_multi[:, 0] - 1).clamp(0, 3)
    y1 = (y_cls_multi[:, 1] - 1).clamp(0, 3)
    return y0, y1


def multiclass_probs_from_output(out: Dict[str, torch.Tensor], temperature: float = 1.0) -> torch.Tensor:
    members = out.get("y_cls_multi_member_logits")
    if members is not None:
        return torch.softmax(members / float(temperature), dim=-1).mean(dim=1)
    return torch.softmax(out["y_cls_multi_logits"] / float(temperature), dim=-1)


def binary_probs_from_output(out: Dict[str, torch.Tensor], temperature: float = 1.0) -> torch.Tensor:
    members = out.get("y_cls_bin_member_logits")
    if members is not None:
        return torch.sigmoid(members / float(temperature)).mean(dim=1)
    return torch.sigmoid(out["y_cls_bin_logits"] / float(temperature))


def compute_classification_loss(
    out: Dict[str, torch.Tensor],
    y_cls_multi: torch.Tensor,
    y_cls_bin: torch.Tensor,
    ce_weights: Optional[List[torch.Tensor]],
    pos_weight: Optional[torch.Tensor],
    cfg: "TrainConfig",
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    y0, y1 = get_multiclass_targets(y_cls_multi)
    multi_members = out.get("y_cls_multi_member_logits")
    bin_members = out.get("y_cls_bin_member_logits")

    weight0 = ce_weights[0] if ce_weights is not None else None
    weight1 = ce_weights[1] if ce_weights is not None else None

    if multi_members is not None:
        bsz, k, _, n_classes = multi_members.shape
        y0_rep = y0.unsqueeze(1).expand(bsz, k).reshape(-1)
        y1_rep = y1.unsqueeze(1).expand(bsz, k).reshape(-1)
        logits0 = multi_members[:, :, 0, :].reshape(bsz * k, n_classes)
        logits1 = multi_members[:, :, 1, :].reshape(bsz * k, n_classes)
        loss_cls0 = F.cross_entropy(logits0, y0_rep, weight=weight0, label_smoothing=cfg.label_smoothing)
        loss_cls1 = F.cross_entropy(logits1, y1_rep, weight=weight1, label_smoothing=cfg.label_smoothing)
    else:
        logits_multi = out["y_cls_multi_logits"]
        loss_cls0 = F.cross_entropy(logits_multi[:, 0, :], y0, weight=weight0, label_smoothing=cfg.label_smoothing)
        loss_cls1 = F.cross_entropy(logits_multi[:, 1, :], y1, weight=weight1, label_smoothing=cfg.label_smoothing)

    loss_cls_multi = 0.5 * (loss_cls0 + loss_cls1)

    if bin_members is not None:
        bsz, k, c = bin_members.shape
        y_bin_rep = y_cls_bin.unsqueeze(1).expand(bsz, k, c).reshape(bsz * k, c)
        loss_cls_bin = F.binary_cross_entropy_with_logits(bin_members.reshape(bsz * k, c), y_bin_rep, pos_weight=pos_weight)
    else:
        loss_cls_bin = F.binary_cross_entropy_with_logits(out["y_cls_bin_logits"], y_cls_bin, pos_weight=pos_weight)

    loss_cls = 0.5 * (loss_cls_multi + loss_cls_bin)
    return loss_cls, loss_cls_multi, loss_cls_bin


def classification_distill_loss(teacher_out: Dict[str, torch.Tensor], student_out: Dict[str, torch.Tensor], cfg: "TrainConfig") -> torch.Tensor:
    T = float(cfg.distill_temp)

    p_t_multi = multiclass_probs_from_output(teacher_out, temperature=T)
    s_multi_members = student_out.get("y_cls_multi_member_logits")
    if s_multi_members is not None:
        targets_multi = p_t_multi.unsqueeze(1).expand(-1, s_multi_members.shape[1], -1, -1)
        log_p_s_multi = torch.log_softmax(s_multi_members / T, dim=-1)
        loss_aug_cls_multi = -(targets_multi * log_p_s_multi).sum(dim=-1).mean() * (T * T)
    else:
        log_p_s_multi = torch.log_softmax(student_out["y_cls_multi_logits"] / T, dim=-1)
        loss_aug_cls_multi = -(p_t_multi * log_p_s_multi).sum(dim=-1).mean() * (T * T)

    p_t_bin = binary_probs_from_output(teacher_out, temperature=T)
    s_bin_members = student_out.get("y_cls_bin_member_logits")
    if s_bin_members is not None:
        targets_bin = p_t_bin.unsqueeze(1).expand_as(s_bin_members)
        loss_aug_cls_bin = F.binary_cross_entropy_with_logits(s_bin_members / T, targets_bin) * (T * T)
    else:
        loss_aug_cls_bin = F.binary_cross_entropy_with_logits(student_out["y_cls_bin_logits"] / T, p_t_bin) * (T * T)

    return 0.5 * (loss_aug_cls_multi + loss_aug_cls_bin)


def balanced_accuracy_from_confmat(cm: np.ndarray) -> float:
    recalls = []
    for i in range(cm.shape[0]):
        denom = cm[i].sum()
        if denom > 0:
            recalls.append(cm[i, i] / denom)
    if not recalls:
        return 0.0
    return float(np.mean(recalls))


# -------------------------
# Batch/model helpers
# -------------------------
def batch_to_device(batch: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    keep = {k: batch[k] for k in ("x", "A", "B", "y_reg", "y_cls_multi", "y_cls_bin", "pair_idx") if k in batch}
    return loader.to_device(keep, device)


def model_forward(model: nn.Module, batch_like: Dict[str, Any] | torch.Tensor) -> Dict[str, torch.Tensor]:
    if torch.is_tensor(batch_like):
        return model(batch_like)
    x = batch_like["x"]
    A = batch_like.get("A")
    B = batch_like.get("B")
    return model(x, A, B)


# -------------------------
# Metrics
# -------------------------
@torch.no_grad()
def eval_epoch(model: nn.Module, loader_, device: torch.device, y_scaler: Optional[object]) -> Dict[str, float]:
    model.eval()
    reg_mae_sum = 0.0
    reg_count = 0
    cls_correct = np.zeros(2, dtype=np.int64)
    cls_bin_correct = np.zeros(3, dtype=np.int64)
    cls_total = 0
    cm_s1 = np.zeros((4, 4), dtype=np.int64)
    cm_bs = np.zeros((4, 4), dtype=np.int64)

    for batch in loader_:
        batch_tensors = batch_to_device(batch, device)
        y_reg = batch_tensors["y_reg"]
        y_cls_multi = batch_tensors["y_cls_multi"]
        y_cls_bin = batch_tensors["y_cls_bin"]

        out = model_forward(model, batch_tensors)
        y_reg_hat = out["y_reg"]

        if y_scaler is not None and hasattr(y_scaler, "inverse_transform"):
            y_reg_hat_o = y_scaler.inverse_transform(y_reg_hat).detach()
            y_reg_o = y_scaler.inverse_transform(y_reg).detach()
        else:
            y_reg_hat_o = y_reg_hat.detach()
            y_reg_o = y_reg.detach()

        reg_mae_sum += (y_reg_hat_o - y_reg_o).abs().sum().item()
        reg_count += int(np.prod(y_reg_o.shape))

        y0, y1 = get_multiclass_targets(y_cls_multi)
        p_multi = multiclass_probs_from_output(out).argmax(dim=-1)
        p_bin = (binary_probs_from_output(out) >= 0.5).to(y_cls_bin.dtype)

        cls_correct[0] += (p_multi[:, 0] == y0).sum().item()
        cls_correct[1] += (p_multi[:, 1] == y1).sum().item()
        cls_bin_correct += (p_bin == y_cls_bin).sum(dim=0).detach().cpu().numpy()
        cls_total += y_cls_multi.shape[0]

        y0_np = y0.detach().cpu().numpy().astype(np.int64)
        y1_np = y1.detach().cpu().numpy().astype(np.int64)
        p0_np = p_multi[:, 0].detach().cpu().numpy().astype(np.int64)
        p1_np = p_multi[:, 1].detach().cpu().numpy().astype(np.int64)
        np.add.at(cm_s1, (y0_np, p0_np), 1)
        np.add.at(cm_bs, (y1_np, p1_np), 1)

    bal_acc_s1 = balanced_accuracy_from_confmat(cm_s1)
    bal_acc_bs = balanced_accuracy_from_confmat(cm_bs)

    return {
        "reg_mae": reg_mae_sum / max(1, reg_count),
        "cls_acc_s1": cls_correct[0] / max(1, cls_total),
        "cls_acc_bs": cls_correct[1] / max(1, cls_total),
        "bal_acc_s1": bal_acc_s1,
        "bal_acc_bs": bal_acc_bs,
        "cls_acc_abab_aabb": cls_bin_correct[0] / max(1, cls_total),
        "cls_acc_ababA_abaaB": cls_bin_correct[1] / max(1, cls_total),
        "cls_acc_ababB_abbbA": cls_bin_correct[2] / max(1, cls_total),
        "cls_acc_stack_mean": float(cls_bin_correct.mean() / max(1, cls_total)),
        "cls_acc_mean": float((cls_correct.sum() + cls_bin_correct.sum()) / max(1, 5 * cls_total)),
    }


# -------------------------
# Train config / CLI
# -------------------------
@dataclass
class TrainConfig:
    experiment: str = "weighted"

    seed: int = 123
    epochs: int = 1000
    batch_size: int = 256
    num_workers: int = 8
    split: str = "random_pairs"

    lr: float = 3e-4
    min_lr: float = 3e-6
    weight_decay: float = 3e-2
    warmup_steps: int = 100
    max_steps: int = 100000

    grad_clip: float = 1.0
    amp: bool = True
    compile: bool = False

    loss_reg: str = "huber"
    cls_weight: float = 0.5
    label_smoothing: float = 0.0
    prob_weight: float = 1.0

    save_dir: str = "runs/hrivnak_surrogate"
    run_name: str = "fttransformer_hybrid"
    monomer_dir: str = str(SCRIPT_DIR / "data/Monomer_Inputs")
    output_path: str = str(SCRIPT_DIR / "data/Output-data.dat")

    d_model: int = 32
    n_layers: int = 2
    n_heads: int = 2
    d_ff: int = 128
    attn_drop: float = 0.2
    resid_drop: float = 0.2
    norm: str = "rms"

    cross_b_to_a: bool = True
    cross_a_to_b: bool = True
    fusion_mode: str = "cls"
    use_mhc: bool = True

    initializer_range: float = 0.02
    use_gpt2_init: bool = True
    use_scaled_residual_init: bool = True

    shared_head_hidden: int = 96
    shared_head_drop: float = 0.15
    reg_head_hidden: int = 128
    reg_head_drop: float = 0.2
    cls_multi_head_hidden: int = 128
    cls_multi_head_drop: float = 0.2
    cls_bin_head_hidden: int = 128
    cls_bin_head_drop: float = 0.2

    cls_head_type: str = "mlp"
    tabm_k: int = 8
    tabm_hidden: int = 128
    tabm_drop: float = 0.3

    use_graph_branch: bool = True
    graph_hidden_dim: int = 96
    graph_layers: int = 4
    graph_drop: float = 0.2

    optimizer: str = "adamw"
    sam_rho: float = 0.03
    sam_adaptive: bool = False

    use_class_weights: bool = True
    use_pos_weight: bool = True

    use_mixkey_aug: bool = True
    aug_prob: float = 0.5
    aug_k: int = 8
    aug_alpha: float = 0.2
    aug_lam_max: float = 0.05
    aug_dist_max: float = 2.5
    ema_decay: float = 0.999
    aug_weight: float = 0.3
    distill_temp: float = 2.0

    monitor_hv_ref: float = 1.20
    save_best_reg: bool = True
    save_best_cls: bool = True


def _bool_arg(parser: argparse.ArgumentParser, name: str) -> None:
    parser.add_argument(f"--{name}", dest=name, action="store_true", default=None)
    parser.add_argument(f"--no-{name}", dest=name, action="store_false")


def apply_experiment_preset(cfg: TrainConfig) -> None:
    if cfg.experiment == "weighted":
        return
    if cfg.experiment == "pair4":
        cfg.fusion_mode = "pair4"
        cfg.cross_a_to_b = False
        cfg.use_mhc = False
        return
    if cfg.experiment == "sam":
        cfg.optimizer = "sam"
        return
    if cfg.experiment == "tabm":
        cfg.cls_head_type = "tabm"
        return
    raise ValueError(f"Unknown experiment preset: {cfg.experiment}")


def parse_train_config() -> TrainConfig:
    defaults = TrainConfig()
    parser = argparse.ArgumentParser(description="Train the hybrid tabular+graph pair surrogate.")
    for f in fields(TrainConfig):
        arg_name = f.name.replace("_", "-")
        current = getattr(defaults, f.name)
        if isinstance(current, bool):
            _bool_arg(parser, f.name)
        elif isinstance(current, int):
            parser.add_argument(f"--{arg_name}", dest=f.name, type=int, default=None)
        elif isinstance(current, float):
            parser.add_argument(f"--{arg_name}", dest=f.name, type=float, default=None)
        else:
            parser.add_argument(f"--{arg_name}", dest=f.name, type=str, default=None)

    args = parser.parse_args()
    cfg = TrainConfig()
    for f in fields(TrainConfig):
        value = getattr(args, f.name)
        if value is not None:
            setattr(cfg, f.name, value)

    apply_experiment_preset(cfg)
    if cfg.run_name == defaults.run_name:
        cfg.run_name = f"{cfg.run_name}_{cfg.experiment}"
    return cfg


# -------------------------
# Data / augmentation helpers
# -------------------------
def _stack_monomer_matrix(monomers, dtype=torch.float32) -> Tuple[torch.Tensor, int]:
    ids = sorted(monomers.molinfo.keys())
    max_idx = max(ids)
    fdim = int(monomers.molinfo[ids[0]].numel())
    M = torch.zeros((max_idx + 1, fdim), dtype=dtype)
    for i in ids:
        M[i] = monomers.molinfo[i].to(dtype)
    return M, max_idx


def build_monomer_knn(out_df, train_rows: np.ndarray, M_raw: torch.Tensor, *, k: int = 8, dist_max: Optional[float] = 2.5) -> torch.Tensor:
    A_train = out_df.loc[train_rows, "Mol_A_idx"].to_numpy(dtype=np.int64)
    B_train = out_df.loc[train_rows, "Mol_B_idx"].to_numpy(dtype=np.int64)
    train_monomers = sorted(set(A_train.tolist()) | set(B_train.tolist()))
    train_monomers = np.asarray(train_monomers, dtype=np.int64)

    X = M_raw[torch.as_tensor(train_monomers, dtype=torch.long)]
    mu = X.mean(dim=0, keepdim=True)
    sd = X.std(dim=0, unbiased=False, keepdim=True).clamp_min(1e-8)
    Xz = (X - mu) / sd

    D = torch.cdist(Xz, Xz)
    D.fill_diagonal_(float("inf"))

    kk = min(int(k), max(1, Xz.shape[0] - 1))
    dist, idx = torch.topk(D, k=kk, largest=False, dim=1)
    nbr_ids = torch.as_tensor(train_monomers, dtype=torch.long)[idx]

    if dist_max is not None:
        self_ids = torch.as_tensor(train_monomers, dtype=torch.long).unsqueeze(1).expand_as(nbr_ids)
        nbr_ids = torch.where(dist <= float(dist_max), nbr_ids, self_ids)

    max_idx = int(M_raw.shape[0] - 1)
    NBR = torch.zeros((max_idx + 1, kk), dtype=torch.long)
    for row_i, mid in enumerate(train_monomers):
        NBR[int(mid)] = nbr_ids[row_i]
    return NBR


@torch.no_grad()
def ema_update(teacher: nn.Module, student: nn.Module, decay: float) -> None:
    for tp, sp in zip(teacher.parameters(), student.parameters()):
        tp.data.mul_(decay).add_(sp.data, alpha=(1.0 - decay))


def make_augmented_batch(
    pair_idx: torch.Tensor,
    M_raw: torch.Tensor,
    NBR: torch.Tensor,
    x_mean: torch.Tensor,
    x_std: torch.Tensor,
    feat_cfg,
    *,
    alpha: float,
    lam_max: float,
    device: torch.device,
) -> torch.Tensor:
    a = pair_idx[:, 0].to(torch.long)
    b = pair_idx[:, 1].to(torch.long)

    k = NBR.shape[1]
    jA = torch.randint(0, k, (a.shape[0],), device=device)
    jB = torch.randint(0, k, (b.shape[0],), device=device)
    a2 = NBR[a].to(device)[torch.arange(a.shape[0], device=device), jA]
    b2 = NBR[b].to(device)[torch.arange(b.shape[0], device=device), jB]

    A1 = M_raw[a].to(device)
    B1 = M_raw[b].to(device)
    A2 = M_raw[a2].to(device)
    B2 = M_raw[b2].to(device)

    lam = torch.distributions.Beta(alpha, alpha).sample((a.shape[0], 1)).to(device)
    lam = lam.clamp(0.0, float(lam_max))

    A_mix = (1.0 - lam) * A1 + lam * A2
    B_mix = (1.0 - lam) * B1 + lam * B2

    feats = [A_mix, B_mix]
    if getattr(feat_cfg, "add_diff", False):
        feats.append(A_mix - B_mix)
    if getattr(feat_cfg, "add_absdiff", False):
        feats.append((A_mix - B_mix).abs())
    if getattr(feat_cfg, "add_prod", False):
        feats.append(A_mix * B_mix)

    x_aug_raw = torch.cat(feats, dim=1)
    x_aug = (x_aug_raw - x_mean) / x_std
    return x_aug


def maybe_make_augmented_context(
    batch: Dict[str, torch.Tensor],
    cfg: TrainConfig,
    M_raw: torch.Tensor,
    NBR: torch.Tensor,
    x_mean: torch.Tensor,
    x_std: torch.Tensor,
    feat_cfg,
    device: torch.device,
) -> Optional[Dict[str, torch.Tensor]]:
    if not cfg.use_mixkey_aug:
        return None
    if torch.rand((), device=device) >= cfg.aug_prob:
        return None
    x_aug = make_augmented_batch(
        pair_idx=batch["pair_idx"].to(device),
        M_raw=M_raw,
        NBR=NBR,
        x_mean=x_mean,
        x_std=x_std,
        feat_cfg=feat_cfg,
        alpha=cfg.aug_alpha,
        lam_max=cfg.aug_lam_max,
        device=device,
    )
    return {"x_aug": x_aug}


# -------------------------
# Imbalance helpers
# -------------------------
def compute_classification_weights(
    out_df,
    train_rows: np.ndarray,
    y_cls_multiclass_cols: List[str],
    y_cls_binary_cols: List[str],
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> Tuple[List[torch.Tensor], torch.Tensor, Dict[str, Any]]:
    train_df = out_df.loc[train_rows]
    ce_weights: List[torch.Tensor] = []
    stats: Dict[str, Any] = {"multiclass": {}, "binary": {}}

    for col in y_cls_multiclass_cols:
        labels = train_df[col].to_numpy(dtype=np.int64)
        labels = np.clip(labels - 1, 0, 3)
        counts = np.bincount(labels, minlength=4).astype(np.float32)
        present = counts > 0
        weights = np.ones_like(counts, dtype=np.float32)
        if present.any():
            weights[:] = 0.0
            weights[present] = counts[present].sum() / counts[present]
            mean_present = weights[present].mean()
            if mean_present > 0:
                weights[present] = weights[present] / mean_present
        ce_weights.append(torch.tensor(weights, device=device, dtype=dtype))
        stats["multiclass"][col] = {"counts": counts.tolist(), "weights": weights.tolist()}

    pos_weights = []
    n = float(len(train_df))
    for col in y_cls_binary_cols:
        y = train_df[col].to_numpy(dtype=np.float32)
        pos = float(y.sum())
        neg = float(n - pos)
        pw = 1.0 if pos <= 0.0 or neg <= 0.0 else neg / pos
        pos_weights.append(pw)
        stats["binary"][col] = {"pos": pos, "neg": neg, "pos_weight": pw}

    pos_weight = torch.tensor(pos_weights, device=device, dtype=dtype)
    return ce_weights, pos_weight, stats


# -------------------------
# Loss bundle / monitors
# -------------------------
def compute_total_loss(
    model: nn.Module,
    batch_tensors: Dict[str, torch.Tensor],
    teacher: nn.Module,
    aug_ctx: Optional[Dict[str, torch.Tensor]],
    reg_loss_fn: nn.Module,
    cont_idx: List[int],
    ce_weights: Optional[List[torch.Tensor]],
    pos_weight: Optional[torch.Tensor],
    cfg: TrainConfig,
    device: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype,
) -> Dict[str, torch.Tensor]:
    y_reg = batch_tensors["y_reg"]
    y_cls_multi = batch_tensors["y_cls_multi"]
    y_cls_bin = batch_tensors["y_cls_bin"]

    with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_amp):
        out = model_forward(model, batch_tensors)
        y_reg_hat = out["y_reg"]
        loss_reg = reg_loss_fn(y_reg_hat[:, cont_idx], y_reg[:, cont_idx])
        loss_cls, loss_cls_multi, loss_cls_bin = compute_classification_loss(
            out=out,
            y_cls_multi=y_cls_multi,
            y_cls_bin=y_cls_bin,
            ce_weights=ce_weights,
            pos_weight=pos_weight,
            cfg=cfg,
        )
        loss = loss_reg + cfg.cls_weight * loss_cls

        loss_aug = torch.tensor(0.0, device=device)
        if aug_ctx is not None:
            x_aug = aug_ctx["x_aug"]
            with torch.no_grad():
                t_out = model_forward(teacher, x_aug)
            s_out = model_forward(model, x_aug)
            loss_aug_cont = reg_loss_fn(s_out["y_reg"][:, cont_idx], t_out["y_reg"][:, cont_idx])
            loss_aug_cls = classification_distill_loss(t_out, s_out, cfg)
            loss_aug = loss_aug_cont + cfg.cls_weight * loss_aug_cls
            loss = loss + cfg.aug_weight * loss_aug

    return {
        "loss": loss,
        "loss_reg": loss_reg.detach(),
        "loss_cls": loss_cls.detach(),
        "loss_cls_multi": loss_cls_multi.detach(),
        "loss_cls_bin": loss_cls_bin.detach(),
        "loss_aug": loss_aug.detach(),
    }


def build_monitor_baseline(val_metrics: Dict[str, float], eps: float = 1e-8) -> Dict[str, float]:
    return {
        "reg_mae": max(float(val_metrics["reg_mae"]), eps),
        "s1_err": max(1.0 - float(val_metrics["bal_acc_s1"]), eps),
        "bs_err": max(1.0 - float(val_metrics["bal_acc_bs"]), eps),
        "stack_err": max(1.0 - float(val_metrics["cls_acc_stack_mean"]), eps),
    }


def joint_monitor_score(val_metrics: Dict[str, float], monitor_baseline: Dict[str, float], ref: float = 1.20, eps: float = 1e-8) -> float:
    reg = float(val_metrics["reg_mae"]) / max(monitor_baseline["reg_mae"], eps)
    s1_err = (1.0 - float(val_metrics["bal_acc_s1"])) / max(monitor_baseline["s1_err"], eps)
    bs_err = (1.0 - float(val_metrics["bal_acc_bs"])) / max(monitor_baseline["bs_err"], eps)
    stack_err = (1.0 - float(val_metrics["cls_acc_stack_mean"])) / max(monitor_baseline["stack_err"], eps)
    hv = max(ref - reg, 0.0) * max(ref - s1_err, 0.0) * max(ref - bs_err, 0.0) * max(ref - stack_err, 0.0)
    return -float(hv)


def build_checkpoint(
    epoch: int,
    global_step: int,
    model_cfg: PairFTTransformerConfig,
    train_cfg: TrainConfig,
    core_model: nn.Module,
    optimizer: torch.optim.Optimizer | SAM,
    val_metrics: Dict[str, float],
    best: Dict[str, float],
    monitor_name: str,
    monitor_value: float,
) -> Dict[str, Any]:
    opt_state = optimizer.state_dict()
    return {
        "epoch": int(epoch),
        "global_step": int(global_step),
        "model_cfg": asdict(model_cfg),
        "train_cfg": asdict(train_cfg),
        "state_dict": core_model.state_dict(),
        "optimizer": opt_state,
        "val_metrics": {k: float(v) for k, v in val_metrics.items()},
        "best": {k: float(v) for k, v in best.items()},
        "monitor": {"name": monitor_name, "value": float(monitor_value)},
    }


def evaluate_checkpoint(
    ckpt_path: Path,
    tag: str,
    core_model: nn.Module,
    bundle,
    device: torch.device,
    log_path: Path,
    global_step: int,
    wall_s: float,
) -> None:
    if not ckpt_path.exists():
        return
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    core_model.load_state_dict(ckpt["state_dict"])
    core_model.to(device)
    metrics = eval_epoch(core_model, bundle.test_loader, device, bundle.y_scaler)
    print(f"TEST {tag}:", metrics)
    row = {"phase": f"test_{tag}", "global_step": int(global_step), **{f"test_{tag}_{k}": float(v) for k, v in metrics.items()}, "wall_s": float(wall_s)}
    append_jsonl(log_path, row)


# -------------------------
# Main
# -------------------------
def main() -> None:
    cfg = parse_train_config()

    ddp, rank, local_rank, world, device = ddp_setup()
    master = is_master(rank)
    seed_all(cfg.seed + rank)

    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

    data_cfg = loader.DataConfig(
        monomer_dir=Path(cfg.monomer_dir),
        output_path=Path(cfg.output_path),
        device=torch.device("cpu"),
        dtype=torch.float32,
    )

    feat_cfg = loader.FeatureConfig(drop_molidx=True, add_diff=False, add_absdiff=False, add_prod=False)
    mode = "hybrid" if cfg.use_graph_branch else "tabular"
    bundle = loader.make_loaders(
        data_cfg=data_cfg,
        feat_cfg=feat_cfg,
        split=cfg.split,
        val_frac=0.23,
        test_frac=0.02,
        seed=cfg.seed,
        batch_size=cfg.batch_size,
        num_workers=cfg.num_workers,
        standardize_x=True,
        standardize_y_reg=True,
        standardize_graph=True,
        mode=mode,
    )

    train_ds = bundle.train_loader.dataset
    monomers = getattr(train_ds, "monomers", None)
    if monomers is None:
        monomers = loader.MonomerCache(data_cfg.monomer_dir, feat_cfg=feat_cfg, dtype=torch.float32)

    M_raw, _ = _stack_monomer_matrix(monomers, dtype=torch.float32)
    train_rows = getattr(train_ds, "indices", None)
    if train_rows is None:
        raise RuntimeError("Could not find train_ds.indices; please expose it in your Dataset.")
    train_rows = np.asarray(train_rows, dtype=np.int64)

    out_df_train = getattr(train_ds, "out_df", None)
    if out_df_train is None:
        out_df_train = loader.load_output_df(data_cfg.output_path)

    NBR = build_monomer_knn(out_df_train, train_rows, M_raw, k=cfg.aug_k, dist_max=cfg.aug_dist_max)
    assert bundle.x_scaler is not None, "Need x_scaler for augmentation standardization."
    x_mean = bundle.x_scaler.mean_.to(device=device, dtype=torch.float32)
    x_std = bundle.x_scaler.std_.to(device=device, dtype=torch.float32).clamp_min(1e-8)
    M_raw = M_raw.to(device=device)
    NBR = NBR.to(device=device)

    out_df = loader.load_output_df(data_cfg.output_path)
    y_reg_cols, y_cls_multiclass_cols, y_cls_binary_cols = loader.target_columns(out_df)
    cont_idx = list(range(len(y_reg_cols)))

    ce_weights = None
    pos_weight = None
    weight_stats: Dict[str, Any] = {}
    if cfg.use_class_weights or cfg.use_pos_weight:
        ce_weights_full, pos_weight_full, weight_stats = compute_classification_weights(
            out_df=out_df,
            train_rows=train_rows,
            y_cls_multiclass_cols=y_cls_multiclass_cols,
            y_cls_binary_cols=y_cls_binary_cols,
            device=device,
        )
        ce_weights = ce_weights_full if cfg.use_class_weights else None
        pos_weight = pos_weight_full if cfg.use_pos_weight else None

    if master:
        print("Bundle:", bundle.info)
        print(
            "Experiment:",
            {
                "experiment": cfg.experiment,
                "optimizer": cfg.optimizer,
                "cls_head_type": cfg.cls_head_type,
                "fusion_mode": cfg.fusion_mode,
                "cross_a_to_b": cfg.cross_a_to_b,
                "use_mhc": cfg.use_mhc,
                "use_graph_branch": cfg.use_graph_branch,
                "graph_hidden_dim": cfg.graph_hidden_dim,
                "graph_layers": cfg.graph_layers,
            },
        )
        if weight_stats:
            print("Class weighting:", json.dumps(weight_stats, indent=2))

    model_cfg = PairFTTransformerConfig(
        n_features=int(bundle.info["feature_dim"]),
        n_features_per_side=40,
        y_reg_dim=int(bundle.info["y_reg_dim"]),
        y_cls_multiclass_dim=int(bundle.info["y_cls_multiclass_dim"]),
        y_cls_multiclass_n_classes=4,
        y_cls_binary_dim=int(bundle.info["y_cls_binary_dim"]),
        d_model=cfg.d_model,
        n_layers=cfg.n_layers,
        n_heads=cfg.n_heads,
        d_ff=cfg.d_ff,
        attn_drop=cfg.attn_drop,
        resid_drop=cfg.resid_drop,
        norm=cfg.norm,
        cross_b_to_a=cfg.cross_b_to_a,
        cross_a_to_b=cfg.cross_a_to_b,
        fusion_mode=cfg.fusion_mode,
        use_mhc=cfg.use_mhc,
        initializer_range=cfg.initializer_range,
        use_gpt2_init=cfg.use_gpt2_init,
        use_scaled_residual_init=cfg.use_scaled_residual_init,
        shared_head_hidden=cfg.shared_head_hidden,
        shared_head_drop=cfg.shared_head_drop,
        reg_head_hidden=cfg.reg_head_hidden,
        reg_head_drop=cfg.reg_head_drop,
        cls_multi_head_hidden=cfg.cls_multi_head_hidden,
        cls_multi_head_drop=cfg.cls_multi_head_drop,
        cls_bin_head_hidden=cfg.cls_bin_head_hidden,
        cls_bin_head_drop=cfg.cls_bin_head_drop,
        cls_head_type=cfg.cls_head_type,
        tabm_k=cfg.tabm_k,
        tabm_hidden=cfg.tabm_hidden,
        tabm_drop=cfg.tabm_drop,
        use_graph_branch=cfg.use_graph_branch,
        atom_feature_dim=int(bundle.info["atom_feature_dim"]),
        bond_feature_dim=int(bundle.info["bond_feature_dim"]),
        graph_hidden_dim=cfg.graph_hidden_dim,
        graph_layers=cfg.graph_layers,
        graph_drop=cfg.graph_drop,
    )
    model = PairFTTransformer(model_cfg).to(device)

    teacher = copy.deepcopy(model).to(device).eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    if cfg.compile and hasattr(torch, "compile"):
        model = torch.compile(model, mode="max-autotune")
    if ddp:
        model = DDP(model, device_ids=[local_rank], broadcast_buffers=False)

    opt = make_optimizer(model=model, cfg=cfg)
    steps_per_epoch = len(bundle.train_loader)
    total_steps = cfg.max_steps if cfg.max_steps else cfg.epochs * steps_per_epoch

    use_amp = cfg.amp and torch.cuda.is_available()
    amp_dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and amp_dtype == torch.float16)
    reg_loss_fn = nn.SmoothL1Loss(beta=1.0) if cfg.loss_reg == "huber" else nn.MSELoss()

    save_root = Path(cfg.save_dir) / cfg.run_name
    log_path = save_root / "log.jsonl"
    if master:
        save_root.mkdir(parents=True, exist_ok=True)
        (save_root / "config.json").write_text(json.dumps(asdict(cfg), indent=2))
        (save_root / "model_config.json").write_text(json.dumps(asdict(model_cfg), indent=2))
        if weight_stats:
            (save_root / "class_weights.json").write_text(json.dumps(weight_stats, indent=2))

    t_start = time.time()
    best = {"joint_score": float("inf"), "val_reg_mae": float("inf"), "val_cls_acc_mean": -float("inf")}
    monitor_baseline = None
    global_step = 0

    for epoch in range(cfg.epochs):
        model.train()
        train_loss_sum = 0.0
        train_reg_sum = 0.0
        train_cls_sum = 0.0
        train_aug_sum = 0.0
        train_steps = 0

        for batch in bundle.train_loader:
            batch_tensors = batch_to_device(batch, device)
            lr = cosine_warmup_lr(global_step, cfg.warmup_steps, total_steps, cfg.lr, cfg.min_lr)
            for pg in get_optimizer_param_groups(opt):
                pg["lr"] = lr

            aug_ctx = maybe_make_augmented_context(
                batch=batch_tensors,
                cfg=cfg,
                M_raw=M_raw,
                NBR=NBR,
                x_mean=x_mean,
                x_std=x_std,
                feat_cfg=feat_cfg,
                device=device,
            )

            if isinstance(opt, SAM):
                opt.zero_grad(set_to_none=True)
                loss_dict = compute_total_loss(
                    model=model,
                    batch_tensors=batch_tensors,
                    teacher=teacher,
                    aug_ctx=aug_ctx,
                    reg_loss_fn=reg_loss_fn,
                    cont_idx=cont_idx,
                    ce_weights=ce_weights,
                    pos_weight=pos_weight,
                    cfg=cfg,
                    device=device,
                    use_amp=use_amp,
                    amp_dtype=amp_dtype,
                )
                if scaler.is_enabled():
                    scaler.scale(loss_dict["loss"]).backward()
                    scaler.unscale_(opt.base_optimizer)
                else:
                    loss_dict["loss"].backward()
                opt.first_step(zero_grad=True)

                loss_dict_second = compute_total_loss(
                    model=model,
                    batch_tensors=batch_tensors,
                    teacher=teacher,
                    aug_ctx=aug_ctx,
                    reg_loss_fn=reg_loss_fn,
                    cont_idx=cont_idx,
                    ce_weights=ce_weights,
                    pos_weight=pos_weight,
                    cfg=cfg,
                    device=device,
                    use_amp=use_amp,
                    amp_dtype=amp_dtype,
                )
                if scaler.is_enabled():
                    scaler.scale(loss_dict_second["loss"]).backward()
                    scaler.unscale_(opt.base_optimizer)
                    if cfg.grad_clip is not None and cfg.grad_clip > 0:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
                    opt.restore_weights()
                    scaler.step(opt.base_optimizer)
                    scaler.update()
                else:
                    loss_dict_second["loss"].backward()
                    if cfg.grad_clip is not None and cfg.grad_clip > 0:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
                    opt.restore_weights()
                    opt.base_optimizer.step()
                opt.zero_grad(set_to_none=True)
            else:
                opt.zero_grad(set_to_none=True)
                loss_dict = compute_total_loss(
                    model=model,
                    batch_tensors=batch_tensors,
                    teacher=teacher,
                    aug_ctx=aug_ctx,
                    reg_loss_fn=reg_loss_fn,
                    cont_idx=cont_idx,
                    ce_weights=ce_weights,
                    pos_weight=pos_weight,
                    cfg=cfg,
                    device=device,
                    use_amp=use_amp,
                    amp_dtype=amp_dtype,
                )
                if scaler.is_enabled():
                    scaler.scale(loss_dict["loss"]).backward()
                    if cfg.grad_clip is not None and cfg.grad_clip > 0:
                        scaler.unscale_(opt)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
                    scaler.step(opt)
                    scaler.update()
                else:
                    loss_dict["loss"].backward()
                    if cfg.grad_clip is not None and cfg.grad_clip > 0:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
                    opt.step()

            student_core = model.module if isinstance(model, DDP) else model
            ema_update(teacher, student_core, decay=cfg.ema_decay)

            train_loss_sum += float(loss_dict["loss"].detach().cpu())
            train_reg_sum += float(loss_dict["loss_reg"].detach().cpu())
            train_cls_sum += float(loss_dict["loss_cls"].detach().cpu())
            train_aug_sum += float(loss_dict["loss_aug"].detach().cpu())
            train_steps += 1
            global_step += 1
            if global_step >= total_steps:
                break

        if master:
            core_model = model.module if isinstance(model, DDP) else model
            val_metrics = eval_epoch(core_model, bundle.val_loader, device, bundle.y_scaler)
            if monitor_baseline is None:
                monitor_baseline = build_monitor_baseline(val_metrics)
            joint_score = joint_monitor_score(val_metrics=val_metrics, monitor_baseline=monitor_baseline, ref=cfg.monitor_hv_ref)

            avg_train_loss = train_loss_sum / max(1, train_steps)
            avg_train_reg = train_reg_sum / max(1, train_steps)
            avg_train_cls = train_cls_sum / max(1, train_steps)
            avg_train_aug = train_aug_sum / max(1, train_steps)

            print(f"[epoch {epoch:04d}] val:", val_metrics)
            row = {
                "epoch": int(epoch),
                "global_step": int(global_step),
                "lr": float(get_optimizer_param_groups(opt)[0]["lr"]),
                "train_loss": float(avg_train_loss),
                "train_loss_reg": float(avg_train_reg),
                "train_loss_cls": float(avg_train_cls),
                "train_loss_aug": float(avg_train_aug),
                **{k: float(v) for k, v in val_metrics.items()},
                "joint_score": float(joint_score),
                "wall_s": float(time.time() - t_start),
            }
            append_jsonl(log_path, row)

            if val_metrics["reg_mae"] < best["val_reg_mae"]:
                best["val_reg_mae"] = float(val_metrics["reg_mae"])
                if cfg.save_best_reg:
                    ckpt = build_checkpoint(epoch, global_step, model_cfg, cfg, core_model, opt, val_metrics, best, "val_reg_mae", float(val_metrics["reg_mae"]))
                    torch.save(ckpt, save_root / "best_reg.pt")
                    print(f"  -> saved best_reg.pt | reg_mae={val_metrics['reg_mae']:.6f}")

            if val_metrics["cls_acc_mean"] > best["val_cls_acc_mean"]:
                best["val_cls_acc_mean"] = float(val_metrics["cls_acc_mean"])
                if cfg.save_best_cls:
                    ckpt = build_checkpoint(epoch, global_step, model_cfg, cfg, core_model, opt, val_metrics, best, "val_cls_acc_mean", float(val_metrics["cls_acc_mean"]))
                    torch.save(ckpt, save_root / "best_cls.pt")
                    print(f"  -> saved best_cls.pt | cls_acc_mean={val_metrics['cls_acc_mean']:.6f}")

            if joint_score < best["joint_score"]:
                best["joint_score"] = float(joint_score)
                ckpt = build_checkpoint(epoch, global_step, model_cfg, cfg, core_model, opt, val_metrics, best, "joint_score", float(joint_score))
                torch.save(ckpt, save_root / "best_joint.pt")
                torch.save(ckpt, save_root / "best.pt")
                print(
                    f"  -> saved best_joint.pt | joint_hv={joint_score:.6f} | "
                    f"reg_mae={val_metrics['reg_mae']:.6f} | "
                    f"bal_acc_s1={val_metrics['bal_acc_s1']:.6f} | "
                    f"bal_acc_bs={val_metrics['bal_acc_bs']:.6f} | "
                    f"stack_acc={val_metrics['cls_acc_stack_mean']:.6f}"
                )

        if global_step >= total_steps:
            break

    if master:
        core_model = model.module if isinstance(model, DDP) else model
        wall_s = float(time.time() - t_start)
        evaluate_checkpoint(save_root / "best_joint.pt", "best_joint", core_model, bundle, device, log_path, global_step, wall_s)
        if cfg.save_best_cls:
            evaluate_checkpoint(save_root / "best_cls.pt", "best_cls", core_model, bundle, device, log_path, global_step, wall_s)
        if cfg.save_best_reg:
            evaluate_checkpoint(save_root / "best_reg.pt", "best_reg", core_model, bundle, device, log_path, global_step, wall_s)

    ddp_cleanup(ddp)


if __name__ == "__main__":
    main()
