from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt


@dataclass
class XAIContext:
    loader_module: Any
    model_module: Any
    model: torch.nn.Module
    bundle: Any
    out_df: pd.DataFrame
    ckpt: Dict[str, Any]
    device: torch.device
    data_cfg: Any
    feat_cfg: Any
    y_reg_cols: List[str]
    y_cls_multi_cols: List[str]
    y_cls_bin_cols: List[str]
    feature_names: List[str]
    n_features_per_side: int
    ckpt_path: Path


def infer_molinfo_base_feature_names(loader_module: Any, monomer_dir: Path, drop_molidx: bool = True) -> List[str]:
    files = sorted(Path(monomer_dir).glob("AMol-*-molinfo-fin.dat"))
    if not files:
        raise FileNotFoundError(f"No molinfo files found in {monomer_dir}")
    df = loader_module.read_whitespace_table_with_header(files[0])
    cols = list(df.columns)
    if drop_molidx and "MolIdx" in cols:
        cols = [c for c in cols if c != "MolIdx"]
    return cols


def infer_pair_feature_names(loader_module: Any, monomer_dir: Path, feat_cfg: Any) -> Tuple[List[str], int]:
    base = infer_molinfo_base_feature_names(loader_module, monomer_dir, bool(getattr(feat_cfg, "drop_molidx", True)))
    names: List[str] = []
    names.extend([f"donor::{n}" for n in base])
    names.extend([f"acceptor::{n}" for n in base])
    if bool(getattr(feat_cfg, "add_diff", False)):
        names.extend([f"diff::{n}" for n in base])
    if bool(getattr(feat_cfg, "add_absdiff", False)):
        names.extend([f"absdiff::{n}" for n in base])
    if bool(getattr(feat_cfg, "add_prod", False)):
        names.extend([f"prod::{n}" for n in base])
    return names, len(base)


def load_xai_context(
    *,
    codes_dir: Path,
    monomer_dir: Path,
    output_path: Path,
    ckpt_path: Path,
    loader_module: Any,
    model_module: Any,
    split: str,
    val_frac: float,
    test_frac: float,
    seed: int,
    batch_size: int,
    num_workers: int,
    drop_molidx: bool,
    add_diff: bool,
    add_absdiff: bool,
    add_prod: bool,
    device: torch.device,
) -> XAIContext:
    data_cfg = loader_module.DataConfig(monomer_dir=Path(monomer_dir), output_path=Path(output_path), device=torch.device("cpu"), dtype=torch.float32)
    feat_cfg = loader_module.FeatureConfig(drop_molidx=drop_molidx, add_diff=add_diff, add_absdiff=add_absdiff, add_prod=add_prod)
    bundle = loader_module.make_loaders(
        data_cfg=data_cfg,
        feat_cfg=feat_cfg,
        split=split,
        val_frac=val_frac,
        test_frac=test_frac,
        seed=seed,
        batch_size=batch_size,
        num_workers=num_workers,
        standardize_x=True,
        standardize_y_reg=True,
        y_no_standardize_cols=None,
        mode="tabular",
    )
    out_df = loader_module.load_output_df(data_cfg.output_path)
    y_reg_cols, y_cls_multi_cols, y_cls_bin_cols = loader_module.target_columns(out_df)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model_cfg = model_module.PairFTTransformerConfig(**ckpt["model_cfg"])
    model = model_module.PairFTTransformer(model_cfg)
    model.load_state_dict(ckpt["state_dict"], strict=True)
    model = model.to(device).eval()
    feature_names, n_features_per_side = infer_pair_feature_names(loader_module, Path(monomer_dir), feat_cfg)
    return XAIContext(loader_module, model_module, model, bundle, out_df, ckpt, device, data_cfg, feat_cfg, y_reg_cols, y_cls_multi_cols, y_cls_bin_cols, feature_names, n_features_per_side, Path(ckpt_path))


class TargetForward(torch.nn.Module):
    def __init__(self, model: torch.nn.Module, *, target_kind: str, target_idx: int, class_mode: str = "true", fixed_class_idx: Optional[int] = None):
        super().__init__()
        self.model = model
        self.target_kind = str(target_kind)
        self.target_idx = int(target_idx)
        self.class_mode = str(class_mode)
        self.fixed_class_idx = fixed_class_idx

    def forward(self, x: torch.Tensor, y_cls_multi: Optional[torch.Tensor] = None) -> torch.Tensor:
        out = self.model(x)
        if self.target_kind == "reg":
            return out["y_reg"][:, self.target_idx]
        if self.target_kind == "bin":
            return out["y_cls_bin_logits"][:, self.target_idx]
        logits = out["y_cls_multi_logits"][:, self.target_idx, :]
        if self.class_mode == "pred":
            cls = logits.argmax(dim=-1)
        elif self.class_mode == "true":
            if y_cls_multi is None:
                raise ValueError("y_cls_multi is required when class_mode='true'")
            cls = (y_cls_multi[:, self.target_idx].long() - 1).clamp(min=0, max=logits.shape[-1] - 1)
        elif self.class_mode == "fixed":
            if self.fixed_class_idx is None:
                raise ValueError("fixed_class_idx is required when class_mode='fixed'")
            cls = torch.full((logits.shape[0],), int(self.fixed_class_idx), device=logits.device, dtype=torch.long)
        else:
            raise ValueError(f"Unknown class_mode={self.class_mode}")
        return logits.gather(1, cls.view(-1, 1)).squeeze(1)


def make_feature_masks(feature_names: Sequence[str], n_features_per_side: int) -> Dict[str, torch.Tensor]:
    n = len(feature_names)
    F = int(n_features_per_side)
    individual = torch.arange(n, dtype=torch.long)
    side = torch.zeros(n, dtype=torch.long)
    side[F:] = 1
    paired = torch.empty(n, dtype=torch.long)
    paired[:F] = torch.arange(F, dtype=torch.long)
    paired[F:2*F] = torch.arange(F, dtype=torch.long)
    donor_acceptor_individual = torch.empty(n, dtype=torch.long)
    donor_acceptor_individual[:F] = torch.arange(F, dtype=torch.long)
    donor_acceptor_individual[F:2*F] = torch.arange(F, 2*F, dtype=torch.long)
    gid = max(2 * F, 1)
    for i in range(2 * F, n):
        paired[i] = gid
        donor_acceptor_individual[i] = gid
        gid += 1
    return {
        "individual": individual,
        "side": side,
        "paired_donor_acceptor": paired,
        "donor_acceptor_individual": donor_acceptor_individual,
    }


def collect_baselines(loader_: Any, device: torch.device, n_samples: int = 64) -> torch.Tensor:
    xs = []
    total = 0
    for batch in loader_:
        x = batch["x"]
        xs.append(x)
        total += x.shape[0]
        if total >= n_samples:
            break
    if not xs:
        raise RuntimeError("Could not collect baseline samples")
    return torch.cat(xs, dim=0)[:n_samples].to(device)


def take_n_batches(loader_: Any, max_batches: Optional[int] = None) -> Iterable[Dict[str, torch.Tensor]]:
    for i, batch in enumerate(loader_):
        if max_batches is not None and i >= max_batches:
            break
        yield batch


def _method_attribute(method_name: str, method: Any, x: torch.Tensor, *, baselines: torch.Tensor, y_cls_multi: Optional[torch.Tensor], feature_mask: Optional[torch.Tensor], ig_steps: int, gs_samples: int, gs_stdevs: float, fa_perturbations_per_eval: int) -> torch.Tensor:
    additional_forward_args = None if y_cls_multi is None else (y_cls_multi,)
    if method_name == "ig":
        attr = method.attribute(x, baselines=torch.zeros_like(x), additional_forward_args=additional_forward_args, n_steps=int(ig_steps), internal_batch_size=max(1, min(32, x.shape[0])))
    elif method_name == "gs":
        attr = method.attribute(x, baselines=baselines, additional_forward_args=additional_forward_args, n_samples=int(gs_samples), stdevs=float(gs_stdevs))
    elif method_name == "fa":
        attr = method.attribute(x, baselines=torch.zeros_like(x), additional_forward_args=additional_forward_args, feature_mask=None if feature_mask is None else feature_mask.view(1, -1).to(x.device), perturbations_per_eval=int(fa_perturbations_per_eval), show_progress=False)
    else:
        raise ValueError(method_name)
    if isinstance(attr, tuple):
        attr = attr[0]
    return attr


def compute_global_attributions(*, method_name: str, method: Any, loader_: Any, device: torch.device, feature_names: Sequence[str], baselines: torch.Tensor, y_cls_multi_required: bool, feature_mask: Optional[torch.Tensor] = None, max_batches: Optional[int] = None, ig_steps: int = 32, gs_samples: int = 16, gs_stdevs: float = 0.01, fa_perturbations_per_eval: int = 8) -> pd.DataFrame:
    sum_abs = torch.zeros(len(feature_names), dtype=torch.float64, device=device)
    sum_signed = torch.zeros(len(feature_names), dtype=torch.float64, device=device)
    n_examples = 0
    for batch in take_n_batches(loader_, max_batches=max_batches):
        x = batch["x"].to(device)
        y_cls_multi = batch["y_cls_multi"].to(device) if y_cls_multi_required else None
        attr = _method_attribute(method_name, method, x, baselines=baselines, y_cls_multi=y_cls_multi, feature_mask=feature_mask, ig_steps=ig_steps, gs_samples=gs_samples, gs_stdevs=gs_stdevs, fa_perturbations_per_eval=fa_perturbations_per_eval)
        sum_abs += attr.abs().sum(dim=0).double()
        sum_signed += attr.sum(dim=0).double()
        n_examples += int(x.shape[0])
    if n_examples == 0:
        raise RuntimeError("No examples processed for attribution")
    df = pd.DataFrame({
        "feature": list(feature_names),
        "mean_abs_attr": (sum_abs / n_examples).detach().cpu().numpy(),
        "mean_signed_attr": (sum_signed / n_examples).detach().cpu().numpy(),
    })
    df["side"] = df["feature"].str.split("::").str[0]
    df["base_feature"] = df["feature"].str.split("::").str[1]
    return df.sort_values("mean_abs_attr", ascending=False).reset_index(drop=True)


def summarize_side_contributions(df: pd.DataFrame) -> pd.DataFrame:
    out = df.groupby("side", dropna=False)["mean_abs_attr"].sum().sort_values(ascending=False).rename("sum_mean_abs_attr").reset_index()
    total = float(out["sum_mean_abs_attr"].sum())
    out["fraction"] = out["sum_mean_abs_attr"] / max(total, 1e-12)
    return out


def _mean_heads(attn: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
    if attn is None:
        return None
    return attn.mean(dim=1) if attn.dim() == 4 else attn


def _with_residual(attn: torch.Tensor) -> torch.Tensor:
    eye = torch.eye(attn.shape[-1], device=attn.device, dtype=attn.dtype).unsqueeze(0)
    mat = attn + eye
    return mat / mat.sum(dim=-1, keepdim=True).clamp_min(1e-12)


def _cross_transition(cross: torch.Tensor, t_query: int, t_key: int, direction: str) -> torch.Tensor:
    b = cross.shape[0]
    total = t_query + t_key
    out = torch.eye(total, device=cross.device, dtype=cross.dtype).unsqueeze(0).repeat(b, 1, 1)
    if direction == "a_from_b":
        out[:, :t_query, t_query:] = cross
        out[:, :t_query, :t_query] += torch.eye(t_query, device=cross.device, dtype=cross.dtype).unsqueeze(0)
        out[:, :t_query, :] = out[:, :t_query, :] / out[:, :t_query, :].sum(dim=-1, keepdim=True).clamp_min(1e-12)
    elif direction == "b_from_a":
        out[:, t_query:, :t_query] = cross
        out[:, t_query:, t_query:] += torch.eye(t_key, device=cross.device, dtype=cross.dtype).unsqueeze(0)
        out[:, t_query:, :] = out[:, t_query:, :] / out[:, t_query:, :].sum(dim=-1, keepdim=True).clamp_min(1e-12)
    else:
        raise ValueError(direction)
    return out


def forward_with_attention(model: torch.nn.Module, x: torch.Tensor) -> Tuple[Dict[str, torch.Tensor], Dict[str, Any]]:
    import importlib
    mm = importlib.import_module(model.__class__.__module__)
    cfg = model.cfg
    A, B = model.tokenizer(x)
    caches = []
    for layer_idx, blk in enumerate(model.blocks):
        if getattr(blk, "mhc_a", None) is not None:
            A = blk.mhc_a(A)
        if getattr(blk, "mhc_b", None) is not None:
            B = blk.mhc_b(B)
        cache = {"a_self": None, "b_self": None, "a_from_b": None, "b_from_a": None, "layer_idx": layer_idx}
        A_n = blk.norm_a_sa(A)
        a_sa, a_w = blk.self_attn_a(A_n, A_n, A_n, need_weights=True, average_attn_weights=False)
        A = A + blk.drop_a_sa(a_sa)
        cache["a_self"] = a_w.detach()
        B_n = blk.norm_b_sa(B)
        b_sa, b_w = blk.self_attn_b(B_n, B_n, B_n, need_weights=True, average_attn_weights=False)
        B = B + blk.drop_b_sa(b_sa)
        cache["b_self"] = b_w.detach()
        if getattr(blk, "cross_attn_a_from_b", None) is not None:
            q = blk.norm_a_ca(A)
            kv = blk.norm_b_kv(B)
            a_ca, a_ca_w = blk.cross_attn_a_from_b(q, kv, kv, need_weights=True, average_attn_weights=False)
            A = A + blk.drop_a_ca(a_ca)
            cache["a_from_b"] = a_ca_w.detach()
        if getattr(blk, "cross_attn_b_from_a", None) is not None:
            q = blk.norm_b_ca(B)
            kv = blk.norm_a_kv(A)
            b_ca, b_ca_w = blk.cross_attn_b_from_a(q, kv, kv, need_weights=True, average_attn_weights=False)
            B = B + blk.drop_b_ca(b_ca)
            cache["b_from_a"] = b_ca_w.detach()
        a_ff = blk.ff_a_out(blk.ff_a_drop(blk.ff_a_act(blk.ff_a_in(blk.norm_a_ff(A)))))
        A = A + blk.drop_a_ff(a_ff)
        b_ff = blk.ff_b_out(blk.ff_b_drop(blk.ff_b_act(blk.ff_b_in(blk.norm_b_ff(B)))))
        B = B + blk.drop_b_ff(b_ff)
        caches.append(cache)
    A = model.norm_a(A)
    B = model.norm_b(B)
    cls = A[:, 0, :]
    if cfg.fusion_mode == "pair4":
        b_pool = B.mean(dim=1)
        z = torch.cat([cls, b_pool, cls * b_pool, (cls - b_pool).abs()], dim=-1)
    else:
        z = cls
    h_shared = model.shared_proj(z)
    h_reg = model.reg_trunk(h_shared)
    y_reg = model.head_reg(h_reg)
    out: Dict[str, torch.Tensor] = {"y_reg": y_reg}
    if cfg.cls_head_type == "mlp":
        h_cls_multi = model.cls_multi_trunk(h_shared)
        h_cls_bin = model.cls_bin_trunk(h_shared)
        out["y_cls_multi_logits"] = model.head_cls_multi(h_cls_multi).reshape(-1, cfg.y_cls_multiclass_dim, cfg.y_cls_multiclass_n_classes)
        out["y_cls_bin_logits"] = model.head_cls_bin(h_cls_bin)
    else:
        multi_member_logits = model.cls_multi_tabm(h_shared).reshape(-1, cfg.tabm_k, cfg.y_cls_multiclass_dim, cfg.y_cls_multiclass_n_classes)
        bin_member_logits = model.cls_bin_tabm(h_shared)
        out["y_cls_multi_member_logits"] = multi_member_logits
        out["y_cls_bin_member_logits"] = bin_member_logits
        out["y_cls_multi_logits"] = mm.multiclass_member_logits_to_log_probs(multi_member_logits)
        out["y_cls_bin_logits"] = mm.binary_member_logits_to_logits(bin_member_logits)
    return out, {"A_final": A.detach(), "B_final": B.detach(), "attn_layers": caches}


def compute_two_stream_rollout(attn_layers: Sequence[Dict[str, Optional[torch.Tensor]]]) -> torch.Tensor:
    a0 = _mean_heads(attn_layers[0]["a_self"])
    b0 = _mean_heads(attn_layers[0]["b_self"])
    batch, t_a, t_b = a0.shape[0], a0.shape[-1], b0.shape[-1]
    total = t_a + t_b
    rollout = torch.eye(total, device=a0.device, dtype=a0.dtype).unsqueeze(0).repeat(batch, 1, 1)
    for layer in attn_layers:
        a_self = _with_residual(_mean_heads(layer["a_self"]))
        b_self = _with_residual(_mean_heads(layer["b_self"]))
        self_block = torch.zeros(batch, total, total, device=a_self.device, dtype=a_self.dtype)
        self_block[:, :t_a, :t_a] = a_self
        self_block[:, t_a:, t_a:] = b_self
        layer_trans = self_block
        if layer.get("a_from_b") is not None:
            layer_trans = _cross_transition(_mean_heads(layer["a_from_b"]), t_a, t_b, "a_from_b") @ layer_trans
        if layer.get("b_from_a") is not None:
            layer_trans = _cross_transition(_mean_heads(layer["b_from_a"]), t_a, t_b, "b_from_a") @ layer_trans
        rollout = layer_trans @ rollout
    return rollout


def plot_top_features(df: pd.DataFrame, title: str, top_k: int = 20, figsize: Tuple[int, int] = (10, 6)) -> None:
    d = df.head(top_k).iloc[::-1]
    plt.figure(figsize=figsize)
    plt.barh(d["feature"], d["mean_abs_attr"])
    plt.title(title)
    plt.xlabel("mean |attribution|")
    plt.tight_layout()
    plt.show()


def plot_target_feature_heatmap(matrix_df: pd.DataFrame, *, title: str, top_k_features: int = 20, figsize: Tuple[int, int] = (12, 8)) -> None:
    top_features = matrix_df.abs().mean(axis=0).sort_values(ascending=False).head(top_k_features).index.tolist()
    view = matrix_df.loc[:, top_features]
    plt.figure(figsize=figsize)
    plt.imshow(view.values, aspect="auto")
    plt.colorbar(label="mean |attribution|")
    plt.yticks(np.arange(view.shape[0]), view.index.tolist())
    plt.xticks(np.arange(view.shape[1]), view.columns.tolist(), rotation=60, ha="right")
    plt.title(title)
    plt.tight_layout()
    plt.show()


def plot_cross_attention_heatmap(cross_attn: torch.Tensor, query_names: Sequence[str], key_names: Sequence[str], *, title: str, figsize: Tuple[int, int] = (12, 8)) -> None:
    arr = cross_attn.detach().cpu().numpy()
    plt.figure(figsize=figsize)
    plt.imshow(arr, aspect="auto")
    plt.colorbar(label="attention")
    plt.yticks(np.arange(len(query_names)), list(query_names))
    plt.xticks(np.arange(len(key_names)), list(key_names), rotation=60, ha="right")
    plt.title(title)
    plt.xlabel("acceptor keys")
    plt.ylabel("donor / CLS queries")
    plt.tight_layout()
    plt.show()


def plot_cls_rollout(rollout: torch.Tensor, donor_names: Sequence[str], acceptor_names: Sequence[str], *, title: str, top_k: int = 15, figsize: Tuple[int, int] = (12, 6)) -> Tuple[pd.DataFrame, pd.DataFrame]:
    cls_row = rollout[0]
    t_a = 1 + len(donor_names)
    donor_scores = cls_row[1:t_a].detach().cpu().numpy()
    acceptor_scores = cls_row[t_a:].detach().cpu().numpy()
    donor_df = pd.DataFrame({"token": list(donor_names), "rollout": donor_scores}).sort_values("rollout", ascending=False)
    acceptor_df = pd.DataFrame({"token": list(acceptor_names), "rollout": acceptor_scores}).sort_values("rollout", ascending=False)
    plt.figure(figsize=figsize)
    left = donor_df.head(top_k).iloc[::-1]
    right = acceptor_df.head(top_k).iloc[::-1]
    plt.subplot(1, 2, 1)
    plt.barh(left["token"], left["rollout"])
    plt.title(f"{title} — donor tokens")
    plt.subplot(1, 2, 2)
    plt.barh(right["token"], right["rollout"])
    plt.title(f"{title} — acceptor tokens")
    plt.tight_layout()
    plt.show()
    return donor_df.reset_index(drop=True), acceptor_df.reset_index(drop=True)


def make_target_matrix(result_frames: Dict[str, pd.DataFrame], value_col: str = "mean_abs_attr") -> pd.DataFrame:
    rows = {}
    for target_name, df in result_frames.items():
        rows[target_name] = df.set_index("feature")[value_col]
    return pd.DataFrame(rows).T.fillna(0.0)
