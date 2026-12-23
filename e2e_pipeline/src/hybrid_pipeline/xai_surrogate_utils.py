from __future__ import annotations

import json
import math
import sys
import warnings
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch

warnings.filterwarnings("ignore")

def integrated_gradients(
    forward_fn: torch.nn.Module,
    inputs: torch.Tensor,
    baselines: Optional[torch.Tensor] = None,
    additional_forward_args: Tuple[Any, ...] = (),
    n_steps: int = 24,
    step_chunk_size: Optional[int] = None,
) -> torch.Tensor:
    """Simple, dependency-free Integrated Gradients for dense inputs.

    Supports batched inputs and additional forward args. The forward function must
    return a 1D tensor of shape (batch,) for the given inputs.
    """
    if baselines is None:
        baselines = torch.zeros_like(inputs)
    if baselines.shape != inputs.shape:
        raise ValueError(f"baselines shape {baselines.shape} does not match inputs {inputs.shape}")
    n_steps = max(int(n_steps), 2)
    step_chunk_size = int(step_chunk_size or n_steps)

    delta = inputs - baselines
    total_grad = torch.zeros_like(inputs)
    alphas = torch.linspace(0.0, 1.0, steps=n_steps, device=inputs.device, dtype=inputs.dtype)

    for start in range(0, n_steps, step_chunk_size):
        alpha_chunk = alphas[start:start + step_chunk_size]
        expanded = baselines.unsqueeze(0) + alpha_chunk.view(-1, 1, 1) * delta.unsqueeze(0)
        flat = expanded.reshape(-1, inputs.shape[1]).detach().clone().requires_grad_(True)
        out = forward_fn(flat, *additional_forward_args)
        if out.ndim != 1:
            out = out.reshape(-1)
        grad = torch.autograd.grad(out.sum(), flat, retain_graph=False, create_graph=False)[0]
        grad = grad.view(alpha_chunk.numel(), inputs.shape[0], inputs.shape[1])
        weights = torch.ones(alpha_chunk.numel(), device=grad.device, dtype=grad.dtype)
        if start == 0:
            weights[0] *= 0.5
        if start + step_chunk_size >= n_steps:
            weights[-1] *= 0.5
        total_grad += (grad * weights.view(-1, 1, 1)).sum(dim=0)

    avg_grad = total_grad / float(n_steps - 1)
    return delta * avg_grad


@dataclass
class XAIContext:
    model: torch.nn.Module
    ckpt: Dict[str, Any]
    bundle: Any
    out_df: pd.DataFrame
    feat_cfg: Any
    feature_names: List[str]
    base_feature_names: List[str]
    atom_feature_names: List[str]
    bond_feature_names: List[str]
    y_reg_cols: List[str]
    y_cls_multi_cols: List[str]
    y_cls_bin_cols: List[str]
    device: torch.device
    n_features_per_side: int
    loader_mod: Any
    model_mod: Any


@dataclass
class TargetSpec:
    kind: str  # reg | multi_pred | bin
    name: str
    idx: int


def get_device(device_str: str = "cuda") -> torch.device:
    if str(device_str).lower() == "cpu":
        return torch.device("cpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def maybe_fix_ckpt_path(path: Path) -> Path:
    if path.exists():
        return path
    for alt_name in ("best.pt", "best_joint.pt", "best_cls.pt", "best_reg.pt"):
        alt = path.with_name(alt_name)
        if alt.exists():
            return alt
    raise FileNotFoundError(f"Checkpoint not found: {path}")


def _first_path(paths: Sequence[Path]) -> Path:
    if not paths:
        raise FileNotFoundError("No matching files found.")
    return sorted(paths)[0]


def short_name(x: str) -> str:
    x = str(x)
    x = x.replace("S1_Excitation_Energy", "S1_E")
    x = x.replace("BS_Excitation_Energy", "BS_E")
    x = x.replace("S1_Oscillator_Strength", "S1_Osc")
    x = x.replace("BS_Oscillator_Strength", "BS_Osc")
    x = x.replace("S1_Dominant_Omega", "S1_Omega")
    x = x.replace("BS_Dominant_Omega", "BS_Omega")
    x = x.replace("AB+AB_AA+BB", "Stack_mix")
    x = x.replace("AB+AB+A_AB+AA+B", "A_transfer")
    x = x.replace("AB+AB+B_AB+BB+A", "B_transfer")
    x = x.replace("S1_Character", "S1_char")
    x = x.replace("BS_Character", "BS_char")
    x = x.replace("Oscillator_Strength", "Osc")
    x = x.replace("Excitation_energy", "ExcE")
    x = x.replace("RadiusOfGyration", "Rg")
    x = x.replace("NumHAcceptors", "nHAcc")
    x = x.replace("NumHDonors", "nHDon")
    x = x.replace("NumRotBonds", "nRot")
    x = x.replace("Solvation_energy", "SolvE")
    return x


def feature_side(feature_name: str) -> str:
    return str(feature_name).split("::", 1)[0]


def base_feature_name(feature_name: str) -> str:
    return str(feature_name).split("::", 1)[1]


def base_feature_family(name: str) -> str:
    if name in {"NAtoms", "NBonds", "MolWt", "LogP", "NumRotBonds", "NumHDonors", "NumHAcceptors", "RingCount"}:
        return "Counts / topology"
    if name in {"RadiusOfGyration", "Asphericity", "Prolateness"}:
        return "Global shape (RDKit)"
    if "(QM,vac)" in name and ("S1_" in name or "BS_" in name):
        return "Excited states (vacuum)"
    if "(QM,dcm)" in name and ("S1_" in name or "BS_" in name):
        return "Excited states (solvent)"
    if "(QM,vac)" in name:
        return "Orbital / energetics (vacuum)"
    if "(QM,dcm)" in name:
        return "Orbital / energetics (solvent)"
    return "Other"


def atom_feature_family(name: str) -> str:
    if name in {"atomic_num", "degree", "aromatic", "hybridization"}:
        return "Atom identity / valence"
    if name in {"dist_from_com(RDKit)", "MMFF_alpha", "MMFF_N_i", "MMFF_A_i", "MMFF_G_i", "MMFF_R_ii", "MMFF_partial_charge"}:
        return "Atom MMFF / geometry"
    if "(vac" in name:
        return "Atom QM (vacuum)"
    if "(dcm" in name:
        return "Atom QM (solvent)"
    return "Atom other"


def bond_feature_family(name: str) -> str:
    if name in {"bond_type", "is_aromatic", "is_conjugated", "is_in_ring", "bond_order"}:
        return "Bond topology"
    if name in {"MMFF_kb", "MMFF_r0"}:
        return "Bond MMFF"
    if "QM(" in name:
        return "Bond QM"
    return "Bond other"


def loader_sequence(ctx: XAIContext, split_name: str = "holdout") -> List[Any]:
    split_name = split_name.lower()
    if split_name == "train":
        return [ctx.bundle.train_loader]
    if split_name == "val":
        return [ctx.bundle.val_loader]
    if split_name == "test":
        return [ctx.bundle.test_loader]
    if split_name == "holdout":
        return [ctx.bundle.val_loader, ctx.bundle.test_loader]
    raise ValueError(f"Unknown split_name={split_name}")


def move_batch(ctx: XAIContext, batch: Dict[str, Any], device: Optional[torch.device] = None) -> Dict[str, Any]:
    keep = {k: batch[k] for k in ("x", "A", "B", "y_reg", "y_cls_multi", "y_cls_bin", "pair_idx") if k in batch}
    return ctx.loader_mod.to_device(keep, device or ctx.device)


def row_normalize(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy().astype(float)
    denom = out.sum(axis=1).replace(0.0, 1.0)
    return out.div(denom, axis=0)


def extract_feature_names(loader_mod: Any, monomer_dir: Path) -> Tuple[List[str], List[str], List[str], List[str]]:
    molinfo_path = _first_path(list(Path(monomer_dir).glob("AMol-*-molinfo-fin.dat")))
    atominfo_path = _first_path(list(Path(monomer_dir).glob("AMol-*-atominfo-fin.dat")))
    bondinfo_path = _first_path(list(Path(monomer_dir).glob("AMol-*-bondinfo-fin.dat")))

    mol_cols = loader_mod._extract_header_colnames(molinfo_path)
    atom_cols = loader_mod._extract_header_colnames(atominfo_path)
    bond_cols = loader_mod._extract_header_colnames(bondinfo_path)

    base_feature_names = [c for c in mol_cols if c != "MolIdx"]
    atom_feature_names = [c for c in atom_cols if c != "idx"]
    bond_feature_names = [c for c in bond_cols if c not in {"idx", "atom1", "atom2"}]

    pair_feature_names = [f"A::{c}" for c in base_feature_names] + [f"B::{c}" for c in base_feature_names]
    return pair_feature_names, base_feature_names, atom_feature_names, bond_feature_names


class TargetForward(torch.nn.Module):
    def __init__(self, model: torch.nn.Module, spec: TargetSpec):
        super().__init__()
        self.model = model
        self.spec = spec

    @staticmethod
    def _repeat_graph_batch(g: Optional[Dict[str, torch.Tensor]], repeat_factor: int) -> Optional[Dict[str, torch.Tensor]]:
        if g is None or repeat_factor == 1:
            return g

        x = g["x"]
        edge_index = g["edge_index"]
        edge_attr = g["edge_attr"]
        batch = g["batch"]
        ptr = g["ptr"]

        num_graphs = int(ptr.numel() - 1)
        num_nodes = int(x.size(0))

        xs: List[torch.Tensor] = []
        edge_indices: List[torch.Tensor] = []
        edge_attrs: List[torch.Tensor] = []
        batches: List[torch.Tensor] = []
        ptrs = [0]

        for r in range(repeat_factor):
            node_offset = r * num_nodes
            graph_offset = r * num_graphs
            xs.append(x)
            edge_indices.append(edge_index + node_offset)
            edge_attrs.append(edge_attr)
            batches.append(batch + graph_offset)
            ptrs.extend((ptr[1:] + node_offset).tolist())

        return {
            "x": torch.cat(xs, dim=0),
            "edge_index": torch.cat(edge_indices, dim=1),
            "edge_attr": torch.cat(edge_attrs, dim=0),
            "batch": torch.cat(batches, dim=0),
            "ptr": torch.tensor(ptrs, dtype=ptr.dtype, device=ptr.device),
        }

    def forward(self, x: torch.Tensor, A: Optional[Dict[str, torch.Tensor]] = None, B: Optional[Dict[str, torch.Tensor]] = None) -> torch.Tensor:
        if A is not None and B is not None:
            graph_bs = int(A["ptr"].numel() - 1)
            x_bs = int(x.size(0))
            if graph_bs <= 0 or x_bs % graph_bs != 0:
                raise RuntimeError(f"IG-expanded x batch ({x_bs}) is not divisible by graph batch ({graph_bs}).")
            repeat_factor = x_bs // graph_bs
            if repeat_factor > 1:
                A = self._repeat_graph_batch(A, repeat_factor)
                B = self._repeat_graph_batch(B, repeat_factor)

        out = self.model(x, A, B)
        if self.spec.kind == "reg":
            return out["y_reg"][:, self.spec.idx]
        if self.spec.kind == "multi_pred":
            logits = out["y_cls_multi_logits"][:, self.spec.idx, :]
            pred = logits.argmax(dim=-1, keepdim=True)
            return logits.gather(1, pred).squeeze(1)
        if self.spec.kind == "bin":
            return out["y_cls_bin_logits"][:, self.spec.idx]
        raise ValueError(f"Unsupported target kind: {self.spec.kind}")


def build_target_specs(ctx: XAIContext) -> List[TargetSpec]:
    specs: List[TargetSpec] = []
    for i, name in enumerate(ctx.y_reg_cols):
        specs.append(TargetSpec("reg", name, i))
    for i, name in enumerate(ctx.y_cls_multi_cols):
        specs.append(TargetSpec("multi_pred", name, i))
    for i, name in enumerate(ctx.y_cls_bin_cols):
        specs.append(TargetSpec("bin", name, i))
    return specs


def get_multiclass_targets(y_cls_multi: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    y0 = (y_cls_multi[:, 0] - 1).clamp(0, 3)
    y1 = (y_cls_multi[:, 1] - 1).clamp(0, 3)
    return y0, y1


def load_xai_context(
    codes_dir: Path,
    monomer_dir: Path,
    output_path: Path,
    ckpt_path: Path,
    split: str,
    val_frac: float,
    test_frac: float,
    seed: int,
    batch_size: int,
    num_workers: int,
    device: torch.device,
) -> XAIContext:
    codes_dir = Path(codes_dir)
    monomer_dir = Path(monomer_dir)
    output_path = Path(output_path)
    ckpt_path = maybe_fix_ckpt_path(Path(ckpt_path))

    if str(codes_dir) not in sys.path:
        sys.path.insert(0, str(codes_dir))

    import loader as loader_mod  # type: ignore
    try:
        from models import pair_ft_transformer_dual as model_mod  # type: ignore
    except Exception:
        import pair_ft_transformer_dual as model_mod  # type: ignore

    data_cfg = loader_mod.DataConfig(
        monomer_dir=monomer_dir,
        output_path=output_path,
        device=torch.device("cpu"),
        dtype=torch.float32,
    )
    feat_cfg = loader_mod.FeatureConfig(drop_molidx=True, add_diff=False, add_absdiff=False, add_prod=False)

    bundle = loader_mod.make_loaders(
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
        standardize_graph=True,
        mode="hybrid",
    )

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model_cfg = model_mod.PairFTTransformerConfig(**ckpt["model_cfg"])
    model = model_mod.PairFTTransformer(model_cfg)
    model.load_state_dict(ckpt["state_dict"], strict=True)
    model.to(device)
    model.eval()

    out_df = loader_mod.load_output_df(output_path)
    y_reg_cols, y_cls_multi_cols, y_cls_bin_cols = loader_mod.target_columns(out_df)
    feature_names, base_feature_names, atom_feature_names, bond_feature_names = extract_feature_names(loader_mod, monomer_dir)

    return XAIContext(
        model=model,
        ckpt=ckpt,
        bundle=bundle,
        out_df=out_df,
        feat_cfg=feat_cfg,
        feature_names=feature_names,
        base_feature_names=base_feature_names,
        atom_feature_names=atom_feature_names,
        bond_feature_names=bond_feature_names,
        y_reg_cols=y_reg_cols,
        y_cls_multi_cols=y_cls_multi_cols,
        y_cls_bin_cols=y_cls_bin_cols,
        device=device,
        n_features_per_side=len(base_feature_names),
        loader_mod=loader_mod,
        model_mod=model_mod,
    )


def output_matrix(ctx: XAIContext, out: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, List[str]]:
    cols: List[torch.Tensor] = []
    names: List[str] = []
    for i, name in enumerate(ctx.y_reg_cols):
        cols.append(out["y_reg"][:, i])
        names.append(name)
    multi_probs = torch.softmax(out["y_cls_multi_logits"], dim=-1)
    for i, name in enumerate(ctx.y_cls_multi_cols):
        cols.append(multi_probs[:, i, :].max(dim=-1).values)
        names.append(f"{name}__pred_conf")
    bin_probs = torch.sigmoid(out["y_cls_bin_logits"])
    for i, name in enumerate(ctx.y_cls_bin_cols):
        cols.append(bin_probs[:, i])
        names.append(name)
    return torch.stack(cols, dim=1), names


def composite_error(ctx: XAIContext, out: Dict[str, torch.Tensor], batch: Dict[str, torch.Tensor]) -> torch.Tensor:
    reg_err = (out["y_reg"] - batch["y_reg"]).abs().mean(dim=1)
    y0, y1 = get_multiclass_targets(batch["y_cls_multi"])
    pred_multi = out["y_cls_multi_logits"].argmax(dim=-1)
    multi_err = ((pred_multi[:, 0] != y0).float() + (pred_multi[:, 1] != y1).float()) / 2.0
    pred_bin = (torch.sigmoid(out["y_cls_bin_logits"]) >= 0.5).float()
    bin_err = (pred_bin != batch["y_cls_bin"]).float().mean(dim=1)
    return reg_err + multi_err + bin_err


def encode_shared(ctx: XAIContext, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
    model = ctx.model
    h_tab = model._encode_tabular(batch["x"])
    if getattr(model, "use_graph_branch", False) and ("A" in batch) and ("B" in batch):
        h_graph = model._encode_graph_pair(batch["A"], batch["B"])
        return model.mm_fusion(h_tab, h_graph)
    return h_tab


def clone_graph(g: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    out: Dict[str, torch.Tensor] = {}
    for k, v in g.items():
        out[k] = v.clone() if torch.is_tensor(v) else v
    return out


def zero_side(x: torch.Tensor, side: str, n_features_per_side: int) -> torch.Tensor:
    x2 = x.clone()
    if side.upper() == "A":
        x2[:, :n_features_per_side] = 0.0
    elif side.upper() == "B":
        x2[:, n_features_per_side : 2 * n_features_per_side] = 0.0
    else:
        raise ValueError("side must be 'A' or 'B'")
    return x2


def mask_graph_feature_group(g: Dict[str, torch.Tensor], feature_idx: Sequence[int], kind: str = "node") -> Dict[str, torch.Tensor]:
    g2 = clone_graph(g)
    if kind == "node":
        g2["x"][:, list(feature_idx)] = 0.0
    elif kind == "edge":
        if g2["edge_attr"].numel() > 0 and len(feature_idx) > 0:
            g2["edge_attr"][:, list(feature_idx)] = 0.0
    else:
        raise ValueError("kind must be 'node' or 'edge'")
    return g2


def atom_group_indices(ctx: XAIContext) -> Dict[str, List[int]]:
    groups: Dict[str, List[int]] = {}
    for i, name in enumerate(ctx.atom_feature_names):
        groups.setdefault(atom_feature_family(name), []).append(i)
    return groups


def bond_group_indices(ctx: XAIContext) -> Dict[str, List[int]]:
    groups: Dict[str, List[int]] = {}
    for i, name in enumerate(ctx.bond_feature_names):
        groups.setdefault(bond_feature_family(name), []).append(i)
    return groups


def compute_global_ig(ctx: XAIContext, split_name: str = "holdout", ig_steps: int = 24, max_batches: Optional[int] = None) -> pd.DataFrame:
    loaders = loader_sequence(ctx, split_name)
    records: List[Dict[str, Any]] = []
    for spec in build_target_specs(ctx):
        fw = TargetForward(ctx.model, spec).to(ctx.device)
        abs_sum = torch.zeros(len(ctx.feature_names), device=ctx.device)
        signed_sum = torch.zeros(len(ctx.feature_names), device=ctx.device)
        n_seen = 0
        batch_counter = 0
        for loader_ in loaders:
            for batch in loader_:
                if max_batches is not None and batch_counter >= max_batches:
                    break
                batch_counter += 1
                batch_t = move_batch(ctx, batch, ctx.device)
                x = batch_t["x"].detach().clone().requires_grad_(True)
                baselines = torch.zeros_like(x)
                attrs = integrated_gradients(
                    fw,
                    x,
                    baselines=baselines,
                    additional_forward_args=(batch_t.get("A"), batch_t.get("B")),
                    n_steps=ig_steps,
                    step_chunk_size=min(8, ig_steps),
                )
                abs_sum += attrs.abs().sum(dim=0)
                signed_sum += attrs.sum(dim=0)
                n_seen += x.shape[0]
            if max_batches is not None and batch_counter >= max_batches:
                break
        mean_abs = (abs_sum / max(1, n_seen)).detach().cpu().numpy()
        mean_signed = (signed_sum / max(1, n_seen)).detach().cpu().numpy()
        for feature_name, ma, ms in zip(ctx.feature_names, mean_abs, mean_signed):
            base = base_feature_name(feature_name)
            records.append({
                "target_name": spec.name,
                "target_kind": spec.kind,
                "feature": feature_name,
                "side": feature_side(feature_name),
                "base_feature": base,
                "family": base_feature_family(base),
                "mean_abs_attr": float(ma),
                "mean_signed_attr": float(ms),
            })
    return pd.DataFrame.from_records(records)


def run_multimodal_audit(ctx: XAIContext, split_name: str = "holdout", max_batches: Optional[int] = None) -> pd.DataFrame:
    loaders = loader_sequence(ctx, split_name)
    atom_groups = atom_group_indices(ctx)
    bond_groups = bond_group_indices(ctx)

    group_builders = {
        "remove graph branch": lambda batch: ctx.model(batch["x"], None, None),
        "tabular signal -> mean baseline": lambda batch: ctx.model(torch.zeros_like(batch["x"]), batch["A"], batch["B"]),
        "mask A descriptors": lambda batch: ctx.model(zero_side(batch["x"], "A", ctx.n_features_per_side), batch["A"], batch["B"]),
        "mask B descriptors": lambda batch: ctx.model(zero_side(batch["x"], "B", ctx.n_features_per_side), batch["A"], batch["B"]),
    }
    for group_name, idxs in atom_groups.items():
        group_builders[f"{group_name} (nodes)"] = (
            lambda batch, idxs=idxs: ctx.model(batch["x"], mask_graph_feature_group(batch["A"], idxs, kind="node"), mask_graph_feature_group(batch["B"], idxs, kind="node"))
        )
    for group_name, idxs in bond_groups.items():
        group_builders[f"{group_name} (edges)"] = (
            lambda batch, idxs=idxs: ctx.model(batch["x"], mask_graph_feature_group(batch["A"], idxs, kind="edge"), mask_graph_feature_group(batch["B"], idxs, kind="edge"))
        )

    acc: Dict[str, Dict[str, Any]] = {}
    names_ref: Optional[List[str]] = None
    batch_counter = 0

    for loader_ in loaders:
        for batch in loader_:
            if max_batches is not None and batch_counter >= max_batches:
                break
            batch_counter += 1
            batch_t = move_batch(ctx, batch, ctx.device)
            with torch.no_grad():
                full_out = ctx.model(batch_t["x"], batch_t["A"], batch_t["B"])
                full_mat, names = output_matrix(ctx, full_out)
                names_ref = names
                for group_name, builder in group_builders.items():
                    pert_out = builder(batch_t)
                    pert_mat, _ = output_matrix(ctx, pert_out)
                    delta = (full_mat - pert_mat).abs().sum(dim=0).detach().cpu().numpy()
                    if group_name not in acc:
                        acc[group_name] = {"sum_delta": np.zeros_like(delta, dtype=np.float64), "n": 0}
                    acc[group_name]["sum_delta"] += delta
                    acc[group_name]["n"] += full_mat.shape[0]
        if max_batches is not None and batch_counter >= max_batches:
            break

    rows: List[Dict[str, Any]] = []
    for group_name, payload in acc.items():
        mean_delta = payload["sum_delta"] / max(1, payload["n"])
        for target_name, val in zip(names_ref or [], mean_delta):
            rows.append({"audit_group": group_name, "target_name": target_name, "mean_abs_prediction_delta": float(val)})
    return pd.DataFrame(rows)


@torch.no_grad()
def collect_raw_feature_column(ctx: XAIContext, feature_idx: int, split_name: str = "holdout") -> np.ndarray:
    vals: List[np.ndarray] = []
    for loader_ in loader_sequence(ctx, split_name):
        for batch in loader_:
            x_std = batch["x"]
            x_raw = ctx.bundle.x_scaler.inverse_transform(x_std)
            vals.append(x_raw[:, feature_idx].cpu().numpy())
    return np.concatenate(vals, axis=0)


@torch.no_grad()
def compute_ale_1d(ctx: XAIContext, feature_idx: int, target_name: str, split_name: str = "holdout", n_bins: int = 12) -> pd.DataFrame:
    if target_name not in ctx.y_reg_cols:
        raise ValueError("ALE is implemented here for regression outputs only.")
    target_idx = ctx.y_reg_cols.index(target_name)
    fw = TargetForward(ctx.model, TargetSpec("reg", target_name, target_idx)).to(ctx.device)
    raw_vals = collect_raw_feature_column(ctx, feature_idx=feature_idx, split_name=split_name)
    edges = np.unique(np.quantile(raw_vals, np.linspace(0.0, 1.0, n_bins + 1)))
    if len(edges) < 3:
        raise ValueError(f"Feature {ctx.feature_names[feature_idx]} does not have enough variability for ALE.")
    n_bins_eff = len(edges) - 1
    delta_sum = np.zeros(n_bins_eff, dtype=np.float64)
    count = np.zeros(n_bins_eff, dtype=np.int64)
    for loader_ in loader_sequence(ctx, split_name):
        for batch in loader_:
            batch_t = move_batch(ctx, batch, ctx.device)
            x_std = batch_t["x"]
            x_raw = ctx.bundle.x_scaler.inverse_transform(x_std)
            feature_vals = x_raw[:, feature_idx].detach().cpu().numpy()
            bin_idx = np.digitize(feature_vals, edges[1:-1], right=False)
            lo = torch.as_tensor(edges[bin_idx], device=ctx.device, dtype=x_raw.dtype)
            hi = torch.as_tensor(edges[bin_idx + 1], device=ctx.device, dtype=x_raw.dtype)
            x_lo = x_raw.clone(); x_hi = x_raw.clone()
            x_lo[:, feature_idx] = lo; x_hi[:, feature_idx] = hi
            x_lo_std = ctx.bundle.x_scaler.transform(x_lo)
            x_hi_std = ctx.bundle.x_scaler.transform(x_hi)
            y_lo = fw(x_lo_std, batch_t["A"], batch_t["B"]).detach().cpu().numpy()
            y_hi = fw(x_hi_std, batch_t["A"], batch_t["B"]).detach().cpu().numpy()
            diff = y_hi - y_lo
            for b in range(n_bins_eff):
                mask = bin_idx == b
                if np.any(mask):
                    delta_sum[b] += diff[mask].sum()
                    count[b] += int(mask.sum())
    avg_delta = delta_sum / np.maximum(count, 1)
    ale = np.cumsum(avg_delta)
    ale = ale - np.average(ale, weights=np.maximum(count, 1))
    mids = 0.5 * (edges[:-1] + edges[1:])
    return pd.DataFrame({
        "feature": ctx.feature_names[feature_idx],
        "base_feature": base_feature_name(ctx.feature_names[feature_idx]),
        "target_name": target_name,
        "bin_left": edges[:-1],
        "bin_right": edges[1:],
        "bin_mid": mids,
        "ale": ale,
        "count": count,
    })


def pca_2d(X: np.ndarray) -> np.ndarray:
    Xc = X - X.mean(axis=0, keepdims=True)
    _, _, Vt = np.linalg.svd(Xc, full_matrices=False)
    return Xc @ Vt[:2].T


def simple_kmeans(X: np.ndarray, k: int, seed: int = 123, n_iter: int = 50) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    centers = X[rng.choice(len(X), size=k, replace=False)].copy()
    for _ in range(n_iter):
        dist = ((X[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
        assign = dist.argmin(axis=1)
        new_centers = centers.copy()
        for j in range(k):
            mask = assign == j
            if np.any(mask):
                new_centers[j] = X[mask].mean(axis=0)
        if np.allclose(new_centers, centers):
            centers = new_centers
            break
        centers = new_centers
    dist = ((X[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
    assign = dist.argmin(axis=1)
    return assign, centers


@torch.no_grad()
def build_regime_map(ctx: XAIContext, split_name: str = "holdout", n_clusters: int = 6, max_batches: Optional[int] = None, seed: int = 123) -> Tuple[pd.DataFrame, pd.DataFrame]:
    rows: List[Dict[str, Any]] = []
    batch_counter = 0
    for loader_ in loader_sequence(ctx, split_name):
        for batch in loader_:
            if max_batches is not None and batch_counter >= max_batches:
                break
            batch_counter += 1
            batch_t = move_batch(ctx, batch, ctx.device)
            out = ctx.model(batch_t["x"], batch_t["A"], batch_t["B"])
            emb = encode_shared(ctx, batch_t).detach().cpu().numpy()
            err = composite_error(ctx, out, batch_t).detach().cpu().numpy()
            reg_pred = out["y_reg"].detach().cpu().numpy()
            reg_true = batch_t["y_reg"].detach().cpu().numpy()
            multi_pred = out["y_cls_multi_logits"].argmax(dim=-1).detach().cpu().numpy()
            y0, y1 = get_multiclass_targets(batch_t["y_cls_multi"])
            multi_true = torch.stack([y0, y1], dim=1).detach().cpu().numpy()
            bin_pred = (torch.sigmoid(out["y_cls_bin_logits"]) >= 0.5).float().detach().cpu().numpy()
            bin_true = batch_t["y_cls_bin"].detach().cpu().numpy()
            pair_idx = batch_t["pair_idx"].detach().cpu().numpy()
            x_raw = ctx.bundle.x_scaler.inverse_transform(batch_t["x"]).detach().cpu().numpy()
            for i in range(emb.shape[0]):
                row: Dict[str, Any] = {"pair_A_idx": int(pair_idx[i, 0]), "pair_B_idx": int(pair_idx[i, 1]), "composite_error": float(err[i]), "embedding": emb[i], "x_raw": x_raw[i]}
                for j, name in enumerate(ctx.y_reg_cols):
                    row[f"pred::{name}"] = float(reg_pred[i, j]); row[f"true::{name}"] = float(reg_true[i, j])
                for j, name in enumerate(ctx.y_cls_multi_cols):
                    row[f"pred::{name}"] = int(multi_pred[i, j]); row[f"true::{name}"] = int(multi_true[i, j])
                for j, name in enumerate(ctx.y_cls_bin_cols):
                    row[f"pred::{name}"] = int(bin_pred[i, j]); row[f"true::{name}"] = int(bin_true[i, j])
                rows.append(row)
        if max_batches is not None and batch_counter >= max_batches:
            break
    df = pd.DataFrame(rows)
    emb = np.stack(df["embedding"].to_list(), axis=0)
    coords = pca_2d(emb)
    df["pc1"] = coords[:, 0]
    df["pc2"] = coords[:, 1]
    assign, centers = simple_kmeans(emb, k=n_clusters, seed=seed)
    df["cluster"] = assign
    exemplar_rows: List[Dict[str, Any]] = []
    for c in range(n_clusters):
        sub = df[df["cluster"] == c].copy()
        if sub.empty:
            continue
        sub_emb = np.stack(sub["embedding"].to_list(), axis=0)
        center = centers[c]
        proto_local = np.argmin(((sub_emb - center[None, :]) ** 2).sum(axis=1))
        crit_local = sub["composite_error"].to_numpy().argmax()
        proto = sub.iloc[int(proto_local)]
        crit = sub.iloc[int(crit_local)]
        for role, ex in [("prototype", proto), ("criticism", crit)]:
            exemplar_rows.append({
                "cluster": int(c), "role": role,
                "pair_A_idx": int(ex["pair_A_idx"]), "pair_B_idx": int(ex["pair_B_idx"]),
                "pc1": float(ex["pc1"]), "pc2": float(ex["pc2"]),
                "composite_error": float(ex["composite_error"]),
            })
    exemplars = pd.DataFrame(exemplar_rows)
    return df, exemplars


def make_single_pair_batch(ctx: XAIContext, monomer_a: int, monomer_b: int) -> Dict[str, Any]:
    monomers = ctx.bundle.train_loader.dataset.monomers
    x_raw = ctx.loader_mod.build_pair_features(monomers.molinfo[int(monomer_a)], monomers.molinfo[int(monomer_b)], ctx.feat_cfg).to(torch.float32)
    x = ctx.bundle.x_scaler.transform(x_raw.unsqueeze(0)) if ctx.bundle.x_scaler is not None else x_raw.unsqueeze(0)

    A_raw = {"x": monomers.atom_x[int(monomer_a)].to(torch.float32), "edge_index": monomers.edge_index[int(monomer_a)], "edge_attr": monomers.edge_attr[int(monomer_a)].to(torch.float32)}
    B_raw = {"x": monomers.atom_x[int(monomer_b)].to(torch.float32), "edge_index": monomers.edge_index[int(monomer_b)], "edge_attr": monomers.edge_attr[int(monomer_b)].to(torch.float32)}
    A_std = ctx.loader_mod._maybe_standardize_graph(A_raw, ctx.bundle.node_scaler, ctx.bundle.edge_scaler)
    B_std = ctx.loader_mod._maybe_standardize_graph(B_raw, ctx.bundle.node_scaler, ctx.bundle.edge_scaler)
    A = ctx.loader_mod.graph_pair_collate([{"A": A_std, "B": B_std, "x": x.squeeze(0), "y_reg": torch.zeros(len(ctx.y_reg_cols)), "y_cls_multi": torch.zeros(len(ctx.y_cls_multi_cols), dtype=torch.long), "y_cls_bin": torch.zeros(len(ctx.y_cls_bin_cols)), "pair_idx": torch.tensor([monomer_a, monomer_b])}])["A"]
    B = ctx.loader_mod.graph_pair_collate([{"A": A_std, "B": B_std, "x": x.squeeze(0), "y_reg": torch.zeros(len(ctx.y_reg_cols)), "y_cls_multi": torch.zeros(len(ctx.y_cls_multi_cols), dtype=torch.long), "y_cls_bin": torch.zeros(len(ctx.y_cls_bin_cols)), "pair_idx": torch.tensor([monomer_a, monomer_b])}])["B"]
    batch = {"x": x, "A": A, "B": B, "pair_idx": torch.tensor([[monomer_a, monomer_b]], dtype=torch.long)}
    return move_batch(ctx, batch, ctx.device)


def sample_batch_from_row(ctx: XAIContext, row_idx: int) -> Dict[str, Any]:
    row = ctx.out_df.iloc[int(row_idx)]
    return make_single_pair_batch(ctx, int(row["Mol_A_idx"]), int(row["Mol_B_idx"]))


def inverse_transform_reg(ctx: XAIContext, y_reg: torch.Tensor) -> torch.Tensor:
    if ctx.bundle.y_scaler is None:
        return y_reg
    return ctx.bundle.y_scaler.inverse_transform(y_reg)


def _set_dropout_train_only(model: torch.nn.Module, enabled: bool) -> None:
    for module in model.modules():
        if isinstance(module, (torch.nn.Dropout, torch.nn.Dropout1d, torch.nn.Dropout2d, torch.nn.Dropout3d)):
            module.train(enabled)


def predict_with_uncertainty(ctx: XAIContext, batch: Dict[str, Any], mc_dropout_passes: int = 0) -> Dict[str, Any]:
    ctx.model.eval()
    with torch.no_grad():
        out = ctx.model(batch["x"], batch["A"], batch["B"])
    reg = inverse_transform_reg(ctx, out["y_reg"]).squeeze(0).detach().cpu().numpy()
    multi_probs = torch.softmax(out["y_cls_multi_logits"], dim=-1).squeeze(0).detach().cpu().numpy()
    bin_probs = torch.sigmoid(out["y_cls_bin_logits"]).squeeze(0).detach().cpu().numpy()
    result: Dict[str, Any] = {
        "regression": [{"target": name, "value": float(val)} for name, val in zip(ctx.y_reg_cols, reg)],
        "multiclass": [
            {
                "target": name,
                "predicted_class": int(np.argmax(probs) + 1),
                "class_probabilities": {str(i + 1): float(p) for i, p in enumerate(probs)},
                "confidence": float(np.max(probs)),
            }
            for name, probs in zip(ctx.y_cls_multi_cols, multi_probs)
        ],
        "binary": [
            {"target": name, "probability": float(p), "predicted_label": int(p >= 0.5)}
            for name, p in zip(ctx.y_cls_bin_cols, bin_probs)
        ],
    }
    if mc_dropout_passes and mc_dropout_passes > 1:
        _set_dropout_train_only(ctx.model, True)
        reg_samples: List[np.ndarray] = []
        multi_samples: List[np.ndarray] = []
        bin_samples: List[np.ndarray] = []
        for _ in range(int(mc_dropout_passes)):
            with torch.no_grad():
                o = ctx.model(batch["x"], batch["A"], batch["B"])
            reg_samples.append(inverse_transform_reg(ctx, o["y_reg"]).squeeze(0).detach().cpu().numpy())
            multi_samples.append(torch.softmax(o["y_cls_multi_logits"], dim=-1).squeeze(0).detach().cpu().numpy())
            bin_samples.append(torch.sigmoid(o["y_cls_bin_logits"]).squeeze(0).detach().cpu().numpy())
        _set_dropout_train_only(ctx.model, False)
        reg_std = np.std(np.stack(reg_samples, axis=0), axis=0)
        multi_entropy = []
        for probs in np.mean(np.stack(multi_samples, axis=0), axis=0):
            ent = float(-(probs * np.log(np.clip(probs, 1e-12, 1.0))).sum())
            multi_entropy.append(ent)
        bin_std = np.std(np.stack(bin_samples, axis=0), axis=0)
        result["uncertainty"] = {
            "regression_std": [{"target": name, "std": float(v)} for name, v in zip(ctx.y_reg_cols, reg_std)],
            "multiclass_entropy": [{"target": name, "entropy": float(v)} for name, v in zip(ctx.y_cls_multi_cols, multi_entropy)],
            "binary_std": [{"target": name, "std": float(v)} for name, v in zip(ctx.y_cls_bin_cols, bin_std)],
            "method": f"mc_dropout_{mc_dropout_passes}",
        }
    else:
        result["uncertainty"] = {"method": "not_computed"}
    return result


def compute_local_tabular_ig(ctx: XAIContext, batch: Dict[str, Any], ig_steps: int = 64, top_k: int = 10) -> Dict[str, Any]:
    raw_x = ctx.bundle.x_scaler.inverse_transform(batch["x"]).detach().cpu().numpy()[0] if ctx.bundle.x_scaler is not None else batch["x"].detach().cpu().numpy()[0]
    out: Dict[str, Any] = {}
    for spec in build_target_specs(ctx):
        fw = TargetForward(ctx.model, spec).to(ctx.device)
        x = batch["x"].detach().clone().requires_grad_(True)
        attrs = integrated_gradients(
            fw,
            x,
            baselines=torch.zeros_like(x),
            additional_forward_args=(batch["A"], batch["B"]),
            n_steps=ig_steps,
            step_chunk_size=min(8, ig_steps),
        )
        arr = attrs.squeeze(0).detach().cpu().numpy()
        rank = np.argsort(np.abs(arr))[::-1][:top_k]
        items: List[Dict[str, Any]] = []
        for idx in rank:
            feat = ctx.feature_names[int(idx)]
            items.append({
                "feature": feat,
                "side": feature_side(feat),
                "base_feature": base_feature_name(feat),
                "family": base_feature_family(base_feature_name(feat)),
                "attribution": float(arr[idx]),
                "abs_attribution": float(abs(arr[idx])),
                "raw_value": float(raw_x[idx]),
            })
        out[spec.name] = {"target_kind": spec.kind, "top_features": items}
    return out


def _graph_with_grads(g: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    gg = clone_graph(g)
    gg["x"] = gg["x"].detach().clone().requires_grad_(True)
    if gg["edge_attr"].numel() > 0:
        gg["edge_attr"] = gg["edge_attr"].detach().clone().requires_grad_(True)
    else:
        gg["edge_attr"] = gg["edge_attr"].detach().clone()
    return gg


def compute_local_graph_saliency(ctx: XAIContext, batch: Dict[str, Any], top_k_nodes: int = 8, top_k_edges: int = 8) -> Dict[str, Any]:
    atom_groups = atom_group_indices(ctx)
    bond_groups = bond_group_indices(ctx)
    results: Dict[str, Any] = {}
    for spec in build_target_specs(ctx):
        fw = TargetForward(ctx.model, spec).to(ctx.device)
        x = batch["x"].detach().clone()
        A = _graph_with_grads(batch["A"])
        B = _graph_with_grads(batch["B"])
        ctx.model.zero_grad(set_to_none=True)
        score = fw(x, A, B).sum()
        score.backward()

        target_payload: Dict[str, Any] = {}
        for side_name, graph in (("A", A), ("B", B)):
            node_grad = (graph["x"].grad * graph["x"]).detach().abs().sum(dim=1).cpu().numpy()
            node_order = np.argsort(node_grad)[::-1][: min(top_k_nodes, len(node_grad))]
            node_items = [{"node_index": int(i), "importance": float(node_grad[i])} for i in node_order]
            family_items = []
            for fam, idxs in atom_groups.items():
                fam_score = (graph["x"].grad[:, idxs] * graph["x"][:, idxs]).detach().abs().sum().item()
                family_items.append({"family": fam, "importance": float(fam_score)})
            family_items = sorted(family_items, key=lambda z: z["importance"], reverse=True)

            edge_items: List[Dict[str, Any]] = []
            bond_family_items: List[Dict[str, Any]] = []
            if graph["edge_attr"].numel() > 0 and graph["edge_attr"].grad is not None:
                edge_grad = (graph["edge_attr"].grad * graph["edge_attr"]).detach().abs().sum(dim=1).cpu().numpy()
                edge_index = graph["edge_index"].detach().cpu().numpy()
                edge_order = np.argsort(edge_grad)[::-1][: min(top_k_edges, len(edge_grad))]
                edge_items = [
                    {"edge_index": int(i), "src": int(edge_index[0, i]), "dst": int(edge_index[1, i]), "importance": float(edge_grad[i])}
                    for i in edge_order
                ]
                for fam, idxs in bond_groups.items():
                    fam_score = (graph["edge_attr"].grad[:, idxs] * graph["edge_attr"][:, idxs]).detach().abs().sum().item() if len(idxs) > 0 else 0.0
                    bond_family_items.append({"family": fam, "importance": float(fam_score)})
                bond_family_items = sorted(bond_family_items, key=lambda z: z["importance"], reverse=True)
            target_payload[side_name] = {
                "top_nodes": node_items,
                "node_family_importance": family_items,
                "top_edges": edge_items,
                "edge_family_importance": bond_family_items,
            }
        results[spec.name] = {"target_kind": spec.kind, "graphs": target_payload}
    return results


def compute_local_branch_reliance(ctx: XAIContext, batch: Dict[str, Any]) -> Dict[str, Any]:
    results: Dict[str, Any] = {}
    for spec in build_target_specs(ctx):
        fw = TargetForward(ctx.model, spec).to(ctx.device)
        with torch.no_grad():
            full = float(fw(batch["x"], batch["A"], batch["B"]).item())
            no_graph = float(fw(batch["x"], None, None).item())
            no_tab = float(fw(torch.zeros_like(batch["x"]), batch["A"], batch["B"]).item())
            no_A = float(fw(zero_side(batch["x"], "A", ctx.n_features_per_side), batch["A"], batch["B"]).item())
            no_B = float(fw(zero_side(batch["x"], "B", ctx.n_features_per_side), batch["A"], batch["B"]).item())
        results[spec.name] = {
            "target_kind": spec.kind,
            "full_score": full,
            "delta_remove_graph": abs(full - no_graph),
            "delta_remove_tabular": abs(full - no_tab),
            "delta_mask_A_descriptors": abs(full - no_A),
            "delta_mask_B_descriptors": abs(full - no_B),
        }
    return results


def build_train_embedding_index(ctx: XAIContext, max_batches: Optional[int] = None) -> Dict[str, Any]:
    embeds: List[np.ndarray] = []
    pair_idx_rows: List[np.ndarray] = []
    batch_counter = 0
    for batch in loader_sequence(ctx, "train"):
        for item in batch:
            if max_batches is not None and batch_counter >= max_batches:
                break
            batch_counter += 1
            batch_t = move_batch(ctx, item, ctx.device)
            z = encode_shared(ctx, batch_t).detach().cpu().numpy()
            embeds.append(z)
            pair_idx_rows.append(batch_t["pair_idx"].detach().cpu().numpy())
        if max_batches is not None and batch_counter >= max_batches:
            break
    emb = np.concatenate(embeds, axis=0)
    pair_idx = np.concatenate(pair_idx_rows, axis=0)
    return {"embedding": emb, "pair_idx": pair_idx}


def compute_neighbor_support(ctx: XAIContext, batch: Dict[str, Any], train_index: Optional[Dict[str, Any]] = None, k: int = 5) -> Dict[str, Any]:
    if train_index is None:
        train_index = build_train_embedding_index(ctx)
    z = encode_shared(ctx, batch).detach().cpu().numpy()[0]
    train_z = train_index["embedding"]
    d = np.sqrt(((train_z - z[None, :]) ** 2).sum(axis=1))
    order = np.argsort(d)[:k]
    nearest = []
    for idx in order:
        a, b = train_index["pair_idx"][idx]
        nearest.append({"rank": int(len(nearest) + 1), "pair_A_idx": int(a), "pair_B_idx": int(b), "distance": float(d[idx])})
    med = float(np.median(d))
    q90 = float(np.quantile(d, 0.90))
    return {
        "nearest_examples": nearest,
        "distance_summary": {"nearest_distance": float(d[order[0]]), "median_distance": med, "q90_distance": q90},
        "ood_score": float(d[order[0]] / max(med, 1e-8)),
        "method": "latent_knn_euclidean",
    }


def make_global_background_payload(
    ctx: XAIContext,
    feature_attr_df: pd.DataFrame,
    audit_df: pd.DataFrame,
    ale_df: Optional[pd.DataFrame],
    regime_df: Optional[pd.DataFrame],
    exemplar_df: Optional[pd.DataFrame],
    top_k_features_per_target: int = 12,
) -> Dict[str, Any]:
    family_attr_df = feature_attr_df.groupby(["target_name", "target_kind", "family"], as_index=False)[["mean_abs_attr", "mean_signed_attr"]].sum()
    side_attr_df = feature_attr_df.groupby(["target_name", "target_kind", "side"], as_index=False)["mean_abs_attr"].sum()
    top_feature_payload = {}
    for target_name, sub in feature_attr_df.groupby("target_name"):
        sub2 = sub.sort_values("mean_abs_attr", ascending=False).head(top_k_features_per_target)
        top_feature_payload[target_name] = [
            {
                "feature": r["feature"],
                "base_feature": r["base_feature"],
                "family": r["family"],
                "side": r["side"],
                "mean_abs_attr": float(r["mean_abs_attr"]),
                "mean_signed_attr": float(r["mean_signed_attr"]),
            }
            for _, r in sub2.iterrows()
        ]
    payload: Dict[str, Any] = {
        "metadata": {
            "n_targets_reg": len(ctx.y_reg_cols),
            "n_targets_multiclass": len(ctx.y_cls_multi_cols),
            "n_targets_binary": len(ctx.y_cls_bin_cols),
            "n_pair_features": len(ctx.feature_names),
            "n_atom_features": len(ctx.atom_feature_names),
            "n_bond_features": len(ctx.bond_feature_names),
        },
        "global_top_features_by_target": top_feature_payload,
        "family_importance": family_attr_df.to_dict(orient="records"),
        "side_responsibility": side_attr_df.to_dict(orient="records"),
        "multimodal_audit": audit_df.to_dict(orient="records"),
    }
    if ale_df is not None:
        payload["ale_curves"] = ale_df.to_dict(orient="records")
    if regime_df is not None:
        keep_cols = [c for c in ["pair_A_idx", "pair_B_idx", "composite_error", "pc1", "pc2", "cluster"] if c in regime_df.columns]
        payload["regime_map"] = regime_df[keep_cols].to_dict(orient="records")
    if exemplar_df is not None:
        payload["regime_exemplars"] = exemplar_df.to_dict(orient="records")
    return payload


def safe_json_dump(payload: Dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)


