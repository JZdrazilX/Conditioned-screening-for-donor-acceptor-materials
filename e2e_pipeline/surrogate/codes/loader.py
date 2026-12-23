from __future__ import annotations

import os
import re
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Literal

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader


# -----------------------------
# 0) Repro / seeding
# -----------------------------
def seed_everything(seed: int = 42, deterministic: bool = True) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    if deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


# -----------------------------
# 1) File parsing utilities
# -----------------------------
def _extract_header_colnames(path: Path, comment_char: str = "#", max_header_lines: int = 100) -> List[str]:
    header_lines: List[str] = []
    with path.open("r", encoding="utf-8", errors="replace") as f:
        for _ in range(max_header_lines):
            line = f.readline()
            if not line:
                break
            s = line.strip()
            if s.startswith(comment_char):
                header_lines.append(s)
            else:
                break

    candidates = [h for h in header_lines if ":" not in h]
    if not candidates:
        raise ValueError(f"Could not find a column-name header line in: {path}")

    col_line = candidates[-1]
    cols = re.sub(r"^\s*#\s*", "", col_line).split()
    return cols


def read_whitespace_table_with_header(path: Path) -> pd.DataFrame:
    cols = _extract_header_colnames(path)
    return pd.read_csv(path, comment="#", sep=r"\s+", header=None, names=cols, engine="python")


# -----------------------------
# 2) Standardizers (train-only)
# -----------------------------
@dataclass
class Standardizer:
    mean_: Optional[torch.Tensor] = None
    std_: Optional[torch.Tensor] = None
    eps: float = 1e-8

    def fit(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> "Standardizer":
        assert x.ndim == 2, f"Expected 2D (N,F), got {x.shape}"
        mean = x.mean(dim=0)
        std = x.std(dim=0, unbiased=False)
        std = torch.where(std < self.eps, torch.ones_like(std), std)

        if mask is not None:
            assert mask.ndim == 1 and mask.numel() == x.shape[1]
            mask = mask.to(dtype=torch.bool, device=mean.device)
            mean = torch.where(mask, mean, torch.zeros_like(mean))
            std = torch.where(mask, std, torch.ones_like(std))

        self.mean_ = mean
        self.std_ = std
        return self

    def transform(self, x: torch.Tensor) -> torch.Tensor:
        if self.mean_ is None or self.std_ is None:
            raise RuntimeError("Standardizer not fitted.")
        mean = self.mean_.to(device=x.device, dtype=x.dtype)
        std = self.std_.to(device=x.device, dtype=x.dtype)
        return (x - mean) / std

    def inverse_transform(self, x: torch.Tensor) -> torch.Tensor:
        if self.mean_ is None or self.std_ is None:
            raise RuntimeError("Standardizer not fitted.")
        mean = self.mean_.to(device=x.device, dtype=x.dtype)
        std = self.std_.to(device=x.device, dtype=x.dtype)
        return x * std + mean


# -----------------------------
# 3) Config / specs
# -----------------------------
PairSplit = Literal["random_pairs", "monomer_disjoint"]
DataMode = Literal["tabular", "graph", "hybrid"]


@dataclass(frozen=True)
class FeatureConfig:
    drop_molidx: bool = True
    add_diff: bool = False
    add_absdiff: bool = False
    add_prod: bool = False


@dataclass(frozen=True)
class GraphFeatureConfig:
    drop_atom_idx: bool = True
    drop_bond_idx_cols: bool = True


@dataclass(frozen=True)
class DataConfig:
    monomer_dir: Path
    output_path: Path
    device: torch.device = torch.device("cpu")
    dtype: torch.dtype = torch.float32


# -----------------------------
# 4) Monomer cache
# -----------------------------
class MonomerCache:
    """
    Caches per-monomer tensors.
    - molinfo[i]: (F_mol,) float
    - atom_x[i]: (N_atoms, F_atom)
    - edge_index[i]: (2, E)
    - edge_attr[i]: (E, F_bond)
    """

    def __init__(
        self,
        monomer_dir: Path,
        feat_cfg: FeatureConfig,
        graph_cfg: GraphFeatureConfig = GraphFeatureConfig(),
        dtype: torch.dtype = torch.float32,
    ):
        self.monomer_dir = monomer_dir
        self.feat_cfg = feat_cfg
        self.graph_cfg = graph_cfg
        self.dtype = dtype

        self.molinfo: Dict[int, torch.Tensor] = {}
        self.atom_x: Dict[int, torch.Tensor] = {}
        self.edge_index: Dict[int, torch.Tensor] = {}
        self.edge_attr: Dict[int, torch.Tensor] = {}

        self._load_all()

    def _load_all(self) -> None:
        molinfo_files = sorted(self.monomer_dir.glob("AMol-*-molinfo-fin.dat"))
        if not molinfo_files:
            raise FileNotFoundError(f"No molinfo files found in: {self.monomer_dir}")

        def idx_from_name(p: Path) -> int:
            m = re.search(r"AMol-(\d+)-", p.name)
            if not m:
                raise ValueError(f"Cannot parse monomer index from filename: {p.name}")
            return int(m.group(1))

        indices = sorted(idx_from_name(p) for p in molinfo_files)

        for i in indices:
            mi_path = self.monomer_dir / f"AMol-{i}-molinfo-fin.dat"
            ai_path = self.monomer_dir / f"AMol-{i}-atominfo-fin.dat"
            bi_path = self.monomer_dir / f"AMol-{i}-bondinfo-fin.dat"

            mi = read_whitespace_table_with_header(mi_path).apply(pd.to_numeric, errors="raise")
            ai = read_whitespace_table_with_header(ai_path).apply(pd.to_numeric, errors="raise")
            bi = read_whitespace_table_with_header(bi_path).apply(pd.to_numeric, errors="raise")

            if mi.shape[0] != 1:
                raise ValueError(f"AMol-{i} molinfo rows != 1 (got {mi.shape[0]})")

            if self.feat_cfg.drop_molidx and "MolIdx" in mi.columns:
                mi_vec = mi.iloc[0].drop(["MolIdx"]).to_numpy(dtype=np.float32, copy=False)
            else:
                mi_vec = mi.iloc[0].to_numpy(dtype=np.float32, copy=False)

            if self.graph_cfg.drop_atom_idx and "idx" in ai.columns:
                node_x = ai.drop(columns=["idx"]).to_numpy(dtype=np.float32, copy=False)
            else:
                node_x = ai.to_numpy(dtype=np.float32, copy=False)

            if not {"atom1", "atom2"}.issubset(set(bi.columns)):
                raise ValueError(f"AMol-{i} bondinfo missing atom1/atom2 columns.")

            atom1 = bi["atom1"].to_numpy(dtype=np.int64, copy=False)
            atom2 = bi["atom2"].to_numpy(dtype=np.int64, copy=False)
            eidx = np.stack([atom1, atom2], axis=0)

            if self.graph_cfg.drop_bond_idx_cols:
                drop_cols = [c for c in ["idx", "atom1", "atom2"] if c in bi.columns]
                eattr = bi.drop(columns=drop_cols).to_numpy(dtype=np.float32, copy=False)
            else:
                eattr = bi.to_numpy(dtype=np.float32, copy=False)

            self.molinfo[i] = torch.as_tensor(mi_vec, dtype=self.dtype)
            self.atom_x[i] = torch.as_tensor(node_x, dtype=self.dtype)
            self.edge_index[i] = torch.as_tensor(eidx, dtype=torch.long)
            self.edge_attr[i] = torch.as_tensor(eattr, dtype=self.dtype)

    def available_indices(self) -> List[int]:
        return sorted(self.molinfo.keys())


# -----------------------------
# 5) Output loader
# -----------------------------
def load_output_df(output_path: Path) -> pd.DataFrame:
    out_df = read_whitespace_table_with_header(output_path)

    int_cols = [
        "Mol_A_idx",
        "Mol_B_idx",
        "S1_Character",
        "BS_Character",
    ]
    for c in int_cols:
        if c in out_df.columns:
            out_df[c] = out_df[c].astype(int)

    float_cols = [c for c in out_df.columns if c not in int_cols]
    out_df[float_cols] = out_df[float_cols].astype(float)
    return out_df


def target_columns(out_df: pd.DataFrame) -> Tuple[List[str], List[str], List[str]]:
    y_cls_multiclass_cols = ["S1_Character", "BS_Character"]

    y_cls_binary_cols = [
        "AB+AB_AA+BB",
        "AB+AB+A_AB+AA+B",
        "AB+AB+B_AB+BB+A",
    ]

    excluded = [
        "Mol_A_idx",
        "Mol_B_idx",
        *y_cls_multiclass_cols,
        *y_cls_binary_cols,
    ]

    y_reg_cols = [c for c in out_df.columns if c not in excluded]
    return y_reg_cols, y_cls_multiclass_cols, y_cls_binary_cols


# -----------------------------
# 6) Pair features
# -----------------------------
def build_pair_features(a_vec: torch.Tensor, b_vec: torch.Tensor, cfg: FeatureConfig) -> torch.Tensor:
    feats = [a_vec, b_vec]
    if cfg.add_diff:
        feats.append(a_vec - b_vec)
    if cfg.add_absdiff:
        feats.append((a_vec - b_vec).abs())
    if cfg.add_prod:
        feats.append(a_vec * b_vec)
    return torch.cat(feats, dim=0)


def _maybe_standardize_graph(
    g: Dict[str, torch.Tensor],
    node_scaler: Optional[Standardizer],
    edge_scaler: Optional[Standardizer],
) -> Dict[str, torch.Tensor]:
    x = g["x"]
    edge_attr = g["edge_attr"]
    if node_scaler is not None:
        x = node_scaler.transform(x)
    if edge_scaler is not None and edge_attr.numel() > 0:
        edge_attr = edge_scaler.transform(edge_attr)
    return {
        "x": x,
        "edge_index": g["edge_index"],
        "edge_attr": edge_attr,
    }


# -----------------------------
# 7) Datasets
# -----------------------------
class TabularPairDataset(Dataset):
    def __init__(
        self,
        out_df: pd.DataFrame,
        monomers: MonomerCache,
        feat_cfg: FeatureConfig,
        indices: Sequence[int],
        x_standardizer: Optional[Standardizer] = None,
        y_standardizer: Optional[Standardizer] = None,
        dtype: torch.dtype = torch.float32,
    ):
        self.out_df = out_df.reset_index(drop=True)
        self.monomers = monomers
        self.feat_cfg = feat_cfg
        self.indices = np.asarray(indices, dtype=np.int64)
        self.dtype = dtype

        self.y_reg_cols, self.y_cls_multiclass_cols, self.y_cls_binary_cols = target_columns(self.out_df)
        self.x_standardizer = x_standardizer
        self.y_standardizer = y_standardizer

        sample_i = int(self.indices[0])
        a = int(self.out_df.loc[sample_i, "Mol_A_idx"])
        b = int(self.out_df.loc[sample_i, "Mol_B_idx"])
        x0 = build_pair_features(self.monomers.molinfo[a], self.monomers.molinfo[b], self.feat_cfg)
        self.feature_dim = int(x0.numel())

    def __len__(self) -> int:
        return int(self.indices.shape[0])

    def __getitem__(self, k: int) -> Dict[str, torch.Tensor]:
        row_i = int(self.indices[k])
        row = self.out_df.iloc[row_i]

        a = int(row["Mol_A_idx"])
        b = int(row["Mol_B_idx"])

        x = build_pair_features(self.monomers.molinfo[a], self.monomers.molinfo[b], self.feat_cfg).to(self.dtype)
        y_reg = torch.as_tensor(row[self.y_reg_cols].to_numpy(dtype=np.float32), dtype=self.dtype)
        y_cls_multi = torch.as_tensor(row[self.y_cls_multiclass_cols].to_numpy(dtype=np.int64), dtype=torch.long)
        y_cls_bin = torch.as_tensor(row[self.y_cls_binary_cols].to_numpy(dtype=np.float32), dtype=self.dtype)

        if self.x_standardizer is not None:
            x = self.x_standardizer.transform(x.unsqueeze(0)).squeeze(0)
        if self.y_standardizer is not None:
            y_reg = self.y_standardizer.transform(y_reg.unsqueeze(0)).squeeze(0)

        return {
            "x": x,
            "y_reg": y_reg,
            "y_cls_multi": y_cls_multi,
            "y_cls_bin": y_cls_bin,
            "pair_idx": torch.tensor([a, b], dtype=torch.long),
        }


class GraphPairDataset(Dataset):
    def __init__(
        self,
        out_df: pd.DataFrame,
        monomers: MonomerCache,
        indices: Sequence[int],
        y_standardizer: Optional[Standardizer] = None,
        node_standardizer: Optional[Standardizer] = None,
        edge_standardizer: Optional[Standardizer] = None,
        dtype: torch.dtype = torch.float32,
    ):
        self.out_df = out_df.reset_index(drop=True)
        self.monomers = monomers
        self.indices = np.asarray(indices, dtype=np.int64)
        self.dtype = dtype

        self.y_reg_cols, self.y_cls_multiclass_cols, self.y_cls_binary_cols = target_columns(self.out_df)
        self.y_standardizer = y_standardizer
        self.node_standardizer = node_standardizer
        self.edge_standardizer = edge_standardizer

    def __len__(self) -> int:
        return int(self.indices.shape[0])

    def __getitem__(self, k: int) -> Dict[str, Any]:
        row_i = int(self.indices[k])
        row = self.out_df.iloc[row_i]
        a = int(row["Mol_A_idx"])
        b = int(row["Mol_B_idx"])

        A = _maybe_standardize_graph(
            {
                "x": self.monomers.atom_x[a].to(self.dtype),
                "edge_index": self.monomers.edge_index[a],
                "edge_attr": self.monomers.edge_attr[a].to(self.dtype),
            },
            self.node_standardizer,
            self.edge_standardizer,
        )
        B = _maybe_standardize_graph(
            {
                "x": self.monomers.atom_x[b].to(self.dtype),
                "edge_index": self.monomers.edge_index[b],
                "edge_attr": self.monomers.edge_attr[b].to(self.dtype),
            },
            self.node_standardizer,
            self.edge_standardizer,
        )

        y_reg = torch.as_tensor(row[self.y_reg_cols].to_numpy(dtype=np.float32), dtype=self.dtype)
        y_cls_multi = torch.as_tensor(row[self.y_cls_multiclass_cols].to_numpy(dtype=np.int64), dtype=torch.long)
        y_cls_bin = torch.as_tensor(row[self.y_cls_binary_cols].to_numpy(dtype=np.float32), dtype=self.dtype)

        if self.y_standardizer is not None:
            y_reg = self.y_standardizer.transform(y_reg.unsqueeze(0)).squeeze(0)

        return {
            "A": A,
            "B": B,
            "y_reg": y_reg,
            "y_cls_multi": y_cls_multi,
            "y_cls_bin": y_cls_bin,
            "pair_idx": torch.tensor([a, b], dtype=torch.long),
        }


class HybridPairDataset(Dataset):
    def __init__(
        self,
        out_df: pd.DataFrame,
        monomers: MonomerCache,
        feat_cfg: FeatureConfig,
        indices: Sequence[int],
        x_standardizer: Optional[Standardizer] = None,
        y_standardizer: Optional[Standardizer] = None,
        node_standardizer: Optional[Standardizer] = None,
        edge_standardizer: Optional[Standardizer] = None,
        dtype: torch.dtype = torch.float32,
    ):
        self.out_df = out_df.reset_index(drop=True)
        self.monomers = monomers
        self.feat_cfg = feat_cfg
        self.indices = np.asarray(indices, dtype=np.int64)
        self.dtype = dtype

        self.y_reg_cols, self.y_cls_multiclass_cols, self.y_cls_binary_cols = target_columns(self.out_df)
        self.x_standardizer = x_standardizer
        self.y_standardizer = y_standardizer
        self.node_standardizer = node_standardizer
        self.edge_standardizer = edge_standardizer

        sample_i = int(self.indices[0])
        a = int(self.out_df.loc[sample_i, "Mol_A_idx"])
        b = int(self.out_df.loc[sample_i, "Mol_B_idx"])
        x0 = build_pair_features(self.monomers.molinfo[a], self.monomers.molinfo[b], self.feat_cfg)
        self.feature_dim = int(x0.numel())

    def __len__(self) -> int:
        return int(self.indices.shape[0])

    def __getitem__(self, k: int) -> Dict[str, Any]:
        row_i = int(self.indices[k])
        row = self.out_df.iloc[row_i]
        a = int(row["Mol_A_idx"])
        b = int(row["Mol_B_idx"])

        x = build_pair_features(self.monomers.molinfo[a], self.monomers.molinfo[b], self.feat_cfg).to(self.dtype)
        if self.x_standardizer is not None:
            x = self.x_standardizer.transform(x.unsqueeze(0)).squeeze(0)

        A = _maybe_standardize_graph(
            {
                "x": self.monomers.atom_x[a].to(self.dtype),
                "edge_index": self.monomers.edge_index[a],
                "edge_attr": self.monomers.edge_attr[a].to(self.dtype),
            },
            self.node_standardizer,
            self.edge_standardizer,
        )
        B = _maybe_standardize_graph(
            {
                "x": self.monomers.atom_x[b].to(self.dtype),
                "edge_index": self.monomers.edge_index[b],
                "edge_attr": self.monomers.edge_attr[b].to(self.dtype),
            },
            self.node_standardizer,
            self.edge_standardizer,
        )

        y_reg = torch.as_tensor(row[self.y_reg_cols].to_numpy(dtype=np.float32), dtype=self.dtype)
        y_cls_multi = torch.as_tensor(row[self.y_cls_multiclass_cols].to_numpy(dtype=np.int64), dtype=torch.long)
        y_cls_bin = torch.as_tensor(row[self.y_cls_binary_cols].to_numpy(dtype=np.float32), dtype=self.dtype)

        if self.y_standardizer is not None:
            y_reg = self.y_standardizer.transform(y_reg.unsqueeze(0)).squeeze(0)

        return {
            "x": x,
            "A": A,
            "B": B,
            "y_reg": y_reg,
            "y_cls_multi": y_cls_multi,
            "y_cls_bin": y_cls_bin,
            "pair_idx": torch.tensor([a, b], dtype=torch.long),
        }


# -----------------------------
# 8) Graph collate
# -----------------------------
def _collate_graphs(graphs: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    xs, eidxs, eattrs = [], [], []
    batch_vec = []
    ptr = [0]
    n_acc = 0

    for gid, g in enumerate(graphs):
        x = g["x"]
        edge_index = g["edge_index"]
        edge_attr = g["edge_attr"]

        n = x.size(0)
        xs.append(x)
        eidxs.append(edge_index + n_acc)
        eattrs.append(edge_attr)

        batch_vec.append(torch.full((n,), gid, dtype=torch.long))
        n_acc += n
        ptr.append(n_acc)

    x_cat = torch.cat(xs, dim=0)
    edge_index_cat = torch.cat(eidxs, dim=1) if eidxs else torch.empty((2, 0), dtype=torch.long)
    edge_attr_cat = torch.cat(eattrs, dim=0) if eattrs else torch.empty((0, 0), dtype=x_cat.dtype)
    batch_cat = torch.cat(batch_vec, dim=0)

    return {
        "x": x_cat,
        "edge_index": edge_index_cat,
        "edge_attr": edge_attr_cat,
        "batch": batch_cat,
        "ptr": torch.tensor(ptr, dtype=torch.long),
    }


def graph_pair_collate(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    A = _collate_graphs([b["A"] for b in batch])
    B = _collate_graphs([b["B"] for b in batch])
    out = {
        "A": A,
        "B": B,
        "y_reg": torch.stack([b["y_reg"] for b in batch], dim=0),
        "y_cls_multi": torch.stack([b["y_cls_multi"] for b in batch], dim=0),
        "y_cls_bin": torch.stack([b["y_cls_bin"] for b in batch], dim=0),
        "pair_idx": torch.stack([b["pair_idx"] for b in batch], dim=0),
    }
    if "x" in batch[0]:
        out["x"] = torch.stack([b["x"] for b in batch], dim=0)
    return out


# -----------------------------
# 9) Splits
# -----------------------------
def make_random_pair_split(n: int, val_frac: float, test_frac: float, seed: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    assert 0 < val_frac < 1 and 0 < test_frac < 1 and (val_frac + test_frac) < 1
    rng = np.random.default_rng(seed)
    idx = np.arange(n)
    rng.shuffle(idx)

    n_test = int(round(n * test_frac))
    n_val = int(round(n * val_frac))

    test_idx = idx[:n_test]
    val_idx = idx[n_test:n_test + n_val]
    train_idx = idx[n_test + n_val:]
    return train_idx, val_idx, test_idx


def make_monomer_disjoint_split(
    out_df: pd.DataFrame,
    val_frac: float,
    test_frac: float,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, List[int]]]:
    all_m = sorted(set(out_df["Mol_A_idx"].unique()) | set(out_df["Mol_B_idx"].unique()))
    rng = np.random.default_rng(seed)
    rng.shuffle(all_m)

    n_test_m = max(1, int(round(len(all_m) * test_frac)))
    n_val_m = max(1, int(round(len(all_m) * val_frac)))

    test_m = set(all_m[:n_test_m])
    val_m = set(all_m[n_test_m:n_test_m + n_val_m])
    train_m = set(all_m[n_test_m + n_val_m:])

    A = out_df["Mol_A_idx"].to_numpy()
    B = out_df["Mol_B_idx"].to_numpy()

    in_test = np.isin(A, list(test_m)) | np.isin(B, list(test_m))
    in_val = (~in_test) & (np.isin(A, list(val_m)) | np.isin(B, list(val_m)))
    in_train = (~in_test) & (~in_val) & (np.isin(A, list(train_m)) & np.isin(B, list(train_m)))

    return np.where(in_train)[0], np.where(in_val)[0], np.where(in_test)[0], {
        "train_monomers": sorted(train_m),
        "val_monomers": sorted(val_m),
        "test_monomers": sorted(test_m),
    }


# -----------------------------
# 10) Dataloader factory
# -----------------------------
@dataclass
class LoaderBundle:
    train_loader: DataLoader
    val_loader: DataLoader
    test_loader: DataLoader
    x_scaler: Optional[Standardizer]
    y_scaler: Optional[Standardizer]
    node_scaler: Optional[Standardizer]
    edge_scaler: Optional[Standardizer]
    info: Dict[str, Any]


def make_loaders(
    data_cfg: DataConfig,
    feat_cfg: FeatureConfig,
    graph_cfg: GraphFeatureConfig = GraphFeatureConfig(),
    split: PairSplit = "random_pairs",
    val_frac: float = 0.1,
    test_frac: float = 0.1,
    seed: int = 42,
    batch_size: int = 128,
    num_workers: int = 4,
    pin_memory: bool = True,
    persistent_workers: bool = True,
    prefetch_factor: int = 4,
    standardize_x: bool = True,
    standardize_y_reg: bool = True,
    standardize_graph: bool = True,
    y_no_standardize_cols: Optional[Sequence[str]] = None,
    mode: DataMode = "tabular",
) -> LoaderBundle:
    seed_everything(seed, deterministic=True)

    out_df = load_output_df(data_cfg.output_path)
    monomers = MonomerCache(data_cfg.monomer_dir, feat_cfg=feat_cfg, graph_cfg=graph_cfg, dtype=data_cfg.dtype)

    info: Dict[str, Any] = {"split": split, "mode": mode, "seed": seed}
    if split == "random_pairs":
        train_idx, val_idx, test_idx = make_random_pair_split(len(out_df), val_frac, test_frac, seed)
    elif split == "monomer_disjoint":
        train_idx, val_idx, test_idx, meta = make_monomer_disjoint_split(out_df, val_frac, test_frac, seed)
        info.update(meta)
    else:
        raise ValueError(f"Unknown split: {split}")

    x_scaler = Standardizer() if (standardize_x and mode in ("tabular", "hybrid")) else None
    y_scaler = Standardizer() if standardize_y_reg else None
    node_scaler = Standardizer() if (standardize_graph and mode in ("graph", "hybrid")) else None
    edge_scaler = Standardizer() if (standardize_graph and mode in ("graph", "hybrid")) else None

    y_reg_cols, y_cls_multiclass_cols, y_cls_binary_cols = target_columns(out_df)

    if x_scaler is not None:
        A_train = out_df.loc[train_idx, "Mol_A_idx"].to_numpy(dtype=np.int64)
        B_train = out_df.loc[train_idx, "Mol_B_idx"].to_numpy(dtype=np.int64)

        a_mat = torch.stack([monomers.molinfo[int(i)] for i in A_train], dim=0)
        b_mat = torch.stack([monomers.molinfo[int(i)] for i in B_train], dim=0)

        feats = [a_mat, b_mat]
        if feat_cfg.add_diff:
            feats.append(a_mat - b_mat)
        if feat_cfg.add_absdiff:
            feats.append((a_mat - b_mat).abs())
        if feat_cfg.add_prod:
            feats.append(a_mat * b_mat)

        x_scaler.fit(torch.cat(feats, dim=1))

    if node_scaler is not None or edge_scaler is not None:
        train_monomers = sorted(
            set(out_df.loc[train_idx, "Mol_A_idx"].tolist()) | set(out_df.loc[train_idx, "Mol_B_idx"].tolist())
        )
        if node_scaler is not None:
            node_mat = torch.cat([monomers.atom_x[int(i)] for i in train_monomers], dim=0)
            node_scaler.fit(node_mat)
        if edge_scaler is not None:
            edge_mats = [monomers.edge_attr[int(i)] for i in train_monomers if monomers.edge_attr[int(i)].numel() > 0]
            if edge_mats:
                edge_mat = torch.cat(edge_mats, dim=0)
                edge_scaler.fit(edge_mat)
            else:
                edge_scaler = None

    if y_scaler is not None:
        Y_train = torch.as_tensor(out_df.loc[train_idx, y_reg_cols].to_numpy(dtype=np.float32), dtype=data_cfg.dtype)

        mask = torch.ones(len(y_reg_cols), dtype=torch.bool)
        if y_no_standardize_cols is not None:
            name_to_idx = {c: i for i, c in enumerate(y_reg_cols)}
            for c in y_no_standardize_cols:
                if c in name_to_idx:
                    mask[name_to_idx[c]] = False

        y_scaler.fit(Y_train, mask=mask)

    g = torch.Generator().manual_seed(seed)

    if mode == "tabular":
        train_ds = TabularPairDataset(out_df, monomers, feat_cfg, train_idx, x_scaler, y_scaler, dtype=data_cfg.dtype)
        val_ds = TabularPairDataset(out_df, monomers, feat_cfg, val_idx, x_scaler, y_scaler, dtype=data_cfg.dtype)
        test_ds = TabularPairDataset(out_df, monomers, feat_cfg, test_idx, x_scaler, y_scaler, dtype=data_cfg.dtype)
        collate_fn = None
    elif mode == "graph":
        train_ds = GraphPairDataset(
            out_df,
            monomers,
            train_idx,
            y_scaler,
            node_standardizer=node_scaler,
            edge_standardizer=edge_scaler,
            dtype=data_cfg.dtype,
        )
        val_ds = GraphPairDataset(
            out_df,
            monomers,
            val_idx,
            y_scaler,
            node_standardizer=node_scaler,
            edge_standardizer=edge_scaler,
            dtype=data_cfg.dtype,
        )
        test_ds = GraphPairDataset(
            out_df,
            monomers,
            test_idx,
            y_scaler,
            node_standardizer=node_scaler,
            edge_standardizer=edge_scaler,
            dtype=data_cfg.dtype,
        )
        collate_fn = graph_pair_collate
    else:
        train_ds = HybridPairDataset(
            out_df,
            monomers,
            feat_cfg,
            train_idx,
            x_scaler,
            y_scaler,
            node_standardizer=node_scaler,
            edge_standardizer=edge_scaler,
            dtype=data_cfg.dtype,
        )
        val_ds = HybridPairDataset(
            out_df,
            monomers,
            feat_cfg,
            val_idx,
            x_scaler,
            y_scaler,
            node_standardizer=node_scaler,
            edge_standardizer=edge_scaler,
            dtype=data_cfg.dtype,
        )
        test_ds = HybridPairDataset(
            out_df,
            monomers,
            feat_cfg,
            test_idx,
            x_scaler,
            y_scaler,
            node_standardizer=node_scaler,
            edge_standardizer=edge_scaler,
            dtype=data_cfg.dtype,
        )
        collate_fn = graph_pair_collate

    common = dict(
        num_workers=num_workers,
        pin_memory=pin_memory and (data_cfg.device.type == "cuda"),
        persistent_workers=persistent_workers and (num_workers > 0),
        prefetch_factor=prefetch_factor if num_workers > 0 else None,
        worker_init_fn=seed_worker if num_workers > 0 else None,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        generator=g,
        collate_fn=collate_fn,
        drop_last=False,
        **{k: v for k, v in common.items() if v is not None},
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        drop_last=False,
        **{k: v for k, v in common.items() if v is not None},
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        drop_last=False,
        **{k: v for k, v in common.items() if v is not None},
    )

    sample_graph_id = monomers.available_indices()[0]
    info.update(
        {
            "n_train": len(train_ds),
            "n_val": len(val_ds),
            "n_test": len(test_ds),
            "feature_dim": getattr(train_ds, "feature_dim", None),
            "atom_feature_dim": int(monomers.atom_x[sample_graph_id].shape[1]),
            "bond_feature_dim": int(monomers.edge_attr[sample_graph_id].shape[1]) if monomers.edge_attr[sample_graph_id].ndim == 2 else 0,
            "y_reg_dim": len(y_reg_cols),
            "y_cls_multiclass_dim": len(y_cls_multiclass_cols),
            "y_cls_binary_dim": len(y_cls_binary_cols),
        }
    )
    return LoaderBundle(train_loader, val_loader, test_loader, x_scaler, y_scaler, node_scaler, edge_scaler, info)


# -----------------------------
# 11) Device transfer helper
# -----------------------------
def to_device(x: Any, device: torch.device, non_blocking: bool = True) -> Any:
    if torch.is_tensor(x):
        return x.to(device, non_blocking=non_blocking)
    if isinstance(x, dict):
        return {k: to_device(v, device, non_blocking) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        items = [to_device(v, device, non_blocking) for v in x]
        return type(x)(items)
    return x


# -----------------------------
# 12) No side effects on import
# -----------------------------
if __name__ == "__main__":
    example_root = Path(__file__).resolve().parent / "data"
    MONOMER_DIR = example_root / "Monomer_Inputs"
    OUTPUT_PATH = example_root / "Output-data.dat"

    data_cfg = DataConfig(
        monomer_dir=MONOMER_DIR,
        output_path=OUTPUT_PATH,
        device=torch.device("cpu"),
    )
    feat_cfg = FeatureConfig(drop_molidx=True)

    bundle = make_loaders(
        data_cfg,
        feat_cfg,
        seed=123,
        batch_size=8,
        num_workers=0,
        mode="hybrid",
    )

    b = next(iter(bundle.train_loader))
    print(bundle.info)
    print(
        "x", b["x"].shape,
        "A.x", b["A"]["x"].shape,
        "B.x", b["B"]["x"].shape,
        "y_reg", b["y_reg"].shape,
        "y_cls_multi", b["y_cls_multi"].shape,
        "y_cls_bin", b["y_cls_bin"].shape,
    )
