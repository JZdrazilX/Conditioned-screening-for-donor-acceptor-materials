from __future__ import annotations

import importlib
from pathlib import Path
from typing import Any

import torch

from hybrid_pipeline.schemas import PairByIndicesInput, PairByPayloadInput, PairInput
from hybrid_pipeline.settings import ProjectSettings
from hybrid_pipeline.utils import ensure_python_paths


class SurrogateRuntime:
    def __init__(self, settings: ProjectSettings):
        self.settings = settings
        ensure_python_paths(
            [
                *settings.bootstrap.python_paths,
                settings.surrogate.project_root,
                settings.surrogate.codes_dir,
            ]
        )
        self.xai_utils = importlib.import_module("xai_surrogate_utils")
        self.ctx = self.xai_utils.load_xai_context(
            codes_dir=settings.surrogate.codes_dir,
            monomer_dir=settings.surrogate.monomer_dir,
            output_path=settings.surrogate.output_path,
            ckpt_path=settings.surrogate.ckpt_path,
            split=settings.surrogate.split,
            val_frac=settings.surrogate.val_frac,
            test_frac=settings.surrogate.test_frac,
            seed=settings.surrogate.seed,
            batch_size=settings.surrogate.batch_size,
            num_workers=settings.surrogate.num_workers,
            device=self.xai_utils.get_device(settings.surrogate.device),
        )

    @property
    def feature_manifest(self) -> dict[str, Any]:
        return {
            "pair_feature_names": list(self.ctx.feature_names),
            "base_feature_names": list(self.ctx.base_feature_names),
            "atom_feature_names": list(self.ctx.atom_feature_names),
            "bond_feature_names": list(self.ctx.bond_feature_names),
            "regression_targets": list(self.ctx.y_reg_cols),
            "multiclass_targets": list(self.ctx.y_cls_multi_cols),
            "binary_targets": list(self.ctx.y_cls_bin_cols),
        }

    def build_batch(self, pair_input: PairInput) -> dict[str, Any]:
        if isinstance(pair_input, PairByIndicesInput):
            return self.xai_utils.make_single_pair_batch(self.ctx, pair_input.donor_idx, pair_input.acceptor_idx)
        if isinstance(pair_input, PairByPayloadInput):
            return self._build_batch_from_payload(pair_input)
        raise TypeError(f"Unsupported input type: {type(pair_input)!r}")

    def _build_batch_from_payload(self, pair_input: PairByPayloadInput) -> dict[str, Any]:
        donor = pair_input.donor
        acceptor = pair_input.acceptor

        if len(donor.molinfo_features) != len(self.ctx.base_feature_names):
            raise ValueError(
                f"donor.molinfo_features has length {len(donor.molinfo_features)} but expected {len(self.ctx.base_feature_names)}."
            )
        if len(acceptor.molinfo_features) != len(self.ctx.base_feature_names):
            raise ValueError(
                f"acceptor.molinfo_features has length {len(acceptor.molinfo_features)} but expected {len(self.ctx.base_feature_names)}."
            )
        if donor.atom_x and len(donor.atom_x[0]) != len(self.ctx.atom_feature_names):
            raise ValueError(
                f"donor.atom_x has feature dim {len(donor.atom_x[0])} but expected {len(self.ctx.atom_feature_names)}."
            )
        if acceptor.atom_x and len(acceptor.atom_x[0]) != len(self.ctx.atom_feature_names):
            raise ValueError(
                f"acceptor.atom_x has feature dim {len(acceptor.atom_x[0])} but expected {len(self.ctx.atom_feature_names)}."
            )
        if donor.edge_attr and len(donor.edge_attr[0]) != len(self.ctx.bond_feature_names):
            raise ValueError(
                f"donor.edge_attr has feature dim {len(donor.edge_attr[0])} but expected {len(self.ctx.bond_feature_names)}."
            )
        if acceptor.edge_attr and len(acceptor.edge_attr[0]) != len(self.ctx.bond_feature_names):
            raise ValueError(
                f"acceptor.edge_attr has feature dim {len(acceptor.edge_attr[0])} but expected {len(self.ctx.bond_feature_names)}."
            )

        a_vec = torch.tensor(donor.molinfo_features, dtype=torch.float32)
        b_vec = torch.tensor(acceptor.molinfo_features, dtype=torch.float32)
        x_raw = self.ctx.loader_mod.build_pair_features(a_vec, b_vec, self.ctx.feat_cfg).to(torch.float32)
        x = self.ctx.bundle.x_scaler.transform(x_raw.unsqueeze(0)) if self.ctx.bundle.x_scaler is not None else x_raw.unsqueeze(0)

        donor_edge_attr = (
            torch.tensor(donor.edge_attr, dtype=torch.float32)
            if donor.edge_attr
            else torch.empty((0, len(self.ctx.bond_feature_names)), dtype=torch.float32)
        )
        acceptor_edge_attr = (
            torch.tensor(acceptor.edge_attr, dtype=torch.float32)
            if acceptor.edge_attr
            else torch.empty((0, len(self.ctx.bond_feature_names)), dtype=torch.float32)
        )

        A_raw = {
            "x": torch.tensor(donor.atom_x, dtype=torch.float32),
            "edge_index": torch.tensor(donor.edge_index, dtype=torch.long),
            "edge_attr": donor_edge_attr,
        }
        B_raw = {
            "x": torch.tensor(acceptor.atom_x, dtype=torch.float32),
            "edge_index": torch.tensor(acceptor.edge_index, dtype=torch.long),
            "edge_attr": acceptor_edge_attr,
        }

        A_std = self.ctx.loader_mod._maybe_standardize_graph(A_raw, self.ctx.bundle.node_scaler, self.ctx.bundle.edge_scaler)
        B_std = self.ctx.loader_mod._maybe_standardize_graph(B_raw, self.ctx.bundle.node_scaler, self.ctx.bundle.edge_scaler)

        sample = {
            "x": x.squeeze(0),
            "A": A_std,
            "B": B_std,
            "y_reg": torch.zeros(len(self.ctx.y_reg_cols), dtype=torch.float32),
            "y_cls_multi": torch.zeros(len(self.ctx.y_cls_multi_cols), dtype=torch.long),
            "y_cls_bin": torch.zeros(len(self.ctx.y_cls_bin_cols), dtype=torch.float32),
            "pair_idx": torch.tensor([-1, -1], dtype=torch.long),
        }
        batch = self.ctx.loader_mod.graph_pair_collate([sample])
        return self.xai_utils.move_batch(self.ctx, batch, self.ctx.device)

    def predict(self, batch: dict[str, Any]) -> dict[str, Any]:
        return self.xai_utils.predict_with_uncertainty(
            self.ctx,
            batch,
            mc_dropout_passes=int(self.settings.surrogate.mc_dropout_passes),
        )

    def flatten_predictions(self, prediction_bundle: dict[str, Any]) -> dict[str, dict[str, Any]]:
        flat: dict[str, dict[str, Any]] = {}
        for row in prediction_bundle.get("regression", []):
            flat[str(row["target"])] = {
                "target": str(row["target"]),
                "kind": "regression",
                "value": float(row["value"]),
                "display_value": f"{float(row['value']):.6g}",
            }
        for row in prediction_bundle.get("multiclass", []):
            probs = {str(k): float(v) for k, v in row.get("class_probabilities", {}).items()}
            flat[str(row["target"])] = {
                "target": str(row["target"]),
                "kind": "multiclass",
                "predicted_class": int(row["predicted_class"]),
                "confidence": float(row.get("confidence", 0.0)),
                "class_probabilities": probs,
                "display_value": f"class {int(row['predicted_class'])} (p={float(row.get('confidence', 0.0)):.3f})",
            }
        for row in prediction_bundle.get("binary", []):
            p = float(row["probability"])
            flat[str(row["target"])] = {
                "target": str(row["target"]),
                "kind": "binary",
                "probability": p,
                "predicted_label": int(row["predicted_label"]),
                "display_value": f"label {int(row['predicted_label'])} (p={p:.3f})",
            }
        return flat

    def train_target_scale(self, target_name: str) -> float | None:
        if self.ctx.bundle.y_scaler is None:
            return None
        if target_name not in self.ctx.y_reg_cols:
            return None
        idx = self.ctx.y_reg_cols.index(target_name)
        std = self.ctx.bundle.y_scaler.std_[idx].detach().cpu().item()
        return float(std)

    def bootstrap_summary(self) -> dict[str, Any]:
        return {
            "checkpoint": str(Path(self.settings.surrogate.ckpt_path)),
            "device": str(self.ctx.device),
            "n_pair_features": len(self.ctx.feature_names),
            "n_atom_features": len(self.ctx.atom_feature_names),
            "n_bond_features": len(self.ctx.bond_feature_names),
            "targets": self.feature_manifest,
        }
