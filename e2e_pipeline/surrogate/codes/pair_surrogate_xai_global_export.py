#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from xai_surrogate_utils import (
    base_feature_name,
    build_regime_map,
    compute_ale_1d,
    compute_global_ig,
    get_device,
    load_xai_context,
    make_global_background_payload,
    run_multimodal_audit,
    safe_json_dump,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Export global XAI background JSON for the hybrid pair surrogate.")
    p.add_argument("--project-root", type=Path, required=True)
    p.add_argument("--monomer-dir", type=Path, default=None)
    p.add_argument("--output-path", type=Path, default=None)
    p.add_argument("--ckpt-path", type=Path, required=True)
    p.add_argument("--split", type=str, default="monomer_disjoint")
    p.add_argument("--analysis-split", type=str, default="holdout", choices=["val", "test", "holdout"])
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--val-frac", type=float, default=0.23)
    p.add_argument("--test-frac", type=float, default=0.02)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--ig-steps", type=int, default=24)
    p.add_argument("--max-ig-batches", type=int, default=None)
    p.add_argument("--max-audit-batches", type=int, default=None)
    p.add_argument("--ale-bins", type=int, default=12)
    p.add_argument("--ale-max-features", type=int, default=4)
    p.add_argument("--regime-clusters", type=int, default=6)
    p.add_argument("--max-regime-batches", type=int, default=None)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--include-paths", action="store_true", help="Include local filesystem paths in the exported JSON metadata.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    project_root = args.project_root
    codes_dir = project_root / "codes"
    monomer_dir = args.monomer_dir or (project_root / "Monomer_Inputs")
    output_path = args.output_path or (project_root / "Output-data.dat")
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    ctx = load_xai_context(
        codes_dir=codes_dir,
        monomer_dir=monomer_dir,
        output_path=output_path,
        ckpt_path=args.ckpt_path,
        split=args.split,
        val_frac=args.val_frac,
        test_frac=args.test_frac,
        seed=args.seed,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        device=get_device(args.device),
    )

    feature_attr_df = compute_global_ig(
        ctx,
        split_name=args.analysis_split,
        ig_steps=args.ig_steps,
        max_batches=args.max_ig_batches,
    )
    feature_attr_df.to_csv(out_dir / "exp1_feature_attributions.csv", index=False)

    audit_df = run_multimodal_audit(
        ctx,
        split_name=args.analysis_split,
        max_batches=args.max_audit_batches,
    )
    audit_df.to_csv(out_dir / "exp2_multimodal_audit.csv", index=False)

    candidate_base = (
        feature_attr_df[feature_attr_df["target_kind"] == "reg"]
        .groupby(["base_feature", "family"], as_index=False)["mean_abs_attr"]
        .sum()
        .sort_values("mean_abs_attr", ascending=False)
    )
    selected_rows = candidate_base.drop_duplicates("family").head(args.ale_max_features).reset_index(drop=True)
    selected_base_features = selected_rows["base_feature"].tolist()

    ale_frames = []
    for base_name in selected_base_features:
        feature_idx = ctx.feature_names.index(f"A::{base_name}")
        for target_name in ctx.y_reg_cols:
            try:
                ale_frames.append(
                    compute_ale_1d(
                        ctx,
                        feature_idx=feature_idx,
                        target_name=target_name,
                        split_name=args.analysis_split,
                        n_bins=args.ale_bins,
                    )
                )
            except Exception:
                continue
    ale_df = pd.concat(ale_frames, ignore_index=True) if ale_frames else None
    if ale_df is not None:
        ale_df.to_csv(out_dir / "exp3_ale_curves.csv", index=False)

    regime_df, exemplar_df = build_regime_map(
        ctx,
        split_name=args.analysis_split,
        n_clusters=args.regime_clusters,
        max_batches=args.max_regime_batches,
        seed=args.seed,
    )
    regime_df.drop(columns=[c for c in ["embedding", "x_raw"] if c in regime_df.columns]).to_csv(out_dir / "exp3_regime_map.csv", index=False)
    exemplar_df.to_csv(out_dir / "exp3_regime_exemplars.csv", index=False)

    payload = make_global_background_payload(
        ctx=ctx,
        feature_attr_df=feature_attr_df,
        audit_df=audit_df,
        ale_df=ale_df,
        regime_df=regime_df.drop(columns=[c for c in ["embedding", "x_raw"] if c in regime_df.columns]),
        exemplar_df=exemplar_df,
    )
    payload["selected_ale_base_features"] = selected_base_features
    if args.include_paths:
        payload["paths"] = {
            "project_root": str(project_root),
            "monomer_dir": str(monomer_dir),
            "output_path": str(output_path),
            "ckpt_path": str(args.ckpt_path),
            "out_dir": str(out_dir),
        }
    safe_json_dump(payload, out_dir / "global_xai_background.json")
    print(f"[OK] wrote {out_dir / 'global_xai_background.json'}")


if __name__ == "__main__":
    main()
