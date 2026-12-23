"""Time a few real training steps (SAM + graph branch + augmentation, batch 256, CPU, 3 threads) using the project's own loss, optimiser and model. No checkpoint is written."""
from common import *
import torch, time, json, copy; torch.set_num_threads(3)
import train_surrogate as T
cfgj = json.load(open(P / "checkpoints/DFT_N/config.json")); res = {}
def go(tag, graph, budget=20):
    cfg = T.TrainConfig(**cfgj); cfg.use_graph_branch = graph; T.seed_all(123); dev = torch.device("cpu")
    b = L.make_loaders(L.DataConfig(MON, LAB, dev), L.FeatureConfig(), split="monomer_disjoint", val_frac=.23, test_frac=.02, seed=123, batch_size=256, num_workers=0, mode="hybrid" if graph else "tabular")
    ck = torch.load(CKPT, map_location="cpu", weights_only=False)["model_cfg"]; ck = {**ck, "use_graph_branch": graph}
    m = T.PairFTTransformer(T.PairFTTransformerConfig(**ck)); te = copy.deepcopy(m).eval(); opt = T.make_optimizer(m, cfg); ds = b.train_loader.dataset
    MR, _ = T._stack_monomer_matrix(ds.monomers); NB = T.build_monomer_knn(df, np.asarray(ds.indices), MR); cw, pw, _ = T.compute_classification_weights(df, np.asarray(ds.indices), MULTI, BIN, dev)
    lf = torch.nn.SmoothL1Loss(); kw = dict(model=m, teacher=te, reg_loss_fn=lf, cont_idx=list(range(8)), ce_weights=cw, pos_weight=pw, cfg=cfg, device=dev, use_amp=False, amp_dtype=torch.float32)
    ts, t0 = [], time.time(); m.train()
    while time.time() - t0 < budget:
        for x in b.train_loader:
            s = time.time(); a = T.maybe_make_augmented_context(batch=x, cfg=cfg, M_raw=MR, NBR=NB, x_mean=b.x_scaler.mean_, x_std=b.x_scaler.std_, feat_cfg=L.FeatureConfig(), device=dev)
            opt.zero_grad(set_to_none=True); T.compute_total_loss(batch_tensors=x, aug_ctx=a, **kw)["loss"].backward(); opt.first_step(zero_grad=True)
            T.compute_total_loss(batch_tensors=x, aug_ctx=a, **kw)["loss"].backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.); opt.restore_weights(); opt.base_optimizer.step(); T.ema_update(te, m, .999); ts.append((len(x["pair_idx"]), time.time() - s))
            if time.time() - t0 > budget: break
    s = time.time(); T.eval_epoch(m, b.val_loader, dev, b.y_scaler); ev = time.time() - s; full = [t for n, t in ts if n == 256]; el = time.time() - s
    per_pair = sum(t for _, t in ts) / sum(n for n, _ in ts); ep = 1371 * per_pair + ev; wall = (s - t0) / len(ts) * 6 + ev
    res[tag] = dict(steps_timed=len(ts), sec_per_full_step=np.median(full), eval_epoch_s=ev, epoch_s=wall, run_500_epochs_h=wall * 500 / 3600, n_params=sum(p.numel() for p in m.parameters())); print(tag, res[tag], flush=True)
go("hybrid (as published)", True); go("descriptor-only (use_graph_branch=False)", False)
(OUT / "timing.json").write_text(json.dumps(res, indent=1, default=float))
