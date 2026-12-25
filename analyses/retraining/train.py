"""Same training as train_surrogate.py, with cached inputs, a separate split seed and two single-branch variants.
usage: train.py --split-seed 123 --seed 124 --variant full|descriptor|graph --run-name NAME [--epochs N]"""
import argparse, json, os, sys
from pathlib import Path
os.environ.setdefault("OMP_NUM_THREADS", "1")
import torch
G = Path(__file__).resolve().parents[2]
sys.dont_write_bytecode = True; sys.path.insert(0, str(G / "e2e_pipeline/surrogate/codes"))
import loader, train_surrogate as T
from models.pair_ft_transformer_dual import PairFTTransformer as M
p = argparse.ArgumentParser(); p.add_argument("--split-seed", type=int, default=123); p.add_argument("--variant", default="full", choices=["full", "descriptor", "graph"])
p.add_argument("--data", default=str(G / "data")); p.add_argument("--threads", type=int, default=1); p.add_argument("--device", default="cpu"); a, rest = p.parse_known_args()
torch.set_num_threads(a.threads)

if a.device == "mps":
    _setup = T.ddp_setup; T.ddp_setup = lambda: (*_setup()[:4], torch.device("mps"))
# number of graphs from the collate step instead of batch.max().item(), which forces a GPU sync
import models.pair_ft_transformer_dual as MD
_ng = {}
_todev = T.batch_to_device
def batch_to_device(b, d):
    out = _todev(b, d); _ng.clear()
    for s in ("A", "B"):
        if s in out: _ng[id(out[s]["batch"])] = len(b[s]["ptr"]) - 1
    return out
T.batch_to_device = batch_to_device
def ngraphs(batch): return _ng.get(id(batch)) or int(batch.max().item()) + 1
def gn(self, x, batch):
    n = ngraphs(batch); mean = MD.scatter_mean(x, batch, n); xc = x - mean.index_select(0, batch); var = MD.scatter_mean(xc * xc, batch, n)
    return xc / (var.index_select(0, batch) + self.eps).sqrt() * self.weight + self.bias
MD.GraphNorm.forward = gn
def pool(self, x, batch):
    n = ngraphs(batch); alpha = MD.scatter_softmax(self.score(x).squeeze(-1), batch, n).unsqueeze(-1)
    return torch.cat([MD.scatter_sum(alpha * x, batch, n), MD.scatter_mean(x, batch, n)], dim=-1)
MD.GlobalAttnPool.forward = pool

# x[idx] -> index_select: same values, faster backward pass
def mp(self, x, edge_index, edge_attr, batch):
    src, dst = edge_index; h = self.node_norm(x); e = self.edge_norm(edge_attr); hs = h.index_select(0, src)
    e = edge_attr + self.drop(self.edge_mlp(torch.cat([hs, h.index_select(0, dst), e], dim=-1)))
    msg = self.msg_mlp(torch.cat([hs, e], dim=-1)) * torch.sigmoid(self.gate_proj(e))
    x = x + self.drop(self.node_mlp(torch.cat([h, MD.scatter_sum(msg, dst, x.size(0))], dim=-1)))
    return self.graph_norm(x, batch), e
MD.EdgeGatedMPBlock.forward = mp

# split seed independent of the training seed
_split = loader.make_monomer_disjoint_split
loader.make_monomer_disjoint_split = lambda df, v, t, seed: _split(df, v, t, a.split_seed)

# cache dataset items (deterministic)
for D in (loader.HybridPairDataset, loader.TabularPairDataset, loader.GraphPairDataset):
    def wrap(get):
        def f(self, k):
            c = self.__dict__.setdefault("_cache", {})
            if k not in c: c[k] = get(self, k)
            return c[k]
        return f
    D.__getitem__ = wrap(D.__getitem__)

# evaluation: collate once; encode each distinct monomer once (no dropout in eval mode)
_eval = T.eval_epoch; _batches = {}
def eval_epoch(model, loader_, device, y_scaler):
    if id(loader_) not in _batches: _batches[id(loader_)] = list(loader_)
    else: torch.empty((), dtype=torch.int64).random_()      # the DataLoader draws one number per pass; keeps the random stream identical
    return _eval(model, _batches[id(loader_)], device, y_scaler)
T.eval_epoch = eval_epoch
_enc = M._encode_graph_pair; _uniq = {}
def dedupe(g):
    k = (len(g["ptr"]), g["x"].shape[0], float(g["x"].sum()), float((g["x"] * torch.arange(g["x"].shape[0], device=g["x"].device)[:, None]).sum()))   # evaluation batches never change
    if k not in _uniq:
        dev = g["x"].device; g = {q: v.cpu() for q, v in g.items()}
        ptr = g["ptr"].tolist(); eb = g["batch"][g["edge_index"][0]]; seen, inv, keep = {}, [], []
        for i in range(len(ptr) - 1):
            key = g["x"][ptr[i]:ptr[i + 1]].numpy().tobytes()
            if key not in seen: seen[key] = len(keep); keep.append(i)
            inv.append(seen[key])
        items = [dict(x=g["x"][ptr[i]:ptr[i + 1]], edge_index=g["edge_index"][:, eb == i] - ptr[i], edge_attr=g["edge_attr"][eb == i]) for i in keep]
        u = loader._collate_graphs(items); _uniq[k] = (None, {q: v.to(dev) for q, v in u.items()}, torch.tensor(inv, device=dev))
    return _uniq[k][1:]
def enc(self, A, B):
    if self.training or torch.is_grad_enabled(): return _enc(self, A, B)
    (ga, ia), (gb, ib) = dedupe(A), dedupe(B); gA, gB = self.graph_encoder(ga)[ia], self.graph_encoder(gb)[ib]
    return self.graph_pair_proj(torch.cat([gA, gB, gA * gB, (gA - gB).abs()], dim=-1))
M._encode_graph_pair = enc
# SAM evaluates the (frozen) teacher twice on the same input: reuse the result
_fwd = T.model_forward; _last = {}
def model_forward(model, x):
    if torch.is_tensor(x) and not torch.is_grad_enabled():
        if _last.get("x") is not x: _last.update(x=x, out=_fwd(model, x))
        return _last["out"]
    return _fwd(model, x)
T.model_forward = model_forward
# teacher runs without graphs, so its no-grad passes never reach enc with training batches

if a.variant == "graph":      # graph branch only: no descriptor tokens, no fusion
    M._encode_tabular = lambda self, x: None
    _init = M.__init__
    class Pass(torch.nn.Module):
        def forward(self, h, g): return g
    def init(self, cfg): _init(self, cfg); self.mm_fusion = Pass(); self.blocks = torch.nn.ModuleList(); self.shared_proj = torch.nn.Identity(); self.tokenizer = torch.nn.Identity(); self.norm_a = self.norm_b = torch.nn.Identity()
    M.__init__ = init

cfg = json.loads((G / "configs/train_DFT_N.json").read_text())
cfg.update(save_dir=str(G / "analyses/retraining/runs"), monomer_dir=str(Path(a.data) / "Monomer_Inputs"), output_path=str(Path(a.data) / "Output-data-v2.dat"), num_workers=0)
if a.variant == "descriptor": cfg["use_graph_branch"] = False
if a.variant == "graph": cfg["use_mixkey_aug"] = False      # the augmentation mixes descriptors
args = []
for k, v in cfg.items():
    if isinstance(v, bool): args.append(f"--{k}" if v else f"--no-{k}")
    else: args += [f"--{k.replace('_', '-')}", str(v)]
sys.argv = ["train_surrogate.py", *args, *rest]
if __name__ == "__main__": T.main()
