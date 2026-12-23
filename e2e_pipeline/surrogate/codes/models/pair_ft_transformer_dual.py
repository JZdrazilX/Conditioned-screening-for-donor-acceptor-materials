from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F


# -----------------------------------------------------------------------------
# Norm / activations
# -----------------------------------------------------------------------------
class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = x.pow(2).mean(dim=-1, keepdim=True).add(self.eps).sqrt()
        return (x / rms) * self.weight


class SwiGLU(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = x.chunk(2, dim=-1)
        return a * F.silu(b)


# -----------------------------------------------------------------------------
# Optional conservative token mixing
# -----------------------------------------------------------------------------
def sinkhorn_log(logits: torch.Tensor, num_iters: int = 10, tau: float = 0.05) -> torch.Tensor:
    n = logits.shape[-1]
    Z = logits.float() / float(tau)
    log_marginal = torch.full((n,), -math.log(n), device=Z.device, dtype=Z.dtype)
    u = torch.zeros(n, device=Z.device, dtype=Z.dtype)
    v = torch.zeros(n, device=Z.device, dtype=Z.dtype)
    for _ in range(int(num_iters)):
        u = log_marginal - torch.logsumexp(Z + v.unsqueeze(0), dim=1)
        v = log_marginal - torch.logsumexp(Z + u.unsqueeze(1), dim=0)
    return torch.exp(Z + u.unsqueeze(1) + v.unsqueeze(0)) * float(n)


def zeropower_via_newtonschulz(
    X: torch.Tensor,
    steps: int = 5,
    eps: float = 1e-7,
    coeffs: Tuple[float, float, float] = (3.0, -3.2, 1.2),
) -> torch.Tensor:
    a, b, c = coeffs
    X = X.float()
    X = X / (X.norm() + float(eps))

    transpose = False
    if X.shape[0] > X.shape[1]:
        X = X.T
        transpose = True

    for _ in range(int(steps)):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + (B @ X)

    if transpose:
        X = X.T
    return X


def orthostochastic_project(
    logits: torch.Tensor,
    ns_steps: int = 5,
    ns_eps: float = 1e-7,
    ns_coeffs: Tuple[float, float, float] = (3.0, -3.2, 1.2),
) -> torch.Tensor:
    O = zeropower_via_newtonschulz(logits, steps=ns_steps, eps=ns_eps, coeffs=ns_coeffs)
    return O.square()


class mHCResidualMixTokens(nn.Module):
    def __init__(
        self,
        n_tokens: int,
        *,
        h_proj: str = "sinkhorn",
        sinkhorn_iters: int = 10,
        sinkhorn_tau: float = 0.05,
        ns_steps: int = 5,
        ns_eps: float = 1e-7,
        ns_coeffs: Tuple[float, float, float] = (3.0, -3.2, 1.2),
        residual_identity_mix: bool = False,
        residual_alpha_init: float = 0.01,
        init_identity_bias: float = 4.0,
    ):
        super().__init__()
        assert h_proj in ("sinkhorn", "orthostochastic")
        self.n_tokens = int(n_tokens)
        self.h_proj = h_proj
        self.sinkhorn_iters = int(sinkhorn_iters)
        self.sinkhorn_tau = float(sinkhorn_tau)
        self.ns_steps = int(ns_steps)
        self.ns_eps = float(ns_eps)
        self.ns_coeffs = tuple(float(x) for x in ns_coeffs)
        self.residual_identity_mix = bool(residual_identity_mix)

        logits = torch.full((self.n_tokens, self.n_tokens), -float(init_identity_bias))
        logits.diagonal().fill_(float(init_identity_bias))
        self.logits = nn.Parameter(logits)

        a0 = float(residual_alpha_init)
        a0 = min(max(a0, 1e-6), 1.0 - 1e-6)
        self.alpha_logit = nn.Parameter(torch.tensor(math.log(a0 / (1.0 - a0))))
        self.register_buffer("I", torch.eye(self.n_tokens), persistent=False)

    def _project(self) -> torch.Tensor:
        if self.h_proj == "orthostochastic":
            return orthostochastic_project(
                self.logits,
                ns_steps=self.ns_steps,
                ns_eps=self.ns_eps,
                ns_coeffs=self.ns_coeffs,
            )
        return sinkhorn_log(self.logits, num_iters=self.sinkhorn_iters, tau=self.sinkhorn_tau)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        T = x.size(1)
        assert T == self.n_tokens, f"Token count changed (expected {self.n_tokens}, got {T})."

        S = self._project()
        if self.residual_identity_mix:
            alpha = torch.sigmoid(self.alpha_logit)
            H = (1.0 - alpha) * self.I + alpha * S
        else:
            H = S
        H = H.to(device=x.device, dtype=x.dtype)
        return torch.einsum("ij,bjd->bid", H, x)


# -----------------------------------------------------------------------------
# Pair tokenizer and tabular backbone
# -----------------------------------------------------------------------------
class PairFeatureTokenizer(nn.Module):
    def __init__(self, n_features_per_side: int, d_model: int, init_std: float = 0.02):
        super().__init__()
        self.F = int(n_features_per_side)
        self.D = int(d_model)
        self.init_std = float(init_std)

        self.weight = nn.Parameter(torch.empty(self.F, self.D))
        self.bias = nn.Parameter(torch.zeros(self.F, self.D))
        self.feat_embed = nn.Parameter(torch.empty(self.F, self.D))
        self.role_embed = nn.Parameter(torch.zeros(2, self.D))
        self.cls = nn.Parameter(torch.zeros(1, 1, self.D))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.normal_(self.weight, mean=0.0, std=self.init_std)
        nn.init.normal_(self.feat_embed, mean=0.0, std=self.init_std)
        nn.init.zeros_(self.bias)
        nn.init.zeros_(self.role_embed)
        nn.init.zeros_(self.cls)

    def _tokenize_side(self, x_side: torch.Tensor, role: int) -> torch.Tensor:
        B, F_ = x_side.shape
        assert F_ == self.F, f"Expected {self.F} features per side, got {F_}"
        tok = x_side.unsqueeze(-1) * self.weight.unsqueeze(0) + self.bias.unsqueeze(0) + self.feat_embed.unsqueeze(0)
        tok = tok + self.role_embed[role].view(1, 1, -1)
        return tok

    def forward(self, x: Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]) -> Tuple[torch.Tensor, torch.Tensor]:
        if isinstance(x, (tuple, list)):
            xA, xB = x
        else:
            assert x.dim() == 2, "Expected x to have shape (B, 2F)"
            B, Ft = x.shape
            assert Ft == 2 * self.F, f"Expected total features {2*self.F}, got {Ft}"
            xA, xB = x[:, : self.F], x[:, self.F :]

        tokA = self._tokenize_side(xA, role=0)
        tokB = self._tokenize_side(xB, role=1)
        cls = self.cls.expand(tokA.size(0), -1, -1)
        A_seq = torch.cat([cls, tokA], dim=1)
        B_seq = tokB
        return A_seq, B_seq


class TwoStreamCrossAttnBlock(nn.Module):
    def __init__(
        self,
        *,
        d_model: int,
        n_heads: int,
        d_ff: int,
        n_tokens_a: int,
        n_tokens_b: int,
        attn_drop: float = 0.0,
        resid_drop: float = 0.0,
        norm: str = "rms",
        cross_b_to_a: bool = True,
        cross_a_to_b: bool = False,
        use_mhc: bool = False,
        mhc_h_proj: str = "sinkhorn",
        sinkhorn_iters: int = 10,
        sinkhorn_tau: float = 0.05,
        ns_steps: int = 5,
        ns_eps: float = 1e-7,
        ns_coeffs: Tuple[float, float, float] = (3.0, -3.2, 1.2),
        mhc_residual_identity_mix: bool = False,
        mhc_residual_alpha_init: float = 0.01,
    ):
        super().__init__()
        Norm = RMSNorm if norm.lower() == "rms" else nn.LayerNorm

        self.cross_b_to_a = bool(cross_b_to_a)
        self.cross_a_to_b = bool(cross_a_to_b)

        self.mhc_a = (
            mHCResidualMixTokens(
                n_tokens=n_tokens_a,
                h_proj=mhc_h_proj,
                sinkhorn_iters=sinkhorn_iters,
                sinkhorn_tau=sinkhorn_tau,
                ns_steps=ns_steps,
                ns_eps=ns_eps,
                ns_coeffs=ns_coeffs,
                residual_identity_mix=mhc_residual_identity_mix,
                residual_alpha_init=mhc_residual_alpha_init,
            )
            if use_mhc
            else None
        )
        self.mhc_b = (
            mHCResidualMixTokens(
                n_tokens=n_tokens_b,
                h_proj=mhc_h_proj,
                sinkhorn_iters=sinkhorn_iters,
                sinkhorn_tau=sinkhorn_tau,
                ns_steps=ns_steps,
                ns_eps=ns_eps,
                ns_coeffs=ns_coeffs,
                residual_identity_mix=mhc_residual_identity_mix,
                residual_alpha_init=mhc_residual_alpha_init,
            )
            if use_mhc
            else None
        )

        self.norm_a_sa = Norm(d_model)
        self.norm_b_sa = Norm(d_model)
        self.self_attn_a = nn.MultiheadAttention(d_model, n_heads, dropout=attn_drop, batch_first=True)
        self.self_attn_b = nn.MultiheadAttention(d_model, n_heads, dropout=attn_drop, batch_first=True)
        self.drop_a_sa = nn.Dropout(resid_drop)
        self.drop_b_sa = nn.Dropout(resid_drop)

        if self.cross_b_to_a:
            self.norm_a_ca = Norm(d_model)
            self.norm_b_kv = Norm(d_model)
            self.cross_attn_a_from_b = nn.MultiheadAttention(d_model, n_heads, dropout=attn_drop, batch_first=True)
            self.drop_a_ca = nn.Dropout(resid_drop)
        else:
            self.norm_a_ca = self.norm_b_kv = None
            self.cross_attn_a_from_b = None
            self.drop_a_ca = None

        if self.cross_a_to_b:
            self.norm_b_ca = Norm(d_model)
            self.norm_a_kv = Norm(d_model)
            self.cross_attn_b_from_a = nn.MultiheadAttention(d_model, n_heads, dropout=attn_drop, batch_first=True)
            self.drop_b_ca = nn.Dropout(resid_drop)
        else:
            self.norm_b_ca = self.norm_a_kv = None
            self.cross_attn_b_from_a = None
            self.drop_b_ca = None

        self.norm_a_ff = Norm(d_model)
        self.ff_a_in = nn.Linear(d_model, 2 * d_ff)
        self.ff_a_act = SwiGLU()
        self.ff_a_drop = nn.Dropout(resid_drop)
        self.ff_a_out = nn.Linear(d_ff, d_model)
        self.drop_a_ff = nn.Dropout(resid_drop)

        self.norm_b_ff = Norm(d_model)
        self.ff_b_in = nn.Linear(d_model, 2 * d_ff)
        self.ff_b_act = SwiGLU()
        self.ff_b_drop = nn.Dropout(resid_drop)
        self.ff_b_out = nn.Linear(d_ff, d_model)
        self.drop_b_ff = nn.Dropout(resid_drop)

    def forward(self, A: torch.Tensor, B: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.mhc_a is not None:
            A = self.mhc_a(A)
        if self.mhc_b is not None:
            B = self.mhc_b(B)

        A_n = self.norm_a_sa(A)
        a_sa, _ = self.self_attn_a(A_n, A_n, A_n, need_weights=False)
        A = A + self.drop_a_sa(a_sa)

        B_n = self.norm_b_sa(B)
        b_sa, _ = self.self_attn_b(B_n, B_n, B_n, need_weights=False)
        B = B + self.drop_b_sa(b_sa)

        if self.cross_b_to_a:
            q = self.norm_a_ca(A)
            kv = self.norm_b_kv(B)
            a_ca, _ = self.cross_attn_a_from_b(q, kv, kv, need_weights=False)
            A = A + self.drop_a_ca(a_ca)

        if self.cross_a_to_b:
            q = self.norm_b_ca(B)
            kv = self.norm_a_kv(A)
            b_ca, _ = self.cross_attn_b_from_a(q, kv, kv, need_weights=False)
            B = B + self.drop_b_ca(b_ca)

        a_ff = self.ff_a_out(self.ff_a_drop(self.ff_a_act(self.ff_a_in(self.norm_a_ff(A)))))
        A = A + self.drop_a_ff(a_ff)

        b_ff = self.ff_b_out(self.ff_b_drop(self.ff_b_act(self.ff_b_in(self.norm_b_ff(B)))))
        B = B + self.drop_b_ff(b_ff)

        return A, B


# -----------------------------------------------------------------------------
# Graph encoder utilities (pure PyTorch, no PyG dependency)
# -----------------------------------------------------------------------------
def scatter_sum(src: torch.Tensor, index: torch.Tensor, dim_size: int) -> torch.Tensor:
    out = src.new_zeros((dim_size, src.size(-1)))
    out.index_add_(0, index, src)
    return out


def scatter_mean(src: torch.Tensor, index: torch.Tensor, dim_size: int) -> torch.Tensor:
    out = scatter_sum(src, index, dim_size)
    ones = src.new_ones((src.size(0), 1))
    count = scatter_sum(ones, index, dim_size).clamp_min_(1.0)
    return out / count


def scatter_softmax(scores: torch.Tensor, index: torch.Tensor, dim_size: int) -> torch.Tensor:
    max_per = scores.new_full((dim_size,), -float("inf"))
    max_per.scatter_reduce_(0, index, scores, reduce="amax", include_self=True)
    exp = torch.exp(scores - max_per[index])
    denom = exp.new_zeros((dim_size,))
    denom.index_add_(0, index, exp)
    return exp / denom[index].clamp_min(1e-12)


class GraphNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.bias = nn.Parameter(torch.zeros(dim))
        self.eps = float(eps)

    def forward(self, x: torch.Tensor, batch: torch.Tensor) -> torch.Tensor:
        n_graphs = int(batch.max().item()) + 1 if batch.numel() > 0 else 0
        mean = scatter_mean(x, batch, n_graphs)
        xc = x - mean[batch]
        var = scatter_mean(xc * xc, batch, n_graphs)
        xhat = xc / (var[batch] + self.eps).sqrt()
        return xhat * self.weight + self.bias


class EdgeGatedMPBlock(nn.Module):
    def __init__(self, dim: int, drop: float = 0.1):
        super().__init__()
        self.node_norm = nn.LayerNorm(dim)
        self.edge_norm = nn.LayerNorm(dim)

        self.edge_mlp = nn.Sequential(
            nn.Linear(3 * dim, 2 * dim),
            SwiGLU(),
            nn.Dropout(drop),
            nn.Linear(dim, dim),
        )
        self.msg_mlp = nn.Sequential(
            nn.Linear(2 * dim, 2 * dim),
            SwiGLU(),
            nn.Dropout(drop),
            nn.Linear(dim, dim),
        )
        self.gate_proj = nn.Linear(dim, dim)
        self.node_mlp = nn.Sequential(
            nn.Linear(2 * dim, 2 * dim),
            SwiGLU(),
            nn.Dropout(drop),
            nn.Linear(dim, dim),
        )
        self.graph_norm = GraphNorm(dim)
        self.drop = nn.Dropout(drop)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
        batch: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        src, dst = edge_index
        h = self.node_norm(x)
        e = self.edge_norm(edge_attr)

        edge_in = torch.cat([h[src], h[dst], e], dim=-1)
        edge_delta = self.edge_mlp(edge_in)
        e = edge_attr + self.drop(edge_delta)

        msg_in = torch.cat([h[src], e], dim=-1)
        msg = self.msg_mlp(msg_in)
        gate = torch.sigmoid(self.gate_proj(e))
        msg = msg * gate
        agg = scatter_sum(msg, dst, x.size(0))

        node_delta = self.node_mlp(torch.cat([h, agg], dim=-1))
        x = x + self.drop(node_delta)
        x = self.graph_norm(x, batch)
        return x, e


class GlobalAttnPool(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.score = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, 1))

    def forward(self, x: torch.Tensor, batch: torch.Tensor) -> torch.Tensor:
        n_graphs = int(batch.max().item()) + 1 if batch.numel() > 0 else 0
        logits = self.score(x).squeeze(-1)
        alpha = scatter_softmax(logits, batch, n_graphs).unsqueeze(-1)
        pooled_attn = scatter_sum(alpha * x, batch, n_graphs)
        pooled_mean = scatter_mean(x, batch, n_graphs)
        return torch.cat([pooled_attn, pooled_mean], dim=-1)


class MonomerGraphEncoder(nn.Module):
    def __init__(self, node_dim: int, edge_dim: int, hidden_dim: int, n_layers: int, drop: float):
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.node_proj = nn.Sequential(
            nn.Linear(node_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.edge_proj = nn.Sequential(
            nn.Linear(edge_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.blocks = nn.ModuleList([EdgeGatedMPBlock(hidden_dim, drop=drop) for _ in range(n_layers)])
        self.pool = GlobalAttnPool(hidden_dim)
        self.out_norm = nn.LayerNorm(2 * hidden_dim)
        self.out_proj = nn.Sequential(
            nn.Linear(2 * hidden_dim, 2 * hidden_dim),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(2 * hidden_dim, hidden_dim),
        )

    @staticmethod
    def _make_bidirectional(edge_index: torch.Tensor, edge_attr: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        src, dst = edge_index
        edge_index_bi = torch.cat([torch.stack([src, dst], dim=0), torch.stack([dst, src], dim=0)], dim=1)
        edge_attr_bi = torch.cat([edge_attr, edge_attr], dim=0)
        return edge_index_bi, edge_attr_bi

    def forward(self, g: Dict[str, torch.Tensor]) -> torch.Tensor:
        x = self.node_proj(g["x"])
        edge_attr = self.edge_proj(g["edge_attr"])
        edge_index, edge_attr = self._make_bidirectional(g["edge_index"], edge_attr)
        batch = g["batch"]

        for blk in self.blocks:
            x, edge_attr = blk(x, edge_index, edge_attr, batch)

        pooled = self.pool(x, batch)
        pooled = self.out_norm(pooled)
        return self.out_proj(pooled)


class GatedFusion(nn.Module):
    def __init__(self, dim: int, drop: float = 0.1):
        super().__init__()
        self.norm = nn.LayerNorm(4 * dim)
        self.proj = nn.Sequential(
            nn.Linear(4 * dim, 2 * dim),
            SwiGLU(),
            nn.Dropout(drop),
            nn.Linear(dim, dim),
        )
        self.gate = nn.Linear(4 * dim, dim)

    def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        z = torch.cat([a, b, a * b, (a - b).abs()], dim=-1)
        z = self.norm(z)
        return a + torch.sigmoid(self.gate(z)) * self.proj(z)


# -----------------------------------------------------------------------------
# Config
# -----------------------------------------------------------------------------
@dataclass
class PairFTTransformerConfig:
    n_features: int
    n_features_per_side: Optional[int] = None

    d_model: int = 128
    n_layers: int = 4
    n_heads: int = 4
    d_ff: int = 256
    attn_drop: float = 0.0
    resid_drop: float = 0.1
    norm: str = "rms"

    cross_b_to_a: bool = True
    cross_a_to_b: bool = False
    fusion_mode: str = "pair4"
    prob_pairs: Optional[Tuple[Tuple[int, int], ...]] = None

    use_mhc: bool = False
    mhc_h_proj: str = "sinkhorn"
    sinkhorn_iters: int = 10
    sinkhorn_tau: float = 0.05
    ns_steps: int = 5
    ns_eps: float = 1e-7
    ns_coeffs: Tuple[float, float, float] = (3.0, -3.2, 1.2)
    mhc_residual_identity_mix: bool = False
    mhc_residual_alpha_init: float = 0.01

    initializer_range: float = 0.02
    use_gpt2_init: bool = True
    use_scaled_residual_init: bool = True

    y_reg_dim: int = 8
    y_cls_multiclass_dim: int = 2
    y_cls_multiclass_n_classes: int = 4
    y_cls_binary_dim: int = 3

    shared_head_hidden: int = 128
    shared_head_drop: float = 0.05

    reg_head_hidden: int = 128
    reg_head_drop: float = 0.2
    cls_multi_head_hidden: int = 128
    cls_multi_head_drop: float = 0.2
    cls_bin_head_hidden: int = 128
    cls_bin_head_drop: float = 0.2

    cls_head_type: str = "mlp"
    tabm_k: int = 8
    tabm_hidden: int = 128
    tabm_drop: float = 0.2

    use_graph_branch: bool = True
    atom_feature_dim: int = 15
    bond_feature_dim: int = 9
    graph_hidden_dim: int = 96
    graph_layers: int = 4
    graph_drop: float = 0.1


class TaskSpecificTrunk(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, drop: float, norm: str = "rms"):
        super().__init__()
        Norm = RMSNorm if norm.lower() == "rms" else nn.LayerNorm
        self.norm = Norm(in_dim)
        self.gate = nn.Linear(in_dim, in_dim)
        self.fc1 = nn.Linear(in_dim, 2 * hidden_dim)
        self.act1 = SwiGLU()
        self.drop1 = nn.Dropout(drop)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.act2 = nn.GELU()
        self.drop2 = nn.Dropout(drop)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        z = self.norm(z)
        z = z * torch.sigmoid(self.gate(z))
        z = self.fc1(z)
        z = self.act1(z)
        z = self.drop1(z)
        z = self.fc2(z)
        z = self.act2(z)
        z = self.drop2(z)
        return z


class TabMEnsembleHead(nn.Module):
    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        out_dim: int,
        *,
        k: int = 8,
        drop: float = 0.2,
        norm: str = "rms",
        init_std: float = 0.02,
    ):
        super().__init__()
        Norm = RMSNorm if norm.lower() == "rms" else nn.LayerNorm
        self.k = int(k)
        self.hidden_dim = int(hidden_dim)
        self.out_dim = int(out_dim)
        self.norm = Norm(in_dim)
        self.act = nn.GELU()
        self.drop = nn.Dropout(drop)

        self.w1 = nn.Parameter(torch.empty(in_dim, hidden_dim))
        self.b1 = nn.Parameter(torch.zeros(hidden_dim))
        self.r1 = nn.Parameter(torch.empty(self.k, in_dim))
        self.s1 = nn.Parameter(torch.empty(self.k, hidden_dim))
        self.fast_bias1 = nn.Parameter(torch.zeros(self.k, hidden_dim))

        self.w2 = nn.Parameter(torch.empty(hidden_dim, out_dim))
        self.b2 = nn.Parameter(torch.zeros(out_dim))
        self.r2 = nn.Parameter(torch.empty(self.k, hidden_dim))
        self.s2 = nn.Parameter(torch.empty(self.k, out_dim))
        self.fast_bias2 = nn.Parameter(torch.zeros(self.k, out_dim))

        self.reset_parameters(init_std)

    def reset_parameters(self, init_std: float = 0.02) -> None:
        nn.init.normal_(self.w1, mean=0.0, std=init_std)
        nn.init.normal_(self.w2, mean=0.0, std=init_std)
        nn.init.zeros_(self.b1)
        nn.init.zeros_(self.b2)
        nn.init.zeros_(self.fast_bias1)
        nn.init.zeros_(self.fast_bias2)
        nn.init.normal_(self.r1, mean=1.0, std=0.05)
        nn.init.normal_(self.s1, mean=1.0, std=0.05)
        nn.init.normal_(self.r2, mean=1.0, std=0.05)
        nn.init.normal_(self.s2, mean=1.0, std=0.05)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.norm(x)
        xk = x.unsqueeze(1) * self.r1.unsqueeze(0)
        h = torch.einsum("bkd,dh->bkh", xk, self.w1)
        h = h + self.b1.view(1, 1, -1) + self.fast_bias1.unsqueeze(0)
        h = self.act(h)
        h = self.drop(h)
        h = h * self.s1.unsqueeze(0)
        hk = h * self.r2.unsqueeze(0)
        y = torch.einsum("bkh,ho->bko", hk, self.w2)
        y = y + self.b2.view(1, 1, -1) + self.fast_bias2.unsqueeze(0)
        y = y * self.s2.unsqueeze(0)
        return y


def multiclass_member_logits_to_log_probs(member_logits: torch.Tensor) -> torch.Tensor:
    probs = torch.softmax(member_logits.float(), dim=-1).mean(dim=1)
    return probs.clamp_min(1e-8).log().to(member_logits.dtype)


def binary_member_logits_to_logits(member_logits: torch.Tensor) -> torch.Tensor:
    probs = torch.sigmoid(member_logits.float()).mean(dim=1).clamp(1e-6, 1.0 - 1e-6)
    return torch.logit(probs).to(member_logits.dtype)


# -----------------------------------------------------------------------------
# Model
# -----------------------------------------------------------------------------
class PairFTTransformer(nn.Module):
    def __init__(self, cfg: PairFTTransformerConfig):
        super().__init__()
        self.cfg = cfg

        if cfg.n_features_per_side is None:
            assert cfg.n_features % 2 == 0, "n_features must be even if n_features_per_side is not set"
            F_side = cfg.n_features // 2
        else:
            F_side = int(cfg.n_features_per_side)
            assert cfg.n_features == 2 * F_side, f"Expected n_features=2*F, got {cfg.n_features} vs 2*{F_side}"

        self.F_side = F_side
        self.tokenizer = PairFeatureTokenizer(
            n_features_per_side=F_side,
            d_model=cfg.d_model,
            init_std=cfg.initializer_range,
        )

        n_tokens_a = 1 + F_side
        n_tokens_b = F_side
        self.blocks = nn.ModuleList(
            [
                TwoStreamCrossAttnBlock(
                    d_model=cfg.d_model,
                    n_heads=cfg.n_heads,
                    d_ff=cfg.d_ff,
                    n_tokens_a=n_tokens_a,
                    n_tokens_b=n_tokens_b,
                    attn_drop=cfg.attn_drop,
                    resid_drop=cfg.resid_drop,
                    norm=cfg.norm,
                    cross_b_to_a=cfg.cross_b_to_a,
                    cross_a_to_b=cfg.cross_a_to_b,
                    use_mhc=cfg.use_mhc,
                    mhc_h_proj=cfg.mhc_h_proj,
                    sinkhorn_iters=cfg.sinkhorn_iters,
                    sinkhorn_tau=cfg.sinkhorn_tau,
                    ns_steps=cfg.ns_steps,
                    ns_eps=cfg.ns_eps,
                    ns_coeffs=cfg.ns_coeffs,
                    mhc_residual_identity_mix=cfg.mhc_residual_identity_mix,
                    mhc_residual_alpha_init=cfg.mhc_residual_alpha_init,
                )
                for _ in range(cfg.n_layers)
            ]
        )

        Norm = RMSNorm if cfg.norm.lower() == "rms" else nn.LayerNorm
        self.norm_a = Norm(cfg.d_model)
        self.norm_b = Norm(cfg.d_model)
        if cfg.fusion_mode not in ("cls", "pair4"):
            raise ValueError("fusion_mode must be 'cls' or 'pair4'")
        if cfg.cls_head_type not in ("mlp", "tabm"):
            raise ValueError("cls_head_type must be 'mlp' or 'tabm'")

        head_in = cfg.d_model if cfg.fusion_mode == "cls" else 4 * cfg.d_model
        self.shared_proj = nn.Sequential(
            nn.Linear(head_in, cfg.shared_head_hidden),
            nn.GELU(),
            nn.Dropout(cfg.shared_head_drop),
        )

        self.use_graph_branch = bool(cfg.use_graph_branch)
        if self.use_graph_branch:
            self.graph_encoder = MonomerGraphEncoder(
                node_dim=cfg.atom_feature_dim,
                edge_dim=cfg.bond_feature_dim,
                hidden_dim=cfg.graph_hidden_dim,
                n_layers=cfg.graph_layers,
                drop=cfg.graph_drop,
            )
            self.graph_pair_proj = nn.Sequential(
                nn.Linear(4 * cfg.graph_hidden_dim, cfg.shared_head_hidden),
                nn.GELU(),
                nn.Dropout(cfg.shared_head_drop),
            )
            self.mm_fusion = GatedFusion(cfg.shared_head_hidden, drop=cfg.shared_head_drop)
        else:
            self.graph_encoder = None
            self.graph_pair_proj = None
            self.mm_fusion = None

        self.reg_trunk = TaskSpecificTrunk(
            in_dim=cfg.shared_head_hidden,
            hidden_dim=cfg.reg_head_hidden,
            drop=cfg.reg_head_drop,
            norm=cfg.norm,
        )
        self.head_reg = nn.Linear(cfg.reg_head_hidden, cfg.y_reg_dim)

        if cfg.cls_head_type == 'mlp':
            self.cls_multi_trunk = TaskSpecificTrunk(
                in_dim=cfg.shared_head_hidden,
                hidden_dim=cfg.cls_multi_head_hidden,
                drop=cfg.cls_multi_head_drop,
                norm=cfg.norm,
            )
            self.cls_bin_trunk = TaskSpecificTrunk(
                in_dim=cfg.shared_head_hidden,
                hidden_dim=cfg.cls_bin_head_hidden,
                drop=cfg.cls_bin_head_drop,
                norm=cfg.norm,
            )
            self.head_cls_multi = nn.Linear(
                cfg.cls_multi_head_hidden,
                cfg.y_cls_multiclass_dim * cfg.y_cls_multiclass_n_classes,
            )
            self.head_cls_bin = nn.Linear(
                cfg.cls_bin_head_hidden,
                cfg.y_cls_binary_dim,
            )
            self.cls_multi_tabm = None
            self.cls_bin_tabm = None
        else:
            # keep task-specific bottlenecks also for TABM
            self.cls_multi_trunk = TaskSpecificTrunk(
                in_dim=cfg.shared_head_hidden,
                hidden_dim=cfg.cls_multi_head_hidden,
                drop=cfg.cls_multi_head_drop,
                norm=cfg.norm,
            )
            self.cls_bin_trunk = TaskSpecificTrunk(
                in_dim=cfg.shared_head_hidden,
                hidden_dim=cfg.cls_bin_head_hidden,
                drop=cfg.cls_bin_head_drop,
                norm=cfg.norm,
            )
            self.head_cls_multi = None
            self.head_cls_bin = None
            self.cls_multi_tabm = TabMEnsembleHead(
                in_dim=cfg.cls_multi_head_hidden,
                hidden_dim=cfg.tabm_hidden,
                out_dim=cfg.y_cls_multiclass_dim * cfg.y_cls_multiclass_n_classes,
                k=cfg.tabm_k,
                drop=cfg.tabm_drop,
                norm=cfg.norm,
                init_std=cfg.initializer_range,
            )
            self.cls_bin_tabm = TabMEnsembleHead(
                in_dim=cfg.cls_bin_head_hidden,
                hidden_dim=cfg.tabm_hidden,
                out_dim=cfg.y_cls_binary_dim,
                k=cfg.tabm_k,
                drop=cfg.tabm_drop,
                norm=cfg.norm,
                init_std=cfg.initializer_range,
            )

        nn.init.zeros_(self.head_reg.bias)
        if self.head_cls_multi is not None:
            nn.init.zeros_(self.head_cls_multi.bias)
        if self.head_cls_bin is not None:
            nn.init.zeros_(self.head_cls_bin.bias)

        if cfg.use_gpt2_init:
            self._init_weights_gpt2_like()
        if cfg.use_scaled_residual_init:
            self._apply_scaled_residual_init()

    def _init_weights_gpt2_like(self) -> None:
        std = float(self.cfg.initializer_range)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0.0, std=std)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.MultiheadAttention):
                if getattr(m, "in_proj_weight", None) is not None:
                    nn.init.normal_(m.in_proj_weight, mean=0.0, std=std)
                if getattr(m, "in_proj_bias", None) is not None:
                    nn.init.zeros_(m.in_proj_bias)
                if isinstance(getattr(m, "out_proj", None), nn.Linear):
                    nn.init.normal_(m.out_proj.weight, mean=0.0, std=std)
                    if m.out_proj.bias is not None:
                        nn.init.zeros_(m.out_proj.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.zeros_(m.bias)
                nn.init.ones_(m.weight)
            elif isinstance(m, RMSNorm):
                nn.init.ones_(m.weight)
        self.tokenizer.reset_parameters()

    def _apply_scaled_residual_init(self) -> None:
        std = float(self.cfg.initializer_range) / math.sqrt(2.0 * float(self.cfg.n_layers))
        for blk in self.blocks:
            if isinstance(getattr(blk.self_attn_a, "out_proj", None), nn.Linear):
                blk.self_attn_a.out_proj.weight.data.normal_(mean=0.0, std=std)
            if isinstance(getattr(blk.self_attn_b, "out_proj", None), nn.Linear):
                blk.self_attn_b.out_proj.weight.data.normal_(mean=0.0, std=std)
            if blk.cross_attn_a_from_b is not None and isinstance(getattr(blk.cross_attn_a_from_b, "out_proj", None), nn.Linear):
                blk.cross_attn_a_from_b.out_proj.weight.data.normal_(mean=0.0, std=std)
            if blk.cross_attn_b_from_a is not None and isinstance(getattr(blk.cross_attn_b_from_a, "out_proj", None), nn.Linear):
                blk.cross_attn_b_from_a.out_proj.weight.data.normal_(mean=0.0, std=std)
            if isinstance(getattr(blk, "ff_a_out", None), nn.Linear):
                blk.ff_a_out.weight.data.normal_(mean=0.0, std=std)
            if isinstance(getattr(blk, "ff_b_out", None), nn.Linear):
                blk.ff_b_out.weight.data.normal_(mean=0.0, std=std)

    def _encode_tabular(self, x: torch.Tensor) -> torch.Tensor:
        A, B = self.tokenizer(x)
        for blk in self.blocks:
            A, B = blk(A, B)
        A = self.norm_a(A)
        B = self.norm_b(B)
        cls = A[:, 0, :]
        if self.cfg.fusion_mode == "pair4":
            b_pool = B.mean(dim=1)
            z = torch.cat([cls, b_pool, cls * b_pool, (cls - b_pool).abs()], dim=-1)
        else:
            z = cls
        return self.shared_proj(z)

    def _encode_graph_pair(self, A: Dict[str, torch.Tensor], B: Dict[str, torch.Tensor]) -> torch.Tensor:
        gA = self.graph_encoder(A)
        gB = self.graph_encoder(B)
        z = torch.cat([gA, gB, gA * gB, (gA - gB).abs()], dim=-1)
        return self.graph_pair_proj(z)

    def forward(
        self,
        x: torch.Tensor,
        A: Optional[Dict[str, torch.Tensor]] = None,
        B: Optional[Dict[str, torch.Tensor]] = None,
    ) -> Dict[str, torch.Tensor]:
        h_shared = self._encode_tabular(x)
        if self.use_graph_branch and A is not None and B is not None:
            h_graph = self._encode_graph_pair(A, B)
            h_shared = self.mm_fusion(h_shared, h_graph)

        h_reg = self.reg_trunk(h_shared)
        y_reg = self.head_reg(h_reg)
        out: Dict[str, torch.Tensor] = {"y_reg": y_reg}

        if self.cfg.cls_head_type == "mlp":
            h_cls_multi = self.cls_multi_trunk(h_shared)
            h_cls_bin = self.cls_bin_trunk(h_shared)
            y_cls_multi_logits = self.head_cls_multi(h_cls_multi).reshape(
                -1, self.cfg.y_cls_multiclass_dim, self.cfg.y_cls_multiclass_n_classes
            )
            y_cls_bin_logits = self.head_cls_bin(h_cls_bin)
            out["y_cls_multi_logits"] = y_cls_multi_logits
            out["y_cls_bin_logits"] = y_cls_bin_logits
        else:
            h_cls_multi = self.cls_multi_trunk(h_shared)
            h_cls_bin = self.cls_bin_trunk(h_shared)
        
            multi_member_logits = self.cls_multi_tabm(h_cls_multi).reshape(
                -1,
                self.cfg.tabm_k,
                self.cfg.y_cls_multiclass_dim,
                self.cfg.y_cls_multiclass_n_classes,
            )
            bin_member_logits = self.cls_bin_tabm(h_cls_bin)
        
            out['y_cls_multi_member_logits'] = multi_member_logits
            out['y_cls_bin_member_logits'] = bin_member_logits
            out['y_cls_multi_logits'] = multiclass_member_logits_to_log_probs(multi_member_logits)
            out['y_cls_bin_logits'] = binary_member_logits_to_logits(bin_member_logits)
        return out
