"""Precision Ranker B: HSTU-style Request-Level Deep Multi-Task Ranker.

Evolves v1's RequestUnifiedRanker ("encode session history once, score all candidates
in parallel") with modern architectural components discussed in fun-rec:

1. HSTU history encoder (Zhai et al., Meta ICML 2024):
   - Pointwise SiLU attention (no softmax bottleneck) with relative position &
     log-bucketed relative timestamp biases (rab^{p,t}), plus multiplicative U-gating.
2. Shared history -> candidate cross-attention (M-FALCON / v1 style):
   - Candidates attend to the single shared session history representation in parallel.
3. List-aware candidate self-attention (PRM / GenRank multi-candidate awareness):
   - Candidates within the same session attend to each other before scoring, allowing
     the model to compare candidates jointly in a listwise context.
4. PLE/CGC gated multi-expert layer + one-way detached carts -> orders funnel residual
   to mitigate clicks-vs-orders negative transfer while leveraging cart intent.
5. Full-space per-session listwise multi-positive softmax loss (no negative downsampling),
   directly aligned with OTTO's Recall@20 objective.
"""
from __future__ import annotations

import copy
import math
from typing import Any

import numpy as np
import polars as pl
import torch
import torch.nn.functional as F
from torch import nn

from src.evaluation.metrics import evaluate_ranking
from src.prerank.cold import SEFeatureGate, _fit_standardizer, listwise_multitask_loss
from src.utils import LOGGER, TASKS


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.float() * torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return norm.to(x.dtype) * self.weight.to(x.dtype)


class SwiGLUFFN(nn.Module):
    def __init__(self, dim: int, hidden_dim: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.w_gate_up = nn.Linear(dim, hidden_dim * 2)
        self.w_down = nn.Linear(hidden_dim, dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.w_gate_up(x).chunk(2, dim=-1)
        return self.w_down(self.drop(F.silu(gate) * up))


class HSTUBlock(nn.Module):
    """Meta HSTU block: pointwise SiLU causal attention with relative pos/time bias + U-gating."""

    def __init__(
        self,
        model_dim: int,
        num_heads: int,
        max_len: int,
        num_time_buckets: int = 32,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if model_dim % num_heads != 0:
            raise ValueError("model_dim must be divisible by num_heads")
        self.model_dim = model_dim
        self.num_heads = num_heads
        self.head_dim = model_dim // num_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)

        self.in_norm = RMSNorm(model_dim)
        self.uvqk = nn.Linear(model_dim, model_dim * 4)
        self.attn_norm = RMSNorm(model_dim)
        self.out_proj = nn.Linear(model_dim, model_dim)
        self.drop = nn.Dropout(dropout)

        # Per-head relative position bias (distance 0..max_len-1) and relative time-bucket bias.
        self.rel_pos_bias = nn.Embedding(max_len, num_heads)
        self.rel_time_bias = nn.Embedding(num_time_buckets, num_heads)
        nn.init.zeros_(self.rel_pos_bias.weight)
        nn.init.zeros_(self.rel_time_bias.weight)

    def forward(
        self,
        x: torch.Tensor,
        history_mask: torch.Tensor,
        rel_pos: torch.Tensor,
        rel_time_bucket: torch.Tensor,
        causal_allowed: torch.Tensor,
    ) -> torch.Tensor:
        """
        x              : [B, L, D]
        history_mask   : [B, L] bool (True = valid token)
        rel_pos        : [L, L] long in [0, max_len-1]
        rel_time_bucket: [B, L, L] long in [0, num_time_buckets-1]
        causal_allowed : [L, L] bool (True where j <= i)
        """
        bsz, seq_len, dim = x.shape
        x_dtype = x.dtype
        # Keep QK/SiLU/context accumulation strictly FP32 under CUDA AMP to prevent FP16 overflow.
        with torch.amp.autocast("cuda", enabled=False):
            h = self.in_norm(x.float())
            u, v, q, k = F.silu(F.linear(h, self.uvqk.weight.float(), self.uvqk.bias.float())).chunk(4, dim=-1)

            q = q.view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)  # [B, H, L, Dh]
            k = k.view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
            v = v.view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

            # Pairwise scores + relative position/time biases -> pointwise SiLU attention.
            scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale  # [B, H, L, L]
            pos_b = self.rel_pos_bias(rel_pos).float().permute(2, 0, 1).unsqueeze(0)  # [1, H, L, L]
            time_b = self.rel_time_bias(rel_time_bucket).float().permute(0, 3, 1, 2)  # [B, H, L, L]
            attn = F.silu(scores + pos_b + time_b)

            # Mask out future positions and padding keys; normalise by causal key count.
            valid_pair = causal_allowed.unsqueeze(0) & history_mask.unsqueeze(1)  # [B, L, L]
            attn = attn.masked_fill(~valid_pair.unsqueeze(1), 0.0)
            denom = valid_pair.sum(dim=-1, keepdim=True).clamp(min=1).to(attn.dtype).unsqueeze(1)
            attn = self.drop(attn / denom)

            ctx = torch.matmul(attn, v).transpose(1, 2).contiguous().view(bsz, seq_len, dim)
            gated = self.attn_norm(ctx) * u
            out = x.float() + self.drop(F.linear(gated, self.out_proj.weight.float(), self.out_proj.bias.float()))
        return out.to(x_dtype).masked_fill(~history_mask.unsqueeze(-1), 0.0)


class TransformerHistoryBlock(nn.Module):
    """Standard causal Transformer block for clean Transformer-vs-HSTU ablation."""

    def __init__(self, model_dim: int, num_heads: int, ffn_mult: int = 2, dropout: float = 0.1) -> None:
        super().__init__()
        self.norm = RMSNorm(model_dim)
        self.attn = nn.MultiheadAttention(model_dim, num_heads, dropout=dropout, batch_first=True)
        self.ffn_norm = RMSNorm(model_dim)
        self.ffn = SwiGLUFFN(model_dim, model_dim * ffn_mult, dropout=dropout)
        self.drop = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        history_mask: torch.Tensor,
        rel_pos: torch.Tensor,
        rel_time_bucket: torch.Tensor,
        causal_allowed: torch.Tensor,
    ) -> torch.Tensor:
        h = self.norm(x)
        # nn.MultiheadAttention uses True = disallowed in bool attn_mask.
        out, _ = self.attn(
            h,
            h,
            h,
            attn_mask=~causal_allowed,
            key_padding_mask=~history_mask,
            need_weights=False,
        )
        x = x + self.drop(out)
        x = x + self.drop(self.ffn(self.ffn_norm(x)))
        return x.masked_fill(~history_mask.unsqueeze(-1), 0.0)


class CrossHistoryBlock(nn.Module):
    """Candidates query the shared encoded session history."""

    def __init__(self, model_dim: int, num_heads: int, ffn_mult: int = 2, dropout: float = 0.1) -> None:
        super().__init__()
        self.q_norm = RMSNorm(model_dim)
        self.kv_norm = RMSNorm(model_dim)
        self.attn = nn.MultiheadAttention(model_dim, num_heads, dropout=dropout, batch_first=True)
        self.ffn_norm = RMSNorm(model_dim)
        self.ffn = SwiGLUFFN(model_dim, model_dim * ffn_mult, dropout=dropout)
        self.drop = nn.Dropout(dropout)

    def forward(self, cand: torch.Tensor, hist: torch.Tensor, hist_mask: torch.Tensor) -> torch.Tensor:
        kv = self.kv_norm(hist)
        out, _ = self.attn(self.q_norm(cand), kv, kv, key_padding_mask=~hist_mask, need_weights=False)
        cand = cand + self.drop(out)
        return cand + self.drop(self.ffn(self.ffn_norm(cand)))


class ListContextBlock(nn.Module):
    """List-aware candidate-to-candidate self-attention (PRM / GenRank style)."""

    def __init__(self, model_dim: int, num_heads: int, ffn_mult: int = 2, dropout: float = 0.1) -> None:
        super().__init__()
        self.norm = RMSNorm(model_dim)
        self.attn = nn.MultiheadAttention(model_dim, num_heads, dropout=dropout, batch_first=True)
        self.ffn_norm = RMSNorm(model_dim)
        self.ffn = SwiGLUFFN(model_dim, model_dim * ffn_mult, dropout=dropout)
        self.drop = nn.Dropout(dropout)

    def forward(self, cand: torch.Tensor, cand_mask: torch.Tensor) -> torch.Tensor:
        h = self.norm(cand)
        out, _ = self.attn(h, h, h, key_padding_mask=~cand_mask, need_weights=False)
        cand = cand + self.drop(out)
        cand = cand + self.drop(self.ffn(self.ffn_norm(cand)))
        return cand.masked_fill(~cand_mask.unsqueeze(-1), 0.0)


class CGCBlock(nn.Module):
    """Customized Gate Control (PLE core layer) to mitigate multi-task negative transfer.

    Separates shared experts from task-specific experts for clicks/carts/orders, letting
    each task gate softly blend shared sequence/list signals with its own dedicated experts.
    """

    def __init__(
        self,
        model_dim: int,
        num_shared_experts: int = 2,
        num_task_experts: int = 2,
        ffn_mult: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        hidden = model_dim * ffn_mult
        self.in_norm = RMSNorm(model_dim)
        self.shared_experts = nn.ModuleList(
            [SwiGLUFFN(model_dim, hidden, dropout=dropout) for _ in range(num_shared_experts)]
        )
        self.task_experts = nn.ModuleDict(
            {
                task: nn.ModuleList(
                    [SwiGLUFFN(model_dim, hidden, dropout=dropout) for _ in range(num_task_experts)]
                )
                for task in TASKS
            }
        )
        n_total = num_shared_experts + num_task_experts
        self.task_gates = nn.ModuleDict({task: nn.Linear(model_dim, n_total) for task in TASKS})
        self.drop = nn.Dropout(dropout)

    def forward(self, cand: torch.Tensor, cand_mask: torch.Tensor) -> dict[str, torch.Tensor]:
        h = self.in_norm(cand)
        shared_outs = [exp(h) for exp in self.shared_experts]
        out: dict[str, torch.Tensor] = {}
        for task in TASKS:
            task_outs = [exp(h) for exp in self.task_experts[task]]
            stacked = torch.stack(shared_outs + task_outs, dim=-2)  # [B, C, E, D]
            weights = F.softmax(self.task_gates[task](h), dim=-1).unsqueeze(-1)  # [B, C, E, 1]
            mixed = (stacked * weights).sum(dim=-2)
            t_repr = cand + self.drop(mixed)
            out[task] = t_repr.masked_fill(~cand_mask.unsqueeze(-1), 0.0)
        return out


class HSTURequestRankerNet(nn.Module):
    """Shared HSTU history + cross-attention + list-attention + CGC experts + funnel residual."""

    def __init__(
        self,
        num_items: int,
        dense_dim: int,
        embedding_dim: int = 32,
        model_dim: int = 128,
        num_heads: int = 4,
        history_layers: int = 3,
        cross_layers: int = 2,
        list_layers: int = 1,
        ffn_mult: int = 2,
        history_max_len: int = 50,
        num_time_buckets: int = 32,
        num_shared_experts: int = 2,
        num_task_experts: int = 2,
        dropout: float = 0.1,
        history_encoder: str = "hstu",
        use_cgc: bool = True,
        use_cart_to_order_residual: bool = True,
    ) -> None:
        super().__init__()
        if history_encoder not in ("hstu", "transformer"):
            raise ValueError(f"Unknown history_encoder: {history_encoder}")
        self.history_max_len = history_max_len
        self.num_time_buckets = num_time_buckets
        self.history_encoder = history_encoder
        self.use_cgc = bool(use_cgc)
        self.use_cart_to_order_residual = bool(use_cart_to_order_residual)

        # 0 = PAD, 1 = OOV, 2..num_items = known items
        self.item_emb = nn.Embedding(num_items + 1, embedding_dim, padding_idx=0)
        self.type_emb = nn.Embedding(4, embedding_dim, padding_idx=0)
        self.hist_in_proj = nn.Linear(embedding_dim, model_dim)
        self.hist_pos_emb = nn.Embedding(history_max_len, model_dim) if history_encoder == "transformer" else None

        self.dense_norm = nn.LayerNorm(dense_dim)
        self.dense_se = SEFeatureGate(dense_dim)
        self.cand_in_proj = nn.Sequential(
            nn.Linear(embedding_dim + dense_dim, model_dim),
            RMSNorm(model_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(model_dim, model_dim),
        )

        if history_encoder == "hstu":
            self.history_blocks = nn.ModuleList(
                [
                    HSTUBlock(model_dim, num_heads, history_max_len, num_time_buckets, dropout)
                    for _ in range(history_layers)
                ]
            )
        else:
            self.history_blocks = nn.ModuleList(
                [
                    TransformerHistoryBlock(model_dim, num_heads, ffn_mult, dropout)
                    for _ in range(history_layers)
                ]
            )
        self.cross_blocks = nn.ModuleList(
            [CrossHistoryBlock(model_dim, num_heads, ffn_mult, dropout) for _ in range(cross_layers)]
        )
        self.list_blocks = nn.ModuleList(
            [ListContextBlock(model_dim, num_heads, ffn_mult, dropout) for _ in range(list_layers)]
        )
        if self.use_cgc:
            self.cgc: CGCBlock | None = CGCBlock(
                model_dim=model_dim,
                num_shared_experts=num_shared_experts,
                num_task_experts=num_task_experts,
                ffn_mult=ffn_mult,
                dropout=dropout,
            )
            self.shared_post_norm: RMSNorm | None = None
            self.shared_post_ffn: SwiGLUFFN | None = None
            self.shared_post_drop: nn.Dropout | None = None
        else:
            self.cgc = None
            self.shared_post_norm = RMSNorm(model_dim)
            self.shared_post_ffn = SwiGLUFFN(model_dim, model_dim * ffn_mult, dropout=dropout)
            self.shared_post_drop = nn.Dropout(dropout)
        # One-way detached funnel residual: carts -> orders (forward help, no backward pollution).
        self.cart_to_order_proj = nn.Linear(model_dim, model_dim) if self.use_cart_to_order_residual else None
        self.cart_to_order_gate = (
            nn.Sequential(nn.Linear(model_dim * 2, model_dim), nn.Sigmoid())
            if self.use_cart_to_order_residual
            else None
        )
        self.task_heads = nn.ModuleDict(
            {
                task: nn.Sequential(
                    RMSNorm(model_dim),
                    nn.Linear(model_dim, model_dim // 2),
                    nn.SiLU(),
                    nn.Dropout(dropout),
                    nn.Linear(model_dim // 2, 1),
                )
                for task in TASKS
            }
        )

        pos = torch.arange(history_max_len)
        rel_pos = (pos.unsqueeze(1) - pos.unsqueeze(0)).clamp(min=0)
        causal_allowed = pos.unsqueeze(1) >= pos.unsqueeze(0)
        self.register_buffer("rel_pos", rel_pos, persistent=False)
        self.register_buffer("causal_allowed", causal_allowed, persistent=False)

    def encode_history(
        self,
        history_items: torch.Tensor,
        history_types: torch.Tensor,
        history_ts: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Right-padded [B, L] -> (encoded [B, L, D], mask [B, L])."""
        seq_len = history_items.size(1)
        mask = history_items.ne(0)
        if not mask.any(dim=1).all():
            raise ValueError("Every session must contain at least one observed history event")

        h = self.hist_in_proj(self.item_emb(history_items) + self.type_emb(history_types))
        if self.hist_pos_emb is not None:
            pos_ids = torch.arange(seq_len, device=history_items.device).unsqueeze(0)
            h = h + self.hist_pos_emb(pos_ids)
        h = h.masked_fill(~mask.unsqueeze(-1), 0.0)

        # Pairwise log2 time-gap buckets in seconds: |ts_i - ts_j| -> [0, num_time_buckets - 1]
        dt = (history_ts.unsqueeze(2) - history_ts.unsqueeze(1)).abs().float()
        time_b = torch.floor(torch.log2(dt + 1.0)).long().clamp(0, self.num_time_buckets - 1)
        rel_pos = self.rel_pos[:seq_len, :seq_len]
        causal = self.causal_allowed[:seq_len, :seq_len]

        for block in self.history_blocks:
            h = block(h, mask, rel_pos, time_b, causal)
        return h, mask

    def forward(
        self,
        candidates: torch.Tensor,
        dense: torch.Tensor,
        candidate_mask: torch.Tensor,
        history_items: torch.Tensor,
        history_types: torch.Tensor,
        history_ts: torch.Tensor,
    ) -> torch.Tensor:
        """Returns logits of shape [B, C, 3]."""
        hist, hist_mask = self.encode_history(history_items, history_types, history_ts)
        d_feat = self.dense_se(self.dense_norm(dense))
        cand = self.cand_in_proj(torch.cat([self.item_emb(candidates), d_feat], dim=-1))
        cand = cand.masked_fill(~candidate_mask.unsqueeze(-1), 0.0)

        for block in self.cross_blocks:
            cand = block(cand, hist, hist_mask)
            cand = cand.masked_fill(~candidate_mask.unsqueeze(-1), 0.0)

        for block in self.list_blocks:
            cand = block(cand, candidate_mask)

        if self.cgc is not None:
            h_tasks = self.cgc(cand, candidate_mask)
        else:
            assert self.shared_post_norm is not None and self.shared_post_ffn is not None and self.shared_post_drop is not None
            shared = (cand + self.shared_post_drop(self.shared_post_ffn(self.shared_post_norm(cand)))).masked_fill(
                ~candidate_mask.unsqueeze(-1), 0.0
            )
            h_tasks = {task: shared for task in TASKS}

        if self.use_cart_to_order_residual and self.cart_to_order_gate is not None and self.cart_to_order_proj is not None:
            h_cart_det = h_tasks["carts"].detach()
            gate_c2o = self.cart_to_order_gate(torch.cat([h_tasks["orders"], h_cart_det], dim=-1))
            h_tasks["orders"] = (h_tasks["orders"] + gate_c2o * self.cart_to_order_proj(h_cart_det)).masked_fill(
                ~candidate_mask.unsqueeze(-1), 0.0
            )

        logits = torch.cat([self.task_heads[task](h_tasks[task]) for task in TASKS], dim=-1)  # [B, C, 3]
        return logits.masked_fill(~candidate_mask.unsqueeze(-1), 0.0)


class _Vocab:
    """0 = PAD, 1 = OOV, 2..N = known aids fitted strictly on training data."""

    def __init__(self, aids: np.ndarray) -> None:
        self.aids = aids.astype(np.int32, copy=True)
        self.size = int(len(self.aids)) + 1  # highest valid index

    @classmethod
    def fit(cls, history: pl.DataFrame, candidates: pl.DataFrame, min_count: int = 2) -> "_Vocab":
        all_aids = pl.concat([history.select("aid"), candidates.select("aid")])
        agg = all_aids.group_by("aid").agg(pl.len().alias("c")).filter(pl.col("c") >= max(int(min_count), 1))
        if agg.height == 0:
            agg = all_aids.select("aid").unique()
        return cls(agg["aid"].sort().to_numpy())

    def map_df(self, frame: pl.DataFrame, col: str = "aid", out_col: str = "_idx") -> pl.DataFrame:
        mapping = pl.DataFrame({col: self.aids, out_col: np.arange(2, len(self.aids) + 2, dtype=np.int32)})
        return frame.join(mapping, on=col, how="left", maintain_order="left").with_columns(
            pl.col(out_col).fill_null(1).cast(pl.Int32)
        )

    def oov_stats(
        self,
        history: pl.DataFrame,
        candidates: pl.DataFrame,
        labels: pl.DataFrame | None = None,
    ) -> dict[str, float]:
        """Measure OOV rates across history tokens, candidates and ground-truth positives."""
        known = pl.DataFrame({"aid": self.aids, "_known": np.ones(len(self.aids), dtype=np.int8)})
        stats: dict[str, float] = {"vocab_items": float(len(self.aids))}
        if history.height:
            h_m = history.select("aid").join(known, on="aid", how="left")
            stats["history_tokens_total"] = float(h_m.height)
            stats["history_tokens_oov_rate"] = float(h_m["_known"].is_null().mean())
        if candidates.height:
            c_m = candidates.select("aid").join(known, on="aid", how="left")
            stats["candidates_total"] = float(c_m.height)
            stats["candidates_oov_rate"] = float(c_m["_known"].is_null().mean())
        if labels is not None and labels.height:
            pos = labels.filter(
                (pl.col("y_clicks") == 1) | (pl.col("y_carts") == 1) | (pl.col("y_orders") == 1)
            ).select("session", "aid")
            if pos.height:
                p_m = pos.join(known, on="aid", how="left")
                stats["gt_pos_total"] = float(p_m.height)
                stats["gt_pos_oov_rate"] = float(p_m["_known"].is_null().mean())
                cand_keys = candidates.select("session", "aid").unique()
                recalled = p_m.join(cand_keys, on=["session", "aid"], how="semi")
                unrecalled = p_m.join(cand_keys, on=["session", "aid"], how="anti")
                if recalled.height:
                    stats["gt_pos_recalled_oov_rate"] = float(recalled["_known"].is_null().mean())
                if unrecalled.height:
                    stats["gt_pos_unrecalled_oov_rate"] = float(unrecalled["_known"].is_null().mean())
        return stats


def _pack_request_data(
    frame: pl.DataFrame,
    history: pl.DataFrame,
    feature_cols: list[str],
    vocab: _Vocab,
    max_history_len: int,
    with_labels: bool = True,
    keep_frame: bool = True,
) -> dict[str, Any]:
    ordered = vocab.map_df(frame.sort(["session", "aid"]), "aid", "_cand_idx")
    sessions = ordered["session"].to_numpy()
    change = np.flatnonzero(np.concatenate([[True], sessions[1:] != sessions[:-1], [True]]))
    starts, ends = change[:-1], change[1:]
    unique_sessions = sessions[starts]

    # Build right-padded history arrays aligned to unique_sessions, strictly preserving event order.
    h_filtered = (
        history.with_row_index("_ev_ord")
        .join(pl.DataFrame({"session": unique_sessions}), on="session", how="semi")
        .sort("_ev_ord")
        .drop("_ev_ord")
    )
    h_mapped = (
        vocab.map_df(h_filtered, "aid", "_h_idx")
        .with_columns((pl.col("type").cast(pl.Int32) + 1).alias("_h_type"))
        .group_by("session", maintain_order=True)
        .agg(
            pl.col("_h_idx").tail(max_history_len).alias("items"),
            pl.col("_h_type").tail(max_history_len).alias("types"),
            pl.col("ts").tail(max_history_len).alias("tss"),
        )
    )
    h_lookup = {
        int(s): (its, tys, tss)
        for s, its, tys, tss in zip(
            h_mapped["session"].to_list(),
            h_mapped["items"].to_list(),
            h_mapped["types"].to_list(),
            h_mapped["tss"].to_list(),
        )
    }

    n_sess = len(unique_sessions)
    h_items = np.zeros((n_sess, max_history_len), dtype=np.int32)
    h_types = np.zeros((n_sess, max_history_len), dtype=np.int32)
    h_ts = np.zeros((n_sess, max_history_len), dtype=np.int64)
    for idx, sid in enumerate(unique_sessions.tolist()):
        its, tys, tss = h_lookup[int(sid)]
        L = len(its)
        h_items[idx, :L] = its
        h_types[idx, :L] = tys
        # Shift timestamps relative to the session's first retained event to keep float32 accurate.
        t0 = int(tss[0])
        h_ts[idx, :L] = [int(t) - t0 for t in tss]

    out: dict[str, Any] = {
        "cand_idx": ordered["_cand_idx"].to_numpy().astype(np.int64, copy=False),
        "dense": ordered.select(feature_cols).to_numpy().astype(np.float32, copy=False),
        "starts": starts,
        "ends": ends,
        "h_items": h_items,
        "h_types": h_types,
        "h_ts": h_ts,
    }
    if keep_frame:
        out["frame"] = ordered.drop("_cand_idx")
    if with_labels and all(f"y_{t}" in ordered.columns for t in TASKS):
        out["y"] = ordered.select([f"y_{t}" for t in TASKS]).to_numpy().astype(np.float32, copy=False)
    del ordered
    return out


def _collate_requests(
    packed: dict[str, Any],
    gidx: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
) -> dict[str, torch.Tensor]:
    starts, ends = packed["starts"][gidx], packed["ends"][gidx]
    bsz = len(gidx)
    max_c = int((ends - starts).max())
    fdim = packed["dense"].shape[1]

    cands = np.zeros((bsz, max_c), dtype=np.int64)
    dense = np.zeros((bsz, max_c, fdim), dtype=np.float32)
    cmask = np.zeros((bsz, max_c), dtype=np.bool_)
    yb = np.zeros((bsz, max_c, len(TASKS)), dtype=np.float32) if "y" in packed else None

    for i, (s, e) in enumerate(zip(starts, ends)):
        L = e - s
        cands[i, :L] = packed["cand_idx"][s:e]
        dense[i, :L] = (packed["dense"][s:e] - mean) / std
        cmask[i, :L] = True
        if yb is not None:
            yb[i, :L] = packed["y"][s:e]

    h_items = packed["h_items"][gidx]
    max_h = max(int((h_items != 0).sum(axis=1).max()), 1)
    batch = {
        "candidates": torch.from_numpy(cands),
        "dense": torch.from_numpy(dense),
        "candidate_mask": torch.from_numpy(cmask),
        "history_items": torch.from_numpy(h_items[:, :max_h]).long(),
        "history_types": torch.from_numpy(packed["h_types"][gidx, :max_h]).long(),
        "history_ts": torch.from_numpy(packed["h_ts"][gidx, :max_h]).long(),
    }
    if yb is not None:
        batch["labels"] = torch.from_numpy(yb)
    return batch


class HSTUPrecisionRanker:
    def __init__(self, feature_cols: list[str], cfg: dict[str, Any], seed: int = 2026) -> None:
        self.feature_cols = list(feature_cols)
        self.cfg = cfg
        self.seed = seed
        self.device = torch.device("cuda" if torch.cuda.is_available() and cfg.get("use_cuda", True) else "cpu")
        self.vocab: _Vocab | None = None
        self.mean: np.ndarray | None = None
        self.std: np.ndarray | None = None
        self.model: HSTURequestRankerNet | None = None
        self.oov_diagnostics: dict[str, dict[str, float]] = {}

    def fit(
        self,
        train_frame: pl.DataFrame,
        train_history: pl.DataFrame,
        val_frame: pl.DataFrame | None = None,
        val_history: pl.DataFrame | None = None,
        val_labels: pl.DataFrame | None = None,
    ) -> "HSTUPrecisionRanker":
        cfg = self.cfg
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)

        max_len = int(cfg.get("history_max_len", 50))
        self.vocab = _Vocab.fit(train_history, train_frame, min_count=int(cfg.get("min_item_count", 2)))
        tr_oov = self.vocab.oov_stats(train_history, train_frame)
        self.oov_diagnostics["train"] = tr_oov
        LOGGER.info(
            "hstu vocab=%d | train OOV: hist=%.2f%%, cand=%.2f%%",
            len(self.vocab.aids),
            100.0 * tr_oov.get("history_tokens_oov_rate", 0.0),
            100.0 * tr_oov.get("candidates_oov_rate", 0.0),
        )
        if val_frame is not None and val_history is not None:
            va_oov = self.vocab.oov_stats(val_history, val_frame, val_labels)
            self.oov_diagnostics["val"] = va_oov
            LOGGER.info(
                "hstu val OOV: hist=%.2f%%, cand=%.2f%%, gt_pos=%.2f%% (recalled=%.2f%%, unrecalled=%.2f%%)",
                100.0 * va_oov.get("history_tokens_oov_rate", 0.0),
                100.0 * va_oov.get("candidates_oov_rate", 0.0),
                100.0 * va_oov.get("gt_pos_oov_rate", 0.0),
                100.0 * va_oov.get("gt_pos_recalled_oov_rate", 0.0),
                100.0 * va_oov.get("gt_pos_unrecalled_oov_rate", 0.0),
            )
        packed_tr = _pack_request_data(
            train_frame, train_history, self.feature_cols, self.vocab, max_len, with_labels=True, keep_frame=False
        )
        self.mean, self.std = _fit_standardizer(packed_tr["dense"])
        packed_va = (
            _pack_request_data(val_frame, val_history, self.feature_cols, self.vocab, max_len, with_labels=False)
            if val_frame is not None and val_history is not None
            else None
        )

        self.model = HSTURequestRankerNet(
            num_items=self.vocab.size,
            dense_dim=len(self.feature_cols),
            embedding_dim=int(cfg.get("embedding_dim", 32)),
            model_dim=int(cfg.get("model_dim", 128)),
            num_heads=int(cfg.get("num_heads", 4)),
            history_layers=int(cfg.get("history_layers", 3)),
            cross_layers=int(cfg.get("cross_layers", 2)),
            list_layers=int(cfg.get("list_layers", 1)),
            ffn_mult=int(cfg.get("ffn_mult", 2)),
            history_max_len=max_len,
            num_time_buckets=int(cfg.get("num_time_buckets", 32)),
            num_shared_experts=int(cfg.get("num_shared_experts", 2)),
            num_task_experts=int(cfg.get("num_task_experts", 2)),
            dropout=float(cfg.get("dropout", 0.1)),
            history_encoder=str(cfg.get("history_encoder", "hstu")),
            use_cgc=bool(cfg.get("use_cgc", True)),
            use_cart_to_order_residual=bool(cfg.get("use_cart_to_order_residual", True)),
        ).to(self.device)

        epochs = int(cfg.get("epochs", 10))
        batch_size = int(cfg.get("batch_size", 64))
        lr = float(cfg.get("learning_rate", 1e-3))
        wd = float(cfg.get("weight_decay", 1e-4))
        patience = int(cfg.get("patience", 3))
        tw = tuple(float(w) for w in cfg.get("task_weights", [0.15, 0.30, 0.55]))
        sw_mode = str(cfg.get("session_weight_mode", "uniform"))
        eval_k = int(cfg.get("eval_topk", 20))
        use_amp = self.device.type == "cuda"

        opt = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=wd)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1), eta_min=lr * 0.05)
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

        n_groups = len(packed_tr["starts"])
        best_score = -1.0
        best_state: dict[str, torch.Tensor] | None = None
        stale = 0

        for epoch in range(1, epochs + 1):
            self.model.train()
            perm = rng.permutation(n_groups)
            total_loss = 0.0
            steps = 0
            for i0 in range(0, n_groups, batch_size):
                gidx = perm[i0 : i0 + batch_size]
                batch = _collate_requests(packed_tr, gidx, self.mean, self.std)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=use_amp):
                    logits = self.model(
                        batch["candidates"].to(self.device),
                        batch["dense"].to(self.device),
                        batch["candidate_mask"].to(self.device),
                        batch["history_items"].to(self.device),
                        batch["history_types"].to(self.device),
                        batch["history_ts"].to(self.device),
                    )
                    loss = listwise_multitask_loss(
                        logits,
                        batch["labels"].to(self.device),
                        batch["candidate_mask"].to(self.device),
                        task_weights=tw,
                        session_weight_mode=sw_mode,
                        eval_k=eval_k,
                    )
                if not torch.isfinite(loss):
                    raise FloatingPointError("Non-finite HSTU ranker loss")
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 5.0)
                scaler.step(opt)
                scaler.update()
                total_loss += float(loss.item())
                steps += 1
            scheduler.step()

            msg = f"hstu epoch {epoch}/{epochs}: train_loss={total_loss / max(steps, 1):.4f}"
            if packed_va is not None and val_labels is not None:
                scored_va = self._score_packed(packed_va, batch_size=batch_size * 2)
                m = evaluate_ranking(scored_va, val_labels, {t: f"hstu_{t}" for t in TASKS}, k=20)
                val_rec = m["weighted_recall@20"]
                msg += f" | val_weighted_recall@20={val_rec:.4f}"
                if val_rec > best_score + 1e-6:
                    best_score = val_rec
                    best_state = copy.deepcopy(self.model.state_dict())
                    stale = 0
                else:
                    stale += 1
                    if stale >= patience:
                        LOGGER.info(msg + " (early stop)")
                        break
            LOGGER.info(msg)

        if best_state is not None:
            self.model.load_state_dict(best_state)
        return self

    @torch.no_grad()
    def _score_packed(self, packed: dict[str, Any], batch_size: int = 128) -> pl.DataFrame:
        assert self.model is not None and self.mean is not None and self.std is not None
        self.model.eval()
        n_rows = packed["frame"].height
        out = np.empty((n_rows, len(TASKS)), dtype=np.float32)
        n_groups = len(packed["starts"])
        for i0 in range(0, n_groups, batch_size):
            gidx = np.arange(i0, min(i0 + batch_size, n_groups))
            batch = _collate_requests(packed, gidx, self.mean, self.std)
            logits = self.model(
                batch["candidates"].to(self.device),
                batch["dense"].to(self.device),
                batch["candidate_mask"].to(self.device),
                batch["history_items"].to(self.device),
                batch["history_types"].to(self.device),
                batch["history_ts"].to(self.device),
            ).cpu().numpy()
            for bi, gi in enumerate(gidx):
                s, e = packed["starts"][gi], packed["ends"][gi]
                out[s:e] = logits[bi, : e - s]
        return packed["frame"].with_columns(
            [pl.Series(f"hstu_{t}", out[:, i], dtype=pl.Float32) for i, t in enumerate(TASKS)]
        )

    def score(self, frame: pl.DataFrame, history: pl.DataFrame) -> pl.DataFrame:
        if self.model is None or self.vocab is None:
            raise RuntimeError("HSTU ranker is not fitted")
        max_len = int(self.cfg.get("history_max_len", 50))
        packed = _pack_request_data(frame, history, self.feature_cols, self.vocab, max_len, with_labels=False)
        return self._score_packed(packed, batch_size=int(self.cfg.get("batch_size", 64)) * 2)
