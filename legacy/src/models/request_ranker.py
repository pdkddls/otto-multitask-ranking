from __future__ import annotations

import torch
from torch import nn

from .layers import MLP, SwiGLUFFN
from .multitask import TASK_NAMES


class RMSNorm(nn.Module):
    """Small compatibility implementation of RMSNorm for the ranker backbone."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Squaring FP16 activations can overflow before normalization.
        normalized = x.float() * torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return normalized.to(x.dtype) * self.weight.to(x.dtype)


class CausalHistoryBlock(nn.Module):
    """Pre-norm causal self-attention block for one shared session history."""

    def __init__(
        self,
        model_dim: int,
        num_heads: int,
        ffn_hidden_dim: int,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if model_dim % num_heads != 0:
            raise ValueError("model_dim must be divisible by num_heads")
        self.norm_attn = RMSNorm(model_dim)
        self.attention = nn.MultiheadAttention(
            model_dim,
            num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.norm_ffn = RMSNorm(model_dim)
        # Dropout is applied once on the residual branch below.
        self.ffn = SwiGLUFFN(model_dim, ffn_hidden_dim, dropout=0.0)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        causal_mask: torch.Tensor,
        key_padding_mask: torch.Tensor,
    ) -> torch.Tensor:
        normalized = self.norm_attn(x)
        attended, _ = self.attention(
            normalized,
            normalized,
            normalized,
            attn_mask=causal_mask,
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )
        x = x + self.dropout(attended)
        return x + self.dropout(self.ffn(self.norm_ffn(x)))


class CandidateHistoryCrossAttention(nn.Module):
    """Candidate queries shared history without candidate-to-candidate leakage."""

    def __init__(
        self,
        model_dim: int,
        num_heads: int,
        ffn_hidden_dim: int,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if model_dim % num_heads != 0:
            raise ValueError("model_dim must be divisible by num_heads")
        self.norm_query = RMSNorm(model_dim)
        self.norm_history = RMSNorm(model_dim)
        self.attention = nn.MultiheadAttention(
            model_dim,
            num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.norm_ffn = RMSNorm(model_dim)
        self.ffn = SwiGLUFFN(model_dim, ffn_hidden_dim, dropout=0.0)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        candidates: torch.Tensor,
        history: torch.Tensor,
        history_mask: torch.Tensor,
    ) -> torch.Tensor:
        normalized_history = self.norm_history(history)
        attended, _ = self.attention(
            self.norm_query(candidates),
            normalized_history,
            normalized_history,
            key_padding_mask=~history_mask,
            need_weights=False,
        )
        candidates = candidates + self.dropout(attended)
        return candidates + self.dropout(self.ffn(self.norm_ffn(candidates)))


class AutoSplitCandidateTokenizer(nn.Module):
    """Learn several latent feature tokens and mix only within each candidate.

    Pool before history cross-attention: history lookup still uses one query
    per candidate. Tokenization and the cross blocks already provide FFNs,
    so this small feature mixer only adds an attention residual.
    """

    def __init__(
        self, input_dim: int, model_dim: int, num_heads: int,
        num_tokens: int = 4, dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if num_tokens < 2:
            raise ValueError("candidate_num_tokens must be >= 2")
        self.num_tokens = num_tokens
        self.model_dim = model_dim
        self.projection = MLP(input_dim, [model_dim * 2], num_tokens * model_dim, dropout)
        self.norm_features = RMSNorm(model_dim)
        self.feature_attention = nn.MultiheadAttention(
            model_dim, num_heads, dropout=dropout, batch_first=True,
        )
        self.dropout = nn.Dropout(dropout)
        self.norm_output = RMSNorm(model_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, candidate_count, _ = x.shape
        # Candidates are separate batch elements, not positions in one long
        # sequence: no candidate can attend to a different candidate here.
        tokens = self.projection(x).reshape(
            batch_size * candidate_count, self.num_tokens, self.model_dim,
        )
        normalized = self.norm_features(tokens)
        mixed, _ = self.feature_attention(
            normalized, normalized, normalized, need_weights=False,
        )
        tokens = tokens + self.dropout(mixed)
        pooled = self.norm_output(tokens.mean(dim=1))
        return pooled.reshape(batch_size, candidate_count, self.model_dim)


class RequestUnifiedRanker(nn.Module):
    """Request-level scalable multi-objective precision ranker.

    The history is encoded once per session.  Candidate tokens then query the
    shared history in parallel, so increasing the number of candidates does
    not repeat the expensive history self-attention computation.
    """

    def __init__(
        self,
        num_items: int,
        dense_dim: int,
        embedding_dim: int = 32,
        model_dim: int = 128,
        num_heads: int = 8,
        history_layers: int = 4,
        cross_layers: int = 2,
        ffn_mult: int = 4,
        history_max_len: int = 50,
        dropout: float = 0.1,
        time_num_buckets: int = 32,
        candidate_num_tokens: int = 4,
    ) -> None:
        super().__init__()
        if model_dim < 1 or num_heads < 1 or model_dim % num_heads != 0:
            raise ValueError("model_dim must be divisible by a positive num_heads")
        if history_layers < 1 or cross_layers < 1 or ffn_mult < 1:
            raise ValueError("history_layers, cross_layers and ffn_mult must be >= 1")
        if history_max_len < 1:
            raise ValueError("history_max_len must be >= 1")
        if time_num_buckets < 3:
            raise ValueError("time_num_buckets must be >= 3")

        self.history_max_len = int(history_max_len)
        self.model_dim = int(model_dim)
        self.dense_dim = int(dense_dim)
        self.time_num_buckets = int(time_num_buckets)
        self.history_time_encoding = "log_bucket_inter_event_gap_seconds"
        self.item_embedding = nn.Embedding(num_items + 1, embedding_dim, padding_idx=0)
        self.type_embedding = nn.Embedding(4, embedding_dim, padding_idx=0)
        self.history_projection = nn.Linear(embedding_dim, model_dim)
        self.position_embedding = nn.Embedding(history_max_len, model_dim)
        self.time_embedding = nn.Embedding(time_num_buckets, model_dim, padding_idx=0)
        self.dense_norm = nn.LayerNorm(dense_dim) if dense_dim > 0 else nn.Identity()
        self.candidate_tokenizer = AutoSplitCandidateTokenizer(
            embedding_dim + dense_dim,
            model_dim,
            num_heads,
            candidate_num_tokens,
            dropout,
        )
        ffn_hidden_dim = model_dim * ffn_mult
        self.history_blocks = nn.ModuleList(
            [
                CausalHistoryBlock(model_dim, num_heads, ffn_hidden_dim, dropout)
                for _ in range(history_layers)
            ]
        )
        self.cross_blocks = nn.ModuleList(
            [
                CandidateHistoryCrossAttention(
                    model_dim,
                    num_heads,
                    ffn_hidden_dim,
                    dropout,
                )
                for _ in range(cross_layers)
            ]
        )
        self.task_heads = nn.ModuleDict(
            {
                task: MLP(model_dim, [max(model_dim // 2, 8)], 1, dropout)
                for task in TASK_NAMES
            }
        )
        self.register_buffer(
            "causal_mask",
            torch.triu(
                torch.ones(history_max_len, history_max_len, dtype=torch.bool),
                diagonal=1,
            ),
            persistent=False,
        )

    def encode_history(
        self,
        history_items: torch.Tensor,
        history_types: torch.Tensor,
        history_time_gaps: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if history_items.dim() != 2 or history_types.shape != history_items.shape:
            raise ValueError("history_items and history_types must have shape [batch, history]")
        length = history_items.size(1)
        if not 1 <= length <= self.history_max_len:
            raise ValueError("history length must be between 1 and history_max_len")
        history_mask = history_items.ne(0)
        if not history_mask.any(dim=1).all():
            raise ValueError("Each session must contain at least one observed history item")
        # Right padding guarantees every causal query has at least one valid
        # key. Left padding can produce all-masked rows and NaN in MHA's
        # eval fast path, even if the training path happens to return zeros.
        if (history_mask[:, 1:] & ~history_mask[:, :-1]).any():
            raise ValueError("Request ranker histories must be right-padded (valid items before PAD)")
        if history_time_gaps is None or history_time_gaps.shape != history_items.shape:
            raise ValueError("history_time_gaps in seconds is required and must match history_items")
        if history_time_gaps.device != history_items.device:
            raise ValueError("history_time_gaps must be on the same device as history_items")
        if not torch.isfinite(history_time_gaps).all() or (history_time_gaps < 0).any():
            raise ValueError("history_time_gaps must be finite and non-negative")
        # PAD=0; valid zero gaps use bucket 1. Fixed log buckets require no
        # validation/test fitting. Gaps refer only to the preceding event,
        # so appending a later event cannot change earlier input tokens.
        time_buckets = (
            torch.floor(torch.log2(history_time_gaps.float() + 1.0)).long() + 1
        ).clamp(max=self.time_num_buckets - 1)
        time_buckets = time_buckets.masked_fill(~history_mask, 0)
        positions = torch.arange(length, device=history_items.device).unsqueeze(0)
        history = self.history_projection(
            self.item_embedding(history_items) + self.type_embedding(history_types)
        )
        history = history + self.position_embedding(positions) + self.time_embedding(time_buckets)
        history = history.masked_fill(~history_mask.unsqueeze(-1), 0.0)
        causal_mask = self.causal_mask[:length, :length]
        for block in self.history_blocks:
            history = block(history, causal_mask, ~history_mask)
            history = history.masked_fill(~history_mask.unsqueeze(-1), 0.0)
        return history, history_mask

    def score_candidates(
        self,
        candidates: torch.Tensor,
        dense: torch.Tensor,
        history: torch.Tensor,
        history_mask: torch.Tensor,
        candidate_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        if candidates.dim() != 2 or dense.dim() != 3:
            raise ValueError("candidates must be [batch, candidates] and dense [batch, candidates, features]")
        if dense.shape[:2] != candidates.shape:
            raise ValueError("dense candidate dimensions must match candidates")
        if dense.size(-1) != self.dense_dim:
            raise ValueError("dense feature dimension does not match dense_dim")
        if history.dim() != 3 or history.shape[:2] != history_mask.shape:
            raise ValueError("history and history_mask dimensions do not match")
        if history.size(0) != candidates.size(0) or history.size(-1) != self.model_dim:
            raise ValueError("history batch/model dimensions do not match candidates")
        if not history_mask.any(dim=1).all():
            raise ValueError("Each session must contain at least one valid history key")
        if candidate_mask is None:
            candidate_mask = candidates.ne(0)
        if candidate_mask.shape != candidates.shape or candidate_mask.dtype != torch.bool:
            raise ValueError("candidate_mask must be bool and match candidates")
        if (candidate_mask & candidates.eq(0)).any():
            raise ValueError("A valid candidate cannot use the PAD item index")
        candidate_tokens = self.candidate_tokenizer(
            torch.cat(
                [
                    self.item_embedding(candidates),
                    self.dense_norm(dense),
                ],
                dim=-1,
            )
        )
        for block in self.cross_blocks:
            candidate_tokens = block(candidate_tokens, history, history_mask)
        outputs = {
            task: self.task_heads[task](candidate_tokens).squeeze(-1)
            for task in TASK_NAMES
        }
        return {
            task: logits.masked_fill(~candidate_mask, 0.0)
            for task, logits in outputs.items()
        }

    def forward(
        self,
        candidates: torch.Tensor,
        history_items: torch.Tensor,
        history_types: torch.Tensor,
        dense: torch.Tensor,
        candidate_mask: torch.Tensor | None = None,
        history_time_gaps: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        history, history_mask = self.encode_history(history_items, history_types, history_time_gaps)
        return self.score_candidates(
            candidates,
            dense,
            history,
            history_mask,
            candidate_mask,
        )
