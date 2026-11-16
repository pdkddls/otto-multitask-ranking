from __future__ import annotations

from typing import Iterable

import torch
from torch import nn


class MLP(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dims: Iterable[int],
        output_dim: int | None = None,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        dims = [input_dim, *hidden_dims]
        layers: list[nn.Module] = []
        for a, b in zip(dims[:-1], dims[1:]):
            layers.extend([nn.Linear(a, b), nn.ReLU(), nn.Dropout(dropout)])
        if output_dim is not None:
            last = dims[-1] if len(dims) > 1 else input_dim
            layers.append(nn.Linear(last, output_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class DINAttention(nn.Module):
    def __init__(self, embedding_dim: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.attention = MLP(embedding_dim * 4, [embedding_dim * 2, embedding_dim], 1, dropout)

    def forward(
        self,
        query: torch.Tensor,
        keys: torch.Tensor,
        mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        length = keys.size(1)
        q = query.unsqueeze(1).expand(-1, length, -1)
        interaction = torch.cat([q, keys, q - keys, q * keys], dim=-1)
        logits = self.attention(interaction).squeeze(-1)
        logits = logits.masked_fill(~mask, -1e9)
        weights = torch.softmax(logits, dim=1)
        weights = weights * mask.float()
        weights = weights / weights.sum(dim=1, keepdim=True).clamp_min(1e-8)
        interest = torch.bmm(weights.unsqueeze(1), keys).squeeze(1)
        return interest, weights


class FactorizationMachineInteraction(nn.Module):
    """Parameter-free second-order interaction over semantic field vectors."""

    def forward(self, fields: torch.Tensor) -> torch.Tensor:
        if fields.dim() != 3:
            raise ValueError("fields must have shape [batch, fields, embedding_dim]")
        summed = fields.sum(dim=1)
        return 0.5 * (summed * summed - (fields * fields).sum(dim=1))


class SwiGLUFFN(nn.Module):
    """LLM-style gated FFN used by the unified ranking backbone."""

    def __init__(self, dim: int, hidden_dim: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(dim, hidden_dim)
        self.up_proj = nn.Linear(dim, hidden_dim)
        self.down_proj = nn.Linear(hidden_dim, dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gated = torch.nn.functional.silu(self.gate_proj(x)) * self.up_proj(x)
        return self.dropout(self.down_proj(gated))


class UnifiedTransformerBlock(nn.Module):
    """Pre-norm causal Transformer block with semantic-group FFNs."""

    def __init__(
        self,
        model_dim: int,
        num_heads: int,
        ffn_hidden_dim: int,
        num_groups: int = 3,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if model_dim % num_heads != 0:
            raise ValueError("model_dim must be divisible by num_heads")
        self.norm_attn = GroupLayerNorm(model_dim, num_groups=num_groups)
        self.attention = nn.MultiheadAttention(
            model_dim,
            num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.norm_ffn = GroupLayerNorm(model_dim, num_groups=num_groups)
        self.group_ffns = nn.ModuleList(
            [SwiGLUFFN(model_dim, ffn_hidden_dim, dropout) for _ in range(num_groups)]
        )
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        group_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        key_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        attn_input = self.norm_attn(x, group_ids)
        attended, _ = self.attention(
            attn_input,
            attn_input,
            attn_input,
            attn_mask=attention_mask,
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )
        x = x + self.dropout(attended)

        ffn_input = self.norm_ffn(x, group_ids)
        ffn_output = torch.zeros_like(ffn_input)
        for group_id, ffn in enumerate(self.group_ffns):
            mask = group_ids.eq(group_id).unsqueeze(-1)
            ffn_output = torch.where(mask, ffn(ffn_input), ffn_output)
        return x + self.dropout(ffn_output)


class GroupLayerNorm(nn.Module):
    """LayerNorm with separate affine parameters for semantic token groups.

    The hybrid ranker has sequence tokens, candidate tokens and context
    (dense-feature) tokens.  Their activation distributions are different, so
    sharing one LayerNorm across all token types can wash out useful signals.
    ``group_ids`` contains one integer group id per token.
    """

    def __init__(self, normalized_dim: int, num_groups: int = 3) -> None:
        super().__init__()
        if num_groups < 1:
            raise ValueError("num_groups must be >= 1")
        self.norms = nn.ModuleList(
            [nn.LayerNorm(normalized_dim) for _ in range(num_groups)]
        )

    def forward(self, x: torch.Tensor, group_ids: torch.Tensor) -> torch.Tensor:
        if group_ids.dim() == 1:
            group_ids = group_ids.unsqueeze(0).expand(x.size(0), -1)
        if group_ids.shape[:2] != x.shape[:2]:
            raise ValueError("group_ids must have shape [batch, tokens]")
        out = torch.zeros_like(x)
        for group_id, norm in enumerate(self.norms):
            mask = group_ids.eq(group_id).unsqueeze(-1)
            out = torch.where(mask, norm(x), out)
        return out


class PerTokenFFN(nn.Module):
    """Mixed-parameter FFN: shared sequence FFN, group-specific NS FFNs."""

    def __init__(
        self,
        dim: int,
        hidden_dim: int,
        num_groups: int = 3,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.ffns = nn.ModuleList(
            [MLP(dim, [hidden_dim], dim, dropout) for _ in range(num_groups)]
        )

    def forward(self, x: torch.Tensor, group_ids: torch.Tensor) -> torch.Tensor:
        if group_ids.dim() == 1:
            group_ids = group_ids.unsqueeze(0).expand(x.size(0), -1)
        out = torch.zeros_like(x)
        for group_id, ffn in enumerate(self.ffns):
            mask = group_ids.eq(group_id).unsqueeze(-1)
            out = torch.where(mask, ffn(x), out)
        return out


class RankMixerInspiredBlock(nn.Module):
    """Experimental RankMixer-inspired token mixing block.

    The mixer replaces quadratic self-attention with a learned linear mixing
    across the fixed token axis, while PerTokenFFN preserves semantic
    heterogeneity between sequence and non-sequence tokens.  This is a
    practical ablation module, not a line-by-line reproduction of the
    industrial RankMixer implementation.
    """

    def __init__(
        self,
        num_tokens: int,
        dim: int,
        ffn_hidden_dim: int,
        num_groups: int = 3,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if num_tokens < 1:
            raise ValueError("num_tokens must be >= 1")
        self.norm_tokens = GroupLayerNorm(dim, num_groups=num_groups)
        self.token_mixing = nn.Linear(num_tokens, num_tokens, bias=False)
        self.norm_ffn = GroupLayerNorm(dim, num_groups=num_groups)
        self.per_token_ffn = PerTokenFFN(
            dim,
            ffn_hidden_dim,
            num_groups=num_groups,
            dropout=dropout,
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, group_ids: torch.Tensor) -> torch.Tensor:
        # [B, T, D] -> [B, D, T] so Linear mixes tokens for every feature
        # channel.  This avoids the attention score matrix in this experiment.
        mixed = self.token_mixing(
            self.norm_tokens(x, group_ids).transpose(1, 2)
        ).transpose(1, 2)
        x = x + self.dropout(mixed)
        ffn_out = self.per_token_ffn(self.norm_ffn(x, group_ids), group_ids)
        return x + self.dropout(ffn_out)
