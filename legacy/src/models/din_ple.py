from __future__ import annotations

import torch
from torch import nn

from .layers import (
    DINAttention,
    FactorizationMachineInteraction,
    MLP,
    RankMixerInspiredBlock,
    UnifiedTransformerBlock,
)
from .multitask import MMoE, PLE, SharedBottom


class DINMultiTaskModel(nn.Module):
    def __init__(
        self,
        num_items: int,
        dense_dim: int,
        embedding_dim: int = 32,
        expert_dim: int = 64,
        architecture: str = "ple",
        num_shared_experts: int = 2,
        num_task_experts: int = 1,
        dropout: float = 0.1,
        ple_levels: int = 2,
        backbone: str = "din",
        history_max_len: int = 50,
        rank_mixer_layers: int = 2,
        rank_mixer_ffn_mult: int = 2,
        frontier_interactions: bool = False,
        strategy_feature_indices: list[int] | None = None,
        strategy_aware_gate: bool = False,
        explicit_fm_interaction: bool = False,
        unified_model_dim: int = 64,
        unified_num_heads: int = 4,
        unified_layers: int = 2,
        unified_ffn_mult: int = 4,
    ) -> None:
        super().__init__()
        if history_max_len < 1:
            raise ValueError("history_max_len must be >= 1")
        self.item_embedding = nn.Embedding(num_items + 1, embedding_dim, padding_idx=0)
        self.type_embedding = nn.Embedding(4, embedding_dim, padding_idx=0)
        self.din = DINAttention(embedding_dim, dropout)
        self.dense_norm = nn.LayerNorm(dense_dim) if dense_dim > 0 else nn.Identity()
        self.use_strategy_gate = bool(frontier_interactions or strategy_aware_gate)
        self.use_fm_interaction = bool(frontier_interactions or explicit_fm_interaction)
        strategy_indices = strategy_feature_indices or []
        if any(i < 0 or i >= dense_dim for i in strategy_indices):
            raise ValueError("strategy_feature_indices must index dense features")
        self.register_buffer(
            "strategy_feature_indices",
            torch.tensor(strategy_indices, dtype=torch.long),
            persistent=False,
        )
        self.strategy_feature_dim = len(strategy_indices)
        if self.use_strategy_gate:
            self.strategy_projection = (
                MLP(self.strategy_feature_dim, [embedding_dim * 2], embedding_dim, dropout)
                if self.strategy_feature_dim > 0
                else None
            )
            self.strategy_gate = (
                nn.Linear(self.strategy_feature_dim, embedding_dim)
                if self.strategy_feature_dim > 0
                else None
            )
        if self.use_fm_interaction:
            self.dense_field_projection = (
                MLP(dense_dim, [embedding_dim * 2], embedding_dim, dropout)
                if dense_dim > 0
                else None
            )
            self.fm_interaction = FactorizationMachineInteraction()
            self.fm_projection = nn.Sequential(
                nn.Linear(embedding_dim, embedding_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
            )
        self.backbone = str(backbone).lower()
        self.history_max_len = int(history_max_len)
        if self.backbone in {"unified_transformer", "onetrans_lite", "llm_ranker"}:
            if unified_layers < 1 or unified_model_dim < 1 or unified_ffn_mult < 1:
                raise ValueError("Invalid unified Transformer configuration")
            if unified_model_dim % unified_num_heads != 0:
                raise ValueError("unified_model_dim must be divisible by unified_num_heads")
            self.unified_model_dim = int(unified_model_dim)
            self.unified_input_projection = nn.Linear(embedding_dim, unified_model_dim)
            self.unified_position_embedding = nn.Embedding(history_max_len, unified_model_dim)
            self.unified_candidate_tokenizer = MLP(
                embedding_dim + dense_dim,
                [unified_model_dim * 2],
                unified_model_dim,
                dropout,
            )
            self.unified_context_tokenizer = (
                MLP(dense_dim, [unified_model_dim * 2], unified_model_dim, dropout)
                if dense_dim > 0
                else None
            )
            self.unified_output_projection = nn.Linear(unified_model_dim, embedding_dim)
            self.unified_blocks = nn.ModuleList(
                [
                    UnifiedTransformerBlock(
                        model_dim=unified_model_dim,
                        num_heads=unified_num_heads,
                        ffn_hidden_dim=unified_model_dim * unified_ffn_mult,
                        num_groups=3,
                        dropout=dropout,
                    )
                    for _ in range(unified_layers)
                ]
            )
            token_count = history_max_len + 2
            allowed = torch.zeros(token_count, token_count, dtype=torch.bool)
            allowed[:history_max_len, :history_max_len] = torch.tril(
                torch.ones(history_max_len, history_max_len, dtype=torch.bool)
            )
            allowed[history_max_len:, :] = True
            self.register_buffer(
                "unified_attention_mask",
                ~allowed,
                persistent=False,
            )
        elif self.backbone in {"din_rankmixer", "mtgr_rankmixer", "unified_rankmixer"}:
            if rank_mixer_layers < 1:
                raise ValueError("rank_mixer_layers must be >= 1")
            # Unified tokenization: historical events, candidate item and the
            # candidate-specific dense/cross features are all represented as
            # tokens before the mixer.  The candidate and context tokens are
            # independent per row, so candidates cannot leak into one another.
            self.position_embedding = nn.Embedding(history_max_len, embedding_dim)
            self.candidate_tokenizer = MLP(
                embedding_dim + dense_dim,
                [embedding_dim * 2],
                embedding_dim,
                dropout,
            )
            self.context_tokenizer = (
                MLP(dense_dim, [embedding_dim * 2], embedding_dim, dropout)
                if dense_dim > 0
                else None
            )
            self.rank_mixer = nn.ModuleList(
                [
                    RankMixerInspiredBlock(
                        num_tokens=history_max_len + 2,
                        dim=embedding_dim,
                        ffn_hidden_dim=max(embedding_dim, embedding_dim * rank_mixer_ffn_mult),
                        num_groups=3,
                        dropout=dropout,
                    )
                    for _ in range(rank_mixer_layers)
                ]
            )
        elif self.backbone != "din":
            raise ValueError(f"Unknown backbone: {backbone}")

        input_dim = embedding_dim * 3 + dense_dim
        if self.use_strategy_gate:
            # strategy_context and explicit second-order FM interaction
            input_dim += embedding_dim
        if self.use_fm_interaction:
            input_dim += embedding_dim
        architecture = architecture.lower()
        if architecture == "shared_bottom":
            self.head = SharedBottom(input_dim, expert_dim, dropout)
        elif architecture == "mmoe":
            self.head = MMoE(input_dim, expert_dim, num_experts=max(3, num_shared_experts + num_task_experts), dropout=dropout)
        elif architecture == "ple":
            self.head = PLE(
                input_dim,
                expert_dim,
                num_shared_experts,
                num_task_experts,
                dropout,
                num_levels=ple_levels,
            )
        else:
            raise ValueError(f"Unknown architecture: {architecture}")

    def forward(
        self,
        candidate: torch.Tensor,
        history_items: torch.Tensor,
        history_types: torch.Tensor,
        dense: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        query = self.item_embedding(candidate)
        mask = history_items.ne(0)
        keys = self.item_embedding(history_items) + self.type_embedding(history_types)
        dense = self.dense_norm(dense)
        candidate_context: torch.Tensor | None = None

        if self.backbone in {"unified_transformer", "onetrans_lite", "llm_ranker"}:
            if history_items.size(1) != self.history_max_len:
                raise ValueError(
                    "history_items length must equal history_max_len for the unified Transformer backbone"
                )
            positions = torch.arange(
                self.history_max_len, device=history_items.device
            ).unsqueeze(0)
            history_tokens = self.unified_input_projection(keys)
            history_tokens = history_tokens + self.unified_position_embedding(positions)
            history_tokens = history_tokens * mask.unsqueeze(-1).to(history_tokens.dtype)
            candidate_token = self.unified_candidate_tokenizer(
                torch.cat([query, dense], dim=-1)
            ).unsqueeze(1)
            if self.unified_context_tokenizer is None:
                context_token = torch.zeros_like(candidate_token)
            else:
                context_token = self.unified_context_tokenizer(dense).unsqueeze(1)
            tokens = torch.cat([history_tokens, candidate_token, context_token], dim=1)
            batch_size = tokens.size(0)
            group_ids = torch.cat(
                [
                    torch.zeros(self.history_max_len, dtype=torch.long, device=tokens.device),
                    torch.ones(1, dtype=torch.long, device=tokens.device),
                    torch.full((1,), 2, dtype=torch.long, device=tokens.device),
                ]
            ).unsqueeze(0).expand(batch_size, -1)
            padding_mask = torch.cat(
                [
                    ~mask,
                    torch.zeros(batch_size, 2, dtype=torch.bool, device=tokens.device),
                ],
                dim=1,
            )
            for block in self.unified_blocks:
                tokens = block(
                    tokens,
                    group_ids,
                    attention_mask=self.unified_attention_mask,
                    key_padding_mask=padding_mask,
                )
            candidate_context = self.unified_output_projection(tokens[:, -2, :])
        elif self.backbone in {"din_rankmixer", "mtgr_rankmixer", "unified_rankmixer"}:
            if history_items.size(1) != self.history_max_len:
                raise ValueError(
                    "history_items length must equal history_max_len for the fixed-token RankMixer backbone"
                )
            positions = torch.arange(
                self.history_max_len, device=history_items.device
            ).unsqueeze(0)
            keys = keys + self.position_embedding(positions)
            keys = keys * mask.unsqueeze(-1).to(keys.dtype)

        interest, _ = self.din(query, keys, mask)
        if self.backbone in {"unified_transformer", "onetrans_lite", "llm_ranker"}:
            if candidate_context is None:
                raise RuntimeError("Unified backbone did not produce a candidate context")
            product = candidate_context * interest
        elif self.backbone in {"din_rankmixer", "mtgr_rankmixer", "unified_rankmixer"}:
            candidate_input = torch.cat([query, dense], dim=-1)
            candidate_token = self.candidate_tokenizer(candidate_input).unsqueeze(1)
            if self.context_tokenizer is None:
                context_token = torch.zeros_like(candidate_token)
            else:
                context_token = self.context_tokenizer(dense).unsqueeze(1)
            tokens = torch.cat([keys, candidate_token, context_token], dim=1)
            batch_size = tokens.size(0)
            group_ids = torch.cat(
                [
                    torch.zeros(self.history_max_len, dtype=torch.long, device=tokens.device),
                    torch.ones(1, dtype=torch.long, device=tokens.device),
                    torch.full((1,), 2, dtype=torch.long, device=tokens.device),
                ]
            ).unsqueeze(0).expand(batch_size, -1)
            for block in self.rank_mixer:
                tokens = block(tokens, group_ids)
            candidate_context = tokens[:, -2, :]
            product = candidate_context * interest
        else:
            product = query * interest
            candidate_context = query

        strategy_context = torch.zeros_like(candidate_context)
        if self.use_strategy_gate and self.strategy_feature_indices.numel() > 0:
            strategy = dense.index_select(1, self.strategy_feature_indices)
            strategy_context = self.strategy_projection(strategy)
            strategy_context = strategy_context * torch.sigmoid(self.strategy_gate(strategy))
        interaction_parts = [candidate_context, interest, product, dense]
        if self.use_strategy_gate:
            interaction_parts.append(strategy_context)
        if self.use_fm_interaction:
            if self.dense_field_projection is None:
                dense_field = torch.zeros_like(candidate_context)
            else:
                dense_field = self.dense_field_projection(dense)
            fields = torch.stack(
                [candidate_context, interest, product, strategy_context, dense_field],
                dim=1,
            )
            fm_context = self.fm_projection(self.fm_interaction(fields))
            interaction_parts.append(fm_context)
        x = torch.cat(interaction_parts, dim=-1)
        return self.head(x)
