"""SASRec-style two-tower sequential retrieval with logQ-corrected sampled softmax.

User tower: causal Transformer over (item_emb + type_emb + pos_emb) -> L2-normalised query.
Item tower: L2-normalised item embeddings.
Vocabulary: 0 = PAD, 1 = OOV, 2..V+1 = known items fitted on the active training sessions so
            OOV events keep true temporal spacing (never stitching non-adjacent items) and
            only known targets contribute to next-item loss.
Inference : exact chunked MIPS (GPU or CPU) returning top-K (session, aid, score_sasrec).
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import torch
import torch.nn.functional as F
from torch import nn

from src.utils import LOGGER, save_json

TYPE_LOSS_WEIGHT = (1.0, 2.0, 3.0)
PAD_IDX = 0
OOV_IDX = 1
ITEM_OFFSET = 2


@dataclass
class ItemIndex:
    """Compact contiguous mapping aid <-> token idx (0 = PAD, 1 = OOV, 2..V+1 = known)."""

    aids: np.ndarray  # shape [V], int32 (token idx = pos + ITEM_OFFSET)
    aid_to_idx: dict[int, int]
    counts: np.ndarray  # shape [V], float64 aligned with aids

    @property
    def num_items(self) -> int:
        return int(len(self.aids))

    @classmethod
    def fit(cls, events: pl.DataFrame, min_count: int = 2, max_items: int | None = None) -> "ItemIndex":
        agg = (
            events.group_by("aid")
            .agg(pl.len().alias("cnt"))
            .filter(pl.col("cnt") >= max(int(min_count), 1))
            .sort(["cnt", "aid"], descending=[True, False])
        )
        if max_items is not None:
            agg = agg.head(int(max_items))
        if agg.height == 0:
            agg = events.group_by("aid").agg(pl.len().alias("cnt")).sort(["cnt", "aid"], descending=[True, False])
        aids = agg["aid"].to_numpy().astype(np.int32, copy=True)
        counts = agg["cnt"].to_numpy().astype(np.float64, copy=True)
        aid_to_idx = {int(a): i + ITEM_OFFSET for i, a in enumerate(aids.tolist())}
        return cls(aids=aids, aid_to_idx=aid_to_idx, counts=counts)

    def map_series(self, frame: pl.DataFrame) -> pl.DataFrame:
        mapping = pl.DataFrame(
            {"aid": self.aids, "_idx": np.arange(ITEM_OFFSET, len(self.aids) + ITEM_OFFSET, dtype=np.int32)}
        )
        return (
            frame.join(mapping, on="aid", how="left", maintain_order="left")
            .with_columns(pl.col("_idx").fill_null(OOV_IDX).cast(pl.Int32))
        )


class SASRecTower(nn.Module):
    def __init__(
        self,
        num_items: int,
        dim: int = 64,
        num_heads: int = 4,
        num_layers: int = 2,
        max_len: int = 50,
        dropout: float = 0.1,
        temperature: float = 0.07,
    ) -> None:
        super().__init__()
        self.num_items = num_items
        self.dim = dim
        self.max_len = max_len
        self.temperature = float(temperature)

        # 0 = PAD, 1 = OOV, 2..num_items+1 = known items
        self.item_emb = nn.Embedding(num_items + ITEM_OFFSET, dim, padding_idx=PAD_IDX)
        self.type_emb = nn.Embedding(4, dim, padding_idx=PAD_IDX)  # 0=PAD, 1=click, 2=cart, 3=order
        self.pos_emb = nn.Embedding(max_len, dim)
        self.in_norm = nn.LayerNorm(dim)
        self.in_drop = nn.Dropout(dropout)
        layer = nn.TransformerEncoderLayer(
            d_model=dim,
            nhead=num_heads,
            dim_feedforward=dim * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers, enable_nested_tensor=False)
        self.out_norm = nn.LayerNorm(dim)
        self.register_buffer(
            "causal_mask",
            torch.triu(torch.ones(max_len, max_len, dtype=torch.bool), diagonal=1),
            persistent=False,
        )
        nn.init.normal_(self.item_emb.weight, std=0.02)
        with torch.no_grad():
            self.item_emb.weight[PAD_IDX].zero_()
            self.type_emb.weight[PAD_IDX].zero_()

    def encode_sequence(self, items: torch.Tensor, types: torch.Tensor) -> torch.Tensor:
        """Right-padded [B, L] -> L2-normalised contextual representations [B, L, D]."""
        bsz, seq_len = items.shape
        mask = items.ne(PAD_IDX)
        pos = torch.arange(seq_len, device=items.device).unsqueeze(0).expand(bsz, seq_len)
        x = self.item_emb(items) + self.type_emb(types) + self.pos_emb(pos)
        x = self.in_drop(self.in_norm(x))
        x = x.masked_fill(~mask.unsqueeze(-1), 0.0)
        h = self.encoder(x, mask=self.causal_mask[:seq_len, :seq_len], src_key_padding_mask=~mask)
        h = self.out_norm(h)
        h = F.normalize(h, p=2, dim=-1, eps=1e-6)
        return h.masked_fill(~mask.unsqueeze(-1), 0.0)

    def encode_last(self, items: torch.Tensor, types: torch.Tensor) -> torch.Tensor:
        h = self.encode_sequence(items, types)
        lengths = items.ne(PAD_IDX).sum(dim=1).clamp(min=1) - 1
        return h[torch.arange(items.size(0), device=items.device), lengths]

    def item_vectors(self, item_indices: torch.Tensor | None = None) -> torch.Tensor:
        """Return L2-normalised vectors for known items (0..V-1)."""
        w = self.item_emb.weight[ITEM_OFFSET:] if item_indices is None else self.item_emb(item_indices + ITEM_OFFSET)
        return F.normalize(w, p=2, dim=-1, eps=1e-6)


def _build_session_arrays(
    events: pl.DataFrame, index: ItemIndex, max_len: int, min_len: int = 1
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pack sessions into right-padded int32 arrays (sessions, items, types).

    Preserves OOV events as token ``OOV_IDX`` instead of deleting them so adjacent
    next-item transitions are never distorted across dropped events.
    """
    if events.height == 0:
        return (
            np.empty(0, dtype=np.int32),
            np.empty((0, max_len), dtype=np.int32),
            np.empty((0, max_len), dtype=np.int32),
        )
    mapped = index.map_series(events.select("session", "aid", "type"))
    grouped = (
        mapped.with_columns((pl.col("type").cast(pl.Int32) + 1).alias("_t"))
        .group_by("session", maintain_order=True)
        .agg(
            pl.col("_idx").tail(max_len).alias("items"),
            pl.col("_t").tail(max_len).alias("types"),
        )
        .filter(pl.col("items").list.len() >= min_len)
    )
    n = grouped.height
    if n == 0:
        return (
            np.empty(0, dtype=np.int32),
            np.empty((0, max_len), dtype=np.int32),
            np.empty((0, max_len), dtype=np.int32),
        )
    sessions = grouped["session"].to_numpy().astype(np.int32, copy=True)
    items_arr = np.zeros((n, max_len), dtype=np.int32)
    types_arr = np.zeros((n, max_len), dtype=np.int32)
    for row_i, (its, tys) in enumerate(zip(grouped["items"].to_list(), grouped["types"].to_list())):
        L = len(its)
        items_arr[row_i, :L] = its
        types_arr[row_i, :L] = tys
    return sessions, items_arr, types_arr


class SASRecRetriever:
    """Trainable SASRec two-tower retriever with logQ-corrected sampled softmax."""

    def __init__(self, cfg: dict[str, Any], seed: int = 2026) -> None:
        self.cfg = dict(cfg)
        self.seed = seed
        self.device = torch.device("cuda" if torch.cuda.is_available() and cfg.get("use_cuda", True) else "cpu")
        self.index: ItemIndex | None = None
        self.model: SASRecTower | None = None

    def fit(self, events: pl.DataFrame) -> "SASRecRetriever":
        cfg = self.cfg
        max_len = int(cfg.get("max_len", 50))
        min_count = int(cfg.get("min_item_count", 2))
        max_items = cfg.get("max_items")
        max_train_sessions = cfg.get("max_train_sessions")

        train_events = events
        if max_train_sessions is not None:
            # Select the most recent sessions by last event timestamp, preserving exact left event order.
            sids = (
                events.group_by("session")
                .agg(pl.col("ts").max().alias("_max_ts"))
                .sort(["_max_ts", "session"])
                .tail(int(max_train_sessions))
                .select("session")
            )
            train_events = events.join(sids, on="session", how="semi", maintain_order="left")

        # Fit vocabulary strictly on the active training sessions so every vocab item is trained.
        self.index = ItemIndex.fit(train_events, min_count=min_count, max_items=max_items)
        if self.index.num_items < 2:
            LOGGER.warning("sasrec: fewer than 2 items in vocab; skipping training")
            return self

        _, items_np, types_np = _build_session_arrays(train_events, self.index, max_len=max_len + 1, min_len=2)
        n_sessions = len(items_np)
        if n_sessions == 0:
            LOGGER.warning("sasrec: no sequences with length >= 2; skipping training")
            return self

        total_tok = int((items_np != PAD_IDX).sum())
        oov_tok = int((items_np == OOV_IDX).sum())
        LOGGER.info(
            "sasrec vocab=%d, train_sessions=%d, oov_token_rate=%.2f%%",
            self.index.num_items,
            n_sessions,
            100.0 * oov_tok / max(total_tok, 1),
        )

        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        self.model = SASRecTower(
            num_items=self.index.num_items,
            dim=int(cfg.get("dim", 64)),
            num_heads=int(cfg.get("num_heads", 4)),
            num_layers=int(cfg.get("num_layers", 2)),
            max_len=max_len,
            dropout=float(cfg.get("dropout", 0.1)),
            temperature=float(cfg.get("temperature", 0.07)),
        ).to(self.device)

        # Proposal distribution Q(j) = 0.5 * pop^0.75 + 0.5 * uniform over known items 0..V-1.
        V = self.index.num_items
        pop = np.power(np.maximum(self.index.counts, 1.0), 0.75)
        pop /= pop.sum()
        unif = np.full(V, 1.0 / V, dtype=np.float64)
        q_prob = 0.5 * pop + 0.5 * unif
        log_q = torch.tensor(np.log(np.maximum(q_prob, 1e-12)), dtype=torch.float32, device=self.device)
        q_cdf = np.cumsum(q_prob)
        q_cdf[-1] = 1.0

        epochs = int(cfg.get("epochs", 3))
        batch_size = int(cfg.get("batch_size", 512))
        num_neg = min(int(cfg.get("num_negatives", 256)), max(V - 1, 1))
        lr = float(cfg.get("learning_rate", 2e-3))
        weight_decay = float(cfg.get("weight_decay", 1e-5))
        type_w_lut = torch.tensor([0.0, *TYPE_LOSS_WEIGHT], dtype=torch.float32, device=self.device)

        optimizer = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=weight_decay)
        use_amp = self.device.type == "cuda"
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

        self.model.train()
        for epoch in range(1, epochs + 1):
            perm = rng.permutation(n_sessions)
            running_loss = 0.0
            steps = 0
            for start in range(0, n_sessions, batch_size):
                idx = perm[start : start + batch_size]
                seq_all = items_np[idx]
                typ_all = types_np[idx]
                in_items = torch.from_numpy(seq_all[:, :-1]).long().to(self.device)
                in_types = torch.from_numpy(typ_all[:, :-1]).long().to(self.device)
                tgt_items = torch.from_numpy(seq_all[:, 1:]).long().to(self.device)
                tgt_types = torch.from_numpy(typ_all[:, 1:]).long().to(self.device)
                # Only known target items (>= ITEM_OFFSET) receive loss; OOV inputs stay in context.
                valid = tgt_items.ge(ITEM_OFFSET) & in_items.ne(PAD_IDX)
                if not valid.any():
                    continue

                neg_idx_np = np.searchsorted(q_cdf, rng.random(num_neg))
                neg_idx = torch.from_numpy(neg_idx_np.clip(0, V - 1)).long().to(self.device)

                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=use_amp):
                    h = self.model.encode_sequence(in_items, in_types)
                    u = h[valid]  # [M, D]
                    pos_idx = tgt_items[valid] - ITEM_OFFSET  # [M] in 0..V-1
                    pos_w = type_w_lut[tgt_types[valid]]  # [M]

                    pos_v = self.model.item_vectors(pos_idx)  # [M, D]
                    neg_v = self.model.item_vectors(neg_idx)  # [K, D]

                    pos_logit = (u * pos_v).sum(dim=-1, keepdim=True).float() / self.model.temperature
                    neg_logit = (u @ neg_v.T).float() / self.model.temperature

                    pos_logit = pos_logit - log_q[pos_idx].unsqueeze(-1)
                    neg_logit = neg_logit - log_q[neg_idx].unsqueeze(0)
                    collision = neg_idx.unsqueeze(0).eq(pos_idx.unsqueeze(1))
                    neg_logit = neg_logit.masked_fill(collision, -1e9)

                    logits = torch.cat([pos_logit, neg_logit], dim=1)
                    per_tok = F.cross_entropy(
                        logits,
                        torch.zeros(u.size(0), dtype=torch.long, device=self.device),
                        reduction="none",
                    )
                    loss = (per_tok * pos_w).sum() / pos_w.sum().clamp(min=1.0)

                if not torch.isfinite(loss):
                    raise FloatingPointError("Non-finite SASRec loss")
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 5.0)
                scaler.step(optimizer)
                scaler.update()

                running_loss += float(loss.item())
                steps += 1
            LOGGER.info(
                "sasrec epoch %d/%d: loss=%.4f (vocab=%d, sessions=%d)",
                epoch,
                epochs,
                running_loss / max(steps, 1),
                V,
                n_sessions,
            )
        return self

    @torch.no_grad()
    def recall(self, history: pl.DataFrame, topk: int = 50) -> pl.DataFrame:
        empty = pl.DataFrame(schema={"session": pl.Int32, "aid": pl.Int32, "score_sasrec": pl.Float32})
        if self.model is None or self.index is None or self.index.num_items == 0:
            return empty
        max_len = int(self.cfg.get("max_len", 50))
        sessions, items_np, types_np = _build_session_arrays(history, self.index, max_len=max_len, min_len=1)
        if len(sessions) == 0:
            return empty

        self.model.eval()
        k = min(int(topk), self.index.num_items)
        if k <= 0:
            return empty
        batch_size = max(int(self.cfg.get("infer_batch_size", 1024)), 1)
        item_chunk = int(self.cfg.get("item_chunk_size", 250_000))
        if item_chunk <= 0:
            raise ValueError(f"sasrec.item_chunk_size must be > 0, got {item_chunk}")

        all_item_v = self.model.item_vectors()  # [V, D] on device
        V = all_item_v.size(0)

        out_sess: list[np.ndarray] = []
        out_aid: list[np.ndarray] = []
        out_score: list[np.ndarray] = []

        for start in range(0, len(sessions), batch_size):
            end = min(start + batch_size, len(sessions))
            in_items = torch.from_numpy(items_np[start:end]).long().to(self.device)
            in_types = torch.from_numpy(types_np[start:end]).long().to(self.device)
            u = self.model.encode_last(in_items, in_types)  # [B, D]

            best_scores: torch.Tensor | None = None
            best_idx: torch.Tensor | None = None
            for i0 in range(0, V, item_chunk):
                i1 = min(i0 + item_chunk, V)
                scores = u @ all_item_v[i0:i1].T  # [B, C]
                ck = min(k, i1 - i0)
                top_s, top_local = torch.topk(scores, k=ck, dim=1)
                top_global = top_local + i0
                if best_scores is None:
                    best_scores, best_idx = top_s, top_global
                else:
                    cat_s = torch.cat([best_scores, top_s], dim=1)
                    cat_i = torch.cat([best_idx, top_global], dim=1)
                    ck_merge = min(k, cat_s.size(1))
                    best_scores, pos = torch.topk(cat_s, k=ck_merge, dim=1)
                    best_idx = torch.gather(cat_i, 1, pos)

            assert best_scores is not None and best_idx is not None
            k_actual = int(best_idx.size(1))
            idx_np = best_idx.cpu().numpy()
            sc_np = best_scores.cpu().numpy().astype(np.float32)
            out_sess.append(np.repeat(sessions[start:end], k_actual))
            out_aid.append(self.index.aids[idx_np].reshape(-1))
            out_score.append(sc_np.reshape(-1))

        return pl.DataFrame(
            {
                "session": np.concatenate(out_sess).astype(np.int32),
                "aid": np.concatenate(out_aid).astype(np.int32),
                "score_sasrec": np.concatenate(out_score).astype(np.float32),
            }
        )

    def save(self, directory: str | Path) -> Path:
        root = Path(directory)
        root.mkdir(parents=True, exist_ok=True)
        meta = {
            "cfg": self.cfg,
            "seed": self.seed,
            "has_model": self.model is not None and self.index is not None,
        }
        if self.model is not None and self.index is not None:
            np.savez(root / "index.npz", aids=self.index.aids, counts=self.index.counts)
            torch.save(self.model.state_dict(), root / "model.pt")
        save_json(meta, root / "meta.json")
        return root

    @classmethod
    def load(cls, directory: str | Path) -> "SASRecRetriever":
        root = Path(directory)
        with (root / "meta.json").open("r", encoding="utf-8") as f:
            meta = json.load(f)
        inst = cls(meta["cfg"], seed=int(meta["seed"]))
        if meta.get("has_model", False):
            npz = np.load(root / "index.npz")
            aids = npz["aids"].astype(np.int32, copy=True)
            counts = npz["counts"].astype(np.float64, copy=True)
            aid_to_idx = {int(a): i + ITEM_OFFSET for i, a in enumerate(aids.tolist())}
            inst.index = ItemIndex(aids=aids, aid_to_idx=aid_to_idx, counts=counts)
            cfg = inst.cfg
            inst.model = SASRecTower(
                num_items=inst.index.num_items,
                dim=int(cfg.get("dim", 64)),
                num_heads=int(cfg.get("num_heads", 4)),
                num_layers=int(cfg.get("num_layers", 2)),
                max_len=int(cfg.get("max_len", 50)),
                dropout=float(cfg.get("dropout", 0.1)),
                temperature=float(cfg.get("temperature", 0.07)),
            ).to(inst.device)
            state = torch.load(root / "model.pt", map_location=inst.device, weights_only=True)
            inst.model.load_state_dict(state)
            inst.model.eval()
        return inst
