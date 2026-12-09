"""COLD-style lightweight multi-task pre-ranker with full-space listwise loss.

Design principles (COLD, Alibaba 2020; Rethinking Pre-ranking, Kuaishou 2023; RankFlow 2022):
1. Lightweight architecture: SE-Block feature gate -> small shared MLP -> 3 task heads.
   ~1/100th the non-embedding parameters of HSTU-CGC; takes ONLY cheap features.
2. Full-space listwise training: no negative downsampling! Every session's full recall
   pool is scored together, optimised with multi-positive listwise cross-entropy per task,
   aligning with the pre-ranker's true objective (set selection / Recall@K_pre).
3. Clean cascade boundary:
   - Out-of-fold (2-fold by session hash) selection builds the ranker's training set,
     eliminating in-sample selection bias.
   - Pre-ranker scores are NOT fed as features to the precision ranker by default.
4. Optional RankFlow-style distillation from a trained precision ranker.
"""
from __future__ import annotations

import copy
from typing import Any

import numpy as np
import polars as pl
import torch
import torch.nn.functional as F
from torch import nn

from src.evaluation.metrics import recall_at_k
from src.utils import LOGGER, TASK_WEIGHTS, TASKS, session_hash_fraction


def _resolve_topk_map(topk_per_task: int | dict[str, int]) -> dict[str, int]:
    if isinstance(topk_per_task, int):
        return {t: int(topk_per_task) for t in TASKS}
    return {t: int(topk_per_task[t]) for t in TASKS}


def _eval_prerank_weighted_recall(
    scored: pl.DataFrame, labels: pl.DataFrame, topk_per_task: int | dict[str, int]
) -> float:
    ks = _resolve_topk_map(topk_per_task)
    return sum(
        TASK_WEIGHTS[t] * recall_at_k(scored, labels, f"prerank_{t}", t, k=ks[t])
        for t in TASKS
    )


class SEFeatureGate(nn.Module):
    """Squeeze-and-Excitation style soft feature gating from COLD."""

    def __init__(self, dim: int, reduction: int = 4) -> None:
        super().__init__()
        mid = max(dim // reduction, 8)
        self.net = nn.Sequential(
            nn.Linear(dim, mid),
            nn.SiLU(),
            nn.Linear(mid, dim),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * (2.0 * self.net(x))


class COLDPreRankNet(nn.Module):
    def __init__(
        self,
        in_dim: int,
        hidden_dims: tuple[int, ...] = (128, 64),
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.in_norm = nn.LayerNorm(in_dim)
        self.se = SEFeatureGate(in_dim)
        layers: list[nn.Module] = []
        cur = in_dim
        for h in hidden_dims:
            layers.extend([nn.Linear(cur, h), nn.LayerNorm(h), nn.SiLU(), nn.Dropout(dropout)])
            cur = h
        self.backbone = nn.Sequential(*layers)
        self.heads = nn.Linear(cur, len(TASKS))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [..., F] -> logits [..., 3]."""
        h = self.se(self.in_norm(x))
        return self.heads(self.backbone(h))


def _fit_standardizer(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = x.mean(axis=0, dtype=np.float64).astype(np.float32)
    std = x.std(axis=0, dtype=np.float64).astype(np.float32)
    std = np.where(std < 1e-6, 1.0, std).astype(np.float32)
    return mean, std


def _group_sessions(
    frame: pl.DataFrame,
    feature_cols: list[str],
    with_labels: bool = True,
    extra_cols: list[str] | None = None,
) -> dict[str, Any]:
    """Pack a sorted candidate table into compact arrays + session slice boundaries.

    Does NOT retain the sorted Polars DataFrame in the returned dict, cutting peak RAM
    nearly in half on full OTTO (50M+ rows).
    """
    ordered = frame.sort(["session", "aid"])
    sessions = ordered["session"].to_numpy()
    x = ordered.select(feature_cols).to_numpy().astype(np.float32, copy=False)
    change = np.flatnonzero(np.concatenate([[True], sessions[1:] != sessions[:-1], [True]]))
    out: dict[str, Any] = {
        "x": x,
        "starts": change[:-1],
        "ends": change[1:],
    }
    if with_labels and all(f"y_{t}" in ordered.columns for t in TASKS):
        out["y"] = ordered.select([f"y_{t}" for t in TASKS]).to_numpy().astype(np.float32, copy=False)
    if extra_cols:
        for col in extra_cols:
            out[col] = ordered[col].to_numpy()
    del ordered
    return out


def _collate_session_batch(
    packed: dict[str, Any],
    group_indices: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
    teacher_scores: np.ndarray | None = None,
    teacher_valid: np.ndarray | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    starts, ends = packed["starts"][group_indices], packed["ends"][group_indices]
    lengths = ends - starts
    bsz = len(group_indices)
    max_c = int(lengths.max())
    fdim = packed["x"].shape[1]

    xb = np.zeros((bsz, max_c, fdim), dtype=np.float32)
    mask = np.zeros((bsz, max_c), dtype=np.bool_)
    yb = np.zeros((bsz, max_c, len(TASKS)), dtype=np.float32) if "y" in packed else None
    tb = np.zeros((bsz, max_c, len(TASKS)), dtype=np.float32) if teacher_scores is not None else None
    tmask = np.zeros((bsz, max_c), dtype=np.bool_) if teacher_scores is not None else None
    for i, (s, e) in enumerate(zip(starts, ends)):
        L = e - s
        xb[i, :L] = (packed["x"][s:e] - mean) / std
        mask[i, :L] = True
        if yb is not None:
            yb[i, :L] = packed["y"][s:e]
        if tb is not None and teacher_scores is not None and tmask is not None:
            tb[i, :L] = teacher_scores[s:e]
            tmask[i, :L] = teacher_valid[s:e] if teacher_valid is not None else True
    return (
        torch.from_numpy(xb),
        torch.from_numpy(mask),
        torch.from_numpy(yb) if yb is not None else None,
        torch.from_numpy(tb) if tb is not None else None,
        torch.from_numpy(tmask) if tmask is not None else None,
    )


def listwise_multitask_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    mask: torch.Tensor,
    task_weights: tuple[float, float, float] = (0.2, 0.35, 0.45),
    temperature: float = 1.0,
) -> torch.Tensor:
    """Multi-positive full-space listwise softmax CE per session & task (always FP32).

    Sessions with 0 positives for task t are masked out of task t's loss so
    they never inject zero-signal gradients.
    """
    logits_f = logits.float()
    labels_f = labels.float()
    masked_logits = (logits_f / temperature).masked_fill(~mask.unsqueeze(-1), -1e9)
    log_probs = F.log_softmax(masked_logits, dim=1)  # [B, C, 3]
    total = logits_f.sum() * 0.0  # keeps grad_fn alive even on a 0-positive batch
    weight_sum = 0.0
    for i, w in enumerate(task_weights):
        y = labels_f[:, :, i] * mask.float()
        pos_sum = y.sum(dim=1)  # [B]
        has_pos = pos_sum > 0
        if not has_pos.any():
            continue
        q = y[has_pos] / pos_sum[has_pos].unsqueeze(-1)
        loss_t = -(q * log_probs[has_pos, :, i]).sum(dim=1).mean()
        total = total + float(w) * loss_t
        weight_sum += float(w)
    return total / max(weight_sum, 1e-6)


class COLDPreRanker:
    """Wrapper handling standardization, full-space listwise training, OOF selection and distillation."""

    def __init__(self, feature_cols: list[str], cfg: dict[str, Any], seed: int = 2026) -> None:
        self.feature_cols = list(feature_cols)
        self.cfg = cfg
        self.seed = seed
        self.device = torch.device("cuda" if torch.cuda.is_available() and cfg.get("use_cuda", True) else "cpu")
        self.mean: np.ndarray | None = None
        self.std: np.ndarray | None = None
        self.model: COLDPreRankNet | None = None

    def fit(
        self,
        train_frame: pl.DataFrame,
        val_frame: pl.DataFrame | None = None,
        val_labels: pl.DataFrame | None = None,
    ) -> "COLDPreRanker":
        cfg = self.cfg
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)

        packed = _group_sessions(train_frame, self.feature_cols, with_labels=True)
        self.mean, self.std = _fit_standardizer(packed["x"])
        hidden = tuple(int(h) for h in cfg.get("hidden_dims", [128, 64]))
        self.model = COLDPreRankNet(
            len(self.feature_cols), hidden_dims=hidden, dropout=float(cfg.get("dropout", 0.1))
        ).to(self.device)

        epochs = int(cfg.get("epochs", 12))
        batch_size = int(cfg.get("batch_size", 256))
        lr = float(cfg.get("learning_rate", 2e-3))
        wd = float(cfg.get("weight_decay", 1e-5))
        temp = float(cfg.get("temperature", 1.5))
        patience = int(cfg.get("patience", 3))
        tw = tuple(float(w) for w in cfg.get("task_weights", [0.2, 0.35, 0.45]))
        topk_cfg = cfg.get("topk_per_task", 60)

        opt = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=wd)
        n_groups = len(packed["starts"])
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
                xb, mask, yb, _, _ = _collate_session_batch(packed, gidx, self.mean, self.std)
                xb, mask, yb = xb.to(self.device), mask.to(self.device), yb.to(self.device)
                opt.zero_grad(set_to_none=True)
                logits = self.model(xb)
                loss = listwise_multitask_loss(logits, yb, mask, task_weights=tw, temperature=temp)
                if not torch.isfinite(loss):
                    raise FloatingPointError("Non-finite pre-ranker loss")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 5.0)
                opt.step()
                total_loss += float(loss.item())
                steps += 1

            msg = f"prerank epoch {epoch}/{epochs}: train_loss={total_loss / max(steps, 1):.4f}"
            if val_frame is not None and val_labels is not None:
                scored = self.score(val_frame)
                val_rec = _eval_prerank_weighted_recall(scored, val_labels, topk_cfg)
                msg += f" | val_prerank_weighted_recall={val_rec:.4f}"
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

    def distill(
        self,
        train_frame: pl.DataFrame,
        teacher_frame: pl.DataFrame,
        teacher_cols: dict[str, str],
        val_frame: pl.DataFrame | None = None,
        val_labels: pl.DataFrame | None = None,
        alpha: float = 0.5,
        teacher_temperature: float = 0.5,
        student_temperature: float = 1.0,
        epochs: int = 3,
    ) -> "COLDPreRanker":
        """RankFlow-style full-space post-distillation.

        Keeps supervised listwise loss over the ENTIRE recall space (left join) so the
        pre-ranker never forgets unselected recall negatives, while applying exact KL
        distillation on the teacher-scored subset after per-session z-normalising teacher
        scores (so teacher sharpness is invariant to GBDT / neural / blend raw scales).
        """
        if self.model is None or self.mean is None or self.std is None:
            raise RuntimeError("Fit the pre-ranker before distilling")
        # Standardise teacher scores per session so teacher_temperature has consistent sharpness.
        z_exprs = []
        for t in TASKS:
            col = pl.col(teacher_cols[t]).cast(pl.Float32)
            mu = col.mean().over("session")
            sd = col.std().over("session").fill_null(1.0)
            z_exprs.append(pl.when(sd > 1e-6).then((col - mu) / sd).otherwise(0.0).cast(pl.Float32).alias(f"_t_{t}"))
        teacher_sel = teacher_frame.select("session", "aid", *z_exprs, pl.lit(True).alias("_t_valid"))
        joined = train_frame.join(teacher_sel, on=["session", "aid"], how="left").with_columns(
            *[pl.col(f"_t_{t}").fill_null(0.0).cast(pl.Float32) for t in TASKS],
            pl.col("_t_valid").fill_null(False),
        )
        if joined.height == 0:
            return self
        packed = _group_sessions(
            joined,
            self.feature_cols,
            with_labels=True,
            extra_cols=[*(f"_t_{t}" for t in TASKS), "_t_valid"],
        )
        t_scores = np.column_stack([packed.pop(f"_t_{t}") for t in TASKS]).astype(np.float32, copy=False)
        t_valid = packed.pop("_t_valid").astype(np.bool_, copy=False)
        del joined
        rng = np.random.default_rng(self.seed + 77)
        opt = torch.optim.AdamW(self.model.parameters(), lr=float(self.cfg.get("learning_rate", 2e-3)) * 0.25)
        batch_size = int(self.cfg.get("batch_size", 256))
        tw = tuple(float(w) for w in self.cfg.get("task_weights", [0.2, 0.35, 0.45]))
        tw_tensor = torch.tensor(tw, dtype=torch.float32, device=self.device)
        tw_tensor = tw_tensor / tw_tensor.sum().clamp(min=1e-6)
        topk_cfg = self.cfg.get("topk_per_task", 60)
        n_groups = len(packed["starts"])

        best_state = copy.deepcopy(self.model.state_dict())
        best_score = -1.0
        if val_frame is not None and val_labels is not None:
            best_score = _eval_prerank_weighted_recall(self.score(val_frame), val_labels, topk_cfg)

        for epoch in range(1, epochs + 1):
            self.model.train()
            perm = rng.permutation(n_groups)
            acc = 0.0
            steps = 0
            for i0 in range(0, n_groups, batch_size):
                gidx = perm[i0 : i0 + batch_size]
                xb, mask, yb, tb, tmask = _collate_session_batch(packed, gidx, self.mean, self.std, t_scores, t_valid)
                xb, mask, yb = xb.to(self.device), mask.to(self.device), yb.to(self.device)
                tb, tmask = tb.to(self.device), tmask.to(self.device)
                opt.zero_grad(set_to_none=True)
                logits = self.model(xb).float()
                sup_loss = listwise_multitask_loss(
                    logits, yb, mask, task_weights=tw, temperature=float(self.cfg.get("temperature", 1.5))
                )
                has_t = tmask.sum(dim=1) >= 2
                if has_t.any():
                    tm = tmask[has_t].unsqueeze(-1)
                    s_logp = F.log_softmax((logits[has_t] / student_temperature).masked_fill(~tm, -1e9), dim=1)
                    t_logp = F.log_softmax((tb[has_t].float() / teacher_temperature).masked_fill(~tm, -1e9), dim=1)
                    t_prob = t_logp.exp().masked_fill(~tm, 0.0)
                    # Exact KL(p_teacher || p_student), weighted by task_weights; zero-based & well-scaled.
                    kl_per_task = (t_prob * (t_logp - s_logp)).masked_fill(~tm, 0.0).sum(dim=1).mean(dim=0)
                    kd_loss = (kl_per_task * tw_tensor).sum()
                else:
                    kd_loss = logits.sum() * 0.0
                loss = (1.0 - alpha) * sup_loss + alpha * kd_loss
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 5.0)
                opt.step()
                acc += float(loss.item())
                steps += 1
            msg = f"prerank distill epoch {epoch}/{epochs}: loss={acc / max(steps, 1):.4f}"
            if val_frame is not None and val_labels is not None:
                val_rec = _eval_prerank_weighted_recall(self.score(val_frame), val_labels, topk_cfg)
                msg += f" | val_prerank_weighted_recall={val_rec:.4f}"
                if val_rec >= best_score:
                    best_score = val_rec
                    best_state = copy.deepcopy(self.model.state_dict())
            LOGGER.info(msg)
        self.model.load_state_dict(best_state)
        return self

    @torch.no_grad()
    def score(self, frame: pl.DataFrame) -> pl.DataFrame:
        if self.model is None or self.mean is None or self.std is None:
            raise RuntimeError("Pre-ranker is not fitted")
        self.model.eval()
        n = frame.height
        out = np.empty((n, len(TASKS)), dtype=np.float32)
        chunk = 65_536
        # Slice and standardise per chunk so we never materialise a duplicate full-table float32 array.
        feat_frame = frame.select(self.feature_cols)
        for i0 in range(0, n, chunk):
            length = min(chunk, n - i0)
            xb = feat_frame.slice(i0, length).to_numpy().astype(np.float32, copy=True)
            xb -= self.mean
            xb /= self.std
            logits = self.model(torch.from_numpy(xb).to(self.device))
            out[i0 : i0 + length] = logits.cpu().numpy()
        return frame.with_columns(
            [pl.Series(f"prerank_{t}", out[:, i], dtype=pl.Float32) for i, t in enumerate(TASKS)]
        )


def select_prerank_candidates(scored: pl.DataFrame, topk_per_task: int | dict[str, int] = 60) -> pl.DataFrame:
    """Take per-task top-K union (label-free, deterministic tie-break by aid ascending)."""
    ks = _resolve_topk_map(topk_per_task)
    chosen_parts = []
    for task in TASKS:
        col = f"prerank_{task}"
        chosen_parts.append(
            scored.select("session", "aid", col)
            .sort(["session", col, "aid"], descending=[False, True, False])
            .group_by("session", maintain_order=True)
            .head(ks[task])
            .select("session", "aid")
        )
    keep = pl.concat(chosen_parts).unique()
    out = scored.join(keep, on=["session", "aid"], how="semi").sort(["session", "aid"])
    n_sess = out["session"].n_unique()
    LOGGER.info(
        "prerank selected: %d rows across %d sessions (mean %.1f/session)",
        out.height,
        n_sess,
        out.height / max(n_sess, 1),
    )
    return out


def oof_prerank_select(
    train_frame: pl.DataFrame,
    feature_cols: list[str],
    cfg: dict[str, Any],
    seed: int = 2026,
) -> pl.DataFrame:
    """2-fold cross-fitted pre-ranking on train sessions to prevent in-sample selection bias.

    Each fold reserves an internal 10% session split for early stopping so OOF pre-rankers
    converge identically to the production pre-ranker without touching Week 4 validation.
    """
    topk = cfg.get("topk_per_task", 60)
    is_fold0 = session_hash_fraction("session", seed + 101) < 0.5
    f0 = train_frame.filter(is_fold0)
    f1 = train_frame.filter(~is_fold0)
    if f0.height == 0 or f1.height == 0:
        LOGGER.warning("Too few sessions for 2-fold pre-rank OOF; falling back to single fit")
        pr = COLDPreRanker(feature_cols, cfg, seed=seed).fit(train_frame)
        return select_prerank_candidates(pr.score(train_frame), topk)

    parts: list[pl.DataFrame] = []
    for fold_idx, (fit_df, score_df) in enumerate(((f0, f1), (f1, f0))):
        LOGGER.info("prerank OOF fold %d/2: fit=%d rows -> score=%d rows", fold_idx + 1, fit_df.height, score_df.height)
        is_inner_val = session_hash_fraction("session", seed + 400 + fold_idx) < 0.10
        inner_val = fit_df.filter(is_inner_val)
        inner_tr = fit_df.filter(~is_inner_val)
        has_val_pos = (
            inner_tr.height > 0
            and inner_val.height > 0
            and sum(int(inner_val[f"y_{t}"].sum()) for t in TASKS) > 0
        )
        if has_val_pos:
            inner_labels = inner_val.select("session", "aid", *(f"y_{t}" for t in TASKS)).filter(
                (pl.col("y_clicks") == 1) | (pl.col("y_carts") == 1) | (pl.col("y_orders") == 1)
            )
            pr = COLDPreRanker(feature_cols, cfg, seed=seed + fold_idx + 1).fit(
                inner_tr, val_frame=inner_val, val_labels=inner_labels
            )
        else:
            pr = COLDPreRanker(feature_cols, cfg, seed=seed + fold_idx + 1).fit(fit_df)
        parts.append(select_prerank_candidates(pr.score(score_df), topk))
    return pl.concat(parts).sort(["session", "aid"])
