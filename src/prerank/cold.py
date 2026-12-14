"""COLD-style lightweight multi-task pre-ranker with full-space listwise loss.

Design principles (COLD, Alibaba 2020; Rethinking Pre-ranking, Kuaishou 2023; RankFlow 2022):
1. Lightweight architecture: SE-Block feature gate -> small shared MLP -> 3 task heads.
   ~1/100th the non-embedding parameters of HSTU-CGC; takes ONLY cheap features.
2. Full-space listwise training: no negative downsampling! Every session's full recall
   pool is scored together, optimised with multi-positive listwise cross-entropy per task.
3. Exact fixed-budget union selection & true-GT early stopping:
   - Each head ranks the full recall pool; per-task quotas form the union, which is
     truncated (if > budget) or backfilled (if exact_budget and < min(budget, N_recall))
     by task-weighted reciprocal rank so every epoch is compared at identical candidate cost.
   - Early stopping monitors union oracle ``weighted_coverage@eval_k`` against full GT.
4. Clean cascade boundary & RankFlow distillation:
   - 2-fold session-hash OOF selection (with true-GT inner validation early stopping) builds
     the ranker's training set, eliminating in-sample selection bias.
   - Supports per-(session, task) valid-teacher masking, ``sup_only`` fair fine-tuning,
     and non-rollback training when ``val_frame=None``.
"""
from __future__ import annotations

import copy
from typing import Any

import numpy as np
import polars as pl
import torch
import torch.nn.functional as F
from torch import nn

from src.evaluation.metrics import candidate_coverage, evaluate_ranking
from src.utils import LOGGER, TASK_WEIGHTS, TASKS, session_hash_fraction


def _resolve_topk_map(topk_per_task: int | dict[str, int]) -> dict[str, int]:
    if isinstance(topk_per_task, int):
        return {t: int(topk_per_task) for t in TASKS}
    return {t: int(topk_per_task[t]) for t in TASKS}


def _resolve_budget(cfg: dict[str, Any]) -> tuple[int | None, bool, float, int]:
    budget_raw = cfg.get("budget", cfg.get("max_candidates"))
    budget = int(budget_raw) if budget_raw is not None and int(budget_raw) > 0 else None
    exact_budget = bool(cfg.get("exact_budget", budget is not None))
    rrf_k = float(cfg.get("union_rrf_k", 5.0))
    eval_k = int(cfg.get("eval_topk", 20))
    return budget, exact_budget, rrf_k, eval_k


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
    tmask = np.zeros((bsz, max_c, len(TASKS)), dtype=np.bool_) if teacher_scores is not None else None
    for i, (s, e) in enumerate(zip(starts, ends)):
        L = e - s
        xb[i, :L] = (packed["x"][s:e] - mean) / std
        mask[i, :L] = True
        if yb is not None:
            yb[i, :L] = packed["y"][s:e]
        if tb is not None and teacher_scores is not None and tmask is not None:
            tb[i, :L] = teacher_scores[s:e]
            if teacher_valid is not None:
                tmask[i, :L] = teacher_valid[s:e]
            else:
                tmask[i, :L] = True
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
    session_weight_mode: str = "uniform",
    eval_k: int = 20,
) -> torch.Tensor:
    """Multi-positive full-space listwise softmax CE per session & task (always FP32).

    Sessions with 0 positives for task t are masked out of task t's loss so
    they never inject zero-signal gradients.
    ``session_weight_mode``:
      - ``uniform``: equal weight per positive session (default).
      - ``gt_cap`` : weight each positive session by ``min(eval_k, pos_sum)``.
    """
    if temperature <= 0.0:
        raise ValueError(f"temperature must be > 0, got {temperature}")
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
        per_sess = -(q * log_probs[has_pos, :, i]).sum(dim=1)
        if session_weight_mode == "gt_cap":
            sw = pos_sum[has_pos].clamp(max=float(eval_k))
            loss_t = (per_sess * sw).sum() / sw.sum().clamp(min=1e-6)
        elif session_weight_mode == "uniform":
            loss_t = per_sess.mean()
        else:
            raise ValueError(f"Unknown session_weight_mode: {session_weight_mode}")
        total = total + float(w) * loss_t
        weight_sum += float(w)
    return total / max(weight_sum, 1e-6)


def select_prerank_candidates(
    scored: pl.DataFrame,
    topk_per_task: int | dict[str, int] = 60,
    budget: int | None = None,
    exact_budget: bool = True,
    rrf_k: float = 5.0,
    log_stats: bool = True,
) -> pl.DataFrame:
    """Fixed-budget, label-free multi-task pre-rank selector.

    1. Ranks every candidate across the FULL recall pool for each task head
       (score desc, aid asc).
    2. Computes fused reciprocal-rank score ``sum_t w_t / (rank_t + rrf_k)``.
    3. Forms the per-task quota union ``U = {i: exists t, rank_t <= K_t}``.
    4. If ``budget`` is set:
       - When ``|U| > budget``: truncates ``U`` by ``(s_rrf desc, aid asc)`` to ``budget``.
       - When ``exact_budget=True`` and ``|U| < min(budget, N_recall)``: backfills from
         outside ``U`` by ``(s_rrf desc, aid asc)`` to guarantee exact ``min(budget, N_recall)``.
    """
    if scored.height == 0:
        return scored
    ks = _resolve_topk_map(topk_per_task)
    if budget is not None and budget <= 0:
        raise ValueError(f"budget must be > 0, got {budget}")

    # Deterministic per-head full-pool rank (1-based; tie-break by aid ascending).
    keys = scored.select("session", "aid", *(f"prerank_{t}" for t in TASKS))
    rank_df = keys.select("session", "aid")
    for task in TASKS:
        col = f"prerank_{task}"
        r_t = (
            keys.select("session", "aid", col)
            .sort(["session", col, "aid"], descending=[False, True, False])
            .with_columns((pl.int_range(pl.len()).over("session") + 1).cast(pl.Int32).alias(f"_r_{task}"))
            .select("session", "aid", f"_r_{task}")
        )
        rank_df = rank_df.join(r_t, on=["session", "aid"], how="left")

    rrf_expr = sum(
        float(TASK_WEIGHTS[t]) / (pl.col(f"_r_{t}").cast(pl.Float32) + float(rrf_k)) for t in TASKS
    )
    in_union_expr = (
        (pl.col("_r_clicks") <= ks["clicks"])
        | (pl.col("_r_carts") <= ks["carts"])
        | (pl.col("_r_orders") <= ks["orders"])
    )
    ranked = rank_df.with_columns(
        rrf_expr.cast(pl.Float32).alias("_s_rrf"),
        in_union_expr.cast(pl.Int8).alias("_in_union"),
    )

    if budget is not None:
        if exact_budget:
            keep_full = (
                ranked.sort(["session", "_in_union", "_s_rrf", "aid"], descending=[False, True, True, False])
                .group_by("session", maintain_order=True)
                .head(budget)
            )
        else:
            keep_full = (
                ranked.filter(pl.col("_in_union") == 1)
                .sort(["session", "_s_rrf", "aid"], descending=[False, True, False])
                .group_by("session", maintain_order=True)
                .head(budget)
            )
    else:
        keep_full = ranked.filter(pl.col("_in_union") == 1)

    keep = keep_full.select("session", "aid")
    out = scored.join(keep, on=["session", "aid"], how="semi").sort(["session", "aid"])

    if log_stats:
        counts = out.group_by("session").agg(pl.len().alias("n"))
        n_sess = counts.height
        mean_c = out.height / max(n_sess, 1)
        p50 = float(counts["n"].quantile(0.5)) if n_sess else 0.0
        p95 = float(counts["n"].quantile(0.95)) if n_sess else 0.0
        ret_parts: list[str] = []
        for task in TASKS:
            before = int(ranked.filter(pl.col(f"_r_{task}") <= ks[task]).height)
            after = int(keep_full.filter(pl.col(f"_r_{task}") <= ks[task]).height)
            ret_parts.append(f"{task}={100.0 * after / max(before, 1):.1f}%")
        LOGGER.info(
            "prerank selected (budget=%s, exact=%s): %d rows across %d sessions (mean=%.1f, p50=%.0f, p95=%.0f) | quota_ret: %s",
            budget,
            exact_budget,
            out.height,
            n_sess,
            mean_c,
            p50,
            p95,
            ", ".join(ret_parts),
        )
    return out


def select_rrf_candidates(frame: pl.DataFrame, budget: int = 90, log_stats: bool = True) -> pl.DataFrame:
    """Simple RRF-top-B rule baseline matching the exact candidate budget of COLD pre-ranking."""
    if frame.height == 0:
        return frame
    if budget <= 0:
        raise ValueError(f"budget must be > 0, got {budget}")
    out = (
        frame.sort(["session", "recall_rrf", "aid"], descending=[False, True, False])
        .group_by("session", maintain_order=True)
        .head(budget)
        .sort(["session", "aid"])
    )
    if log_stats:
        counts = out.group_by("session").agg(pl.len().alias("n"))
        n_sess = counts.height
        LOGGER.info(
            "rrf pre-rank baseline (budget=%d): %d rows across %d sessions (mean=%.1f, p50=%.0f, p95=%.0f)",
            budget,
            out.height,
            n_sess,
            out.height / max(n_sess, 1),
            float(counts["n"].quantile(0.5)) if n_sess else 0.0,
            float(counts["n"].quantile(0.95)) if n_sess else 0.0,
        )
    return out


def _eval_prerank_union_coverage(
    scored: pl.DataFrame,
    labels: pl.DataFrame,
    topk_per_task: int | dict[str, int],
    budget: int | None,
    exact_budget: bool,
    rrf_k: float,
    eval_k: int,
) -> tuple[float, float, float]:
    """Evaluate union oracle weighted_coverage@eval_k (early-stop KPI) + standalone Recall@eval_k."""
    sel = select_prerank_candidates(
        scored,
        topk_per_task=topk_per_task,
        budget=budget,
        exact_budget=exact_budget,
        rrf_k=rrf_k,
        log_stats=False,
    )
    cov = candidate_coverage(sel, labels, k=eval_k)[f"weighted_coverage@{eval_k}"]
    rec = evaluate_ranking(scored, labels, {t: f"prerank_{t}" for t in TASKS}, k=eval_k)[
        f"weighted_recall@{eval_k}"
    ]
    n_sess = max(int(sel["session"].n_unique()), 1)
    mean_c = float(sel.height) / n_sess
    return cov, rec, mean_c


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
        sw_mode = str(cfg.get("session_weight_mode", "uniform"))
        topk_cfg = cfg.get("topk_per_task", 60)
        budget, exact_budget, rrf_k, eval_k = _resolve_budget(cfg)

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
                loss = listwise_multitask_loss(
                    logits,
                    yb,
                    mask,
                    task_weights=tw,
                    temperature=temp,
                    session_weight_mode=sw_mode,
                    eval_k=eval_k,
                )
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
                val_cov, val_rec, mean_c = _eval_prerank_union_coverage(
                    scored, val_labels, topk_cfg, budget, exact_budget, rrf_k, eval_k
                )
                msg += (
                    f" | val_union_cov@{eval_k}={val_cov:.4f}"
                    f" | val_recall@{eval_k}={val_rec:.4f} (cands={mean_c:.1f})"
                )
                if val_cov > best_score + 1e-6:
                    best_score = val_cov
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
        teacher_frame: pl.DataFrame | None = None,
        teacher_cols: dict[str, str] | None = None,
        val_frame: pl.DataFrame | None = None,
        val_labels: pl.DataFrame | None = None,
        alpha: float = 0.4,
        teacher_temperature: float = 0.5,
        student_temperature: float = 1.0,
        epochs: int = 3,
    ) -> "COLDPreRanker":
        """RankFlow-style full-space post-distillation (or fair ``sup_only`` fine-tuning).

        - Keeps supervised listwise loss over the ENTIRE recall space (``left join``) so the
          pre-ranker never forgets unselected recall negatives.
        - Validates teacher scores per ``(session, task)``: requires >= 2 finite scores with
          std > 1e-6 for that task head, skipping constant or non-finite teacher heads.
        - When ``teacher_frame is None`` (``sup_only`` mode) or a batch has zero valid teacher
          heads, keeps full supervised loss scale cleanly.
        - Tracks & restores ``best_state`` ONLY when both ``val_frame`` and ``val_labels`` are
          provided; without validation, retains the final trained weights.
        """
        if self.model is None or self.mean is None or self.std is None:
            raise RuntimeError("Fit the pre-ranker before distilling")
        if not 0.0 <= float(alpha) <= 1.0:
            raise ValueError(f"distill alpha must be in [0, 1], got {alpha}")
        if float(teacher_temperature) <= 0.0 or float(student_temperature) <= 0.0:
            raise ValueError("teacher_temperature and student_temperature must be > 0")
        if int(epochs) < 1:
            raise ValueError(f"distill epochs must be >= 1, got {epochs}")
        if train_frame.height == 0:
            return self

        use_teacher = teacher_frame is not None and teacher_cols is not None and float(alpha) > 0.0
        if use_teacher:
            assert teacher_frame is not None and teacher_cols is not None
            # Per-(session, task) finite check + z-standardisation.
            clean_exprs: list[pl.Expr] = []
            for t in TASKS:
                raw = pl.col(teacher_cols[t]).cast(pl.Float64)
                is_fin = raw.is_not_null() & raw.is_finite()
                clean_exprs.append(pl.when(is_fin).then(raw).otherwise(None).alias(f"_fin_{t}"))
            t_clean = teacher_frame.select("session", "aid", *clean_exprs)
            z_exprs: list[pl.Expr] = []
            v_exprs: list[pl.Expr] = []
            for t in TASKS:
                c = pl.col(f"_fin_{t}")
                cnt = c.count().over("session")
                mu = c.mean().over("session")
                sd = c.std().over("session").fill_null(0.0)
                valid_t = c.is_not_null() & (cnt >= 2) & (sd > 1e-6)
                v_exprs.append(valid_t.alias(f"_tv_{t}"))
                z_exprs.append(
                    pl.when(valid_t).then((c - mu) / sd).otherwise(0.0).cast(pl.Float32).alias(f"_t_{t}")
                )
            teacher_sel = t_clean.select("session", "aid", *z_exprs, *v_exprs)
            joined = train_frame.join(teacher_sel, on=["session", "aid"], how="left").with_columns(
                *[pl.col(f"_t_{t}").fill_null(0.0).cast(pl.Float32) for t in TASKS],
                *[pl.col(f"_tv_{t}").fill_null(False) for t in TASKS],
            )
            extra_cols = [*(f"_t_{t}" for t in TASKS), *(f"_tv_{t}" for t in TASKS)]
            packed = _group_sessions(joined, self.feature_cols, with_labels=True, extra_cols=extra_cols)
            t_scores: np.ndarray | None = np.column_stack([packed.pop(f"_t_{t}") for t in TASKS]).astype(
                np.float32, copy=False
            )
            t_valid: np.ndarray | None = np.column_stack([packed.pop(f"_tv_{t}") for t in TASKS]).astype(
                np.bool_, copy=False
            )
            del joined
        else:
            packed = _group_sessions(train_frame, self.feature_cols, with_labels=True)
            t_scores = None
            t_valid = None

        rng = np.random.default_rng(self.seed + 77)
        opt = torch.optim.AdamW(self.model.parameters(), lr=float(self.cfg.get("learning_rate", 2e-3)) * 0.25)
        batch_size = int(self.cfg.get("batch_size", 256))
        tw = tuple(float(w) for w in self.cfg.get("task_weights", [0.2, 0.35, 0.45]))
        sw_mode = str(self.cfg.get("session_weight_mode", "uniform"))
        sup_temp = float(self.cfg.get("temperature", 1.5))
        topk_cfg = self.cfg.get("topk_per_task", 60)
        budget, exact_budget, rrf_k, eval_k = _resolve_budget(self.cfg)
        n_groups = len(packed["starts"])

        has_val = val_frame is not None and val_labels is not None
        best_state: dict[str, torch.Tensor] | None = None
        best_score = -1.0
        if has_val:
            assert val_frame is not None and val_labels is not None
            best_state = copy.deepcopy(self.model.state_dict())
            best_score, _, _ = _eval_prerank_union_coverage(
                self.score(val_frame), val_labels, topk_cfg, budget, exact_budget, rrf_k, eval_k
            )

        mode_tag = "distill" if use_teacher else "sup_only"
        for epoch in range(1, int(epochs) + 1):
            self.model.train()
            perm = rng.permutation(n_groups)
            acc = 0.0
            steps = 0
            for i0 in range(0, n_groups, batch_size):
                gidx = perm[i0 : i0 + batch_size]
                xb, mask, yb, tb, tmask = _collate_session_batch(packed, gidx, self.mean, self.std, t_scores, t_valid)
                xb, mask, yb = xb.to(self.device), mask.to(self.device), yb.to(self.device)
                opt.zero_grad(set_to_none=True)
                logits = self.model(xb).float()
                sup_loss = listwise_multitask_loss(
                    logits,
                    yb,
                    mask,
                    task_weights=tw,
                    temperature=sup_temp,
                    session_weight_mode=sw_mode,
                    eval_k=eval_k,
                )

                if use_teacher and tb is not None and tmask is not None:
                    tb = tb.to(self.device)
                    tmask = tmask.to(self.device)  # [B, C, 3]
                    kd_total = logits.sum() * 0.0
                    kd_w_sum = 0.0
                    for ti, w in enumerate(tw):
                        tm_i = tmask[:, :, ti]  # [B, C]
                        has_t = tm_i.sum(dim=1) >= 2
                        if not has_t.any():
                            continue
                        sub_m = tm_i[has_t]
                        s_logp = F.log_softmax((logits[has_t, :, ti] / student_temperature).masked_fill(~sub_m, -1e9), dim=1)
                        t_logp = F.log_softmax((tb[has_t, :, ti].float() / teacher_temperature).masked_fill(~sub_m, -1e9), dim=1)
                        t_prob = t_logp.exp().masked_fill(~sub_m, 0.0)
                        kl_t = (t_prob * (t_logp - s_logp)).masked_fill(~sub_m, 0.0).sum(dim=1).mean()
                        kd_total = kd_total + float(w) * kl_t
                        kd_w_sum += float(w)
                    if kd_w_sum > 0.0:
                        kd_loss = kd_total / kd_w_sum
                        loss = (1.0 - float(alpha)) * sup_loss + float(alpha) * kd_loss
                    else:
                        # No valid teacher head in this batch: keep full supervised loss scale.
                        loss = sup_loss
                else:
                    loss = sup_loss

                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Non-finite pre-ranker {mode_tag} loss")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 5.0)
                opt.step()
                acc += float(loss.item())
                steps += 1

            msg = f"prerank {mode_tag} epoch {epoch}/{epochs}: loss={acc / max(steps, 1):.4f}"
            if has_val:
                assert val_frame is not None and val_labels is not None
                val_cov, val_rec, mean_c = _eval_prerank_union_coverage(
                    self.score(val_frame), val_labels, topk_cfg, budget, exact_budget, rrf_k, eval_k
                )
                msg += (
                    f" | val_union_cov@{eval_k}={val_cov:.4f}"
                    f" | val_recall@{eval_k}={val_rec:.4f} (cands={mean_c:.1f})"
                )
                if val_cov >= best_score:
                    best_score = val_cov
                    best_state = copy.deepcopy(self.model.state_dict())
            LOGGER.info(msg)

        if has_val and best_state is not None:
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


def oof_prerank_select(
    train_frame: pl.DataFrame,
    train_labels: pl.DataFrame,
    feature_cols: list[str],
    cfg: dict[str, Any],
    seed: int = 2026,
) -> pl.DataFrame:
    """2-fold cross-fitted pre-ranking on train sessions to prevent in-sample selection bias.

    Each fold reserves an internal 10% session split and evaluates union coverage against
    the TRUE complete GT ``train_labels`` (including unrecalled positives in the denominator)
    using the exact same fixed-budget selector as production pre-ranking.
    """
    topk = cfg.get("topk_per_task", 60)
    budget, exact_budget, rrf_k, _ = _resolve_budget(cfg)
    is_fold0 = session_hash_fraction("session", seed + 101) < 0.5
    f0 = train_frame.filter(is_fold0)
    f1 = train_frame.filter(~is_fold0)
    if f0.height == 0 or f1.height == 0:
        LOGGER.warning("Too few sessions for 2-fold pre-rank OOF; falling back to single fit")
        pr = COLDPreRanker(feature_cols, cfg, seed=seed).fit(train_frame)
        return select_prerank_candidates(pr.score(train_frame), topk, budget=budget, exact_budget=exact_budget, rrf_k=rrf_k)

    parts: list[pl.DataFrame] = []
    for fold_idx, (fit_df, score_df, fold_mask_expr) in enumerate(
        ((f0, f1, is_fold0), (f1, f0, ~is_fold0))
    ):
        LOGGER.info("prerank OOF fold %d/2: fit=%d rows -> score=%d rows", fold_idx + 1, fit_df.height, score_df.height)
        is_inner_val = session_hash_fraction("session", seed + 400 + fold_idx) < 0.10
        inner_val = fit_df.filter(is_inner_val)
        inner_tr = fit_df.filter(~is_inner_val)
        inner_labels = train_labels.filter(fold_mask_expr & is_inner_val)
        has_val_pos = (
            inner_tr.height > 0
            and inner_val.height > 0
            and inner_labels.height > 0
            and sum(int(inner_labels[f"y_{t}"].sum()) for t in TASKS) > 0
        )
        if has_val_pos:
            pr = COLDPreRanker(feature_cols, cfg, seed=seed + fold_idx + 1).fit(
                inner_tr, val_frame=inner_val, val_labels=inner_labels
            )
        else:
            pr = COLDPreRanker(feature_cols, cfg, seed=seed + fold_idx + 1).fit(fit_df)
        parts.append(
            select_prerank_candidates(
                pr.score(score_df), topk, budget=budget, exact_budget=exact_budget, rrf_k=rrf_k
            )
        )
    return pl.concat(parts).sort(["session", "aid"])
