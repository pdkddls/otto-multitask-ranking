from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score

TASKS = ("clicks", "carts", "orders")
TASK_WEIGHTS = {"clicks": 0.1, "carts": 0.3, "orders": 0.6}


def binary_metrics(
    y_true: np.ndarray,
    y_score: np.ndarray,
    ranking_scores: np.ndarray | None = None,
) -> dict[str, float]:
    """Candidate-conditioned pointwise diagnostics.

    These are *not* exposure CTR/CVR metrics because OTTO has no impression log.
    The primary benchmark remains session-level Recall@20.
    """
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    ordering = y_score if ranking_scores is None else np.asarray(ranking_scores)
    if not np.isfinite(y_score).all() or not np.isfinite(ordering).all():
        raise FloatingPointError("Binary metrics require finite prediction scores")
    auc = float("nan")
    pr_auc = float("nan")
    if len(np.unique(y_true)) > 1:
        auc = float(roc_auc_score(y_true, ordering))
        pr_auc = float(average_precision_score(y_true, ordering))
    return {
        "auc": auc,
        "pr_auc": pr_auc,
        "logloss": float(log_loss(y_true, np.clip(y_score, 1e-7, 1 - 1e-7), labels=[0, 1])),
    }


def _ranked_aids(predictions: pd.DataFrame, score_col: str, k: int) -> dict[int, list[int]]:
    if k < 1:
        raise ValueError("Ranking K must be >= 1")
    if not np.isfinite(predictions[score_col].to_numpy()).all():
        raise FloatingPointError(f"Non-finite ranking scores in {score_col}")
    ranked = (
        predictions.sort_values(["session", score_col, "aid"], ascending=[True, False, True], kind="stable")
        .drop_duplicates(["session", "aid"], keep="first")
        .groupby("session", sort=False)
        .head(k)
        .groupby("session", sort=False)["aid"]
        .apply(lambda s: [int(x) for x in s.tolist()])
        .to_dict()
    )
    return {int(k_): v for k_, v in ranked.items()}


def recall_at_k(
    predictions: pd.DataFrame,
    ground_truth: dict[int, dict[str, set[int]]],
    score_col: str,
    task: str,
    k: int = 20,
) -> float:
    """Compute OTTO/Kaggle corpus Recall@K with denominator min(K, |GT|)."""
    hits = 0
    total = 0
    ranked = _ranked_aids(predictions, score_col, k)
    for session, truth_by_task in ground_truth.items():
        truth = truth_by_task.get(task, set())
        if not truth:
            continue
        pred = set(ranked.get(int(session), []))
        hits += len(pred & truth)
        total += min(k, len(truth))
    return hits / total if total else 0.0


def ndcg_at_k(
    predictions: pd.DataFrame,
    ground_truth: dict[int, dict[str, set[int]]],
    score_col: str,
    task: str,
    k: int = 20,
) -> float:
    """Mean session NDCG@K using binary relevance for the selected task."""
    ranked = _ranked_aids(predictions, score_col, k)
    values: list[float] = []
    for session, truth_by_task in ground_truth.items():
        truth = truth_by_task.get(task, set())
        if not truth:
            continue
        aids = ranked.get(int(session), [])
        dcg = 0.0
        for rank, aid in enumerate(aids, start=1):
            if aid in truth:
                dcg += 1.0 / np.log2(rank + 1.0)
        ideal_hits = min(k, len(truth))
        idcg = sum(1.0 / np.log2(rank + 1.0) for rank in range(1, ideal_hits + 1))
        values.append(dcg / idcg if idcg else 0.0)
    return float(np.mean(values)) if values else 0.0


def mrr_at_k(
    predictions: pd.DataFrame,
    ground_truth: dict[int, dict[str, set[int]]],
    score_col: str,
    task: str,
    k: int = 20,
) -> float:
    """Mean reciprocal rank of the first relevant item, up to K."""
    ranked = _ranked_aids(predictions, score_col, k)
    values: list[float] = []
    for session, truth_by_task in ground_truth.items():
        truth = truth_by_task.get(task, set())
        if not truth:
            continue
        rr = 0.0
        for rank, aid in enumerate(ranked.get(int(session), []), start=1):
            if aid in truth:
                rr = 1.0 / rank
                break
        values.append(rr)
    return float(np.mean(values)) if values else 0.0


def task_ranking_column(predictions: pd.DataFrame, task: str) -> str:
    """Prefer raw logits: float32 sigmoid can collapse distinct scores to 1/0.

    Old probability-only prediction tables remain readable, but their lost
    ordering precision cannot be recovered without scoring the model again.
    """
    logit_col = f"logit_{task}"
    return logit_col if logit_col in predictions else f"p_{task}"


def multi_objective_metrics(
    predictions: pd.DataFrame,
    ground_truth: dict[int, dict[str, set[int]]],
    k: int = 20,
    prefix: str = "",
) -> dict[str, float]:
    result: dict[str, float] = {}
    weighted = 0.0
    for task in TASKS:
        score_col = task_ranking_column(predictions, task)
        rec = recall_at_k(predictions, ground_truth, score_col, task, k)
        result[f"{prefix}recall@{k}_{task}"] = rec
        result[f"{prefix}ndcg@{k}_{task}"] = ndcg_at_k(predictions, ground_truth, score_col, task, k)
        result[f"{prefix}mrr@{k}_{task}"] = mrr_at_k(predictions, ground_truth, score_col, task, k)
        weighted += TASK_WEIGHTS[task] * rec
    result[f"{prefix}weighted_recall@{k}"] = weighted
    return result


def multi_objective_recall(
    predictions: pd.DataFrame,
    ground_truth: dict[int, dict[str, set[int]]],
    k: int = 20,
) -> dict[str, float]:
    """Backward-compatible wrapper returning the official Recall metrics."""
    metrics = multi_objective_metrics(predictions, ground_truth, k)
    return {key: value for key, value in metrics.items() if "recall" in key}
