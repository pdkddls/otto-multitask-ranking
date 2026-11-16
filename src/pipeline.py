from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader

from src.config import set_seed
from src.data.otto import (
    build_ground_truth,
    filter_queries_after_cut,
    global_temporal_session_split,
    temporal_session_split,
)
from src.evaluation.metrics import TASKS, TASK_WEIGHTS, multi_objective_metrics, recall_at_k
from src.features.build_features import (
    build_candidate_features,
    dense_feature_columns,
    drop_cross_features,
)
from src.models.din_ple import DINMultiTaskModel
from src.models.request_ranker import RequestUnifiedRanker
from src.rankers.gbdt import GBDTCoarseRanker
from src.retrieval.covisitation import CovisitationRecall
from src.retrieval.history import history_recall
from src.retrieval.itemcf import ItemCFRecall
from src.retrieval.merge import merge_recall_frames
from src.retrieval.popularity import popularity_recall
from src.retrieval.word2vec import Word2VecRecall
from src.retrieval.transition import TransitionRecall
from src.training.dataset import (
    ItemVocab,
    RankingDataset,
    SessionRankingDataset,
    downsample_negatives,
    session_ranking_collate,
)
from src.training.train import predict_model, train_model


@dataclass
class PipelineArtifacts:
    metrics: dict[str, float]
    train_info: dict[str, Any]
    candidates: pd.DataFrame
    predictions: pd.DataFrame  # untouched temporal test predictions
    validation_predictions: pd.DataFrame
    feature_columns: list[str]
    model: torch.nn.Module
    vocab: ItemVocab
    scaler: StandardScaler
    split_stats: dict[str, int]


class RecallBundle:
    def __init__(self, reference_events: pd.DataFrame, cfg: dict[str, Any], seed: int) -> None:
        rcfg = cfg["retrieval"]
        self.rcfg = rcfg
        self.reference_events = reference_events
        self.covis = CovisitationRecall(rcfg["max_neighbors"]).fit(reference_events)
        self.itemcf = ItemCFRecall(rcfg["max_neighbors"]).fit(reference_events)
        self.w2v = Word2VecRecall(seed=seed).fit(reference_events)
        self.transition_enabled = bool(rcfg.get("transition_enabled", True))
        self.transition = None
        if self.transition_enabled:
            self.transition = TransitionRecall(
                max_neighbors=rcfg["max_neighbors"],
                window=int(rcfg.get("transition_window", 20)),
                time_decay_seconds=float(rcfg.get("transition_time_decay_seconds", 3600.0)),
                smoothing=float(rcfg.get("transition_smoothing", 5.0)),
            ).fit(reference_events)

    def recall(self, query_history: pd.DataFrame) -> pd.DataFrame:
        rcfg = self.rcfg
        query_sessions = query_history["session"].drop_duplicates().tolist()
        transition_frame = (
            self.transition.recall(query_history, int(rcfg.get("transition_topk", 100)))
            if self.transition is not None
            else pd.DataFrame(columns=["session", "aid", "score_trans", "trans_score_carts", "trans_score_orders"])
        )
        frames = [
            history_recall(query_history, rcfg["history_topk"]),
            self.covis.recall(query_history, rcfg["covis_topk"]),
            self.itemcf.recall(query_history, rcfg["itemcf_topk"]),
            self.w2v.recall(query_history, rcfg["word2vec_topk"]),
            transition_frame,
            popularity_recall(self.reference_events, rcfg["popularity_topk"], query_sessions),
        ]
        return merge_recall_frames(frames, rcfg["merged_topk"])


def _session_time_meta(events: pd.DataFrame) -> pd.DataFrame:
    return (
        events.groupby("session", sort=False)["ts"]
        .agg(session_start="min", session_end="max")
        .reset_index()
        .sort_values(["session_start", "session_end", "session"], kind="stable")
        .reset_index(drop=True)
    )


def _time_aware_query_blocks(
    train_events: pd.DataFrame,
    train_history: pd.DataFrame,
    n_folds: int,
) -> list[tuple[int, set[int], set[int]]]:
    """Expanding-window blocks for retrieval OOF.

    The first chronological block is warm-up/reference only.  Each later block
    is queried using global retrieval assets fitted only on sessions that ended
    strictly before that block begins.
    """
    eligible = set(map(int, train_history["session"].unique().tolist()))
    meta = _session_time_meta(train_events)
    query_meta = meta[meta["session"].isin(eligible)].copy()
    if len(query_meta) < 4:
        raise ValueError("Too few eligible training sessions for time-aware OOF")

    n_folds = max(2, min(int(n_folds), len(query_meta) - 1))
    # n_folds query blocks + one warm-up block.
    index_parts = np.array_split(np.arange(len(query_meta)), n_folds + 1)
    parts = [query_meta.iloc[idx].copy() for idx in index_parts if len(idx)]
    blocks: list[tuple[int, set[int], set[int]]] = []
    for fold_idx, query_part in enumerate(parts[1:], start=1):
        query_ids = set(map(int, query_part["session"].tolist()))
        query_start = int(query_part["session_start"].min())
        reference_ids = set(
            map(int, meta.loc[meta["session_end"] < query_start, "session"].tolist())
        )
        # Never allow a query session to fit the global retrieval models.
        reference_ids -= query_ids
        if not reference_ids or not query_ids:
            continue
        blocks.append((fold_idx, reference_ids, query_ids))
    if len(blocks) < 2:
        raise ValueError(
            "Time-aware OOF produced fewer than two query blocks; use a larger or more time-diverse sample"
        )
    return blocks


def _build_time_oof_training_frame(
    train_events: pd.DataFrame,
    train_history: pd.DataFrame,
    truth: dict[int, dict[str, set[int]]],
    cfg: dict[str, Any],
    seed: int,
) -> pd.DataFrame:
    n_folds = int(cfg["retrieval"].get("oof_folds", 3))
    blocks = _time_aware_query_blocks(train_events, train_history, n_folds)
    frames: list[pd.DataFrame] = []
    session_meta = _session_time_meta(train_events).set_index("session")

    for fold_idx, reference_ids, query_ids in blocks:
        reference_events = train_events[train_events["session"].isin(reference_ids)].reset_index(drop=True)
        query_history = train_history[train_history["session"].isin(query_ids)].reset_index(drop=True)
        if reference_events.empty or query_history.empty:
            continue
        recall_bundle = RecallBundle(reference_events, cfg, seed + fold_idx)
        candidates = recall_bundle.recall(query_history)
        fold_frame = build_candidate_features(
            candidates,
            query_history,
            truth,
            item_history=reference_events,
        )
        query_start_ts = int(session_meta.loc[list(query_ids), "session_start"].min())
        fold_frame["_meta_oof_fold"] = int(fold_idx)
        fold_frame["_meta_query_start_ts"] = query_start_ts
        fold_frame["_meta_session_end_ts"] = fold_frame["session"].map(session_meta["session_end"]).astype("int64")
        frames.append(fold_frame)

    if len(frames) < 2:
        raise ValueError("Time-aware OOF candidate generation produced too few training frames")
    return pd.concat(frames, ignore_index=True)


def _make_rough_rankers(
    frame: pd.DataFrame,
    feature_cols: list[str],
    rough_cfg: dict[str, Any],
    seed: int,
) -> dict[str, GBDTCoarseRanker]:
    mode = str(rough_cfg.get("mode", "per_task")).lower()
    common = dict(
        feature_columns=feature_cols,
        n_estimators=rough_cfg["n_estimators"],
        learning_rate=rough_cfg["learning_rate"],
        max_depth=rough_cfg["max_depth"],
        objective=rough_cfg.get("objective", "lambdarank"),
        allow_fallback=bool(rough_cfg.get("allow_fallback", False)),
        n_jobs=int(rough_cfg.get("n_jobs", 4)),
    )
    if mode == "per_task":
        return {
            task: GBDTCoarseRanker(**common, seed=seed + i, relevance_task=task).fit(frame)
            for i, task in enumerate(TASKS)
        }
    if mode == "unified":
        return {"unified": GBDTCoarseRanker(**common, seed=seed).fit(frame)}
    raise ValueError(f"Unknown rough_rank.mode: {mode}")


def _score_and_select_rough(
    frame: pd.DataFrame,
    rankers: dict[str, GBDTCoarseRanker],
    topk: int,
) -> tuple[pd.DataFrame, list[str], dict[str, str]]:
    """Score candidates and select a label-free top-k union."""
    out = frame.copy().reset_index(drop=True)
    out["_row_id"] = np.arange(len(out), dtype=np.int64)
    score_cols: list[str] = []
    task_score_col: dict[str, str] = {}
    selected_ids: set[int] = set()

    if "unified" in rankers:
        col = "rough_score"
        out[col] = rankers["unified"].predict(out)
        score_cols.append(col)
        for task in TASKS:
            task_score_col[task] = col
        chosen = (
            out.sort_values(["session", col, "aid"], ascending=[True, False, True], kind="stable")
            .groupby("session", sort=False)
            .head(topk)
        )
        selected_ids.update(map(int, chosen["_row_id"].tolist()))
    else:
        for task in TASKS:
            col = f"rough_score_{task}"
            out[col] = rankers[task].predict(out)
            score_cols.append(col)
            task_score_col[task] = col
            chosen = (
                out.sort_values(["session", col, "aid"], ascending=[True, False, True], kind="stable")
                .groupby("session", sort=False)
                .head(topk)
            )
            selected_ids.update(map(int, chosen["_row_id"].tolist()))
        # Useful generic feature while final evaluation still ranks per task.
        out["rough_score"] = (
            0.1 * out["rough_score_clicks"]
            + 0.3 * out["rough_score_carts"]
            + 0.6 * out["rough_score_orders"]
        )
        score_cols.append("rough_score")

    selected = out[out["_row_id"].isin(selected_ids)].drop(columns=["_row_id"])
    return selected.reset_index(drop=True), score_cols, task_score_col


def _build_time_oof_rough_training_frame(
    train_frame: pd.DataFrame,
    feature_cols: list[str],
    rough_cfg: dict[str, Any],
    seed: int,
) -> tuple[pd.DataFrame, list[str]]:
    """Generate out-of-sample rough scores for the deep-ranker training set.

    For fold f, the coarse ranker is trained only on earlier candidate folds.
    The first candidate fold is therefore warm-up for the rough ranker and is
    not used to train the downstream deep ranker.
    """
    folds = sorted(map(int, train_frame["_meta_oof_fold"].unique().tolist()))
    selected_parts: list[pd.DataFrame] = []
    rough_feature_cols: list[str] | None = None
    for fold in folds:
        current = train_frame[train_frame["_meta_oof_fold"] == fold]
        if current.empty:
            continue
        # A prior start-time block can contain long sessions that finish after
        # the current block begins. Their labels were not yet observable then,
        # so they must not train this fold's rough ranker.
        current_start_ts = int(current["_meta_query_start_ts"].min())
        prior = train_frame[
            (train_frame["_meta_oof_fold"] < fold)
            & (train_frame["_meta_session_end_ts"] < current_start_ts)
        ]
        if prior.empty:
            continue
        rankers = _make_rough_rankers(prior, feature_cols, rough_cfg, seed + 100 * fold)
        selected, score_cols, _ = _score_and_select_rough(current, rankers, int(rough_cfg["topk"]))
        rough_feature_cols = score_cols
        selected_parts.append(selected)
    if not selected_parts or rough_feature_cols is None:
        raise ValueError("Could not create time-aware OOF rough-ranker scores")
    return pd.concat(selected_parts, ignore_index=True), rough_feature_cols


def _standardize_frames(
    train_frame: pd.DataFrame,
    other_frames: list[pd.DataFrame],
    feature_cols: list[str],
) -> StandardScaler:
    scaler = StandardScaler()
    train_scaled = scaler.fit_transform(train_frame[feature_cols]).astype(np.float32)
    for idx, column in enumerate(feature_cols):
        train_frame[column] = train_scaled[:, idx]
    for frame in other_frames:
        scaled = scaler.transform(frame[feature_cols]).astype(np.float32)
        for idx, column in enumerate(feature_cols):
            frame[column] = scaled[:, idx]
    return scaler


def _prediction_frame(frame: pd.DataFrame, pred: dict[str, np.ndarray]) -> pd.DataFrame:
    """Build exported scores from raw logits, preserving ordering precision."""
    predictions = frame[["session", "aid", *(f"y_{t}" for t in TASKS)]].copy()
    for task in TASKS:
        predictions[f"logit_{task}"] = pred[task]
        predictions[f"p_{task}"] = torch.sigmoid(torch.as_tensor(pred[task])).numpy()
    predictions["final_score"] = (
        0.1 * predictions["p_clicks"]
        + 0.3 * predictions["p_carts"]
        + 0.6 * predictions["p_orders"]
    )
    # Legacy auxiliary score only. Official OTTO evaluation ranks each task
    # by logit_<task>, then combines the three Recall values, not probabilities.
    return predictions


def _candidate_recall_metrics(
    frame: pd.DataFrame,
    truth: dict[int, dict[str, set[int]]],
    score_col_by_task: dict[str, str],
    k: int,
    prefix: str,
) -> dict[str, float]:
    out: dict[str, float] = {}
    for task in TASKS:
        out[f"{prefix}recall@{k}_{task}"] = recall_at_k(
            frame, truth, score_col_by_task[task], task, k
        )
    return out




def _oov_diagnostics(
    vocab: ItemVocab,
    history: pd.DataFrame,
    frame: pd.DataFrame,
    truth: dict[int, dict[str, set[int]]],
    prefix: str,
) -> dict[str, float]:
    known = set(vocab.aid_to_idx)
    out: dict[str, float] = {}
    out[f"{prefix}history_oov_rate"] = (
        float((~history["aid"].isin(known)).mean()) if len(history) else 0.0
    )
    out[f"{prefix}candidate_oov_rate"] = (
        float((~frame["aid"].isin(known)).mean()) if len(frame) else 0.0
    )
    for task in TASKS:
        total = 0
        oov = 0
        for labels in truth.values():
            for aid in labels.get(task, set()):
                total += 1
                oov += int(int(aid) not in known)
        out[f"{prefix}truth_oov_rate_{task}"] = oov / total if total else 0.0
    return out

def run_pipeline(events: pd.DataFrame, cfg: dict[str, Any]) -> PipelineArtifacts:
    seed = int(cfg.get("seed", 2026))
    set_seed(seed)
    dcfg = cfg["data"]

    # 1) Global chronological split first. No later-period event may fit an
    # earlier-period retrieval model or feature statistic.
    train_events, val_events, test_events, split_stats = global_temporal_session_split(
        events,
        val_fraction=float(dcfg.get("val_fraction", 0.15)),
        test_fraction=float(dcfg.get("test_fraction", 0.15)),
    )

    # 2) Within each split, emulate a truncated online session.
    holdout = float(dcfg["holdout_fraction"])
    min_history = int(dcfg.get("min_history", 2))
    train_history, train_future = temporal_session_split(train_events, holdout, min_history)
    val_history, val_future = temporal_session_split(val_events, holdout, min_history)
    test_history, test_future = temporal_session_split(test_events, holdout, min_history)
    val_history, val_future, val_before_cut = filter_queries_after_cut(
        val_history, val_future, split_stats["validation_cut_ts"]
    )
    test_history, test_future, test_before_cut = filter_queries_after_cut(
        test_history, test_future, split_stats["test_cut_ts"]
    )
    if val_history.empty or test_history.empty:
        raise ValueError(
            "Temporal split has no validation/test queries whose observed prefix reaches the split boundary. "
            "Use a larger sample or inspect the timestamp distribution."
        )
    split_stats["validation_queries_before_cut_dropped"] = int(val_before_cut)
    split_stats["test_queries_before_cut_dropped"] = int(test_before_cut)
    split_stats["validation_query_sessions"] = int(val_history["session"].nunique())
    split_stats["test_query_sessions"] = int(test_history["session"].nunique())
    train_truth = build_ground_truth(train_future)
    val_truth = build_ground_truth(val_future)
    test_truth = build_ground_truth(test_future)

    # 3) Retrieval training candidates: expanding-window, time-aware OOF.
    train_candidates = _build_time_oof_training_frame(
        train_events, train_history, train_truth, cfg, seed
    )
    train_candidate_rows_before_rough = int(len(train_candidates))
    # 4) Validation/test retrieval assets are frozen on the complete training
    # period, which is entirely earlier than both evaluation periods.
    frozen_recall = RecallBundle(train_events, cfg, seed)
    val_candidates_raw = frozen_recall.recall(val_history)
    val_frame = build_candidate_features(
        val_candidates_raw, val_history, val_truth, item_history=train_events
    )
    del val_candidates_raw
    test_candidates_raw = frozen_recall.recall(test_history)
    test_frame = build_candidate_features(
        test_candidates_raw, test_history, test_truth, item_history=train_events
    )
    del test_candidates_raw, frozen_recall
    if not bool(cfg.get("model", {}).get("use_cross_features", True)):
        train_candidates = drop_cross_features(train_candidates)
        val_frame = drop_cross_features(val_frame)
        test_frame = drop_cross_features(test_frame)
    base_feature_cols = dense_feature_columns(train_candidates)
    # These full event tables are no longer needed once retrieval/features are built.
    del train_events, val_events, test_events, train_future, val_future, test_future, train_truth

    metrics: dict[str, float] = {}
    merged_topk = int(cfg["retrieval"]["merged_topk"])
    metrics.update(
        _candidate_recall_metrics(
            val_frame,
            val_truth,
            {task: "recall_score" for task in TASKS},
            merged_topk,
            "val_candidate_",
        )
    )
    metrics.update(
        _candidate_recall_metrics(
            test_frame,
            test_truth,
            {task: "recall_score" for task in TASKS},
            merged_topk,
            "test_candidate_",
        )
    )

    # 5) Coarse ranker. Deep-ranker training receives only out-of-sample rough
    # scores; val/test receive scores from rankers fit on all training candidates.
    rough_cfg = cfg["rough_rank"]
    if rough_cfg.get("enabled", True):
        deep_train_frame, rough_score_cols = _build_time_oof_rough_training_frame(
            train_candidates, base_feature_cols, rough_cfg, seed
        )
        final_rough_rankers = _make_rough_rankers(
            train_candidates, base_feature_cols, rough_cfg, seed + 999
        )
        del train_candidates
        val_frame, final_score_cols, val_task_score_cols = _score_and_select_rough(
            val_frame, final_rough_rankers, int(rough_cfg["topk"])
        )
        test_frame, _, test_task_score_cols = _score_and_select_rough(
            test_frame, final_rough_rankers, int(rough_cfg["topk"])
        )
        del final_rough_rankers
        # Keep the same dense columns between training and evaluation.
        if set(rough_score_cols) != set(final_score_cols):
            raise RuntimeError("OOF and final rough-ranker feature columns differ")
        feature_cols = base_feature_cols + rough_score_cols
        rough_k = int(rough_cfg["topk"])
        metrics.update(
            _candidate_recall_metrics(
                val_frame, val_truth, val_task_score_cols, rough_k, "val_rough_"
            )
        )
        metrics.update(
            _candidate_recall_metrics(
                test_frame, test_truth, test_task_score_cols, rough_k, "test_rough_"
            )
        )
        # Use the same K as deep ranking, on the same frozen candidate set.
        # Reuses existing scores; no extra baseline training or test tuning.
        evaluation_k = int(cfg["evaluation"]["topk"])
        for prefix, frame, truth, score_cols in [
            ("val_rough_", val_frame, val_truth, val_task_score_cols),
            ("test_rough_", test_frame, test_truth, test_task_score_cols),
        ]:
            rough_metrics = _candidate_recall_metrics(frame, truth, score_cols, evaluation_k, prefix)
            rough_metrics[f"{prefix}weighted_recall@{evaluation_k}"] = sum(
                TASK_WEIGHTS[task] * rough_metrics[f"{prefix}recall@{evaluation_k}_{task}"]
                for task in TASKS
            )
            metrics.update(rough_metrics)
    else:
        deep_train_frame = train_candidates
        feature_cols = base_feature_cols
        del train_candidates

    # 6) Session-aware negative sampling; scaler is fitted only on deep-train.
    deep_train_frame = downsample_negatives(
        deep_train_frame,
        cfg["training"]["negative_ratio"],
        seed,
        min_negatives_per_session=int(cfg["training"].get("min_negatives_per_session", 2)),
    )
    scaler = _standardize_frames(deep_train_frame, [val_frame, test_frame], feature_cols)

    # 7) Vocabulary is built from training-side observable information only.
    vocab = ItemVocab.build(train_history, deep_train_frame)
    metrics.update(_oov_diagnostics(vocab, val_history, val_frame, val_truth, "val_"))
    metrics.update(_oov_diagnostics(vocab, test_history, test_frame, test_truth, "test_"))
    max_len = int(cfg["model"]["history_max_len"])
    train_candidate_rows_for_deep = int(len(deep_train_frame))
    validation_candidate_rows = int(len(val_frame))
    test_candidate_rows = int(len(test_frame))
    retain_candidates = bool(cfg.get("output", {}).get("retain_candidates", False))
    if retain_candidates:
        candidate_artifact = pd.concat(
            [
                deep_train_frame.assign(split="train"),
                val_frame.assign(split="validation"),
                test_frame.assign(split="test"),
            ],
            ignore_index=True,
        )
    else:
        candidate_artifact = pd.DataFrame()

    mcfg = cfg["model"]
    request_level = str(mcfg.get("backbone", "din")).lower() == "request_unified"
    dataset_cls = SessionRankingDataset if request_level else RankingDataset
    train_ds = dataset_cls(deep_train_frame, train_history, feature_cols, vocab, max_len)
    val_ds = dataset_cls(val_frame, val_history, feature_cols, vocab, max_len)
    test_ds = dataset_cls(test_frame, test_history, feature_cols, vocab, max_len)
    # Dataset objects now hold compact metadata plus NumPy feature arrays.
    # Release large intermediate DataFrames before neural training.
    del deep_train_frame, val_frame, test_frame, train_history, val_history, test_history
    batch_size = int(cfg["training"]["batch_size"])
    generator = torch.Generator().manual_seed(seed)
    loader_kwargs = {"collate_fn": session_ranking_collate} if request_level else {}
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        generator=generator,
        **loader_kwargs,
    )
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, **loader_kwargs)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, **loader_kwargs)

    strategy_prefixes = (
        "score_",
        "norm_",
        "hit_",
        "trans_",
        "rough_score",
        "recall_score",
    )
    strategy_feature_indices = [
        idx
        for idx, column in enumerate(feature_cols)
        if column.startswith(strategy_prefixes)
    ]
    if request_level:
        model = RequestUnifiedRanker(
            num_items=vocab.size,
            dense_dim=len(feature_cols),
            embedding_dim=int(mcfg.get("embedding_dim", 32)),
            model_dim=int(mcfg.get("unified_model_dim", 128)),
            num_heads=int(mcfg.get("unified_num_heads", 8)),
            history_layers=int(mcfg.get("unified_history_layers", mcfg.get("unified_layers", 4))),
            cross_layers=int(mcfg.get("unified_cross_layers", 2)),
            ffn_mult=int(mcfg.get("unified_ffn_mult", 4)),
            history_max_len=max_len,
            dropout=float(mcfg.get("dropout", 0.1)),
            time_num_buckets=int(mcfg.get("time_num_buckets", 32)),
            candidate_num_tokens=int(mcfg.get("candidate_num_tokens", 4)),
        )
    else:
        model = DINMultiTaskModel(
            num_items=vocab.size,
            dense_dim=len(feature_cols),
            embedding_dim=mcfg["embedding_dim"],
            expert_dim=mcfg["expert_dim"],
            architecture="ple" if mcfg.get("name", "din_ple") == "din_ple" else mcfg["name"],
            num_shared_experts=mcfg["num_shared_experts"],
            num_task_experts=mcfg["num_task_experts"],
            dropout=mcfg["dropout"],
            ple_levels=mcfg.get("ple_levels", 2),
            backbone=mcfg.get("backbone", "din"),
            history_max_len=max_len,
            rank_mixer_layers=int(mcfg.get("rank_mixer_layers", 2)),
            rank_mixer_ffn_mult=int(mcfg.get("rank_mixer_ffn_mult", 2)),
            frontier_interactions=bool(mcfg.get("frontier_interactions", False)),
            strategy_feature_indices=strategy_feature_indices,
            strategy_aware_gate=bool(mcfg.get("strategy_aware_gate", False)),
            explicit_fm_interaction=bool(mcfg.get("explicit_fm_interaction", False)),
            unified_model_dim=int(mcfg.get("unified_model_dim", 64)),
            unified_num_heads=int(mcfg.get("unified_num_heads", 4)),
            unified_layers=int(mcfg.get("unified_layers", 2)),
            unified_ffn_mult=int(mcfg.get("unified_ffn_mult", 4)),
        )
    model, train_info = train_model(
        model,
        train_loader,
        val_loader,
        epochs=cfg["training"]["epochs"],
        learning_rate=cfg["training"]["learning_rate"],
        weight_decay=cfg["training"]["weight_decay"],
        task_weights=cfg["training"]["task_weights"],
        patience=cfg["training"]["patience"],
        validation_truth=val_truth,
        selection_metric=str(cfg["training"].get("early_stopping_metric", "weighted_recall")),
        selection_topk=int(cfg["evaluation"]["topk"]),
    )

    val_pred = predict_model(model, val_loader, return_logits=True)
    test_pred = predict_model(model, test_loader, return_logits=True)
    validation_predictions = _prediction_frame(val_ds.frame, val_pred)
    test_predictions = _prediction_frame(test_ds.frame, test_pred)

    topk = int(cfg["evaluation"]["topk"])
    metrics.update(multi_objective_metrics(validation_predictions, val_truth, topk, prefix="val_"))
    metrics.update(multi_objective_metrics(test_predictions, test_truth, topk, prefix="test_"))
    for split_name in ("val", "test"):
        rough_key = f"{split_name}_rough_weighted_recall@{topk}"
        if rough_key in metrics:
            metrics[f"{split_name}_deep_minus_rough_weighted_recall@{topk}"] = (
                metrics[f"{split_name}_weighted_recall@{topk}"] - metrics[rough_key]
            )

    # Backward-compatible top-level aliases point to untouched test metrics.
    for task in TASKS:
        metrics[f"recall@{topk}_{task}"] = metrics[f"test_recall@{topk}_{task}"]
        metrics[f"ndcg@{topk}_{task}"] = metrics[f"test_ndcg@{topk}_{task}"]
        metrics[f"mrr@{topk}_{task}"] = metrics[f"test_mrr@{topk}_{task}"]
    metrics[f"weighted_recall@{topk}"] = metrics[f"test_weighted_recall@{topk}"]

    train_info["split_stats"] = split_stats
    train_info["train_candidate_rows_before_rough"] = train_candidate_rows_before_rough
    train_info["train_candidate_rows_for_deep"] = train_candidate_rows_for_deep
    train_info["validation_candidate_rows"] = validation_candidate_rows
    train_info["test_candidate_rows"] = test_candidate_rows
    train_info["candidate_count_per_session"] = {}
    for split_name, dataset in [("train", train_ds), ("validation", val_ds), ("test", test_ds)]:
        counts = dataset.frame.groupby("session", sort=False).size()
        train_info["candidate_count_per_session"][split_name] = {
            "sessions": int(len(counts)),
            "mean": float(counts.mean()) if len(counts) else 0.0,
            "max": int(counts.max()) if len(counts) else 0,
        }

    return PipelineArtifacts(
        metrics=metrics,
        train_info=train_info,
        candidates=candidate_artifact,
        predictions=test_predictions,
        validation_predictions=validation_predictions,
        feature_columns=feature_cols,
        model=model,
        vocab=vocab,
        scaler=scaler,
        split_stats=split_stats,
    )
