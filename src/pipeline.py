"""End-to-end OTTO cascade pipeline: Recall -> COLD Pre-ranking -> GBDT + HSTU Ranking.

Memory discipline:
The train window's RetrievalAssets are freed before the eval window's assets are fitted,
and eval assets are freed before precision-ranker training starts. Stage parquets are
optionally cached so long runs can resume after any completed stage.
"""
from __future__ import annotations

import gc
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import polars as pl

from src.config import set_seed
from src.data.split import QuerySet, attach_labels, build_windows
from src.evaluation.metrics import candidate_coverage, evaluate_ranking
from src.features.build import (
    ItemStats,
    build_prerank_features,
    build_ranker_features,
    feature_columns,
)
from src.prerank.cold import COLDPreRanker, oof_prerank_select, select_prerank_candidates
from src.ranking.blend import apply_blend, fit_blend_weights
from src.ranking.gbdt import LightGBMPrecisionRanker
from src.ranking.hstu_ranker import HSTUPrecisionRanker
from src.retrieval.merge import RetrievalAssets
from src.utils import LOGGER, TASKS, ParquetCache, save_json, session_hash_fraction, timer


@dataclass
class CascadeResult:
    metrics: dict[str, Any]
    blend_weights: dict[str, float]
    feature_importance: dict[str, list[tuple[str, float]]]
    test_predictions: pl.DataFrame


def _eval_stage_metrics(
    frame: pl.DataFrame,
    qs: QuerySet,
    score_prefix: str,
    k: int,
    label_prefix: str,
) -> dict[str, float]:
    return evaluate_ranking(frame, qs.labels, {t: f"{score_prefix}_{t}" for t in TASKS}, k=k, prefix=label_prefix)


def _cache_fingerprint(cfg: dict[str, Any]) -> str:
    """Hash stage-affecting config keys so parameter edits never read stale stage caches."""
    key_cfg = {
        "seed": cfg.get("seed"),
        "data": cfg.get("data"),
        "split": cfg.get("split"),
        "retrieval": cfg.get("retrieval"),
        "features": cfg.get("features"),
        "pre_rank": {k: v for k, v in cfg.get("pre_rank", {}).items() if k != "distill"},
    }
    blob = json.dumps(key_cfg, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:10]


def _oof_lgbm_teacher(
    train_rich: pl.DataFrame,
    ranker_cols: list[str],
    lgbm_cfg: dict[str, Any],
    seed: int,
) -> pl.DataFrame:
    """Generate out-of-fold LightGBM scores on train_rich so distillation never uses memorised GBDT margins."""
    is_f0 = session_hash_fraction("session", seed + 211) < 0.5
    f0, f1 = train_rich.filter(is_f0), train_rich.filter(~is_f0)
    if f0.height == 0 or f1.height == 0:
        return LightGBMPrecisionRanker(ranker_cols, lgbm_cfg, seed=seed).fit(train_rich).score(train_rich)
    oof_cfg = dict(lgbm_cfg)
    oof_cfg["n_estimators"] = min(int(lgbm_cfg.get("n_estimators", 800)), 400)
    parts = []
    for i, (fit_df, score_df) in enumerate(((f0, f1), (f1, f0))):
        m = LightGBMPrecisionRanker(ranker_cols, oof_cfg, seed=seed + 500 + i).fit(fit_df)
        parts.append(m.score(score_df))
    return pl.concat(parts).sort(["session", "aid"])


def run_cascade(events: pl.DataFrame, cfg: dict[str, Any], output_dir: str | Path) -> CascadeResult:
    seed = int(cfg.get("seed", 2026))
    set_seed(seed)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache = ParquetCache(
        out_dir / "cache" / _cache_fingerprint(cfg),
        enabled=bool(cfg.get("cache_stages", True)),
    )
    eval_k = int(cfg.get("evaluation", {}).get("topk", 20))
    pre_cfg = cfg["pre_rank"]
    pre_enabled = bool(pre_cfg.get("enabled", True))
    pre_topk = pre_cfg.get("topk_per_task", 60)
    recent_n = int(cfg.get("features", {}).get("cross_recent_n", 8))

    with timer("build temporal windows"):
        windows = build_windows(events, cfg)

    metrics: dict[str, Any] = {
        "split": {
            wname: {
                "asset_events": w.assets.height,
                "asset_sessions": int(w.assets["session"].n_unique()),
                "queries": {k: q.n_sessions for k, q in w.query_sets.items()},
            }
            for wname, w in windows.items()
        }
    }

    # ------------------------------------------------------------------
    # Stage 1 & 2 (train window): recall -> cheap feats -> 2-fold OOF pre-rank -> rich feats
    # ------------------------------------------------------------------
    train_w = windows["train"]
    train_qs = train_w.query_sets["train"]

    train_recall = cache.get("train_recall")
    train_rich = cache.get("train_rich")
    if train_recall is None or train_rich is None:
        with timer("train window: fit retrieval & item stats"):
            tr_assets = RetrievalAssets.fit(train_w.assets, cfg, seed=seed + 10)
            tr_stats = ItemStats.fit(train_w.assets, train_w.asset_end_ts)

        if train_recall is None:
            with timer("train window: multi-channel recall + cheap features"):
                cands = tr_assets.recall(train_qs.history, cfg)
                train_recall = build_prerank_features(cands, train_qs.history, tr_stats)
                train_recall = attach_labels(train_recall, train_qs.labels)
                cache.put("train_recall", train_recall)

        prerank_cols = feature_columns(train_recall, include_prerank_scores=False)

        if train_rich is None:
            if pre_enabled:
                with timer("train window: 2-fold OOF COLD pre-rank selection"):
                    train_pre = oof_prerank_select(train_recall, prerank_cols, pre_cfg, seed=seed)
            else:
                train_pre = train_recall
            with timer("train window: build rich ranker features"):
                train_rich = build_ranker_features(train_pre, train_qs.history, tr_assets, tr_stats, recent_n=recent_n)
                cache.put("train_rich", train_rich)
            del train_pre

        # Free train window assets before touching eval window.
        del tr_assets, tr_stats
        gc.collect()
    else:
        prerank_cols = feature_columns(train_recall, include_prerank_scores=False)

    # ------------------------------------------------------------------
    # Stage 1 & 2 (eval window): recall -> fit final pre-ranker on train (val ES) -> select -> rich feats
    # ------------------------------------------------------------------
    eval_w = windows["eval"]
    eval_recall: dict[str, pl.DataFrame] = {}
    eval_rich: dict[str, pl.DataFrame] = {}
    missing_eval_recall = [k for k in eval_w.query_sets if not cache.exists(f"eval_recall_{k}")]
    missing_eval_rich = [k for k in eval_w.query_sets if not cache.exists(f"eval_rich_{k}")]

    ev_assets: RetrievalAssets | None = None
    ev_stats: ItemStats | None = None
    if missing_eval_recall or missing_eval_rich:
        with timer("eval window: fit retrieval & item stats"):
            ev_assets = RetrievalAssets.fit(eval_w.assets, cfg, seed=seed + 20)
            ev_stats = ItemStats.fit(eval_w.assets, eval_w.asset_end_ts)

    for qname, qs in eval_w.query_sets.items():
        cached = cache.get(f"eval_recall_{qname}")
        if cached is None:
            assert ev_assets is not None and ev_stats is not None
            with timer(f"eval[{qname}]: multi-channel recall + cheap features"):
                cands = ev_assets.recall(qs.history, cfg)
                cached = build_prerank_features(cands, qs.history, ev_stats)
                cached = attach_labels(cached, qs.labels)
                cache.put(f"eval_recall_{qname}", cached)
        eval_recall[qname] = cached
        metrics.update(candidate_coverage(cached, qs.labels, k=eval_k, prefix=f"{qname}_recall_"))
        metrics[f"{qname}_recall_mean_candidates"] = float(cached.height / max(qs.n_sessions, 1))

    # Fit single production pre-ranker on full train_recall with val early stopping.
    preranker: COLDPreRanker | None = None
    if pre_enabled:
        with timer("fit COLD pre-ranker (val early stopping)"):
            preranker = COLDPreRanker(prerank_cols, pre_cfg, seed=seed + 30).fit(
                train_recall,
                val_frame=eval_recall["val"],
                val_labels=eval_w.query_sets["val"].labels,
            )

    eval_pre: dict[str, pl.DataFrame] = {}
    for qname, qs in eval_w.query_sets.items():
        if pre_enabled and preranker is not None:
            scored = preranker.score(eval_recall[qname])
            metrics.update(_eval_stage_metrics(scored, qs, "prerank", eval_k, f"{qname}_prerank_"))
            selected = select_prerank_candidates(scored, pre_topk)
        else:
            selected = eval_recall[qname]
        eval_pre[qname] = selected
        metrics.update(candidate_coverage(selected, qs.labels, k=eval_k, prefix=f"{qname}_prerank_"))
        metrics[f"{qname}_prerank_mean_candidates"] = float(selected.height / max(qs.n_sessions, 1))

    for qname, qs in eval_w.query_sets.items():
        cached = cache.get(f"eval_rich_{qname}")
        if cached is None:
            assert ev_assets is not None and ev_stats is not None
            with timer(f"eval[{qname}]: build rich ranker features"):
                cached = build_ranker_features(eval_pre[qname], qs.history, ev_assets, ev_stats, recent_n=recent_n)
                cache.put(f"eval_rich_{qname}", cached)
        eval_rich[qname] = cached

    del ev_assets, ev_stats, eval_pre
    distill_cfg = pre_cfg.get("distill", {})
    if not (pre_enabled and distill_cfg.get("enabled", False)):
        del train_recall
    gc.collect()

    # ------------------------------------------------------------------
    # Stage 3: Precision Ranking (LightGBM LambdaRank + HSTU Request Ranker + Blend)
    # ------------------------------------------------------------------
    pass_pre = bool(pre_cfg.get("pass_scores_to_ranker", False))
    ranker_cols = feature_columns(train_rich, include_prerank_scores=pass_pre)
    metrics["num_prerank_features"] = len(prerank_cols)
    metrics["num_ranker_features"] = len(ranker_cols)
    LOGGER.info("features: prerank=%d, ranker=%d (include_prerank_scores=%s)", len(prerank_cols), len(ranker_cols), pass_pre)

    rcfg = cfg["ranking"]
    lgbm_enabled = bool(rcfg.get("lgbm", {}).get("enabled", True))
    hstu_enabled = bool(rcfg.get("hstu", {}).get("enabled", True))
    if not (lgbm_enabled or hstu_enabled):
        raise ValueError("At least one precision ranker (lgbm or hstu) must be enabled")

    feature_importance: dict[str, list[tuple[str, float]]] = {}
    lgbm_ranker: LightGBMPrecisionRanker | None = None
    if lgbm_enabled:
        with timer("precision ranker A: LightGBM LambdaRank"):
            lgbm_ranker = LightGBMPrecisionRanker(ranker_cols, rcfg["lgbm"], seed=seed + 40).fit(
                train_rich, val_frame=eval_rich["val"]
            )
            feature_importance = lgbm_ranker.feature_importance
            for qname, qs in eval_w.query_sets.items():
                eval_rich[qname] = lgbm_ranker.score(eval_rich[qname])
                metrics.update(_eval_stage_metrics(eval_rich[qname], qs, "lgbm", eval_k, f"{qname}_lgbm_"))

    hstu_ranker: HSTUPrecisionRanker | None = None
    if hstu_enabled:
        with timer("precision ranker B: HSTU Request-Level Deep Ranker"):
            hstu_ranker = HSTUPrecisionRanker(ranker_cols, rcfg["hstu"], seed=seed + 50).fit(
                train_rich,
                train_qs.history,
                val_frame=eval_rich["val"],
                val_history=eval_w.query_sets["val"].history,
                val_labels=eval_w.query_sets["val"].labels,
            )
            for qname, qs in eval_w.query_sets.items():
                eval_rich[qname] = hstu_ranker.score(eval_rich[qname], qs.history)
                metrics.update(_eval_stage_metrics(eval_rich[qname], qs, "hstu", eval_k, f"{qname}_hstu_"))

    blend_weights: dict[str, float] = {}
    final_prefix = "lgbm" if lgbm_enabled else "hstu"
    if lgbm_enabled and hstu_enabled:
        blend_mode = str(rcfg.get("blend_mode", "zscore"))
        with timer("fit per-task blend weights on val"):
            blend_weights = fit_blend_weights(
                eval_rich["val"],
                eval_w.query_sets["val"].labels,
                col_a_prefix="lgbm",
                col_b_prefix="hstu",
                mode=blend_mode,
                k=eval_k,
            )
            for qname, qs in eval_w.query_sets.items():
                eval_rich[qname] = apply_blend(eval_rich[qname], blend_weights, "lgbm", "hstu", mode=blend_mode)
                metrics.update(_eval_stage_metrics(eval_rich[qname], qs, "blend", eval_k, f"{qname}_blend_"))
        final_prefix = "blend"

    # Compute explicit cascade lift: precision ranker vs pre-ranker at top-20.
    for qname in eval_w.query_sets:
        final_key = f"{qname}_{final_prefix}_weighted_recall@{eval_k}"
        pre_key = f"{qname}_prerank_weighted_recall@{eval_k}"
        metrics[f"{qname}_final_weighted_recall@{eval_k}"] = metrics[final_key]
        if pre_key in metrics:
            metrics[f"{qname}_final_minus_prerank_weighted_recall@{eval_k}"] = metrics[final_key] - metrics[pre_key]

    # Optional RankFlow-style pre-ranker post-distillation from precision ranker.
    if pre_enabled and preranker is not None and distill_cfg.get("enabled", False):
        with timer("RankFlow pre-ranker distillation from precision ranker"):
            # Use 2-fold OOF LightGBM teacher scores to avoid distilling memorised in-sample GBDT margins.
            teacher_train = train_rich
            if lgbm_ranker is not None:
                teacher_train = _oof_lgbm_teacher(teacher_train, ranker_cols, rcfg["lgbm"], seed=seed + 60)
            if hstu_ranker is not None:
                teacher_train = hstu_ranker.score(teacher_train, train_qs.history)
            if lgbm_ranker is not None and hstu_ranker is not None:
                teacher_train = apply_blend(
                    teacher_train, blend_weights, "lgbm", "hstu", mode=str(rcfg.get("blend_mode", "zscore"))
                )
            preranker.distill(
                train_recall,
                teacher_train,
                {t: f"{final_prefix}_{t}" for t in TASKS},
                val_frame=eval_recall["val"],
                val_labels=eval_w.query_sets["val"].labels,
                alpha=float(distill_cfg.get("alpha", 0.5)),
                teacher_temperature=float(distill_cfg.get("teacher_temperature", 0.5)),
                student_temperature=float(distill_cfg.get("student_temperature", 1.0)),
                epochs=int(distill_cfg.get("epochs", 3)),
            )
            for qname, qs in eval_w.query_sets.items():
                scored = preranker.score(eval_recall[qname])
                metrics.update(_eval_stage_metrics(scored, qs, "prerank", eval_k, f"{qname}_prerank_distilled_"))
                sel = select_prerank_candidates(scored, pre_topk)
                metrics.update(candidate_coverage(sel, qs.labels, k=eval_k, prefix=f"{qname}_prerank_distilled_"))

    # Export clean test predictions and reports.
    pred_cols = ["session", "aid"] + [
        c
        for c in eval_rich["test"].columns
        if c.startswith(("y_", "prerank_", "lgbm_", "hstu_", "blend_"))
    ]
    test_preds = eval_rich["test"].select(pred_cols)
    test_preds.write_parquet(out_dir / "test_predictions.parquet")
    save_json(metrics, out_dir / "metrics.json")
    save_json({"blend_weights": blend_weights, "feature_importance": feature_importance}, out_dir / "model_info.json")
    _log_funnel_summary(metrics, eval_w.query_sets.keys(), final_prefix, eval_k)

    return CascadeResult(
        metrics=metrics,
        blend_weights=blend_weights,
        feature_importance=feature_importance,
        test_predictions=test_preds,
    )


def _log_funnel_summary(metrics: dict[str, Any], qnames: Any, final_prefix: str, k: int) -> None:
    LOGGER.info("==================== CASCADE FUNNEL SUMMARY ====================")
    for q in qnames:
        rc = metrics.get(f"{q}_recall_weighted_coverage@{k}", 0.0)
        rn = metrics.get(f"{q}_recall_mean_candidates", 0.0)
        pc = metrics.get(f"{q}_prerank_weighted_coverage@{k}", 0.0)
        pr = metrics.get(f"{q}_prerank_weighted_recall@{k}", 0.0)
        pn = metrics.get(f"{q}_prerank_mean_candidates", 0.0)
        lg = metrics.get(f"{q}_lgbm_weighted_recall@{k}")
        hs = metrics.get(f"{q}_hstu_weighted_recall@{k}")
        fn = metrics.get(f"{q}_{final_prefix}_weighted_recall@{k}", 0.0)
        parts = [
            f"[{q}] recall_cov@{k}={rc:.4f} ({rn:.0f} cands)",
            f"prerank_cov@{k}={pc:.4f} ({pn:.0f} cands)",
            f"prerank@{k}={pr:.4f}",
        ]
        if lg is not None:
            parts.append(f"lgbm@{k}={lg:.4f}")
        if hs is not None:
            parts.append(f"hstu@{k}={hs:.4f}")
        parts.append(f"FINAL({final_prefix})@{k}={fn:.4f}")
        LOGGER.info(" | ".join(parts))
    LOGGER.info("================================================================")
