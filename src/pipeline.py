"""End-to-end OTTO cascade pipeline: Recall -> COLD Pre-ranking -> GBDT + HSTU Ranking.

Memory & leak discipline:
1. Train window RetrievalAssets are freed before eval window assets are fitted.
2. When RankFlow distillation is enabled, Week 3 is split into 90% main training and
   10% blind distillation holdout (unseen by pre-ranker, LightGBM, and HSTU). Both
   formal precision rankers score the entire recall pool of those 10% sessions out-of-sample
   with zero teacher retraining.
3. Heavy recall tables are released before Stage 3 (LightGBM + HSTU) and reloaded
   on demand from Parquet cache when cache_stages=true, keeping 60GB RAM comfortable.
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


def _cache_fingerprint(cfg: dict[str, Any]) -> str:
    """Hash stage-affecting config keys so parameter edits never read stale stage caches."""
    pre = cfg.get("pre_rank", {})
    distill = pre.get("distill", {})
    key_cfg = {
        "seed": cfg.get("seed"),
        "data": cfg.get("data"),
        "split": cfg.get("split"),
        "retrieval": cfg.get("retrieval"),
        "features": cfg.get("features"),
        "pre_rank": {
            **{k: v for k, v in pre.items() if k != "distill"},
            "distill_holdout": float(distill.get("holdout_fraction", 0.10)) if distill.get("enabled", False) else 0.0,
        },
    }
    blob = json.dumps(key_cfg, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:10]


def _split_train_and_distill(qs: QuerySet, distill_fraction: float, seed: int) -> tuple[QuerySet, QuerySet | None]:
    """Carve an independent blind holdout from Week 3 queries for full-space RankFlow distillation."""
    if distill_fraction <= 0.0:
        return qs, None
    if distill_fraction >= 0.5:
        raise ValueError("pre_rank.distill.holdout_fraction must be in (0, 0.5)")
    is_distill = session_hash_fraction("session", seed + 313) < distill_fraction
    main_hist = qs.history.filter(~is_distill)
    dist_hist = qs.history.filter(is_distill)
    if main_hist.height == 0 or dist_hist.height == 0:
        LOGGER.warning("Too few Week 3 sessions to carve %.0f%% distill holdout; skipping holdout", distill_fraction * 100)
        return qs, None
    main_qs = QuerySet("train_main", main_hist, qs.labels.filter(~is_distill), qs.protocol)
    dist_qs = QuerySet("train_distill", dist_hist, qs.labels.filter(is_distill), qs.protocol)
    LOGGER.info(
        "Week 3 split: main_train=%d sessions (%.1f%%), blind_distill=%d sessions (%.1f%%)",
        main_qs.n_sessions,
        100.0 * main_qs.n_sessions / max(qs.n_sessions, 1),
        dist_qs.n_sessions,
        100.0 * dist_qs.n_sessions / max(qs.n_sessions, 1),
    )
    return main_qs, dist_qs


def _eval_stage_metrics(
    frame: pl.DataFrame,
    qs: QuerySet,
    score_prefix: str,
    k: int,
    label_prefix: str,
) -> dict[str, float]:
    return evaluate_ranking(frame, qs.labels, {t: f"{score_prefix}_{t}" for t in TASKS}, k=k, prefix=label_prefix)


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
    distill_cfg = pre_cfg.get("distill", {})
    distill_enabled = pre_enabled and bool(distill_cfg.get("enabled", False))
    distill_frac = float(distill_cfg.get("holdout_fraction", 0.10)) if distill_enabled else 0.0
    recent_n = int(cfg.get("features", {}).get("cross_recent_n", 8))

    with timer("build temporal windows"):
        windows = build_windows(events, cfg)

    train_w = windows["train"]
    main_qs, distill_qs = _split_train_and_distill(train_w.query_sets["train"], distill_frac, seed)
    use_distill = distill_enabled and distill_qs is not None

    metrics: dict[str, Any] = {
        "split": {
            "train": {
                "asset_events": train_w.assets.height,
                "asset_sessions": int(train_w.assets["session"].n_unique()),
                "main_train_sessions": main_qs.n_sessions,
                "blind_distill_sessions": distill_qs.n_sessions if distill_qs is not None else 0,
            },
            "eval": {
                "asset_events": windows["eval"].assets.height,
                "asset_sessions": int(windows["eval"].assets["session"].n_unique()),
                "queries": {k: q.n_sessions for k, q in windows["eval"].query_sets.items()},
            },
        }
    }

    # ------------------------------------------------------------------
    # Stage 1 & 2 (train window): recall -> cheap feats -> 2-fold OOF pre-rank -> rich feats
    # Also builds full-recall-pool rich features for the 10% blind distill holdout while
    # train assets are still in memory.
    # ------------------------------------------------------------------
    train_recall = cache.get("train_recall")
    train_rich = cache.get("train_rich")
    distill_recall: pl.DataFrame | None = None
    distill_rich: pl.DataFrame | None = None
    need_distill_build = use_distill and (not cache.exists("distill_recall") or not cache.exists("distill_rich"))

    if train_recall is None or train_rich is None or need_distill_build:
        with timer("train window: fit retrieval & item stats"):
            tr_assets = RetrievalAssets.fit(train_w.assets, cfg, seed=seed + 10)
            tr_stats = ItemStats.fit(train_w.assets, train_w.asset_end_ts)

        if train_recall is None:
            with timer("train window (main): multi-channel recall + cheap features"):
                cands = tr_assets.recall(main_qs.history, cfg)
                train_recall = build_prerank_features(cands, main_qs.history, tr_stats)
                train_recall = attach_labels(train_recall, main_qs.labels)
                cache.put("train_recall", train_recall)

        prerank_cols = feature_columns(train_recall, include_prerank_scores=False)

        if train_rich is None:
            if pre_enabled:
                with timer("train window (main): 2-fold OOF COLD pre-rank selection"):
                    train_pre = oof_prerank_select(train_recall, prerank_cols, pre_cfg, seed=seed)
            else:
                train_pre = train_recall
            with timer("train window (main): build rich ranker features"):
                train_rich = build_ranker_features(train_pre, main_qs.history, tr_assets, tr_stats, recent_n=recent_n)
                cache.put("train_rich", train_rich)
            del train_pre

        if use_distill and distill_qs is not None and need_distill_build:
            with timer("train window (10% blind distill): full-recall-pool cheap + rich features"):
                d_cands = tr_assets.recall(distill_qs.history, cfg)
                distill_recall = build_prerank_features(d_cands, distill_qs.history, tr_stats)
                distill_recall = attach_labels(distill_recall, distill_qs.labels)
                cache.put("distill_recall", distill_recall)
                distill_rich = build_ranker_features(
                    distill_recall, distill_qs.history, tr_assets, tr_stats, recent_n=recent_n
                )
                cache.put("distill_rich", distill_rich)
            if cache.enabled:
                del distill_recall, distill_rich
                distill_recall, distill_rich = None, None

        # Free train window assets before touching eval window.
        del tr_assets, tr_stats
        gc.collect()
    else:
        prerank_cols = feature_columns(train_recall, include_prerank_scores=False)

    # ------------------------------------------------------------------
    # Stage 1 & 2 (eval window): recall -> fit production pre-ranker on main train -> select -> rich feats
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

    # Fit single production pre-ranker strictly on 90% main train (never sees 10% distill or test).
    preranker: COLDPreRanker | None = None
    if pre_enabled:
        with timer("fit production COLD pre-ranker (val early stopping)"):
            preranker = COLDPreRanker(prerank_cols, pre_cfg, seed=seed + 30).fit(
                train_recall,
                val_frame=eval_recall["val"],
                val_labels=eval_w.query_sets["val"].labels,
            )

    # Train recall is no longer needed (distillation uses the blind 10% holdout).
    del train_recall
    gc.collect()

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

    # Free eval assets and recall frames before Stage 3 to keep peak RAM low on 60GB machines.
    del ev_assets, ev_stats, eval_pre
    if cache.enabled or not use_distill:
        eval_recall.clear()
    gc.collect()

    # ------------------------------------------------------------------
    # Stage 3: Precision Ranking (LightGBM LambdaRank + HSTU-CGC + Blend)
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
        with timer("precision ranker B: HSTU-CGC Request-Level Deep Ranker"):
            hstu_ranker = HSTUPrecisionRanker(ranker_cols, rcfg["hstu"], seed=seed + 50).fit(
                train_rich,
                main_qs.history,
                val_frame=eval_rich["val"],
                val_history=eval_w.query_sets["val"].history,
                val_labels=eval_w.query_sets["val"].labels,
            )
            for qname, qs in eval_w.query_sets.items():
                eval_rich[qname] = hstu_ranker.score(eval_rich[qname], qs.history)
                metrics.update(_eval_stage_metrics(eval_rich[qname], qs, "hstu", eval_k, f"{qname}_hstu_"))

    # Release main train_rich before distillation.
    del train_rich
    gc.collect()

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

    # ------------------------------------------------------------------
    # Stage 3b: Full-Recall-Pool Blind RankFlow Post-Distillation (10% holdout)
    # Both formal precision rankers score ALL recall candidates of the unseen 10%
    # sessions out-of-sample with ZERO teacher retraining.
    # ------------------------------------------------------------------
    if use_distill and preranker is not None and distill_qs is not None:
        with timer("RankFlow blind full-space distillation on 10% holdout"):
            if distill_recall is None:
                distill_recall = cache.get("distill_recall")
            if distill_rich is None:
                distill_rich = cache.get("distill_rich")
            assert distill_recall is not None and distill_rich is not None

            teacher_df = distill_rich
            if pass_pre and "prerank_clicks" not in teacher_df.columns:
                teacher_df = preranker.score(teacher_df)
            if lgbm_ranker is not None:
                teacher_df = lgbm_ranker.score(teacher_df)
            if hstu_ranker is not None:
                teacher_df = hstu_ranker.score(teacher_df, distill_qs.history)
            if lgbm_ranker is not None and hstu_ranker is not None:
                teacher_df = apply_blend(
                    teacher_df, blend_weights, "lgbm", "hstu", mode=str(rcfg.get("blend_mode", "zscore"))
                )

            val_recall_df = eval_recall.get("val") if eval_recall else cache.get("eval_recall_val")
            preranker.distill(
                distill_recall,
                teacher_df,
                {t: f"{final_prefix}_{t}" for t in TASKS},
                val_frame=val_recall_df,
                val_labels=eval_w.query_sets["val"].labels,
                alpha=float(distill_cfg.get("alpha", 0.4)),
                teacher_temperature=float(distill_cfg.get("teacher_temperature", 0.5)),
                student_temperature=float(distill_cfg.get("student_temperature", 1.0)),
                epochs=int(distill_cfg.get("epochs", 3)),
            )
            del distill_recall, distill_rich, teacher_df, val_recall_df
            gc.collect()

            for qname, qs in eval_w.query_sets.items():
                rec_df = eval_recall.get(qname) if eval_recall else cache.get(f"eval_recall_{qname}")
                assert rec_df is not None
                scored = preranker.score(rec_df)
                metrics.update(_eval_stage_metrics(scored, qs, "prerank", eval_k, f"{qname}_prerank_distilled_"))
                sel = select_prerank_candidates(scored, pre_topk)
                metrics.update(candidate_coverage(sel, qs.labels, k=eval_k, prefix=f"{qname}_prerank_distilled_"))
                del rec_df, scored, sel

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
