"""End-to-end OTTO cascade pipeline: Recall -> COLD/RRF/None Pre-ranking -> GBDT + HSTU Ranking.

Memory, cache & leak discipline:
1. Full canonical event SHA-256 + effective config + candidate-key fingerprints prevent
   stale cache hits on middle-row edits, ``--max-sessions`` changes, or score-only updates.
2. Exact persisted ``RetrievalAssets`` & ``ItemStats`` allow releasing multi-GB tables before
   Stage 3 and reloading bit-identical assets for Stage 3b blind teacher scoring and
   complete-session chunked end-to-end post-distillation evaluation.
3. Fair distillation ablation decouples ``holdout_fraction`` from ``distill.mode``
   (``none`` / ``sup_only`` / ``kd``) and defaults to ``teacher_pool: prerank`` so teacher
   precision rankers never suffer 300-vs-80 candidate distribution shift.
"""
from __future__ import annotations

import gc
import hashlib
import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import polars as pl

from src.config import set_seed
from src.data.split import QuerySet, attach_labels, build_windows
from src.evaluation.metrics import (
    candidate_coverage,
    evaluate_ranking,
    finalize_ranking_metrics,
    ranking_hits_per_task,
)
from src.features.build import (
    ItemStats,
    build_prerank_features,
    build_ranker_features,
    feature_columns,
)
from src.prerank.cold import (
    COLDPreRanker,
    _resolve_budget,
    oof_prerank_select,
    select_prerank_candidates,
    select_rrf_candidates,
)
from src.ranking.blend import apply_blend, fit_blend_weights
from src.ranking.gbdt import LightGBMPrecisionRanker
from src.ranking.hstu_ranker import HSTUPrecisionRanker
from src.retrieval.covisit import _session_chunks
from src.retrieval.merge import RetrievalAssets, diagnose_recall_channels
from src.utils import (
    LOGGER,
    TASKS,
    ParquetCache,
    candidate_keys_fingerprint,
    frame_content_hash,
    save_json,
    session_hash_fraction,
    timer,
)

CACHE_SCHEMA_VERSION = "v2.2"
PRERANK_SCORE_COLS = tuple(f"prerank_{t}" for t in TASKS)


@dataclass
class CascadeResult:
    metrics: dict[str, Any]
    blend_weights: dict[str, float]
    feature_importance: dict[str, list[tuple[str, float]]]
    test_predictions: pl.DataFrame


def _resolve_prerank_mode(pre_cfg: dict[str, Any]) -> str:
    if "mode" in pre_cfg and pre_cfg["mode"] is not None:
        mode = str(pre_cfg["mode"]).lower()
        if mode not in ("cold", "rrf", "none"):
            raise ValueError(f"Unknown pre_rank.mode: {mode} (expected cold | rrf | none)")
        return mode
    return "cold" if bool(pre_cfg.get("enabled", True)) else "none"


def _resolve_distill_cfg(pre_cfg: dict[str, Any], pre_mode: str) -> dict[str, Any]:
    raw = dict(pre_cfg.get("distill", {}))
    if pre_mode != "cold":
        return {
            "mode": "none",
            "holdout_fraction": 0.0,
            "teacher_pool": "prerank",
            "eval_end_to_end": False,
            "eval_chunk_sessions": int(raw.get("eval_chunk_sessions", 25_000)),
            "alpha": float(raw.get("alpha", 0.4)),
            "teacher_temperature": float(raw.get("teacher_temperature", 0.5)),
            "student_temperature": float(raw.get("student_temperature", 1.0)),
            "epochs": int(raw.get("epochs", 3)),
        }

    if "mode" in raw and raw["mode"] is not None:
        mode = str(raw["mode"]).lower()
        if mode not in ("none", "sup_only", "kd"):
            raise ValueError(f"Unknown pre_rank.distill.mode: {mode} (expected none | sup_only | kd)")
    elif "enabled" in raw:
        enabled = bool(raw["enabled"])
        mode = "kd" if enabled else "none"
        LOGGER.warning("pre_rank.distill.enabled is deprecated; mapped enabled=%s -> mode='%s'", enabled, mode)
    else:
        mode = "none"

    if "holdout_fraction" in raw and raw["holdout_fraction"] is not None:
        holdout_frac = float(raw["holdout_fraction"])
    else:
        holdout_frac = 0.10 if mode != "none" else 0.0

    if mode != "none" and holdout_frac <= 0.0:
        raise ValueError("pre_rank.distill.holdout_fraction must be > 0 when distill.mode != 'none'")

    teacher_pool = str(raw.get("teacher_pool", "prerank")).lower()
    if teacher_pool not in ("prerank", "full"):
        raise ValueError(f"Unknown pre_rank.distill.teacher_pool: {teacher_pool} (expected prerank | full)")

    return {
        "mode": mode,
        "holdout_fraction": holdout_frac,
        "teacher_pool": teacher_pool,
        "eval_end_to_end": bool(raw.get("eval_end_to_end", mode != "none")),
        "eval_chunk_sessions": int(raw.get("eval_chunk_sessions", 25_000)),
        "alpha": float(raw.get("alpha", 0.4)),
        "teacher_temperature": float(raw.get("teacher_temperature", 0.5)),
        "student_temperature": float(raw.get("student_temperature", 1.0)),
        "epochs": int(raw.get("epochs", 3)),
    }


def _cache_fingerprint(cfg: dict[str, Any], events_hash: str, pre_mode: str, holdout_frac: float, eval_k: int) -> str:
    """Hash canonical events + stage-affecting config so edits never hit stale caches."""
    pre = cfg.get("pre_rank", {})
    key_cfg = {
        "schema_version": CACHE_SCHEMA_VERSION,
        "events_hash": events_hash,
        "seed": cfg.get("seed"),
        "data": cfg.get("data"),
        "split": cfg.get("split"),
        "retrieval": cfg.get("retrieval"),
        "features": cfg.get("features"),
        "eval_topk": eval_k,
        "pre_rank": {
            **{k: v for k, v in pre.items() if k != "distill"},
            "resolved_mode": pre_mode,
            "distill_holdout": holdout_frac,
        },
    }
    blob = json.dumps(key_cfg, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:12]


def _split_train_and_distill(qs: QuerySet, distill_fraction: float, seed: int) -> tuple[QuerySet, QuerySet | None]:
    """Carve an independent blind holdout from Week 3 queries for distillation/fair ablation."""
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


def _strip_prerank_scores(frame: pl.DataFrame) -> pl.DataFrame:
    drop_cols = [c for c in PRERANK_SCORE_COLS if c in frame.columns]
    return frame.drop(drop_cols) if drop_cols else frame


def _reattach_prerank_scores(cached_rich: pl.DataFrame, pre_df: pl.DataFrame) -> pl.DataFrame:
    score_cols = [c for c in PRERANK_SCORE_COLS if c in pre_df.columns]
    base = _strip_prerank_scores(cached_rich)
    if not score_cols:
        return base
    scores = pre_df.select("session", "aid", *score_cols)
    if scores.height != base.height:
        raise RuntimeError(f"eval_rich cache row mismatch: cached={base.height}, pre={scores.height}")
    out = base.join(scores, on=["session", "aid"], how="left", maintain_order="left")
    if out.height != base.height or any(out[c].is_null().any() for c in score_cols):
        raise RuntimeError("Failed 1:1 re-attachment of fresh prerank_* scores onto cached eval_rich")
    return out


def _evaluate_end_to_end_chunked(
    recall_df: pl.DataFrame,
    qs: QuerySet,
    preranker: COLDPreRanker,
    pre_cfg: dict[str, Any],
    ev_assets: RetrievalAssets,
    ev_stats: ItemStats,
    lgbm_ranker: LightGBMPrecisionRanker | None,
    hstu_ranker: HSTUPrecisionRanker | None,
    blend_weights: dict[str, float],
    blend_mode: str,
    final_prefix: str,
    recent_n: int,
    eval_k: int,
    chunk_sessions: int,
    collect_preds: bool = False,
) -> tuple[dict[str, float], pl.DataFrame | None]:
    """Re-select candidates with updated pre-ranker and score frozen rankers in complete-session chunks."""
    topk = pre_cfg.get("topk_per_task", 60)
    budget, exact_budget, rrf_k, _ = _resolve_budget(pre_cfg)

    prefixes: list[str] = []
    if lgbm_ranker is not None:
        prefixes.append("lgbm")
    if hstu_ranker is not None:
        prefixes.append("hstu")
    if lgbm_ranker is not None and hstu_ranker is not None:
        prefixes.append("blend")

    hit_acc: dict[str, dict[str, int]] = {p: {t: 0 for t in TASKS} for p in prefixes}
    pred_parts: list[pl.DataFrame] = []
    total_selected = 0

    for rec_chunk in _session_chunks(recall_df, chunk_sessions):
        chunk_sids = rec_chunk.select("session").unique()
        hist_chunk = qs.history.join(chunk_sids, on="session", how="semi", maintain_order="left")
        lab_chunk = qs.labels.join(chunk_sids, on="session", how="semi", maintain_order="left")

        scored = preranker.score(rec_chunk)
        pre_chunk = select_prerank_candidates(
            scored, topk, budget=budget, exact_budget=exact_budget, rrf_k=rrf_k, log_stats=False
        )
        total_selected += pre_chunk.height
        rich_chunk = build_ranker_features(pre_chunk, hist_chunk, ev_assets, ev_stats, recent_n=recent_n)

        if lgbm_ranker is not None:
            rich_chunk = lgbm_ranker.score(rich_chunk)
        if hstu_ranker is not None:
            rich_chunk = hstu_ranker.score(rich_chunk, hist_chunk)
        if lgbm_ranker is not None and hstu_ranker is not None:
            rich_chunk = apply_blend(rich_chunk, blend_weights, "lgbm", "hstu", mode=blend_mode)

        for p in prefixes:
            ch_hits = ranking_hits_per_task(rich_chunk, lab_chunk, {t: f"{p}_{t}" for t in TASKS}, k=eval_k)
            for t in TASKS:
                hit_acc[p][t] += ch_hits[t]

        if collect_preds:
            pcols = ["session", "aid"] + [
                c for c in rich_chunk.columns if c.startswith(("y_", "prerank_", "lgbm_", "hstu_", "blend_"))
            ]
            pred_parts.append(rich_chunk.select(pcols))

        del rec_chunk, hist_chunk, lab_chunk, scored, pre_chunk, rich_chunk

    out_metrics: dict[str, float] = {}
    for p in prefixes:
        out_metrics.update(finalize_ranking_metrics(hit_acc[p], qs.labels, k=eval_k, prefix=f"{qs.name}_distilled_{p}_"))
    final_key = f"{qs.name}_distilled_{final_prefix}_weighted_recall@{eval_k}"
    out_metrics[f"{qs.name}_distilled_final_weighted_recall@{eval_k}"] = out_metrics[final_key]
    out_metrics[f"{qs.name}_distilled_prerank_e2e_mean_candidates"] = float(total_selected / max(qs.n_sessions, 1))

    preds_df = pl.concat(pred_parts).sort(["session", "aid"]) if collect_preds and pred_parts else None
    return out_metrics, preds_df


def run_cascade(events: pl.DataFrame, cfg: dict[str, Any], output_dir: str | Path) -> CascadeResult:
    seed = int(cfg.get("seed", 2026))
    set_seed(seed)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    profile: dict[str, dict[str, float]] = {}

    eval_k = int(cfg.get("evaluation", {}).get("topk", 20))
    pre_cfg = {**cfg["pre_rank"], "eval_topk": eval_k}
    pre_mode = _resolve_prerank_mode(pre_cfg)
    pre_topk = pre_cfg.get("topk_per_task", 60)
    pre_budget, pre_exact_budget, pre_rrf_k, _ = _resolve_budget(pre_cfg)
    distill_cfg = _resolve_distill_cfg(pre_cfg, pre_mode)
    distill_mode = str(distill_cfg["mode"])
    distill_frac = float(distill_cfg["holdout_fraction"])
    teacher_pool = str(distill_cfg["teacher_pool"])
    eval_e2e = bool(distill_cfg["eval_end_to_end"]) and distill_mode != "none"
    recent_n = int(cfg.get("features", {}).get("cross_recent_n", 8))

    with timer("fingerprint canonical events", profile):
        events_hash = frame_content_hash(events, cols=["session", "aid", "ts", "type"])
    fp = _cache_fingerprint(cfg, events_hash, pre_mode, distill_frac, eval_k)
    cache_enabled = bool(cfg.get("cache_stages", True))
    cache = ParquetCache(out_dir / "cache" / fp, enabled=cache_enabled)

    # Dedicated handoff store for persisted assets (cleaned up at end if cache_stages=false).
    tmp_asset_dir = out_dir / "_tmp_stage_assets" / fp
    asset_store = cache if cache_enabled else ParquetCache(tmp_asset_dir, enabled=True)

    try:
        with timer("build temporal windows", profile):
            windows = build_windows(events, cfg)

        train_w = windows["train"]
        main_qs, distill_qs = _split_train_and_distill(train_w.query_sets["train"], distill_frac, seed)
        active_distill = distill_mode != "none" and distill_qs is not None
        need_tr_persist = active_distill and distill_mode == "kd" and teacher_pool == "prerank"

        metrics: dict[str, Any] = {
            "cache_fingerprint": fp,
            "events_hash": events_hash,
            "pre_rank_mode": pre_mode,
            "distill_mode": distill_mode,
            "distill_teacher_pool": teacher_pool if active_distill else "none",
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
            },
        }

        # ------------------------------------------------------------------
        # Stage 1 & 2 (train window): recall -> cheap feats -> pre-rank -> rich feats
        # ------------------------------------------------------------------
        train_recall = cache.get("train_recall")
        train_rich = cache.get("train_rich")
        distill_recall: pl.DataFrame | None = None
        distill_rich: pl.DataFrame | None = None

        need_distill_recall = distill_qs is not None and not cache.exists("distill_recall")
        need_distill_full_rich = (
            active_distill
            and distill_mode == "kd"
            and teacher_pool == "full"
            and not cache.exists("distill_rich_full")
        )
        need_tr_assets_persist = need_tr_persist and (
            not asset_store.exists_dir("tr_assets") or not asset_store.exists("tr_stats")
        )

        if (
            train_recall is None
            or train_rich is None
            or need_distill_recall
            or need_distill_full_rich
            or need_tr_assets_persist
        ):
            if asset_store.exists_dir("tr_assets") and asset_store.exists("tr_stats"):
                with timer("train window: reload persisted retrieval assets", profile):
                    tr_assets = RetrievalAssets.load(asset_store.dir_path("tr_assets"))
                    tr_stats = ItemStats.load(asset_store.path("tr_stats"))
            else:
                with timer("train window: fit retrieval & item stats", profile):
                    tr_assets = RetrievalAssets.fit(train_w.assets, cfg, seed=seed + 10)
                    tr_stats = ItemStats.fit(train_w.assets, train_w.asset_end_ts)
                if cache_enabled or need_tr_persist:
                    tr_assets.save(asset_store.dir_path("tr_assets"))
                    tr_stats.save(asset_store.path("tr_stats"))

            if train_recall is None:
                with timer("train window (main): multi-channel recall + cheap features", profile):
                    cands = tr_assets.recall(main_qs.history, cfg)
                    train_recall = build_prerank_features(cands, main_qs.history, tr_stats)
                    train_recall = attach_labels(train_recall, main_qs.labels)
                    cache.put("train_recall", train_recall)

            prerank_cols = feature_columns(train_recall, include_prerank_scores=False)

            if train_rich is None:
                if pre_mode == "cold":
                    with timer("train window (main): 2-fold OOF COLD pre-rank selection", profile):
                        train_pre = oof_prerank_select(
                            train_recall, main_qs.labels, prerank_cols, pre_cfg, seed=seed
                        )
                elif pre_mode == "rrf":
                    with timer("train window (main): RRF fixed-budget pre-rank baseline", profile):
                        train_pre = select_rrf_candidates(train_recall, budget=pre_budget or 90)
                else:
                    train_pre = train_recall
                with timer("train window (main): build rich ranker features", profile):
                    train_rich = build_ranker_features(
                        train_pre, main_qs.history, tr_assets, tr_stats, recent_n=recent_n
                    )
                    cache.put("train_rich", train_rich)
                del train_pre

            if distill_qs is not None and (need_distill_recall or need_distill_full_rich):
                if cache.exists("distill_recall"):
                    distill_recall = cache.get("distill_recall")
                else:
                    with timer("train window (blind holdout): recall + cheap features", profile):
                        d_cands = tr_assets.recall(distill_qs.history, cfg)
                        distill_recall = build_prerank_features(d_cands, distill_qs.history, tr_stats)
                        distill_recall = attach_labels(distill_recall, distill_qs.labels)
                        cache.put("distill_recall", distill_recall)
                assert distill_recall is not None
                if need_distill_full_rich:
                    with timer("train window (blind holdout): full-pool teacher rich features", profile):
                        distill_rich = build_ranker_features(
                            distill_recall, distill_qs.history, tr_assets, tr_stats, recent_n=recent_n
                        )
                        cache.put("distill_rich_full", distill_rich)
                if cache_enabled:
                    del distill_recall, distill_rich
                    distill_recall, distill_rich = None, None

            # Free train window assets before touching eval window.
            del tr_assets, tr_stats
            gc.collect()
        else:
            prerank_cols = feature_columns(train_recall, include_prerank_scores=False)

        # ------------------------------------------------------------------
        # Stage 1 & 2 (eval window): recall -> production pre-ranker -> select -> rich feats
        # ------------------------------------------------------------------
        eval_w = windows["eval"]
        eval_recall: dict[str, pl.DataFrame] = {}
        eval_rich: dict[str, pl.DataFrame] = {}
        missing_eval_recall = [k for k in eval_w.query_sets if not cache.exists(f"eval_recall_{k}")]
        need_ev_persist = cache_enabled or eval_e2e

        ev_assets: RetrievalAssets | None = None
        ev_stats: ItemStats | None = None

        def _ensure_ev_assets() -> tuple[RetrievalAssets, ItemStats]:
            nonlocal ev_assets, ev_stats
            if ev_assets is not None and ev_stats is not None:
                return ev_assets, ev_stats
            if asset_store.exists_dir("ev_assets") and asset_store.exists("ev_stats"):
                with timer("eval window: reload persisted retrieval assets", profile):
                    ev_assets = RetrievalAssets.load(asset_store.dir_path("ev_assets"))
                    ev_stats = ItemStats.load(asset_store.path("ev_stats"))
            else:
                with timer("eval window: fit retrieval & item stats", profile):
                    ev_assets = RetrievalAssets.fit(eval_w.assets, cfg, seed=seed + 20)
                    ev_stats = ItemStats.fit(eval_w.assets, eval_w.asset_end_ts)
                if need_ev_persist:
                    ev_assets.save(asset_store.dir_path("ev_assets"))
                    ev_stats.save(asset_store.path("ev_stats"))
            return ev_assets, ev_stats

        if missing_eval_recall or (need_ev_persist and not asset_store.exists_dir("ev_assets")):
            _ensure_ev_assets()

        max_recall_cands = int(cfg["retrieval"].get("max_candidates", 300))
        for qname, qs in eval_w.query_sets.items():
            cached = cache.get(f"eval_recall_{qname}")
            if cached is None:
                ea, es = _ensure_ev_assets()
                with timer(f"eval[{qname}]: multi-channel recall + cheap features", profile):
                    cands = ea.recall(qs.history, cfg)
                    cached = build_prerank_features(cands, qs.history, es)
                    cached = attach_labels(cached, qs.labels)
                    cache.put(f"eval_recall_{qname}", cached)
            eval_recall[qname] = cached
            metrics.update(candidate_coverage(cached, qs.labels, k=eval_k, prefix=f"{qname}_recall_"))
            metrics[f"{qname}_recall_mean_candidates"] = float(cached.height / max(qs.n_sessions, 1))
            if qname in ("val", "test"):
                metrics[f"{qname}_recall_diagnostics"] = diagnose_recall_channels(
                    cached, qs.labels, k=eval_k, max_candidates=max_recall_cands
                )

        # Fit single production pre-ranker strictly on main train (never sees blind holdout or test).
        preranker: COLDPreRanker | None = None
        if pre_mode == "cold":
            with timer("fit production COLD pre-ranker (true-GT union coverage early stop)", profile):
                preranker = COLDPreRanker(prerank_cols, pre_cfg, seed=seed + 30).fit(
                    train_recall,
                    val_frame=eval_recall["val"],
                    val_labels=eval_w.query_sets["val"].labels,
                )

        del train_recall
        gc.collect()

        # Build controlled-pool teacher rich features using the EXACT original train assets
        # right after production pre-ranker finishes (zero 300-vs-80 candidate shift).
        if active_distill and distill_mode == "kd" and teacher_pool == "prerank" and preranker is not None and distill_qs is not None:
            d_rec = distill_recall if distill_recall is not None else cache.get("distill_recall")
            assert d_rec is not None
            d_scored = preranker.score(d_rec)
            d_pre = select_prerank_candidates(
                d_scored, pre_topk, budget=pre_budget, exact_budget=pre_exact_budget, rrf_k=pre_rrf_k, log_stats=False
            )
            d_sig = candidate_keys_fingerprint(d_pre)
            d_cache_key = f"distill_rich_prerank_{d_sig}"
            cached_d_rich = cache.get(d_cache_key)
            if cached_d_rich is not None:
                distill_rich = _reattach_prerank_scores(cached_d_rich, d_pre)
            else:
                with timer("train window (blind holdout): controlled-pool teacher rich features", profile):
                    tr_a = RetrievalAssets.load(asset_store.dir_path("tr_assets"))
                    tr_s = ItemStats.load(asset_store.path("tr_stats"))
                    distill_rich = build_ranker_features(
                        d_pre, distill_qs.history, tr_a, tr_s, recent_n=recent_n
                    )
                    cache.put(d_cache_key, _strip_prerank_scores(distill_rich))
                    del tr_a, tr_s
            metrics["distill_teacher_pool_mean_candidates"] = float(d_pre.height / max(distill_qs.n_sessions, 1))
            del d_scored, d_pre
            if cache_enabled:
                distill_rich_cache_key: str | None = d_cache_key
                del distill_rich
                distill_rich = None
            else:
                distill_rich_cache_key = None
            if cache_enabled:
                del d_rec
            gc.collect()
        else:
            distill_rich_cache_key = "distill_rich_full" if (active_distill and distill_mode == "kd") else None

        eval_pre: dict[str, pl.DataFrame] = {}
        for qname, qs in eval_w.query_sets.items():
            if pre_mode == "cold" and preranker is not None:
                scored = preranker.score(eval_recall[qname])
                metrics.update(_eval_stage_metrics(scored, qs, "prerank", eval_k, f"{qname}_prerank_"))
                selected = select_prerank_candidates(
                    scored, pre_topk, budget=pre_budget, exact_budget=pre_exact_budget, rrf_k=pre_rrf_k
                )
            elif pre_mode == "rrf":
                selected = select_rrf_candidates(eval_recall[qname], budget=pre_budget or 90)
                metrics.update(
                    evaluate_ranking(
                        eval_recall[qname], qs.labels, {t: "recall_rrf" for t in TASKS}, k=eval_k, prefix=f"{qname}_prerank_"
                    )
                )
            else:
                selected = eval_recall[qname]
            eval_pre[qname] = selected
            metrics.update(candidate_coverage(selected, qs.labels, k=eval_k, prefix=f"{qname}_prerank_"))
            metrics[f"{qname}_prerank_mean_candidates"] = float(selected.height / max(qs.n_sessions, 1))

        # Lookup eval_rich AFTER candidate signatures are known; strip/reattach prerank_* scores cleanly.
        for qname, qs in eval_w.query_sets.items():
            cand_sig = candidate_keys_fingerprint(eval_pre[qname])
            cache_key = f"eval_rich_{qname}_{cand_sig}"
            cached = cache.get(cache_key)
            if cached is not None:
                eval_rich[qname] = _reattach_prerank_scores(cached, eval_pre[qname])
            else:
                ea, es = _ensure_ev_assets()
                with timer(f"eval[{qname}]: build rich ranker features", profile):
                    built = build_ranker_features(eval_pre[qname], qs.history, ea, es, recent_n=recent_n)
                    cache.put(cache_key, _strip_prerank_scores(built))
                    eval_rich[qname] = built

        # Free eval assets and recall frames before Stage 3 to keep peak RAM comfortable on 60GB machines.
        del ev_assets, ev_stats, eval_pre
        ev_assets, ev_stats = None, None
        if cache_enabled or not active_distill:
            eval_recall.clear()
        gc.collect()

        # ------------------------------------------------------------------
        # Stage 3: Precision Ranking (LightGBM LambdaRank + HSTU-CGC + Blend)
        # ------------------------------------------------------------------
        pass_pre = bool(pre_cfg.get("pass_scores_to_ranker", False)) and pre_mode == "cold"
        ranker_cols = feature_columns(train_rich, include_prerank_scores=pass_pre)
        metrics["num_prerank_features"] = len(prerank_cols)
        metrics["num_ranker_features"] = len(ranker_cols)
        LOGGER.info(
            "features: prerank=%d, ranker=%d (include_prerank_scores=%s)",
            len(prerank_cols),
            len(ranker_cols),
            pass_pre,
        )

        rcfg = cfg["ranking"]
        lgbm_enabled = bool(rcfg.get("lgbm", {}).get("enabled", True))
        hstu_enabled = bool(rcfg.get("hstu", {}).get("enabled", True))
        if not (lgbm_enabled or hstu_enabled):
            raise ValueError("At least one precision ranker (lgbm or hstu) must be enabled")

        feature_importance: dict[str, list[tuple[str, float]]] = {}
        lgbm_ranker: LightGBMPrecisionRanker | None = None
        if lgbm_enabled:
            with timer("precision ranker A: LightGBM LambdaRank", profile):
                lgbm_ranker = LightGBMPrecisionRanker(ranker_cols, rcfg["lgbm"], seed=seed + 40).fit(
                    train_rich, val_frame=eval_rich["val"]
                )
                feature_importance = lgbm_ranker.feature_importance
                for qname, qs in eval_w.query_sets.items():
                    eval_rich[qname] = lgbm_ranker.score(eval_rich[qname])
                    metrics.update(_eval_stage_metrics(eval_rich[qname], qs, "lgbm", eval_k, f"{qname}_lgbm_"))

        hstu_ranker: HSTUPrecisionRanker | None = None
        if hstu_enabled:
            hstu_cfg = {**rcfg["hstu"], "eval_topk": eval_k}
            with timer("precision ranker B: HSTU-CGC Request-Level Deep Ranker", profile):
                hstu_ranker = HSTUPrecisionRanker(ranker_cols, hstu_cfg, seed=seed + 50).fit(
                    train_rich,
                    main_qs.history,
                    val_frame=eval_rich["val"],
                    val_history=eval_w.query_sets["val"].history,
                    val_labels=eval_w.query_sets["val"].labels,
                )
                metrics["hstu_oov_diagnostics"] = hstu_ranker.oov_diagnostics
                for qname, qs in eval_w.query_sets.items():
                    eval_rich[qname] = hstu_ranker.score(eval_rich[qname], qs.history)
                    metrics.update(_eval_stage_metrics(eval_rich[qname], qs, "hstu", eval_k, f"{qname}_hstu_"))

        del train_rich
        gc.collect()

        blend_weights: dict[str, float] = {}
        blend_mode = str(rcfg.get("blend_mode", "zscore"))
        final_prefix = "lgbm" if lgbm_enabled else "hstu"
        if lgbm_enabled and hstu_enabled:
            with timer("fit per-task blend weights on val", profile):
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

        for qname in eval_w.query_sets:
            final_key = f"{qname}_{final_prefix}_weighted_recall@{eval_k}"
            pre_key = f"{qname}_prerank_weighted_recall@{eval_k}"
            metrics[f"{qname}_final_weighted_recall@{eval_k}"] = metrics[final_key]
            if pre_key in metrics:
                metrics[f"{qname}_final_minus_prerank_weighted_recall@{eval_k}"] = metrics[final_key] - metrics[pre_key]

        # Export baseline test predictions BEFORE releasing base eval_rich frames.
        pred_cols = ["session", "aid"] + [
            c
            for c in eval_rich["test"].columns
            if c.startswith(("y_", "prerank_", "lgbm_", "hstu_", "blend_"))
        ]
        test_preds = eval_rich["test"].select(pred_cols)
        test_preds.write_parquet(out_dir / "test_predictions.parquet")

        # ------------------------------------------------------------------
        # Stage 3b: Fair Blind Post-Distillation (sup_only or kd) + End-to-End Re-eval
        # ------------------------------------------------------------------
        if active_distill and preranker is not None and distill_qs is not None:
            # Release base eval_rich before Stage 3b to keep 60GB RAM headroom.
            eval_rich.clear()
            gc.collect()

            with timer(f"RankFlow blind post-distillation (mode={distill_mode}, pool={teacher_pool})", profile):
                if distill_recall is None:
                    distill_recall = cache.get("distill_recall")
                assert distill_recall is not None

                teacher_df: pl.DataFrame | None = None
                teacher_cols: dict[str, str] | None = None
                if distill_mode == "kd":
                    if distill_rich is None:
                        assert distill_rich_cache_key is not None
                        cached_d = cache.get(distill_rich_cache_key)
                        assert cached_d is not None
                        if pass_pre and "prerank_clicks" not in cached_d.columns:
                            distill_rich = preranker.score(cached_d)
                        else:
                            distill_rich = cached_d
                    assert distill_rich is not None
                    teacher_df = distill_rich
                    if pass_pre and "prerank_clicks" not in teacher_df.columns:
                        teacher_df = preranker.score(teacher_df)
                    if lgbm_ranker is not None:
                        teacher_df = lgbm_ranker.score(teacher_df)
                    if hstu_ranker is not None:
                        teacher_df = hstu_ranker.score(teacher_df, distill_qs.history)
                    if lgbm_ranker is not None and hstu_ranker is not None:
                        teacher_df = apply_blend(teacher_df, blend_weights, "lgbm", "hstu", mode=blend_mode)
                    teacher_cols = {t: f"{final_prefix}_{t}" for t in TASKS}

                val_recall_df = eval_recall.get("val") if eval_recall else cache.get("eval_recall_val")
                preranker.distill(
                    distill_recall,
                    teacher_frame=teacher_df,
                    teacher_cols=teacher_cols,
                    val_frame=val_recall_df,
                    val_labels=eval_w.query_sets["val"].labels,
                    alpha=float(distill_cfg["alpha"]) if distill_mode == "kd" else 0.0,
                    teacher_temperature=float(distill_cfg["teacher_temperature"]),
                    student_temperature=float(distill_cfg["student_temperature"]),
                    epochs=int(distill_cfg["epochs"]),
                )
                del distill_recall, distill_rich, teacher_df, val_recall_df
                distill_recall, distill_rich = None, None
                gc.collect()

            for qname, qs in eval_w.query_sets.items():
                rec_df = eval_recall.get(qname) if eval_recall else cache.get(f"eval_recall_{qname}")
                assert rec_df is not None
                scored = preranker.score(rec_df)
                metrics.update(_eval_stage_metrics(scored, qs, "prerank", eval_k, f"{qname}_prerank_distilled_"))
                sel = select_prerank_candidates(
                    scored, pre_topk, budget=pre_budget, exact_budget=pre_exact_budget, rrf_k=pre_rrf_k, log_stats=False
                )
                metrics.update(candidate_coverage(sel, qs.labels, k=eval_k, prefix=f"{qname}_prerank_distilled_"))
                del rec_df, scored, sel

            if eval_e2e:
                with timer("end-to-end post-distillation evaluation (frozen rankers, chunked)", profile):
                    ea, es = _ensure_ev_assets()
                    e2e_chunk = int(distill_cfg["eval_chunk_sessions"])
                    for qname in ("val", "test"):
                        qs = eval_w.query_sets[qname]
                        rec_df = eval_recall.get(qname) if eval_recall else cache.get(f"eval_recall_{qname}")
                        assert rec_df is not None
                        e2e_m, dist_preds = _evaluate_end_to_end_chunked(
                            recall_df=rec_df,
                            qs=qs,
                            preranker=preranker,
                            pre_cfg=pre_cfg,
                            ev_assets=ea,
                            ev_stats=es,
                            lgbm_ranker=lgbm_ranker,
                            hstu_ranker=hstu_ranker,
                            blend_weights=blend_weights,
                            blend_mode=blend_mode,
                            final_prefix=final_prefix,
                            recent_n=recent_n,
                            eval_k=eval_k,
                            chunk_sessions=e2e_chunk,
                            collect_preds=(qname == "test"),
                        )
                        metrics.update(e2e_m)
                        base_f = metrics[f"{qname}_final_weighted_recall@{eval_k}"]
                        dist_f = metrics[f"{qname}_distilled_final_weighted_recall@{eval_k}"]
                        metrics[f"{qname}_distilled_minus_base_final_weighted_recall@{eval_k}"] = dist_f - base_f
                        if dist_preds is not None:
                            dist_preds.write_parquet(out_dir / "test_distilled_predictions.parquet")
                        del rec_df, dist_preds
                    del ev_assets, ev_stats
                    ev_assets, ev_stats = None, None
                    gc.collect()

        metrics["profile"] = profile
        save_json(metrics, out_dir / "metrics.json")
        save_json({"blend_weights": blend_weights, "feature_importance": feature_importance}, out_dir / "model_info.json")
        _log_funnel_summary(metrics, eval_w.query_sets.keys(), final_prefix, eval_k)

        return CascadeResult(
            metrics=metrics,
            blend_weights=blend_weights,
            feature_importance=feature_importance,
            test_predictions=test_preds,
        )
    finally:
        if not cache_enabled and tmp_asset_dir.exists():
            shutil.rmtree(tmp_asset_dir, ignore_errors=True)
            parent = tmp_asset_dir.parent
            if parent.exists() and not any(parent.iterdir()):
                parent.rmdir()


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
        df = metrics.get(f"{q}_distilled_final_weighted_recall@{k}")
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
        if df is not None:
            parts.append(f"DISTILLED_FINAL@{k}={df:.4f} ({df - fn:+.4f})")
        LOGGER.info(" | ".join(parts))
    LOGGER.info("================================================================")
