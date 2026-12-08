"""Precision Ranker A: per-task LightGBM LambdaRank (native Booster API).

Key fixes over v1's misused GBDT coarse ranker:
1. Lives in the precision-ranking stage, seeing rich cross-matrix & trend features.
2. Drops zero-positive training sessions per task (zero lambda gradient -> wasted work).
3. Uses validation early stopping on NDCG@20 (never touching test).
4. Uses native ``lgb.train`` to preserve feature names with zero sklearn-wrapper overhead.
"""
from __future__ import annotations

from typing import Any

import lightgbm as lgb
import numpy as np
import polars as pl

from src.utils import LOGGER, TASKS


def _prepare_lgb_group(
    frame: pl.DataFrame, feature_cols: list[str], task: str, drop_all_zero: bool
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    y_col = f"y_{task}"
    df = frame.sort(["session", "aid"])
    if drop_all_zero:
        has_pos = (
            df.group_by("session")
            .agg(pl.col(y_col).sum().alias("_pos"))
            .filter(pl.col("_pos") > 0)
            .select("session")
        )
        df = df.join(has_pos, on="session", how="semi")
    if df.height == 0:
        return (
            np.empty((0, len(feature_cols)), dtype=np.float32),
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.int32),
        )
    x = df.select(feature_cols).to_numpy().astype(np.float32, copy=False)
    y = df[y_col].to_numpy().astype(np.int32, copy=False)
    groups = df.group_by("session", maintain_order=True).len()["len"].to_numpy().astype(np.int32)
    return x, y, groups


class LightGBMPrecisionRanker:
    def __init__(self, feature_cols: list[str], cfg: dict[str, Any], seed: int = 2026) -> None:
        self.feature_cols = list(feature_cols)
        self.cfg = cfg
        self.seed = seed
        self.models: dict[str, lgb.Booster | None] = {}
        self.feature_importance: dict[str, list[tuple[str, float]]] = {}

    def fit(self, train_frame: pl.DataFrame, val_frame: pl.DataFrame | None = None) -> "LightGBMPrecisionRanker":
        cfg = self.cfg
        num_boost_round = int(cfg.get("n_estimators", 800))
        early_stop = int(cfg.get("early_stopping_rounds", 50))

        for i, task in enumerate(TASKS):
            x_tr, y_tr, g_tr = _prepare_lgb_group(train_frame, self.feature_cols, task, drop_all_zero=True)
            if len(y_tr) == 0 or len(np.unique(y_tr)) < 2:
                LOGGER.warning("lgbm[%s]: insufficient positive/negative labels; falling back to constant 0", task)
                self.models[task] = None
                continue

            params: dict[str, Any] = {
                "objective": "lambdarank",
                "metric": "ndcg",
                "eval_at": [20],
                "label_gain": [0, 1],
                "learning_rate": float(cfg.get("learning_rate", 0.05)),
                "num_leaves": int(cfg.get("num_leaves", 63)),
                "max_depth": int(cfg.get("max_depth", -1)),
                "min_child_samples": int(cfg.get("min_child_samples", 50)),
                "subsample": float(cfg.get("subsample", 0.8)),
                "subsample_freq": 1,
                "colsample_bytree": float(cfg.get("colsample_bytree", 0.8)),
                "reg_alpha": float(cfg.get("reg_alpha", 1.0)),
                "reg_lambda": float(cfg.get("reg_lambda", 5.0)),
                "seed": self.seed + i,
                "num_threads": int(cfg.get("n_jobs", 4)),
                "verbosity": -1,
            }

            dtrain = lgb.Dataset(x_tr, label=y_tr, group=g_tr, feature_name=self.feature_cols, free_raw_data=True)
            valid_sets: list[lgb.Dataset] = []
            callbacks: list[Any] = []
            if val_frame is not None:
                x_va, y_va, g_va = _prepare_lgb_group(val_frame, self.feature_cols, task, drop_all_zero=True)
                if len(y_va) > 0 and len(np.unique(y_va)) >= 2:
                    dval = lgb.Dataset(
                        x_va, label=y_va, group=g_va, reference=dtrain, feature_name=self.feature_cols, free_raw_data=True
                    )
                    valid_sets = [dval]
                    callbacks = [lgb.early_stopping(early_stop, verbose=False)]

            booster = lgb.train(
                params,
                dtrain,
                num_boost_round=num_boost_round,
                valid_sets=valid_sets or None,
                callbacks=callbacks or None,
            )
            self.models[task] = booster

            gains = booster.feature_importance(importance_type="gain")
            ranked_imp = sorted(zip(self.feature_cols, gains.tolist()), key=lambda kv: kv[1], reverse=True)
            self.feature_importance[task] = ranked_imp[:15]
            top5 = ", ".join(f"{k}={v:.0f}" for k, v in ranked_imp[:5])
            best_it = booster.best_iteration if booster.best_iteration > 0 else num_boost_round
            LOGGER.info("lgbm[%s]: best_iter=%d, train_groups=%d | top5 gain: %s", task, best_it, len(g_tr), top5)
        return self

    def score(self, frame: pl.DataFrame) -> pl.DataFrame:
        x = frame.select(self.feature_cols).to_numpy().astype(np.float32, copy=False)
        exprs = []
        for task in TASKS:
            booster = self.models.get(task)
            if booster is None:
                pred = np.zeros(len(x), dtype=np.float32)
            else:
                num_iter = booster.best_iteration if booster.best_iteration > 0 else -1
                pred = np.asarray(booster.predict(x, num_iteration=num_iter), dtype=np.float32)
            exprs.append(pl.Series(f"lgbm_{task}", pred, dtype=pl.Float32))
        return frame.with_columns(exprs)
