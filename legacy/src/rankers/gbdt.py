from __future__ import annotations

import numpy as np
import pandas as pd


class GBDTCoarseRanker:
    """Session-aware coarse ranker.

    Uses LightGBM LambdaRank when available.  ``relevance_task`` can be one of
    clicks/carts/orders for a task-specific binary relevance ranker; ``None``
    uses the legacy multi-objective 1/3/6 relevance surrogate.
    """

    def __init__(
        self,
        feature_columns: list[str],
        n_estimators: int = 200,
        learning_rate: float = 0.05,
        max_depth: int = 6,
        seed: int = 2026,
        objective: str = "lambdarank",
        relevance_task: str | None = None,
        allow_fallback: bool = False,
        n_jobs: int = 4,
    ) -> None:
        self.feature_columns = feature_columns
        self.objective = objective.lower()
        self.relevance_task = relevance_task
        self.n_jobs = max(1, int(n_jobs))
        self.constant_score: float | None = None
        self.is_ranker = False

        if relevance_task not in {None, "clicks", "carts", "orders"}:
            raise ValueError(f"Unknown relevance_task: {relevance_task}")

        if self.objective == "lambdarank":
            try:
                from lightgbm import LGBMRanker

                label_gain = [0, 1] if relevance_task is not None else list(range(0, 11))
                self.model = LGBMRanker(
                    objective="lambdarank",
                    metric="ndcg",
                    n_estimators=n_estimators,
                    learning_rate=learning_rate,
                    max_depth=max_depth,
                    num_leaves=min(2**max_depth, 63),
                    subsample=0.85,
                    colsample_bytree=0.85,
                    random_state=seed,
                    verbosity=-1,
                    label_gain=label_gain,
                    n_jobs=self.n_jobs,
                )
                self.is_ranker = True
                return
            except Exception as exc:
                if not allow_fallback:
                    raise RuntimeError(
                        "LightGBM LambdaRank is required but could not be initialized. "
                        "Install/repair lightgbm or set rough_rank.allow_fallback=true explicitly."
                    ) from exc

        if self.objective == "binary":
            try:
                from lightgbm import LGBMClassifier

                self.model = LGBMClassifier(
                    n_estimators=n_estimators,
                    learning_rate=learning_rate,
                    max_depth=max_depth,
                    num_leaves=min(2**max_depth, 63),
                    subsample=0.85,
                    colsample_bytree=0.85,
                    random_state=seed,
                    verbosity=-1,
                    n_jobs=self.n_jobs,
                )
                return
            except Exception as exc:
                if not allow_fallback:
                    raise RuntimeError(
                        "LightGBM binary ranker is required but could not be initialized. "
                        "Install/repair lightgbm or set rough_rank.allow_fallback=true explicitly."
                    ) from exc

        from sklearn.ensemble import HistGradientBoostingRegressor

        self.model = HistGradientBoostingRegressor(
            max_iter=n_estimators,
            learning_rate=learning_rate,
            max_depth=max_depth,
            random_state=seed,
        )
        self.objective = "regression_fallback"

    def _rank_relevance(self, df: pd.DataFrame) -> np.ndarray:
        if self.relevance_task is not None:
            return df[f"y_{self.relevance_task}"].to_numpy(dtype=np.int32)
        return (
            df["y_clicks"].to_numpy(dtype=np.int32)
            + 3 * df["y_carts"].to_numpy(dtype=np.int32)
            + 6 * df["y_orders"].to_numpy(dtype=np.int32)
        )

    def fit(self, df: pd.DataFrame, label: str = "y_any") -> "GBDTCoarseRanker":
        if df.empty:
            self.constant_score = 0.0
            return self

        if self.is_ranker:
            ordered = df.sort_values("session", kind="stable").reset_index(drop=True)
            y = self._rank_relevance(ordered)
            if len(np.unique(y)) < 2:
                self.constant_score = float(y[0]) if len(y) else 0.0
                return self
            group = ordered.groupby("session", sort=False).size().to_numpy(dtype=np.int32)
            self.model.fit(
                ordered[self.feature_columns],
                y,
                group=group,
                eval_at=[20],
            )
            return self

        if self.objective == "binary":
            target = f"y_{self.relevance_task}" if self.relevance_task is not None else label
            y = df[target].to_numpy(dtype=int)
            if len(np.unique(y)) < 2:
                self.constant_score = float(y[0]) if len(y) else 0.0
                return self
            self.model.fit(df[self.feature_columns], y)
            return self

        y = self._rank_relevance(df).astype(float)
        if len(np.unique(y)) < 2:
            self.constant_score = float(y[0]) if len(y) else 0.0
            return self
        self.model.fit(df[self.feature_columns], y)
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        if self.constant_score is not None:
            return np.full(len(df), self.constant_score, dtype=float)
        if self.objective == "binary" and hasattr(self.model, "predict_proba"):
            return self.model.predict_proba(df[self.feature_columns])[:, 1]
        return np.asarray(self.model.predict(df[self.feature_columns]), dtype=float)

    def select_topk(
        self,
        df: pd.DataFrame,
        topk: int,
        keep_positives: bool = False,
    ) -> pd.DataFrame:
        """Backward-compatible single-ranker top-k helper."""
        out = df.copy()
        out["rough_score"] = self.predict(out)
        out = out.sort_values(["session", "rough_score", "aid"], ascending=[True, False, True], kind="stable")
        selected = out.groupby("session", sort=False).head(topk)
        if keep_positives and "y_any" in out:
            positives = out[out["y_any"] == 1]
            selected = pd.concat([selected, positives], ignore_index=True).drop_duplicates(
                ["session", "aid"], keep="first"
            )
        return selected.reset_index(drop=True)
