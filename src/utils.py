from __future__ import annotations

import json
import logging
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import polars as pl

TASKS = ("clicks", "carts", "orders")
TASK_WEIGHTS = {"clicks": 0.1, "carts": 0.3, "orders": 0.6}
TYPE_ID = {"clicks": 0, "carts": 1, "orders": 2}

LOGGER = logging.getLogger("otto")


def setup_logging(level: int = logging.INFO) -> None:
    if not LOGGER.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", "%H:%M:%S"))
        LOGGER.addHandler(handler)
    LOGGER.setLevel(level)


@contextmanager
def timer(name: str) -> Iterator[None]:
    start = time.perf_counter()
    LOGGER.info("▶ %s", name)
    yield
    LOGGER.info("✔ %s (%.1fs)", name, time.perf_counter() - start)


def session_hash_fraction(col: str = "session", seed: int = 0) -> pl.Expr:
    """Deterministic pseudo-uniform number in [0, 1) per session id."""
    return (pl.col(col).hash(seed=seed) % 1_000_003).cast(pl.Float64) / 1_000_003.0


def save_json(obj: Any, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, default=float)


class ParquetCache:
    """Tiny helper for resumable stage outputs."""

    def __init__(self, root: str | Path, enabled: bool = True) -> None:
        self.root = Path(root)
        self.enabled = enabled
        self.root.mkdir(parents=True, exist_ok=True)

    def path(self, name: str) -> Path:
        return self.root / f"{name}.parquet"

    def exists(self, name: str) -> bool:
        return self.enabled and self.path(name).exists()

    def get(self, name: str) -> pl.DataFrame | None:
        p = self.path(name)
        if self.enabled and p.exists():
            LOGGER.info("cache hit: %s", p)
            return pl.read_parquet(p)
        return None

    def put(self, name: str, frame: pl.DataFrame) -> pl.DataFrame:
        if self.enabled:
            frame.write_parquet(self.path(name))
        return frame
