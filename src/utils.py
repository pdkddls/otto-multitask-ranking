from __future__ import annotations

import ctypes
import hashlib
import json
import logging
import os
import sys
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


def current_rss_mb() -> float:
    """Return current process resident set size in MiB (cross-platform, zero deps)."""
    try:
        if sys.platform == "win32":
            class _PMC(ctypes.Structure):
                _fields_ = [
                    ("cb", ctypes.c_ulong),
                    ("PageFaultCount", ctypes.c_ulong),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            pmc = _PMC()
            pmc.cb = ctypes.sizeof(pmc)
            k32 = ctypes.windll.kernel32
            k32.GetCurrentProcess.restype = ctypes.c_void_p
            psapi = ctypes.windll.psapi
            psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong]
            psapi.GetProcessMemoryInfo.restype = ctypes.c_bool
            handle = k32.GetCurrentProcess()
            if psapi.GetProcessMemoryInfo(handle, ctypes.byref(pmc), pmc.cb):
                return float(pmc.WorkingSetSize) / (1024.0 * 1024.0)
        elif Path("/proc/self/status").exists():
            with open("/proc/self/status", "r", encoding="utf-8") as f:
                for line in f:
                    if line.startswith("VmRSS:"):
                        kb = float(line.split()[1])
                        return kb / 1024.0
        else:
            import resource

            rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            return float(rss) / (1024.0 * 1024.0 if sys.platform == "darwin" else 1024.0)
    except Exception:
        return 0.0
    return 0.0


@contextmanager
def timer(name: str, profile: dict[str, dict[str, float]] | None = None) -> Iterator[None]:
    start = time.perf_counter()
    rss_before = current_rss_mb()
    LOGGER.info("[start] %s", name)
    yield
    elapsed = time.perf_counter() - start
    rss_after = current_rss_mb()
    if rss_after > 0.0:
        LOGGER.info("[done] %s (%.1fs | rss=%.0f MB)", name, elapsed, rss_after)
    else:
        LOGGER.info("[done] %s (%.1fs)", name, elapsed)
    if profile is not None:
        profile[name] = {
            "seconds": round(elapsed, 3),
            "rss_before_mb": round(rss_before, 1),
            "rss_after_mb": round(rss_after, 1),
        }


def session_hash_fraction(col: str = "session", seed: int = 0) -> pl.Expr:
    """Deterministic pseudo-uniform number in [0, 1) per session id."""
    return (pl.col(col).hash(seed=seed) % 1_000_003).cast(pl.Float64) / 1_000_003.0


def frame_content_hash(
    frame: pl.DataFrame,
    cols: list[str] | None = None,
    chunk_rows: int = 2_000_000,
) -> str:
    """Exact order-preserving SHA-256 fingerprint over every row, column name and dtype.

    Any edit to any row (including middle rows or same-second ordering) changes the hash.
    """
    sub = frame.select(cols) if cols is not None else frame
    h = hashlib.sha256()
    schema_sig = [(c, str(dt)) for c, dt in sub.schema.items()]
    h.update(json.dumps({"height": sub.height, "schema": schema_sig}, sort_keys=True).encode("utf-8"))
    n = sub.height
    step = max(int(chunk_rows), 1)
    for i0 in range(0, n, step):
        length = min(step, n - i0)
        row_hashes = sub.slice(i0, length).hash_rows(seed=0).to_numpy()
        h.update(row_hashes.tobytes())
    return h.hexdigest()[:16]


def candidate_keys_fingerprint(frame: pl.DataFrame, chunk_rows: int = 2_000_000) -> str:
    """Canonical SHA-256 fingerprint of the sorted (session, aid) candidate key set."""
    keys = frame.select(pl.col("session").cast(pl.Int32), pl.col("aid").cast(pl.Int32)).sort(["session", "aid"])
    return frame_content_hash(keys, cols=["session", "aid"], chunk_rows=chunk_rows)


def save_json(obj: Any, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, default=float)


class ParquetCache:
    """Tiny helper for resumable stage outputs and persisted asset directories."""

    def __init__(self, root: str | Path, enabled: bool = True) -> None:
        self.root = Path(root)
        self.enabled = enabled
        self.root.mkdir(parents=True, exist_ok=True)

    def path(self, name: str) -> Path:
        return self.root / f"{name}.parquet"

    def dir_path(self, name: str) -> Path:
        return self.root / name

    def exists(self, name: str) -> bool:
        return self.enabled and self.path(name).exists()

    def exists_dir(self, name: str, sentinel: str = "meta.json") -> bool:
        return self.enabled and (self.dir_path(name) / sentinel).exists()

    def get(self, name: str) -> pl.DataFrame | None:
        p = self.path(name)
        if self.enabled and p.exists():
            LOGGER.info("cache hit: %s", p)
            return pl.read_parquet(p)
        return None

    def put(self, name: str, frame: pl.DataFrame) -> pl.DataFrame:
        if self.enabled:
            p = self.path(name)
            p.parent.mkdir(parents=True, exist_ok=True)
            tmp = p.with_suffix(".parquet.tmp")
            frame.write_parquet(tmp)
            os.replace(tmp, p)
        return frame
