"""OTTO event loading.

All downstream code uses one compact, sorted event schema::

    session: Int32   aid: Int32   ts: Int32 (Unix *seconds*)   type: Int8 (0 click, 1 cart, 2 order)

Raw ``train.jsonl`` (~11 GB, millisecond timestamps) should be converted once with
``scripts/prepare_otto.py``; loading the resulting parquet takes seconds.
"""
from __future__ import annotations

import io
from pathlib import Path

import polars as pl

from src.utils import LOGGER

EVENT_SCHEMA = {"session": pl.Int32, "aid": pl.Int32, "ts": pl.Int32, "type": pl.Int8}
TYPE_NAME_TO_ID = {"clicks": 0, "carts": 1, "orders": 2}


def normalize_events(frame: pl.DataFrame) -> pl.DataFrame:
    """Cast to the canonical schema, convert ms -> s and sort by (session, ts)."""
    missing = {"session", "aid", "ts", "type"} - set(frame.columns)
    if missing:
        raise ValueError(f"Missing event columns: {sorted(missing)}")
    if frame.height == 0:
        return pl.DataFrame(schema=EVENT_SCHEMA)
    type_col = pl.col("type")
    if frame.schema["type"] in (pl.Utf8, pl.String, pl.Categorical):
        type_col = pl.col("type").cast(pl.Utf8).replace_strict(TYPE_NAME_TO_ID, return_dtype=pl.Int8)
    ts = pl.col("ts").cast(pl.Int64)
    # OTTO jsonl stores ms (~1.66e12); community parquet copies store seconds (~1.66e9).
    median_ts = frame.select(pl.col("ts").cast(pl.Float64).median()).item()
    if median_ts is not None and median_ts >= 1e11:
        ts = ts // 1000
    out = frame.select(
        pl.col("session").cast(pl.Int32),
        pl.col("aid").cast(pl.Int32),
        ts.cast(pl.Int32).alias("ts"),
        type_col.cast(pl.Int8).alias("type"),
    )
    bad = out.filter(~pl.col("type").is_in([0, 1, 2])).height
    if bad:
        raise ValueError(f"{bad} events have unknown type ids")
    # Stable sort keeps the source order of same-second events (e.g. multi-orders).
    return out.sort(["session", "ts"], maintain_order=True)


def _parse_jsonl_bytes(raw: bytes) -> pl.DataFrame:
    nested = pl.read_ndjson(io.BytesIO(raw))
    flat = nested.explode("events").unnest("events")
    return flat.select("session", "aid", "ts", "type")


def convert_jsonl_to_parquet(
    source: str | Path,
    destination: str | Path,
    chunk_lines: int = 200_000,
    max_sessions: int | None = None,
) -> Path:
    """Stream OTTO jsonl into a canonical parquet file without loading 11 GB at once."""
    source, destination = Path(source), Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    parts_dir = destination.with_suffix(".parts")
    parts_dir.mkdir(parents=True, exist_ok=True)
    part_paths: list[Path] = []
    buffer: list[bytes] = []
    seen = 0

    def flush() -> None:
        if not buffer:
            return
        part = normalize_events(_parse_jsonl_bytes(b"".join(buffer)))
        path = parts_dir / f"part_{len(part_paths):05d}.parquet"
        part.write_parquet(path)
        part_paths.append(path)
        LOGGER.info("converted %d sessions -> %s", seen, path.name)
        buffer.clear()

    with source.open("rb") as f:
        for line in f:
            buffer.append(line)
            seen += 1
            if len(buffer) >= chunk_lines:
                flush()
            if max_sessions is not None and seen >= max_sessions:
                break
    flush()
    pl.scan_parquet(part_paths).sink_parquet(destination)
    for p in part_paths:
        p.unlink()
    parts_dir.rmdir()
    return destination


def load_events(path: str | Path, max_sessions: int | None = None) -> pl.DataFrame:
    """Load canonical events from parquet (preferred), jsonl or csv."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"OTTO data not found: {path}. Run scripts/prepare_otto.py (or use configs/v2_smoke.yaml for a synthetic demo)."
        )
    suffix = path.suffix.lower()
    if suffix in {".parquet", ".pq"} or path.is_dir():
        lazy = pl.scan_parquet(path if path.is_file() else str(path / "*.parquet"))
        if max_sessions is not None:
            keep = lazy.select(pl.col("session").unique(maintain_order=True).head(max_sessions))
            lazy = lazy.join(keep, on="session", how="semi", maintain_order="left")
        frame = lazy.collect()
    elif suffix in {".jsonl", ".json"}:
        lines: list[bytes] = []
        with path.open("rb") as f:
            for i, line in enumerate(f, start=1):
                lines.append(line)
                if max_sessions is not None and i >= max_sessions:
                    break
        frame = _parse_jsonl_bytes(b"".join(lines))
    elif suffix == ".csv":
        frame = pl.read_csv(path)
    else:
        raise ValueError(f"Unsupported data format: {path}")
    return normalize_events(frame)
