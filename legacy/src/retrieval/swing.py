"""Swing item-to-item similarity (Alibaba; see fun-rec 1.1.2), Polars implementation.

swing(i, j) = sum_{u, v in U_i ∩ U_j, u < v}  w_u * w_v / (alpha + |I_u ∩ I_v|)

Swing down-weights item pairs that co-occur only because a few "heavy" user pairs
share many items, which makes it more robust than plain ItemCF to popular-item noise.
Caps (recent days, users per item, items per user) keep the quadratic user-pair
step tractable on OTTO; the user-pair step is partitioned by ``u % n_parts``.
"""
from __future__ import annotations

from typing import Any

import polars as pl

from src.utils import LOGGER


def build_swing(events: pl.DataFrame, cfg: dict[str, Any]) -> pl.DataFrame:
    alpha = float(cfg.get("alpha", 1.0))
    topk = int(cfg.get("topk", 40))
    n_parts = int(cfg.get("n_parts", 1))
    max_users = int(cfg.get("max_users_per_item", 30))
    max_items = int(cfg.get("max_items_per_user", 30))
    recent_days = cfg.get("recent_days")
    ev = events
    if recent_days:
        ev = ev.filter(pl.col("ts") >= int(ev["ts"].max()) - int(float(recent_days) * 86400))
    ui = (
        ev.group_by(["session", "aid"]).agg(pl.col("ts").max())
        .sort(["session", "ts"], descending=[False, True])
        .group_by("session", maintain_order=True).head(max_items)
    )
    n_items = ui.group_by("session").agg(pl.len().alias("n_u"))
    ui = ui.join(n_items, on="session").filter(pl.col("n_u") >= 2)
    ui = (
        ui.sort(["aid", "ts"], descending=[False, True])
        .group_by("aid", maintain_order=True).head(max_users)
        .filter(pl.len().over("aid") >= 2)
        .select(
            "session",
            "aid",
            (1.0 / (pl.col("n_u").cast(pl.Float64) + 5.0) ** 0.35).alias("w_u"),
        )
    )
    acc: list[pl.DataFrame] = []
    for part in range(n_parts):
        left = ui if n_parts == 1 else ui.filter(pl.col("session") % n_parts == part)
        # (aid, u, v) user pairs sharing an item
        upairs = left.join(ui, on="aid", suffix="_v").filter(pl.col("session") < pl.col("session_v"))
        overlap = (
            upairs.group_by(["session", "session_v"])
            .agg(pl.len().alias("ov"), pl.col("aid"), (pl.col("w_u").first() * pl.col("w_u_v").first()).alias("ww"))
            .filter(pl.col("ov") >= 2)
            .with_columns((pl.col("ww") / (alpha + pl.col("ov"))).alias("w"))
            .select("session", "session_v", "aid", "w")
        )
        if overlap.height == 0:
            continue
        items = overlap.with_row_index("pair").explode("aid")
        pairs = (
            items.join(items.select("pair", pl.col("aid").alias("aid_y")), on="pair")
            .filter(pl.col("aid") != pl.col("aid_y"))
            .group_by(["aid", "aid_y"])
            .agg(pl.col("w").sum())
        )
        acc.append(pairs)
        if len(acc) >= 4:
            acc = [pl.concat(acc).group_by(["aid", "aid_y"]).agg(pl.col("w").sum())]
    if not acc:
        return pl.DataFrame(schema={"aid_x": pl.Int32, "aid_y": pl.Int32, "w": pl.Float32, "w_norm": pl.Float32})
    total = pl.concat(acc).group_by(["aid", "aid_y"]).agg(pl.col("w").sum())
    out = (
        total.sort(["aid", "w", "aid_y"], descending=[False, True, False])
        .group_by("aid", maintain_order=True).head(topk)
        .with_columns(
            (pl.col("w") / pl.col("w").max().over("aid")).cast(pl.Float32).alias("w_norm"),
            pl.col("w").cast(pl.Float32),
        )
        .rename({"aid": "aid_x"})
        .with_columns(pl.col("aid_x").cast(pl.Int32), pl.col("aid_y").cast(pl.Int32))
    )
    LOGGER.info("swing: %d pairs for %d source items", out.height, out["aid_x"].n_unique())
    return out
