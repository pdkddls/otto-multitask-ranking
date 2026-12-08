"""Synthetic OTTO-like sessions for tests and CPU demos (no Kaggle download needed).

The generator plants the structures the real pipeline exploits: item clusters,
sequential co-visitation, revisits, click -> cart -> order funnels and popularity
drift across the 4-week timeline. Numbers obtained on it only validate software.
"""
from __future__ import annotations

import numpy as np
import polars as pl

from src.data.otto import normalize_events

T0 = 1_659_304_800  # OTTO train start (2022-07-31 22:00 UTC), in seconds


def generate_synthetic_events(
    n_sessions: int = 20_000,
    n_items: int = 3_000,
    n_clusters: int = 60,
    days: int = 28,
    mean_length: float = 12.0,
    seed: int = 2026,
) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    cluster_of = rng.integers(0, n_clusters, size=n_items)
    members = [np.flatnonzero(cluster_of == c) for c in range(n_clusters)]
    members = [m if m.size else np.array([c % n_items]) for c, m in enumerate(members)]
    base_pop = rng.zipf(1.6, size=n_items).astype(float)
    base_pop = np.minimum(base_pop, 200.0)
    trend = rng.normal(0.0, 0.08, size=n_items)  # per-day log popularity drift

    sessions, aids, tss, types = [], [], [], []
    starts = np.sort(rng.uniform(0, days * 86400 - 3600, size=n_sessions)).astype(np.int64)
    for sid, start in enumerate(starts):
        day = start / 86400.0
        n_interest = 1 + int(rng.random() < 0.3)
        interests = rng.choice(n_clusters, size=n_interest, replace=False)
        length = max(2, int(rng.geometric(1.0 / mean_length)))
        length = min(length, 120)
        ts = int(T0 + start)
        visited: list[int] = []
        carted: list[int] = []
        for _ in range(length):
            if visited and rng.random() < 0.35:
                aid = int(visited[-1 - int(rng.integers(0, min(len(visited), 5)))])
            else:
                cluster = int(interests[rng.integers(0, n_interest)])
                pool = members[cluster]
                if visited and rng.random() < 0.5:
                    # sequential neighbour inside the cluster -> co-visitation signal
                    prev = visited[-1]
                    pos = int(np.searchsorted(pool, prev))
                    aid = int(pool[(pos + int(rng.integers(1, 3))) % pool.size])
                else:
                    w = base_pop[pool] * np.exp(trend[pool] * day)
                    aid = int(rng.choice(pool, p=w / w.sum()))
            etype = 0
            if visited.count(aid) >= 1 and rng.random() < 0.25:
                etype = 1
                carted.append(aid)
            sessions.append(sid)
            aids.append(aid)
            tss.append(ts)
            types.append(etype)
            visited.append(aid)
            ts += int(rng.exponential(45.0)) + (int(rng.exponential(3600)) if rng.random() < 0.03 else 0)
        if carted and rng.random() < 0.45:
            n_order = int(rng.integers(1, len(set(carted)) + 1))
            for aid in rng.choice(np.array(sorted(set(carted))), size=n_order, replace=False):
                sessions.append(sid)
                aids.append(int(aid))
                tss.append(ts)
                types.append(2)
            ts += 5
    frame = pl.DataFrame({"session": sessions, "aid": aids, "ts": tss, "type": types})
    return normalize_events(frame)
