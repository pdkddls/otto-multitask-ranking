from __future__ import annotations

import numpy as np
import pandas as pd

EVENT_TYPES = ("clicks", "carts", "orders")


def generate_synthetic_events(
    num_sessions: int = 400,
    num_items: int = 180,
    min_events: int = 6,
    max_events: int = 18,
    seed: int = 2026,
) -> pd.DataFrame:
    """Generate OTTO-shaped events with cluster preference and conversion chains.

    Columns: session, aid, ts, type.
    """
    if num_sessions < 2 or num_items < 20:
        raise ValueError("num_sessions >= 2 and num_items >= 20 are required")
    rng = np.random.default_rng(seed)
    n_clusters = max(4, min(12, num_items // 15))
    item_cluster = np.arange(num_items) % n_clusters
    popularity = rng.zipf(1.35, size=num_items).astype(float)
    popularity /= popularity.sum()

    rows: list[tuple[int, int, int, str]] = []
    base_ts = 1_660_000_000
    for session in range(num_sessions):
        pref = int(rng.integers(0, n_clusters))
        n = int(rng.integers(min_events, max_events + 1))
        ts = base_ts + session * 1000
        previous_aid: int | None = None
        carted: set[int] = set()

        for step in range(n):
            if previous_aid is not None and rng.random() < 0.28:
                aid = previous_aid
            else:
                same_cluster = np.flatnonzero(item_cluster == pref)
                if rng.random() < 0.82:
                    p = popularity[same_cluster]
                    p = p / p.sum()
                    aid = int(rng.choice(same_cluster, p=p))
                else:
                    aid = int(rng.choice(num_items, p=popularity))

            r = rng.random()
            if aid in carted and r < 0.25:
                event_type = "orders"
            elif r < 0.20 + 0.05 * (step / max(n - 1, 1)):
                event_type = "carts"
                carted.add(aid)
            else:
                event_type = "clicks"
            rows.append((session, aid, ts, event_type))
            previous_aid = aid
            ts += int(rng.integers(2, 90))

    return pd.DataFrame(rows, columns=["session", "aid", "ts", "type"])
