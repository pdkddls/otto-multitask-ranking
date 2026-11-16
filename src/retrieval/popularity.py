from __future__ import annotations

from collections.abc import Iterable

import pandas as pd


def popularity_recall(
    reference_events: pd.DataFrame,
    topk: int = 30,
    query_sessions: Iterable[int] | None = None,
) -> pd.DataFrame:
    """Fit popularity on reference events and broadcast to query sessions."""
    type_weight = {"clicks": 1.0, "carts": 3.0, "orders": 6.0}
    weighted = reference_events.assign(weight=reference_events["type"].map(type_weight).astype(float))
    popular = weighted.groupby("aid")["weight"].sum().nlargest(topk)
    sessions = (
        list(map(int, query_sessions))
        if query_sessions is not None
        else list(map(int, reference_events["session"].drop_duplicates()))
    )
    rows = [
        (session, int(aid), float(score))
        for session in sessions
        for aid, score in popular.items()
    ]
    return pd.DataFrame(rows, columns=["session", "aid", "score_pop"])
