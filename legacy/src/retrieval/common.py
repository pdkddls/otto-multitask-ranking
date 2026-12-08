from __future__ import annotations

from collections import defaultdict
from typing import Iterable

import pandas as pd


def session_sequences(events: pd.DataFrame) -> dict[int, list[int]]:
    sequences: dict[int, list[int]] = {}
    for session, group in events.groupby("session", sort=False):
        sort_cols = ["ts"] + (["_event_order"] if "_event_order" in group.columns else [])
        sequences[int(session)] = list(map(int, group.sort_values(sort_cols, kind="stable")["aid"].tolist()))
    return sequences


def score_to_frame(scores: dict[int, dict[int, float]], channel: str) -> pd.DataFrame:
    rows: list[tuple[int, int, float]] = []
    for session, item_scores in scores.items():
        rows.extend((session, aid, float(score)) for aid, score in item_scores.items())
    return pd.DataFrame(rows, columns=["session", "aid", f"score_{channel}"])


def topk_dict(values: dict[int, float], k: int) -> dict[int, float]:
    return dict(sorted(values.items(), key=lambda x: (-x[1], x[0]))[:k])
