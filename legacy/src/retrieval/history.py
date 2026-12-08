from __future__ import annotations

from collections import defaultdict

import pandas as pd

from .common import score_to_frame


def history_recall(events: pd.DataFrame, topk: int = 30) -> pd.DataFrame:
    scores: dict[int, dict[int, float]] = {}
    sort_cols = ["session", "ts"] + (["_event_order"] if "_event_order" in events.columns else [])
    for session, group in events.sort_values(sort_cols, kind="stable").groupby("session", sort=False):
        item_scores: dict[int, float] = {}
        aids = list(map(int, group["aid"]))
        for rank, aid in enumerate(reversed(aids), start=1):
            item_scores.setdefault(aid, 1.0 / rank)
        scores[int(session)] = dict(list(item_scores.items())[:topk])
    return score_to_frame(scores, "history")
