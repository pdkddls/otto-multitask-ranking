from __future__ import annotations

from functools import reduce

import pandas as pd


def merge_recall_frames(frames: list[pd.DataFrame], topk: int = 300) -> pd.DataFrame:
    """Outer-merge recall channels while preserving empty-channel columns.

    A channel such as Word2Vec can legitimately return no rows for a small OOF
    reference block.  Dropping that empty frame would make the feature schema
    differ between train/validation/test, so empty frames are kept as long as
    they expose the standard ``session, aid, score_*`` columns.
    """
    frames = [f for f in frames if f is not None]
    non_empty = [f for f in frames if not f.empty]
    if not non_empty:
        raise ValueError("At least one non-empty recall frame is required")
    # Start from a non-empty frame so rows survive, then merge every channel to
    # preserve its score column even when the channel is empty.
    first = non_empty[0]
    remaining = []
    used_first = False
    for frame in frames:
        if frame is first and not used_first:
            used_first = True
            continue
        remaining.append(frame)
    merged = reduce(
        lambda left, right: left.merge(right, on=["session", "aid"], how="outer"),
        remaining,
        first.copy(),
    )
    score_cols = [c for c in merged.columns if c.startswith("score_")]
    if score_cols:
        merged[score_cols] = merged[score_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0)
    for col in score_cols:
        max_by_session = merged.groupby("session")[col].transform("max").replace(0, 1)
        merged[f"norm_{col}"] = merged[col] / max_by_session
        merged[f"hit_{col.removeprefix('score_')}"] = (merged[col] > 0).astype("int8")
    merged["recall_score"] = merged[[f"norm_{c}" for c in score_cols]].sum(axis=1)
    merged = merged.sort_values(["session", "recall_score"], ascending=[True, False], kind="stable")
    return merged.groupby("session", sort=False).head(topk).reset_index(drop=True)
