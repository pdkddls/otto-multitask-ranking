from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from src.features.build_features import TASKS

TYPE_TO_ID = {"clicks": 1, "carts": 2, "orders": 3}


@dataclass
class ItemVocab:
    aid_to_idx: dict[int, int]

    PAD_IDX = 0
    OOV_IDX = 1

    @classmethod
    def build(cls, history: pd.DataFrame, candidates: pd.DataFrame) -> "ItemVocab":
        aids = pd.concat([history["aid"], candidates["aid"]]).drop_duplicates().astype(int).tolist()
        # 0 is padding and 1 is a real OOV token. Known aids start from 2.
        return cls({aid: idx + 2 for idx, aid in enumerate(aids)})

    def encode(self, aid: int) -> int:
        return self.aid_to_idx.get(int(aid), self.OOV_IDX)

    @property
    def size(self) -> int:
        # Highest valid embedding index. DINMultiTaskModel allocates size + 1.
        return len(self.aid_to_idx) + 1


class RankingDataset(Dataset):
    def __init__(
        self,
        frame: pd.DataFrame,
        history: pd.DataFrame,
        feature_columns: list[str],
        vocab: ItemVocab,
        max_history_len: int = 50,
    ) -> None:
        source_frame = frame if isinstance(frame.index, pd.RangeIndex) else frame.reset_index(drop=True)
        self.feature_columns = feature_columns
        self.vocab = vocab
        self.max_history_len = max_history_len
        self.histories: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        sort_cols = ["session", "ts"] + (["_event_order"] if "_event_order" in history.columns else [])
        for session, group in history.sort_values(sort_cols, kind="stable").groupby("session", sort=False):
            items = [vocab.encode(a) for a in group["aid"].tolist()][-max_history_len:]
            types = [TYPE_TO_ID[t] for t in group["type"].tolist()][-max_history_len:]
            pad = max_history_len - len(items)
            self.histories[int(session)] = (
                np.asarray([0] * pad + items, dtype=np.int64),
                np.asarray([0] * pad + types, dtype=np.int64),
            )
        label_columns = [f"y_{t}" for t in TASKS]
        # Do not retain all dense columns twice (DataFrame + NumPy array).
        # The frame is used only for IDs/labels during evaluation and early stopping.
        self.frame = source_frame[["session", "aid", *label_columns]].copy()
        self.sessions = self.frame["session"].to_numpy(dtype=np.int64, copy=True)
        self.dense = source_frame[feature_columns].to_numpy(dtype=np.float32, copy=True)
        self.candidates = np.asarray([vocab.encode(a) for a in source_frame["aid"]], dtype=np.int64)
        self.labels = self.frame[label_columns].to_numpy(dtype=np.float32, copy=True)

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        session = int(self.sessions[idx])
        history_items, history_types = self.histories[session]
        return {
            "candidate": torch.tensor(self.candidates[idx], dtype=torch.long),
            "history_items": torch.from_numpy(history_items.copy()),
            "history_types": torch.from_numpy(history_types.copy()),
            "dense": torch.from_numpy(self.dense[idx].copy()),
            "labels": torch.from_numpy(self.labels[idx].copy()),
            "row_idx": torch.tensor(idx, dtype=torch.long),
        }


class SessionRankingDataset(Dataset):
    """Group candidate rows by session for request-level ranking models.

    The flat ``RankingDataset`` is retained for the DIN baseline.  The
    request-level ranker receives one session per sample so that history is
    encoded once and all candidates are scored in parallel.
    """

    is_grouped = True

    def __init__(
        self,
        frame: pd.DataFrame,
        history: pd.DataFrame,
        feature_columns: list[str],
        vocab: ItemVocab,
        max_history_len: int = 50,
    ) -> None:
        if max_history_len < 1:
            raise ValueError("max_history_len must be >= 1")
        if frame.duplicated(["session", "aid"]).any():
            raise ValueError("Candidate rows must be unique per (session, aid)")
        source_frame = frame.reset_index(drop=True)
        self.feature_columns = feature_columns
        self.vocab = vocab
        self.max_history_len = max_history_len
        self.histories: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        sort_cols = ["session", "ts"] + (["_event_order"] if "_event_order" in history.columns else [])
        for session, group in history.sort_values(sort_cols, kind="stable").groupby("session", sort=False):
            items = [vocab.encode(a) for a in group["aid"].tolist()][-max_history_len:]
            types = [TYPE_TO_ID[t] for t in group["type"].tolist()][-max_history_len:]
            timestamps = group["ts"].to_numpy(dtype=np.int64)
            # Compute gaps on observed events before truncating. The first
            # retained event can use its preceding observed event's gap;
            # no future suffix or session-end label enters this calculation.
            gaps = np.diff(timestamps, prepend=timestamps[0])[-max_history_len:]
            pad = max_history_len - len(items)
            self.histories[int(session)] = (
                np.asarray(items + [0] * pad, dtype=np.int64),
                np.asarray(types + [0] * pad, dtype=np.int64),
                np.pad(gaps.astype(np.float32), (0, pad)),
            )

        missing = set(source_frame["session"].astype(int)) - self.histories.keys()
        if missing:
            raise ValueError("Every candidate session must have observed history")

        label_columns = [f"y_{t}" for t in TASKS]
        self.frame = source_frame[["session", "aid", *label_columns]].copy()
        self.sessions = self.frame["session"].to_numpy(dtype=np.int64, copy=True)
        self.dense = source_frame[feature_columns].to_numpy(dtype=np.float32, copy=True)
        self.candidates = np.asarray(
            [vocab.encode(a) for a in source_frame["aid"]],
            dtype=np.int64,
        )
        self.labels = self.frame[label_columns].to_numpy(dtype=np.float32, copy=True)
        # indices avoids materializing a full DataFrame for every session.
        self.groups = list(self.frame.groupby("session", sort=False).indices.values())

    def __len__(self) -> int:
        return len(self.groups)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        row_indices = self.groups[idx]
        session = int(self.sessions[row_indices[0]])
        history_items, history_types, history_time_gaps = self.histories[session]
        return {
            "candidate": torch.from_numpy(self.candidates[row_indices].copy()),
            "history_items": torch.from_numpy(history_items.copy()),
            "history_types": torch.from_numpy(history_types.copy()),
            "history_time_gaps": torch.from_numpy(history_time_gaps.copy()),
            "dense": torch.from_numpy(self.dense[row_indices].copy()),
            "labels": torch.from_numpy(self.labels[row_indices].copy()),
            "row_idx": torch.from_numpy(row_indices.copy()),
        }


def session_ranking_collate(batch: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    """Pad variable candidate counts while preserving flat row indices."""

    if not batch:
        raise ValueError("batch must not be empty")
    batch_size = len(batch)
    max_candidates = max(int(row["candidate"].numel()) for row in batch)
    dense_dim = int(batch[0]["dense"].size(-1))
    label_dim = int(batch[0]["labels"].size(-1))
    history_items = torch.stack([row["history_items"] for row in batch], dim=0)
    history_types = torch.stack([row["history_types"] for row in batch], dim=0)
    history_time_gaps = torch.stack([row["history_time_gaps"] for row in batch], dim=0)
    candidates = torch.zeros(batch_size, max_candidates, dtype=torch.long)
    dense = torch.zeros(batch_size, max_candidates, dense_dim, dtype=torch.float32)
    labels = torch.zeros(batch_size, max_candidates, label_dim, dtype=torch.float32)
    row_indices = torch.full(
        (batch_size, max_candidates),
        -1,
        dtype=torch.long,
    )
    candidate_mask = torch.zeros(batch_size, max_candidates, dtype=torch.bool)
    for i, row in enumerate(batch):
        count = int(row["candidate"].numel())
        candidates[i, :count] = row["candidate"]
        dense[i, :count] = row["dense"]
        labels[i, :count] = row["labels"]
        row_indices[i, :count] = row["row_idx"]
        candidate_mask[i, :count] = True
    return {
        "candidate": candidates,
        "history_items": history_items,
        "history_types": history_types,
        "history_time_gaps": history_time_gaps,
        "dense": dense,
        "labels": labels,
        "row_idx": row_indices,
        "candidate_mask": candidate_mask,
    }


def downsample_negatives(
    frame: pd.DataFrame,
    ratio: int = 10,
    seed: int = 2026,
    min_negatives_per_session: int = 2,
) -> pd.DataFrame:
    """Session-aware negative sampling.

    Keep every observed positive and sample negatives within each session so a
    few long sessions cannot dominate the final ranker. Sessions with no
    positives still retain a small number of negatives.
    """
    if frame.empty:
        return frame.reset_index(drop=True)
    rng = np.random.default_rng(seed)
    parts: list[pd.DataFrame] = []
    for _, group in frame.groupby("session", sort=False):
        positives = group[group["y_any"] == 1]
        negatives = group[group["y_any"] == 0]
        if negatives.empty:
            parts.append(group)
            continue
        target = max(len(positives) * ratio, min_negatives_per_session)
        n = min(len(negatives), max(int(target), 1))
        if n < len(negatives):
            # Derive an independent deterministic seed for each session.
            local_seed = int(rng.integers(0, np.iinfo(np.int32).max))
            negatives = negatives.sample(n=n, random_state=local_seed)
        parts.append(pd.concat([positives, negatives], ignore_index=True))
    out = pd.concat(parts, ignore_index=True)
    return out.sample(frac=1.0, random_state=seed).reset_index(drop=True)
