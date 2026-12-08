from __future__ import annotations

from collections import defaultdict

import pandas as pd

from .common import score_to_frame, session_sequences, topk_dict


class Word2VecRecall:
    """Optional semantic item recall. Falls back to an empty channel if gensim is unavailable."""

    def __init__(self, vector_size: int = 32, window: int = 10, epochs: int = 5, seed: int = 2026) -> None:
        self.vector_size = vector_size
        self.window = window
        self.epochs = epochs
        self.seed = seed
        self.model = None

    def fit(self, events: pd.DataFrame) -> "Word2VecRecall":
        try:
            from gensim.models import Word2Vec
        except Exception:
            self.model = None
            return self
        sentences = [[str(aid) for aid in aids] for aids in session_sequences(events).values()]
        self.model = Word2Vec(
            sentences=sentences,
            vector_size=self.vector_size,
            window=self.window,
            min_count=1,
            workers=1,
            sg=1,
            negative=8,
            epochs=self.epochs,
            seed=self.seed,
        )
        return self

    def recall(self, events: pd.DataFrame, topk: int = 80) -> pd.DataFrame:
        scores: dict[int, dict[int, float]] = {}
        for session, aids in session_sequences(events).items():
            item_scores: dict[int, float] = defaultdict(float)
            if self.model is not None:
                for rank, aid in enumerate(reversed(aids[-10:]), start=1):
                    key = str(aid)
                    if key not in self.model.wv:
                        continue
                    for cand, sim in self.model.wv.most_similar(key, topn=min(topk, len(self.model.wv) - 1)):
                        item_scores[int(cand)] += float(sim) / rank
            scores[session] = topk_dict(dict(item_scores), topk)
        return score_to_frame(scores, "w2v")
