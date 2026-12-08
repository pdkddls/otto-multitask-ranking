from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from src.pipeline import PipelineArtifacts


def save_training_artifacts(
    result: PipelineArtifacts,
    cfg: dict[str, Any],
    output_dir: str | Path,
    prefix: str,
) -> None:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "checkpoint_format_version": 2,
            "model_state_dict": result.model.state_dict(),
            "model_config": cfg["model"],
            "num_items": result.vocab.size,
            "dense_dim": len(result.feature_columns),
            "feature_columns": result.feature_columns,
            "model_class": type(result.model).__name__,
            "ranking_score": "raw_task_logit",
            "ranking_tie_break": "aid_ascending",
            "history_padding_side": (
                "right" if cfg["model"].get("backbone") == "request_unified" else "left"
            ),
            "history_time_encoding": getattr(result.model, "history_time_encoding", None),
        },
        out / f"{prefix}_model.pt",
    )
    with (out / f"{prefix}_vocab.json").open("w", encoding="utf-8") as f:
        json.dump({str(k): v for k, v in result.vocab.aid_to_idx.items()}, f)
    np.savez(
        out / f"{prefix}_scaler.npz",
        mean=result.scaler.mean_,
        scale=result.scaler.scale_,
        var=result.scaler.var_,
        feature_columns=np.asarray(result.feature_columns, dtype=str),
    )
    with (out / f"{prefix}_training.json").open("w", encoding="utf-8") as f:
        json.dump(result.train_info, f, ensure_ascii=False, indent=2, allow_nan=True)
