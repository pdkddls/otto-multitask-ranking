from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import load_config
from src.data.synthetic import generate_synthetic_events
from src.data.otto import temporal_session_split
from src.evaluation.metrics import task_ranking_column
from src.pipeline import run_pipeline
from src.training.artifacts import save_training_artifacts


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "configs" / "request_unified.yaml"))
    parser.add_argument("--output", default=str(ROOT / "artifacts" / "request_demo"))
    parser.add_argument("--sessions", type=int, default=None, help="Synthetic session count; does not change model size")
    parser.add_argument("--items", type=int, default=None, help="Synthetic catalog size")
    parser.add_argument("--epochs", type=int, default=None, help="Override epochs for a software smoke test")
    args = parser.parse_args()
    cfg = load_config(args.config)
    dcfg = cfg["data"]
    is_real_config = str(dcfg.get("source", "synthetic")).lower() != "synthetic"
    num_sessions = args.sessions if args.sessions is not None else int(dcfg.get("num_sessions", 120))
    num_items = args.items if args.items is not None else int(dcfg.get("num_items", 100))
    # A real-data model config is reusable for an explicitly synthetic demo.
    # Only the data source and duration change; the final architecture stays fixed.
    dcfg.update({"source": "synthetic", "num_sessions": num_sessions, "num_items": num_items,
                 "min_events": int(dcfg.get("min_events", 6)), "max_events": int(dcfg.get("max_events", 12))})
    for key in ("path", "format", "max_sessions"):
        dcfg.pop(key, None)
    if args.epochs is not None:
        cfg["training"]["epochs"] = args.epochs
    elif is_real_config:
        cfg["training"]["epochs"] = 2
    events = generate_synthetic_events(
        num_sessions=dcfg["num_sessions"],
        num_items=dcfg["num_items"],
        min_events=dcfg["min_events"],
        max_events=dcfg["max_events"],
        seed=cfg["seed"],
    )
    started = time.perf_counter()
    result = run_pipeline(events, cfg)
    elapsed = time.perf_counter() - started
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    result.predictions.to_csv(out / "demo_test_predictions.csv", index=False)
    result.validation_predictions.to_csv(out / "demo_validation_predictions.csv", index=False)
    with (out / "demo_metrics.json").open("w", encoding="utf-8") as f:
        json.dump(result.metrics, f, ensure_ascii=False, indent=2)
    save_training_artifacts(result, cfg, out, "demo")
    example = None
    if not result.predictions.empty:
        session = int(result.predictions["session"].iloc[0])
        history, _ = temporal_session_split(
            events[events["session"] == session], dcfg["holdout_fraction"], dcfg.get("min_history", 2)
        )
        candidates = result.predictions[result.predictions["session"] == session]
        example = {
            "session": session,
            "observed_history": history[["aid", "type"]].to_dict("records"),
            "candidate_count": len(candidates),
            "top5_by_task": {
                task: candidates.sort_values(
                    [task_ranking_column(candidates, task), "aid"], ascending=[False, True], kind="stable",
                )["aid"].head(5).astype(int).tolist()
                for task in ("clicks", "carts", "orders")
            },
        }
    summary = {
        "synthetic_only": True,
        "note": "Software demonstration only; metrics and weights are not real OTTO results or a production model.",
        "model_class": type(result.model).__name__,
        "model_config": cfg["model"],
        "input_sessions": num_sessions,
        "events": len(events),
        "train_candidate_rows": result.train_info["train_candidate_rows_for_deep"],
        "validation_rows": len(result.validation_predictions),
        "test_rows": len(result.predictions),
        "feature_count": len(result.feature_columns),
        "device": result.train_info["device"],
        "elapsed_seconds": elapsed,
        "epochs_completed": len(result.train_info["history"]),
        "total_parameters": result.train_info["total_parameters"],
        "non_embedding_parameters": result.train_info["non_embedding_parameters"],
        "split_stats": result.split_stats,
        "example": example,
        "metrics": result.metrics,
    }
    (out / "demo_run_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
