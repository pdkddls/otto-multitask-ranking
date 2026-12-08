from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import load_config
from src.data.otto import load_otto_events
from src.pipeline import run_pipeline
from src.training.artifacts import save_training_artifacts


def _save_prediction_table(frame, parquet_path: Path) -> Path:
    """Prefer Parquet; fall back to CSV with a clear notice if no engine exists."""
    try:
        frame.to_parquet(parquet_path, index=False)
        return parquet_path
    except (ImportError, ModuleNotFoundError) as exc:
        csv_path = parquet_path.with_suffix(".csv")
        frame.to_csv(csv_path, index=False)
        print(
            f"Warning: Parquet engine unavailable ({exc}). Saved predictions as {csv_path.name} instead.",
            file=sys.stderr,
        )
        return csv_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "configs" / "request_unified.yaml"))
    parser.add_argument("--data", default=None, help="Override data.path")
    parser.add_argument("--output", default=str(ROOT / "artifacts"))
    parser.add_argument("--max-sessions", type=int, default=None, help="Override data.max_sessions")
    args = parser.parse_args()
    cfg = load_config(args.config)
    if args.data:
        cfg["data"]["path"] = args.data
    if args.max_sessions is not None:
        cfg["data"]["max_sessions"] = args.max_sessions
    events = load_otto_events(
        cfg["data"]["path"],
        cfg["data"].get("format"),
        cfg["data"].get("max_sessions"),
    )
    result = run_pipeline(events, cfg)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    _save_prediction_table(result.predictions, out / "full_test_predictions.parquet")
    _save_prediction_table(result.validation_predictions, out / "full_validation_predictions.parquet")
    with (out / "full_metrics.json").open("w", encoding="utf-8") as f:
        json.dump(result.metrics, f, ensure_ascii=False, indent=2)
    with (out / "full_split_stats.json").open("w", encoding="utf-8") as f:
        json.dump(result.split_stats, f, ensure_ascii=False, indent=2)
    save_training_artifacts(result, cfg, out, "full")
    print(json.dumps({"split_stats": result.split_stats, "metrics": result.metrics}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
