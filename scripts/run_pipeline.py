"""CLI entry point for the v2 OTTO cascade pipeline."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import apply_overrides, load_config
from src.data.otto import load_events
from src.data.synthetic import generate_synthetic_events
from src.pipeline import run_cascade
from src.utils import setup_logging


def main() -> None:
    parser = argparse.ArgumentParser(description="Run OTTO v2 cascade (Recall -> Pre-rank -> Rank).")
    parser.add_argument("--config", default=str(ROOT / "configs" / "v2_smoke.yaml"))
    parser.add_argument("--output", default=str(ROOT / "artifacts" / "v2_run"))
    parser.add_argument("--data", default=None, help="Override data.path")
    parser.add_argument("--max-sessions", type=int, default=None, help="Optional session cap when loading data")
    parser.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        help="Override config key, e.g. --set pre_rank.distill.enabled=false",
    )
    args = parser.parse_args()

    setup_logging()
    cfg = apply_overrides(load_config(args.config), args.overrides)
    if args.data:
        cfg.setdefault("data", {})["source"] = "file"
        cfg["data"]["path"] = args.data

    dcfg = cfg["data"]
    if args.max_sessions is not None:
        dcfg["max_sessions"] = int(args.max_sessions)
    if dcfg.get("source") == "synthetic":
        events = generate_synthetic_events(**dcfg.get("synthetic", {}), seed=int(cfg.get("seed", 2026)))
    else:
        events = load_events(dcfg["path"], max_sessions=dcfg.get("max_sessions"))

    result = run_cascade(events, cfg, args.output)
    print(json.dumps(result.metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
