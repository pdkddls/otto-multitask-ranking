from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import load_config
from src.data.otto import load_otto_events
from src.data.synthetic import generate_synthetic_events
from src.pipeline import run_pipeline


def _load_events(cfg: dict, data_override: str | None, max_sessions: int | None):
    dcfg = cfg["data"]
    if str(dcfg.get("source", "synthetic")).lower() == "synthetic":
        return generate_synthetic_events(
            dcfg["num_sessions"],
            dcfg["num_items"],
            dcfg["min_events"],
            dcfg["max_events"],
            cfg["seed"],
        )
    path = data_override or dcfg["path"]
    limit = max_sessions if max_sessions is not None else dcfg.get("max_sessions")
    return load_otto_events(path, dcfg.get("format"), limit)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare Shared-Bottom, MMoE and PLE on the same split.")
    parser.add_argument("--config", default=str(ROOT / "configs" / "demo.yaml"))
    parser.add_argument("--data", default=None, help="Override data.path for real OTTO")
    parser.add_argument("--max-sessions", type=int, default=None)
    parser.add_argument("--output", default=None, help="Optional JSON output path")
    args = parser.parse_args()

    base = load_config(args.config)
    events = _load_events(base, args.data, args.max_sessions)
    results = {}
    for architecture in ("shared_bottom", "mmoe", "din_ple"):
        cfg = json.loads(json.dumps(base))
        cfg["model"]["name"] = architecture
        result = run_pipeline(events, cfg)
        # Architecture selection must use validation only. Do not surface test
        # metrics from this model-selection utility; evaluate the frozen choice
        # once with run_full.py after configuration is locked.
        results[architecture] = {
            key: value for key, value in result.metrics.items()
            if key.startswith("val_")
        }

    results["_note"] = {
        "selection": "Use validation metrics only to compare architectures.",
        "heldout_evaluation": "Test metrics are intentionally omitted from this model-selection report."
    }
    payload = json.dumps(results, ensure_ascii=False, indent=2)
    if args.output:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(payload, encoding="utf-8")
    print(payload)


if __name__ == "__main__":
    main()
