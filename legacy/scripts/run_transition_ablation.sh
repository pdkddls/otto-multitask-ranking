#!/usr/bin/env bash
set -euo pipefail
# Run from project root after creating data/train_sample_400000.jsonl.
python scripts/run_full.py --config configs/full_no_transition.yaml --output artifacts/without_transition
python scripts/run_full.py --config configs/full.yaml --output artifacts/with_transition
python - <<'PY2'
import json
from pathlib import Path
for name in ("without_transition", "with_transition"):
    path = Path("artifacts") / name / "full_metrics.json"
    if not path.exists():
        raise SystemExit(f"Missing expected metrics: {path}")
    metrics = json.loads(path.read_text(encoding="utf-8"))
    # Use Validation for the ablation decision. Test metrics are saved in JSON
    # but deliberately not printed as a model-selection target.
    print(name, "val_weighted_recall@20=", metrics.get("val_weighted_recall@20"))
PY2
