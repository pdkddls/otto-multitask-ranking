#!/usr/bin/env bash
set -euo pipefail
# Run from project root on AutoDL. Data may be supplied manually or downloaded with Kaggle API.

mkdir -p data/otto data

# AutoDL images usually ship a CUDA-matched PyTorch build. Do not let a generic
# requirements install silently replace that build with another wheel.
if ! python - <<'PY'
import sys
try:
    import torch
except Exception as exc:
    print(f"Cannot import the existing PyTorch build: {exc}", file=sys.stderr)
    sys.exit(1)
print(f"Existing PyTorch: {torch.__version__}; CUDA available: {torch.cuda.is_available()}")
if not torch.cuda.is_available():
    print("CUDA is not available. Check that an AutoDL GPU instance and a CUDA-enabled PyTorch image are active.", file=sys.stderr)
    sys.exit(1)
PY
then
  echo "PyTorch/CUDA check failed. Keep the AutoDL-provided CUDA build; repair the environment before training." >&2
  exit 3
fi

grep -viE '^[[:space:]]*torch([<>=!~].*)?$' requirements.txt > /tmp/otto-requirements-no-torch.txt
python -m pip install -r /tmp/otto-requirements-no-torch.txt

# Accept a manually uploaded data/train.jsonl as well as data/otto/train.jsonl.
if [[ ! -s data/otto/train.jsonl && -s data/train.jsonl ]]; then
  ln -s ../train.jsonl data/otto/train.jsonl
fi

# If the 400K sample was uploaded directly, no Kaggle credentials/raw file are needed.
if [[ ! -s data/train_sample_400000.jsonl ]]; then
  if [[ ! -s data/otto/train.jsonl ]]; then
    if [[ ! -s "$HOME/.kaggle/kaggle.json" ]]; then
      echo "No OTTO train.jsonl or 400K sample found. Upload train.jsonl manually or configure ~/.kaggle/kaggle.json for automatic download." >&2
      exit 2
    fi
    bash scripts/download_otto.sh
  fi
  python scripts/sample_otto_sessions.py \
    --input data/otto/train.jsonl \
    --output data/train_sample_400000.jsonl \
    --sessions 400000 --seed 2026
fi

python scripts/verify_real_data.py --data data/train_sample_400000.jsonl --max-sessions 10000
echo "Prepared data/train_sample_400000.jsonl. Smoke-test configs/request_unified.yaml with --max-sessions 2000, then compare configs/din_ple_baseline.yaml and configs/request_unified.yaml."
