#!/usr/bin/env bash
set -euo pipefail
# Run from project root on an AutoDL GPU instance.
# Keeps the image's CUDA PyTorch build intact and converts OTTO train.jsonl once to parquet.

mkdir -p data/otto

python - <<'PY'
import sys, torch
print(f"PyTorch: {torch.__version__} | CUDA: {torch.cuda.is_available()}")
if not torch.cuda.is_available():
    print("WARNING: CUDA is not available; SASRec and HSTU will be slow on CPU.", file=sys.stderr)
PY

grep -viE '^[[:space:]]*torch([<>=!~].*)?$' requirements.txt > /tmp/otto-req-no-torch.txt
python -m pip install -r /tmp/otto-req-no-torch.txt

if [[ ! -s data/otto_train.parquet ]]; then
  if [[ ! -s data/otto/train.jsonl && -s data/train.jsonl ]]; then
    ln -s ../train.jsonl data/otto/train.jsonl
  fi
  if [[ ! -s data/otto/train.jsonl ]]; then
    bash scripts/download_otto.sh
  fi
  python scripts/prepare_otto.py --input data/otto/train.jsonl --output data/otto_train.parquet
fi

echo "Ready! Run smoke test first:"
echo "  python scripts/run_pipeline.py --config configs/v2_smoke.yaml --output artifacts/smoke"
echo "Then run full OTTO:"
echo "  python scripts/run_pipeline.py --config configs/v2_full.yaml --output artifacts/full_v2"
