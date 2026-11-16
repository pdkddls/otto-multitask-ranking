#!/usr/bin/env bash
set -euo pipefail
# Requires Kaggle API credentials only when the training file is not already present.
mkdir -p data/otto
if [[ ! -s data/otto/train.jsonl ]]; then
  if [[ ! -s "$HOME/.kaggle/kaggle.json" ]]; then
    echo "Missing Kaggle API credentials at $HOME/.kaggle/kaggle.json" >&2
    exit 2
  fi
  python -m pip install --upgrade kaggle
  kaggle competitions download -c otto-recommender-system -p data/otto
  archive="data/otto/otto-recommender-system.zip"
  test -s "$archive"
  unzip -t "$archive" >/dev/null
  # The current training pipeline evaluates on temporal holdouts carved from
  # train.jsonl. Avoid extracting the large unlabeled competition test file.
  train_entry="$(unzip -Z1 "$archive" | grep -E '(^|/)train\.jsonl$' | head -n 1 || true)"
  if [[ -n "$train_entry" ]]; then
    unzip -p "$archive" "$train_entry" > data/otto/train.jsonl.tmp
    test -s data/otto/train.jsonl.tmp
    mv data/otto/train.jsonl.tmp data/otto/train.jsonl
    sample_entry="$(unzip -Z1 "$archive" | grep -E '(^|/)sample_submission\.csv$' | head -n 1 || true)"
    if [[ -n "$sample_entry" ]]; then
      unzip -p "$archive" "$sample_entry" > data/otto/sample_submission.csv
    fi
    rm -f "$archive"
  else
    # Defensive fallback if Kaggle changes the archive layout.
    unzip -o "$archive" -d data/otto
    test -s data/otto/train.jsonl
    rm -f "$archive"
  fi
else
  echo "Found data/otto/train.jsonl; skipping download."
fi
test -s data/otto/train.jsonl
printf 'OTTO training data ready at data/otto/train.jsonl\n'
