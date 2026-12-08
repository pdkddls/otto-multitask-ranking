# Project Check Report — OTTO latest package

This report describes source-level changes and local synthetic/unit-test verification only. No real OTTO data is bundled, so no real-data metric is claimed.

- Main dataset: OTTO.
- Retrieval: History, Covisitation, ItemCF, Word2Vec, Popularity, Transition.
- Coarse ranking: task-specific LightGBM LambdaRank, grouped by session.
- Final ranker: DIN + configurable Shared-Bottom/MMoE/PLE.
- Split: session-end temporal assignment; validation/test queries must have observed prefix ending at/after their split boundary.
- Early stopping: validation Weighted Recall@20 by default.
- Historical E1–E5 results are documented in `EXPERIMENTS.md` but were not reproduced by this code revision.

Local build checks completed for this package:

- `python -m compileall -q src scripts tests`: passed.
- `pytest -q`: 15 passed.
- `python scripts/run_demo.py`: synthetic end-to-end passed.
- `scripts/compare_models.py` on a tiny synthetic config: Shared-Bottom/MMoE/PLE paths passed.
- Shell syntax checks for download/setup/ablation scripts: passed.

Real OTTO execution has **not** been run in this environment because the actual OTTO CSV/JSONL data is not present. Validate real data with `scripts/verify_real_data.py` and run `configs/real_smoke.yaml` on AutoDL before the 400K profile.

## Post-audit fixes (2026-10-17)

- `configs/real_smoke.yaml` now uses the reservoir sample so its first 10K rows span the source time distribution; smoke training is reduced to 30 trees and 2 OOF folds to keep the diagnostic run bounded.
- Candidate feature tables use compact numeric dtypes; `RankingDataset` stores dense features once in NumPy and keeps only IDs/labels in its metadata frame.
- Full profiles no longer retain an extra concatenated candidate artifact. The demo profile keeps it for inspection.
- Validation/test candidate generation is sequential and large temporary event/candidate frames are released as soon as possible.
- AutoDL preparation avoids overwriting CUDA-matched PyTorch and the download helper removes the archive after extracting the required train file.
- Model architecture comparison reports validation metrics only.

- Rough-ranker OOF now filters prior candidate sessions by `session_end < current_fold_start`, preventing overlapping long sessions from leaking labels into later fold scores.
- Added bounded LightGBM CPU parallelism (`n_jobs=4` default) to avoid uncontrolled thread overhead; smoke configs use fewer trees/folds.
- `run_full.py` falls back to CSV prediction files if a Parquet engine is unavailable.
- AutoDL setup supports either a manually uploaded raw/sample file or Kaggle API download; the raw file is symlinked rather than duplicated when uploaded at `data/train.jsonl`.
