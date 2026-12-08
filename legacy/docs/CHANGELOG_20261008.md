# Changelog 2026-10-08

- Normalize real OTTO millisecond timestamps to seconds.
- Add leakage-safe global temporal Train/Validation/Test split.
- Replace random retrieval OOF with expanding-window time-aware OOF.
- Add out-of-sample rough-ranker scoring for deep-ranker training.
- Default rough rank to three task-specific LambdaRank models + candidate union.
- Remove positive injection from the main pipeline.
- Build item vocabulary only from training-side data; reserve PAD=0 and OOV=1.
- Add session-aware negative sampling.
- Preserve feature columns for empty recall channels.
- Make LightGBM failure explicit instead of silently changing algorithms.
- Separate Validation predictions from final Test predictions.
- Add NDCG@20, MRR@20, PR-AUC diagnostics and OOV diagnostics.
- Make `compare_models.py` work with real OTTO configs/data.
- Strengthen `verify_real_data.py` with temporal split and label-count checks.
- Add 5 new temporal/robustness tests; total test count is now 11.
