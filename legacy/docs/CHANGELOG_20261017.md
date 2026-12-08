# Changelog — 2026-10-17

- Added behavior-type-specific TransitionRecall.
- Added transition candidate channel to RecallBundle.
- Updated full profile to 400K sample and the user's reported final configuration.
- Changed chronological split to session-end quantiles and added prediction-prefix cut checks for validation/test.
- Added weighted Recall@20 validation early stopping.
- Added popularity baseline and AutoDL preparation script.
- Added transition tests and updated documentation with explicit historical-result caveats.
- Preserved deterministic source order for same-second events, and added a regression test for click→cart direction.
- Added a transition-off ablation config/script; the script prints Validation metric for selection and avoids encouraging Test-based model choice.

- Post-audit: fixed a temporal leak in rough-ranker OOF training by requiring prior session labels to be fully observed before each fold's query start.
- Post-audit: reduced candidate-table RAM using float32/int32 downcasting, compact RankingDataset metadata, sequential validation/test candidate generation, and optional candidate artifact retention.
- Post-audit: AutoDL preparation preserves the preinstalled CUDA PyTorch, accepts manual data upload or Kaggle download, samples before temporal smoke verification, and uses bounded LightGBM threads.
- Post-audit: model comparison reports validation metrics only; run_full saves CSV predictions if Parquet support is absent.
