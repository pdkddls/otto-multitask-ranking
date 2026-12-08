# 2026-10-26

## 6.3–6.5 精排改进

- Added `mtgr_rankmixer` as an optional DIN+PLE backbone.
- Added causal session × candidate cross features for click/cart/order behavior, recency and item-relative rates.
- Added GroupLayerNorm, unified history/candidate/context tokenization, token mixing and grouped Per-Token FFN layers.
- Added `configs/mtgr_rankmixer.yaml` and a controlled `model.use_cross_features` ablation switch.
- Kept the original `din` backbone and all temporal OOF safeguards unchanged.
- Added a forward-shape unit test for the new backbone.
- Audit revision: made `configs/din_cross_ple.yaml` the recommended configuration; `mtgr_rankmixer` is explicitly experimental until a controlled ablation validates it.
- Added `strategy_aware_din_ple.yaml`: recall-source gating and explicit second-order FM interaction over candidate, interest, strategy and dense fields.
- Added `llm_style_unified.yaml` plus small/medium scaling configs: unified history/candidate/strategy tokens, causal Transformer blocks, grouped normalization and SwiGLU FFNs.
