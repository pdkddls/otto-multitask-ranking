# Validation report

## Completed in the packaging environment

- Parsed all 41 Python source/test files with `ast.parse` successfully.
- Parsed `demo.yaml`, `full.yaml`, `din_cross_ple.yaml`, `din_strategy_gate.yaml`, `din_fm_interaction.yaml`, `strategy_aware_din_ple.yaml`, `llm_style_unified.yaml`, `llm_style_unified_small.yaml`, `llm_style_unified_medium.yaml` and `mtgr_rankmixer.yaml` successfully.
- Ran a pandas feature smoke check: 35 dense features with cross features, 13 after the controlled ablation, and no NaN values.
- Checked the archive contents and SHA-256 after packaging.

## Architecture decision

The strong DIN comparison is `configs/strategy_aware_din_ple.yaml`: it keeps
the DIN+PLE backbone, enables causal candidate cross features, and adds an
explicit recall-strategy gate plus second-order FM interaction branch.
`configs/din_cross_ple.yaml` remains the safer feature-only comparison.

`configs/llm_style_unified*.yaml` adds the experimental LLM-style unified
Transformer backbone. It is the frontier project configuration, but its gains
must be demonstrated with the small/medium scaling comparison.
`configs/mtgr_rankmixer.yaml` remains an explicitly experimental branch because
the current one-row-per-candidate dataset does not reproduce the user-level
candidate aggregation and request-level caching assumptions of the papers.

## Not run here

The packaging environment does not contain `torch` or `pytest`, so the PyTorch forward test and end-to-end training smoke test were not executable here. Run the existing project test command in the AutoDL environment after installing the listed requirements:

```bash
python -m compileall -q src scripts
pytest -q
python scripts/run_full.py --config configs/mtgr_rankmixer.yaml --output artifacts/mtgr_rankmixer
```

The archive does not claim a metric improvement until the improved configuration is trained against the frozen baseline on the same data split and seed.
