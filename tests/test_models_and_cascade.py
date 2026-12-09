from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl
import torch

from src.config import load_config
from src.data.split import QuerySet
from src.data.synthetic import generate_synthetic_events
from src.pipeline import _split_train_and_distill, run_cascade
from src.prerank.cold import COLDPreRankNet, COLDPreRanker, listwise_multitask_loss
from src.ranking.hstu_ranker import HSTURequestRankerNet


def test_hstu_strict_causal_history_and_gradients() -> None:
    torch.manual_seed(0)
    model = HSTURequestRankerNet(
        num_items=50,
        dense_dim=8,
        embedding_dim=16,
        model_dim=32,
        num_heads=4,
        history_layers=2,
        cross_layers=1,
        list_layers=1,
        history_max_len=10,
        num_time_buckets=8,
        dropout=0.0,
    )
    model.eval()
    h_items = torch.tensor([[2, 5, 8, 12, 0], [3, 7, 9, 0, 0]], dtype=torch.long)
    h_types = torch.tensor([[1, 1, 2, 3, 0], [1, 2, 1, 0, 0]], dtype=torch.long)
    h_ts = torch.tensor([[0, 10, 60, 400, 0], [0, 30, 120, 0, 0]], dtype=torch.long)

    h1, _ = model.encode_history(h_items, h_types, h_ts)
    # Perturb the last valid event (index 3 in row 0); positions 0..2 must remain bit-identical.
    h_items_mod = h_items.clone()
    h_items_mod[0, 3] = 25
    h_ts_mod = h_ts.clone()
    h_ts_mod[0, 3] = 9999
    h2, _ = model.encode_history(h_items_mod, h_types, h_ts_mod)
    assert torch.allclose(h1[0, :3], h2[0, :3], atol=1e-6)
    assert not torch.allclose(h1[0, 3], h2[0, 3], atol=1e-5)

    # Full forward + listwise backward check.
    model.train()
    cands = torch.tensor([[2, 5, 9, 0], [3, 7, 11, 15]], dtype=torch.long)
    dense = torch.randn(2, 4, 8)
    cmask = cands.ne(0)
    labels = torch.tensor(
        [
            [[1, 0, 0], [0, 1, 0], [0, 0, 0], [0, 0, 0]],
            [[0, 0, 0], [1, 1, 1], [0, 0, 0], [0, 0, 0]],
        ],
        dtype=torch.float32,
    )
    logits = model(cands, dense, cmask, h_items, h_types, h_ts)
    assert logits.shape == (2, 4, 3)
    loss = listwise_multitask_loss(logits, labels, cmask)
    assert torch.isfinite(loss)
    loss.backward()
    for name, p in model.named_parameters():
        if p.requires_grad and p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"Non-finite grad in {name}"


def test_hstu_cgc_isolation_and_detached_cart_to_order_residual() -> None:
    torch.manual_seed(1)
    model = HSTURequestRankerNet(
        num_items=30,
        dense_dim=6,
        embedding_dim=8,
        model_dim=16,
        num_heads=2,
        history_layers=1,
        cross_layers=1,
        list_layers=1,
        history_max_len=6,
        num_time_buckets=8,
        num_shared_experts=2,
        num_task_experts=2,
        dropout=0.0,
    )
    h_items = torch.tensor([[2, 4, 6, 0]], dtype=torch.long)
    h_types = torch.tensor([[1, 2, 1, 0]], dtype=torch.long)
    h_ts = torch.tensor([[0, 10, 20, 0]], dtype=torch.long)
    cands = torch.tensor([[2, 4, 8]], dtype=torch.long)
    dense = torch.randn(1, 3, 6)
    cmask = cands.ne(0)

    logits = model(cands, dense, cmask, h_items, h_types, h_ts)
    # Backpropagate ONLY from the orders head: carts/clicks task-specific experts must get zero grad.
    model.zero_grad()
    logits[:, :, 2].sum().backward()

    for task in ("clicks", "carts"):
        for p in model.cgc.task_experts[task].parameters():
            assert p.grad is None or torch.all(p.grad == 0), f"Orders gradient leaked into {task} expert!"
        for p in model.cgc.task_gates[task].parameters():
            assert p.grad is None or torch.all(p.grad == 0), f"Orders gradient leaked into {task} gate!"

    # Orders experts, shared experts, and cart->order projection MUST receive non-zero gradient.
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.cgc.task_experts["orders"].parameters())
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.cgc.shared_experts.parameters())
    assert model.cart_to_order_proj.weight.grad is not None and model.cart_to_order_proj.weight.grad.abs().sum() > 0


def test_cold_prerank_loss_handles_all_zero_task_sessions() -> None:
    net = COLDPreRankNet(in_dim=6, hidden_dims=(16, 8), dropout=0.0)
    x = torch.randn(3, 5, 6)
    mask = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 1, 1], [1, 1, 0, 0, 0]], dtype=torch.bool)
    # Task 2 (orders) has zero positives across the entire batch; loss must still be finite.
    y = torch.zeros(3, 5, 3)
    y[0, 1, 0] = 1.0
    y[1, 2, 1] = 1.0
    loss = listwise_multitask_loss(net(x), y, mask)
    assert torch.isfinite(loss) and float(loss.item()) > 0.0

    # Even if ALL 3 tasks have 0 positives in a batch (and under half-precision logits), backward must not crash.
    y_zero = torch.zeros(3, 5, 3)
    loss_zero = listwise_multitask_loss(net(x).half(), y_zero, mask)
    assert torch.isfinite(loss_zero)
    loss_zero.backward()


def test_end_to_end_cascade_smoke(tmp_path: Path) -> None:
    cfg = load_config(Path(__file__).resolve().parents[1] / "configs" / "v2_smoke.yaml")
    cfg["cache_stages"] = True  # Exercise full Parquet cache unload + reload path for 60GB RAM safety
    cfg["data"]["synthetic"]["n_sessions"] = 700
    cfg["data"]["synthetic"]["n_items"] = 180
    cfg["retrieval"]["sasrec"]["epochs"] = 1
    cfg["pre_rank"]["epochs"] = 2
    cfg["pre_rank"]["distill"]["epochs"] = 1
    cfg["ranking"]["lgbm"]["n_estimators"] = 20
    cfg["ranking"]["hstu"]["epochs"] = 2

    events = generate_synthetic_events(**cfg["data"]["synthetic"], seed=cfg["seed"])
    res = run_cascade(events, cfg, tmp_path / "out")
    m = res.metrics

    # Verify 90% main train + 10-15% blind distill holdout split worked.
    assert m["split"]["train"]["main_train_sessions"] > 0
    assert m["split"]["train"]["blind_distill_sessions"] > 0
    # Funnel upper-bound invariants on untouched test split.
    assert m["test_recall_weighted_coverage@20"] >= m["test_prerank_weighted_coverage@20"] - 1e-9
    assert m["test_prerank_weighted_coverage@20"] >= m["test_final_weighted_recall@20"] - 1e-9
    assert m["test_final_weighted_recall@20"] > 0.0
    # Both random (Kaggle) and fraction (legacy v1) protocols reported.
    assert "test_fraction_final_weighted_recall@20" in m
    # RankFlow blind full-space distillation metrics recorded.
    assert "test_prerank_distilled_weighted_recall@20" in m
    # Artifacts saved.
    assert (tmp_path / "out" / "metrics.json").exists()
    assert (tmp_path / "out" / "test_predictions.parquet").exists()
    # Second run on same output dir must cleanly hit Parquet cache and succeed.
    res2 = run_cascade(events, cfg, tmp_path / "out")
    assert abs(res2.metrics["test_final_weighted_recall@20"] - m["test_final_weighted_recall@20"]) < 1e-6


def test_blind_distill_split_disjoint_and_chunked_prerank_score() -> None:
    sids = np.arange(1, 201, dtype=np.int32)
    hist = pl.DataFrame({"session": sids, "aid": sids, "ts": np.arange(200, dtype=np.int64), "type": np.zeros(200, dtype=np.int8)})
    labels = pl.DataFrame(
        {
            "session": sids,
            "aid": sids + 1000,
            "y_clicks": np.ones(200, dtype=np.int8),
            "y_carts": np.zeros(200, dtype=np.int8),
            "y_orders": np.zeros(200, dtype=np.int8),
        }
    )
    qs = QuerySet("train", hist, labels, "random")
    main_qs, dist_qs = _split_train_and_distill(qs, 0.15, seed=2026)
    assert dist_qs is not None
    main_set = set(main_qs.history["session"].to_list())
    dist_set = set(dist_qs.history["session"].to_list())
    assert main_set.isdisjoint(dist_set)
    assert main_set | dist_set == set(sids.tolist())
    assert set(main_qs.labels["session"].to_list()).isdisjoint(set(dist_qs.labels["session"].to_list()))

    same_qs, none_qs = _split_train_and_distill(qs, 0.0, seed=2026)
    assert none_qs is None and same_qs.n_sessions == 200

    # Verify chunked COLDPreRanker.score matches full-array scoring and handles empty frames.
    rng = np.random.default_rng(7)
    n_rows = 30
    frame = pl.DataFrame(
        {
            "session": np.repeat(np.arange(1, 7, dtype=np.int32), 5),
            "aid": np.arange(n_rows, dtype=np.int32),
            "f0": rng.standard_normal(n_rows).astype(np.float32),
            "f1": rng.standard_normal(n_rows).astype(np.float32),
            "y_clicks": (np.arange(n_rows) % 5 == 0).astype(np.int8),
            "y_carts": (np.arange(n_rows) % 5 == 1).astype(np.int8),
            "y_orders": (np.arange(n_rows) % 5 == 2).astype(np.int8),
        }
    )
    pr = COLDPreRanker(["f0", "f1"], {"epochs": 2, "batch_size": 4, "hidden_dims": [8], "use_cuda": False}, seed=7).fit(frame)
    scored = pr.score(frame)
    x_full = (frame.select(["f0", "f1"]).to_numpy().astype(np.float32) - pr.mean) / pr.std
    with torch.no_grad():
        ref = pr.model(torch.from_numpy(x_full)).numpy()
    for i, t in enumerate(("clicks", "carts", "orders")):
        assert np.allclose(scored[f"prerank_{t}"].to_numpy(), ref[:, i], atol=1e-6)

    empty_scored = pr.score(frame.head(0))
    assert empty_scored.height == 0
    assert all(f"prerank_{t}" in empty_scored.columns for t in ("clicks", "carts", "orders"))


def test_pass_prerank_scores_with_blind_distill_enabled(tmp_path: Path) -> None:
    cfg = load_config(Path(__file__).resolve().parents[1] / "configs" / "v2_smoke.yaml")
    cfg["cache_stages"] = False
    cfg["pre_rank"]["pass_scores_to_ranker"] = True
    cfg["pre_rank"]["distill"]["enabled"] = True
    cfg["data"]["synthetic"]["n_sessions"] = 450
    cfg["data"]["synthetic"]["n_items"] = 120
    cfg["retrieval"]["sasrec"]["enabled"] = False
    cfg["pre_rank"]["epochs"] = 1
    cfg["pre_rank"]["distill"]["epochs"] = 1
    cfg["ranking"]["lgbm"]["n_estimators"] = 10
    cfg["ranking"]["hstu"]["epochs"] = 1

    events = generate_synthetic_events(**cfg["data"]["synthetic"], seed=cfg["seed"])
    res = run_cascade(events, cfg, tmp_path / "out_pass")
    assert "test_prerank_distilled_weighted_recall@20" in res.metrics
    assert res.metrics["num_ranker_features"] == res.metrics["num_prerank_features"] + 34
