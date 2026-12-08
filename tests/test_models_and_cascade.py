from __future__ import annotations

from pathlib import Path

import torch

from src.config import load_config
from src.data.synthetic import generate_synthetic_events
from src.pipeline import run_cascade
from src.prerank.cold import COLDPreRankNet, listwise_multitask_loss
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

    # Funnel upper-bound invariants on untouched test split.
    assert m["test_recall_weighted_coverage@20"] >= m["test_prerank_weighted_coverage@20"] - 1e-9
    assert m["test_prerank_weighted_coverage@20"] >= m["test_final_weighted_recall@20"] - 1e-9
    assert m["test_final_weighted_recall@20"] > 0.0
    # Both random (Kaggle) and fraction (legacy v1) protocols reported.
    assert "test_fraction_final_weighted_recall@20" in m
    # RankFlow distillation metrics recorded.
    assert "test_prerank_distilled_weighted_recall@20" in m
    # Artifacts saved.
    assert (tmp_path / "out" / "metrics.json").exists()
    assert (tmp_path / "out" / "test_predictions.parquet").exists()
