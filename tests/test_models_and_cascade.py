from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl
import torch

from src.config import load_config
from src.data.split import QuerySet
from src.data.synthetic import generate_synthetic_events
from src.pipeline import _reattach_prerank_scores, _split_train_and_distill, run_cascade
from src.prerank.cold import (
    COLDPreRanker,
    COLDPreRankNet,
    listwise_multitask_loss,
    select_prerank_candidates,
)
from src.ranking.gbdt import _prepare_lgb_group
from src.ranking.hstu_ranker import HSTUBlock, HSTURequestRankerNet
from src.utils import frame_content_hash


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
    # RankFlow blind post-distillation + end-to-end frozen-ranker re-eval recorded.
    assert "test_prerank_distilled_weighted_recall@20" in m
    assert "test_distilled_final_weighted_recall@20" in m
    # Artifacts saved.
    assert (tmp_path / "out" / "metrics.json").exists()
    assert (tmp_path / "out" / "test_predictions.parquet").exists()
    assert (tmp_path / "out" / "test_distilled_predictions.parquet").exists()
    # Second run on same output dir must cleanly hit Parquet cache and succeed identically.
    res2 = run_cascade(events, cfg, tmp_path / "out")
    assert abs(res2.metrics["test_final_weighted_recall@20"] - m["test_final_weighted_recall@20"]) < 1e-6
    assert (
        abs(res2.metrics["test_distilled_final_weighted_recall@20"] - m["test_distilled_final_weighted_recall@20"])
        < 1e-6
    )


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
    # Exercise legacy `enabled: true` migration (remove `mode` key).
    cfg["pre_rank"]["distill"].pop("mode", None)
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
    assert res.metrics["distill_mode"] == "kd"
    assert "test_prerank_distilled_weighted_recall@20" in res.metrics
    assert "test_distilled_final_weighted_recall@20" in res.metrics
    assert res.metrics["num_ranker_features"] == res.metrics["num_prerank_features"] + 36


def test_hstu_fp32_guard_and_ablation_switches() -> None:
    # High-magnitude FP16 input that overflows raw FP16 Q@K^T must remain finite under HSTUBlock's FP32 guard.
    torch.manual_seed(3)
    blk = HSTUBlock(model_dim=16, num_heads=2, max_len=6, num_time_buckets=8, dropout=0.0)
    x = (torch.randn(2, 4, 16) * 500.0).half().requires_grad_(True)
    hmask = torch.tensor([[1, 1, 1, 0], [1, 1, 1, 1]], dtype=torch.bool)
    pos = torch.arange(4)
    rel_pos = (pos.unsqueeze(1) - pos.unsqueeze(0)).clamp(min=0)
    causal = pos.unsqueeze(1) >= pos.unsqueeze(0)
    time_b = torch.zeros((2, 4, 4), dtype=torch.long)
    out = blk(x, hmask, rel_pos, time_b, causal)
    assert out.dtype == torch.float16
    assert torch.isfinite(out).all()
    out.float().sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()

    # Transformer encoder + no CGC + no cart->order residual + no list attention + gt_cap loss.
    model = HSTURequestRankerNet(
        num_items=30,
        dense_dim=6,
        embedding_dim=8,
        model_dim=16,
        num_heads=2,
        history_layers=2,
        cross_layers=1,
        list_layers=0,
        history_max_len=6,
        dropout=0.0,
        history_encoder="transformer",
        use_cgc=False,
        use_cart_to_order_residual=False,
    )
    h_items = torch.tensor([[2, 4, 6, 0]], dtype=torch.long)
    h_types = torch.tensor([[1, 2, 1, 0]], dtype=torch.long)
    h_ts = torch.tensor([[0, 10, 20, 0]], dtype=torch.long)
    cands = torch.tensor([[2, 4, 8]], dtype=torch.long)
    dense = torch.randn(1, 3, 6)
    cmask = cands.ne(0)
    logits = model(cands, dense, cmask, h_items, h_types, h_ts)
    assert logits.shape == (1, 3, 3) and torch.isfinite(logits).all()
    y = torch.tensor([[[1, 1, 0], [0, 1, 1], [0, 0, 0]]], dtype=torch.float32)
    loss = listwise_multitask_loss(logits, y, cmask, session_weight_mode="gt_cap", eval_k=20)
    assert torch.isfinite(loss)
    loss.backward()


def test_lightgbm_group_contiguity_on_shuffled_input() -> None:
    df = pl.DataFrame(
        {
            "session": [3, 1, 2, 3, 1, 2, 1],
            "aid": [10, 20, 30, 11, 21, 31, 22],
            "f0": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7],
            "y_orders": [1, 0, 0, 0, 1, 0, 0],  # session 2 is all-zero -> dropped
        },
        schema={"session": pl.Int32, "aid": pl.Int32, "f0": pl.Float32, "y_orders": pl.Int8},
    )
    x, y, groups = _prepare_lgb_group(df, ["f0"], "orders", drop_all_zero=True)
    assert groups.tolist() == [3, 2]  # session 1 (3 rows), then session 3 (2 rows)
    assert len(x) == 5 and int(y.sum()) == 2
    assert y[:3].sum() == 1 and y[3:].sum() == 1


def test_prerank_exact_budget_and_distill_edge_cases() -> None:
    # Session 1 has 10 cands, session 2 has 4 cands; budget=6 exact_budget=True -> 6 and 4.
    s1 = pl.DataFrame(
        {
            "session": [1] * 10,
            "aid": list(range(10)),
            "prerank_clicks": [float(i) for i in range(10)],
            "prerank_carts": [float(i) for i in range(10)],
            "prerank_orders": [float(i) for i in range(10)],
        }
    )
    s2 = pl.DataFrame(
        {
            "session": [2] * 4,
            "aid": list(range(4)),
            "prerank_clicks": [1.0, 2.0, 3.0, 4.0],
            "prerank_carts": [1.0, 2.0, 3.0, 4.0],
            "prerank_orders": [1.0, 2.0, 3.0, 4.0],
        }
    )
    scored = pl.concat([s1, s2])
    # Quotas smaller than budget=6 (tests backfill) and larger than budget=6 (tests truncation).
    sel_backfill = select_prerank_candidates(
        scored, topk_per_task={"clicks": 2, "carts": 2, "orders": 2}, budget=6, exact_budget=True, log_stats=False
    )
    assert sel_backfill.filter(pl.col("session") == 1).height == 6
    assert sel_backfill.filter(pl.col("session") == 2).height == 4

    sel_trunc = select_prerank_candidates(
        scored, topk_per_task={"clicks": 9, "carts": 9, "orders": 9}, budget=6, exact_budget=True, log_stats=False
    )
    assert sel_trunc.filter(pl.col("session") == 1).height == 6
    assert sel_trunc.filter(pl.col("session") == 2).height == 4

    # Distill edge cases: no val (must NOT silently rollback!), single-head constant, all-NaN teacher.
    rng = np.random.default_rng(19)
    n_rows = 40
    tr = pl.DataFrame(
        {
            "session": np.repeat(np.arange(1, 9, dtype=np.int32), 5),
            "aid": np.arange(n_rows, dtype=np.int32),
            "f0": rng.standard_normal(n_rows).astype(np.float32),
            "f1": rng.standard_normal(n_rows).astype(np.float32),
            "y_clicks": (np.arange(n_rows) % 5 == 0).astype(np.int8),
            "y_carts": (np.arange(n_rows) % 5 == 1).astype(np.int8),
            "y_orders": (np.arange(n_rows) % 5 == 2).astype(np.int8),
        }
    )
    pr = COLDPreRanker(["f0", "f1"], {"epochs": 2, "batch_size": 4, "hidden_dims": [8], "use_cuda": False}, seed=19).fit(tr)
    before = {k: v.clone() for k, v in pr.model.state_dict().items()}
    # clicks head is constant (std=0), carts has NaN, orders is valid.
    teacher = tr.select("session", "aid").with_columns(
        pl.lit(1.0, pl.Float32).alias("t_clicks"),
        pl.lit(float("nan"), pl.Float32).alias("t_carts"),
        pl.Series("t_orders", rng.standard_normal(n_rows).astype(np.float32)),
    )
    pr.distill(tr, teacher, {"clicks": "t_clicks", "carts": "t_carts", "orders": "t_orders"}, val_frame=None, epochs=2)
    assert any(not torch.allclose(before[k], pr.model.state_dict()[k]) for k in before)

    # All-invalid teacher (all constant) must cleanly fall back to pure supervised loss without NaN.
    teacher_all_const = tr.select("session", "aid").with_columns(
        pl.lit(0.5, pl.Float32).alias("t_clicks"),
        pl.lit(0.5, pl.Float32).alias("t_carts"),
        pl.lit(0.5, pl.Float32).alias("t_orders"),
    )
    pr.distill(tr, teacher_all_const, {"clicks": "t_clicks", "carts": "t_carts", "orders": "t_orders"}, val_frame=None, epochs=1)
    assert all(torch.isfinite(p).all() for p in pr.model.parameters())


def test_cache_middle_row_edit_and_prerank_score_reattach() -> None:
    # Counterexample 1: mutating ONLY row 101 of 200 (first/last 64 rows unchanged) MUST change hash.
    base = pl.DataFrame(
        {
            "session": np.arange(200, dtype=np.int32),
            "aid": np.arange(1000, 1200, dtype=np.int32),
            "ts": np.arange(1_700_000_000, 1_700_000_200, dtype=np.int32),
            "type": np.zeros(200, dtype=np.int8),
        }
    )
    aids_mod = base["aid"].to_numpy().copy()
    aids_mod[100] = 999999
    mutated = base.with_columns(pl.Series("aid", aids_mod, dtype=pl.Int32))
    assert frame_content_hash(base) != frame_content_hash(mutated)

    # Counterexample 2: same (session, aid) keys with new prerank scores must re-attach fresh scores.
    cached_rich = pl.DataFrame({"session": [1, 1], "aid": [10, 20], "f0": [0.5, 0.8]})
    fresh_pre = pl.DataFrame(
        {
            "session": [1, 1],
            "aid": [10, 20],
            "prerank_clicks": [9.0, 1.0],
            "prerank_carts": [8.0, 2.0],
            "prerank_orders": [7.0, 3.0],
        }
    )
    attached = _reattach_prerank_scores(cached_rich, fresh_pre)
    assert attached["prerank_orders"].to_list() == [7.0, 3.0]


def test_rrf_baseline_and_sup_only_distill_mode(tmp_path: Path) -> None:
    cfg = load_config(Path(__file__).resolve().parents[1] / "configs" / "v2_smoke.yaml")
    cfg["cache_stages"] = False
    cfg["data"]["synthetic"]["n_sessions"] = 450
    cfg["data"]["synthetic"]["n_items"] = 120
    cfg["retrieval"]["sasrec"]["enabled"] = False
    cfg["pre_rank"]["epochs"] = 1
    cfg["pre_rank"]["distill"]["epochs"] = 1
    cfg["ranking"]["lgbm"]["n_estimators"] = 10
    cfg["ranking"]["hstu"]["epochs"] = 1
    events = generate_synthetic_events(**cfg["data"]["synthetic"], seed=cfg["seed"])

    # 1) RRF fixed-budget pre-rank baseline.
    cfg_rrf = load_config(Path(__file__).resolve().parents[1] / "configs" / "v2_smoke.yaml")
    cfg_rrf.update(cfg)
    cfg_rrf["pre_rank"] = {**cfg["pre_rank"], "mode": "rrf", "budget": 40}
    res_rrf = run_cascade(events, cfg_rrf, tmp_path / "out_rrf")
    assert res_rrf.metrics["pre_rank_mode"] == "rrf"
    assert res_rrf.metrics["test_prerank_mean_candidates"] <= 40.0 + 1e-6

    # 2) Fair sup_only mode on 90/10 split (no teacher features built, still runs e2e re-eval).
    cfg_sup = load_config(Path(__file__).resolve().parents[1] / "configs" / "v2_smoke.yaml")
    cfg_sup.update(cfg)
    cfg_sup["pre_rank"] = {**cfg["pre_rank"], "mode": "cold", "distill": {**cfg["pre_rank"]["distill"], "mode": "sup_only"}}
    res_sup = run_cascade(events, cfg_sup, tmp_path / "out_sup")
    assert res_sup.metrics["distill_mode"] == "sup_only"
    assert "test_distilled_final_weighted_recall@20" in res_sup.metrics
