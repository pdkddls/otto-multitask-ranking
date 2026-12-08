import numpy as np
import torch

from src.config import load_config
from src.data.synthetic import generate_synthetic_events
from src.pipeline import run_pipeline
from src.models.request_ranker import RequestUnifiedRanker
from src.training.artifacts import save_training_artifacts


def test_end_to_end_smoke() -> None:
    cfg = load_config("configs/demo.yaml")
    cfg["output"]["retain_candidates"] = False
    cfg["data"].update({"num_sessions": 70, "num_items": 60, "min_events": 5, "max_events": 9})
    cfg["training"].update({"epochs": 1, "batch_size": 128})
    cfg["retrieval"].update({"merged_topk": 40, "covis_topk": 15, "itemcf_topk": 15, "word2vec_topk": 10})
    cfg["rough_rank"]["topk"] = 25
    events = generate_synthetic_events(70, 60, 5, 9, seed=cfg["seed"])
    result = run_pipeline(events, cfg)
    assert result.predictions.shape[0] > 0
    assert result.candidates.empty  # Full training must not retain a duplicate all-splits candidate table.
    assert "weighted_recall@20" in result.metrics
    assert 0.0 <= result.metrics["weighted_recall@20"] <= 1.0
    assert 0.0 <= result.metrics["test_rough_weighted_recall@20"] <= 1.0


def test_request_ranker_end_to_end_without_din_or_ple(tmp_path) -> None:
    cfg = load_config("configs/demo.yaml")
    cfg["output"]["retain_candidates"] = False
    cfg["training"].update({"epochs": 2, "batch_size": 8})
    cfg["retrieval"].update({"merged_topk": 40, "covis_topk": 15, "itemcf_topk": 15, "word2vec_topk": 10})
    cfg["rough_rank"].update({"topk": 10, "n_estimators": 5, "n_jobs": 1})
    cfg["model"].update({
        "name": "request_unified_ranker", "backbone": "request_unified",
        "use_cross_features": True, "unified_model_dim": 16,
        "unified_num_heads": 4, "unified_history_layers": 2,
        "unified_cross_layers": 1, "unified_ffn_mult": 2,
        "history_max_len": 10, "time_num_buckets": 32, "candidate_num_tokens": 4,
    })
    events = generate_synthetic_events(100, 60, 5, 9, seed=cfg["seed"])
    result = run_pipeline(events, cfg)
    assert type(result.model).__name__ == "RequestUnifiedRanker"
    module_names = {type(m).__name__ for m in result.model.modules()}
    assert not {"DINAttention", "PLE", "CGCLayer"} & module_names
    assert np.isfinite(result.predictions[["p_clicks", "p_carts", "p_orders"]]).all().all()
    assert np.isfinite(result.predictions[[f"logit_{task}" for task in ("clicks", "carts", "orders")]]).all().all()
    assert all(torch.isfinite(p).all() for p in result.model.parameters())
    assert 0.0 <= result.metrics["weighted_recall@20"] <= 1.0
    assert len(result.train_info["history"]) == 2
    assert result.train_info["non_embedding_parameters"] > 0
    for split in ("val", "test"):
        expected_delta = (result.metrics[f"{split}_weighted_recall@20"] -
                          result.metrics[f"{split}_rough_weighted_recall@20"])
        assert result.metrics[f"{split}_deep_minus_rough_weighted_recall@20"] == expected_delta
    save_training_artifacts(result, cfg, tmp_path, "request")
    checkpoint = torch.load(tmp_path / "request_model.pt", weights_only=True)
    assert checkpoint["history_padding_side"] == "right"
    assert checkpoint["model_class"] == "RequestUnifiedRanker"
    assert checkpoint["checkpoint_format_version"] == 2
    assert checkpoint["ranking_score"] == "raw_task_logit"
    assert checkpoint["ranking_tie_break"] == "aid_ascending"
    assert checkpoint["history_time_encoding"] == "log_bucket_inter_event_gap_seconds"
    mcfg = cfg["model"]
    restored = RequestUnifiedRanker(
        checkpoint["num_items"], checkpoint["dense_dim"],
        embedding_dim=mcfg["embedding_dim"], model_dim=mcfg["unified_model_dim"],
        num_heads=mcfg["unified_num_heads"], history_layers=mcfg["unified_history_layers"],
        cross_layers=mcfg["unified_cross_layers"], ffn_mult=mcfg["unified_ffn_mult"],
        history_max_len=mcfg["history_max_len"], dropout=mcfg["dropout"],
        time_num_buckets=mcfg["time_num_buckets"], candidate_num_tokens=mcfg["candidate_num_tokens"],
    ).eval()
    restored.load_state_dict(checkpoint["model_state_dict"])
    history = torch.tensor([[2, 3, 0, 0]])
    types = torch.tensor([[1, 2, 0, 0]])
    candidates = torch.tensor([[2, 4]])
    dense = torch.zeros(1, 2, checkpoint["dense_dim"])
    gaps = torch.tensor([[0., 5., 0., 0.]])
    with torch.no_grad():
        original = result.model.eval()(candidates, history, types, dense, history_time_gaps=gaps)
        loaded = restored(candidates, history, types, dense, history_time_gaps=gaps)
    for task in original:
        torch.testing.assert_close(original[task], loaded[task])
