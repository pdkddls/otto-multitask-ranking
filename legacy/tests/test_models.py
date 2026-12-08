import torch

from src.models.din_ple import DINMultiTaskModel


def test_all_multitask_heads_forward() -> None:
    for architecture in ("shared_bottom", "mmoe", "ple"):
        model = DINMultiTaskModel(
            num_items=100,
            dense_dim=12,
            embedding_dim=8,
            expert_dim=16,
            architecture=architecture,
            ple_levels=2,
        )
        out = model(
            candidate=torch.randint(1, 100, (5,)),
            history_items=torch.randint(0, 100, (5, 10)),
            history_types=torch.randint(0, 4, (5, 10)),
            dense=torch.randn(5, 12),
        )
        assert set(out) == {"clicks", "carts", "orders"}
        assert all(v.shape == (5,) for v in out.values())


def test_mtgr_rankmixer_backbone_forward() -> None:
    model = DINMultiTaskModel(
        num_items=100,
        dense_dim=12,
        embedding_dim=8,
        expert_dim=16,
        architecture="ple",
        history_max_len=10,
        backbone="mtgr_rankmixer",
        rank_mixer_layers=2,
        rank_mixer_ffn_mult=2,
    )
    out = model(
        candidate=torch.randint(1, 100, (5,)),
        history_items=torch.randint(0, 100, (5, 10)),
        history_types=torch.randint(0, 4, (5, 10)),
        dense=torch.randn(5, 12),
    )
    assert set(out) == {"clicks", "carts", "orders"}
    assert all(v.shape == (5,) for v in out.values())


def test_strategy_aware_frontier_interactions_forward() -> None:
    model = DINMultiTaskModel(
        num_items=100,
        dense_dim=12,
        embedding_dim=8,
        expert_dim=16,
        architecture="ple",
        strategy_aware_gate=True,
        explicit_fm_interaction=True,
        strategy_feature_indices=[0, 1, 4, 7],
    )
    out = model(
        candidate=torch.randint(1, 100, (5,)),
        history_items=torch.randint(0, 100, (5, 10)),
        history_types=torch.randint(0, 4, (5, 10)),
        dense=torch.randn(5, 12),
    )
    assert set(out) == {"clicks", "carts", "orders"}
    assert all(v.shape == (5,) for v in out.values())


def test_llm_style_unified_transformer_forward() -> None:
    model = DINMultiTaskModel(
        num_items=100,
        dense_dim=12,
        embedding_dim=8,
        expert_dim=16,
        architecture="ple",
        backbone="unified_transformer",
        history_max_len=10,
        unified_model_dim=16,
        unified_num_heads=4,
        unified_layers=2,
        unified_ffn_mult=2,
        strategy_aware_gate=True,
        explicit_fm_interaction=True,
        strategy_feature_indices=[0, 1, 4, 7],
    )
    out = model(
        candidate=torch.randint(1, 100, (5,)),
        history_items=torch.randint(0, 100, (5, 10)),
        history_types=torch.randint(0, 4, (5, 10)),
        dense=torch.randn(5, 12),
    )
    assert set(out) == {"clicks", "carts", "orders"}
    assert all(v.shape == (5,) for v in out.values())
