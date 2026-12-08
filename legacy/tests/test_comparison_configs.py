from src.config import load_config


def test_final_and_baseline_have_the_same_upstream_and_features():
    baseline = load_config("configs/din_ple_baseline.yaml")
    final = load_config("configs/request_unified.yaml")
    for key in ["seed", "data", "retrieval", "rough_rank", "evaluation"]:
        assert baseline[key] == final[key]
    assert baseline["model"]["use_cross_features"] == final["model"]["use_cross_features"]
    for key in ["negative_ratio", "min_negatives_per_session", "task_weights"]:
        assert baseline["training"][key] == final["training"][key]
