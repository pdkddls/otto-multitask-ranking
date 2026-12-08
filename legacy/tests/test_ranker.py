import pandas as pd

from src.rankers.gbdt import GBDTCoarseRanker


def test_validation_topk_does_not_force_positive() -> None:
    df = pd.DataFrame(
        {
            "session": [1, 1, 1],
            "aid": [10, 11, 12],
            "f": [3.0, 2.0, 1.0],
            "y_clicks": [0, 0, 1],
            "y_carts": [0, 0, 0],
            "y_orders": [0, 0, 0],
            "y_any": [0, 0, 1],
        }
    )
    ranker = GBDTCoarseRanker(["f"], n_estimators=2, objective="regression_fallback")
    ranker.predict = lambda frame: frame["f"].to_numpy()  # type: ignore[method-assign]
    selected = ranker.select_topk(df, topk=1, keep_positives=False)
    assert selected["aid"].tolist() == [10]
