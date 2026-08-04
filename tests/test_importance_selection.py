import numpy as np
import pandas as pd

from src.feature_selection.importance_selection import (
    coerce_numeric_features,
    infer_feature_group,
    select_top_features_by_importance,
)


def test_coerce_numeric_features_fills_missing_with_median():
    df = pd.DataFrame({"a": ["1", "2", None]})

    coerced = coerce_numeric_features(df)

    assert coerced["a"].tolist() == [1.0, 2.0, 1.5]


def test_infer_feature_group_matches_known_prefixes():
    assert infer_feature_group("Litho3") == "Lithology"
    assert infer_feature_group("SoilType2") == "SoilType"
    assert infer_feature_group("slope_mean") == "Slope"
    assert infer_feature_group("precip_annual") == "Rainfall"


def test_infer_feature_group_falls_back_to_column_name():
    assert infer_feature_group("distance_to_river") == "distance_to_river"


def test_select_top_features_by_importance_ranks_the_informative_feature_first():
    rng = np.random.default_rng(7)
    n = 60
    informative = rng.normal(size=n)
    noise = rng.normal(size=n)
    y = (informative > 0).astype(int)
    X = pd.DataFrame({"informative": informative, "noise": noise})

    selected, scores = select_top_features_by_importance(X, y, top_n=2)

    assert selected[0] == "informative"
    assert scores[0] >= scores[1]
