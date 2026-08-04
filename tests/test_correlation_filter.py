import numpy as np
import pandas as pd

from src.feature_selection.correlation_filter import drop_highly_correlated_features


def test_drops_the_more_redundant_feature_from_a_correlated_pair():
    rng = np.random.default_rng(42)
    base = rng.normal(size=200)
    df = pd.DataFrame(
        {
            "a": base,
            "a_duplicate": base + rng.normal(scale=1e-6, size=200),
            "independent": rng.normal(size=200),
        }
    )

    filtered, dropped = drop_highly_correlated_features(df, threshold=0.9)

    assert len(dropped) == 1
    assert dropped[0] in {"a", "a_duplicate"}
    assert "independent" in filtered.columns
    assert filtered.shape[1] == 2


def test_keeps_all_features_when_none_exceed_the_threshold():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"a": rng.normal(size=100), "b": rng.normal(size=100)})

    filtered, dropped = drop_highly_correlated_features(df, threshold=0.9)

    assert dropped == []
    assert list(filtered.columns) == ["a", "b"]
