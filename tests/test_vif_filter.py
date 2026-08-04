import numpy as np
import pandas as pd

from src.feature_selection.vif_filter import compute_vif, drop_high_vif_features


def _make_collinear_frame(n: int = 200) -> pd.DataFrame:
    rng = np.random.default_rng(1)
    a = rng.normal(size=n)
    b = rng.normal(size=n)
    return pd.DataFrame(
        {
            "a": a,
            "a_scaled": a * 2.0 + rng.normal(scale=1e-3, size=n),
            "b": b,
        }
    )


def test_compute_vif_returns_one_row_per_numeric_column():
    df = _make_collinear_frame()

    vif_df = compute_vif(df)

    assert set(vif_df["feature"]) == {"a", "a_scaled", "b"}


def test_drop_high_vif_features_removes_collinear_column():
    df = _make_collinear_frame()

    filtered, removal_log = drop_high_vif_features(df, threshold=10.0)

    assert len(removal_log) >= 1
    assert filtered.shape[1] < df.shape[1]
    # The remaining features should all be below the threshold.
    remaining_vif = compute_vif(filtered)
    assert (remaining_vif["VIF"] <= 10.0).all()
