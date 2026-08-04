import pandas as pd

from src.feature_selection.feature_columns import exclude_non_predictive_columns, select_prefixed_columns


def test_excludes_exact_and_prefixed_columns():
    df = pd.DataFrame(
        {
            "id": [1, 2],
            "VH": [0.1, 0.2],
            "SoilType1": [0, 1],
            "Litho2": [1, 0],
            "Slope": [12.0, 8.0],
        }
    )

    filtered = exclude_non_predictive_columns(df, ["id", "VH"], ["SoilType", "Litho"])

    assert list(filtered.columns) == ["Slope"]


def test_exclude_non_predictive_columns_ignores_missing_exact_columns():
    df = pd.DataFrame({"Slope": [1.0]})

    filtered = exclude_non_predictive_columns(df, ["id", "VH"], ["SoilType"])

    assert list(filtered.columns) == ["Slope"]


def test_select_prefixed_columns_returns_matching_names_in_order():
    columns = pd.Index(["Slope", "Litho1", "Litho2", "FlowDir1"])

    selected = select_prefixed_columns(columns, ["Litho", "FlowDir"])

    assert selected == ["Litho1", "Litho2", "FlowDir1"]
