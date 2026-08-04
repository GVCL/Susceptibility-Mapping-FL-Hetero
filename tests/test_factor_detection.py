import pandas as pd

from src.modeling.factor_detection import detect_available_factors


def test_groups_one_hot_columns_by_shared_prefix():
    df = pd.DataFrame(columns=["Litho1", "Litho2", "Litho3", "Slope", "geometry"])

    factors = detect_available_factors(df)

    assert set(factors.values()) == {"Litho", "Slope"}


def test_numbers_factors_alphabetically_from_one():
    df = pd.DataFrame(columns=["Slope", "Elevation", "geometry"])

    factors = detect_available_factors(df)

    assert factors == {"1": "Elevation", "2": "Slope"}


def test_ignores_geometry_column_case_insensitively():
    df = pd.DataFrame(columns=["Slope", "GEOMETRY"])

    factors = detect_available_factors(df)

    assert list(factors.values()) == ["Slope"]
