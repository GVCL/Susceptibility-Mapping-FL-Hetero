"""Shared column-selection helpers used across the feature-selection stage."""

from __future__ import annotations

from collections.abc import Sequence

import pandas as pd


def exclude_non_predictive_columns(
    X: pd.DataFrame,
    columns_to_exclude: Sequence[str],
    categorical_prefixes: Sequence[str],
) -> pd.DataFrame:
    """
    Drop identifier columns and one-hot encoded categorical dummy columns.

    Categorical dummies are excluded here because correlation and VIF
    analysis are only meaningful for continuous features; they are
    re-attached before tree-based importance ranking, which handles
    categorical dummies natively.

    Parameters
    ----------
    X : DataFrame
        Feature table to filter.
    columns_to_exclude : Sequence[str]
        Exact column names to drop (e.g. identifiers).
    categorical_prefixes : Sequence[str]
        Column name prefixes identifying one-hot encoded categorical groups.

    Returns
    -------
    DataFrame
        ``X`` with the matching columns removed.
    """
    X = X.drop(columns=list(columns_to_exclude), errors="ignore")
    return X.loc[:, ~X.columns.str.startswith(tuple(categorical_prefixes))]


def select_prefixed_columns(columns: pd.Index, prefixes: Sequence[str]) -> list[str]:
    """Return the subset of ``columns`` that start with any of ``prefixes``."""
    prefixes = tuple(prefixes)
    return [c for c in columns if c.startswith(prefixes)]
