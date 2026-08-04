import re

def detect_factors(gdf):
    """
    Automatically detects factors in a GeoDataFrame for model training.

    - Numeric/continuous columns are treated as individual factors.
    - One-hot encoded categorical columns are detected by common prefixes
      (e.g., Litho1, Litho2 → Litho).

    Parameters:
        gdf (GeoDataFrame): Input GeoDataFrame with points and factor columns.

    Returns:
        available_factors (dict): Dictionary mapping number -> factor name
    """
    all_columns = gdf.columns.tolist()
    factor_set = set()

    for col in all_columns:
        # Ignore geometry column
        if col.lower() == 'geometry':
            continue
        # If column ends with digits, treat prefix as factor (one-hot encoded)
        m = re.match(r"([a-zA-Z_]+)\d+$", col)
        if m:
            factor_set.add(m.group(1))
        else:
            # Otherwise, treat the column itself as a factor
            factor_set.add(col)

    # Sort factors alphabetically and assign numbers
    available_factors = {str(i+1): factor for i, factor in enumerate(sorted(factor_set))}

    # Print for user
    print("\nAvailable factors detected in data:")
    for key, val in available_factors.items():
        print(f"{key}: {val}")

    return available_factors
