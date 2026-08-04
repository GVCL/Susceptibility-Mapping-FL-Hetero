import os
import time
import numpy as np
import pandas as pd
import rasterio
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit


def format_seconds(seconds: float) -> str:
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = seconds % 60
    if h > 0:
        return f"{h}h {m}m {s:.2f}s"
    if m > 0:
        return f"{m}m {s:.2f}s"
    return f"{s:.2f}s"


def spherical_model(h, nugget, partial_sill, vrange):
    """
    Spherical variogram model:
      gamma(h) = nugget + partial_sill * [1.5(h/a) - 0.5(h/a)^3], for h <= a
               = nugget + partial_sill, for h > a
    """
    h = np.asarray(h, dtype=np.float64)
    vrange = max(vrange, 1e-12)

    out = np.empty_like(h, dtype=np.float64)
    inside = h <= vrange
    ratio = h[inside] / vrange

    out[inside] = nugget + partial_sill * (1.5 * ratio - 0.5 * ratio**3)
    out[~inside] = nugget + partial_sill
    return out


def compute_variogram_spherical(
    input_tif,
    nodata_override=None,
    sample_points=4000,
    pair_sample_size=300000,
    n_lags=20,
    random_seed=42
):
    """
    Compute empirical isotropic variogram and fit a spherical model.

    This version automatically sets:
        max_lag = 0.5 * diagonal of the input raster extent

    Outputs are saved in the same folder as the input raster:
        <basename>_variogram_spherical.csv
        <basename>_variogram_spherical.png
        <basename>_variogram_spherical_summary.csv
    """

    total_start = time.perf_counter()
    rng = np.random.default_rng(random_seed)

    base_dir = os.path.dirname(input_tif)
    base_name = os.path.splitext(os.path.basename(input_tif))[0]

    output_csv = os.path.join(base_dir, f"{base_name}_variogram_spherical.csv")
    output_png = os.path.join(base_dir, f"{base_name}_variogram_spherical.png")
    output_summary_csv = os.path.join(base_dir, f"{base_name}_variogram_spherical_summary.csv")

    print("\n================ Empirical Variogram + Spherical Fit ================\n")
    print(f"Input raster       : {input_tif}")
    print(f"Sample points      : {sample_points}")
    print(f"Pair sample size   : {pair_sample_size}")
    print(f"Number of lag bins : {n_lags}")
    print(f"Random seed        : {random_seed}\n")

    # ---------------------------------------------------
    # 1. Read raster
    # ---------------------------------------------------
    t0 = time.perf_counter()
    with rasterio.open(input_tif) as src:
        arr = src.read(1).astype(np.float64)
        transform = src.transform
        bounds = src.bounds
        crs = src.crs
        raster_nodata = src.nodata if nodata_override is None else nodata_override
        nrows, ncols = src.height, src.width
    t_read = time.perf_counter() - t0

    print(f"Raster shape       : {nrows} x {ncols}")
    print(f"CRS                : {crs}")
    print(f"Read time          : {format_seconds(t_read)}")

    # ---------------------------------------------------
    # 2. Valid mask
    # ---------------------------------------------------
    t0 = time.perf_counter()
    if raster_nodata is not None:
        valid_mask = (arr != raster_nodata) & np.isfinite(arr)
    else:
        valid_mask = np.isfinite(arr)

    valid_idx = np.flatnonzero(valid_mask.ravel())
    n_valid = valid_idx.size

    if n_valid < 2:
        raise ValueError("Not enough valid cells for variogram.")

    t_mask = time.perf_counter() - t0
    print(f"Valid cells        : {n_valid:,}")
    print(f"Mask time          : {format_seconds(t_mask)}")

    # ---------------------------------------------------
    # 3. Auto max lag = 0.5 × raster diagonal
    # ---------------------------------------------------
    width_extent = bounds.right - bounds.left
    height_extent = bounds.top - bounds.bottom
    diagonal = np.hypot(width_extent, height_extent)
    max_lag = 0.5 * diagonal

    print(f"Auto max lag       : {max_lag:.2f} m")
    print(f"(0.5 × raster diagonal)\n")

    # ---------------------------------------------------
    # 4. Sample valid cells
    # ---------------------------------------------------
    t0 = time.perf_counter()
    n_sample = min(sample_points, n_valid)
    sampled_flat_idx = rng.choice(valid_idx, size=n_sample, replace=False)

    rows, cols = np.unravel_index(sampled_flat_idx, arr.shape)
    xs, ys = rasterio.transform.xy(transform, rows, cols, offset="center")
    xs = np.asarray(xs, dtype=np.float64)
    ys = np.asarray(ys, dtype=np.float64)
    z = arr[rows, cols].astype(np.float64)

    t_sample = time.perf_counter() - t0
    print(f"Sampled points     : {n_sample:,}")
    print(f"Sampling time      : {format_seconds(t_sample)}")

    # ---------------------------------------------------
    # 5. Random pair sampling
    # ---------------------------------------------------
    t0 = time.perf_counter()
    i_idx = rng.integers(0, n_sample, size=pair_sample_size)
    j_idx = rng.integers(0, n_sample, size=pair_sample_size)

    keep = i_idx != j_idx
    i_idx = i_idx[keep]
    j_idx = j_idx[keep]

    dx = xs[i_idx] - xs[j_idx]
    dy = ys[i_idx] - ys[j_idx]
    d = np.hypot(dx, dy)

    gamma = 0.5 * (z[i_idx] - z[j_idx]) ** 2

    keep = (d > 0) & (d <= max_lag)
    d = d[keep]
    gamma = gamma[keep]

    if d.size == 0:
        raise ValueError("No valid point pairs remained within max_lag.")

    t_pairs = time.perf_counter() - t0
    print(f"Usable pairs       : {d.size:,}")
    print(f"Pairing time       : {format_seconds(t_pairs)}")

    # ---------------------------------------------------
    # 6. Bin into empirical variogram
    # ---------------------------------------------------
    t0 = time.perf_counter()
    bin_edges = np.linspace(0, max_lag, n_lags + 1)
    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])

    bin_ids = np.digitize(d, bin_edges) - 1

    rows_out = []
    for k in range(n_lags):
        mask = bin_ids == k
        n_pairs = int(np.sum(mask))

        if n_pairs == 0:
            rows_out.append({
                "lag_bin": k + 1,
                "lag_min_m": bin_edges[k],
                "lag_max_m": bin_edges[k + 1],
                "lag_center_m": bin_centers[k],
                "pairs": 0,
                "semivariance": np.nan
            })
        else:
            rows_out.append({
                "lag_bin": k + 1,
                "lag_min_m": bin_edges[k],
                "lag_max_m": bin_edges[k + 1],
                "lag_center_m": bin_centers[k],
                "pairs": n_pairs,
                "semivariance": float(np.mean(gamma[mask]))
            })

    df = pd.DataFrame(rows_out)
    valid_df = df.dropna(subset=["semivariance"]).copy()

    if valid_df.empty:
        raise ValueError("All lag bins are empty.")

    t_bin = time.perf_counter() - t0
    print(f"Binning time       : {format_seconds(t_bin)}")

    # ---------------------------------------------------
    # 7. Fit spherical model
    # ---------------------------------------------------
    t0 = time.perf_counter()

    xdata = valid_df["lag_center_m"].to_numpy(dtype=np.float64)
    ydata = valid_df["semivariance"].to_numpy(dtype=np.float64)
    pair_counts = valid_df["pairs"].to_numpy(dtype=np.float64)

    nugget0 = max(0.0, ydata[0])
    sill0 = max(ydata)
    partial_sill0 = max(1e-8, sill0 - nugget0)

    threshold = 0.95 * sill0
    idx95 = np.where(ydata >= threshold)[0]
    if len(idx95) > 0:
        range0 = xdata[idx95[0]]
    else:
        range0 = xdata[len(xdata) // 2]

    sigma = 1.0 / np.sqrt(np.maximum(pair_counts, 1.0))

    lower_bounds = [0.0, 0.0, 1.0]
    upper_bounds = [np.inf, np.inf, max_lag * 1.5]

    popt, _ = curve_fit(
        spherical_model,
        xdata,
        ydata,
        p0=[nugget0, partial_sill0, range0],
        sigma=sigma,
        absolute_sigma=False,
        bounds=(lower_bounds, upper_bounds),
        maxfev=100000
    )

    nugget_fit, partial_sill_fit, range_fit = popt
    sill_fit = nugget_fit + partial_sill_fit

    fitted = spherical_model(xdata, *popt)
    residuals = ydata - fitted
    rmse = float(np.sqrt(np.mean(residuals**2)))
    sse = float(np.sum(residuals**2))
    sst = float(np.sum((ydata - np.mean(ydata))**2))
    r2 = 1.0 - sse / sst if sst > 0 else np.nan

    t_fit = time.perf_counter() - t0
    print(f"Model fitting time : {format_seconds(t_fit)}")

    # ---------------------------------------------------
    # 8. Save outputs
    # ---------------------------------------------------
    t0 = time.perf_counter()
    df["spherical_fit"] = np.nan
    df.loc[valid_df.index, "spherical_fit"] = spherical_model(
        valid_df["lag_center_m"].to_numpy(dtype=np.float64),
        nugget_fit,
        partial_sill_fit,
        range_fit
    )
    df.to_csv(output_csv, index=False)

    summary_df = pd.DataFrame([{
        "input_raster": input_tif,
        "crs": str(crs),
        "nrows": nrows,
        "ncols": ncols,
        "valid_cells": n_valid,
        "sample_points_requested": sample_points,
        "sample_points_used": n_sample,
        "pair_sample_size_requested": pair_sample_size,
        "n_lags": n_lags,
        "random_seed": random_seed,
        "max_lag_m": max_lag,
        "fitted_nugget": nugget_fit,
        "fitted_partial_sill": partial_sill_fit,
        "fitted_sill": sill_fit,
        "fitted_range_m": range_fit,
        "rmse": rmse,
        "r2": r2
    }])
    summary_df.to_csv(output_summary_csv, index=False)
    t_save = time.perf_counter() - t0

    # ---------------------------------------------------
    # 9. Plot
    # ---------------------------------------------------
    t0 = time.perf_counter()
    xline = np.linspace(0, max_lag, 500)
    yline = spherical_model(xline, nugget_fit, partial_sill_fit, range_fit)

    plt.figure(figsize=(8, 5))
    plt.plot(df["lag_center_m"], df["semivariance"], marker="o", label="Empirical variogram")
    plt.plot(xline, yline, label="Fitted spherical model")
    plt.xlabel("Lag distance (m)")
    plt.ylabel("Semivariance")
    plt.title("Empirical Variogram with Spherical Fit")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_png, dpi=300, bbox_inches="tight")
    plt.close()
    t_plot = time.perf_counter() - t0

    # ---------------------------------------------------
    # 10. Summary
    # ---------------------------------------------------
    total_elapsed = time.perf_counter() - total_start

    print("\n================ Spherical Variogram Summary ================\n")
    print(f"Fitted nugget      : {nugget_fit:.6f}")
    print(f"Fitted partial sill: {partial_sill_fit:.6f}")
    print(f"Fitted sill        : {sill_fit:.6f}")
    print(f"Fitted range (m)   : {range_fit:.2f}")
    print(f"RMSE               : {rmse:.6f}")
    print(f"R^2                : {r2:.6f}")

    print(f"\nVariogram CSV       : {output_csv}")
    print(f"Summary CSV         : {output_summary_csv}")
    print(f"Plot PNG            : {output_png}")

    print(f"\nRead time           : {format_seconds(t_read)}")
    print(f"Mask time           : {format_seconds(t_mask)}")
    print(f"Sampling time       : {format_seconds(t_sample)}")
    print(f"Pairing time        : {format_seconds(t_pairs)}")
    print(f"Binning time        : {format_seconds(t_bin)}")
    print(f"Model fitting time  : {format_seconds(t_fit)}")
    print(f"Save time           : {format_seconds(t_save)}")
    print(f"Plot time           : {format_seconds(t_plot)}")
    print(f"TOTAL runtime       : {format_seconds(total_elapsed)}")

    return df, summary_df


if __name__ == "__main__":
    input_tif = r"./data/final_susceptibility/flood_soil_piping.tif"
    df, summary_df = compute_variogram_spherical(
        input_tif=input_tif,
        nodata_override=-9999.0,
        sample_points=4000,
        pair_sample_size=300000,
        n_lags=20,
        random_seed=42
    )
