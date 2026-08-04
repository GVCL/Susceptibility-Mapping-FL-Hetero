"""Local Moran's I spatial autocorrelation diagnostic for a factor or susceptibility raster.

Resamples the input raster to a coarser analysis resolution (mean
aggregation), builds rook-adjacency spatial weights over valid cells only,
then runs a permutation-based Local Moran's I and writes out the local
statistic, its p-value, z-score, and a significant-cluster classification
raster.
"""

from __future__ import annotations

import argparse
import logging
import math
import time
from pathlib import Path

import numpy as np
import rasterio
from esda.moran import Moran_Local
from libpysal.weights import WSP
from rasterio.enums import Resampling
from rasterio.transform import from_origin
from rasterio.warp import reproject
from scipy import sparse

from src.utils.config import DEFAULT_CONFIG_PATH, get_section, load_config
from src.utils.logging_config import setup_logging

logger = logging.getLogger(__name__)

# esda.Moran_Local cluster quadrant codes, remapped to a compact raster encoding.
CLUSTER_NOT_SIGNIFICANT = 5
CLUSTER_HIGH_HIGH = 1
CLUSTER_LOW_LOW = 2
CLUSTER_HIGH_LOW = 3
CLUSTER_LOW_HIGH = 4


def format_seconds(seconds: float) -> str:
    """Format a duration in seconds as ``"Hh Mm S.SSs"``, omitting empty leading units."""
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = seconds % 60
    if h > 0:
        return f"{h}h {m}m {s:.2f}s"
    if m > 0:
        return f"{m}m {s:.2f}s"
    return f"{s:.2f}s"


def build_valid_rook_sparse_weights(valid_mask: np.ndarray) -> WSP:
    """
    Build rook-adjacency (4-neighbor) spatial weights over valid cells only.

    Invalid (NoData) cells are excluded entirely rather than assigned zero
    weight, so they don't dilute the neighborhood of cells at their border.

    Parameters
    ----------
    valid_mask : np.ndarray
        2D boolean array, True for cells to include.

    Returns
    -------
    libpysal.weights.WSP
        Sparse spatial weights over the valid cells, in raster-flattened order.
    """
    nrows, ncols = valid_mask.shape

    valid_id = np.full((nrows, ncols), -1, dtype=np.int64)
    valid_positions = np.flatnonzero(valid_mask.ravel())
    n_valid = valid_positions.size
    valid_id.ravel()[valid_positions] = np.arange(n_valid, dtype=np.int64)

    rows = []
    cols = []

    # Right neighbors.
    mask_right = valid_mask[:, :-1] & valid_mask[:, 1:]
    left_ids = valid_id[:, :-1][mask_right]
    right_ids = valid_id[:, 1:][mask_right]
    rows.append(left_ids)
    cols.append(right_ids)
    rows.append(right_ids)
    cols.append(left_ids)

    # Down neighbors.
    mask_down = valid_mask[:-1, :] & valid_mask[1:, :]
    up_ids = valid_id[:-1, :][mask_down]
    down_ids = valid_id[1:, :][mask_down]
    rows.append(up_ids)
    cols.append(down_ids)
    rows.append(down_ids)
    cols.append(up_ids)

    rows = np.concatenate(rows)
    cols = np.concatenate(cols)
    data = np.ones(rows.shape[0], dtype=np.float64)

    csr = sparse.csr_matrix((data, (rows, cols)), shape=(n_valid, n_valid))
    return WSP(csr)


def resample_to_1000m_mean(
    input_tif: str | Path,
    output_resampled_tif: str | Path,
    target_resolution: float = 1000.0,
    nodata_out: float = -9999.0,
) -> str | Path:
    """
    Resample a continuous raster to a coarser resolution using mean aggregation.

    Requires a projected (metric) CRS, since the target resolution is in the
    raster's linear units.

    Parameters
    ----------
    input_tif : str or Path
        Source raster.
    output_resampled_tif : str or Path
        Destination path for the resampled raster.
    target_resolution : float, optional
        Output cell size, in the CRS's linear units.
    nodata_out : float, optional
        NoData value for the output raster.

    Returns
    -------
    str or Path
        ``output_resampled_tif``.

    Raises
    ------
    ValueError
        If the input raster has no CRS, or has a geographic (degree-based) CRS.
    """
    t0 = time.perf_counter()

    with rasterio.open(input_tif) as src:
        src_data = src.read(1).astype(np.float64)
        src_transform = src.transform
        src_crs = src.crs
        src_nodata = src.nodata
        src_profile = src.profile.copy()

        if src_crs is None:
            raise ValueError("Input raster has no CRS.")
        if src_crs.is_geographic:
            raise ValueError("Input raster CRS is geographic (degrees). Reproject to a metric CRS first.")

        left, bottom, right, top = src.bounds
        dst_width = math.ceil((right - left) / target_resolution)
        dst_height = math.ceil((top - bottom) / target_resolution)
        dst_transform = from_origin(left, top, target_resolution, target_resolution)

        dst_data = np.full((dst_height, dst_width), nodata_out, dtype=np.float64)

        reproject(
            source=src_data,
            destination=dst_data,
            src_transform=src_transform,
            src_crs=src_crs,
            src_nodata=src_nodata,
            dst_transform=dst_transform,
            dst_crs=src_crs,
            dst_nodata=nodata_out,
            resampling=Resampling.average,
        )

        dst_profile = src_profile.copy()
        dst_profile.update(
            height=dst_height,
            width=dst_width,
            transform=dst_transform,
            dtype="float32",
            nodata=nodata_out,
            compress="lzw",
        )

    with rasterio.open(output_resampled_tif, "w", **dst_profile) as dst:
        dst.write(dst_data.astype(np.float32), 1)

    logger.info("%s resampling completed in %s", f"{target_resolution:g} m mean", format_seconds(time.perf_counter() - t0))
    logger.info("Resampled raster saved to: %s", output_resampled_tif)
    return output_resampled_tif


def compute_local_morans_1000m_with_permutations(
    input_tif: str | Path,
    output_resampled_tif: str | Path,
    output_cluster_tif: str | Path,
    output_localI_tif: str | Path,
    output_pvalue_tif: str | Path,
    output_zscore_tif: str | Path,
    target_resolution: float = 1000.0,
    nodata_out: float = -9999.0,
    permutations: int = 999,
    sig_level: float = 0.05,
    n_jobs: int = -1,
) -> None:
    """
    Run permutation-based Local Moran's I on a raster, after resampling it to a coarser resolution.

    Writes four output rasters: the local I statistic, its permutation
    p-value, its z-score, and a significant-cluster classification (High-High,
    Low-Low, High-Low, Low-High, or not significant).

    Parameters
    ----------
    input_tif : str or Path
        Source raster to analyze.
    output_resampled_tif : str or Path
        Destination for the intermediate resampled raster.
    output_cluster_tif, output_localI_tif, output_pvalue_tif, output_zscore_tif : str or Path
        Destinations for the four diagnostic output rasters.
    target_resolution : float, optional
        Resampling cell size, in the CRS's linear units.
    nodata_out : float, optional
        NoData value used across all output rasters.
    permutations : int, optional
        Number of conditional permutations for the significance test.
    sig_level : float, optional
        P-value threshold for a cell to be classified into a cluster type.
    n_jobs : int, optional
        Number of parallel jobs for the Local Moran computation.
    """
    total_start = time.perf_counter()

    logger.info("================ 1000 m Local Moran's I with Permutations ================")
    logger.info("Input raster     : %s", input_tif)
    logger.info("Target resolution: %s m", target_resolution)
    logger.info("Permutations     : %s", permutations)
    logger.info("Adjacency        : rook, valid-cells only")
    logger.info("Significance     : p < %s", sig_level)

    resample_to_1000m_mean(
        input_tif=input_tif,
        output_resampled_tif=output_resampled_tif,
        target_resolution=target_resolution,
        nodata_out=nodata_out,
    )

    t0 = time.perf_counter()
    with rasterio.open(output_resampled_tif) as src:
        arr = src.read(1).astype(np.float64)
        profile = src.profile.copy()
        raster_nodata = src.nodata
        nrows, ncols = src.height, src.width
    t_read = time.perf_counter() - t0

    logger.info("Resampled raster shape: %d x %d", nrows, ncols)
    logger.info("Read time             : %s", format_seconds(t_read))

    t0 = time.perf_counter()
    if raster_nodata is not None:
        valid_mask = arr != raster_nodata
    else:
        valid_mask = np.isfinite(arr)
    valid_mask &= np.isfinite(arr)

    values_flat = arr.ravel()
    valid_flat = valid_mask.ravel()
    y = values_flat[valid_flat].astype(np.float64)

    n_valid = y.size
    if n_valid == 0:
        raise ValueError("No valid cells found in the resampled raster.")
    if np.std(y) == 0:
        raise ValueError("Resampled raster has zero variance; Local Moran's I cannot be computed.")

    t_mask = time.perf_counter() - t0
    logger.info("Valid cells : %s", f"{n_valid:,}")
    logger.info("Mask time   : %s", format_seconds(t_mask))

    t0 = time.perf_counter()
    logger.info("Building valid-cell rook sparse weights...")
    wsp = build_valid_rook_sparse_weights(valid_mask)
    w = wsp.to_W()
    w.transform = "r"
    t_w = time.perf_counter() - t0
    logger.info("Weight build time: %s", format_seconds(t_w))

    t0 = time.perf_counter()
    logger.info("Running Local Moran's I with permutations...")
    lisa = Moran_Local(y, w, permutations=permutations, keep_simulations=True, n_jobs=n_jobs)
    t_lisa = time.perf_counter() - t0
    logger.info("Local Moran time: %s", format_seconds(t_lisa))

    t0 = time.perf_counter()

    localI_full = np.full(values_flat.shape, nodata_out, dtype=np.float32)
    pval_full = np.full(values_flat.shape, nodata_out, dtype=np.float32)
    zscore_full = np.full(values_flat.shape, nodata_out, dtype=np.float32)
    cluster_full = np.zeros(values_flat.shape, dtype=np.uint8)

    localI_full[valid_flat] = np.asarray(lisa.Is, dtype=np.float32)
    pval_full[valid_flat] = np.asarray(lisa.p_sim, dtype=np.float32)

    zsim_arr = np.asarray(lisa.z_sim)
    if zsim_arr.ndim == 0:
        raise ValueError("lisa.z_sim is scalar. Make sure Moran_Local was run with keep_simulations=True.")
    if zsim_arr.size != n_valid:
        raise ValueError(f"lisa.z_sim size mismatch: expected {n_valid}, got {zsim_arr.size}")

    zscore_full[valid_flat] = zsim_arr.astype(np.float32)

    # lisa.q quadrant codes: 1=HH, 2=LH, 3=LL, 4=HL.
    sig = np.asarray(lisa.p_sim) < sig_level
    q = np.asarray(lisa.q)

    cluster_valid = np.full(n_valid, CLUSTER_NOT_SIGNIFICANT, dtype=np.uint8)
    cluster_valid[(q == 1) & sig] = CLUSTER_HIGH_HIGH
    cluster_valid[(q == 3) & sig] = CLUSTER_LOW_LOW
    cluster_valid[(q == 4) & sig] = CLUSTER_HIGH_LOW
    cluster_valid[(q == 2) & sig] = CLUSTER_LOW_HIGH
    cluster_full[valid_flat] = cluster_valid

    localI_raster = localI_full.reshape((nrows, ncols))
    pval_raster = pval_full.reshape((nrows, ncols))
    zscore_raster = zscore_full.reshape((nrows, ncols))
    cluster_raster = cluster_full.reshape((nrows, ncols))

    t_prep = time.perf_counter() - t0
    logger.info("Output prep time: %s", format_seconds(t_prep))

    t0 = time.perf_counter()

    cluster_profile = profile.copy()
    cluster_profile.update(dtype="uint8", count=1, nodata=0, compress="lzw")

    float_profile = profile.copy()
    float_profile.update(dtype="float32", count=1, nodata=nodata_out, compress="lzw")

    with rasterio.open(output_cluster_tif, "w", **cluster_profile) as dst:
        dst.write(cluster_raster, 1)
    with rasterio.open(output_localI_tif, "w", **float_profile) as dst:
        dst.write(localI_raster, 1)
    with rasterio.open(output_pvalue_tif, "w", **float_profile) as dst:
        dst.write(pval_raster, 1)
    with rasterio.open(output_zscore_tif, "w", **float_profile) as dst:
        dst.write(zscore_raster, 1)

    t_write = time.perf_counter() - t0
    logger.info("Write time: %s", format_seconds(t_write))

    total_elapsed = time.perf_counter() - total_start
    logger.info("================ Run Summary ================")
    logger.info("Valid cells processed : %s", f"{n_valid:,}")
    logger.info("Read time             : %s", format_seconds(t_read))
    logger.info("Mask time             : %s", format_seconds(t_mask))
    logger.info("Weight build time     : %s", format_seconds(t_w))
    logger.info("Local Moran time      : %s", format_seconds(t_lisa))
    logger.info("Output prep time      : %s", format_seconds(t_prep))
    logger.info("Write time            : %s", format_seconds(t_write))
    logger.info("TOTAL runtime         : %s", format_seconds(total_elapsed))

    logger.info("Cluster code meaning:")
    logger.info("  0 = NoData")
    logger.info("  1 = High-High")
    logger.info("  2 = Low-Low")
    logger.info("  3 = High-Low")
    logger.info("  4 = Low-High")
    logger.info("  5 = Not significant")

    logger.info("Resampled raster : %s", output_resampled_tif)
    logger.info("Cluster raster   : %s", output_cluster_tif)
    logger.info("Local I raster   : %s", output_localI_tif)
    logger.info("P-value raster   : %s", output_pvalue_tif)
    logger.info("Z-score raster   : %s", output_zscore_tif)


def main() -> None:
    """Run the Local Moran's I diagnostic on a single raster, writing outputs into a target directory."""
    parser = argparse.ArgumentParser(description="Compute permutation-based Local Moran's I for a raster.")
    parser.add_argument("input_tif", type=Path, help="Raster to analyze (e.g. a factor or susceptibility surface).")
    parser.add_argument("output_dir", type=Path, help="Directory to write the resampled raster and diagnostics into.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH, help="Path to a pipeline config YAML.")
    args = parser.parse_args()

    setup_logging()
    config = get_section(load_config(args.config), "evaluation")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    compute_local_morans_1000m_with_permutations(
        input_tif=args.input_tif,
        output_resampled_tif=args.output_dir / "resampled.tif",
        output_cluster_tif=args.output_dir / "local_morans_cluster.tif",
        output_localI_tif=args.output_dir / "local_morans_I.tif",
        output_pvalue_tif=args.output_dir / "local_morans_pvalue.tif",
        output_zscore_tif=args.output_dir / "local_morans_zscore.tif",
        target_resolution=config["target_resolution_m"],
        nodata_out=config["nodata_value"],
        permutations=config["permutations"],
        sig_level=config["significance_level"],
        n_jobs=-1,
    )


if __name__ == "__main__":
    main()
