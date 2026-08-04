import math
import time
import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.transform import from_origin
from rasterio.warp import reproject
from scipy import sparse
from libpysal.weights import WSP
from esda.moran import Moran


def format_seconds(seconds: float) -> str:
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = seconds % 60
    if h > 0:
        return f"{h}h {m}m {s:.2f}s"
    if m > 0:
        return f"{m}m {s:.2f}s"
    return f"{s:.2f}s"


def build_valid_rook_sparse_weights(valid_mask: np.ndarray):
    """
    Build exact rook-contiguity sparse weights using only valid raster cells.
    """
    nrows, ncols = valid_mask.shape

    valid_id = np.full((nrows, ncols), -1, dtype=np.int64)
    valid_positions = np.flatnonzero(valid_mask.ravel())
    n_valid = valid_positions.size
    valid_id.ravel()[valid_positions] = np.arange(n_valid, dtype=np.int64)

    rows = []
    cols = []

    # Right neighbors
    mask_right = valid_mask[:, :-1] & valid_mask[:, 1:]
    left_ids = valid_id[:, :-1][mask_right]
    right_ids = valid_id[:, 1:][mask_right]

    rows.append(left_ids)
    cols.append(right_ids)
    rows.append(right_ids)
    cols.append(left_ids)

    # Down neighbors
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
    input_tif,
    output_resampled_tif,
    target_resolution=1000.0,
    nodata_out=-9999.0
):
    """
    Resample a continuous raster to 1000 m using mean aggregation.
    Requires projected CRS in meters.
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
            resampling=Resampling.average
        )

        dst_profile = src_profile.copy()
        dst_profile.update(
            height=dst_height,
            width=dst_width,
            transform=dst_transform,
            dtype="float32",
            nodata=nodata_out,
            compress="lzw"
        )

    with rasterio.open(output_resampled_tif, "w", **dst_profile) as dst:
        dst.write(dst_data.astype(np.float32), 1)

    elapsed = time.perf_counter() - t0
    print(f"1000 m mean resampling completed in {format_seconds(elapsed)}")
    print(f"Resampled raster saved to: {output_resampled_tif}")

    return output_resampled_tif


def compute_global_morans_1000m_validrook(
    input_tif,
    output_resampled_tif,
    target_resolution=1000.0,
    nodata_out=-9999.0,
    permutations=999
):
    total_start = time.perf_counter()

    print("\n================ 1000 m Global Moran's I ================\n")
    print(f"Input raster      : {input_tif}")
    print(f"Target resolution : {target_resolution} m")
    print(f"Permutations      : {permutations}")
    print("Adjacency         : rook, valid-cells only\n")

    # 1. Resample to 1000 m
    resample_to_1000m_mean(
        input_tif=input_tif,
        output_resampled_tif=output_resampled_tif,
        target_resolution=target_resolution,
        nodata_out=nodata_out
    )

    # 2. Read resampled raster
    t0 = time.perf_counter()
    with rasterio.open(output_resampled_tif) as src:
        arr = src.read(1).astype(np.float64)
        raster_nodata = src.nodata
        nrows, ncols = src.height, src.width
    t_read = time.perf_counter() - t0

    print(f"1000 m raster shape : {nrows} x {ncols}")
    print(f"Read time           : {format_seconds(t_read)}")

    # 3. Valid mask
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
        raise ValueError("No valid cells found.")
    if np.std(y) == 0:
        raise ValueError("Raster has zero variance; Global Moran's I cannot be computed.")

    t_mask = time.perf_counter() - t0
    print(f"Valid cells         : {n_valid:,}")
    print(f"Mask time           : {format_seconds(t_mask)}")

    # 4. Build weights
    t0 = time.perf_counter()
    print("\nBuilding valid-cell rook sparse weights...")
    wsp = build_valid_rook_sparse_weights(valid_mask)
    w = wsp.to_W()
    w.transform = "r"
    t_w = time.perf_counter() - t0
    print(f"Weight build time   : {format_seconds(t_w)}")

    # 5. Compute Global Moran's I
    t0 = time.perf_counter()
    print("\nRunning Global Moran's I...")
    mi = Moran(y, w, permutations=permutations)
    t_moran = time.perf_counter() - t0
    print(f"Global Moran time   : {format_seconds(t_moran)}")

    # 6. Summary
    total_elapsed = time.perf_counter() - total_start

    print("\n================ Result Summary ================\n")
    print(f"Moran's I           : {mi.I:.6f}")
    print(f"Expected I          : {mi.EI:.6f}")
    print(f"Variance (normal)   : {mi.VI_norm:.6f}")
    print(f"Z-score (normal)    : {mi.z_norm:.6f}")
    print(f"P-value (normal)    : {mi.p_norm:.6e}")

    if hasattr(mi, "z_sim"):
        print(f"Z-score (perm)      : {mi.z_sim:.6f}")
    if hasattr(mi, "p_sim"):
        print(f"P-value (perm)      : {mi.p_sim:.6e}")

    print(f"\nValid cells         : {n_valid:,}")
    print(f"Read time           : {format_seconds(t_read)}")
    print(f"Mask time           : {format_seconds(t_mask)}")
    print(f"Weight build time   : {format_seconds(t_w)}")
    print(f"Moran compute time  : {format_seconds(t_moran)}")
    print(f"TOTAL runtime       : {format_seconds(total_elapsed)}")

    return mi


if __name__ == "__main__":
    BASE = r"./data/final_susceptibility"

    mi = compute_global_morans_1000m_validrook(
        input_tif=r"./data/final_susceptibility/flood_soil_piping.tif",
        output_resampled_tif=r"./outputs/analysis/moran/global_morans_1000m.tif",
        target_resolution=1000.0,
        nodata_out=-9999.0,
        permutations=999
    )
