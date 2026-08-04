import math
import time
import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.transform import from_origin
from rasterio.warp import reproject
from scipy import sparse
from libpysal.weights import WSP
from esda.moran import Moran_Local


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
    wsp = WSP(csr)
    return wsp


def resample_to_1000m_mean(
    input_tif,
    output_resampled_tif,
    target_resolution=1000.0,
    nodata_out=-9999.0
):
    """
    Resample a continuous probability raster to 1000 m using mean aggregation.
    Requires projected CRS in meters.
    """
    t0 = time.perf_counter()

    with rasterio.open(input_tif) as src:
        src_data = src.read(1).astype(np.float64)
        src_transform = src.transform
        src_crs = src.crs
        src_nodata = src.nodata
        src_profile = src.profile.copy()

        # source pixel size
        xres = abs(src_transform.a)
        yres = abs(src_transform.e)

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


def compute_local_morans_1000m_with_permutations(
    input_tif,
    output_resampled_tif,
    output_cluster_tif,
    output_localI_tif,
    output_pvalue_tif,
    output_zscore_tif,
    target_resolution=1000.0,
    nodata_out=-9999.0,
    permutations=999,
    sig_level=0.05,
    n_jobs=-1
):
    total_start = time.perf_counter()

    print("\n================ 1000 m Local Moran's I with Permutations ================\n")
    print(f"Input raster     : {input_tif}")
    print(f"Target resolution: {target_resolution} m")
    print(f"Permutations     : {permutations}")
    print(f"Adjacency        : rook, valid-cells only")
    print(f"Significance     : p < {sig_level}\n")

    # ------------------------------------------------------------------
    # 1. Resample to 1000 m using mean
    # ------------------------------------------------------------------
    resample_to_1000m_mean(
        input_tif=input_tif,
        output_resampled_tif=output_resampled_tif,
        target_resolution=target_resolution,
        nodata_out=nodata_out
    )

    # ------------------------------------------------------------------
    # 2. Read resampled raster
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    with rasterio.open(output_resampled_tif) as src:
        arr = src.read(1).astype(np.float64)
        profile = src.profile.copy()
        raster_nodata = src.nodata
        nrows, ncols = src.height, src.width
    t_read = time.perf_counter() - t0

    print(f"1000 m raster shape : {nrows} x {ncols}")
    print(f"Read time          : {format_seconds(t_read)}")

    # ------------------------------------------------------------------
    # 3. Valid mask
    # ------------------------------------------------------------------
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
        raise ValueError("No valid cells found in 1000 m raster.")
    if np.std(y) == 0:
        raise ValueError("Resampled raster has zero variance; Local Moran's I cannot be computed.")

    t_mask = time.perf_counter() - t0
    print(f"Valid cells        : {n_valid:,}")
    print(f"Mask time          : {format_seconds(t_mask)}")

    # ------------------------------------------------------------------
    # 4. Build valid-cell rook weights
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    print("\nBuilding valid-cell rook sparse weights...")
    wsp = build_valid_rook_sparse_weights(valid_mask)
    w = wsp.to_W()
    w.transform = "r"
    t_w = time.perf_counter() - t0
    print(f"Weight build time  : {format_seconds(t_w)}")

    # ------------------------------------------------------------------
    # 5. Local Moran with permutations
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    print("\nRunning Local Moran's I with permutations...")
    lisa = Moran_Local(
        y,
        w,
        permutations=permutations,
        keep_simulations=True,
        n_jobs=n_jobs
    )
    t_lisa = time.perf_counter() - t0
    print(f"Local Moran time   : {format_seconds(t_lisa)}")

    # ------------------------------------------------------------------
    # 6. Prepare outputs
    # ------------------------------------------------------------------
    t0 = time.perf_counter()

    localI_full = np.full(values_flat.shape, nodata_out, dtype=np.float32)
    pval_full = np.full(values_flat.shape, nodata_out, dtype=np.float32)
    zscore_full = np.full(values_flat.shape, nodata_out, dtype=np.float32)
    cluster_full = np.zeros(values_flat.shape, dtype=np.uint8)

    localI_full[valid_flat] = np.asarray(lisa.Is, dtype=np.float32)
    pval_full[valid_flat] = np.asarray(lisa.p_sim, dtype=np.float32)

    # z_sim should now be available as array if keep_simulations=True
    zsim_arr = np.asarray(lisa.z_sim)
    if zsim_arr.ndim == 0:
        raise ValueError(
            "lisa.z_sim is scalar. Make sure Moran_Local was run with keep_simulations=True."
        )
    if zsim_arr.size != n_valid:
        raise ValueError(
            f"lisa.z_sim size mismatch: expected {n_valid}, got {zsim_arr.size}"
        )

    zscore_full[valid_flat] = zsim_arr.astype(np.float32)

    # lisa.q: 1=HH, 2=LH, 3=LL, 4=HL
    sig = np.asarray(lisa.p_sim) < sig_level
    q = np.asarray(lisa.q)

    cluster_valid = np.full(n_valid, 5, dtype=np.uint8)  # 5 = not significant
    cluster_valid[(q == 1) & sig] = 1  # HH
    cluster_valid[(q == 3) & sig] = 2  # LL
    cluster_valid[(q == 4) & sig] = 3  # HL
    cluster_valid[(q == 2) & sig] = 4  # LH

    cluster_full[valid_flat] = cluster_valid

    localI_raster = localI_full.reshape((nrows, ncols))
    pval_raster = pval_full.reshape((nrows, ncols))
    zscore_raster = zscore_full.reshape((nrows, ncols))
    cluster_raster = cluster_full.reshape((nrows, ncols))

    t_prep = time.perf_counter() - t0
    print(f"Output prep time   : {format_seconds(t_prep)}")



    # ------------------------------------------------------------------
    # 7. Write outputs
    # ------------------------------------------------------------------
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
    print(f"Write time         : {format_seconds(t_write)}")

    # ------------------------------------------------------------------
    # 8. Summary
    # ------------------------------------------------------------------
    total_elapsed = time.perf_counter() - total_start

    print("\n================ Run Summary ================\n")
    print(f"Valid cells processed : {n_valid:,}")
    print(f"Read time             : {format_seconds(t_read)}")
    print(f"Mask time             : {format_seconds(t_mask)}")
    print(f"Weight build time     : {format_seconds(t_w)}")
    print(f"Local Moran time      : {format_seconds(t_lisa)}")
    print(f"Output prep time      : {format_seconds(t_prep)}")
    print(f"Write time            : {format_seconds(t_write)}")
    print(f"TOTAL runtime         : {format_seconds(total_elapsed)}\n")

    print("Cluster code meaning:")
    print("  0 = NoData")
    print("  1 = High-High")
    print("  2 = Low-Low")
    print("  3 = High-Low")
    print("  4 = Low-High")
    print("  5 = Not significant\n")

    print(f"1000 m raster     : {output_resampled_tif}")
    print(f"Cluster raster   : {output_cluster_tif}")
    print(f"Local I raster   : {output_localI_tif}")
    print(f"P-value raster   : {output_pvalue_tif}")
    print(f"Z-score raster   : {output_zscore_tif}")


if __name__ == "__main__":
    BASE = r"./data/final_susceptibility"

    compute_local_morans_1000m_with_permutations(
        input_tif=r"./data/final_susceptibility/flood_soil_piping.tif",
        output_resampled_tif=r"./outputs/analysis/moran/global_morans_1000m.tif",
        output_cluster_tif=r"./outputs/analysis/moran/local_morans_cluster_1000m_999perm.tif",
        output_localI_tif=r"./outputs/analysis/moran/local_morans_I_1000m_999perm.tif",
        output_pvalue_tif=r"./outputs/analysis/moran/local_morans_pvalue_1000m_999perm.tif",
        output_zscore_tif=r"./outputs/analysis/moran/local_morans_zscore_1000m_999perm.tif",
        target_resolution=1000.0,
        nodata_out=-9999.0,
        permutations=999,   # change to 999 later if feasible
        sig_level=0.05,
        n_jobs=-1
    )
