import os
import numpy as np
import rasterio
from rasterio.mask import mask
import geopandas as gpd
import matplotlib.pyplot as plt
from mapclassify import NaturalBreaks

# =====================================================
# CONFIG
# =====================================================

# -------- change these --------
S1_FLOOD_TIF = r"./data/final_susceptibility/Flood/S1_Euc.tif"
S1_LAND_TIF  = r"./data/final_susceptibility/Landslide/S1_Euc.tif"

S2_FLOOD_TIF = r"./data/final_susceptibility/Flood/S2_Euc.tif"
S2_LAND_TIF  = r"./data/final_susceptibility/Landslide/S2_Euc.tif"

S3_FLOOD_TIF = r"./data/final_susceptibility/Flood/S3_Euc.tif"
S3_LAND_TIF  = r"./data/final_susceptibility/Landslide/S3_Euc.tif"

S4_FLOOD_TIF = r"./data/final_susceptibility/Flood/S4_Euc.tif"
S4_LAND_TIF  = r"./data/final_susceptibility/Landslide/S4_Euc.tif"

BOUNDARY_SHP = r"./data/boundary/Kerala_Boundary_32643.shp"
# BOUNDARY_SHP = None

OUT_DIR = r"./outputs/analysis/jenks"
os.makedirs(OUT_DIR, exist_ok=True)

K = 3
LABELS = ["L", "M", "H"]
POWER_GAMMA = 0.4

USE_SAMPLING = True
MAX_SAMPLES_PER_HAZARD = 500000
RANDOM_SEED = 42

EXPERIMENTS = {
    "S1": {"flood": S1_FLOOD_TIF, "land": S1_LAND_TIF},
    "S2": {"flood": S2_FLOOD_TIF, "land": S2_LAND_TIF},
    "S3": {"flood": S3_FLOOD_TIF, "land": S3_LAND_TIF},
    "S4": {"flood": S4_FLOOD_TIF, "land": S4_LAND_TIF},
}

# =====================================================
# HELPERS
# =====================================================

def read_single_band(path):
    with rasterio.open(path) as src:
        if src.count != 1:
            raise RuntimeError(f"{os.path.basename(path)} is not single-band. Found {src.count} bands.")
        arr = src.read(1).astype("float32")
        profile = src.profile.copy()
        transform = src.transform
        crs = src.crs
        nodata = src.nodata
    return arr, profile, transform, crs, nodata


def validate_same_grid(profile1, transform1, crs1, profile2, transform2, crs2, name1="", name2=""):
    if profile1["width"] != profile2["width"] or profile1["height"] != profile2["height"]:
        raise RuntimeError(f"Shape mismatch between {name1} and {name2}.")
    if transform1 != transform2:
        raise RuntimeError(f"Transform mismatch between {name1} and {name2}.")
    if crs1 != crs2:
        raise RuntimeError(f"CRS mismatch between {name1} and {name2}.")


def apply_nodata_to_nan(arr, nodata):
    out = arr.astype("float32").copy()
    if nodata is not None:
        out[out == nodata] = np.nan
    return out


def clip_array_with_boundary(arr, profile, boundary_shp):
    with rasterio.io.MemoryFile() as memfile:
        with memfile.open(**profile) as tmp:
            tmp.write(arr, 1)

            boundary_gdf = gpd.read_file(boundary_shp).to_crs(tmp.crs).dissolve()

            data, transform = mask(
                tmp,
                boundary_gdf.geometry,
                crop=True,
                filled=True,
                nodata=np.nan
            )

            out_profile = tmp.profile.copy()
            out_profile.update({
                "height": data.shape[1],
                "width": data.shape[2],
                "transform": transform,
                "nodata": np.nan
            })

    return data[0].astype("float32"), out_profile


def sample_valid(arr, max_samples, rng):
    vals = arr[np.isfinite(arr)]
    if vals.size == 0:
        return np.empty((0,), dtype=np.float32)
    if (not USE_SAMPLING) or vals.size <= max_samples:
        return vals
    idx = rng.choice(vals.size, size=max_samples, replace=False)
    return vals[idx]


def compute_shared_jenks_bins(arr_list, k, gamma, max_samples, seed=42):
    rng = np.random.default_rng(seed)

    all_samples = []
    for arr in arr_list:
        s = sample_valid(arr, max_samples, rng)
        if s.size > 0:
            all_samples.append(s)

    if len(all_samples) == 0:
        raise RuntimeError("No valid pixels found for Jenks classification.")

    vals = np.concatenate(all_samples)
    vals_t = np.clip(vals, 0, None) ** gamma
    bins = NaturalBreaks(vals_t, k=k).bins
    return bins


def classify_with_bins(arr, bins, k, gamma):
    out = np.full(arr.shape, -1, dtype=np.int16)
    valid = np.isfinite(arr)
    if np.any(valid):
        vals = np.clip(arr[valid], 0, None) ** gamma
        cls = np.digitize(vals, bins, right=True)
        out[valid] = np.clip(cls, 0, k - 1)
    return out


def build_bivariate_palette_3x3():
    return np.array([
        [[230, 230, 190], [170, 210, 210], [ 90, 160, 220]],
        [[240, 180, 120], [190, 190, 170], [130, 130, 210]],
        [[220,  80,  60], [180,  90, 140], [120,  40, 180]],
    ], dtype=np.uint8)


def save_single_band(path, arr, profile, dtype, nodata):
    p = profile.copy()
    p.update(count=1, dtype=dtype, nodata=nodata)
    with rasterio.open(path, "w", **p) as dst:
        dst.write(arr.astype(dtype), 1)


def save_two_band(path, arr1, arr2, profile):
    p = profile.copy()
    p.update(count=2, dtype="float32", nodata=np.nan)
    with rasterio.open(path, "w", **p) as dst:
        dst.write(arr1.astype("float32"), 1)
        dst.write(arr2.astype("float32"), 2)
        dst.set_band_description(1, "Flood")
        dst.set_band_description(2, "Landslide")


def save_area_png(f_cls, l_cls, out_png):
    palette = build_bivariate_palette_3x3()

    counts = np.zeros((K, K), dtype=np.int64)
    for i in range(K):       # landslide rows
        for j in range(K):   # flood cols
            counts[i, j] = np.sum((l_cls == i) & (f_cls == j))

    total = counts.sum()
    perc = (counts / total * 100.0) if total > 0 else np.zeros_like(counts, dtype=float)

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.imshow(palette, origin="lower")

    ax.set_xticks(range(K))
    ax.set_yticks(range(K))
    ax.set_xticklabels(LABELS, fontsize=14)
    ax.set_yticklabels(LABELS, fontsize=14)
    ax.set_xlabel("Flood", fontsize=16)
    ax.set_ylabel("Landslide", fontsize=16)
    ax.set_title("Area percentage of each 3×3 bivariate susceptibility class", fontsize=14)

    for i in range(K):
        for j in range(K):
            txt_color = "white" if palette[i, j].mean() < 140 else "black"
            ax.text(
                j, i, f"{perc[i, j]:.1f}%",
                ha="center", va="center",
                fontsize=14, weight="bold", color=txt_color
            )

    ax.set_xticks(np.arange(-0.5, K, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, K, 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=0.8)
    ax.tick_params(which="both", length=0)

    plt.tight_layout()
    plt.savefig(out_png, dpi=600)
    plt.close()

# =====================================================
# READ ALL INPUTS
# =====================================================

data = {}

for exp_name, paths in EXPERIMENTS.items():
    flood, f_profile, f_transform, f_crs, f_nodata = read_single_band(paths["flood"])
    land,  l_profile, l_transform, l_crs, l_nodata = read_single_band(paths["land"])

    validate_same_grid(
        f_profile, f_transform, f_crs,
        l_profile, l_transform, l_crs,
        f"{exp_name} flood", f"{exp_name} landslide"
    )

    flood = apply_nodata_to_nan(flood, f_nodata)
    land  = apply_nodata_to_nan(land,  l_nodata)

    base_profile = f_profile.copy()
    base_profile.update(dtype="float32", nodata=np.nan)

    if BOUNDARY_SHP is not None:
        print(f"Clipping {exp_name} flood...")
        flood, clipped_profile = clip_array_with_boundary(flood, base_profile, BOUNDARY_SHP)

        print(f"Clipping {exp_name} landslide...")
        land, clipped_profile2 = clip_array_with_boundary(land, base_profile, BOUNDARY_SHP)

        validate_same_grid(
            clipped_profile, clipped_profile["transform"], f_crs,
            clipped_profile2, clipped_profile2["transform"], l_crs,
            f"{exp_name} clipped flood", f"{exp_name} clipped landslide"
        )

        work_profile = clipped_profile.copy()
    else:
        work_profile = base_profile.copy()

    data[exp_name] = {
        "flood": flood,
        "land": land,
        "profile": work_profile
    }

# =====================================================
# OPTIONAL: VALIDATE S1 AND S2 ARE ON SAME GRID AFTER CLIP
# =====================================================

# validate_same_grid(
#     data["S1"]["profile"], data["S1"]["profile"]["transform"], f_crs,
#     data["S2"]["profile"], data["S2"]["profile"]["transform"], f_crs,
#     data["S3"]["profile"], data["S3"]["profile"]["transform"], f_crs,
#     data["S4"]["profile"], data["S4"]["profile"]["transform"], f_crs,
#     "S1 output grid", "S2 output grid","S3 output grid", "S4 output grid"
# )

# =====================================================
# SHARED JENKS BREAKS ACROSS S1 + S2
# =====================================================

print("Computing shared Jenks breaks across S1 and S2...")

f_bins = compute_shared_jenks_bins(
    [data["S1"]["flood"], data["S2"]["flood"], data["S3"]["flood"], data["S4"]["flood"]],
    k=K, gamma=POWER_GAMMA,
    max_samples=MAX_SAMPLES_PER_HAZARD,
    seed=RANDOM_SEED
)

l_bins = compute_shared_jenks_bins(
    [data["S1"]["land"], data["S2"]["land"], data["S3"]["land"], data["S4"]["land"]],
    k=K, gamma=POWER_GAMMA,
    max_samples=MAX_SAMPLES_PER_HAZARD,
    seed=RANDOM_SEED
)

print("Flood shared Jenks bins:", f_bins)
print("Landslide shared Jenks bins:", l_bins)

# =====================================================
# PROCESS EACH EXPERIMENT WITH SAME BINS
# =====================================================

for exp_name, d in data.items():
    flood = d["flood"]
    land = d["land"]
    work_profile = d["profile"]

    print(f"\nProcessing {exp_name}...")

    # 1) save 2-band tif
    two_band_path = os.path.join(OUT_DIR, f"{exp_name}_flood_landslide_2band.tif")
    save_two_band(two_band_path, flood, land, work_profile)

    # 2) classify
    f_cls = classify_with_bins(flood, f_bins, K, POWER_GAMMA)
    l_cls = classify_with_bins(land,  l_bins, K, POWER_GAMMA)

    valid = (f_cls >= 0) & (l_cls >= 0)

    # optional single-hazard 3-class outputs
    f_cls_out = np.zeros(f_cls.shape, dtype=np.uint8)
    l_cls_out = np.zeros(l_cls.shape, dtype=np.uint8)
    f_cls_out[valid] = (f_cls[valid] + 1).astype(np.uint8)
    l_cls_out[valid] = (l_cls[valid] + 1).astype(np.uint8)

    save_single_band(
        os.path.join(OUT_DIR, f"{exp_name}_flood_jenks_3class.tif"),
        f_cls_out, work_profile, dtype="uint8", nodata=0
    )
    save_single_band(
        os.path.join(OUT_DIR, f"{exp_name}_landslide_jenks_3class.tif"),
        l_cls_out, work_profile, dtype="uint8", nodata=0
    )

    # 3) 3x3 bivariate index
    index_map = np.zeros(f_cls.shape, dtype=np.uint8)
    index_map[valid] = (l_cls[valid] * K + f_cls[valid] + 1).astype(np.uint8)

    bivariate_path = os.path.join(OUT_DIR, f"{exp_name}_bivariate_index_3x3.tif")
    save_single_band(bivariate_path, index_map, work_profile, dtype="uint8", nodata=0)

    # 4) optional png
    png_path = os.path.join(OUT_DIR, f"{exp_name}_bivariate_area_3x3.png")
    save_area_png(f_cls, l_cls, png_path)

    # 5) print class counts
    unique_vals, counts = np.unique(index_map[index_map > 0], return_counts=True)
    print(f"Saved {exp_name} outputs.")
    print("Bivariate class counts:")
    for u, c in zip(unique_vals, counts):
        print(f"  Class {u}: {c}")

print("\nDONE ")
