"""Shared raster mosaicking helper for the postprocessing stage."""

from __future__ import annotations

import logging
from pathlib import Path

import rasterio
from rasterio.merge import merge

logger = logging.getLogger(__name__)


def merge_rasters(tif_paths: list[Path], output_path: Path, extra_meta: dict | None = None) -> Path:
    """
    Mosaic a list of rasters into one GeoTIFF, using the first file's metadata as a template.

    Parameters
    ----------
    tif_paths : list[Path]
        Rasters to merge.
    output_path : Path
        Destination path for the mosaic.
    extra_meta : dict, optional
        Additional/overriding keys for the output raster's profile (e.g. ``nodata`` or ``compress``).

    Returns
    -------
    Path
        ``output_path``.
    """
    src_files = [rasterio.open(fp) for fp in tif_paths]
    try:
        mosaic, out_transform = merge(src_files)
        out_meta = src_files[0].meta.copy()
        out_meta.update(
            {
                "driver": "GTiff",
                "height": mosaic.shape[1],
                "width": mosaic.shape[2],
                "transform": out_transform,
            }
        )
        if extra_meta:
            out_meta.update(extra_meta)

        output_path.parent.mkdir(parents=True, exist_ok=True)
        with rasterio.open(output_path, "w", **out_meta) as dest:
            dest.write(mosaic)
    finally:
        for src in src_files:
            src.close()

    logger.info("Merged raster saved at: %s", output_path)
    return output_path
