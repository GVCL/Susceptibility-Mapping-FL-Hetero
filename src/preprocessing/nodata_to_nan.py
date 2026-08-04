"""Convert declared raster NoData pixels to floating-point NaN.

Downstream gap-filling (see :mod:`src.preprocessing.gap_filling`) operates on
NaN rather than an arbitrary sentinel NoData value, so this is run first on
every raw factor raster.
"""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

import numpy as np
import rasterio

from src.utils.config import DEFAULT_CONFIG_PATH, get_section, load_config
from src.utils.logging_config import setup_logging

logger = logging.getLogger(__name__)

DEFAULT_FACTOR_SUBFOLDERS = ("ToBeNormalized", "NotToBeNormalized")


def convert_nodata_to_nan(input_tif: str | Path, output_tif: str | Path) -> Path | None:
    """
    Replace a single raster's declared NoData pixels with NaN.

    Parameters
    ----------
    input_tif : str or Path
        Source raster with a declared ``nodata`` value.
    output_tif : str or Path
        Destination path for the converted raster.

    Returns
    -------
    Path or None
        Path to the written raster, or ``None`` if the source has no
        declared NoData value (in which case nothing is written).
    """
    input_tif = Path(input_tif)
    output_tif = Path(output_tif)

    with rasterio.open(input_tif) as src:
        data = src.read(1)
        nodata = src.nodata
        if nodata is None:
            logger.warning("No NoData value in %s, skipping", input_tif.name)
            return None

        data = np.where(data == nodata, np.nan, data)
        profile = src.profile
        profile.update(nodata=nodata)

    output_tif.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(output_tif, "w", **profile) as dst:
        dst.write(data, 1)

    logger.info("Processed: %s -> %s", input_tif.name, output_tif)
    return output_tif


def batch_convert_nodata_to_nan(
    input_root: str | Path,
    output_root: str | Path,
    factor_subfolders: tuple[str, ...] = DEFAULT_FACTOR_SUBFOLDERS,
) -> list[Path]:
    """
    Apply :func:`convert_nodata_to_nan` to every ``.tif`` under a factor tree.

    Expects ``input_root`` to contain the given subfolders (e.g. rasters that
    do vs. don't need later normalization), mirroring that structure under
    ``output_root``.

    Parameters
    ----------
    input_root : str or Path
        Root folder containing the ``factor_subfolders`` directories.
    output_root : str or Path
        Root folder to mirror the converted rasters into.
    factor_subfolders : tuple[str, ...], optional
        Subfolder names to process under ``input_root``.

    Returns
    -------
    list[Path]
        Paths of all rasters successfully converted.
    """
    input_root = Path(input_root)
    output_root = Path(output_root)
    converted: list[Path] = []

    for subfolder in factor_subfolders:
        input_folder = input_root / subfolder
        output_folder = output_root / subfolder
        output_folder.mkdir(parents=True, exist_ok=True)

        for input_tif in sorted(input_folder.glob("*.tif")):
            output_tif = output_folder / input_tif.name
            result = convert_nodata_to_nan(input_tif, output_tif)
            if result is not None:
                converted.append(result)

    return converted


def main() -> None:
    """Run batch NoData-to-NaN conversion using paths from the pipeline config."""
    parser = argparse.ArgumentParser(description="Convert raster NoData pixels to NaN.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH, help="Path to a pipeline config YAML.")
    args = parser.parse_args()

    setup_logging()
    config = get_section(load_config(args.config), "preprocessing")

    start = time.time()
    converted = batch_convert_nodata_to_nan(
        input_root=config["raw_factor_root"],
        output_root=config["improved_factor_root"],
    )
    logger.info("Converted %d raster(s)", len(converted))
    logger.info("Total execution time: %.2f seconds", time.time() - start)


if __name__ == "__main__":
    main()
