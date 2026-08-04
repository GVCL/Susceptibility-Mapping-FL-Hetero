"""Merge all per-grid prediction rasters for one experiment into a single zone-wide mosaic."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from src.postprocessing.mosaic import merge_rasters
from src.utils.config import DEFAULT_CONFIG_PATH, get_section, load_config
from src.utils.logging_config import setup_logging

logger = logging.getLogger(__name__)


def main() -> None:
    """Interactively pick an experiment subfolder and mosaic every grid's raster for it."""
    parser = argparse.ArgumentParser(description="Merge per-grid rasters into one zone-wide mosaic.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH, help="Path to a pipeline config YAML.")
    args = parser.parse_args()

    setup_logging()
    config = get_section(load_config(args.config), "postprocessing")
    grids_dir = Path(config["grid_raster_root"])

    experiment_name = input("Enter which experiment is being performed: ").strip()
    tif_files = list(grids_dir.glob(f"*/{experiment_name}/*.tif"))
    logger.info("Found %d raster files in '%s' folders.", len(tif_files), experiment_name)

    if not tif_files:
        logger.error("No .tif files found for experiment '%s'.", experiment_name)
        return

    output_path = grids_dir / f"combined_mosaic_{experiment_name}.tif"
    merge_rasters(tif_files, output_path, extra_meta={"nodata": -9999})


if __name__ == "__main__":
    main()
