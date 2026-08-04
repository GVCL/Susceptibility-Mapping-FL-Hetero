"""Merge prediction rasters across chosen experiment folders, filtered by a filename keyword."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from src.postprocessing.mosaic import merge_rasters
from src.utils.config import DEFAULT_CONFIG_PATH, get_section, load_config
from src.utils.logging_config import setup_logging

logger = logging.getLogger(__name__)


def main() -> None:
    """Interactively pick experiment folders and a filename keyword, then mosaic the matches."""
    parser = argparse.ArgumentParser(description="Merge rasters across experiment folders by filename keyword.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH, help="Path to a pipeline config YAML.")
    args = parser.parse_args()

    setup_logging()
    config = get_section(load_config(args.config), "postprocessing")
    base_dir = Path(config["experiment_raster_root"])

    subfolders = sorted(f.name for f in base_dir.iterdir() if f.is_dir())
    logger.info("Available folders:")
    for i, folder in enumerate(subfolders):
        logger.info("[%d] %s", i, folder)

    selection = input("\nEnter folder numbers to include (comma separated): ")
    indices = [int(x.strip()) for x in selection.split(",") if x.strip().isdigit()]
    selected_folders = [subfolders[i] for i in indices]
    logger.info("Selected: %s", selected_folders)

    keyword = input("\nEnter keyword to search in filenames (e.g., experiment_1): ").strip()

    tif_files = []
    for folder in selected_folders:
        tif_files.extend((base_dir / folder).glob(f"*{keyword}*.tif"))

    if not tif_files:
        logger.error("No .tif files found with keyword '%s' in selected folders.", keyword)
        return

    logger.info("Found %d raster(s) with keyword '%s':", len(tif_files), keyword)
    for tif_file in tif_files:
        logger.info(" - %s", tif_file.name)

    output_base = input("\nEnter output folder path where the merged raster should be saved: ").strip()
    if not output_base:
        logger.error("No output folder provided. Exiting.")
        return

    output_path = Path(output_base) / f"merged_{keyword}.tif"
    merge_rasters(tif_files, output_path, extra_meta={"compress": "lzw"})


if __name__ == "__main__":
    main()
