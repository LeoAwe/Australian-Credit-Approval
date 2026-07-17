"""Download or validate the Australian Credit Approval dataset.

The Kaggle API requires a local Kaggle token. If the full dataset is not
available, the sample dataset can be used for repository smoke tests.
"""

from __future__ import annotations

import logging
import subprocess
from pathlib import Path

from src.utils import configure_logging, get_project_root

KAGGLE_DATASET = "bfueojjsjdjsl/australian-credit-approval-data-set"


def download_from_kaggle() -> Path:
    """Download the dataset with the Kaggle CLI and return the raw folder path."""
    root = get_project_root()
    raw_dir = root / "data" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    command = ["kaggle", "datasets", "download", "-d", KAGGLE_DATASET, "-p", str(raw_dir), "--unzip"]
    logging.info("Running Kaggle download: %s", " ".join(command))
    try:
        subprocess.run(command, check=True)
    except FileNotFoundError as exc:
        raise RuntimeError("Kaggle CLI is not installed. Run `pip install kaggle`.") from exc
    except subprocess.CalledProcessError as exc:
        raise RuntimeError("Kaggle download failed. Check your Kaggle API token and dataset access.") from exc
    return raw_dir


def main() -> None:
    """Entry point for dataset download."""
    configure_logging()
    path = download_from_kaggle()
    logging.info("Dataset files saved to %s", path)


if __name__ == "__main__":
    main()
