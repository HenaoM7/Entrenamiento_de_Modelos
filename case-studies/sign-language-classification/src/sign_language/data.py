"""Dataset acquisition and raw ingestion.

The public dataset ships as a zip containing several CSV variants of the
same Sign Language MNIST data. We deliberately ingest the ``*_no_clean``
variant here: it is the most representative of a real "raw ingestion"
source, since it uses a semicolon delimiter and contains a handful of
corrupted rows that ``validate.py`` is responsible for catching.
"""

import zipfile
from pathlib import Path
from urllib.request import urlretrieve

import pandas as pd

from . import config


def download_dataset(force: bool = False) -> Path:
    """Download and extract the public dataset if not already present."""
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)

    if force or not config.RAW_ZIP_PATH.exists():
        urlretrieve(config.DATASET_URL, config.RAW_ZIP_PATH)

    if force or not config.EXTRACTED_DIR.exists():
        with zipfile.ZipFile(config.RAW_ZIP_PATH, "r") as zip_ref:
            zip_ref.extractall(config.EXTRACTED_DIR)

    return config.EXTRACTED_DIR


def load_raw_csv(path: Path) -> pd.DataFrame:
    """Load a pixel CSV, auto-detecting comma vs. semicolon delimiters.

    The source batches are inconsistently delimited (a real data-quality
    issue found during the audit of this dataset), so we sniff the header
    line rather than assuming a fixed separator.
    """
    with open(path, "r", encoding="utf-8") as f:
        header = f.readline()
    delimiter = ";" if header.count(";") > header.count(",") else ","
    return pd.read_csv(path, sep=delimiter, low_memory=False)
