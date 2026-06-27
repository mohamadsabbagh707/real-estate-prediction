"""Data loading utilities for the real estate dataset."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src import config
from src.logger import get_logger

logger = get_logger(__name__)


def load_data(path: Path | str = config.DATA_FILE) -> pd.DataFrame:
    """Load the housing dataset from a CSV file.

    Parameters
    ----------
    path:
        Location of the CSV file. Defaults to ``data/final.csv``.

    Returns
    -------
    pandas.DataFrame
        The raw dataset.

    Raises
    ------
    FileNotFoundError
        If the file does not exist.
    ValueError
        If the file is empty or the target/feature columns are missing.
    """
    path = Path(path)
    logger.info("Loading data from %s", path)

    if not path.exists():
        logger.error("Data file not found: %s", path)
        raise FileNotFoundError(
            f"Could not find data file at '{path}'. "
            "Make sure final.csv is in the data/ directory."
        )

    try:
        df = pd.read_csv(path)
    except pd.errors.EmptyDataError as exc:
        logger.error("Data file is empty: %s", path)
        raise ValueError(f"The data file '{path}' is empty.") from exc
    except Exception as exc:  # noqa: BLE001
        logger.error("Failed to read data file: %s", exc)
        raise

    if df.empty:
        raise ValueError(f"The data file '{path}' contains no rows.")

    # Validate that every expected column is present.
    expected = [config.TARGET, *config.FEATURE_COLUMNS]
    missing = [c for c in expected if c not in df.columns]
    if missing:
        raise ValueError(
            f"Dataset is missing expected columns: {missing}. "
            f"Found columns: {list(df.columns)}"
        )

    logger.info("Loaded %d rows and %d columns", df.shape[0], df.shape[1])
    return df
