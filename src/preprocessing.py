"""Data preprocessing for the real estate dataset.

The housing data is already fully numeric with no missing values, so
preprocessing is intentionally light: it separates features from the target and
guarantees a stable column order so that training and inference always agree.

A :class:`Preprocessor` class is kept (mirroring the other projects in this
assignment) so the prediction code can transform a single new property exactly
the way the model was trained.
"""

from __future__ import annotations

import pandas as pd

from src import config
from src.logger import get_logger

logger = get_logger(__name__)


class Preprocessor:
    """Light-weight, stateful transformer for the housing data."""

    def __init__(self) -> None:
        self.feature_columns: list[str] = list(config.FEATURE_COLUMNS)
        self._fitted = False

    def fit(self, df: pd.DataFrame) -> "Preprocessor":
        """Record the feature column order from the training data."""
        logger.info("Fitting preprocessor on %d rows", len(df))
        # Keep only known feature columns, in the configured order.
        self.feature_columns = [c for c in config.FEATURE_COLUMNS if c in df.columns]
        self._fitted = True
        logger.info("Preprocessor fitted: %d feature columns", len(self.feature_columns))
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Return the features in the exact training column order."""
        if not self._fitted:
            raise RuntimeError("Preprocessor must be fitted before transform().")
        # Reindex enforces the right columns and order; missing ones default to 0.
        return df.reindex(columns=self.feature_columns, fill_value=0)

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        return self.fit(df).transform(df)


def split_features_target(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Split a dataframe into the feature matrix ``x`` and target vector ``y``."""
    x = df.drop(columns=[config.TARGET])
    y = df[config.TARGET]
    return x, y
