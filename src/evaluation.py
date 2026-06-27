"""Model evaluation utilities for the real estate regressor.

Reports the regression metrics relevant to the assignment: Mean Absolute Error
(the headline metric, target < $70,000), Root Mean Squared Error and the R^2
score.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src import config
from src.logger import get_logger

logger = get_logger(__name__)


def evaluate(model, x: pd.DataFrame, y: pd.Series, label: str = "test") -> dict:
    """Compute MAE, RMSE and R^2 for a fitted model on the given data."""
    y_pred = model.predict(x)
    mae = mean_absolute_error(y, y_pred)
    rmse = float(np.sqrt(mean_squared_error(y, y_pred)))
    r2 = r2_score(y, y_pred)

    logger.info("[%s] MAE:  $%s", label, f"{mae:,.0f}")
    logger.info("[%s] RMSE: $%s", label, f"{rmse:,.0f}")
    logger.info("[%s] R^2:  %.4f", label, r2)

    if label == "test":
        if mae < config.TARGET_MAE:
            logger.info("Target MAE of $%s met.", f"{config.TARGET_MAE:,.0f}")
        else:
            logger.warning(
                "Test MAE $%s is above the $%s target.",
                f"{mae:,.0f}",
                f"{config.TARGET_MAE:,.0f}",
            )

    return {"mae": mae, "rmse": rmse, "r2": r2}
