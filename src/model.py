"""Model training, persistence and inference for the real estate predictor.

Two estimators are supported: a Linear Regression baseline and a Random Forest
regressor (the model that actually meets the error target). The saved artifact
bundles the fitted preprocessor with the estimator so predictions are fully
self-contained.
"""

from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression

from src import config
from src.logger import get_logger
from src.preprocessing import Preprocessor

logger = get_logger(__name__)


@dataclass
class ModelArtifact:
    """Everything needed to predict a price from raw property features."""

    model: object
    preprocessor: Preprocessor
    feature_columns: list[str]
    model_name: str


def build_model(name: str = "random_forest"):
    """Instantiate an untrained regressor by name."""
    name = name.lower()
    if name == "linear_regression":
        return LinearRegression()
    if name == "random_forest":
        return RandomForestRegressor(**config.RANDOM_FOREST_PARAMS)
    raise ValueError(
        f"Unknown model '{name}'. Choose 'linear_regression' or 'random_forest'."
    )


def train_model(x_train: pd.DataFrame, y_train: pd.Series, name: str = "random_forest"):
    """Fit and return a regressor on the training data."""
    logger.info("Training model: %s", name)
    model = build_model(name)
    model.fit(x_train, y_train)
    logger.info("Training complete")
    return model


def save_artifact(artifact: ModelArtifact, path: Path | str = config.MODEL_FILE) -> None:
    """Serialise a :class:`ModelArtifact` to disk with pickle."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with open(path, "wb") as fh:
            pickle.dump(artifact, fh)
        logger.info("Saved model artifact to %s", path)
    except OSError as exc:
        logger.error("Could not save model artifact: %s", exc)
        raise


def load_artifact(path: Path | str = config.MODEL_FILE) -> ModelArtifact:
    """Load a previously saved :class:`ModelArtifact`."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"No trained model found at '{path}'. Run 'python train.py' first."
        )
    with open(path, "rb") as fh:
        artifact = pickle.load(fh)
    logger.info("Loaded model artifact (%s) from %s", artifact.model_name, path)
    return artifact


def predict(artifact: ModelArtifact, raw_df: pd.DataFrame) -> dict:
    """Predict the sale price for one or more raw property rows."""
    features = artifact.preprocessor.transform(raw_df)
    preds = artifact.model.predict(features)
    return {
        "price": float(preds[0]),
        "all_prices": preds,
    }
