"""Training pipeline entry point for the real estate price predictor.

Run with::

    python train.py                      # trains the random forest (default)
    python train.py --model linear_regression

It loads the data, separates features and target, trains the chosen model,
evaluates it on a hold-out test set and saves a self-contained model artifact.
"""

from __future__ import annotations

import argparse

from sklearn.model_selection import train_test_split

from src import config
from src.data_loader import load_data
from src.evaluation import evaluate
from src.logger import get_logger
from src.model import ModelArtifact, save_artifact, train_model
from src.preprocessing import Preprocessor, split_features_target

logger = get_logger("train")


def run(model_name: str = "random_forest") -> ModelArtifact:
    """Execute the full training pipeline and return the saved artifact."""
    logger.info("=== Starting training pipeline (model=%s) ===", model_name)

    # 1. Load
    df = load_data()

    # 2. Separate features and target
    x_raw, y = split_features_target(df)

    # 3. Train/test split, stratified on property type to balance condos/houses
    stratify = (
        x_raw[config.STRATIFY_COLUMN]
        if config.STRATIFY_COLUMN in x_raw.columns
        else None
    )
    x_train_raw, x_test_raw, y_train, y_test = train_test_split(
        x_raw,
        y,
        test_size=config.TEST_SIZE,
        random_state=config.RANDOM_STATE,
        stratify=stratify,
    )
    logger.info("Train rows: %d | Test rows: %d", len(x_train_raw), len(x_test_raw))

    # 4. Preprocess (fit on train only)
    preprocessor = Preprocessor()
    x_train = preprocessor.fit_transform(x_train_raw)
    x_test = preprocessor.transform(x_test_raw)

    # 5. Train
    model = train_model(x_train, y_train, name=model_name)

    # 6. Evaluate on both splits
    evaluate(model, x_train, y_train, label="train")
    results = evaluate(model, x_test, y_test, label="test")

    # 7. Bundle and persist
    artifact = ModelArtifact(
        model=model,
        preprocessor=preprocessor,
        feature_columns=preprocessor.feature_columns,
        model_name=model_name,
    )
    save_artifact(artifact)
    logger.info("=== Pipeline finished. Test MAE: $%s ===", f"{results['mae']:,.0f}")
    return artifact


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the real estate price model.")
    parser.add_argument(
        "--model",
        default="random_forest",
        choices=["random_forest", "linear_regression"],
        help="Which estimator to train.",
    )
    args = parser.parse_args()

    try:
        run(model_name=args.model)
    except Exception as exc:  # noqa: BLE001
        logger.exception("Training failed: %s", exc)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
