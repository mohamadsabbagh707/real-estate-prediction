"""Project-wide configuration for the real estate price predictor.

Centralising paths, feature lists and model hyper-parameters here keeps the rest
of the code free of hard-coded literals and easy to re-tune.
"""

from __future__ import annotations

from pathlib import Path

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
MODELS_DIR = ROOT_DIR / "models"

DATA_FILE = DATA_DIR / "final.csv"
MODEL_FILE = MODELS_DIR / "real_estate_model.pkl"

MODELS_DIR.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------------------------------- #
# Columns
# --------------------------------------------------------------------------- #
TARGET = "price"

# All other columns are numeric predictors. Listing them explicitly documents
# the expected schema and guards against silently training on the wrong shape.
FEATURE_COLUMNS = [
    "year_sold",
    "property_tax",
    "insurance",
    "beds",
    "baths",
    "sqft",
    "year_built",
    "lot_size",
    "basement",
    "popular",
    "recession",
    "property_age",
    "property_type_Condo",
]

# Used to stratify the train/test split so condos and single-family homes are
# proportionally represented in both sets (mirrors the original notebook).
STRATIFY_COLUMN = "property_type_Condo"

# --------------------------------------------------------------------------- #
# Train / test split
# --------------------------------------------------------------------------- #
TEST_SIZE = 0.2
RANDOM_STATE = 42

# --------------------------------------------------------------------------- #
# Model hyper-parameters
# --------------------------------------------------------------------------- #
RANDOM_FOREST_PARAMS = {
    "n_estimators": 200,
    "criterion": "absolute_error",
    "random_state": RANDOM_STATE,
    "n_jobs": -1,
}

# The assignment asks for a Mean Absolute Error below $70,000.
TARGET_MAE = 70_000
