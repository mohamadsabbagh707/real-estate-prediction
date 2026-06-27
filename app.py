"""Streamlit web app for real estate price prediction.

Run locally with::

    streamlit run app.py

Collects property details through a form and displays the predicted sale price
using the trained Random Forest model.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.config import MODEL_FILE
from src.logger import get_logger
from src.model import load_artifact, predict

logger = get_logger("app")

st.set_page_config(page_title="Real Estate Price Predictor", page_icon="🏠", layout="centered")


@st.cache_resource
def get_artifact():
    """Load the trained model once and cache it for the session."""
    return load_artifact()


def main() -> None:
    st.title("🏠 Real Estate Price Predictor")
    st.write("Enter the property's details below to estimate its sale price.")

    if not MODEL_FILE.exists():
        st.error(
            "No trained model found. Please run `python train.py` first to "
            "create the model artifact."
        )
        st.stop()

    try:
        artifact = get_artifact()
    except Exception as exc:  # noqa: BLE001
        st.error(f"Failed to load the model: {exc}")
        logger.exception("Model load failed in Streamlit app")
        st.stop()

    # ------------------------------------------------------------------ #
    # Input form
    # ------------------------------------------------------------------ #
    with st.form("property_form"):
        col1, col2 = st.columns(2)

        with col1:
            sqft = st.number_input("Living area (sqft)", min_value=100, value=1800, step=50)
            beds = st.number_input("Bedrooms", min_value=0, value=3, step=1)
            baths = st.number_input("Bathrooms", min_value=0, value=2, step=1)
            lot_size = st.number_input("Lot size (sqft)", min_value=0, value=5000, step=100)
            year_built = st.number_input(
                "Year built", min_value=1900, max_value=2025, value=2005, step=1
            )
            year_sold = st.number_input(
                "Year sold", min_value=2000, max_value=2025, value=2015, step=1
            )

        with col2:
            property_tax = st.number_input(
                "Monthly property tax ($)", min_value=0, value=300, step=10
            )
            insurance = st.number_input(
                "Monthly insurance ($)", min_value=0, value=100, step=10
            )
            basement = st.selectbox(
                "Has basement?", [0, 1], format_func=lambda v: "Yes" if v else "No"
            )
            popular = st.selectbox(
                "Popular area?", [0, 1], format_func=lambda v: "Yes" if v else "No"
            )
            recession = st.selectbox(
                "Sold during recession?", [0, 1],
                format_func=lambda v: "Yes" if v else "No",
            )
            prop_type = st.selectbox(
                "Property type", [0, 1],
                format_func=lambda v: "Condo" if v else "Single-family",
            )

        submitted = st.form_submit_button("Predict Price")

    # ------------------------------------------------------------------ #
    # Prediction
    # ------------------------------------------------------------------ #
    if submitted:
        # property_age derived from the two year fields.
        property_age = max(year_sold - year_built, 0)

        property_row = pd.DataFrame([{
            "year_sold": year_sold,
            "property_tax": property_tax,
            "insurance": insurance,
            "beds": beds,
            "baths": baths,
            "sqft": sqft,
            "year_built": year_built,
            "lot_size": lot_size,
            "basement": basement,
            "popular": popular,
            "recession": recession,
            "property_age": property_age,
            "property_type_Condo": prop_type,
        }])

        try:
            result = predict(artifact, property_row)
        except Exception as exc:  # noqa: BLE001
            st.error(f"Prediction failed: {exc}")
            logger.exception("Prediction failed in Streamlit app")
            st.stop()

        st.divider()
        st.metric("Estimated sale price", f"${result['price']:,.0f}")
        st.caption(f"Model: {artifact.model_name}")


if __name__ == "__main__":
    main()
