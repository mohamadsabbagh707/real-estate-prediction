# Real Estate Price Prediction

A modular machine-learning project that predicts the sale price of a property
from its characteristics (size, age, location flags, taxes, and more). The
original Jupyter notebook prototype has been refactored into clean, reusable
modules with logging and error handling, a command-line training pipeline, and
an interactive [Streamlit](https://streamlit.io/) web app.

> Part of the CST2216 Individual Term Project — modularising and deploying ML code.

---

## Project Goal

Train a regression model that predicts house `price` with a **Mean Absolute
Error (MAE) below $70,000**. The Random Forest model reaches a test MAE of
roughly **$47,000** with an R^2 of about **0.82**.

---

## Project Structure

```
real-estate-prediction/
├── app.py                  # Streamlit web app
├── train.py                # Training pipeline entry point
├── requirements.txt        # Python dependencies
├── README.md
├── data/
│   └── final.csv           # Dataset (1,860 properties)
├── models/
│   └── real_estate_model.pkl   # Saved model artifact (created by train.py)
├── logs/
│   └── app.log             # Runtime logs (created automatically)
└── src/
    ├── __init__.py
    ├── config.py           # Paths, feature list, hyper-parameters
    ├── logger.py           # Centralised logging setup
    ├── data_loader.py      # CSV loading with validation
    ├── preprocessing.py    # Feature/target separation, column ordering
    ├── model.py            # Train, save/load, predict
    └── evaluation.py       # MAE, RMSE, R^2 metrics
```

---

## Setup

1. Clone the repository and enter it:

   ```bash
   git clone <your-repo-url>
   cd real-estate-prediction
   ```

2. Create and activate a virtual environment:

   ```bash
   python -m venv .venv
   source .venv/bin/activate        # Windows: .venv\Scripts\activate
   ```

3. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

---

## Usage

### Train the model

```bash
python train.py                          # Random Forest (default)
python train.py --model linear_regression
```

This loads the data, splits it, trains the model, prints the evaluation metrics
(MAE, RMSE, R^2) and saves a self-contained artifact to
`models/real_estate_model.pkl`.

### Run the web app

```bash
streamlit run app.py
```

Enter a property's details in the form and the app returns the estimated sale
price.

---

## How It Works

1. **Load** — `data_loader.py` reads `final.csv` and validates the schema.
2. **Preprocess** — `preprocessing.py` separates features from the target and
   enforces a stable column order so training and inference agree.
3. **Train** — `model.py` fits a Linear Regression or Random Forest regressor.
4. **Evaluate** — `evaluation.py` reports MAE, RMSE and the R^2 score.
5. **Persist** — the fitted preprocessor and model are bundled into one pickle
   artifact so predictions are reproducible.

---

## Deployment (Streamlit Cloud)

1. Push this repository to GitHub.
2. Go to [share.streamlit.io](https://share.streamlit.io/) and sign in with GitHub.
3. Click **Create app**, select the repository, the `main` branch, and `app.py`.
4. Deploy. Streamlit Cloud installs `requirements.txt` automatically.

---

## Dependencies

- pandas
- numpy
- scikit-learn
- streamlit

See `requirements.txt` for versions.
