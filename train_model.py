"""
Train and export the FlightWise price prediction model.

Run from the project root:
    python train_model.py
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import TransformedTargetRegressor

from flight_model import clean_numeric, engineer_row


BASE = Path(__file__).parent
DATA_PATH = BASE / "flight_pricing_dataset.csv"
MODEL_PATH = BASE / "models" / "flight_price_model.joblib"


def load_training_data():
    df = pd.read_csv(DATA_PATH)
    df["Price"] = df["Price"].apply(clean_numeric)
    df = df.dropna(subset=["Price"])

    y = df["Price"].astype(float)
    x = engineer_row(df.drop(columns=["Price"]))
    return x, y


def build_preprocessor(x):
    numeric_features = [
        col for col in x.columns
        if pd.api.types.is_numeric_dtype(x[col])
    ]
    categorical_features = [
        col for col in x.columns
        if col not in numeric_features
    ]

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=True)),
    ])

    return ColumnTransformer([
        ("num", numeric_pipeline, numeric_features),
        ("cat", categorical_pipeline, categorical_features),
    ])


def evaluate_model(name, pipeline, x_train, x_test, y_train, y_test):
    pipeline.fit(x_train, y_train)
    predictions = pipeline.predict(x_test)
    return {
        "Model": name,
        "MAE": float(mean_absolute_error(y_test, predictions)),
        "RMSE": float(np.sqrt(mean_squared_error(y_test, predictions))),
        "R2": float(r2_score(y_test, predictions)),
    }


def main():
    x, y = load_training_data()
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, random_state=42
    )

    best_name = "Ridge Regression"
    pipeline = Pipeline([
        ("preprocessor", build_preprocessor(x_train)),
        ("model", TransformedTargetRegressor(
            regressor=Ridge(alpha=1.0),
            func=np.log1p,
            inverse_func=np.expm1,
        )),
    ])
    metrics = [evaluate_model(best_name, pipeline, x_train, x_test, y_train, y_test)]
    print(
        f"{best_name}: R2={metrics[0]['R2']:.4f}, "
        f"RMSE={metrics[0]['RMSE']:.2f}",
        flush=True,
    )

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({
        "pipeline": pipeline,
        "feature_columns": x.columns.tolist(),
        "model_name": best_name,
        "metrics": metrics,
    }, MODEL_PATH)
    print(f"Saved {best_name} model to {MODEL_PATH}")


if __name__ == "__main__":
    main()
