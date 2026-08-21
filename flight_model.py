"""
FlightWise AI — standalone ML prediction and recommendation script.

Run after training the notebook:
    python flight_model.py
"""

import re
from pathlib import Path
import numpy as np
import pandas as pd
import joblib

BASE = Path(__file__).parent
MODEL_PATH = BASE / "models" / "flight_price_model.joblib"
DATA_PATH = BASE / "flight_pricing_dataset.csv"


def clean_numeric(value):
    if pd.isna(value):
        return np.nan
    s = str(value).strip().lower().replace(",", "")
    s = re.sub(r"rs\.?\s*", "", s)
    s = re.sub(r"[^0-9.\-]", "", s)
    return pd.to_numeric(s, errors="coerce")


def clean_distance(value):
    if pd.isna(value):
        return np.nan
    m = re.search(r"[-+]?\d*\.?\d+", str(value).replace(",", ""))
    return float(m.group()) if m else np.nan


def clean_duration(value):
    if pd.isna(value):
        return np.nan
    s = str(value).lower().strip()
    h = re.search(r"(\d+(?:\.\d+)?)\s*h", s)
    m = re.search(r"(\d+(?:\.\d+)?)\s*m", s)
    if h or m:
        return (float(h.group(1)) if h else 0) * 60 + (float(m.group(1)) if m else 0)
    nums = re.findall(r"\d+(?:\.\d+)?", s)
    return float(nums[0]) if nums else np.nan


def clean_stops(value):
    if pd.isna(value):
        return np.nan
    s = str(value).lower().strip()
    if "non" in s:
        return 0
    m = re.search(r"\d+", s)
    return int(m.group()) if m else np.nan


def clean_passengers(value):
    if pd.isna(value):
        return np.nan
    words = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5}
    s = str(value).lower().strip()
    if s in words:
        return words[s]
    m = re.search(r"\d+", s)
    return int(m.group()) if m else np.nan


def parse_hour(value):
    if pd.isna(value):
        return np.nan
    s = str(value).strip()
    m = re.match(r"(\d{1,2}):(\d{2})\s*([APap][Mm])?", s)
    if not m:
        dt = pd.to_datetime(s, errors="coerce")
        return dt.hour if pd.notna(dt) else np.nan
    hour = int(m.group(1))
    ampm = m.group(3)
    if ampm:
        if ampm.lower() == "pm" and hour != 12:
            hour += 12
        elif ampm.lower() == "am" and hour == 12:
            hour = 0
    return hour


def engineer_row(row):
    row = row.copy()

    if "Departure_Date" in row.columns:
        date = pd.to_datetime(row["Departure_Date"], errors="coerce")
        row["Departure_Year"] = date.dt.year
        row["Departure_Month"] = date.dt.month
        row["Departure_Day"] = date.dt.day
        row["Departure_DayOfWeek"] = date.dt.dayofweek
        row["Is_Weekend"] = (row["Departure_DayOfWeek"] >= 5).astype(float)
        row.drop(columns=["Departure_Date"], inplace=True)

    if {"Source", "Destination"}.issubset(row.columns):
        row["Route"] = (
            row["Source"].fillna("Unknown").astype(str)
            + " -> "
            + row["Destination"].fillna("Unknown").astype(str)
        )

    if "Flight_ID" in row.columns:
        row.drop(columns=["Flight_ID"], inplace=True)

    if "Departure_Time" in row.columns:
        row["Departure_Hour"] = row["Departure_Time"].apply(parse_hour)
        row.drop(columns=["Departure_Time"], inplace=True)

    if "Arrival_Time" in row.columns:
        row["Arrival_Hour"] = row["Arrival_Time"].apply(parse_hour)
        row.drop(columns=["Arrival_Time"], inplace=True)

    if "Duration" in row.columns:
        row["Duration_min"] = row["Duration"].apply(clean_duration)
        row.drop(columns=["Duration"], inplace=True)

    if "Distance_km" in row.columns:
        row["Distance_km"] = row["Distance_km"].apply(clean_distance)
    if "Total_Stops" in row.columns:
        row["Total_Stops"] = row["Total_Stops"].apply(clean_stops)
    if "Passenger_Count" in row.columns:
        row["Passenger_Count"] = row["Passenger_Count"].apply(clean_passengers)

    return row


class FlightPriceModel:
    def __init__(self, model_path=MODEL_PATH):
        artifact = joblib.load(model_path)
        self.pipeline = artifact["pipeline"]
        self.feature_columns = artifact["feature_columns"]
        self.model_name = artifact["model_name"]
        self.metrics = artifact["metrics"]

    def predict_price(self, flight):
        row = pd.DataFrame([flight])
        row = engineer_row(row)
        row = row.reindex(columns=self.feature_columns)
        return float(self.pipeline.predict(row)[0])

    def predict_dataframe(self, flights):
        rows = pd.DataFrame(flights).copy()
        rows = engineer_row(rows)
        rows = rows.reindex(columns=self.feature_columns)
        return self.pipeline.predict(rows)


def recommend_from_dataset(model, data_path=DATA_PATH, top_n=10,
                           source=None, destination=None,
                           travel_class=None, max_price=None, max_stops=None):
    df = pd.read_csv(data_path)

    # Basic cleaning needed for recommendation metadata.
    if "Price" in df:
        df["Price"] = df["Price"].apply(clean_numeric)
    if "Distance_km" in df:
        df["Distance_km"] = df["Distance_km"].apply(clean_distance)
    if "Total_Stops" in df:
        df["Total_Stops"] = df["Total_Stops"].apply(clean_stops)
    if "Duration" in df:
        df["Duration_min"] = df["Duration"].apply(clean_duration)

    candidates = df.copy()
    if source:
        candidates = candidates[candidates["Source"].astype(str).str.lower() == source.lower()]
    if destination:
        candidates = candidates[candidates["Destination"].astype(str).str.lower() == destination.lower()]
    if travel_class:
        candidates = candidates[candidates["Travel_Class"].astype(str).str.lower() == travel_class.lower()]
    if max_stops is not None:
        candidates = candidates[candidates["Total_Stops"] <= max_stops]

    if candidates.empty:
        return candidates

    features = candidates.drop(columns=["Price"], errors="ignore")
    candidates["Predicted_Price"] = model.predict_dataframe(features)

    if max_price is not None:
        candidates = candidates[candidates["Predicted_Price"] <= max_price]

    if candidates.empty:
        return candidates

    duration = candidates["Duration_min"].fillna(candidates["Duration_min"].median())
    stops = candidates["Total_Stops"].fillna(candidates["Total_Stops"].median())
    price = candidates["Predicted_Price"]

    def inverse_minmax(s):
        if s.max() == s.min():
            return pd.Series(1.0, index=s.index)
        return 1 - (s - s.min()) / (s.max() - s.min())

    candidates["Recommendation_Score"] = (
        0.50 * inverse_minmax(price)
        + 0.25 * inverse_minmax(duration)
        + 0.25 * inverse_minmax(stops)
    ) * 100

    return candidates.sort_values("Recommendation_Score", ascending=False).head(top_n)


if __name__ == "__main__":
    model = FlightPriceModel()
    print("Loaded:", model.model_name)
    print("Metrics:", model.metrics)

    example = {
        "Airline": "Air India",
        "Aircraft_Type": "A320",
        "Source": "Chennai",
        "Destination": "Mumbai",
        "Departure_Date": "2026-09-20",
        "Departure_Time": "08:30",
        "Arrival_Time": "10:45",
        "Distance_km": 1034,
        "Duration": "2h 15m",
        "Total_Stops": 0,
        "Travel_Class": "Economy",
        "Days_Before_Departure": 30,
        "Booking_Channel": "Website",
        "Passenger_Count": 1,
        "Season": "Autumn",
        "Weekday": "Sunday"
    }

    print("\nExample predicted price:")
    print(round(model.predict_price(example), 2))
