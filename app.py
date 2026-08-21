import re
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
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


def engineer_rows(rows):
    rows = rows.copy()

    if "Departure_Date" in rows.columns:
        date = pd.to_datetime(rows["Departure_Date"], errors="coerce")
        rows["Departure_Year"] = date.dt.year
        rows["Departure_Month"] = date.dt.month
        rows["Departure_Day"] = date.dt.day
        rows["Departure_DayOfWeek"] = date.dt.dayofweek
        rows["Is_Weekend"] = (rows["Departure_DayOfWeek"] >= 5).astype(float)
        rows.drop(columns=["Departure_Date"], inplace=True)

    if {"Source", "Destination"}.issubset(rows.columns):
        rows["Route"] = (
            rows["Source"].fillna("Unknown").astype(str)
            + " -> "
            + rows["Destination"].fillna("Unknown").astype(str)
        )

    if "Flight_ID" in rows.columns:
        rows.drop(columns=["Flight_ID"], inplace=True)

    if "Departure_Time" in rows.columns:
        rows["Departure_Hour"] = rows["Departure_Time"].apply(parse_hour)
        rows.drop(columns=["Departure_Time"], inplace=True)

    if "Arrival_Time" in rows.columns:
        rows["Arrival_Hour"] = rows["Arrival_Time"].apply(parse_hour)
        rows.drop(columns=["Arrival_Time"], inplace=True)

    if "Duration" in rows.columns:
        rows["Duration_min"] = rows["Duration"].apply(clean_duration)
        rows.drop(columns=["Duration"], inplace=True)

    if "Distance_km" in rows.columns:
        rows["Distance_km"] = rows["Distance_km"].apply(clean_distance)
    if "Total_Stops" in rows.columns:
        rows["Total_Stops"] = rows["Total_Stops"].apply(clean_stops)
    if "Passenger_Count" in rows.columns:
        rows["Passenger_Count"] = rows["Passenger_Count"].apply(clean_passengers)

    return rows


@st.cache_resource
def load_model():
    artifact = joblib.load(MODEL_PATH)
    return artifact


@st.cache_data
def load_data():
    df = pd.read_csv(DATA_PATH)
    if "Price" in df:
        df["Price"] = df["Price"].apply(clean_numeric)
    if "Distance_km" in df:
        df["Distance_km"] = df["Distance_km"].apply(clean_distance)
    if "Total_Stops" in df:
        df["Total_Stops"] = df["Total_Stops"].apply(clean_stops)
    if "Duration" in df:
        df["Duration_min"] = df["Duration"].apply(clean_duration)
    return df


st.set_page_config(
    page_title="FlightWise AI",
    page_icon="✈️",
    layout="wide"
)

st.title("✈️ FlightWise AI")
st.caption("Flight price prediction and data-driven flight recommendations")

try:
    artifact = load_model()
    df = load_data()
except Exception as e:
    st.error("Could not load the trained model or dataset.")
    st.exception(e)
    st.stop()

pipeline = artifact["pipeline"]
feature_columns = artifact["feature_columns"]
metrics = pd.DataFrame(artifact["metrics"])

with st.sidebar:
    st.header("Search Preferences")

    sources = sorted(df["Source"].dropna().astype(str).unique()) if "Source" in df else []
    destinations = sorted(df["Destination"].dropna().astype(str).unique()) if "Destination" in df else []
    classes = sorted(df["Travel_Class"].dropna().astype(str).unique()) if "Travel_Class" in df else []

    source = st.selectbox("From", sources)
    destination = st.selectbox("To", destinations)
    travel_class = st.selectbox("Travel Class", classes)
    passengers = st.number_input("Passengers", min_value=1, max_value=10, value=1)
    days_before = st.number_input("Days Before Departure", min_value=1, max_value=365, value=30)
    distance = st.number_input("Distance (km)", min_value=50.0, value=1000.0, step=50.0)
    duration = st.number_input("Duration (minutes)", min_value=30.0, value=120.0, step=10.0)
    stops = st.number_input("Maximum Stops", min_value=0, max_value=4, value=1)
    booking_channel = st.selectbox(
        "Booking Channel",
        sorted(df["Booking_Channel"].dropna().astype(str).unique())
    )
    season = st.selectbox(
        "Season",
        sorted(df["Season"].dropna().astype(str).unique())
    )
    weekday = st.selectbox(
        "Weekday",
        sorted(df["Weekday"].dropna().astype(str).unique())
    )
    departure_date = st.date_input("Departure Date")

    predict_button = st.button("🔮 Predict Price", width="stretch")
    recommend_button = st.button("🏆 Find Recommendations", width="stretch")

tab1, tab2, tab3 = st.tabs(["🔮 Price Prediction", "🏆 Recommendations", "📊 Model"])

input_row = {
    "Airline": df["Airline"].mode().iloc[0] if "Airline" in df else "Unknown",
    "Aircraft_Type": df["Aircraft_Type"].mode().iloc[0] if "Aircraft_Type" in df else "Unknown",
    "Source": source,
    "Destination": destination,
    "Departure_Date": str(departure_date),
    "Departure_Time": "10:00",
    "Arrival_Time": "12:00",
    "Distance_km": distance,
    "Duration": f"{int(duration // 60)}h {int(duration % 60)}m",
    "Total_Stops": stops,
    "Travel_Class": travel_class,
    "Days_Before_Departure": days_before,
    "Booking_Channel": booking_channel,
    "Passenger_Count": passengers,
    "Season": season,
    "Weekday": weekday
}

with tab1:
    st.subheader("Predicted Flight Price")

    if predict_button:
        row = pd.DataFrame([input_row])
        row = engineer_rows(row)
        row = row.reindex(columns=feature_columns)
        prediction = float(pipeline.predict(row)[0])

        st.metric("Estimated Price", f"₹{prediction:,.0f}")
        st.info(
            "This is an ML prediction based on patterns in the supplied dataset; "
            "it is not a live airline fare."
        )

        c1, c2, c3 = st.columns(3)
        c1.metric("Route", f"{source} → {destination}")
        c2.metric("Class", travel_class)
        c3.metric("Booking Window", f"{days_before} days")

    else:
        st.write("Enter your trip details in the sidebar and click **Predict Price**.")

with tab2:
    st.subheader("Recommended Flights")

    if recommend_button:
        candidates = df.copy()

        candidates = candidates[
            (candidates["Source"].astype(str).str.lower() == source.lower())
            & (candidates["Destination"].astype(str).str.lower() == destination.lower())
            & (candidates["Travel_Class"].astype(str).str.lower() == travel_class.lower())
            & (candidates["Total_Stops"] <= stops)
        ]

        if candidates.empty:
            st.warning("No matching flights were found in the supplied dataset.")
        else:
            features = candidates.drop(columns=["Price"], errors="ignore")
            engineered = engineer_rows(features)
            engineered = engineered.reindex(columns=feature_columns)

            candidates["Predicted_Price"] = pipeline.predict(engineered)

            duration_series = candidates["Duration_min"].fillna(
                candidates["Duration_min"].median()
            )
            stops_series = candidates["Total_Stops"].fillna(
                candidates["Total_Stops"].median()
            )
            price_series = candidates["Predicted_Price"]

            def inv_minmax(s):
                if s.max() == s.min():
                    return pd.Series(1.0, index=s.index)
                return 1 - (s - s.min()) / (s.max() - s.min())

            candidates["Recommendation_Score"] = (
                0.50 * inv_minmax(price_series)
                + 0.25 * inv_minmax(duration_series)
                + 0.25 * inv_minmax(stops_series)
            ) * 100

            result = candidates.sort_values(
                "Recommendation_Score", ascending=False
            ).head(10)

            display_cols = [
                c for c in [
                    "Airline", "Source", "Destination", "Travel_Class",
                    "Total_Stops", "Duration_min", "Predicted_Price",
                    "Recommendation_Score"
                ] if c in result.columns
            ]

            st.dataframe(
                result[display_cols].rename(columns={
                    "Duration_min": "Duration (min)",
                    "Predicted_Price": "Predicted Price",
                    "Recommendation_Score": "Recommendation Score"
                }),
                width="stretch",
                hide_index=True
            )

            st.success(
                "Recommendations prioritize lower predicted price, shorter duration, "
                "and fewer stops."
            )
    else:
        st.write("Choose route preferences and click **Find Recommendations**.")

with tab3:
    st.subheader("Model Performance")
    st.dataframe(metrics, width="stretch", hide_index=True)

    st.write("### Selected model")
    st.code(artifact["model_name"])

    st.write("### What the metrics mean")
    st.write(
        "- **MAE:** average absolute prediction error in price units.\n"
        "- **RMSE:** penalizes larger prediction errors more heavily.\n"
        "- **R²:** proportion of target variance explained by the model."
    )
