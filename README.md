# ✈️ FlightWise AI

FlightWise AI is a data-science and machine-learning project that cleans flight-pricing data, performs exploratory analysis, predicts flight prices, and recommends flight options using a scoring engine.

## Features

- Data cleaning and preprocessing
- 7 EDA visualizations
- Feature engineering
- Linear Regression, Random Forest and Gradient Boosting comparison
- MAE, RMSE and R² evaluation
- Feature importance
- Individual flight price prediction
- Flight recommendation engine
- Streamlit dashboard
- Exported ML pipeline for reuse

## Project Structure

```text
flightwise_project/
├── flight_pricing_dataset.csv
├── notebooks/
│   └── FlightWise_AI.ipynb
├── models/
│   └── flight_price_model.joblib
├── flight_model.py
├── app.py
└── requirements.txt
```

## Installation

```bash
pip install -r requirements.txt
```

## Train the model

Open:

```text
notebooks/FlightWise_AI.ipynb
```

Run the notebook from top to bottom. The final section exports:

```text
models/flight_price_model.joblib
```

## Run the Streamlit dashboard

From the project root:

```bash
streamlit run app.py
```

## Recommendation logic

The recommendation score prioritizes:

- 50% predicted price
- 25% flight duration
- 25% number of stops

The weights can be changed in `app.py` and the notebook.

## Important limitation

The system predicts prices from the supplied dataset. It is not connected to airline inventory or a live flight-booking API, so predicted prices must not be presented as real-time fares.

## Technologies

Python, Pandas, NumPy, Scikit-learn, Matplotlib, Seaborn, Joblib and Streamlit.
