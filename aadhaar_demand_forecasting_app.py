import pandas as pd
import numpy as np
from prophet import Prophet
import streamlit as st
import matplotlib.pyplot as plt
import os

# -----------------------------
# CONFIGURATION
# -----------------------------
AVG_CENTER_CAPACITY = 2000   # avg monthly transactions per center
SAFETY_FACTOR = 1.1

# -----------------------------
# DATA LOADING
# -----------------------------
@st.cache_data
def load_data():
    base_dir = os.path.dirname(__file__)
    raw_dir = os.path.join(base_dir, "data", "raw")
    os.makedirs(raw_dir, exist_ok=True)

    files = {
        "enroll": os.path.join(raw_dir, "uidai_enrollment.csv"),
        "update": os.path.join(raw_dir, "uidai_updates.csv"),
        "population": os.path.join(raw_dir, "district_population.csv"),
        "centers": os.path.join(raw_dir, "aadhaar_centers.csv"),
    }

    # If file missing, create a small template to avoid FileNotFoundError
    templates = {
        "enroll": pd.DataFrame([{"district": "Sample District", "month": "2020-01-01", "enrollments": 100}]),
        "update": pd.DataFrame([{"district": "Sample District", "month": "2020-01-01", "updates": 5}]),
        "population": pd.DataFrame([{"district": "Sample District", "population": 50000, "rural_pct": 60}]),
        "centers": pd.DataFrame([{"district": "Sample District", "centers": 5}]),
    }

    for name, path in files.items():
        if not os.path.exists(path):
            templates[name].to_csv(path, index=False)
            st.warning(f"Created template data file: {path} — replace with your real data.")

    # Read files
    enroll = pd.read_csv(files["enroll"])
    update = pd.read_csv(files["update"])
    population = pd.read_csv(files["population"])
    centers = pd.read_csv(files["centers"])

    # Standardize columns (keep existing behavior)
    enroll.columns = ['district', 'month', 'enrollments']
    update.columns = ['district', 'month', 'updates']
    population.columns = ['district', 'population', 'rural_pct']
    centers.columns = ['district', 'centers']

    enroll['month'] = pd.to_datetime(enroll['month'])
    update['month'] = pd.to_datetime(update['month'])

    df = enroll.merge(update, on=['district', 'month'], how='left')
    df = df.merge(population, on='district', how='left')
    df = df.merge(centers, on='district', how='left')

    df['updates'] = df['updates'].fillna(0)
    df['total_demand'] = df['enrollments'] + df['updates']

    return df
df = load_data()

# -----------------------------
# FORECASTING FUNCTION
# -----------------------------
def forecast_demand(district_df, periods=6):
    prophet_df = district_df[['month', 'total_demand']].dropna()
    prophet_df.columns = ['ds', 'y']

    # If not enough non-NaN rows for Prophet, return simple fallback forecast
    if prophet_df['y'].dropna().shape[0] < 2:
        last_ds = prophet_df['ds'].max() if not prophet_df['ds'].isnull().all() else pd.to_datetime('today')
        # next 'periods' month-end dates
        future = pd.date_range(start=last_ds + pd.DateOffset(months=1), periods=periods, freq='M')
        last_y = prophet_df['y'].dropna().iloc[-1] if not prophet_df['y'].dropna().empty else 0
        return pd.DataFrame({'ds': future, 'yhat': [last_y] * periods})

    model = Prophet(yearly_seasonality=True)
    model.fit(prophet_df)

    future = pd.date_range(start=last_ds + pd.DateOffset(months=1), periods=periods, freq='M')
    forecast = model.predict(future)

    return forecast[['ds', 'yhat']].tail(periods)
# -----------------------------
# ACCESSIBILITY INDEX
# -----------------------------
def compute_accessibility(forecast, population, centers, rural_pct):
    demand_pressure = forecast / centers
    population_pressure = population / centers
    rural_penalty = rural_pct / 100

    score = (
        0.5 * demand_pressure +
        0.3 * population_pressure +
        0.2 * rural_penalty
    )

    return min(score / score.max(), 1)

# -----------------------------
# RISK DETECTION
# -----------------------------
def detect_risk(forecast, centers):
    capacity = centers * AVG_CENTER_CAPACITY * SAFETY_FACTOR
    if forecast > capacity:
        return "🔴 High Risk"
    elif forecast > capacity * 0.8:
        return "🟡 Medium Risk"
    else:
        return "🟢 Low Risk"

# -----------------------------
# POLICY RECOMMENDATIONS
# -----------------------------
def get_recommendation(risk, rural_pct):
    if risk == "🔴 High Risk":
        if rural_pct > 50:
            return "Deploy mobile Aadhaar enrollment vans"
        return "Increase permanent enrollment centers and staff"
    if risk == "🟡 Medium Risk":
        return "Deploy temporary enrollment camps during peak months"
    return "No immediate action required"

# -----------------------------
# STREAMLIT DASHBOARD
# -----------------------------
st.set_page_config(page_title="UIDAI Aadhaar Demand Forecasting", layout="wide")

st.title("📊 Aadhaar Demand Forecasting & Accessibility Optimization")
st.markdown("**AI-Driven Decision Support for UIDAI (Hackathon MVP)**")

districts = sorted(df['district'].unique())
selected_district = st.selectbox("Select District", districts)

district_df = df[df['district'] == selected_district]

# Forecast
forecast = forecast_demand(district_df)
latest_forecast = forecast.iloc[-1]['yhat']

# Metadata
population = district_df['population'].iloc[0]
centers = district_df['centers'].iloc[0]
rural_pct = district_df['rural_pct'].iloc[0]

# Accessibility Score
accessibility_score = compute_accessibility(
    latest_forecast,
    population,
    centers,
    rural_pct
)

# Risk
risk = detect_risk(latest_forecast, centers)
recommendation = get_recommendation(risk, rural_pct)

# -----------------------------
# DISPLAY METRICS
# -----------------------------
col1, col2, col3, col4 = st.columns(4)
col1.metric("Forecasted Monthly Demand", int(latest_forecast))
col2.metric("Centers Available", centers)
col3.metric("Accessibility Score", round(accessibility_score, 2))
col4.metric("Risk Level", risk)

# -----------------------------
# FORECAST PLOT
# -----------------------------
st.subheader("📈 Demand Forecast (Next 6 Months)")
fig, ax = plt.subplots()
ax.plot(forecast['ds'], forecast['yhat'], marker='o')
ax.set_xlabel("Month")
ax.set_ylabel("Demand")
ax.set_title(f"Forecast for {selected_district}")
st.pyplot(fig)

# -----------------------------
# POLICY RECOMMENDATION
# -----------------------------
st.subheader("🧠 Policy Recommendation")
st.success(recommendation)

# -----------------------------
# TOP RISK DISTRICTS
# -----------------------------
st.subheader("⚠️ High-Risk Districts (Top 10)")

risk_table = []

for d in districts:
    ddf = df[df['district'] == d]
    f = forecast_demand(ddf)
    lf = f.iloc[-1]['yhat']
    c = ddf['centers'].iloc[0]
    r = detect_risk(lf, c)
    if "High" in r:
        risk_table.append([d, int(lf), c, r])

risk_df = pd.DataFrame(
    risk_table,
    columns=["District", "Forecasted Demand", "Centers", "Risk"]
)

st.dataframe(risk_df.head(10))
