"""Delhi AQI 7-day forecast (SARIMAX)."""
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from statsmodels.tsa.statespace.sarimax import SARIMAX

HORIZON = 7
MIN_DAYS = 60
DATA_FILES = ["DELHI2025.csv", "Delhi.csv"]

# Display name -> accepted column names (lower case)
COLUMNS = {
    "AQI": ["aqi", "us_aqi", "european_aqi"],
    "PM2.5": ["pm2_5", "pm25", "pm2.5"],
    "PM10": ["pm10"],
    "NO2": ["nitrogen_dioxide", "no2"],
    "SO2": ["sulphur_dioxide", "sulfur_dioxide", "so2"],
    "CO": ["carbon_monoxide", "co"],
    "O3": ["ozone", "o3"],
    "Temp": ["temperature_2m", "temperature", "temp"],
}

st.set_page_config(page_title="Delhi AQI Forecaster", layout="wide")


def parse_dates(values: pd.Series) -> pd.Series:
    """Read ISO dates (YYYY-MM-DD) as such; otherwise assume day comes first."""
    text = values.astype(str).str.strip()
    if text.str.match(r"^\d{4}-\d{2}-\d{2}").all():
        return pd.to_datetime(text, format="ISO8601", errors="coerce")
    return pd.to_datetime(text, format="mixed", dayfirst=True, errors="coerce")


@st.cache_data
def prepare(raw: pd.DataFrame):
    """Return a daily table with standard column names, plus the AQI source."""
    raw = raw.rename(columns=lambda c: str(c).strip().lower())
    date_col = next((c for c in ["date", "time", "datetime"] if c in raw), None)
    if date_col is None:
        raise ValueError("The CSV needs a 'date', 'time' or 'datetime' column.")

    data = pd.DataFrame({"date": parse_dates(raw[date_col])})
    source = None
    for name, options in COLUMNS.items():
        found = next((c for c in options if c in raw), None)
        if found:
            data[name] = pd.to_numeric(raw[found], errors="coerce")
            if name == "AQI":
                source = found

    if "AQI" not in data:
        if "PM2.5" not in data:
            raise ValueError("The CSV needs an AQI column or a PM2.5 column.")
        data["AQI"] = data["PM2.5"] * 1.5 + 10
        source = "estimated from PM2.5"

    data = data.dropna(subset=["date"])
    if data.empty:
        raise ValueError("No readable dates were found.")
    # Hourly rows are averaged into days; missing days stay empty
    daily = data.set_index("date").resample("D").mean().dropna(axis=1, how="all")
    if "AQI" not in daily or daily["AQI"].count() < MIN_DAYS:
        raise ValueError(f"At least {MIN_DAYS} days of AQI data are needed.")
    return daily, source


def fit_forecast(series: pd.Series, steps: int):
    model = SARIMAX(series, order=(1, 1, 1), seasonal_order=(1, 1, 1, 7))
    return model.fit(disp=False).get_forecast(steps=steps)


@st.cache_data(show_spinner="Training SARIMAX models...")
def forecast_all(daily: pd.DataFrame):
    table, interval = {}, None
    for name in daily.columns:
        series = daily[name]
        if series.count() < MIN_DAYS:
            continue
        result = fit_forecast(series, HORIZON)
        values = result.predicted_mean
        if name != "Temp":
            values = values.clip(lower=0)
        table[name] = values
        if name == "AQI":
            interval = result.conf_int(alpha=0.2).clip(lower=0)
    return pd.DataFrame(table), interval


@st.cache_data(show_spinner="Testing accuracy on recent weeks...")
def backtest(series: pd.Series, folds: int = 4):
    """Forecast each of the last few weeks using only the data before it."""
    model_err, naive_err = [], []
    for k in range(folds, 0, -1):
        cut = len(series) - k * HORIZON
        train, test = series.iloc[:cut], series.iloc[cut : cut + HORIZON]
        if train.count() < MIN_DAYS - folds * HORIZON:
            continue
        predicted = fit_forecast(train, HORIZON).predicted_mean
        model_err.extend(test.values - predicted.values)
        naive_err.extend(test.values - train.dropna().iloc[-1])

    def rmse(errors):
        return float(np.sqrt(np.nanmean(np.square(errors))))

    return rmse(model_err), rmse(naive_err)


st.title("Delhi AQI Forecast")
st.caption("7-day forecast from a SARIMAX model trained on your historical data.")

uploaded = st.sidebar.file_uploader("Upload a CSV (optional)", type="csv")
bundled = next(
    (p for n in DATA_FILES if (p := Path(__file__).parent / n).exists()), None
)

if uploaded is None and bundled is None:
    st.info("Upload a CSV in the sidebar, or add DELHI2025.csv next to app.py.")
    st.stop()

try:
    daily, aqi_source = prepare(pd.read_csv(uploaded if uploaded else bundled))
    forecast, interval = forecast_all(daily)
except Exception as error:
    st.error(f"Could not build a forecast: {error}")
    st.stop()

observed = daily["AQI"].dropna()
last_date = observed.index[-1]

st.write(
    f"Data runs to **{last_date:%d %b %Y}**. "
    f"The forecast covers the {HORIZON} days after that date."
)
if (pd.Timestamp.today().normalize() - last_date).days > HORIZON:
    st.warning("This data is old, so the forecast does not describe the coming week.")

col1, col2, col3 = st.columns(3)
col1.metric("Latest observed AQI", round(observed.iloc[-1]))
col2.metric("Next-day forecast", round(forecast["AQI"].iloc[0]))
col3.metric("7-day peak forecast", round(forecast["AQI"].max()))

history = daily["AQI"].iloc[-90:]
fig = go.Figure()
fig.add_scatter(x=history.index, y=history, name="Observed")
fig.add_scatter(
    x=interval.index, y=interval.iloc[:, 1], line=dict(width=0),
    showlegend=False, hoverinfo="skip",
)
fig.add_scatter(
    x=interval.index, y=interval.iloc[:, 0], line=dict(width=0),
    fill="tonexty", fillcolor="rgba(178,34,34,0.2)", name="80% interval",
    hoverinfo="skip",
)
fig.add_scatter(
    x=forecast.index, y=forecast["AQI"], name="Forecast",
    mode="lines+markers", line=dict(color="firebrick", width=3),
)
fig.update_layout(xaxis_title="Date", yaxis_title="AQI", hovermode="x unified")
st.plotly_chart(fig)
st.caption(f"AQI source column: {aqi_source}")

st.subheader("Daily forecast")
table = forecast.round(1)
table.index = table.index.strftime("%Y-%m-%d")
table.index.name = "Date"
st.dataframe(table)
st.download_button("Download forecast CSV", table.to_csv(), "delhi_aqi_forecast.csv")

st.subheader("Recent accuracy")
model_rmse, naive_rmse = backtest(daily["AQI"])
col1, col2 = st.columns(2)
col1.metric("SARIMAX error (RMSE)", f"{model_rmse:.1f}")
col2.metric("'Same as last value' error", f"{naive_rmse:.1f}")
st.caption("Tested on the last 4 weeks. Lower is better.")
