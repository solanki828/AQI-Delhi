# Delhi AQI Forecaster

A Streamlit app that forecasts Delhi's AQI and pollutants for 7 days using SARIMAX.

## Files

| File | Purpose |
|---|---|
| `app.py` | The app |
| `requirements.txt` | Python packages |
| `DELHI2025.csv` | Your data (add it yourself) |

## Run locally

    pip install -r requirements.txt
    streamlit run app.py

## Deploy on Streamlit Community Cloud

1. Create a GitHub repository.
2. Upload `app.py`, `requirements.txt`, `README.md` and `DELHI2025.csv` to its top level.
3. Go to https://share.streamlit.io and sign in with GitHub.
4. Click **Create app**, choose the repository and branch, and set the main file to `app.py`.
5. Click **Deploy**.

A public app or repository exposes your data, so check you are allowed to share it.

## Data format

- A `date` (or `time`) column, as YYYY-MM-DD or DD-MM-YYYY. Hourly data is averaged by day.
- `us_aqi`, `aqi` or `pm2_5`
- Optional: `pm10`, `nitrogen_dioxide`, `sulphur_dioxide`, `carbon_monoxide`, `ozone`, `temperature_2m`
- At least 60 days of data

## Notes

- `us_aqi` uses the US scale, which differs from India's National AQI.
- Models train when the app loads, so no `.pkl` file is needed.
