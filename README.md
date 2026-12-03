# Respiratory Capacity Planner

A small full-stack planning prototype. The page requests forecasts from a Python API, which retrieves public respiratory admissions, wastewater, weather, and recent modeled air-quality series, then computes forecasts and rolling held-out model comparisons. There are no fabricated default forecasts or model scores.

## Run locally

Use Python 3.10 or newer:

```bash
python -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
uvicorn server:app --reload
```

Open <http://127.0.0.1:8000>. Do not use `python -m http.server`; that serves the page without its API.

Air quality comes from the [Open-Meteo Air Quality API](https://open-meteo.com/en/docs/air-quality-api), which serves modeled CAMS global PM2.5, PM10, and U.S. AQI for the state representative point. The feature uses a recent 92-day window, so its backtest is restricted to recent holdout weeks where air-quality values are available. These are model estimates, not regulatory-monitor observations. Attribute CAMS ENSEMBLE and Open-Meteo when using these data. Air-quality responses are cached for one hour; other source responses use six hours by default. Set `DATA_CACHE_SECONDS` to change the default cache duration.

## What it does

- Resolves a U.S. state or ZIP to its state jurisdiction. Admissions and other sources retain their actual source geography.
- Loads CDC historical weekly hospital admissions (`ua7e-t2fy`) and CDC state wastewater observations, plus weekly NASA POWER temperature and precipitation at a representative state point.
- Trains nested ridge regression models and compares them using recent time-ordered held-out predictions. Forecast horizons are 1, 2, and 4 weeks; intervals use held-out absolute errors.
- Shows source status and geography. Missing data and unavailable sources are reported instead of filled with demo values.
- Allows aggregate hospital CSV rows to be mapped and submitted explicitly to forecast the selected disease from that hospital's own history. At least 52 weekly rows are required to use an uploaded series. Uploaded rows are processed in memory and are not persisted.

## Data sources

- [CDC Weekly Hospital Respiratory Data metrics by jurisdiction (`ua7e-t2fy`)](https://data.cdc.gov/Public-Health-Surveillance/Weekly-Hospital-Respiratory-Data-HRD-Metrics-by-Ju/ua7e-t2fy)
- [CDC current-season admissions levels and rates (`vdzy-6i9v`)](https://data.cdc.gov/Public-Health-Surveillance/Weekly-Hospital-Respiratory-Admission-Levels-and-R/vdzy-6i9v)
- [Open-Meteo Air Quality API (CAMS ENSEMBLE)](https://open-meteo.com/en/docs/air-quality-api)
- [CAMS ENSEMBLE](https://atmosphere.copernicus.eu/)

## Limitations

This is a planning prototype, not a clinical decision system. State-level wastewater is not a ZIP catchment. NASA weather and Open-Meteo air quality use state representative points, not area averages. Open-Meteo air quality is modeled and only supplies a recent history window for this integration; it is not a replacement for long-term ground-monitor observations. CDC dataset schemas and source coverage can change; source outages or schema changes will appear as API errors or unavailable stages. Backtest scores and prediction intervals are limited by data coverage and should not be read as validated operational performance.

Hospital admissions forecasts are rates when the CDC series provides a rate. Uploaded hospital forecasts use absolute weekly counts and are labeled separately. Occupancy projections are shown only when an uploaded series has at least 52 weeks plus census and staffed-bed values; the current prototype extrapolates the recent census trend and is a scenario estimate.
