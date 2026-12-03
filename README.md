# Respiratory Capacity Planner

A small full-stack planning prototype. The web app fetches public respiratory admissions, wastewater, weather, and recent modeled air-quality series. A separate command-line backtest evaluates the forecast candidates on chronological held-out weeks. The app remains a planning prototype; state-level results are not hospital-specific forecasts.

## Run locally

Use Python 3.10 or newer:

```bash
python -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
uvicorn server:app --reload
```

Open <http://127.0.0.1:8000>. Do not use `python -m http.server`; that serves the page without its API.

## Run the model evaluation

From the project directory, run:

```bash
python backtest.py --geography Utah --disease all --horizons 1,2,4
```

The command prints MAE and RMSE by disease, forecast horizon, and model, plus each scored target-week range and sample size. The default is now a 52-week final holdout. It writes a machine-readable JSON report to `results/backtest.json` and caches fetched public source responses, compressed, at `.cache/source-data.json.gz`. Re-running uses that cache for up to 30 days; use `--refresh` to fetch the sources again:

```bash
python backtest.py --geography Utah --disease all --horizons 1,2,4 --refresh
```

To save an immutable snapshot of the exact source cache used for an evaluation, add `--archive-snapshot`. For a fresh archived pull, use `--refresh --archive-snapshot` together. Snapshots are saved under `.cache/snapshots/` and are excluded from version control by default.

Options include `--holdout-weeks 26` for a shorter exploratory run, `--output results/my-run.json`, and `--cache-file .cache/my-source-data.json.gz`. Supported diseases are `COVID-19`, `Influenza`, `RSV`, or `all`; supported horizons are 1, 2, and 4 weeks.

The comparison includes persistence, a 4-week admissions average, a seasonal-naive forecast (same target week one year earlier), the existing regularized admissions model, admissions plus CDC wastewater, admissions plus wastewater and NASA weather, a HistGradientBoosting tree, and a pooled state-and-disease tree when at least five states and 100 prior training rows have usable CDC rate data. Ridge strength is selected from a small grid using the 12 chronological development weeks immediately before the final holdout; no random splits are used. Tree settings remain fixed. No neural network is included because one final annual cycle is still too short to evaluate it responsibly. All available candidates score the exact same target weeks for each disease and horizon. Training labels must be at least two weeks old at each forecast origin. Weekly actuals, predictions, and absolute errors are included in the JSON so large-error weeks can be inspected.

The JSON contains the admissions data date range, model, disease, horizon, target unit, holdout count and dates, MAE, RMSE, improvement over persistence and the strongest simple admissions baseline, selected ridge strength, and paired 4-week moving-block bootstrap intervals. It also includes Holm-adjusted p-values for pairwise model comparisons. Positive MAE improvement means the candidate had lower average absolute error than the named baseline on these held-out weeks. MAE is in the target's units: CDC admissions per 100,000 when the rate series is available, otherwise weekly admissions counts. Read the unit in each result row before comparing magnitudes.

The CLI does not score Open-Meteo air quality. That source remains in the web app, but its current integration only provides a recent 92-day window, which does not cover both the CLI's development period and its 52-week final holdout. Scoring it on only a narrow recent slice would not support the same evaluation design.

The 52-week holdout covers one annual cycle, which is more informative than a short recent slice but still does not establish performance across multiple years or data vintages. Intervals and adjusted p-values remain exploratory and should not be treated as evidence of practical value. A lower held-out error is a result for this period, not proof that the model will improve staffing or capacity decisions. The CLI does not use its final holdout to choose a winner.

Run the focused alignment, leakage, holdout, preprocessing, and metric checks with:

```bash
python -m unittest -v
```

## What the web app does

- Resolves a U.S. state or ZIP to its state jurisdiction and reports source geography.
- Loads CDC historical weekly hospital admissions (`ua7e-t2fy`) and CDC wastewater observations, plus weekly NASA POWER temperature and precipitation at a representative state point.
- Compares persistence, admissions averaging, seasonal-naive, wastewater, weather, and modeled air-quality candidates with chronological rolling-origin predictions. It selects the live candidate and ridge strength using earlier development weeks before the final reported holdout.
- Shows source status, geography, and available history. Missing sources are reported instead of filled with demo values.
- Allows aggregate hospital CSV rows to be mapped and submitted to forecast the selected disease from that hospital's own history. Uploaded rows are processed in memory and are not persisted.

The web app's optional air-quality feature comes from the [Open-Meteo Air Quality API](https://open-meteo.com/en/docs/air-quality-api), serving modeled CAMS global PM2.5, PM10, and U.S. AQI for a representative state point. It is a retrospective feature with only a recent 92-day window, not regulatory-monitor data. Attribute CAMS ENSEMBLE and Open-Meteo when using these data. Air-quality responses are cached for one hour; other app source responses use six hours by default. Set `DATA_CACHE_SECONDS` to change the app cache duration.

The added `scikit-learn` dependency supplies `HistGradientBoostingRegressor` for the tree and pooled candidates. The existing API and ridge model continue to use NumPy.

## Data sources and limits

- [CDC Weekly Hospital Respiratory Data metrics by jurisdiction (`ua7e-t2fy`)](https://data.cdc.gov/Public-Health-Surveillance/Weekly-Hospital-Respiratory-Data-HRD-Metrics-by-Ju/ua7e-t2fy)
- [CDC current-season admissions levels and rates (`vdzy-6i9v`)](https://data.cdc.gov/Public-Health-Surveillance/Weekly-Hospital-Respiratory-Admission-Levels-and-R/vdzy-6i9v)
- [CDC wastewater viral activity (`atcp-73re`)](https://data.cdc.gov/Public-Health-Surveillance/CDC-Wastewater-Viral-Activity-Level-for-SARS-CoV-2/atcp-73re)
- [NASA POWER Daily API](https://power.larc.nasa.gov/docs/services/api/temporal/daily/)
- [Open-Meteo Air Quality API (CAMS ENSEMBLE)](https://open-meteo.com/en/docs/air-quality-api)

Forecast origins and targets are weekly CDC dates. To allow for reporting delay, admissions features use values at least two weeks old, training labels must be at least two weeks old at each origin, and wastewater features use a 14-day delay. NASA weekly weather is dated at the end of its aggregation week. CDC's current admissions and wastewater feeds do not provide a complete historical release-vintage archive; the conservative delays prevent obvious calendar leakage but cannot rule out retrospective revisions in today's downloaded data. Interpret all scores with that limitation. Source outages, schema changes, delayed data, and unavailable state coverage are reported in the JSON. No forecasts or source observations are fabricated.

State-level wastewater and representative-point weather are not hospital-specific measurements. NASA weather and modeled Open-Meteo air quality use a representative state point, not area averages. The project is a planning prototype, not a clinical decision system. Public state-level forecasts do not identify which hospital will receive each admission. Uploaded hospital forecasts use absolute weekly counts and are labeled separately. Occupancy projections require uploaded census and staffed-bed history and remain scenario estimates.
