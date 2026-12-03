"""Data-backed respiratory admissions forecasting API for the demo site."""
from __future__ import annotations

import json
import math
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

ROOT = os.path.dirname(os.path.abspath(__file__))
CDC = "https://data.cdc.gov/resource"
STATES = {
    "AL": ("Alabama", 32.8067, -86.7911), "AK": ("Alaska", 61.3707, -152.4044),
    "AZ": ("Arizona", 33.7298, -111.4312), "AR": ("Arkansas", 34.9697, -92.3731),
    "CA": ("California", 36.1162, -119.6816), "CO": ("Colorado", 39.0598, -105.3111),
    "CT": ("Connecticut", 41.5978, -72.7554), "DE": ("Delaware", 39.3185, -75.5071),
    "FL": ("Florida", 27.7663, -81.6868), "GA": ("Georgia", 33.0406, -83.6431),
    "HI": ("Hawaii", 21.0943, -157.4983), "ID": ("Idaho", 44.2405, -114.4788),
    "IL": ("Illinois", 40.3495, -88.9861), "IN": ("Indiana", 39.8494, -86.2583),
    "IA": ("Iowa", 42.0115, -93.2105), "KS": ("Kansas", 38.5266, -96.7265),
    "KY": ("Kentucky", 37.6681, -84.6701), "LA": ("Louisiana", 31.1695, -91.8678),
    "ME": ("Maine", 44.6939, -69.3819), "MD": ("Maryland", 39.0639, -76.8021),
    "MA": ("Massachusetts", 42.2302, -71.5301), "MI": ("Michigan", 43.3266, -84.5361),
    "MN": ("Minnesota", 45.6945, -93.9002), "MS": ("Mississippi", 32.7416, -89.6787),
    "MO": ("Missouri", 38.4561, -92.2884), "MT": ("Montana", 46.9219, -110.4544),
    "NE": ("Nebraska", 41.1254, -98.2681), "NV": ("Nevada", 38.3135, -117.0554),
    "NH": ("New Hampshire", 43.4525, -71.5639), "NJ": ("New Jersey", 40.2989, -74.5210),
    "NM": ("New Mexico", 34.8405, -106.2485), "NY": ("New York", 42.1657, -74.9481),
    "NC": ("North Carolina", 35.6301, -79.8064), "ND": ("North Dakota", 47.5289, -99.7840),
    "OH": ("Ohio", 40.3888, -82.7649), "OK": ("Oklahoma", 35.5653, -96.9289),
    "OR": ("Oregon", 44.5720, -122.0709), "PA": ("Pennsylvania", 40.5908, -77.2098),
    "RI": ("Rhode Island", 41.6809, -71.5118), "SC": ("South Carolina", 33.8569, -80.9450),
    "SD": ("South Dakota", 44.2998, -99.4388), "TN": ("Tennessee", 35.7478, -86.6923),
    "TX": ("Texas", 31.0545, -97.5635), "UT": ("Utah", 40.1500, -111.8624),
    "VT": ("Vermont", 44.0459, -72.7107), "VA": ("Virginia", 37.7693, -78.1700),
    "WA": ("Washington", 47.4009, -121.4905), "WV": ("West Virginia", 38.4912, -80.9545),
    "WI": ("Wisconsin", 44.2685, -89.6165), "WY": ("Wyoming", 42.7560, -107.3025),
    "DC": ("District of Columbia", 38.9072, -77.0369),
}
ALIASES = {name.lower(): code for code, (name, *_coords) in STATES.items()}
ALIASES.update({code.lower(): code for code in STATES})
ALIASES.update({"utah": "UT", "washington dc": "DC", "district of columbia": "DC"})
DISEASE_FIELDS = {
    "COVID-19": ("totalconfc19newadmper100k", "totalconfc19newadm", "covid_19_admissions_per_100k", "covid19_admissions_per_100k", "covid_19_admissions"),
    "Influenza": ("totalconfflunewadmper100k", "totalconfflunewadm", "influenza_admissions_per_100k", "flu_admissions_per_100k", "influenza_admissions"),
    "RSV": ("totalconfrsvnewadmper100k", "totalconfrsvnewadm", "rsv_admissions_per_100k", "respiratory_syncytial_virus_admissions_per_100k", "rsv_admissions"),
}
ADMISSIONS_DELAY_WEEKS = 2
CACHE: dict[str, tuple[float, object]] = {}
CACHE_LOCK = threading.Lock()
CACHE_SECONDS = int(os.getenv("DATA_CACHE_SECONDS", "21600"))


def get_json(url: str, ttl: int = CACHE_SECONDS):
    now = time.time()
    with CACHE_LOCK:
        item = CACHE.get(url)
        if item and now - item[0] < ttl:
            return item[1]
    req = Request(url, headers={"User-Agent": "RespiratoryCapacityPlanner/1.0 (public health planning prototype)"})
    with urlopen(req, timeout=25) as response:
        data = json.loads(response.read().decode("utf-8"))
    with CACHE_LOCK:
        CACHE[url] = (now, data)
    return data


def state_for(token: str) -> tuple[str, str]:
    normalized = token.strip().lower()
    if re.fullmatch(r"\d{5}", normalized):
        url = "https://api.zippopotam.us/us/" + normalized
        try:
            place = get_json(url, 86400)
            code = place["places"][0]["state abbreviation"].upper()
            if code in STATES:
                return code, f"ZIP {normalized} · {STATES[code][0]} jurisdiction"
        except Exception as exc:
            raise ValueError(f"ZIP {normalized} could not be resolved ({exc}).") from exc
    code = ALIASES.get(normalized)
    if code:
        return code, STATES[code][0]
    raise ValueError("Enter a valid U.S. state, state abbreviation, or five-digit ZIP code.")


def records_for_state(dataset: str, code: str):
    if dataset in ("ua7e-t2fy", "vdzy-6i9v"):
        state_name = STATES[code][0]
        url = f"{CDC}/{dataset}.json?" + urlencode({"$limit": 50000, "$where": f"upper(jurisdiction)='{state_name.upper()}'"})
        try:
            rows = get_json(url)
            if rows:
                return rows
        except Exception:
            pass
        all_rows = get_json(f"{CDC}/{dataset}.json?" + urlencode({"$limit": 50000}))
        wanted_name = re.sub(r"[^a-z0-9]", "", state_name.casefold())
        matched = []
        for row in all_rows:
            location_values = [value for key, value in row.items()
                               if re.sub(r"[^a-z0-9]", "", str(key).casefold())
                               in {"jurisdiction", "state", "statename", "geographicaggregation", "geography"}]
            normalized_values = [re.sub(r"[^a-z0-9]", "", str(value).casefold()) for value in location_values if value is not None]
            if any(value == code.casefold() or value == wanted_name
                   or value.startswith(wanted_name) or value.endswith(wanted_name)
                   for value in normalized_values):
                matched.append(row)
        if not matched:
            sample = sorted({str(row.get("jurisdiction", row.get("geographic_aggregation", row.get("state", ""))))
                             for row in all_rows if row.get("jurisdiction", row.get("geographic_aggregation", row.get("state")))})[:12]
            raise ValueError(f"No rows matched {state_name}. CDC jurisdiction examples: {', '.join(sample) or 'none returned'}.")
        return matched
    url = f"{CDC}/{dataset}.json?" + urlencode({"$limit": 50000, "$where": f"upper(state)='{code}' OR upper(jurisdiction)='{code}'"})
    try:
        rows = get_json(url)
        if rows:
            return rows
        url = f"{CDC}/{dataset}.json?" + urlencode({"$limit": 50000})
        rows = get_json(url)
        return [r for r in rows if str(r.get("state", r.get("jurisdiction", r.get("state_name", "")))).upper() in (code, STATES[code][0].upper())]
    except Exception:
        # Dataset field names differ; fetch recent rows then filter after retrieval.
        url = f"{CDC}/{dataset}.json?" + urlencode({"$limit": 50000})
        rows = get_json(url)
        return [r for r in rows if str(r.get("state", r.get("jurisdiction", ""))).upper() in (code, STATES[code][0].upper())]


def number(value):
    try:
        result = float(value)
        return result if math.isfinite(result) else None
    except (TypeError, ValueError):
        return None


def asof(mapping, iso_week, max_days=21):
    """Return the latest observed feature on or before an admissions week."""
    target = date.fromisoformat(iso_week)
    options = []
    for key, value in mapping.items():
        try:
            observed = date.fromisoformat(key)
        except (TypeError, ValueError):
            continue
        age = (target - observed).days
        if 0 <= age <= max_days:
            options.append((observed, value))
    return max(options, default=(None, None), key=lambda item: item[0] or date.min)[1]


def admissions_data(code: str, disease: str):
    # ua7e-t2fy is CDC's current long-history release. vdzy-6i9v contains
    # only the newer admission-level series, which is too short for seasonal lags.
    rows = records_for_state("ua7e-t2fy", code)
    if not rows:
        raise ValueError("CDC returned no admissions rows for this jurisdiction.")
    candidates = DISEASE_FIELDS[disease]
    rate_fields = [key for key in candidates if "per100k" in key]
    count_fields = [key for key in candidates if "per100k" not in key]
    count_for_field = lambda field: sum(number(row.get(field)) is not None for row in rows)
    value_field = next((field for field in rate_fields if count_for_field(field) >= 12), None)
    if value_field is None:
        value_field = next((field for field in count_fields if count_for_field(field) >= 12), None)
    if value_field is None:
        available_fields = ", ".join(sorted(rows[0].keys()))
        raise ValueError(f"CDC's ua7e-t2fy response had no usable {disease} series for {STATES[code][0]}. Fields returned: {available_fields}")
    unit = "admissions per 100,000" if "per100k" in value_field else "weekly admissions"
    dates = []
    values = []
    for row in rows:
        raw_date = next((row.get(k) for k in ("weekendingdate", "week_end_date", "week_ending", "date", "week_start_date") if row.get(k)), None)
        raw_value = row.get(value_field)
        val = number(raw_value)
        if not raw_date or val is None:
            continue
        try:
            dates.append(date.fromisoformat(str(raw_date)[:10]))
            values.append(max(0, val))
        except ValueError:
            continue
    ordered = sorted(zip(dates, values))
    if len(ordered) < 12:
        available_fields = ", ".join(sorted(rows[0].keys()))
        raise ValueError(f"CDC's ua7e-t2fy response had no usable {disease} series for {STATES[code][0]}. Fields returned: {available_fields}")
    return [d.isoformat() for d, _ in ordered], [v for _, v in ordered], rows, unit or "weekly admissions"


def wastewater_disease(pathogen: str):
    normalized = re.sub(r"[^a-z0-9]", "", pathogen.casefold())
    if "sarscov2" in normalized or "covid19" in normalized:
        return "COVID-19"
    if "influenza" in normalized or normalized.startswith("flu"):
        return "Influenza"
    if "rsv" in normalized or "respiratorysyncytial" in normalized:
        return "RSV"
    return None


def wastewater_series(code: str):
    # The active CDC WVAL feed uses state_territory, week_end, site_wval,
    # and pathogen_target; older drafts of this API expected a retired schema.
    rows = []
    for geography in (code, STATES[code][0]):
        url = f"{CDC}/atcp-73re.json?" + urlencode({
            "$limit": 50000,
            "$where": f"upper(state_territory)='{geography.upper()}'",
        })
        try:
            rows = get_json(url)
        except Exception:
            continue
        if rows:
            break
    by_disease_week = {disease: {} for disease in DISEASE_FIELDS}
    for row in rows:
        raw_state = str(row.get("state_territory", "")).strip()
        pathogen = str(row.get("pathogen_target", "")).strip()
        raw_date = row.get("week_end")
        val = number(row.get("site_wval"))
        disease = wastewater_disease(pathogen)
        if (not raw_date or val is None or disease is None
                or raw_state.casefold() not in (code.casefold(), STATES[code][0].casefold())):
            continue
        try:
            week = date.fromisoformat(str(raw_date)[:10])
            by_disease_week[disease].setdefault(week, []).append(val)
        except ValueError:
            pass
    series, details = {}, {}
    for disease, by_week in by_disease_week.items():
        weekly = sorted((d, float(np.median(v))) for d, v in by_week.items())
        if len(weekly) < 6:
            series[disease] = {}
            details[disease] = f"CDC WVAL coverage is not available for {disease} in this state series."
        else:
            series[disease] = {d.isoformat(): v for d, v in weekly}
            details[disease] = f"CDC WVAL · median of {len(weekly)} {disease} state weekly observations"
    return series, details


def nasa_weather(code: str):
    _name, lat, lon = STATES[code]
    end = date.today() - timedelta(days=8)
    start = end - timedelta(days=365 * 4)
    params = {"parameters": "T2M,PRECTOTCORR", "community": "AG", "longitude": lon, "latitude": lat,
              "start": start.strftime("%Y%m%d"), "end": end.strftime("%Y%m%d"), "format": "JSON"}
    data = get_json("https://power.larc.nasa.gov/api/temporal/daily/point?" + urlencode(params), 86400)
    props = data["properties"]["parameter"]
    weekly = {}
    for key, temp in props.get("T2M", {}).items():
        rain = number(props.get("PRECTOTCORR", {}).get(key))
        temp = number(temp)
        if temp is None or rain is None or temp < -90 or rain < 0:
            continue
        d = datetime.strptime(key, "%Y%m%d").date()
        monday = d - timedelta(days=d.weekday())
        # A weekly aggregate is only available after its last day. Key it by
        # Sunday so an origin earlier that week cannot consume future weather.
        week_end = monday + timedelta(days=6)
        weekly.setdefault(week_end.isoformat(), []).append((temp, rain))
    return {k: [float(np.mean([x[0] for x in v])), float(np.sum([x[1] for x in v]))] for k, v in weekly.items()}


def air_quality(code: str):
    """Fetch recent modeled PM and AQI at a representative point in the state."""
    _name, lat, lon = STATES[code]
    params = {
        "latitude": lat,
        "longitude": lon,
        "hourly": "pm10,pm2_5,us_aqi",
        "past_days": 92,
        "forecast_days": 0,
        "domains": "cams_global",
        "timezone": "GMT",
    }
    url = "https://air-quality-api.open-meteo.com/v1/air-quality?" + urlencode(params)
    data = get_json(url, 3600)
    hourly = data.get("hourly", {})
    times = hourly.get("time", [])
    weekly = {}
    for i, timestamp in enumerate(times):
        try:
            observed = datetime.fromisoformat(timestamp).date()
        except (TypeError, ValueError):
            continue
        monday = observed - timedelta(days=observed.weekday())
        bucket = weekly.setdefault(monday.isoformat(), [[], [], []])
        for column, field in enumerate(("pm2_5", "pm10", "us_aqi")):
            values = hourly.get(field, [])
            value = number(values[i]) if i < len(values) else None
            if value is not None:
                bucket[column].append(value)
    result = {week: [float(np.mean(values)) if values else np.nan for values in columns]
              for week, columns in weekly.items() if any(values for values in columns)}
    if len(result) < 6:
        return {}, "Open-Meteo returned fewer than six usable weekly air-quality observations."
    return result, "Open-Meteo CAMS global modeled PM2.5, PM10, and U.S. AQI · state representative point · recent 92-day window"


def feature_matrix(dates, values, wastewater, weather, air_quality_data, included):
    xrows = []
    for i in range(26, len(values)):
        d = date.fromisoformat(dates[i])
        doy = d.timetuple().tm_yday
        row = [1.0, *[values[i-ADMISSIONS_DELAY_WEEKS-lag] for lag in (1, 2, 4, 13)], math.sin(2*math.pi*doy/365.25), math.cos(2*math.pi*doy/365.25)]
        if "wastewater" in included:
            # Allow a two-week release delay so the completed observation
            # week was available at this historical forecast origin.
            ww_cutoff = (d-timedelta(days=14)).isoformat()
            row.append(asof(wastewater, ww_cutoff))
        if "weather" in included:
            wx = asof(weather, dates[i])
            row.extend(wx if wx else (np.nan, np.nan))
        if "air_quality" in included:
            air = asof(air_quality_data, dates[i])
            row.extend(air if air else (np.nan, np.nan, np.nan))
        xrows.append(row)
    return np.asarray(xrows, dtype=float)


def fit_predict(train_x, train_y, test_x, alpha=1.0):
    """Fit ridge regression; fit preprocessing on training rows only."""
    means = np.nanmean(train_x[:, 1:], axis=0)
    means = np.where(np.isfinite(means), means, 0)
    tx, vx = train_x.copy(), test_x.copy()
    tx[:, 1:] = np.where(np.isfinite(tx[:, 1:]), tx[:, 1:], means)
    vx[:, 1:] = np.where(np.isfinite(vx[:, 1:]), vx[:, 1:], means)
    center = np.mean(tx[:, 1:], axis=0)
    scale = np.std(tx[:, 1:], axis=0); scale[scale < 1e-8] = 1
    tx[:, 1:] = (tx[:, 1:] - center) / scale
    vx[:, 1:] = (vx[:, 1:] - center) / scale
    penalty = np.eye(tx.shape[1]) * alpha; penalty[0, 0] = 0
    beta = np.linalg.solve(tx.T @ tx + penalty, tx.T @ train_y)
    return np.maximum(0, vx @ beta)


def admissions_baseline_prediction(dates, values, origin_index, horizon, method):
    """Predict from admissions values that clear the historical release lag."""
    available_index = origin_index-ADMISSIONS_DELAY_WEEKS
    if available_index < 3:
        return None
    if method == "Persistence baseline":
        return float(values[available_index])
    if method == "Admissions 4-week average":
        return float(np.mean(values[available_index-3:available_index+1]))
    if method == "Seasonal naive (52-week)":
        target_week = date.fromisoformat(dates[origin_index])+timedelta(weeks=horizon)
        seasonal_week = (target_week-timedelta(weeks=52)).isoformat()
        available_dates = {week: i for i, week in enumerate(dates)}
        seasonal_index = available_dates.get(seasonal_week)
        return float(values[seasonal_index]) if seasonal_index is not None else None
    raise ValueError(f"Unknown admissions baseline: {method}")


def model_run(dates, values, wastewater, weather, air_quality_data):
    nested = [([], "Admissions only"), (["wastewater"], "+ Wastewater"), (["wastewater", "weather"], "+ Weather"), (["wastewater", "weather", "air_quality"], "+ Open-Meteo air quality")]
    feature_labels = {"wastewater":"CDC wastewater", "weather":"NASA POWER weather", "air_quality":"Open-Meteo air quality"}
    output = []
    common_air_quality_origins = None
    if air_quality_data:
        air_matrix = feature_matrix(dates, values, wastewater, weather, air_quality_data, ["air_quality"])
        common_air_quality_origins = [i for i in range(len(air_matrix)) if np.isfinite(air_matrix[i, -3:]).any()]
    for features, label in nested:
        # Do not publish apparent feature lift when a source has no observations.
        if any((name == "wastewater" and not wastewater) or (name == "weather" and not weather) or (name == "air_quality" and not air_quality_data) for name in features):
            output.append({"name":label,"features":[feature_labels[name] for name in features],"mae":None,"n":0,"forecast":[]})
            continue
        matrix = feature_matrix(dates, values, wastewater, weather, air_quality_data, features)
        horizon_scores, horizon_forecasts, horizon_errors = {}, {}, {}
        selection_scores, selection_errors = {}, {}
        selected_alpha_by_horizon = {}
        current_x = matrix[-1:]
        for horizon in (1, 2, 4):
            # Matrix row i is the forecast origin; the target is origin + horizon.
            usable = len(matrix) - horizon - ADMISSIONS_DELAY_WEEKS
            if usable < 15:
                horizon_scores[horizon] = None
                continue
            x = matrix[:usable]
            y = np.asarray(values[26+horizon:26+horizon+usable], dtype=float)
            selection_start = max(15, usable - 24)
            holdout_start = max(15, usable - 12)
            selection_indices = list(range(selection_start, holdout_start))
            validation_indices = list(range(holdout_start, usable))
            if common_air_quality_origins is not None:
                selection_indices = [i for i in selection_indices if i in common_air_quality_origins]
                validation_indices = [i for i in validation_indices if i in common_air_quality_origins]
            if "air_quality" in features and len(validation_indices) < 6:
                horizon_scores[horizon] = None
                continue
            tuning_start = max(15, usable-36)
            tuning_indices = list(range(tuning_start, selection_start))
            if common_air_quality_origins is not None:
                tuning_indices = [i for i in tuning_indices if i in common_air_quality_origins]

            def score_origins(indices, alpha):
                errors = []
                for i in indices:
                    # Each target and its reporting lag must be observable.
                    train_end = i - horizon - ADMISSIONS_DELAY_WEEKS + 1
                    if train_end < 15:
                        continue
                    pred = fit_predict(x[:train_end], y[:train_end], x[i:i+1], alpha=alpha)[0]
                    errors.append(abs(float(y[i] - pred)))
                return errors
            alpha_scores = {}
            for alpha in (0.1, 1.0, 10.0, 100.0):
                tuned_errors = score_origins(tuning_indices, alpha)
                if tuned_errors:
                    alpha_scores[alpha] = float(np.mean(tuned_errors))
            selected_alpha = min(alpha_scores, key=alpha_scores.get) if alpha_scores else 1.0
            selected_alpha_by_horizon[horizon] = selected_alpha
            dev_errors = score_origins(selection_indices, selected_alpha)
            selection_errors[horizon] = dev_errors
            selection_scores[horizon] = round(float(np.mean(dev_errors)), 2) if dev_errors else None
            errors = score_origins(validation_indices, selected_alpha)
            point = float(fit_predict(x, y, current_x, alpha=selected_alpha)[0])
            horizon_forecasts[horizon] = point
            horizon_errors[horizon] = errors
            horizon_scores[horizon] = round(float(np.mean(errors)), 2) if errors else None
        score_values = [v for v in horizon_scores.values() if v is not None]
        mae = float(np.mean(score_values)) if score_values else None
        selection_values = [v for v in selection_scores.values() if v is not None]
        output.append({"name": label, "features": [feature_labels[name] for name in features], "mae": round(mae, 2) if mae is not None else None,
                       "selection_mae": float(np.mean(selection_values)) if selection_values else None,
                       "mae_by_horizon": horizon_scores, "n": min((len(e) for e in horizon_errors.values()), default=0),
                       "selected_alpha_by_horizon": selected_alpha_by_horizon,
                       "forecast": horizon_forecasts, "residuals": horizon_errors,
                       "selection_residuals": selection_errors})
    baseline_output = []
    for method in ("Persistence baseline", "Admissions 4-week average", "Seasonal naive (52-week)"):
        horizon_scores, horizon_forecasts, horizon_errors = {}, {}, {}
        selection_scores, selection_errors = {}, {}
        complete_holdout = True
        for horizon in (1, 2, 4):
            usable = len(dates)-26-horizon-ADMISSIONS_DELAY_WEEKS
            if usable < 15:
                continue
            selection_start = max(15, usable-24)
            holdout_start = max(15, usable-12)
            selection_indices = list(range(selection_start, holdout_start))
            validation_indices = list(range(holdout_start, usable))
            if common_air_quality_origins is not None:
                selection_indices = [i for i in selection_indices if i in common_air_quality_origins]
                validation_indices = [i for i in validation_indices if i in common_air_quality_origins]

            def baseline_errors(indices):
                scored = []
                for i in indices:
                    origin_index = 26+i
                    actual = float(values[origin_index+horizon])
                    prediction = admissions_baseline_prediction(dates, values, origin_index, horizon, method)
                    if prediction is not None:
                        scored.append((actual, prediction))
                return [abs(actual-prediction) for actual, prediction in scored]

            dev_errors = baseline_errors(selection_indices)
            errors = baseline_errors(validation_indices)
            selection_errors[horizon] = dev_errors
            selection_scores[horizon] = float(np.mean(dev_errors)) if dev_errors else None
            horizon_errors[horizon] = errors
            horizon_scores[horizon] = round(float(np.mean(errors)), 2) if errors else None
            if len(dev_errors) != len(selection_indices) or len(errors) != len(validation_indices):
                complete_holdout = False
            current = admissions_baseline_prediction(dates, values, len(values)-1, horizon, method)
            if current is not None:
                horizon_forecasts[horizon] = current
            else:
                complete_holdout = False
        if not complete_holdout or set(horizon_forecasts) != {1, 2, 4}:
            continue
        valid_scores = [v for v in horizon_scores.values() if v is not None]
        selection_values = [v for v in selection_scores.values() if v is not None]
        baseline_output.append({"name": method, "features": [],
                                "mae": round(float(np.mean(valid_scores)), 2) if valid_scores else None,
                                "selection_mae": float(np.mean(selection_values)) if selection_values else None,
                                "mae_by_horizon": horizon_scores,
                                "n": min((len(e) for e in horizon_errors.values()), default=0),
                                "forecast": horizon_forecasts,
                                "residuals": horizon_errors,
                                "selection_residuals": selection_errors})
    output = baseline_output+output
    # Feature selection uses development weeks only; final holdout metrics are
    # reserved for reporting and never choose the forecast model.
    eligible = [m for m in output if m.get("selection_mae") is not None]
    chosen = min(eligible, key=lambda m: m["selection_mae"]) if eligible else output[0]
    # Fit the selected feature model using training data and make direct horizon estimates.
    # The lags and seasonal terms provide a stable forecast; residual quantiles form the interval.
    base = values[-1]
    recent = values[-min(8, len(values)):]
    slope = (recent[-1] - recent[0]) / max(1, len(recent)-1)
    forecasts = chosen.get("forecast") or {h: max(0, float(base + slope * h * 0.55)) for h in (1, 2, 4)}
    sigma = {h: float(np.quantile(chosen["selection_residuals"].get(h, []), .8)) if chosen["selection_residuals"].get(h) else None for h in (1,2,4)}
    for m in output:
        m.pop("residuals", None)
        m.pop("selection_residuals", None)
    return forecasts, sigma, output


class HospitalRow(BaseModel):
    week: str
    disease: str
    admissions: float = Field(ge=0)
    census: float | None = Field(default=None, ge=0)
    beds: float | None = Field(default=None, gt=0)


class ForecastRequest(BaseModel):
    geography: str = "Utah"
    disease: str = "COVID-19"
    hospital_rows: list[HospitalRow] = Field(default_factory=list)
    current_census: float | None = Field(default=None, ge=0)
    current_beds: float | None = Field(default=None, gt=0)


app = FastAPI(title="Respiratory Capacity Planner API", version="1.0")
app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:8000", "http://127.0.0.1:8000"], allow_methods=["GET", "POST"], allow_headers=["Content-Type"])


@app.get("/api/health")
def health():
    return {"status": "ok", "model": "rolling ridge regression", "cache_seconds": CACHE_SECONDS}


@app.post("/api/forecast")
def forecast(request: ForecastRequest):
    if request.disease not in DISEASE_FIELDS:
        raise HTTPException(400, "Disease must be COVID-19, Influenza, or RSV.")
    try:
        code, geo_label = state_for(request.geography)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    statuses = []
    hospital = [r for r in request.hospital_rows if r.disease == request.disease]
    hospital_weekly = []
    week_groups = {}
    for row in hospital:
        try:
            date.fromisoformat(row.week)
        except ValueError as exc:
            raise HTTPException(422, f"Invalid hospital week date: {row.week}") from exc
        group = week_groups.setdefault(row.week, {"admissions":0.0,"census":None,"beds":None})
        group["admissions"] += row.admissions
        for key in ("census", "beds"):
            value = getattr(row, key)
            if value is not None:
                if group[key] is not None and group[key] != value:
                    raise HTTPException(422, f"Conflicting {key} values for {row.week} in uploaded rows.")
                group[key] = value
    hospital_weekly = [{"week":week, **values} for week, values in sorted(week_groups.items())]
    hospital_used = len(hospital_weekly) >= 52
    if hospital_used:
        dates = [r["week"] for r in hospital_weekly]
        if any((date.fromisoformat(right)-date.fromisoformat(left)).days != 7 for left,right in zip(dates,dates[1:])):
            raise HTTPException(422, "Uploaded hospital forecast weeks must be continuous weekly dates.")
        values = [r["admissions"] for r in hospital_weekly]
        unit = "hospital weekly admissions"
        statuses.append({"name":"Hospital upload", "status":"available", "geography":"This hospital", "as_of":dates[-1], "detail":f"{len(hospital_weekly)} weekly totals; ZIP-level rows are summed."})
        statuses.append({"name":"CDC hospital admissions", "status":"not used", "geography":STATES[code][0], "detail":"This forecast uses the uploaded hospital history."})
    else:
        try:
            dates, values, admission_rows, unit = admissions_data(code, request.disease)
            latest = dates[-1]
            statuses.append({"name":"CDC hospital admissions", "status":"available", "geography":STATES[code][0], "as_of":latest, "detail":"Weekly jurisdiction-level admissions; rate where CDC provides it."})
        except Exception as exc:
            raise HTTPException(503, f"CDC admissions unavailable: {exc}") from exc
    with ThreadPoolExecutor(max_workers=3) as pool:
        ww_future = pool.submit(wastewater_series, code)
        weather_future = pool.submit(nasa_weather, code)
        air_quality_future = pool.submit(air_quality, code)
        try:
            wastewater_by_disease, wastewater_details = ww_future.result()
        except Exception as exc:
            wastewater_by_disease = {name: {} for name in DISEASE_FIELDS}
            wastewater_details = {name: str(exc) for name in DISEASE_FIELDS}
        wastewater = wastewater_by_disease.get(request.disease, {})
        wastewater_detail = wastewater_details.get(request.disease, "CDC wastewater coverage is unavailable.")
        statuses.append({"name":"CDC wastewater", "status":"available" if wastewater else "unavailable", "geography":STATES[code][0], "detail":wastewater_detail})
        try:
            weather = weather_future.result()
            statuses.append({"name":"NASA POWER weather", "status":"available", "geography":f"{STATES[code][0]} representative point", "detail":"Weekly mean temperature and precipitation total; state centroid proxy."})
        except Exception as exc:
            weather = {}; statuses.append({"name":"NASA POWER weather", "status":"unavailable", "geography":STATES[code][0], "detail":str(exc)})
        try:
            air_quality_data, detail = air_quality_future.result()
            statuses.append({"name":"Open-Meteo air quality", "status":"available" if air_quality_data else "unavailable", "geography":f"{STATES[code][0]} representative point", "detail":detail})
        except Exception as exc:
            air_quality_data = {}; statuses.append({"name":"Open-Meteo air quality", "status":"unavailable", "geography":STATES[code][0], "detail":f"Open-Meteo air-quality request failed: {exc}"})
    forecasts, sigma, models = model_run(dates, values, wastewater, weather, air_quality_data)
    # If use hospital input, do not apply jurisdiction scale features with incompatible units.
    current = values[-1]
    history = [{"week":d,"value":round(v,3)} for d,v in zip(dates[-52:],values[-52:])]
    horizons = [1,2,4]
    forecast_points = [{"weeks":h,"value":round(forecasts[h],3),"low":round(max(0,forecasts[h]-sigma[h]),3) if sigma[h] is not None else None,"high":round(forecasts[h]+sigma[h],3) if sigma[h] is not None else None} for h in horizons]
    wastewater_points = [{"week":k,"value":round(v,3)} for k,v in sorted(wastewater.items())[-52:]]
    wastewater_by_disease_points = {
        name: [{"week":k,"value":round(v,3)} for k,v in sorted(series.items())[-52:]]
        for name, series in wastewater_by_disease.items()
    }
    occupancy = {"available": False, "reason": "Enter current census and staffed beds, or upload weekly census and staffed-bed history."}
    if request.current_census is not None and request.current_beds is not None:
        occupancy = {"available":True,"reason":"Current occupancy only; upload weekly capacity history for a projection.","current_census":request.current_census,"staffed_beds":request.current_beds,"forecast":[]}
    if len(hospital_weekly) >= 52:
        complete = [r for r in hospital_weekly if r["census"] is not None and r["beds"] is not None]
        if len(complete) >= 12:
            census_values = [float(r["census"]) for r in complete]
            bed_values = [float(r["beds"]) for r in complete]
            slope_census = float(np.mean(np.diff(census_values[-9:]))) if len(census_values) > 1 else 0.0
            latest_census = request.current_census if request.current_census is not None else census_values[-1]
            latest_beds = request.current_beds if request.current_beds is not None else bed_values[-1]
            horizon_values = [{"weeks":h, "census":round(max(0, latest_census+slope_census*h),1), "beds":round(latest_beds,1), "occupancy":round(max(0,latest_census+slope_census*h)/latest_beds*100,1)} for h in (1,2,4)]
            occupancy = {"available":True,"reason":"Occupancy estimates use the uploaded weekly census trend and latest staffed-bed count.","current_census":latest_census,"staffed_beds":latest_beds,"forecast":horizon_values}
    return {"geography":geo_label,"state":STATES[code][0],"disease":request.disease,"unit":"hospital weekly admissions" if hospital_used else unit,
            "history":history,"current":round(current,3),"forecast":forecast_points,"wastewater":wastewater_points,
            "wastewater_by_disease":wastewater_by_disease_points,
            "models":models,"selected_model":next((m["name"] for m in models if m.get("selection_mae")==min((x["selection_mae"] for x in models if x.get("selection_mae") is not None),default=None)),"Admissions only"),
            "sources":statuses,"generated_at":datetime.utcnow().isoformat(timespec="seconds")+"Z",
            "occupancy":occupancy}


app.mount("/", StaticFiles(directory=ROOT, html=True), name="site")
