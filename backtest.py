"""Chronological held-out evaluation for the respiratory admissions demo."""
from __future__ import annotations

import argparse
import gzip
import json
import math
import shutil
import sys
import time
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

import server

HORIZONS = (1, 2, 4)
LAGS = (1, 2, 4, 13)
ADMISSIONS_DELAY_WEEKS = 2
DISEASES = tuple(server.DISEASE_FIELDS)


@dataclass(frozen=True)
class Sample:
    origin: str
    target: str
    y: float
    features: tuple[float, ...]
    admission_lag_dates: tuple[str, ...]
    source_feature_dates: dict[str, str | None]
    persistence: float
    four_week_average: float
    seasonal_naive: float | None


def make_samples(dates, values, wastewater=None, weather=None, included=()):
    """Make explicitly dated origin -> target rows, with as-of feature values."""
    wastewater, weather = wastewater or {}, weather or {}
    samples = []
    for origin_i in range(max(LAGS)+ADMISSIONS_DELAY_WEEKS, len(values)):
        origin = date.fromisoformat(dates[origin_i])
        day = origin.timetuple().tm_yday
        row = [float(values[origin_i-ADMISSIONS_DELAY_WEEKS-lag]) for lag in LAGS]
        row.extend((math.sin(2*math.pi*day/365.25), math.cos(2*math.pi*day/365.25)))
        if "wastewater" in included:
            # CDC wastewater values can be released after the measured week;
            # require a conservative 14-day delay at every historical origin.
            ww_cutoff = (origin-timedelta(days=14)).isoformat()
            row.append(server.asof(wastewater, ww_cutoff))
        if "weather" in included:
            wx = server.asof(weather, origin.isoformat())
            row.extend(wx if wx is not None else (np.nan, np.nan))
        samples.append((origin.isoformat(), np.asarray(row, dtype=float)))
    return samples


def validate_alignment(origin, target, horizon, lag_dates, feature_dates=()):
    """Raise on a target/horizon mismatch or any feature dated after its origin."""
    o, t = date.fromisoformat(origin), date.fromisoformat(target)
    if (t-o).days != 7*horizon:
        raise ValueError(f"target {target} is not {horizon} weeks after origin {origin}")
    dates = [date.fromisoformat(d) for d in (*lag_dates, *feature_dates) if d is not None]
    if any(d > o for d in dates):
        raise ValueError(f"feature information after forecast origin {origin}")


def training_examples_at_origin(samples, origin):
    """Keep only labels whose conservative publication date is observable."""
    available_through = date.fromisoformat(origin)-timedelta(weeks=ADMISSIONS_DELAY_WEEKS)
    return [sample for sample in samples
            if date.fromisoformat(sample.target if isinstance(sample, Sample) else sample["target"])
            <= available_through]


def supervised(dates, values, wastewater, weather, horizon, included):
    base = make_samples(dates, values, wastewater, weather, included)
    rows = []
    date_index = {d: i for i, d in enumerate(dates)}
    for origin, x in base:
        oi = date_index[origin]
        ti = oi + horizon
        if ti >= len(dates):
            continue
        target = dates[ti]
        lag_dates = [dates[oi-ADMISSIONS_DELAY_WEEKS-lag] for lag in LAGS]
        if (date.fromisoformat(target)-date.fromisoformat(origin)).days != 7*horizon:
            continue
        if any((date.fromisoformat(day)-date.fromisoformat(origin)).days != -7*(lag+ADMISSIONS_DELAY_WEEKS)
               for day, lag in zip(lag_dates, LAGS)):
            continue
        # asof() only returns observations dated on/before origin. This also
        # documents the exact source date used for each optional feature.
        feature_dates = []
        source_dates = {}
        if "wastewater" in included:
            ww_cutoff = (date.fromisoformat(origin)-timedelta(days=14)).isoformat()
            key = latest_key(wastewater, ww_cutoff)
            feature_dates.append(key)
            source_dates["wastewater"] = key
        if "weather" in included:
            key = latest_key(weather, origin)
            feature_dates.append(key)
            source_dates["weather"] = key
        validate_alignment(origin, target, horizon, lag_dates, feature_dates)
        available_i = oi-ADMISSIONS_DELAY_WEEKS
        seasonal_week = (date.fromisoformat(target)-timedelta(weeks=52)).isoformat()
        seasonal_i = date_index.get(seasonal_week)
        seasonal = float(values[seasonal_i]) if seasonal_i is not None else None
        rows.append(Sample(origin, target, float(values[ti]), tuple(x),
                           tuple(lag_dates), source_dates,
                           float(values[available_i]),
                           float(np.mean(values[available_i-3:available_i+1])),
                           seasonal))
    return rows


def latest_key(mapping, origin):
    cutoff = date.fromisoformat(origin)
    valid = []
    for key in mapping:
        try:
            d = date.fromisoformat(key)
        except (TypeError, ValueError):
            continue
        if d <= cutoff and (cutoff-d).days <= 21:
            valid.append((d, key))
    return max(valid, default=(None, None))[1]


def ridge_predict(train_x, train_y, test_x, alpha=1.0):
    """Ridge with training-only imputation and identical train/test scaling."""
    x, v = np.asarray(train_x, float).copy(), np.asarray(test_x, float).copy()
    means = column_means(x)
    x = np.where(np.isfinite(x), x, means)
    v = np.where(np.isfinite(v), v, means)
    center = x.mean(axis=0)
    scale = x.std(axis=0)
    scale[scale < 1e-8] = 1.0
    x = (x-center)/scale
    v = (v-center)/scale
    y_center = float(np.mean(train_y))
    penalty = np.eye(x.shape[1])*alpha
    beta = np.linalg.solve(x.T@x+penalty, x.T@(np.asarray(train_y, float)-y_center))
    return np.maximum(0.0, y_center+v@beta)


def column_means(matrix):
    finite = np.isfinite(matrix)
    counts = finite.sum(axis=0)
    sums = np.where(finite, matrix, 0.0).sum(axis=0)
    return np.divide(sums, counts, out=np.zeros_like(sums, dtype=float), where=counts > 0)


def metrics(actual, predicted):
    err = np.asarray(actual, float)-np.asarray(predicted, float)
    return {"mae": float(np.mean(np.abs(err))), "rmse": float(np.sqrt(np.mean(err**2)))}


def moving_block_interval(differences, block=4, reps=3000, seed=20261203):
    """Bootstrap paired per-week error differences with circular moving blocks."""
    d = np.asarray(differences, float)
    n = len(d)
    if n == 0:
        return {"mean_difference": None, "ci_low": None, "ci_high": None, "p_value": None}
    if n < 20:
        return {"mean_difference": float(d.mean()), "ci_low": None, "ci_high": None,
                "p_value": None, "note": "Fewer than 20 paired weeks; inference is not reliable."}
    rng = np.random.default_rng(seed)
    width = min(block, n)
    starts = np.arange(n)
    draws = np.empty(reps)
    chunks = math.ceil(n/width)
    for b in range(reps):
        ids = np.concatenate([(s+np.arange(width)) % n for s in rng.choice(starts, chunks)])[:n]
        draws[b] = d[ids].mean()
    observed = float(d.mean())
    centered = draws-observed
    p = (1+np.count_nonzero(np.abs(centered) >= abs(observed)))/(reps+1)
    return {"mean_difference": observed, "ci_low": float(np.quantile(draws, .025)),
            "ci_high": float(np.quantile(draws, .975)), "p_value": float(p),
            "note": "Exploratory 4-week moving-block bootstrap; one annual holdout still limits inference."}


def holm_adjust(rows):
    valid = sorted(((i, row["paired"]["p_value"]) for i, row in enumerate(rows)
                    if row.get("paired", {}).get("p_value") is not None),
                   key=lambda item: item[1])
    m = len(valid)
    adjusted, running = {}, 0.0
    for rank, (i, p) in enumerate(valid):
        running = max(running, min(1.0, (m-rank)*p))
        adjusted[i] = running
    for i, row in enumerate(rows):
        row.setdefault("paired", {})["p_value_holm"] = adjusted.get(i)


def candidate_predictions(train, tests, model_name, alpha=1.0):
    x_train = np.asarray([s.features for s in train], float)
    y_train = np.asarray([s.y for s in train], float)
    x_test = np.asarray([s.features for s in tests], float)
    if model_name == "Persistence baseline":
        return np.asarray([s.persistence for s in tests], float)
    if model_name == "Admissions 4-week average":
        return np.asarray([s.four_week_average for s in tests], float)
    if model_name == "Seasonal naive (52-week)":
        return np.asarray([s.seasonal_naive for s in tests], float)
    if model_name.startswith("HistGradientBoosting"):
        model = HistGradientBoostingRegressor(max_iter=100, max_leaf_nodes=7,
                                               l2_regularization=1.0, random_state=1729)
        means = column_means(x_train)
        model.fit(np.where(np.isfinite(x_train), x_train, means), y_train)
        return np.maximum(0, model.predict(np.where(np.isfinite(x_test), x_test, means)))
    return ridge_predict(x_train, y_train, x_test, alpha=alpha)


def select_ridge_alpha(training_rows, development_rows, model_name, candidates=(0.1, 1.0, 10.0, 100.0)):
    """Tune ridge strength on earlier expanding-window predictions only."""
    if not development_rows:
        return 1.0
    validation = development_rows[-12:]
    losses = {}
    for alpha in candidates:
        errors = []
        for sample in validation:
            train = training_examples_at_origin(training_rows, sample.origin)
            if len(train) < 20:
                continue
            x = np.asarray([row.features for row in train], float)
            y = np.asarray([row.y for row in train], float)
            pred = ridge_predict(x, y, np.asarray([sample.features]), alpha=alpha)[0]
            errors.append(abs(sample.y-pred))
        if errors:
            losses[alpha] = float(np.mean(errors))
    return min(losses, key=losses.get) if losses else 1.0


def pooled_training_rows(raw_rows):
    """Create rate-only, multi-state and multi-disease dated training examples."""
    values = {}
    rate_fields = {
        "COVID-19": "totalconfc19newadmper100k",
        "Influenza": "totalconfflunewadmper100k",
        "RSV": "totalconfrsvnewadmper100k",
    }
    for row in raw_rows:
        location = str(row.get("jurisdiction", "")).strip().casefold()
        code = server.ALIASES.get(location)
        if not code:
            continue
        raw_date = str(row.get("weekendingdate", ""))[:10]
        try:
            date.fromisoformat(raw_date)
        except ValueError:
            continue
        for di, (disease, field) in enumerate(rate_fields.items()):
            y = server.number(row.get(field))
            if y is not None:
                values.setdefault((code, disease), {})[raw_date] = y
    rows = []
    for (code, disease), series in values.items():
        dates = sorted(series)
        vals = [series[d] for d in dates]
        for i in range(max(LAGS)+ADMISSIONS_DELAY_WEEKS, len(dates)):
            origin, origin_date = dates[i], date.fromisoformat(dates[i])
            if any((date.fromisoformat(dates[i-ADMISSIONS_DELAY_WEEKS-lag])-origin_date).days != -7*(lag+ADMISSIONS_DELAY_WEEKS) for lag in LAGS):
                continue
            doy = origin_date.timetuple().tm_yday
            x = [vals[i-ADMISSIONS_DELAY_WEEKS-lag] for lag in LAGS]
            x.extend((math.sin(2*math.pi*doy/365.25), math.cos(2*math.pi*doy/365.25)))
            x.extend(1.0 if disease == choice else 0.0 for choice in DISEASES)
            for horizon in HORIZONS:
                target_i = i+horizon
                if target_i >= len(dates) or (date.fromisoformat(dates[target_i])-origin_date).days != 7*horizon:
                    continue
                rows.append({"state": code, "disease": disease, "origin": origin,
                             "target": dates[target_i], "horizon": horizon,
                             "y": vals[target_i], "features": x})
    states = {row["state"] for row in rows}
    return rows, states


def pooled_predictions(pooled_rows, origin, disease, horizon, test_features):
    if not pooled_rows:
        raise ValueError("Pooled model training data is unavailable.")
    train = [row for row in training_examples_at_origin(pooled_rows, origin)
             if row["horizon"] == horizon and
             (date.fromisoformat(origin)-date.fromisoformat(row["target"])).days >= 0]
    if len(train) < 100 or len({row["state"] for row in train}) < 5:
        raise ValueError("Pooled model needs at least 100 prior rows across 5 states.")
    x = np.asarray([row["features"] for row in train], float)
    y = np.asarray([row["y"] for row in train], float)
    disease_flags = np.asarray([1.0 if disease == choice else 0.0 for choice in DISEASES])
    test = np.concatenate([np.asarray(test_features, float), disease_flags])[None, :]
    means = column_means(x)
    model = HistGradientBoostingRegressor(max_iter=100, max_leaf_nodes=7,
                                          l2_regularization=1.0, random_state=1729)
    model.fit(np.where(np.isfinite(x), x, means), y)
    return np.maximum(0.0, model.predict(np.where(np.isfinite(test), test, means)))


def evaluate_disease(dates, values, wastewater, weather, disease, horizons, holdout_weeks=12,
                     pooled_rows=None, pooled_states=None):
    outputs = []
    unit = "admissions per 100,000"  # caller substitutes when CDC returns counts
    variants = [
        ("Persistence baseline", (), "persistence"),
        ("Admissions 4-week average", (), "mean4"),
        ("Seasonal naive (52-week)", (), "seasonal"),
        ("Regularized regression", (), "ridge"),
    ]
    if wastewater:
        variants.append(("Admissions + wastewater", ("wastewater",), "ridge"))
        if weather:
            variants.extend([
                ("Admissions + wastewater + weather", ("wastewater", "weather"), "ridge"),
                ("HistGradientBoosting (admissions + wastewater + weather)",
                 ("wastewater", "weather"), "tree"),
            ])
    if pooled_rows and len(pooled_states or ()) >= 5:
        variants.append(("Pooled HistGradientBoosting (states + diseases)", (), "pooled"))
    for horizon in horizons:
        horizon_variants = list(variants)
        rows_by_model = {}
        for name, features, _kind in horizon_variants:
            rows_by_model[name] = supervised(dates, values, wastewater, weather, horizon, features)
        # Choose target weeks once per disease/horizon, then use that exact set
        # for every model. Sources may be missing; training-only imputation handles it.
        target_dates = sorted({r.target for r in rows_by_model["Regularized regression"]})
        scored_targets = target_dates[-holdout_weeks:]
        tests = {name: [r for r in samples if r.target in scored_targets]
                 for name, samples in rows_by_model.items()}
        if not scored_targets:
            continue
        if any(r.seasonal_naive is None for r in tests["Seasonal naive (52-week)"]):
            horizon_variants = [item for item in horizon_variants if item[0] != "Seasonal naive (52-week)"]
            rows_by_model.pop("Seasonal naive (52-week)", None)
            tests.pop("Seasonal naive (52-week)", None)
        baseline_actual = [r.y for r in tests["Persistence baseline"]]
        baseline_pred = candidate_predictions([], tests["Persistence baseline"], "Persistence baseline")
        base_errors = np.abs(np.asarray(baseline_actual)-baseline_pred)
        baseline_metric = metrics(baseline_actual, baseline_pred)
        simple_baselines = ["Persistence baseline", "Admissions 4-week average"]
        if "Seasonal naive (52-week)" in tests:
            simple_baselines.append("Seasonal naive (52-week)")
        simple_errors = {name: metrics([r.y for r in tests[name]],
                                       candidate_predictions([], tests[name], name))["mae"]
                         for name in simple_baselines}
        best_simple_baseline = min(simple_errors, key=simple_errors.get)
        best_simple_baseline_mae = simple_errors[best_simple_baseline]
        comparisons = []
        error_arrays = {"Persistence baseline": base_errors}
        selected_alphas = {}
        for name, _features, _kind in horizon_variants:
            sample_rows = tests[name]
            if _kind in {"persistence", "mean4", "seasonal"}:
                pred = candidate_predictions([], sample_rows, name)
            else:
                preds = []
                alpha = 1.0
                if _kind == "ridge":
                    dev_rows = [r for r in rows_by_model[name]
                                if r.target < scored_targets[0]]
                    alpha = select_ridge_alpha(rows_by_model[name], dev_rows, name)
                    selected_alphas[name] = alpha
                for sample in sample_rows:
                    # Each label must be reported by the test origin (two-week
                    # delay); the test target is never included in model fitting.
                    train = training_examples_at_origin(rows_by_model[name], sample.origin)
                    if _kind == "pooled":
                        preds.append(float(pooled_predictions(
                            pooled_rows, sample.origin, disease, horizon,
                            sample.features)[0]))
                    else:
                        preds.append(candidate_predictions(train, [sample], name, alpha=alpha)[0])
                pred = np.asarray(preds)
            actual = np.asarray([r.y for r in sample_rows])
            score = metrics(actual, pred)
            model_errors = np.abs(actual-pred)
            error_arrays[name] = model_errors
            differences = base_errors-model_errors
            paired = moving_block_interval(differences)
            comparisons.append({
                "model": name, "disease": disease, "horizon_weeks": horizon,
                "target_unit": unit, "holdout_n": len(actual),
                "holdout_start": sample_rows[0].target if sample_rows else None,
                "holdout_end": sample_rows[-1].target if sample_rows else None,
                "holdout_target_dates": [r.target for r in sample_rows],
                "holdout_alignment": [{
                    "forecast_origin": r.origin,
                    "target_week": r.target,
                    "admissions_lag_weeks": list(r.admission_lag_dates),
                    "external_feature_dates": r.source_feature_dates,
                    "admissions_label_available_through":
                        (date.fromisoformat(r.origin)-timedelta(weeks=ADMISSIONS_DELAY_WEEKS)).isoformat(),
                } for r in sample_rows],
                **score,
                "improvement_vs_baseline_mae": baseline_metric["mae"]-score["mae"],
                "best_simple_baseline": best_simple_baseline,
                "best_simple_baseline_mae": best_simple_baseline_mae,
                "improvement_vs_best_simple_baseline_mae": best_simple_baseline_mae-score["mae"],
                "selected_ridge_alpha": selected_alphas.get(name),
                "holdout_week_scores": [{"target_week": r.target, "observed": r.y,
                                         "predicted": float(p),
                                         "absolute_error": float(abs(r.y-p))}
                                        for r, p in zip(sample_rows, pred)],
                "paired_baseline_minus_model_absolute_error": paired,
                "data_start": dates[0], "data_end": dates[-1],
            })
        persistence_result = next(row for row in comparisons if row["model"] == "Persistence baseline")
        persistence_result["paired_baseline_minus_model_absolute_error"] = {
            "mean_difference": 0.0, "ci_low": 0.0, "ci_high": 0.0,
            "p_value": None, "note": "Reference model."}
        pairwise = []
        for left_i, left in enumerate(comparisons):
            for right in comparisons[left_i+1:]:
                delta = error_arrays[left["model"]]-error_arrays[right["model"]]
                pair = moving_block_interval(delta)
                pairwise.append({"model_a": left["model"], "model_b": right["model"],
                                 "mean_error_a_minus_b": pair["mean_difference"],
                                 "ci_low": pair["ci_low"], "ci_high": pair["ci_high"],
                                 "p_value": pair["p_value"], "p_value_holm": None,
                                 "note": pair["note"]})
        comparisons[0]["pairwise_error_differences"] = pairwise
        outputs.extend(comparisons)
    return outputs


def persistent_cache(cache_path, refresh=False):
    """Wrap the server's source fetcher with a portable, explicit disk cache."""
    original = server.get_json
    cache_path = Path(cache_path)
    try:
        if cache_path.exists() and not refresh:
            opener = gzip.open if str(cache_path).endswith(".gz") else open
            with opener(cache_path, "rt", encoding="utf-8") as source:
                disk = json.load(source)
        elif str(cache_path).endswith(".gz") and not refresh:
            legacy = Path(str(cache_path)[:-3])
            with legacy.open(encoding="utf-8") as source:
                disk = json.load(source)
        else:
            disk = {}
    except (OSError, json.JSONDecodeError):
        disk = {}
    touched = bool(str(cache_path).endswith(".gz") and not cache_path.exists()
                   and Path(str(cache_path)[:-3]).exists() and not refresh)
    def cached(url, ttl=server.CACHE_SECONDS):
        nonlocal touched
        entry = disk.get(url)
        if entry and time.time()-entry["saved_at"] < 30*86400:
            return entry["data"]
        data = original(url, ttl=0)
        disk[url] = {"saved_at": time.time(), "data": data}
        touched = True
        return data
    server.get_json = cached
    def save():
        if touched:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            if str(cache_path).endswith(".gz"):
                with gzip.open(cache_path, "wt", encoding="utf-8") as target:
                    json.dump(disk, target)
            else:
                cache_path.write_text(json.dumps(disk))
    return save


def fetch_pooled_source():
    fields = ["jurisdiction", "weekendingdate", "totalconfc19newadmper100k",
              "totalconfflunewadmper100k", "totalconfrsvnewadmper100k"]
    url = server.CDC+"/ua7e-t2fy.json?"+server.urlencode({"$limit": 50000, "$select": ",".join(fields)})
    raw = server.get_json(url)
    rows, states = pooled_training_rows(raw)
    return rows, states, raw


def series_from_pooled_rows(raw_rows, code, disease):
    field = {"COVID-19": "totalconfc19newadmper100k",
             "Influenza": "totalconfflunewadmper100k",
             "RSV": "totalconfrsvnewadmper100k"}[disease]
    by_date = {}
    for row in raw_rows:
        location = str(row.get("jurisdiction", "")).strip().casefold()
        if server.ALIASES.get(location) != code:
            continue
        raw_date = str(row.get("weekendingdate", ""))[:10]
        value = server.number(row.get(field))
        if value is not None:
            by_date[raw_date] = value
    dates = sorted(by_date)
    if len(dates) < 12:
        return None
    return dates, [by_date[d] for d in dates], "admissions per 100,000"


def run(args):
    save_cache = persistent_cache(args.cache_file, args.refresh)
    code, _label = server.state_for(args.geography)
    diseases = DISEASES if args.disease.lower() == "all" else (args.disease,)
    unknown = set(diseases)-set(DISEASES)
    if unknown:
        raise ValueError(f"Unknown disease(s): {', '.join(unknown)}")
    result = []
    unavailable = {}
    pooled_rows, pooled_states, raw_source_rows = [], set(), []
    try:
        pooled_rows, pooled_states, raw_source_rows = fetch_pooled_source()
        if len(pooled_states) < 5:
            raise ValueError(f"Only {len(pooled_states)} states have usable pooled rate data.")
    except Exception as exc:
        unavailable["pooled_model"] = str(exc)
        pooled_rows, pooled_states = [], set()
    for disease in diseases:
        try:
            local_series = series_from_pooled_rows(raw_source_rows, code, disease)
            if local_series:
                dates, values, unit = local_series
            else:
                dates, values, _raw, unit = server.admissions_data(code, disease)
            ww_all, _details = server.wastewater_series(code)
            weather = server.nasa_weather(code)
            rows = evaluate_disease(dates, values, ww_all.get(disease, {}), weather,
                                    disease, args.horizons, args.holdout_weeks,
                                    pooled_rows, pooled_states)
            for row in rows:
                row["target_unit"] = unit
                row["geography"] = server.STATES[code][0]
                row["wastewater_data_available"] = bool(ww_all.get(disease))
                row["weather_data_available"] = bool(weather)
                row["pooled_training_state_count"] = len(pooled_states)
                row["pooled_training_row_count"] = len(pooled_rows)
            result.extend(rows)
        except Exception as exc:
            unavailable[disease] = str(exc)
    save_cache()
    source_snapshot = None
    if args.archive_snapshot:
        cache_path = Path(args.cache_file)
        if cache_path.exists():
            snapshot_dir = Path(args.snapshot_dir)
            snapshot_dir.mkdir(parents=True, exist_ok=True)
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
            snapshot_path = snapshot_dir/f"sources-{stamp}.json.gz"
            shutil.copy2(cache_path, snapshot_path)
            source_snapshot = str(snapshot_path)
    if not result:
        raise RuntimeError(f"No scores produced. Source errors: {unavailable}")
    all_pairs = [pair for row in result for pair in row.get("pairwise_error_differences", [])]
    holm_rows = [{"paired": {"p_value": pair["p_value"]}} for pair in all_pairs]
    holm_adjust(holm_rows)
    for pair, adjusted in zip(all_pairs, holm_rows):
        pair["p_value_holm"] = adjusted["paired"]["p_value_holm"]
    for row in result:
        baseline_pair = next((p for p in row.get("pairwise_error_differences", [])
                              if p["model_a"] == "Persistence baseline"), None)
        if baseline_pair:
            continue
        pair = next((p for source in result if source["disease"] == row["disease"] and
                     source["horizon_weeks"] == row["horizon_weeks"]
                     for p in source.get("pairwise_error_differences", [])
                     if p["model_a"] == "Persistence baseline" and p["model_b"] == row["model"]), None)
        if pair:
            row["paired_baseline_minus_model_absolute_error"]["p_value"] = pair["p_value"]
            row["paired_baseline_minus_model_absolute_error"]["p_value_holm"] = pair["p_value_holm"]
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"evaluation": "chronological final holdout; not used for model selection",
                               "geography": server.STATES[code][0], "results": result,
                               "source_snapshot": source_snapshot,
                               "unavailable": unavailable,
                               "inference_note": "The default one-year holdout is a single seasonal cycle. Four-week moving-block bootstrap intervals and Holm-adjusted p-values are exploratory; source revisions cannot be reconstructed from current-vintage CDC feeds. State-level estimates are not hospital-specific."}, indent=2))
    print(f"Geography: {server.STATES[code][0]} | target units from CDC (rate when available, otherwise counts)")
    print("Final chronological holdout; candidate comparisons use identical target weeks by disease and horizon.")
    print(f"Saved: {out} | data date range: {min(r['data_start'] for r in result)} to {max(r['data_end'] for r in result)}")
    for disease in diseases:
        for horizon in args.horizons:
            subset = [r for r in result if r["disease"] == disease and r["horizon_weeks"] == horizon]
            if not subset:
                continue
            dates_scored = subset[0]["holdout_target_dates"]
            print(f"\n{disease}, {horizon}-week horizon | n={len(dates_scored)} | targets {dates_scored[0]}..{dates_scored[-1]}")
            print(f"{'Model':53} {'MAE':>9} {'RMSE':>9} {'MAE lift':>10}")
            for row in subset:
                print(f"{row['model'][:53]:53} {row['mae']:9.3f} {row['rmse']:9.3f} {row['improvement_vs_baseline_mae']:10.3f}")
            for row in subset[1:]:
                paired = row["paired_baseline_minus_model_absolute_error"]
                print(f"  paired lift CI: {paired['ci_low']} to {paired['ci_high']}; Holm p={paired.get('p_value_holm')}; {paired['note']}")
    if unavailable:
        print("\nUnavailable:", json.dumps(unavailable, sort_keys=True))
    print("Interpretation: MAE is average absolute error in the displayed target units. A positive MAE lift means lower error than persistence on this held-out period; it does not establish operational value. State-level forecasts are not hospital-specific.")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--geography", default="Utah")
    parser.add_argument("--disease", default="all", help="COVID-19, Influenza, RSV, or all")
    parser.add_argument("--horizons", default="1,2,4")
    parser.add_argument("--holdout-weeks", type=int, default=52)
    parser.add_argument("--output", default="results/backtest.json")
    parser.add_argument("--cache-file", default=".cache/source-data.json.gz")
    parser.add_argument("--refresh", action="store_true", help="ignore cached source responses and fetch again")
    parser.add_argument("--archive-snapshot", action="store_true",
                        help="save an immutable copy of the source cache used by this run")
    parser.add_argument("--snapshot-dir", default=".cache/snapshots")
    args = parser.parse_args(argv)
    args.horizons = tuple(int(x) for x in args.horizons.split(","))
    if not args.horizons or any(h not in HORIZONS for h in args.horizons):
        parser.error("--horizons must be a comma-separated subset of 1,2,4")
    if args.holdout_weeks < 1:
        parser.error("--holdout-weeks must be positive")
    try:
        run(args)
    except Exception as exc:
        print(f"Backtest failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
