import unittest
from datetime import date, timedelta

import numpy as np

import backtest
import server


class BacktestTests(unittest.TestCase):
    def series(self, count=80):
        start = date(2024, 1, 6)  # CDC week ending Saturday
        dates = [(start + timedelta(days=7*i)).isoformat() for i in range(count)]
        values = [10.0 + i * .2 for i in range(count)]
        return dates, values

    def test_horizon_alignment_and_origin_cutoff(self):
        dates, values = self.series()
        weather = {d: [float(i), float(i)] for i, d in enumerate(dates)}
        rows = backtest.supervised(dates, values, {}, weather, 4, ("weather",))
        sample = rows[-10]
        origin_i = dates.index(sample.origin)
        self.assertEqual((dates.index(sample.target)-origin_i), 4)
        self.assertEqual(sample.y, values[origin_i+4])
        self.assertEqual(sample.persistence, values[origin_i-backtest.ADMISSIONS_DELAY_WEEKS])
        self.assertAlmostEqual(sample.four_week_average,
                               np.mean(values[origin_i-backtest.ADMISSIONS_DELAY_WEEKS-3:
                                               origin_i-backtest.ADMISSIONS_DELAY_WEEKS+1]))
        self.assertEqual(sample.seasonal_naive, values[origin_i+4-52])
        # Weather row belongs to the origin's week-ending date, never the target.
        self.assertEqual(sample.features[-2], float(origin_i))
        backtest.validate_alignment(sample.origin, sample.target, 4,
                                    [dates[origin_i-backtest.ADMISSIONS_DELAY_WEEKS-lag] for lag in backtest.LAGS],
                                    [dates[origin_i]])
        with self.assertRaises(ValueError):
            backtest.validate_alignment(sample.origin, sample.target, 4,
                                        [dates[origin_i-backtest.ADMISSIONS_DELAY_WEEKS-lag] for lag in backtest.LAGS],
                                        [dates[origin_i+1]])

    def test_future_feature_change_cannot_change_origin_features(self):
        dates, values = self.series()
        origin_i = 40
        origin = dates[origin_i]
        ww = {dates[origin_i-2]: 12.0, dates[origin_i+1]: 9999.0}
        samples = backtest.make_samples(dates, values, ww, {}, ("wastewater",))
        row = next(features for day, features in samples if day == origin)
        self.assertEqual(row[-1], 12.0)
        self.assertLessEqual(backtest.latest_key(ww, origin), origin)

    def test_training_labels_respect_publication_delay(self):
        dates, values = self.series()
        origin = dates[40]
        rows = backtest.supervised(dates, values, {}, {}, 1, ())
        selected = backtest.training_examples_at_origin(rows, origin)
        cutoff = date.fromisoformat(origin)-timedelta(weeks=backtest.ADMISSIONS_DELAY_WEEKS)
        self.assertTrue(all(date.fromisoformat(row.target) <= cutoff for row in selected))
        self.assertTrue(all(date.fromisoformat(row.target) > cutoff
                            for row in rows if row not in selected))

    def test_common_holdout_dates_for_all_candidates(self):
        dates, values = self.series()
        rows = backtest.evaluate_disease(dates, values, {}, {}, "COVID-19", (1, 2, 4), 8)
        for horizon in (1, 2, 4):
            group = [r for r in rows if r["horizon_weeks"] == horizon]
            target_sets = [r["holdout_target_dates"] for r in group]
            self.assertTrue(group)
            self.assertTrue(all(x == target_sets[0] for x in target_sets))
            self.assertEqual(len(target_sets[0]), 8)
            self.assertIn("Admissions 4-week average", [r["model"] for r in group])
            self.assertIn("Seasonal naive (52-week)", [r["model"] for r in group])
            self.assertTrue(all(r["selected_ridge_alpha"] in {.1, 1.0, 10.0, 100.0}
                                for r in group if r["model"] == "Regularized regression"))

    def test_metric_calculation(self):
        score = backtest.metrics([1, 2, 4], [2, 2, 1])
        self.assertAlmostEqual(score["mae"], 4/3)
        self.assertAlmostEqual(score["rmse"], np.sqrt(10/3))

    def test_holm_adjustment_sorts_by_raw_p_value(self):
        rows = [{"paired": {"p_value": .03}}, {"paired": {"p_value": .01}},
                {"paired": {"p_value": .20}}]
        backtest.holm_adjust(rows)
        self.assertAlmostEqual(rows[0]["paired"]["p_value_holm"], .06)
        self.assertAlmostEqual(rows[1]["paired"]["p_value_holm"], .03)
        self.assertAlmostEqual(rows[2]["paired"]["p_value_holm"], .20)

    def test_ridge_preprocessing_uses_same_training_transform(self):
        x = np.column_stack([np.arange(12, dtype=float), np.arange(12, dtype=float)*2+50])
        y = np.arange(12, dtype=float)*3+7
        test = np.array([[100., 250.]])
        pred = backtest.ridge_predict(x, y, test, alpha=.001)[0]
        self.assertAlmostEqual(pred, 307, delta=1.0)

    def test_server_fit_predict_center_is_training_derived(self):
        x = np.column_stack([np.ones(20), np.arange(20, dtype=float)])
        y = 4 + 2*np.arange(20, dtype=float)
        pred = server.fit_predict(x, y, np.array([[1., 40.]]))[0]
        self.assertAlmostEqual(pred, 81.095, delta=.1)

    def test_server_admissions_baselines_use_observable_and_target_aligned_weeks(self):
        dates, values = self.series(120)
        origin_index, horizon = 100, 4
        observed_index = origin_index-server.ADMISSIONS_DELAY_WEEKS
        self.assertEqual(server.admissions_baseline_prediction(
            dates, values, origin_index, horizon, "Persistence baseline"), values[observed_index])
        self.assertAlmostEqual(server.admissions_baseline_prediction(
            dates, values, origin_index, horizon, "Admissions 4-week average"),
            np.mean(values[observed_index-3:observed_index+1]))
        self.assertEqual(server.admissions_baseline_prediction(
            dates, values, origin_index, horizon, "Seasonal naive (52-week)"), values[origin_index+horizon-52])

    def test_server_forecast_selects_from_development_period_candidates(self):
        dates, values = self.series(140)
        forecasts, _interval, models = server.model_run(dates, values, {}, {}, {})
        selected = min((row for row in models if row.get("selection_mae") is not None),
                       key=lambda row: row["selection_mae"])
        self.assertEqual(forecasts, selected["forecast"])
        self.assertIn("Persistence baseline", {row["name"] for row in models})
        self.assertIn("Admissions 4-week average", {row["name"] for row in models})
        self.assertIn("Seasonal naive (52-week)", {row["name"] for row in models})


if __name__ == "__main__":
    unittest.main()
