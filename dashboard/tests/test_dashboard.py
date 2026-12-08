from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from dashboard.app import PAGES
from dashboard.data_loader import KEY, ROOT, SUITES, ReportError, Reports
from dashboard.metrics import (
    benchmark_totals, calibration_resources, completeness, equivalent_policies, pareto_mask,
    quality_difference, relative_improvement, relative_performance, timing_caveat,
)
from src.integration.global_policy import compile_policy, select


class ReportTests(unittest.TestCase):
    def setUp(self):
        self.reports = Reports()

    def test_report_validation(self):
        quality, plans = self.reports.quality()
        self.assertIn("q0.9", plans)
        self.assertTrue(any({"q0.9", "cap50", "fixed_50"} <= set(g) for g in equivalent_policies(quality, plans)))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaisesRegex(ReportError, "Could not read"):
                Reports(root).quality()
            (root / "quality_cost.csv").write_text("profile,auc\nq0.9,0.7\n")
            with self.assertRaisesRegex(ReportError, "missing columns"):
                Reports(root).quality()
            (root / "sample.csv").write_text("key,value\na,not-a-number\n")
            with self.assertRaisesRegex(ReportError, "invalid numbers"):
                Reports(root).csv("sample.csv", [], numeric=["value"], unique=["key"])

    def test_benchmark_totals_and_corrected_caveat(self):
        totals = benchmark_totals([self.reports.summary(s) for s in SUITES.values()])
        self.assertEqual(totals["requests"], 122960)
        self.assertEqual(totals["errors"], 0)
        self.assertEqual(totals["environments"], 5)
        self.assertAlmostEqual(totals["max_score_delta"], 1.1920928955078125e-7)
        cloud = self.reports.benchmark("cloud_sensitivity")
        docker = self.reports.benchmark("docker_benchmark")
        for run, expected in ((cloud, 315), (docker, 162)):
            grid = completeness(run.summary, run.trials)
            self.assertEqual(grid["Expected trials"].sum(), expected)
            self.assertEqual(grid["Actual trials"].sum(), expected)
            self.assertEqual(grid[["Missing", "Unexpected", "Duplicates", "Wrong request count"]].sum().sum(), 0)
        windows, original, replacement, replacement_times, rerun = self.reports.audit()
        self.assertEqual(len(original), 41)
        self.assertEqual(len(replacement_times), 41)
        self.assertEqual(rerun["requests"], 4096)
        self.assertIsNone(timing_caveat(cloud.comparison, windows))
        historical = windows.copy()
        row = historical.index[historical.environment.eq("local_direct")][0]
        historical.loc[row, "disposition"] = "retained_overlap_uncertain"
        self.assertIn("1 retained local_direct", timing_caveat(cloud.comparison, historical))
        self.assertIsNone(timing_caveat(cloud.comparison.query("environment == 'remote_constrained'"), windows))
        self.assertIsNone(timing_caveat(replacement, windows))
        for row in replacement.itertuples():
            matched = cloud.trials.query(
                "environment == @row.environment and workers == @row.workers and "
                "profile == @row.profile and repeat == @row.repeat"
            )
            self.assertEqual(len(matched), 1)
            self.assertAlmostEqual(row.p99_ms, matched.iloc[0].p99_ms)

    def test_compiler_uses_committed_calibration(self):
        calibration = self.reports.calibration()
        _, plans = self.reports.quality()
        recorded = plans["budget_30"]
        policy = {k: recorded[k] for k in ("revision", "preferences", "average_tokens")}
        compiled = compile_policy(calibration, policy)
        self.assertEqual((compiled["k_a"], compiled["k_b"]), (0, 50))
        self.assertAlmostEqual(compiled["prob_b"], recorded["prob_b"])
        self.assertAlmostEqual(compiled["expected_bce"], recorded["expected_bce"])
        self.assertAlmostEqual(calibration_resources(calibration, compiled)["Tokens"], 30)
        assigned = select(compiled, "synthetic:test")
        self.assertIn(assigned, (0, 50))
        self.assertEqual(assigned, select(compiled, "synthetic:test"))
        policy["preferences"] = {**policy["preferences"], "max_read_tokens": 0}
        self.assertEqual(compile_policy(calibration, policy)["expected_tokens"], 0)
        policy["preferences"]["max_linear_macs"] = 0
        with self.assertRaisesRegex(ValueError, "No feasible"):
            compile_policy(calibration, policy)


class MetricTests(unittest.TestCase):
    def test_pareto_maximize_minimize_and_ties(self):
        frame = pd.DataFrame({"cost": [1, 2, 2, 2, 3, 4], "quality": [1, 3, 2, 3, 1, 0]})
        self.assertEqual(pareto_mask(frame, "cost", "quality", higher_is_better=True).tolist(),
                         [True, True, False, True, False, False])
        self.assertEqual(pareto_mask(frame, "cost", "quality", higher_is_better=False).tolist(),
                         [True, False, False, False, False, True])

    def test_relative_baseline_and_quality_direction(self):
        self.assertEqual(relative_improvement(30, 50), 40)
        self.assertEqual(relative_improvement(120, 100, higher_is_better=True), 20)
        self.assertEqual(relative_improvement(75, 50), -50)
        self.assertTrue(np.isnan(relative_improvement(0, 0)))
        self.assertAlmostEqual(quality_difference(.706, .707), -.001)
        run = Reports().benchmark("cloud_sensitivity")
        actual = relative_performance(run.comparison, run.comparison, "fixed_50", "p95_ms")
        ratios = pd.read_csv(ROOT / "cloud_sensitivity" / "relative_tradeoffs.csv")
        compared = actual.merge(ratios.query("baseline == 'fixed_50'"), on=KEY)
        self.assertTrue(np.allclose(compared.improvement, 100 * (1 - compared.p95_ratio)))


class AppTests(unittest.TestCase):
    def app(self):
        return AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=25)

    def assert_clean(self, app):
        self.assertFalse(app.exception, str(app.exception))
        self.assertFalse(app.error, str(app.error))

    def test_all_pages_and_filters(self):
        app = self.app().run()
        for page in PAGES:
            with self.subTest(page=page):
                app.sidebar.radio(key="page").set_value(page).run()
                self.assert_clean(app)
                self.assertTrue(app.title)
                if page == "Quality–Cost Trade-off":
                    app.sidebar.selectbox[0].set_value("logloss").run()
                    self.assert_clean(app)
                    self.assertIn("Log loss", app.subheader[0].value)
                    next(r for r in app.radio if r.label=="Comparison scope").set_value("Measured system").run()
                    self.assert_clean(app)
                    self.assertTrue(any(x.label=="Matched workers" for x in app.selectbox))
                if page == "Dataset & Scalability":
                    self.assertTrue(any(m.value=="11,756,073" for m in app.metric))
                    next(x for x in app.selectbox if x.label=="Storage working set").set_value("spanning").run()
                    self.assert_clean(app)
                if page == "Cloud Sensitivity":
                    self.assertFalse(app.warning)
                    next(x for x in app.sidebar.multiselect if x.label == "Environments").set_value(
                        ["remote_constrained"]
                    ).run()
                    self.assert_clean(app)
                    self.assertFalse(app.warning)
                if page == "Interactive Policy Explorer":
                    next(x for x in app.sidebar.number_input if x.label == "Maximum read tokens").set_value(0).run()
                    self.assert_clean(app)
                    self.assertEqual(app.metric[0].value, "0.00")


if __name__ == "__main__":
    unittest.main()
