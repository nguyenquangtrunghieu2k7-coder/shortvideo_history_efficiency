"""Read and validate the public report files used by the dashboard."""

from dataclasses import dataclass
from itertools import product
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1] / "reports" / "global_release_v1"
SUITES = {
    "Docker quick": "docker_quick_verified",
    "Cloud quick": "cloud_quick_verified",
    "Full Docker": "docker_benchmark",
    "Full Cloud Sensitivity": "cloud_sensitivity",
}
ENVIRONMENTS = (
    "local_direct", "rpc_loopback", "same_zone_fast", "remote_moderate", "remote_constrained",
)
KEY = ["environment", "workers", "profile"]
TRIAL_KEY = [*KEY, "repeat"]
MEASURES = [
    "wall_s", "rps", "p50_ms", "p95_ms", "p99_ms", "mean_server_ms",
    "mean_tokens", "mean_macs", "mean_logical_bytes", "mean_rpc_calls",
    "mean_rpc_body_bytes", "mean_injected_ms", "mean_selector_ms",
    "mean_storage_ms", "mean_model_ms", "max_score_delta", "requests", "errors",
]
QUALITY = [
    "k_a", "k_b", "prob_b", "expected_validation_tokens", "test_mean_tokens",
    "mean_bytes", "mean_macs", "auc", "gauc", "logloss",
]


class ReportError(ValueError):
    """A public report is missing or cannot be interpreted."""


@dataclass
class Benchmark:
    summary: dict
    trials: pd.DataFrame
    comparison: pd.DataFrame


class Reports:
    def __init__(self, root=ROOT):
        self.root = Path(root)

    def markdown(self, name):
        try:
            return (self.root / name).read_text(encoding="utf-8")
        except (OSError, UnicodeError) as exc:
            raise ReportError(f"Could not read {name}.") from exc

    def json(self, name, required=()):
        try:
            data = json.loads(self.markdown(name))
        except json.JSONDecodeError as exc:
            raise ReportError(f"Invalid JSON in {name}.") from exc
        if not isinstance(data, dict) or set(required).difference(data):
            raise ReportError(f"Missing fields or invalid object in {name}.")
        return data

    def csv(self, name, required, *, numeric=(), unique=()):
        try:
            frame = pd.read_csv(self.root / name)
        except (OSError, ValueError) as exc:
            raise ReportError(f"Could not read CSV {name}.") from exc
        missing = set(required).union(numeric, unique).difference(frame.columns)
        if missing or frame.empty:
            raise ReportError(f"Empty report or missing columns in {name}: {', '.join(sorted(missing))}.")
        for column in numeric:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
        if numeric and not np.isfinite(frame[list(numeric)].to_numpy(dtype=float)).all():
            raise ReportError(f"Missing or invalid numbers in {name}.")
        if unique and (frame[list(unique)].isna().any().any() or frame.duplicated(list(unique)).any()):
            raise ReportError(f"Missing or duplicate keys in {name}.")
        return frame

    def quality(self):
        quality = self.csv("quality_cost.csv", ["profile"], numeric=QUALITY, unique=["profile"])
        plans = self.json("compiled_plans.json")
        fields = ["k_a", "k_b", "prob_b"]
        for profile, plan in plans.items():
            if not isinstance(plan, dict) or not set(fields).issubset(plan):
                raise ReportError(f"Invalid compiled plan for {profile}.")
            row = quality.loc[quality.profile.eq(profile), fields]
            if row.empty or not np.allclose(row.iloc[0].astype(float), [plan[k] for k in fields]):
                raise ReportError(f"Compiled plan and quality report disagree for {profile}.")
        if not quality.prob_b.between(0, 1).all():
            raise ReportError("Invalid mixture probability in quality_cost.csv.")
        return quality, plans

    def calibration(self):
        from src.integration.global_policy import KS

        table = self.json("calibration.json", ["rows", "fit_requests"])
        try:
            rows = pd.DataFrame(table["rows"])
            numbers = rows[["mean_tokens", "mean_bce", "mean_macs"]].to_numpy(dtype=float)
            valid = tuple(rows["k"]) == KS and np.isfinite(numbers).all() and (numbers >= 0).all()
            valid = valid and type(table["fit_requests"]) is int and table["fit_requests"] > 0
        except (TypeError, ValueError, KeyError) as exc:
            raise ReportError("Invalid calibration rows.") from exc
        if not valid:
            raise ReportError("Calibration rows do not match the release budget grid.")
        return table

    def summary(self, suite):
        data = self.json(f"{suite}/summary.json", ["scenarios", "requests", "errors", "max_score_delta"])
        fields = {"environment", "sample", "profiles", "workers", "repeats", "requests", "errors"}
        try:
            scenarios = data["scenarios"]
            expected = ENVIRONMENTS if suite.startswith("cloud_") else ENVIRONMENTS[:1]
            valid = tuple(s["environment"] for s in scenarios) == expected
            valid = valid and all(fields <= s.keys() for s in scenarios)
            valid = valid and int(data["requests"]) > 0 and int(data["errors"]) >= 0
            valid = valid and np.isfinite(float(data["max_score_delta"]))
        except (TypeError, ValueError, KeyError) as exc:
            raise ReportError(f"Invalid scenario metadata in {suite}.") from exc
        if not valid:
            raise ReportError(f"Invalid benchmark summary in {suite}.")
        return data

    def trials(self, suite):
        return self.csv(
            f"{suite}/trials.csv", TRIAL_KEY,
            numeric=["workers", "repeat", *MEASURES], unique=TRIAL_KEY,
        )

    def benchmark(self, suite):
        summary = self.summary(suite)
        trials = self.trials(suite)
        comparison = self.csv(f"{suite}/comparison.csv", KEY, numeric=["workers", *MEASURES], unique=KEY)
        expected = {
            (s["environment"], w, p, r)
            for s in summary["scenarios"]
            for w, p, r in product(s["workers"], s["profiles"], range(1, s["repeats"] + 1))
        }
        sizes = {s["environment"]: s["sample"] for s in summary["scenarios"]}
        if (
            set(trials[TRIAL_KEY].itertuples(index=False, name=None)) != expected
            or set(comparison[KEY].itertuples(index=False, name=None)) != {t[:3] for t in expected}
            or not trials.requests.eq(trials.environment.map(sizes)).all()
            or trials.requests.sum() != summary["requests"]
            or trials.errors.sum() != summary["errors"]
            or not np.isclose(trials.max_score_delta.max(), summary["max_score_delta"], atol=0)
        ):
            raise ReportError(f"Trial grid or totals disagree with {suite}/summary.json.")
        return Benchmark(summary, trials, comparison)

    def audit(self):
        path = "execution_integrity"
        windows = self.csv(f"{path}/trial_windows.csv", [*TRIAL_KEY, "disposition",
                           "policy_check_start_ict", "next_policy_check_or_file_end_ict"], unique=TRIAL_KEY)
        timing = ["p50_ms", "p95_ms", "p99_ms", "rps", "wall_s", "requests", "errors", "max_score_delta"]
        original = self.csv(f"{path}/original_trials.csv", TRIAL_KEY, numeric=timing, unique=TRIAL_KEY)
        replacement = self.csv(f"{path}/replacement_trials.csv", TRIAL_KEY, numeric=timing, unique=TRIAL_KEY)
        replacement_windows = self.csv(f"{path}/replacement_windows.csv",
                                       [*TRIAL_KEY, "before_warmup", "after_measurement"], unique=TRIAL_KEY)
        rerun = self.json(f"{path}/rerun_summary.json", ["requests", "max_score_delta", "observed_sleep_events"])
        replaced = windows.loc[windows.disposition.eq("replaced"), TRIAL_KEY]
        expected = set(replaced.itertuples(index=False, name=None))
        if any(set(f[TRIAL_KEY].itertuples(index=False, name=None)) != expected
               for f in (original, replacement, replacement_windows)):
            raise ReportError("Integrity audit artifacts disagree on the replacement trial keys.")
        return windows, original, replacement, replacement_windows, rerun
