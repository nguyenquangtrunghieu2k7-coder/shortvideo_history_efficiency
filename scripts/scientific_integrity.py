"""Promote verified subsequent Cloud replacements without discarding historical rows."""

import csv
from datetime import datetime
from functools import cache
import io
import json
from pathlib import Path
import subprocess

from scripts.scientific_dataset import GLOBAL, ROOT, sha
from scripts.scientific_serving import OUT, atomic, bench

AUDIT = GLOBAL/"execution_integrity"
CLOUD = GLOBAL/"cloud_sensitivity"
SOURCE_COMMIT = "302da16"
KEY = ("environment", "profile", "workers", "repeat")


def old(path):
    command = ["git", "show", f"{SOURCE_COMMIT}:{path.relative_to(ROOT).as_posix()}"]
    return subprocess.check_output(command, cwd=ROOT, text=True)


def records(path):
    return list(csv.DictReader(io.StringIO(old(path))))


def key(row):
    return tuple(str(row[k]) for k in KEY)


@cache
def sleep_events():
    output = subprocess.check_output(["pmset", "-g", "log"], text=True)
    observed = []
    for line in output.splitlines():
        if "Entering Sleep state" not in line:
            continue
        try:
            observed.append(datetime.strptime(line[:25], "%Y-%m-%d %H:%M:%S %z"))
        except ValueError:
            continue
    return observed


def verify_no_sleep(trials):
    observed = sleep_events()
    # A complete log must cover the first trial rather than merely having no entries.
    first = min(datetime.fromisoformat(t["utc_before_warmup"]) for t in trials)
    if not observed or min(observed) > first:
        raise ValueError("Power log does not cover the original trial window")
    for row in trials:
        a, b = (datetime.fromisoformat(row[k]) for k in ("utc_before_warmup", "utc_end"))
        if any(a <= at <= b for at in observed):
            raise ValueError("Measured replacement intersected macOS sleep")
    return len(trials)


def numeric(row):
    return {k: v if k in ("environment", "profile", "action_counts") else
            int(v) if k in ("workers", "repeat", "requests", "errors") else
            float(v) if v != "" else None for k, v in row.items()}


def recompute(path, rows):
    bench.write_csv(path/"trials.csv", rows)
    aggregated = bench.aggregate([numeric(r) for r in rows])
    for name, values in (("comparison.csv", aggregated), ("relative_tradeoffs.csv", bench.compare(aggregated))):
        originals = records(path/name)
        assert len(originals) == len(values)
        # Preserve equivalent representation and row order for unchanged fields.
        for o, v in zip(originals, values):
            for k in o:
                if k not in ("environment", "profile", "baseline") and o[k] and v[k] is not None and float(o[k]) == float(v[k]):
                    v[k] = o[k]
        bench.write_csv(path/name, values)


def main():
    path = OUT/"cloud_replacements.json"
    doc = json.loads(path.read_text())
    replacements = [dict(row, environment="local_direct") for row in doc["trials"].values()]
    windows = records(AUDIT/"trial_windows.csv")
    target = {key(w) for w in windows if w["disposition"] == "retained_overlap_uncertain"}
    assert len(target) == len(replacements) == 25 and {key(r) for r in replacements} == target
    source = json.loads(old(CLOUD/"summary.json"))
    assert doc["provenance"]["workload_sha256"] == source["workload_sha256"]
    assert doc["provenance"]["checkpoint_sha256"] == source["checkpoint_sha256"]
    assert doc["provenance"]["snapshot_id"] == source["snapshot_id"]
    actual = {key(v): v for v in replacements}
    assert all(r["status"] == "PASS" and r["requests"] == r["unique_requests"] == 256 and r["errors"] == 0
               and r["max_score_delta"] <= 2e-5 for r in actual.values())
    assert verify_no_sleep(replacements) == 25

    originals = records(CLOUD/"trials.csv")
    original_subset = [r for r in originals if key(r) in target]
    assert len(original_subset) == len(target)
    merged = []
    for o in original_subset:
        r = actual[key(o)]
        assert json.loads(r["action_counts"]) == json.loads(o["action_counts"])
        assert all(float(r[k]) == float(o[k]) for k in (
            "mean_tokens", "mean_macs", "mean_logical_bytes", "mean_rpc_calls", "mean_rpc_body_bytes",
        ))
        merged.append({k: r[k] if k in r else o[k] for k in o})
    index = {key(r): r for r in merged}
    all_rows = [index.get(key(r), r) for r in originals]
    assert [key(r) for r in all_rows] == [key(r) for r in originals]
    assert len(all_rows) == 315 and sum(int(r["requests"]) for r in all_rows) == 80640

    previous_rows = records(AUDIT/"original_trials.csv")
    previous_replacements = records(AUDIT/"replacement_trials.csv")
    previous_timing = records(AUDIT/"replacement_windows.csv")
    assert set(map(key, previous_rows)).isdisjoint(target)
    bench.write_csv(AUDIT/"original_trials.csv", previous_rows+original_subset)
    bench.write_csv(AUDIT/"replacement_trials.csv", previous_replacements+merged)
    bench.write_csv(AUDIT/"replacement_windows.csv", previous_timing+[
        {k: row[k] for k in previous_timing[0] if k in row}
        | {"before_warmup": row["utc_before_warmup"], "after_measurement": row["utc_end"]}
        for row in replacements
    ])
    for row in windows:
        if key(row) in target:
            row["disposition"] = "replaced"
    bench.write_csv(AUDIT/"trial_windows.csv", windows)

    recompute(CLOUD, all_rows)
    direct = [r for r in all_rows if r["environment"] == "local_direct"]
    recompute(CLOUD/"local_direct", direct)
    local = source["scenarios"][0]
    assert local["environment"] == "local_direct"
    local["max_score_delta"] = max(float(r["max_score_delta"]) for r in direct)
    atomic(CLOUD/"local_direct/summary.json", local)
    source["max_score_delta"] = max(float(r["max_score_delta"]) for r in all_rows)
    source["execution_integrity"]["retained_trials_with_uncertain_overlap"] = 0
    source["execution_integrity"]["original_trials_replaced"] = 41
    source["execution_integrity"]["subsequent_validation"] = "../execution_integrity/second_pass_summary.json"
    atomic(CLOUD/"summary.json", source)
    atomic(AUDIT/"second_pass_summary.json", {
        "status": "PASS", "trials": 25, "requests": 6400, "errors": 0, "observed_sleep_events": 0,
        "utc_first_warmup": min(r["utc_before_warmup"] for r in replacements),
        "utc_last_end": max(r["utc_end"] for r in replacements),
        "max_score_delta": max(r["max_score_delta"] for r in replacements),
        "original_snapshot_of_reports": SOURCE_COMMIT, "ledger_sha256": sha(path),
        "provenance": doc["provenance"],
    })


if __name__ == "__main__":
    main()
