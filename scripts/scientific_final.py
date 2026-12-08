"""Validate measurement ledgers and export matched scientific result tables."""

import json

import numpy as np
import pandas as pd

from scripts.scientific_integrity import verify_no_sleep
from scripts.scientific_policy import QUALITY, pareto, point_measures, read
from scripts.scientific_serving import GLOBAL, OUT, PRIVATE, ROOT, RUNTIME, bench, sha, workload

SCIENCE = OUT.parent
STAT_FIELDS = (
    "rps", "p50_ms", "p95_ms", "p99_ms", "mean_selector_ms", "mean_storage_ms", "mean_model_ms",
    "mean_server_ms", "container_cpu_pct_of_one_core", "container_peak_sampled_bytes",
    "process_peak_sampled_rss_bytes", "container_throttled_s", "mean_read_tokens",
    "mean_model_tokens", "mean_linear_macs", "mean_logical_bytes",
)
FULL_NAMES = {"fixed_50": "recent_50", "fixed_2048": "recent_2048",
              "budget_30": "global_budget_30", "budget_50": "global_budget_50"}


def load(name, expected):
    path = OUT/f"{name}.json"
    if not path.exists():
        raise FileNotFoundError(f"Missing completed measurement ledger {name}.")
    doc = json.loads(path.read_text())
    data = list(doc["trials"].values())
    assert len(data) == expected and all(r["status"] == "PASS" for r in data)
    assert all(r["errors"] == 0 and r.get("timeouts", 0) == 0 and r["max_score_delta"] <= 2e-5 for r in data)
    assert all(sum(r["action_counts"].values()) == r["requests"] if isinstance(r["action_counts"],dict)
               else sum(json.loads(r["action_counts"]).values()) == r["requests"] for r in data)
    for row in data:
        if "offered" in row:
            assert row["offered"] == row["dropped"]+row["admitted"] and row["admitted"] == row["completed"]
    verify_no_sleep([r | {"utc_before_warmup": r.get("utc_before_warmup", r.get("utc_start"))} for r in data])
    return pd.DataFrame(data), doc["provenance"]


def export_csv(name, rows):
    pd.DataFrame(rows).to_csv(OUT/f"{name}.csv", index=False)


def matched_native():
    out = []
    for group, count in (("global", 12), ("m4", 9), ("m5", 9)):
        data, prov = load(f"native_matched_{group}", count)
        assert prov["workload_sha256"] == sha(PRIVATE/"benchmark_workload.json")
        assert data.requests.eq(256).all() and data.workers.eq(1).all()
        for profile, rows in data.groupby("profile", sort=False):
            items = dict(suite="Matched native CPU", environment="local_direct", workers=1, profile=profile,
                         engine=group, quality_sample=256, quality_origin="measured HTTP scores",
                         repeats=len(rows), requests=int(rows.requests.sum()),
                         cpu_seconds_per_request=float((rows.process_cpu_seconds/rows.requests).median()))
            for field in (*STAT_FIELDS, *QUALITY, "process_cpu_pct_of_one_core", "summary_rows", "indexed_lookups",
                          "max_score_delta"):
                if field in rows:
                    items[field] = rows[field].max() if field == "max_score_delta" else rows[field].median()
            out.append(items)
    return out


def sampled_quality(table, source):
    test = read(ROOT/"reports/m5_release_v1/predictions.npz")
    indices = {int(k): i for i,k in enumerate(test["evaluation_ids"])}
    j = [indices[int(r["request"]["history_key"])] for r in source]
    y, users = (test[k][j] for k in ("labels", "users"))
    q = {}
    for p, (_, plan) in bench.profiles(table, "docker").items():
        scores = [r["scores"][bench.KS.index(bench.chosen_k(plan, r["request"]["history_key"]))] for r in source]
        q[p] = point_measures(y, users, np.array(scores))
    return q


def publish_frontier(native, diversity):
    table = json.loads((RUNTIME/"calibration.json").read_text())
    path = PRIVATE/"benchmark_workload.json"
    source = workload(path, table)
    quality = sampled_quality(table, source)
    measured = native.copy()
    for suite, label in (("docker_benchmark", "Published Docker"), ("cloud_sensitivity", "Published Cloud emulation")):
        prior = json.loads((GLOBAL/suite/"summary.json").read_text())
        assert prior["workload_sha256"] == sha(path)
        comp = pd.read_csv(GLOBAL/suite/"comparison.csv")
        for r in comp.to_dict("records"):
            measured.append(r | quality[r["profile"]] | dict(suite=label, quality_sample=len(source), engine="global",
                           quality_origin="same workload, parity-gated cached scores"))
    whole = pd.read_csv(SCIENCE/"policy_comparison/unified_policies.csv").set_index("policy")
    for r in diversity.to_dict("records"):
        measured.append({k: v for k,v in r.items() if k in {*STAT_FIELDS,"workers","profile","requests"}}
                        | whole.loc[FULL_NAMES[r["profile"]], list(QUALITY)].to_dict()
                        | dict(suite="Full-test Docker replay", environment="local_direct",
                               quality_sample=6455, engine="global", quality_origin="same workload, parity-gated cached scores"))
    frame = pd.DataFrame(measured)
    frame.to_csv(SCIENCE/"frontier/measured_canonical_points.csv", index=False)
    comparisons = []
    resources = {
        "p50_ms": False, "p95_ms": False, "p99_ms": False, "rps": True, "mean_selector_ms": False,
        "mean_storage_ms": False, "cpu_seconds_per_request": False,
        "container_cpu_pct_of_one_core": False, "process_peak_sampled_rss_bytes": False,
        "container_peak_sampled_bytes": False, "mean_rpc_body_bytes": False,
    }
    for suite, group in frame.groupby(["suite","environment","workers"], sort=False):
        for k, maximize_resource in resources.items():
            available = group.loc[group[k].notna()]
            if k == "mean_rpc_body_bytes" and (available.empty or available[k].eq(0).all()):
                continue
            for q in QUALITY:
                fields = available[["suite","environment","workers","profile","engine","quality_sample","quality_origin",q,k]].copy()
                compare = available.copy()
                if maximize_resource:
                    compare[k] *= -1
                fields = fields.rename(columns={q:"quality",k:"resource"}).assign(
                    quality_metric=q, resource_metric=k, non_dominated=pareto(compare,k,q,maximize=q!="logloss"))
                comparisons.append(fields)
    pd.concat(comparisons, ignore_index=True).to_csv(SCIENCE/"frontier/measured_canonical_pareto.csv", index=False)
    from scripts.scientific_policy import benchmarks_frontier
    benchmarks_frontier().to_csv(SCIENCE/"frontier/serving_efficiency.csv", index=False)
    return frame



def algorithmic_frontiers():
    initial = pd.read_csv(SCIENCE/"frontier/offline_pareto.csv")
    payload = initial.loc[initial.resource_metric.eq("summary_rows")].copy()
    payload["resource"] *= 48
    payload["resource_metric"] = "summary_payload_bytes"
    extended = pd.concat([initial, payload], ignore_index=True)
    extended.to_csv(SCIENCE/"frontier/algorithmic_extended_pareto.csv", index=False)
    names = {
        "recent_0", "recent_50", "recent_2048", "global_budget_30", "global_budget_50",
        "global_q0.9", "m4_random50", "m4_semantic50", "m4_adaptive", "m4_prune", "m4_merge",
        "m4_hybrid", "m6_m5_extra_trees__q0.9", "m6_m5_extra_trees__q0.9_cap50",
    }
    selected = extended.loc[extended.policy.isin(names)].copy()
    assert set(selected.policy) == names
    results = [g.assign(non_dominated=pareto(g, "resource", "quality", maximize=q != "logloss"))
               for (q, _), g in selected.groupby(["quality_metric", "resource_metric"], sort=False)]
    pd.concat(results, ignore_index=True).to_csv(SCIENCE/"frontier/algorithmic_canonical_pareto.csv", index=False)

def main():
    diversity, diversity_source = load("diversity", 4)
    concurrency, concurrency_source = load("concurrency", 45)
    offered, _ = load("offered_load", 8)
    offered_limit, _ = load("offered_limit", 4)
    sustained, _ = load("sustained", 2)
    previous, _ = load("cloud_replacements", 25)
    assert diversity.requests.sum()==25820 and diversity.unique_requests.eq(6455).all()
    assert concurrency.requests.sum()==11520 and concurrency.unique_requests.eq(256).all()
    assert previous.requests.sum()==6400
    assert set(concurrency.workers)=={1,4,8,16,32}
    assert offered.offering_duration_s.eq(35).all() and sustained.offering_duration_s.eq(300).all()
    assert offered_limit.offering_duration_s.eq(25).all()
    offered = pd.concat([offered, offered_limit], ignore_index=True)
    export_csv("diversity_summary", diversity[["profile","workers","requests","unique_requests","errors","timeouts",
                                               "max_score_delta","indexed_lookups","summary_rows",*STAT_FIELDS]])
    aggregate = concurrency.groupby(["profile","workers"], as_index=False)[list(STAT_FIELDS)].median()
    aggregate.to_csv(OUT/"concurrency_summary.csv", index=False)
    load_cols = ["profile","load_factor","offered_rps","offered","admitted","completed","dropped","drop_pct",
                 "timeouts","errors","queue_p95_ms","queue_p99_ms","achieved_rps_during_offering","max_queue",
                 "offering_duration_s",*STAT_FIELDS]
    export_csv("offered_summary", offered[load_cols])
    export_csv("sustained_summary", sustained[load_cols])
    export_csv("sustained_windows", [b | {"profile": r.profile} for r in sustained.itertuples() for b in r.bins])
    storage = []
    for scale in (1,2,5,10):
        trials, p = load(f"storage_{scale}x", 12)
        assert trials.requests.eq(256).all() and trials.unique_requests.eq(256).all()
        build = p["build"]
        assert build["histories"] == 12909*scale and build["token_rows"] == 7343971*scale
        for (profile, work), rows in trials.groupby(["profile", "working_set"]):
            assert rows.synthetic_requests.eq(0).all() if work=="fixed" or scale==1 else rows.synthetic_requests.gt(0).all()
            storage.append({"profile": profile, "working_set": work, "scale": scale} | build | {
                k: rows[k].median() for k in (*STAT_FIELDS,"native_index_p50_ms","native_index_p95_ms","native_index_p99_ms",
                                             "synthetic_requests")
            })
    export_csv("storage_summary", storage)
    native = matched_native()
    export_csv("native_matched_summary", native)
    publish_frontier(native, diversity)
    algorithmic_frontiers()
    result = {
        "diversity_requests": int(diversity.requests.sum()), "concurrency_requests": int(concurrency.requests.sum()),
        "distinct_diversity_examples": 6455, "offered_requests": int(offered.offered.sum()),
        "sustained_requests": int(sustained.requests.sum()), "storage_lookups_http": 4*12*256,
        "cloud_replacement_requests": int(previous.requests.sum()), "native_matched_requests": sum(r["requests"] for r in native),
        "macos_sleep_events_intersecting_recorded_windows": 0,
        "parity_tolerance": 2e-5, "diversity_provenance": diversity_source, "concurrency_provenance": concurrency_source,
    }
    (OUT/"verified_measurements.json").write_text(json.dumps(result, indent=2)+"\n")
    print(json.dumps({k:v for k,v in result.items() if not k.endswith("provenance")}, indent=2))


if __name__ == "__main__":
    main()
