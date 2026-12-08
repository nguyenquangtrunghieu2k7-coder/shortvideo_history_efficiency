"""Matched native CPU HTTP pilot for canonical optimized policy implementations."""

import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import random
import threading
import time
import tempfile
from types import SimpleNamespace

import numpy as np
import psutil

from scripts.scientific_dataset import ROOT, sha
from scripts.scientific_policy import point_measures, read
from scripts.scientific_serving import GLOBAL, OUT, PRIVATE, RUNTIME, bench, ledger, run, summarize, utc, workload
from src.integration import m3_product as m4, m5_selector as selector
from src.integration.global_policy import publish
from src.integration.global_serving import Engine as GlobalEngine
from src.integration.m5_selector_experiment import Engine as M5Engine

M4 = ROOT/"reports/m4_research_v3"
M5 = ROOT/"reports/m5_release_v1"
M6 = ROOT/"reports/m6_selector_v1"
PROFILES = {
    "global": ("fixed_50", "fixed_2048", "budget_30", "budget_50"),
    "m4": ("random50", "semantic50", "adaptive"),
    "m5": ("m5_q0.9", "m6_winner_cap50", "m5_zero_shortcut"),
}


@contextmanager
def http(engine, token):
    server = m4.make_server(engine, token, 0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server.server_port
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def request_spec(engine, group, profile, rows, score_bundle, table, policy_path, revision):
    historical = [int(r["request"]["history_key"]) for r in rows]
    raw = dict(zip(map(int, score_bundle["test"]["evaluation_ids"]), range(len(score_bundle["test"]["labels"]))))
    j = np.array([raw[i] for i in historical])
    validation = None
    expected_action = None
    if group == "global":
        doc, validation = bench.profiles(table, "docker")[profile]
        publish(policy_path, table, dict(doc, revision=revision))
        payloads = [row["request"] for row in rows]
        predictions = [row["scores"][bench.KS.index(bench.chosen_k(validation, row["request"]["history_key"]))]
                       for row in rows]
    elif group == "m4":
        payloads = [row["request"] | {"policy": profile} for row in rows]
        predictions = score_bundle["m4"][profile][j]
    else:
        if profile == "m5_zero_shortcut":
            preference = selector.preference(quality_weight=0.)
            predictions = score_bundle["test"]["action_predictions"][j, selector.ACTION_NAMES.index("recent_0")]
            expected_action = ["recent_0"]*len(j)
        elif profile == "m6_winner_cap50":
            preference = selector.preference(.9, max_read_tokens=50)
            names = np.array([name for (kind,k), name in zip(selector.ACTIONS, selector.ACTION_NAMES)
                              if k in selector.ORIGINAL_BUDGETS])
            expected_action = names[score_bundle["m6"]["m5_extra_trees__q0.9_cap50"][j]]
            cols = [selector.ACTION_NAMES.index(act) for act in expected_action]
            predictions = score_bundle["test"]["action_predictions"][j, cols]
        else:
            preference = score_bundle["frozen_m5"]["q0.9"]
            predictions = score_bundle["test"]["q0.9"][j]
        payloads = [row["request"] | {"preferences": preference} for row in rows]
    y, users = (score_bundle["test"][k][j] for k in ("labels", "users"))
    return payloads, predictions, y, users, validation, expected_action


def check_retrieval(out, row, group, profile, action):
    s = out["storage"]
    n = row["history_length"]
    assert s["token_rows"] == out["read_tokens"] == out["model_tokens"]
    assert 0 <= s["token_rows"] <= n and s["logical_payload_bytes"] == 16*s["token_rows"]+48*s["summary_rows"]
    assert s["sqlite_lookups"] == 1 + int(s["token_rows"] > 0)
    expected_summaries = 0 if profile in ("random50", "m5_zero_shortcut") else (n+31)//32
    assert s["summary_rows"] == expected_summaries
    if group == "m4":
        assert out["history_length"] == n and out["budget"] == s["token_rows"]
        if profile in ("semantic50", "random50"):
            assert out["budget"] == min(50, n)
    else:
        if action is not None:
            assert out["action"] == action
        if profile == "m6_winner_cap50":
            assert s["token_rows"] <= 50


def measure(engine, token, port, group, rows, profile, revision, specs):
    payloads, predictions, y, users, plan, expected_action = specs
    process = psutil.Process()

    def send(client, i):
        began = time.perf_counter()
        code, response, latency = client.send(payloads[i])
        if code != 200:
            raise RuntimeError(f"HTTP request failed with status {code}")
        delta = abs(response["score"]-predictions[i])
        if not np.isfinite(delta) or delta > 2e-5:
            raise RuntimeError(f"{group}/{profile} score parity failed")
        if group == "global":
            bench.check(response, rows[i], plan, revision)
        else:
            action = None if expected_action is None else expected_action[i]
            check_retrieval(response, rows[i], group, profile, action)
        if "action" not in response:
            response["action"] = f"{profile}:{response['budget']}"
        return dict(response=response, latency=latency, delta=float(delta), started=began,
                    ended=time.perf_counter(), queue_ms=0.)

    with bench.Client(port, token) as client:
        for i in range(8):
            send(client, i)
    stop = threading.Event()
    rss = [process.memory_info().rss]

    def sample():
        while not stop.wait(.1):
            rss.append(process.memory_info().rss)

    thread = threading.Thread(target=sample, daemon=True)
    thread.start()
    start, clock, cpu = time.time(), time.perf_counter(), time.process_time()
    try:
        with bench.Client(port, token) as client:
            result = [send(client, i) for i in range(len(rows))]
    finally:
        end, elapsed, cpu = time.time(), time.perf_counter()-clock, time.process_time()-cpu
        stop.set()
        thread.join()
    if abs(end-start-elapsed) > .25:
        raise RuntimeError("Wall and monotonic clocks diverged")
    rss.append(process.memory_info().rss)
    measured = summarize(result, elapsed)
    quality = point_measures(y, users, np.array([r["response"]["score"] for r in result]))
    return measured | quality | {"utc_start": utc(start), "utc_end": utc(end), "status": "PASS",
                                 "process_cpu_seconds": cpu, "process_cpu_pct_of_one_core": 100*cpu/elapsed,
                                 "process_peak_sampled_rss_bytes": max(rss),
                                 "unique_requests": len(rows), "positive_labels": int(y.sum()),
                                 "rpc_applicable": False, "policy_revision": revision if group == "global" else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=tuple(PROFILES))
    a = parser.parse_args()
    os.environ["SHORTVIDEO_DEVICE"] = "cpu"
    # Use the production vocabulary and never rewrite it.
    import torch
    torch.set_num_threads(2)
    token = os.environ["M23_API_TOKEN"]
    table = json.loads((RUNTIME/"calibration.json").read_text())
    fixture = PRIVATE/"benchmark_workload.json"
    rows = workload(fixture, table)
    assert len(rows) == 256 and table["checkpoint_sha256"] == sha(RUNTIME/"ranker.pt")
    cached = {"test": read(M5/"predictions.npz")}
    assert sha(M5/"predictions.npz") == json.loads((ROOT/"reports/m6_cache_v1/contract.json").read_text())["test_predictions_sha256"]
    if a.group == "m4":
        cached["m4"] = read(M4/"int8.npz")
        assert np.array_equal(cached["m4"]["evaluation_ids"], cached["test"]["evaluation_ids"])
    elif a.group == "m5":
        cached["m6"] = read(M6/"selected_actions.npz")
        assert np.array_equal(cached["m6"]["evaluation_ids"], cached["test"]["evaluation_ids"])
        assert json.loads((M6/"frozen_selection.json").read_text())["winner"] == "m5_extra_trees"
        cached["frozen_m5"] = {x["name"]: x["preferences"] for x in json.loads((M5/"frozen_plan.json").read_text())["profiles"]}

    with tempfile.TemporaryDirectory(prefix="global-matched-") as tmp:
        policy = Path(tmp)/"business.json"
        args = SimpleNamespace(checkpoint=RUNTIME/"ranker.pt", root=RUNTIME/"snapshots",
                               bundle=M4/"int8.joblib", selector=M5/"selector.joblib")
        if a.group == "global":
            publish(policy, table, dict(revision=1, preferences={"quality_weight": .9}, average_tokens=None))
            engine = GlobalEngine(args.checkpoint, args.root, table, policy)
        else:
            engine = (m4.Engine if a.group == "m4" else M5Engine)(args)
            if a.group == "m5":
                assert engine.fast_enabled and engine.fast_path_enabled
        with http(engine, token) as port:
            config = []
            for rep in (1, 2, 3):
                profiles = list(PROFILES[a.group])
                random.Random(41+rep).shuffle(profiles)
                config += [(f"{p}-{rep}", dict(profile=p, repeat=rep, workers=1)) for p in profiles]
            revision = 1

            def experiment(params):
                nonlocal revision
                revision += 1
                profile = params["profile"]
                specs = request_spec(engine, a.group, profile, rows, cached, table, policy, revision)
                return measure(engine, token, port, a.group, rows, profile, revision, specs)

            ledger(OUT/f"native_matched_{a.group}.json",
                   {"workload_sha256": sha(fixture), "workload_examples": len(rows), "device": str(engine.device),
                    "torch": str(torch.__version__), "torch_threads": 2,
                    "checkpoint_sha256": table["checkpoint_sha256"], "snapshot_id": table["snapshot_id"],
                    "hardware": run(["sysctl", "-n", "hw.model"]), "os": os.uname().release, "engine": a.group,
                    "scope": "matched native single-client loopback; process CPU and sampled RSS",
                    "parity_tolerance": 2e-5}, config, experiment)


if __name__ == "__main__":
    main()
