"""Matched Global HTTP benchmark. Standard-library client; no training.

Run on the host against the container started by run_benchmarks.
Only the operator changes policy. Private workload never enters results.
"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import http.client
import json
import math
import os
from pathlib import Path
import random
import socket
import statistics
import stat
import tempfile
import time

KS = (0, 1, 5, 10, 20, 50, 100, 2048)
HEAD_MACS = 21696
TOKEN_MACS = 6288


def digest(path):
    with path.open("rb") as f:
        h = hashlib.sha256()
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def quantile(values, q):
    v = sorted(values)
    i = (len(v) - 1) * q
    lo = int(i)
    return v[lo] + (v[min(lo + 1, len(v) - 1)] - v[lo]) * (i - lo)


def chosen_k(plan, key):
    if plan["k_a"] == plan["k_b"]:
        return plan["k_a"]
    h = int.from_bytes(hashlib.sha256(("global-v1:" + key).encode()).digest()[:8], "big")
    return plan["k_b"] if h < int(plan["prob_b"] * 2**64) else plan["k_a"]


def fixed_plan(table, k):
    # Force exact K through public operator constraints, not a client override.
    # For K=5,10, etc BCE may prefer a smaller action; use a benchmark-only
    # fixed engine mode instead for general fixed grids. The release comparisons
    # use fixed 0,50,2048, for which the calibrated pure-quality cap selects K.
    from src.integration.global_policy import compile_policy
    doc = dict(revision=1, preferences=dict(quality_weight=1., max_read_tokens=k), average_tokens=None)
    plan = compile_policy(table, doc)
    if plan["k_a"] != k or plan["k_b"] != k:
        raise ValueError("Calibration does not select exact fixed baseline " + str(k))
    return doc, plan


def profiles(table, suite):
    from src.integration.global_policy import compile_policy
    configs = {
        "q0": ({"quality_weight": 0.}, None),
        "q0.25": ({"quality_weight": .25}, None),
        "q0.75": ({"quality_weight": .75}, None),
        "q0.5": ({"quality_weight": .5}, None),
        "q0.9": ({"quality_weight": .9}, None),
        "q0.95": ({"quality_weight": .95}, None),
        "q0.99": ({"quality_weight": .99}, None),
        "q1": ({"quality_weight": 1.}, None),
        "budget_5": ({"quality_weight": 1.}, 5),
        "budget_10": ({"quality_weight": 1.}, 10),
        "budget_20": ({"quality_weight": 1.}, 20),
        "budget_30": ({"quality_weight": 1.}, 30),
        "budget_50": ({"quality_weight": 1.}, 50),
        "budget_100": ({"quality_weight": 1.}, 100),
        "cap50": ({"quality_weight": .99, "max_read_tokens": 50, "max_logical_bytes": 800,
                   "max_linear_macs": HEAD_MACS + 50 * TOKEN_MACS}, None),
    }
    if suite == "cloud":
        configs = {k: configs[k] for k in ("q0.9", "budget_30", "budget_50", "cap50")}
    out = {}
    for name, (pref, budget) in configs.items():
        doc = dict(revision=1, preferences=pref, average_tokens=budget)
        out[name] = (doc, compile_policy(table, doc))
    for k in (0, 50, 2048):
        out["fixed_" + str(k)] = fixed_plan(table, k)
    return out


class Client:
    def __init__(self, port, token):
        self.conn = http.client.HTTPConnection("127.0.0.1", port, timeout=120)
        self.token = token

    def __enter__(self):
        self.conn.connect()
        self.conn.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        return self

    def __exit__(self, *args):
        self.conn.close()

    def send(self, body=None, auth=None):
        headers = {"Authorization": "Bearer " + (self.token if auth is None else auth)}
        start = time.perf_counter()
        if body is None:
            self.conn.request("GET", "/ready", headers=headers)
        else:
            headers["Content-Type"] = "application/json"
            self.conn.request("POST", "/recommend", json.dumps(body, separators=(",", ":")), headers)
        response = self.conn.getresponse()
        data = json.loads(response.read())
        return response.status, data, (time.perf_counter() - start) * 1000


def ready(port, token, snapshot, timeout=180):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            with Client(port, token) as c:
                code, data, _ = c.send()
                if code == 200:
                    if data["snapshot_id"] != snapshot:
                        raise ValueError("Wrong service snapshot")
                    return
        except (OSError, http.client.HTTPException):
            pass
        time.sleep(.25)
    raise RuntimeError("Service readiness timeout")


def check(out, row, plan, revision, remote=False, reload_error=False):
    key = row["request"]["history_key"]
    k = chosen_k(plan, key)
    n = row["history_length"]
    eff = min(n, k)
    expected = row["scores"][KS.index(k)]
    st = out["storage"]
    macs = HEAD_MACS + TOKEN_MACS * max(eff, 1)
    mismatches = []
    def equal(name, actual, expected_value):
        if actual != expected_value:
            mismatches.append(f"{name}: actual={actual!r}, expected={expected_value!r}")

    for name, value in {
        "policy_revision": revision, "policy_reload_error": reload_error,
        "budget": k, "action": "recent_" + str(k), "history_length": n,
        "read_tokens": eff, "model_tokens": eff, "linear_macs": macs,
    }.items():
        equal(name, out.get(name), value)
    for name, value in {"sqlite_lookups": 1, "summary_rows": 0,
                        "token_rows": eff, "logical_payload_bytes": 16 * eff}.items():
        equal("storage." + name, st.get(name), value)
    equal("storage.rpc_calls", st.get("rpc_calls", 0), int(remote))
    delta = abs(out["score"] - expected)
    if not math.isfinite(out["score"]) or delta > 2e-5:
        mismatches.append(f"score_parity: absolute_delta={delta:.9g}, tolerance=2e-5")
    pref = plan["preferences"]
    for name, value, limit in (
        ("max_read_tokens", eff, pref["max_read_tokens"]),
        ("max_logical_bytes", 16 * eff, pref["max_logical_bytes"]),
        ("max_linear_macs", macs, pref["max_linear_macs"]),
    ):
        if limit is not None and value > limit:
            mismatches.append(f"{name}: actual={value}, limit={limit}")
    if remote:
        if st.get("rpc_body_bytes", 0) <= 0:
            mismatches.append("storage.rpc_body_bytes must be positive")
        if st.get("injected_delay_us", -1) < 0:
            mismatches.append("storage.injected_delay_us must be nonnegative")
    if mismatches:
        # Keep user IDs, scores and credentials out of error logs.
        raise RuntimeError("Global invariant failed: " + "; ".join(mismatches))
    return abs(out["score"] - expected)


def run_trial(rows, plan, revision, port, token, workers, remote):
    def task(chunk):
        values = []
        with Client(port, token) as c:
            for row in chunk:
                status, out, latency = c.send(row["request"])
                if status != 200:
                    raise RuntimeError("Recommendation HTTP " + str(status))
                delta = check(out, row, plan, revision, remote)
                values.append((out, latency, delta))
        return values
    # Warm the active policy outside the timed region.
    task(rows[:min(8, len(rows))])
    start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = [r for part in pool.map(task, [rows[i::workers] for i in range(workers)]) for r in part]
    wall = time.perf_counter() - start
    lat = [v[1] for v in results]
    outs = [v[0] for v in results]
    mean = statistics.mean
    actions = Counter(v["budget"] for v in outs)
    return dict(requests=len(outs), errors=0, wall_s=wall, rps=len(outs)/wall,
                p50_ms=quantile(lat,.5), p95_ms=quantile(lat,.95), p99_ms=quantile(lat,.99),
                mean_ms=mean(lat), mean_server_ms=mean(v["server_ms"] for v in outs),
                mean_tokens=mean(v["read_tokens"] for v in outs),
                mean_macs=mean(v["linear_macs"] for v in outs),
                mean_logical_bytes=mean(v["storage"]["logical_payload_bytes"] for v in outs),
                mean_rpc_calls=mean(v["storage"].get("rpc_calls",0) for v in outs),
                mean_rpc_body_bytes=mean(v["storage"].get("rpc_body_bytes",0) for v in outs),
                mean_injected_ms=mean(v["storage"].get("injected_delay_us",0) for v in outs)/1000,
                mean_selector_ms=mean(v["timing"]["selector_ms"] for v in outs),
                mean_storage_ms=mean(v["timing"]["storage_ms"] for v in outs),
                mean_model_ms=mean(v["timing"]["model_ms"] for v in outs),
                max_score_delta=max(v[2] for v in results),
                action_counts=json.dumps(actions, sort_keys=True))


def replace_policy_bytes(path, data):
    """Atomic test-only invalid/recovery update; retain the readable mode."""
    mode = stat.S_IMODE(path.stat().st_mode) & 0o666
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".gate-")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fchmod(f.fileno(), mode)
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def gate(rows, table, policy_file, port, token, remote, publish, wait_for_policy):
    from src.integration.global_policy import compile_policy
    row = rows[0]
    revision = json.loads(policy_file.read_text())["revision"]
    def activate(pref, budget=None):
        nonlocal revision
        revision += 1
        doc = dict(revision=revision, preferences=pref, average_tokens=budget)
        publish(policy_file, table, doc)
        wait_for_policy()
        return compile_policy(table, doc)
    zero = activate({"quality_weight":0.})
    with Client(port,token) as c:
        status,out,_ = c.send(row["request"])
        if status != 200:
            raise RuntimeError("Zero gate HTTP " + str(status))
        check(out,row,zero,revision,remote)
        cap = activate({"quality_weight":1., "max_read_tokens":50, "max_logical_bytes":800,
                        "max_linear_macs":HEAD_MACS+50*TOKEN_MACS})
        status,out,_ = c.send(row["request"])
        if status != 200:
            raise RuntimeError("Cap gate HTTP " + str(status))
        check(out,row,cap,revision,remote)
        # Atomic replacement; invalid revision remains last-known-good.
        replace_policy_bytes(policy_file, b"{")
        wait_for_policy()
        status,out,_ = c.send(row["request"])
        if status != 200:
            raise RuntimeError("Fallback gate HTTP " + str(status))
        check(out,row,cap,revision,remote,reload_error=True)
    # Repair the intentionally malformed test policy before using publish.
    # The policy directory is isolated from the original runtime.
    replace_policy_bytes(policy_file, json.dumps(dict(revision=revision+1, preferences={"quality_weight":.9}, average_tokens=None)).encode())
    wait_for_policy()
    revision += 1
    with Client(port,token) as c:
        status,out,_ = c.send(row["request"])
        if status != 200:
            raise RuntimeError("Recovery gate HTTP " + str(status))
        check(out,row,compile_policy(table,json.loads(policy_file.read_text())),revision,remote)
    for body,auth,expected in [(row["request"],"invalid",401),
        (dict(row["request"],preferences={"quality_weight":0.}),None,400),
        (dict(row["request"],policy="fixed_2048"),None,400),
        (dict(row["request"],history_key="missing-global-benchmark-key"),None,404)]:
        with Client(port,token) as c:
            if c.send(body,auth)[0] != expected:
                raise RuntimeError("HTTP contract gate failed: " + str(expected))
    return revision


def write_csv(path, rows):
    if not rows:
        raise ValueError("Empty report")
    with path.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def aggregate(rows):
    keys=("environment","workers","profile")
    groups={}
    for row in rows:
        groups.setdefault(tuple(row[k] for k in keys),[]).append(row)
    columns=[k for k in rows[0] if k not in (*keys,"repeat","action_counts","requests","errors","rtt_ms","mbps")]
    return [dict(zip(keys,key), **{k:statistics.median(v[k] for v in group) for k in columns},
                 requests=sum(v["requests"] for v in group),errors=sum(v["errors"] for v in group))
            for key,group in sorted(groups.items())]


def compare(agg):
    index={(v["environment"],v["workers"],v["profile"]):v for v in agg}
    rows=[]
    for v in agg:
        if v["profile"].startswith("fixed_"):
            continue
        for base in ("fixed_50","fixed_2048"):
            b=index[(v["environment"],v["workers"],base)]
            ratio=lambda k: v[k]/b[k] if b[k] else None
            rows.append(dict(environment=v["environment"],workers=v["workers"],profile=v["profile"],baseline=base,
                             p95_ratio=ratio("p95_ms"),throughput_ratio=ratio("rps"),token_ratio=ratio("mean_tokens"),
                             mac_ratio=ratio("mean_macs"),logical_byte_ratio=ratio("mean_logical_bytes"),
                             rpc_body_byte_ratio=ratio("mean_rpc_body_bytes")))
    return rows


def benchmark(runtime, workload, policy_file, output, port, token, workers, repeats, environment, suite,
              rtt_ms=0., mbps=None, *, wait_for_policy):
    from src.integration.global_policy import publish
    table=json.loads((runtime/"calibration.json").read_text())
    data=json.loads(workload.read_text())
    if (data["schema"]!=1 or data["snapshot_id"]!=table["snapshot_id"]
            or data["checkpoint_sha256"]!=table["checkpoint_sha256"]
            or data["calibration_sha256"]!=digest(runtime/"calibration.json") or tuple(data["budgets"])!=KS):
        raise ValueError("Workload/runtime provenance mismatch")
    rows=data["rows"]
    if not rows or len({r["request"]["history_key"] for r in rows})!=len(rows):
        raise ValueError("Empty or duplicate workload")
    if min(workers)<1 or max(workers)>len(rows) or repeats<1:
        raise ValueError("Invalid workload concurrency")
    if policy_file.resolve()==(runtime/"policy"/"business.json").resolve():
        raise ValueError("Refusing to modify original business policy")
    output.mkdir(parents=True,exist_ok=False)
    remote=environment!="local_direct"
    ready(port,token,table["snapshot_id"])
    revision=gate(rows,table,policy_file,port,token,remote,publish,wait_for_policy)
    plans=profiles(table,suite)
    trials=[]
    for w in workers:
        for rep in range(repeats):
            order=list(plans)
            random.Random(42+rep).shuffle(order)
            for name in order:
                doc,plan=plans[name]
                revision+=1
                publish(policy_file,table,dict(doc,revision=revision))
                wait_for_policy()
                row=run_trial(rows,plan,revision,port,token,w,remote)
                row.update(environment=environment,workers=w,repeat=rep+1,profile=name,rtt_ms=rtt_ms,mbps=mbps)
                trials.append(row)
                write_csv(output/"trials.csv",trials)
                print(environment,w,rep+1,name,"p95_ms",round(row["p95_ms"],3),flush=True)
    agg=aggregate(trials)
    write_csv(output/"comparison.csv",agg)
    write_csv(output/"relative_tradeoffs.csv",compare(agg))
    summary=dict(status="PASS",environment=environment,suite=suite,snapshot_id=table["snapshot_id"],
                 checkpoint_sha256=table["checkpoint_sha256"],workload_sha256=digest(workload),
                 sample=len(rows),workers=workers,repeats=repeats,profiles=list(plans),requests=sum(x["requests"] for x in trials),
                 errors=0,max_score_delta=max(x["max_score_delta"] for x in trials),
                 gates=["cached_score_parity","deterministic_k","single_lookup","zero_summary","hard_caps",
                        "policy_reload","invalid_policy_fallback","recovery","authorization","override_rejection","missing_history"],
                 rtt_ms=rtt_ms,mbps=mbps,
                 scope="Closed-loop HTTP; median of trial metrics; no measured cloud billing or production SLA.")
    (output/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    return summary
