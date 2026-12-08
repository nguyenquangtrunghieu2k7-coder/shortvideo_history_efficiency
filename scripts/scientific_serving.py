"""Targeted, resumable measurements against the unchanged Global Docker service."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime, timezone
from importlib import import_module
import json
import math
import os
from pathlib import Path
import platform
from queue import Empty, Full, Queue
import random
import socket
import statistics
import subprocess
import tempfile
import threading
import time
from uuid import uuid4

from src.integration.global_policy import publish
from scripts.scientific_dataset import GLOBAL, ROOT, sha

runner = import_module("deploy.global.run_benchmarks")
bench = runner._bench
OUT = GLOBAL / "scientific_evaluation/scalability"
PRIVATE = GLOBAL / "private"
RUNTIME = GLOBAL / "runtime"
ARM_IMAGE = "globalbench17605-recommender"  # Original published Docker suite.
AUDIT_IMAGE = "globalbench17524-recommender"  # Same runnable Linux manifest as original cloud local_direct.
POLICIES = ("fixed_50", "fixed_2048", "budget_30", "budget_50")

SAMPLER = """
import json, time
from pathlib import Path

target = next(p for p in Path("/proc").iterdir() if p.name.isdigit()
              and (p/"cmdline").exists() and (p/"cmdline").read_bytes().startswith(
                  b"python\\x00-m\\x00src.integration.global_serving\\x00"))
root = Path("/sys/fs/cgroup")
while True:
    cpu = dict(line.split() for line in (root/"cpu.stat").read_text().splitlines())
    status = dict(line.split(":", 1) for line in (target/"status").read_text().splitlines() if ":" in line)
    print(json.dumps(dict(epoch=time.time(), cpu_us=int(cpu["usage_usec"]),
              throttled_us=int(cpu.get("throttled_usec", 0)),
              memory=int((root/"memory.current").read_text()),
              rss=int(status["VmRSS"].split()[0])*1024,
              hwm=int(status["VmHWM"].split()[0])*1024)), flush=True)
    time.sleep(.25)
"""


def run(args, env=None):
    return subprocess.check_output(args, cwd=ROOT, env=env, text=True).strip()


def utc(epoch=None):
    return datetime.fromtimestamp(epoch if epoch is not None else time.time(), timezone.utc).isoformat()


def atomic(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as file:
        json.dump(payload, file, indent=2, allow_nan=False)
        file.write("\n")
        file.flush()
        os.fsync(file.fileno())
    Path(file.name).replace(path)


def workload(path, table):
    data = json.loads(path.read_text())
    if (data["schema"] != 1 or data["checkpoint_sha256"] != table["checkpoint_sha256"]
            or data["snapshot_id"] != table["snapshot_id"] or tuple(data["budgets"]) != bench.KS):
        raise ValueError("Frozen workload and runtime identity differ")
    rows = data["rows"]
    if not rows or len({r["request"]["history_key"] for r in rows}) != len(rows):
        raise ValueError("Missing or duplicate frozen examples")
    return rows


class Service:
    def __init__(self, port, token, policy, cid, table, suite, samples):
        self.port, self.token, self.policy, self.cid = port, token, policy, cid
        self.table, self.plans, self.samples = table, bench.profiles(table, suite), samples
        self.revision = 1

    def sync(self):
        run(["docker", "exec", self.cid, "python", "-c", runner.WAIT_FOR_POLICY, sha(self.policy)])

    def gates(self, rows):
        bench.ready(self.port, self.token, self.table["snapshot_id"])
        self.revision = bench.gate(rows, self.table, self.policy, self.port, self.token, False, publish, self.sync)

    def activate(self, profile, revision=None):
        doc, plan = self.plans[profile]
        self.revision = self.revision + 1 if revision is None else revision
        publish(self.policy, self.table, dict(doc, revision=self.revision))
        self.sync()
        return plan

    def resources(self, start, end):
        samples = sorted(self.samples.copy(), key=lambda s: s["epoch"])
        during = [s for s in samples if start <= s["epoch"] <= end]
        before = [s for s in samples if s["epoch"] <= start]
        after = [s for s in samples if s["epoch"] >= end]
        points = ([before[-1]] if before else []) + during + ([after[0]] if after else [])
        if len(points) < 2:
            raise RuntimeError("Container resource telemetry missing")
        a, b = points[0], points[-1]
        span = b["epoch"] - a["epoch"]
        return {
            "container_cpu_pct_of_one_core": 100*(b["cpu_us"]-a["cpu_us"])/1e6/span,
            "container_throttled_s": (b["throttled_us"]-a["throttled_us"])/1e6,
            "container_peak_sampled_bytes": max(s["memory"] for s in points),
            "process_peak_sampled_rss_bytes": max(s["rss"] for s in points),
            "process_lifetime_rss_hwm_bytes": max(s["hwm"] for s in points),
            "telemetry_samples": len(during), "telemetry_span_s": span,
        }


@contextmanager
def service(runtime, image, suite="docker", snapshot=None):
    table = json.loads((runtime/"calibration.json").read_text())
    token = os.environ["M23_API_TOKEN"]
    if snapshot is not None:
        table["snapshot_id"] = snapshot.name
    env = dict(os.environ, GLOBAL_RUNTIME_DIR=str(runtime),
               GLOBAL_ENV_FILE=str(Path(os.environ["GLOBAL_ENV_FILE"]).resolve()))
    with tempfile.TemporaryDirectory(prefix="global-scientific-") as directory:
        root = Path(directory)
        policy_dir = root/"policy"
        policy_dir.mkdir(mode=0o755)
        policy = policy_dir/"business.json"
        policy.write_text(json.dumps(dict(revision=1, preferences={"quality_weight": .9}, average_tokens=None)))
        policy.chmod(0o644)
        env["GLOBAL_BENCH_POLICY_DIR"] = str(policy_dir)
        override = root/"override.json"
        # JSON fragment plus Compose's list replacement tag for the loopback port.
        extra = f"    image: {image}\n"
        if snapshot is not None:
            config = root/"calibration.json"
            config.write_text(json.dumps(table))
            extra += ("    volumes:\n" + f"      - {snapshot.parent}:/runtime/snapshots:ro\n"
                      + f"      - {config}:/runtime/calibration.json:ro\n")
        override.write_text("services:\n  recommender:\n" + extra
                            + '    ports: !override\n      - "127.0.0.1::8778"\n')
        compose = ["docker", "compose", "-p", "globalsci"+uuid4().hex[:12],
                   "-f", str(ROOT/"deploy/global/compose.yaml"),
                   "-f", str(ROOT/"deploy/global/compose.benchmark.yaml"), "-f", str(override)]
        sampler = None
        try:
            run(compose+["up", "-d", "--no-build", "--pull", "never"], env)
            cid = run(compose+["ps", "-q", "recommender"], env)
            port = int(run(compose+["port", "recommender", "8778"], env).rsplit(":", 1)[1])
            image_id = run(["docker", "inspect", "--format", "{{.Image}}", cid])
            config = json.loads(run(["docker", "image", "inspect", image_id]))[0]
            bench.ready(port, token, table["snapshot_id"])
            sampler = subprocess.Popen(["docker", "exec", cid, "python", "-c", SAMPLER], cwd=ROOT,
                                       stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
            samples = []

            def collect():
                for line in sampler.stdout:
                    samples.append(json.loads(line))

            collector = threading.Thread(target=collect, daemon=True)
            collector.start()
            yield Service(port, token, policy, cid, table, suite, samples), {
                "image_id": image_id, "image_platform": f"{config['Os']}/{config['Architecture']}",
                "image_manifests": [m["Descriptor"]["digest"] for m in config.get("Manifests", [])
                                    if m.get("Descriptor", {}).get("platform", {}).get("architecture") == config["Architecture"]],
                "snapshot_id": table["snapshot_id"], "checkpoint_sha256": table["checkpoint_sha256"],
                "docker": run(["docker", "version", "--format", "{{.Server.Version}}"]),
                "compose": run(["docker", "compose", "version", "--short"]),
                "host": platform.platform(), "hardware": run(["sysctl", "-n", "hw.model"]),
                "host_logical_cpus": int(run(["sysctl", "-n", "hw.ncpu"])),
                "host_memory_bytes": int(run(["sysctl", "-n", "hw.memsize"])),
                "limit_cpus": 2, "limit_memory_bytes": 6*1024**3,
            }
        finally:
            if sampler is not None:
                sampler.terminate()
                sampler.wait(timeout=10)
                collector.join(timeout=2)
            subprocess.run(compose+["down", "--remove-orphans"], cwd=ROOT, env=env, check=True)


def one_request(client, row, plan, revision, queued_at=None):
    started = time.perf_counter()
    try:
        status, response, elapsed = client.send(row["request"])
    except (socket.timeout, TimeoutError):
        return {"failure": "timeout", "started": started, "ended": time.perf_counter()}
    except OSError:
        return {"failure": "transport", "started": started, "ended": time.perf_counter()}
    if status != 200:
        return {"failure": f"http_{status}", "started": started, "ended": time.perf_counter()}
    delta = bench.check(response, row, plan, revision)
    return dict(response=response, latency=elapsed, delta=delta, started=started, ended=time.perf_counter(),
                queue_ms=(started-queued_at)*1000 if queued_at is not None else 0.)


def summarize(results, wall):
    failures = Counter(r["failure"] for r in results if "failure" in r)
    valid = [r for r in results if "response" in r]
    outs = [r["response"] for r in valid]
    times = [r["latency"] for r in valid]

    def quantiles(data, prefix=""):
        return {f"{prefix}p{int(p*100)}_ms": bench.quantile(data, p) if data else None for p in (.5, .95, .99)}

    def mean(values):
        return statistics.mean(values) if outs else None

    return dict(requests=len(results), completed=len(outs), errors=sum(failures.values()),
                timeouts=failures["timeout"], failures=dict(failures), wall_s=wall, rps=len(outs)/wall,
                **quantiles(times), **quantiles([r["queue_ms"] for r in valid], "queue_"),
                mean_server_ms=mean([x["server_ms"] for x in outs]),
                mean_selector_ms=mean([x["timing"]["selector_ms"] for x in outs]),
                mean_storage_ms=mean([x["timing"]["storage_ms"] for x in outs]),
                mean_model_ms=mean([x["timing"]["model_ms"] for x in outs]),
                mean_read_tokens=mean([x["read_tokens"] for x in outs]),
                mean_model_tokens=mean([x["model_tokens"] for x in outs]),
                mean_linear_macs=mean([x["linear_macs"] for x in outs]),
                mean_logical_bytes=mean([x["storage"]["logical_payload_bytes"] for x in outs]),
                indexed_lookups=sum(x["storage"]["sqlite_lookups"] for x in outs),
                summary_rows=sum(x["storage"]["summary_rows"] for x in outs),
                read_token_rows=sum(x["storage"]["token_rows"] for x in outs),
                max_score_delta=max((r["delta"] for r in valid), default=None),
                action_counts=dict(Counter(x["action"] for x in outs)))


def warm(s, plan, rows):
    with bench.Client(s.port, s.token) as client:
        for row in rows[:8]:
            assert "failure" not in one_request(client, row, plan, s.revision)


def closed(s, rows, profile, workers, duration=None, revision=None):
    plan = s.activate(profile, revision)
    warm(s, plan, rows)
    start, clock = time.time(), time.perf_counter()
    deadline = clock + duration if duration is not None else None
    seen = set()

    def lane(chunk):
        out = []
        with bench.Client(s.port, s.token) as client:
            for row in chunk:
                if deadline is not None and time.perf_counter() >= deadline:
                    break
                result = one_request(client, row, plan, s.revision)
                out.append(result)
                seen.add(row["request"]["history_key"])
                if "failure" in result:
                    break
        return out

    def cycle(base):
        if duration is None:
            yield from base
        else:
            while True:
                yield from base

    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = [r for lane_results in pool.map(lane, [cycle(rows[i::workers]) for i in range(workers)])
                   for r in lane_results]
    end, elapsed = time.time(), time.perf_counter()-clock
    time.sleep(.3)  # Let telemetry bracket the measured interval.
    if abs(end-start-elapsed) > .25:
        raise RuntimeError("Wall and monotonic clocks diverged during measured interval")
    out = summarize(results, elapsed)
    if duration is None and (out["requests"] != len(rows) or out["errors"]):
        out["status"] = "FAIL"
    else:
        out["status"] = "PASS" if not out["errors"] else "FAIL"
    if duration is not None:
        out["bins"] = [summarize([r for r in results if a <= r["ended"]-clock < min(a+30, elapsed)],
                                 min(30, elapsed-a)) | {"offset_s": a}
                       for a in range(0, math.ceil(elapsed), 30) if a < elapsed]
    return out | s.resources(start, end) | {
        "utc_start": utc(start), "utc_end": utc(end), "unique_requests": len(seen),
        "policy_revision": s.revision, "target_duration_s": duration,
    }



def offered(s, rows, profile, workers, rate, duration, capacity):
    """Pace arrivals independently of completions and keep a bounded FIFO."""
    plan = s.activate(profile)
    warm(s, plan, rows)
    pending = Queue(maxsize=capacity)
    barrier = threading.Barrier(workers+1, timeout=30)
    completed = []
    dropped_times = []
    seen = set()
    stop = threading.Event()
    base = None
    horizon = None

    def consume():
        with bench.Client(s.port, s.token) as client:
            client.conn.sock.settimeout(10)
            barrier.wait()
            while not stop.is_set() or not pending.empty():
                try:
                    row, due = pending.get(timeout=.05)
                except Empty:
                    continue
                key = row["request"]["history_key"]
                seen.add(key)
                if time.perf_counter() > horizon+5:
                    now = time.perf_counter()
                    result = {"failure": "drain_deadline", "started": now, "ended": now}
                else:
                    result = one_request(client, row, plan, s.revision, queued_at=due)
                completed.append(result)

    offered_count = 0
    scheduler_lag = []
    max_queue = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(consume) for _ in range(workers)]
        # Set clocks before releasing consumers.
        start = time.time()
        base = time.perf_counter()
        horizon = base+duration
        barrier.wait()
        start, base = time.time(), time.perf_counter()
        horizon = base+duration
        try:
            while (due := base+offered_count/rate) < horizon:
                delay = due-time.perf_counter()
                if delay > 0:
                    time.sleep(delay)
                scheduler_lag.append(max(0., (time.perf_counter()-due)*1000))
                try:
                    pending.put_nowait((rows[offered_count % len(rows)], due))
                    max_queue = max(max_queue, pending.qsize())
                except Full:
                    dropped_times.append(due-base)
                offered_count += 1
        finally:
            stop.set()
        for future in futures:
            future.result()
    end, elapsed = time.time(), time.perf_counter()-base
    if abs(end-start-elapsed) > .25:
        raise RuntimeError("Wall and monotonic clocks diverged during offered load")
    assert len(completed)+len(dropped_times) == offered_count
    actual = summarize(completed, elapsed)
    time.sleep(.3)
    bins = []
    for a in range(0, math.ceil(duration), 30):
        stop_at = min(a+30, duration)
        selected = [r for r in completed if a <= r["ended"]-base < stop_at]
        bins.append(summarize(selected, stop_at-a) | {"offset_s": a,
                    "dropped": sum(a <= d < stop_at for d in dropped_times)})
    return actual | s.resources(start, end) | {
        "status": "PASS" if not actual["errors"] else "FAIL",
        "utc_start": utc(start), "utc_end": utc(end),
        "policy_revision": s.revision, "unique_requests": len(seen),
        "offered_rps": rate, "offered": offered_count, "admitted": len(completed), "dropped": len(dropped_times),
        "drop_pct": 100*len(dropped_times)/offered_count, "offering_duration_s": duration,
        "achieved_rps_during_offering": sum("response" in r and r["ended"] < horizon for r in completed)/duration,
        "completed_after_offering": sum("response" in r and r["ended"] >= horizon for r in completed),
        "max_queue": max_queue, "queue_capacity": capacity, "bins": bins,
        "scheduler_lateness_p95_ms": bench.quantile(scheduler_lag, .95),
        "scheduler_lateness_max_ms": max(scheduler_lag),
    }


def load_trials(group, device, provenance, duration):
    previous = json.loads((OUT/"concurrency.json").read_text())
    rows = workload(PRIVATE/"benchmark_workload.json", device.table)
    provenance |= {"workload_sha256": sha(PRIVATE/"benchmark_workload.json"),
                   "workload_examples": len(rows), "worker_selection": "32 pinned request workers",
                   "parity_tolerance": 2e-5}
    device.gates(rows)
    configs = []
    for p in ("fixed_50", "budget_30"):
        trials = [x for x in previous["trials"].values() if x["profile"] == p and x["status"] == "PASS"]
        rates = {w: statistics.median(x["rps"] for x in trials if x["workers"] == w) for w in (8, 16, 32)}
        ceiling = max(rates.values())
        if group in ("offered_load", "offered_limit"):
            grid = (.6, .85, 1., 1.15) if group == "offered_load" else (1.5, 2.)
            offered_rates = [(factor, round(ceiling*factor, 2)) for factor in grid]
        else:
            expired = json.loads((OUT/"offered_load.json").read_text())
            feasible = [t for t in expired["trials"].values() if t["profile"] == p and t["dropped"] == 0
                        and t["errors"] == 0 and t["load_factor"] <= .85
                        and t["achieved_rps_during_offering"] >= .98*t["offered_rps"]]
            if not feasible:
                raise RuntimeError(f"No verified stable offered rate for {p}")
            best = max(feasible, key=lambda t: t["offered_rps"])
            offered_rates = [(best["load_factor"], best["offered_rps"])]
        for factor, rate in offered_rates:
            configs.append((f"{p}-{factor:g}-{duration:g}", dict(profile=p, workers=32, rate=rate,
                           load_factor=factor, duration=duration, queue_capacity=64, pilot_closed_rps=ceiling)))
    return ledger(OUT/f"{group}.json", provenance, configs,
                  lambda c: offered(device, rows, c["profile"], c["workers"], c["rate"], duration, c["queue_capacity"]))

def original_revision(profile, worker, repeat, profiles):
    ordinal = 4
    for w in (1, 4, 8):
        for rep in range(1, 4):
            order = list(profiles)
            random.Random(41+rep).shuffle(order)
            for name in order:
                ordinal += 1
                if (name, w, rep) == (profile, worker, repeat):
                    return ordinal
    raise ValueError("Unknown historical Cloud trial")


def ledger(path, provenance, configs, experiment):
    prior = json.loads(path.read_text()) if path.exists() else dict(provenance=provenance, trials={})
    if prior["provenance"] != provenance:
        raise ValueError("Refusing to resume trials with different workload or image provenance")
    for key, config in configs:
        if prior["trials"].get(key, {}).get("status") == "PASS":
            continue
        result = experiment(config)
        prior["trials"][key] = dict(config, **result)
        atomic(path, prior)
        print(key, result["status"], result.get("requests"), round(result["rps"], 2),
              round(result.get("p95_ms") or 0, 3), flush=True)
        if result["status"] != "PASS":
            raise RuntimeError(f"Trial {key} failed")
    return prior


def controls(kind, s, provenance):
    path = PRIVATE/("scientific_full_test.json" if kind == "diversity" else "benchmark_workload.json")
    source = workload(path, s.table)
    expected = 6455 if kind == "diversity" else 256
    assert len(source) == expected
    data = json.loads(path.read_text())
    assert data["calibration_sha256"] == sha(RUNTIME/"calibration.json")
    provenance |= {"workload_sha256": sha(path), "workload_examples": expected,
                   "ranker_protocol": "Global release; same frozen keyed membership", "parity_tolerance": 2e-5}
    s.gates(source)
    if kind == "diversity":
        keys = [(profile, 8, 1) for profile in POLICIES]
    elif kind == "concurrency":
        keys = [(p, w, r) for w in (1, 4, 8, 16, 32) for r in (1, 2, 3)
                for p in ("fixed_50", "fixed_2048", "budget_30")]
    else:
        import csv

        path = GLOBAL/"execution_integrity/trial_windows.csv"
        with path.open() as file:
            keys = [(r["profile"], int(r["workers"]), int(r["repeat"])) for r in csv.DictReader(file)
                    if r["disposition"] == "retained_overlap_uncertain" and r["environment"] == "local_direct"]
        assert len(set(keys)) == len(keys) == 25
        keys.sort(key=lambda k: original_revision(*k, s.plans))
    config = [(f"{p}-{w}-{r}", dict(profile=p, workers=w, repeat=r)) for p,w,r in keys]

    def experiment(params):
        profile, workers, repeat = (params[x] for x in ("profile", "workers", "repeat"))
        revision = original_revision(profile, workers, repeat, s.plans) if kind == "cloud_replacements" else None
        if kind == "cloud_replacements":
            plan = s.activate(profile, revision)
            start, clock = time.time(), time.perf_counter()
            measured = bench.run_trial(source, plan, revision, s.port, s.token, workers, False)
            end = time.time()
            if abs(end-start-(time.perf_counter()-clock)) > .25:
                raise RuntimeError("Wall and monotonic clocks diverged")
            time.sleep(.3)
            return measured | s.resources(start, end) | {
                "status": "PASS", "utc_before_warmup": utc(start), "utc_end": utc(end),
                "unique_requests": len(source), "policy_revision": revision,
            }
        return closed(s, source, profile, workers, revision=revision)

    return ledger(OUT/f"{kind}.json", provenance, config, experiment)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=["diversity", "concurrency", "cloud_replacements", "offered_load", "offered_limit", "sustained"])
    parser.add_argument("--duration", type=float)
    args = parser.parse_args()
    is_cloud = args.group == "cloud_replacements"
    with service(RUNTIME, AUDIT_IMAGE if is_cloud else ARM_IMAGE, "cloud" if is_cloud else "docker") as (s, provenance):
        if args.group in ("offered_load", "offered_limit", "sustained"):
            duration = args.duration or {"offered_load": 35, "offered_limit": 25, "sustained": 300}[args.group]
            if not math.isfinite(duration) or duration <= 0:
                parser.error("positive finite duration required")
            load_trials(args.group, s, provenance, duration)
        else:
            controls(args.group, s, provenance)


if __name__ == "__main__":
    main()
