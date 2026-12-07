"""Orchestrate actual Docker Global benchmarks and controlled storage-link lab."""
import argparse
import json
import os
from pathlib import Path
import platform
import subprocess
import tempfile
from importlib import import_module
_bench=import_module("deploy.global.benchmark")
benchmark,digest,write_csv,aggregate,compare=(_bench.benchmark,_bench.digest,_bench.write_csv,_bench.aggregate,_bench.compare)

ROOT=Path(__file__).resolve().parents[2]
SCENARIOS=(
    ("local_direct",0.,None),
    ("rpc_loopback",0.,None),
    ("same_zone_fast",.5,1000.),
    ("remote_moderate",2.,100.),
    ("remote_constrained",10.,10.),
)

# Docker Desktop's bind mount can briefly return ENOENT after host rename.
# Wait on the bytes in the container namespace, without calling the service.
WAIT_FOR_POLICY = """
import hashlib
from pathlib import Path
import sys
import time

path = Path("/benchmark-policy/business.json")
expected = sys.argv[1]
deadline = time.monotonic() + 5
while time.monotonic() < deadline:
    try:
        if hashlib.sha256(path.read_bytes()).hexdigest() == expected:
            break
    except FileNotFoundError:
        pass
    time.sleep(0.01)
else:
    sys.exit(f"Policy mount visibility timed out: {path} did not expose SHA-256 {expected}")
"""


def cmd(args, env=None, capture=False):
    return subprocess.run(args,cwd=ROOT,env=env,check=True,text=True,
                          stdout=subprocess.PIPE if capture else None).stdout


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runtime",type=Path,default=ROOT/"reports/global_release_v1/runtime")
    ap.add_argument("--workload",type=Path,default=ROOT/"reports/global_release_v1/private/benchmark_workload.json")
    ap.add_argument("--output",type=Path,required=True)
    ap.add_argument("--suite",choices=("docker","cloud"),required=True)
    ap.add_argument("--workers",type=int,nargs="+",default=[1,4,8])
    ap.add_argument("--repeats",type=int,default=3)
    a=ap.parse_args()
    runtime=a.runtime.resolve()
    workload=a.workload.resolve()
    output=a.output.resolve()
    if not workload.is_file():
        ap.error("Prepare frozen workload first")
    if output.exists():
        ap.error("Use a new output directory")
    if min(a.workers)<1 or a.repeats<1:
        ap.error("Positive workers and repeats required")
    table=json.loads((runtime/"calibration.json").read_text())
    token=os.environ["M23_API_TOKEN"]
    envfile=Path(os.environ["GLOBAL_ENV_FILE"]).expanduser().resolve()
    if not envfile.is_file():
        ap.error("GLOBAL_ENV_FILE must exist")
    # No automatic changes to existing deployment; own Compose project,
    # ephemeral policy directory and ephemeral host port.
    project="globalbench"+str(os.getpid())
    env=dict(os.environ,GLOBAL_RUNTIME_DIR=str(runtime),GLOBAL_ENV_FILE=str(envfile),
             GLOBAL_SNAPSHOT_ID=table["snapshot_id"])
    docker_version=cmd(["docker","version","--format","{{.Server.Version}}"],capture=True).strip()
    compose_version=cmd(["docker","compose","version","--short"],capture=True).strip()
    output.mkdir(parents=True)
    meta=dict(status="RUNNING",suite=a.suite,git_commit=cmd(["git","rev-parse","HEAD"],capture=True).strip(),
              host=platform.platform(),docker_version=docker_version,compose_version=compose_version,
              snapshot_id=table["snapshot_id"],checkpoint_sha256=table["checkpoint_sha256"],
              workload_sha256=digest(workload),recommendation_cpus=2,recommendation_memory="6g",
              remote_storage_cpus=2,remote_storage_memory="2g")
    (output/"summary.json").write_text(json.dumps(meta,indent=2)+"\n")
    scenarios=SCENARIOS[:1] if a.suite=="docker" else SCENARIOS
    summaries=[]
    all_rows=[]
    built=False
    with tempfile.TemporaryDirectory(prefix="global-bench-") as td:
        work=Path(td)
        # Only this non-secret policy directory is readable across container UIDs.
        # Keep the outer temporary directory and all credentials private.
        policy_dir=work/"policy"
        policy_dir.mkdir()
        policy_dir.chmod(0o755)
        policy=policy_dir/"business.json"
        env["GLOBAL_BENCH_POLICY_DIR"]=str(policy_dir)
        # Compose override replaces base host mapping (requires Compose >=2.24.4).
        ports=work/"ports.yaml"
        ports.write_text('services:\n  recommender:\n    ports: !override\n      - "127.0.0.1::8778"\n')
        for name,rtt,mbps in scenarios:
            policy.write_text(json.dumps(dict(revision=1,preferences=dict(quality_weight=.9),average_tokens=None)))
            policy.chmod(0o644)
            base=["docker","compose","-p",project,"-f",str(ROOT/"deploy/global/compose.yaml"),
                  "-f",str(ROOT/"deploy/global/compose.benchmark.yaml"),"-f",str(ports)]
            if name!="local_direct":
                base+=["-f",str(ROOT/"deploy/global/compose.cloud.yaml")]
                link=work/"link.yaml"
                # Explicit CLI values keep simulation settings out of production.
                arguments=["--checkpoint","/runtime/ranker.pt","--root","/runtime/snapshots",
                    "--table","/runtime/calibration.json","--policy-file","/benchmark-policy/business.json",
                    "--bind","0.0.0.0","--port","8778","--storage-host","storage","--storage-port","8779","--rtt-ms",str(rtt)]
                if mbps is not None:
                    arguments+=["--mbps",str(mbps)]
                link.write_text("services:\n  recommender:\n    command: "+json.dumps(arguments)+"\n")
                base+=["-f",str(link)]
            try:
                # Build each service image once per scenario family, not per policy.
                cmd(base+["up","-d","--build"] if not built or name=="rpc_loopback" else base+["up","-d","--no-build"],env)
                built=True
                endpoint=cmd(base+["port","recommender","8778"],env,capture=True).strip()
                port=int(endpoint.rsplit(":",1)[1])
                cid=cmd(base+["ps","-q","recommender"],env,capture=True).strip()

                def wait_for_policy():
                    subprocess.run(
                        ["docker","exec",cid,"python","-c",WAIT_FOR_POLICY,digest(policy)],
                        cwd=ROOT,check=True,timeout=15,
                    )

                summary=benchmark(runtime,workload,policy,output/name,port,token,a.workers,a.repeats,
                                  name,a.suite,rtt,mbps,wait_for_policy=wait_for_policy)
                summaries.append(summary)
                # Record actual immutable image ID and observed platform.
                image=cmd(["docker","inspect","--format","{{.Image}}",cid],capture=True).strip()
                image_platform=cmd(["docker","image","inspect","--format","{{.Os}}/{{.Architecture}}",image],capture=True).strip()
                summary.update(image_id=image,image_platform=image_platform)
                (output/name/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
                if name!="local_direct":
                    sid=cmd(base+["ps","-q","storage"],env,capture=True).strip()
                    summary["storage_image_id"]=cmd(["docker","inspect","--format","{{.Image}}",sid],capture=True).strip()
                    (output/name/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
                import csv
                with (output/name/"trials.csv").open() as f:
                    for row in csv.DictReader(f):
                        for k in row:
                            if k in ("environment","profile","action_counts"):
                                continue
                            row[k]=None if row[k]=="" else (int(row[k]) if k in ("workers","repeat","requests","errors") else float(row[k]))
                        all_rows.append(row)
            except Exception:
                # Preserve service-side reload diagnostics before the cleanup.
                # Only service logs, never docker inspect/config environment dumps.
                subprocess.run(base+["logs","--no-color","--tail","40","recommender"],cwd=ROOT,env=env,check=False)
                raise
            finally:
                # No environment dump or raw request logs.
                subprocess.run(base+["down","--remove-orphans"],cwd=ROOT,env=env,check=False)
    write_csv(output/"trials.csv",all_rows)
    agg=aggregate(all_rows)
    write_csv(output/"comparison.csv",agg)
    write_csv(output/"relative_tradeoffs.csv",compare(agg))
    meta.update(status="PASS",scenarios=summaries,requests=sum(v["requests"] for v in summaries),errors=0,
                max_score_delta=max(v["max_score_delta"] for v in summaries),
                limitations=["Actual local Docker HTTP; no actual cloud deployment.",
                    "Remote storage runs as a separate container; startup still validates local signed snapshot.",
                    "Injected delay is RTT plus actual JSON request/response body bytes divided by link rate.",
                    "Per-flow delay, not shared congestion; excludes HTTP/TCP/TLS framing.",
                    "Closed-loop clients, median of trial quantiles, model lock serializes inference.",
                    "Remote scenario adds a separately limited storage container; not equal-total-hardware comparison.",
                    "No cloud billing, energy or production SLA inference."])
    (output/"summary.json").write_text(json.dumps(meta,indent=2)+"\n")
    print("GLOBAL_BENCHMARK_PASS",meta["requests"],output)


if __name__=="__main__":
    main()
