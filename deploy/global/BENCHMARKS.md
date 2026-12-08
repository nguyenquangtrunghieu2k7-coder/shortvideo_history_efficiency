# Global Policy v1 — Docker and cloud sensitivity protocol

## Setup
Use the existing frozen runtime and native research environment. No training,
no new all-action prediction pass, and no changes to the original business
policy. Docker Engine/Desktop and Docker Compose >= 2.24.4 are required
for the isolated ephemeral port override.

From the repository root:

```bash
source "$HOME/.config/shortvideo/m23.env"
export GLOBAL_ENV_FILE="$HOME/.config/shortvideo/global-docker.env"
umask 077
printf 'M23_HMAC_KEY_HEX=%s\nM23_API_TOKEN=%s\n' "$M23_HMAC_KEY_HEX" "$M23_API_TOKEN" > "$GLOBAL_ENV_FILE"
python -m deploy.global.prepare_benchmark --sample 256
```

The workload uses the cached M5 predictions for original recent budgets,
M6 test history lengths, and aligned evaluation events. It validates
checkpoint, vocabulary, snapshot, prediction digest and ID alignment.
It contains private history/candidate/user IDs and expected predictions:
never publish it. The file is created exclusively (no overwrite). Reuse it
for both suites, or use a new private output path and pass --workload.
The native source environment must still have the original processed data.
The runtime must already contain ranker.pt, calibration.json, vocabulary
and signed snapshots. If absent, generate it using global_release as in README.

## Run

```bash
python -m unittest discover -s deploy/global/tests -v
python -m deploy.global.run_benchmarks --suite docker \
  --output reports/global_release_v1/docker_benchmark --workers 1 4 8 --repeats 3
python -m deploy.global.run_benchmarks --suite cloud \
  --output reports/global_release_v1/cloud_sensitivity --workers 1 4 8 --repeats 3
```

Use a fresh output path for each run. The runner creates its own Compose
project, random host port, and isolated policy directory. Existing serving
containers and the original runtime policy are not changed. It stops its own
containers on exit. The original signed snapshot is mounted read-only.
The canonical Dockerfile remains unchanged. The cloud override starts a
separate storage container, not the M5 engine.

## Design

Docker: all eight quality-weight profiles, all six average-token targets,
cap50, and fixed 0/50/2048 (18 profiles). Fixed baselines are forced by
operator pure-quality caps and fail if the frozen calibration does not select
the requested exact K. They are not client overrides.

Cloud: q0.9, budget_30, budget_50, cap50 and fixed 0/50/2048 (7 profiles).

| Scenario | Added RTT | Per-flow rate |
| --- | ---: | ---: |
| local_direct | 0 | no storage RPC |
| rpc_loopback | 0 | unlimited; separate Docker storage service |
| same_zone_fast | 0.5 ms | 1000 Mbps |
| remote_moderate | 2 ms | 100 Mbps |
| remote_constrained | 10 ms | 10 Mbps |

Each trial uses identical sampled request IDs, deterministic policy order
randomization across repeats, warm-up outside measurement, and persistent
recommendation HTTP connections per worker. A storage lookup uses one RPC
and no summaries. Injected delay is RTT + 8 * JSON body bytes / link rate.
The storage service verifies the signed snapshot; recommender also performs
the original startup validation. This is transport isolation at request time,
not elimination of local snapshot access at startup.

## Gates and outputs

Every measured request checks expected cached score (absolute tolerance
2e-5), independently computed deterministic K, history length, tokens,
linear MACs, logical bytes, one indexed lookup, zero summary reads, policy
revision, hard caps and RPC count. Before each scenario: hot reload,
malformed-policy fallback, recovery, authentication, request override
rejection and missing-key rejection. Any error stops the suite; partial
trials may be retained, but top-level PASS is written only on completion.

Output: trials.csv, comparison.csv, relative_tradeoffs.csv, summary.json,
and per-scenario subdirectories. Metrics include p50/p95/p99, throughput,
server and stage timings, action counts, actual tokens, linear MACs,
logical payload bytes, storage JSON body bytes, and injected delay.
Summary records workload/checkpoint digests, git commit, Docker versions,
host and image platform. Aggregation is median of trial metrics; ratios
compare profiles against matched Fixed-50 and Full-2048. No test-set AUC
is recomputed by this latency workload; use the existing quality_cost.csv.

## Limitations

Closed-loop replay, not open-loop load or prospective SLA. Independent
per-flow delays, not congestion or real cloud RTT. JSON bytes exclude
HTTP/TCP/TLS framing. Logical bytes are not physical IO. Remote storage
has its own CPU and memory allowance; total resources are not matched
between local and remote deployments. Model lock serializes inference.
No measured cloud price, energy, autoscaling, or production guarantee.
Both full suites passed on the frozen runtime. [Measured results](../../reports/global_release_v1/BENCHMARK_RESULTS.md).

### Docker policy reload

The isolated benchmark policy directory and its non-secret JSON are given explicit read permissions (0755/0644), independent of host umask. Atomic policy publishing preserves existing read permissions; a newly created policy remains private (0600). The malformed/recovery gates also preserve permissions, so they test parsing/revision fallback rather than accidentally changing readability. The original runtime and credentials are not chmod'ed. On failure the runner prints recommender logs before removing its containers.

On Docker Desktop, an immediate request after host-side atomic replacement
reproduced `FileNotFoundError: [Errno 2] No such file or directory:
'/benchmark-policy/business.json'` in `PolicyStore.get()`, which retained
revision 1. The running container had a read-only directory bind at
`/benchmark-policy`. Host and container reported the same JSON and 0644
file mode before replacement and again when the file became visible after
replacement:

| Observation | Revision | SHA-256 on host and in container |
| --- | ---: | --- |
| Before replacement | 1 | `35caf8d2e534e1075bceaf31f979f93a03288cb563c42b5afa4529997ab97101` |
| After replacement propagated | 2 | `6fe311676eee05e05e13a34f1e3d4da8655e6a6a0af3e069767508ff8db8d741` |

The runner waits for the host file's SHA-256 to match the bytes visible in
the recommender container after each replacement, including the deliberately
malformed update. A timeout fails the run. The service still discovers and
validates the policy on its next request. The visibility check runs before
warm-up and measurement.
