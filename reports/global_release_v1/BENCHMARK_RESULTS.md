# Global Policy v1 Docker and Cloud Sensitivity results

Full benchmark revision `b97a3920562c463bb5d256da569e142ca37eec2d`, host `macOS-27.0.1-arm64-arm-64bit-Mach-O`, Docker 29.9.3, Compose 5.7.1, image platform `linux/arm64`.

The quick runs used the existing 16-request workload with one worker and one repeat. Both full suites replayed the same 256 frozen requests with 1, 4, and 8 workers and three repeats per configuration. Measured counts exclude warm-up and the scenario gates. Docker quick used the fix from the working tree before the commit. Its summary records the Git HEAD at launch. Cloud quick and both full suites ran from the fix commit.

| Run | Environments | Profiles per environment | Measured requests | Errors | Maximum absolute score delta |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Docker quick](docker_quick_verified/summary.json) | 1 | 18 | 288 | 0 | 1.19e-07 |
| [Cloud quick](cloud_quick_verified/summary.json) | 5 | 7 | 560 | 0 | 1.19e-07 |
| [Full Docker](docker_benchmark/summary.json) | 1 | 18 | 41,472 | 0 | 1.19e-07 |
| [Full Cloud Sensitivity](cloud_sensitivity/summary.json) | 5 | 7 | 80,640 | 0 | 1.19e-07 |

Every run passed the hot reload, malformed-policy fallback, recovery, HTTP contract, deterministic action, resource counter and cached-score parity gates. The score tolerance was 2e-5.

The full Cloud Sensitivity tables include 16 targeted replacements for confirmed macOS sleep overlaps. Another 25 original `local_direct` trials have timing windows that intersect sleep or a transition, with insufficient evidence to attribute the overlap to measurement. [Execution integrity audit](EXECUTION_INTEGRITY.md)

## Docker

Selected profiles from the 18-profile suite. Each cell reports the median trial p95 in milliseconds and median throughput in requests per second.

| Profile | Mean read tokens | 1 worker p95 / req/s | 4 workers p95 / req/s | 8 workers p95 / req/s |
| --- | ---: | ---: | ---: | ---: |
| fixed_0 | 0.00 | 51.31 / 20.4 | 53.06 / 81.2 | 47.98 / 182.3 |
| fixed_50 | 48.80 | 51.65 / 20.2 | 53.79 / 80.2 | 47.83 / 181.2 |
| fixed_2048 | 564.54 | 53.61 / 19.6 | 47.99 / 89.0 | 51.53 / 175.2 |
| q0.9 | 48.80 | 51.51 / 20.2 | 52.82 / 81.0 | 49.10 / 179.7 |
| budget_30 | 28.60 | 51.39 / 20.4 | 53.16 / 80.4 | 48.37 / 181.8 |
| budget_50 | 49.77 | 52.13 / 20.1 | 54.05 / 80.6 | 48.16 / 181.4 |
| cap50 | 48.80 | 51.62 / 20.2 | 52.82 / 81.5 | 48.90 / 182.1 |

[Docker comparison](docker_benchmark/comparison.csv) · [Docker trials](docker_benchmark/trials.csv) · [Docker relative tradeoffs](docker_benchmark/relative_tradeoffs.csv)

## Cloud Sensitivity

Eight-worker slice of the five-environment run. Each profile cell reports the median trial p95 in milliseconds and the mean injected link delay in milliseconds.

| Environment | Fixed-50 p95 / injected | Full-2048 p95 / injected | Budget-30 p95 / injected |
| --- | ---: | ---: | ---: |
| local_direct | 47.99 / 0.00 | 61.89 / 0.00 | 54.82 / 0.00 |
| rpc_loopback | 48.19 / 0.00 | 61.65 / 0.00 | 46.94 / 0.00 |
| same_zone_fast | 47.11 / 0.51 | 47.94 / 0.56 | 47.14 / 0.51 |
| remote_moderate | 48.93 / 2.07 | 51.04 / 2.63 | 48.82 / 2.05 |
| remote_constrained | 62.87 / 10.74 | 77.99 / 16.25 | 58.12 / 10.52 |

Under the 10 ms / 10 Mbps setting, the Full-2048 and Fixed-50 profiles averaged 7,816 and 921 storage RPC body bytes per request, respectively.

The cloud scenarios used a local Docker RPC lab with controlled per-flow delays. Storage RPC body metrics cover JSON payloads. Local and remote scenarios have different total CPU and memory allowances because the remote storage process has its own container. Latency reflects closed-loop replay on this host.

[Cloud comparison](cloud_sensitivity/comparison.csv) · [Cloud trials](cloud_sensitivity/trials.csv) · [Cloud relative tradeoffs](cloud_sensitivity/relative_tradeoffs.csv) · [Protocol](../../deploy/global/BENCHMARKS.md)
