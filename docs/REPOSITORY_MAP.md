# Repository map

## Final serving path

- `src/integration/global_policy.py`: calibration-based compiler, deterministic mixture, policy revisions.
- `src/integration/global_serving.py`: authenticated HTTP scoring engine, bounded history lookup, frozen ranker.
- `src/integration/global_release.py`: validation/benchmark runner and portable runtime builder.
- `deploy/global/`: final Docker build, Compose, smoke client and operator publisher.

## Research families

| Family | Source | Purpose |
| --- | --- | --- |
| Data and evaluation | `src/data/`, `src/evaluation/` | Causal splits, histories, data contracts |
| Ranker | `src/models/`, `src/integration/m3_ranker.py`, `m4_*.py` | Baselines and frozen ranker |
| Retrieval | `src/bloom_pipeline/`, `src/integration/m23_*.py`, `m3_store.py` | Bloom, exact storage and snapshot validation |
| Adaptive selectors | `src/policy/`, `src/integration/train_adaptive_v2_gate.py` | Earlier learned selection |
| M5/M6 | `src/integration/m5_*.py`, `m6_*.py`, `deploy/m5/` | Prior preference selector, cache and ablations |
| Refresh/window | `src/integration/*scheduled_window*.py`, `*policy_refresh*.py` | Diagnostic history freshness and cost |
| Tests | `tests/`, `deploy/m5/tests/` | Existing regression and historical policy tests |

Python module locations are deliberately retained to avoid breaking imports and archived reproduction commands. Only output-directory defaults for relocated experiment families were updated. See [the evidence catalog](../reports/README.md) and [historical documents](history/README.md).

## Global benchmark and link sensitivity

- `deploy/global/prepare_benchmark.py`: private paired workload, cached-score provenance.
- `deploy/global/benchmark.py`: parity, policy gates, closed-loop trials and aggregate metrics.
- `deploy/global/run_benchmarks.py`: isolated Compose orchestration and reports.
- `src/integration/global_cloud_storage.py`: bounded recent RPC and link delay adapter.
- `src/integration/global_cloud_serving.py`: same Global engine with remote online storage.
