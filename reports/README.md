# Experiment catalog

Use the final Global results for the current architecture. Upstream experiments provide baseline, ablation and motivation evidence; their measurements are not automatically transferable to Global.

| Group | Evidence | Reproduction entrypoint |
| --- | --- | --- |
| Final Global policy | [global_release_v1/](global_release_v1/) | `python -m src.integration.global_release` |
| Frozen M4 ranker, storage and Bloom ablation | [m4_research_v3/](m4_research_v3/) | `python -m src.integration.m4_release` |
| M5 learned selector | [m5_release_v1/](m5_release_v1/) | `python -m src.integration.m5_selector_experiment` |
| Bloom membership and join | [experiments/bloom/](experiments/bloom/) | `python scripts/benchmark_membership_only.py`, `python scripts/benchmark_bloom_join.py`, `python scripts/visualize_bloom_results.py` |
| Earlier adaptive history selection | [experiments/adaptive_selector/](experiments/adaptive_selector/) | Historical `src/policy/` and `src/models/` |
| Scheduled history windows | [experiments/scheduled_window/](experiments/scheduled_window/) | `src.integration.scheduled_window_*`, `plot_scheduled_window_results` |
| Policy refresh and resource Pareto | [experiments/policy_refresh/](experiments/policy_refresh/) | `src.integration.policy_refresh_matrix`, `benchmark_policy_refresh_resources`, `analyze_policy_refresh_decision`, `plot_policy_refresh_resource_pareto` |

M4, M5 and Global directories retain their existing names because release builders and runtime provenance checks use them. M6 cache, native data, model weights and signed snapshots are external/generated inputs. The M5 network sensitivity script is `src.integration.m5_cloud_lab`, not a Global benchmark; no tracked Global cloud result is claimed.

The grouped reports and figures were moved byte-for-byte. Absolute paths in historical measurement metadata describe the original run. Generated runtime and private data must stay out of Git.

## New Global serving benchmark families

- `global_release_v1/docker_benchmark/`: canonical local Docker serving, matched Global profiles and fixed baselines.
- `global_release_v1/cloud_sensitivity/`: actual container HTTP with controlled storage RPC delays, not measured public-cloud results.

Both are generated only by successful runs (see [protocol](../deploy/global/BENCHMARKS.md)). Do not commit the private workload or runtime. A RUNNING summary is not passing evidence.
