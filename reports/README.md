# Experiment catalog

Use the final Global results for the current architecture. Upstream experiments provide baseline, ablation and motivation evidence; their measurements are not automatically transferable to Global.

| Group | Evidence | Reproduction entrypoint |
| --- | --- | --- |
| Final Global policy | [global_release_v1/](global_release_v1/) | `python -m src.integration.global_release` |
| Global scientific evaluation | [Scalability, quality–resource frontiers and history comparison](global_release_v1/scientific_evaluation/SCIENTIFIC_EVALUATION.md) | `python -m scripts.scientific_dataset`, `python -m scripts.scientific_policy`, `python -m scripts.scientific_figures` |
| Frozen M4 ranker, storage and Bloom ablation | [m4_research_v3/](m4_research_v3/) | `python -m src.integration.m4_release` |
| M5 learned selector | [m5_release_v1/](m5_release_v1/) | `python -m src.integration.m5_selector_experiment` |
| Bloom membership and join | [experiments/bloom/](experiments/bloom/) | `python scripts/benchmark_membership_only.py`, `python scripts/benchmark_bloom_join.py`, `python scripts/visualize_bloom_results.py` |
| Earlier adaptive history selection | [experiments/adaptive_selector/](experiments/adaptive_selector/) | Historical `src/policy/` and `src/models/` |
| Scheduled history windows | [experiments/scheduled_window/](experiments/scheduled_window/) | `src.integration.scheduled_window_*`, `plot_scheduled_window_results` |
| Policy refresh and resource Pareto | [experiments/policy_refresh/](experiments/policy_refresh/) | `src.integration.policy_refresh_matrix`, `benchmark_policy_refresh_resources`, `analyze_policy_refresh_decision`, `plot_policy_refresh_resource_pareto` |

M4, M5 and Global directories retain their existing names because release builders and runtime provenance checks use them. M6 cache, native data, model weights and signed snapshots are external/generated inputs. The M5 network sensitivity script is `src.integration.m5_cloud_lab`. Global uses the deployment benchmark runner described below.

The grouped reports and figures were moved byte-for-byte. Absolute paths in historical measurement metadata describe the original run. Generated runtime and private data must stay out of Git.

## Global serving benchmarks

- The [Docker suite](global_release_v1/docker_benchmark/summary.json) measures canonical local Docker serving with matched Global profiles and fixed baselines.
- The [Cloud Sensitivity suite](global_release_v1/cloud_sensitivity/summary.json) measures container HTTP across five local environments with controlled storage RPC delays.

The recorded runs have PASS summaries. Keep the private workload and runtime outside Git. [Measured results](global_release_v1/BENCHMARK_RESULTS.md) · [Protocol](../deploy/global/BENCHMARKS.md).
