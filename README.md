# Short Video History Efficiency

Research reference implementation for reducing the history-processing cost of short-video recommendation while preserving ranking quality. **Global Policy v1 is the final serving architecture for this release.** Earlier selectors, storage prototypes and refresh experiments are retained as research evidence, not alternative production entrypoints.

## Start here

- [Global deployment and reproducibility](deploy/global/README.md)
- [Interactive research dashboard](dashboard/README.md)
- [Global release results](reports/global_release_v1/REPORT.md) and [Docker smoke evidence](reports/global_release_v1/docker_smoke.txt)
- [Docker and Cloud Sensitivity benchmark results](reports/global_release_v1/BENCHMARK_RESULTS.md)
- [Scientific evaluation and evidence coverage](reports/global_release_v1/scientific_evaluation/SCIENTIFIC_EVALUATION.md)
- [Experiment catalog](reports/README.md)
- [Source and research map](docs/REPOSITORY_MAP.md)
- [Historical material and artifact recovery](docs/history/README.md)

## Scientific evaluation

The scientific evaluation verifies the KuaiRand history contract, documents a discrepancy between the chronological split metadata and the keys consumed by the frozen ranker, and compares 125 cached policy configurations on 6,455 paired examples. Treat the quality estimates as exploratory. The report includes the 6,455-example HTTP replay, matched 1–32-worker controls, offered and sustained load, 1×–10× synthetic storage, and measured frontiers from optimized implementations. [Scientific evaluation](reports/global_release_v1/scientific_evaluation/SCIENTIFIC_EVALUATION.md)

## Research dashboard

Explore the Global Policy architecture, dataset and scalability, offline and measured frontiers, Docker and Cloud Sensitivity, compiler behavior and execution integrity. The dashboard reads the committed public reports, including the audited Cloud Sensitivity results.

![Global Policy research dashboard showing the benchmark totals and serving architecture](dashboard/preview.png)

From the repository root:

```bash
python -m pip install -r dashboard/requirements.txt
python -m streamlit run dashboard/app.py
```

[Dashboard guide and verification](dashboard/README.md)

## Final architecture

```mermaid
flowchart TD
  P[Operator business policy] --> C[Global policy compiler]
  T[Validation calibration table] --> C
  C --> H[Stable hash assignment: K]
  R[Authenticated recommendation request] --> H
  H --> S[Signed SQLite snapshot: bounded recent lookup]
  S --> M[Frozen M4 ranker]
  M --> O[Score, tokens, MACs, storage and latency metrics]
```

The compiler selects a fixed K or deterministic mixture of two budgets under quality and resource preferences. Hard caps are conservative nominal-K bounds; average-token targets are expectations under the calibration distribution, not fleet guarantees. Serving uses one indexed exact lookup, no summary reads and no learned per-request selector. The underlying frozen M4 ranker is retained, not retrained.

## Repository layout

| Path | Role |
| --- | --- |
| `deploy/global/` | Canonical container, runtime and policy publishing |
| `src/integration/global_*.py` | Final compiler, engine and release builder |
| `src/`, `tests/` | Shared implementation, historical research and regression tests |
| `reports/global_release_v1/` | Final Global evidence |
| `reports/m4_research_v3/` | Ranker and upstream ablations |
| `reports/m5_release_v1/` | Previous learned-selector evidence |
| `reports/experiments/` | Grouped earlier experiments |
| `deploy/m5/` | Historical M5 reference; not the final entrypoint |
| `docs/` | Navigation, protocols and historical documents |
| `scripts/` | Research utilities |

## Run the final release

From the repository root, in the original research environment with trusted data, M4/M5/M6 artifacts and snapshot credentials available:

```bash
source "$HOME/.config/shortvideo/m23.env"
python -m src.integration.global_release --sample 128 --workers 1 4 8 --repeats 2
```

This creates a portable runtime without retraining. Existing runtime directories are not overwritten; use a separate output directory for a new run. Follow [the deployment guide](deploy/global/README.md) to configure credentials and launch:

```bash
docker compose -f deploy/global/compose.yaml up --build -d
python -m deploy.global.smoke --runtime "$GLOBAL_RUNTIME_DIR"
```

The runtime, data, model binaries and credentials are not distributed with this branch. The Global image and the M5 image are distinct. Do not use the M5 compose file to reproduce Global serving.

## Evidence and limitations

| Check | Evidence |
| --- | --- |
| Native Global HTTP, caps, parity, reload and authorization | Recorded PASS |
| Global Docker | Recorded single-request smoke PASS (2026-11-27) |
| Full Global Docker load benchmark | PASS on 41,472 measured requests |
| Global cloud sensitivity | PASS on 80,640 measured requests across five controlled environments |
| Actual cloud deployment / billing | Not established |

The native report and summary are original outputs of the native gate, so their Docker-pending flag is historical; the smoke and full Docker runs have separate reports. The reused KuaiRand test results are exploratory, not independent prospective evaluation. Logical bytes, linear MACs and measured local latency are distinct metrics and do not constitute cloud billing measurements.

## Historical reproducibility

This branch is a layout/documentation cleanup of [the previous main snapshot](https://github.com/nguyenquangtrunghieu2k7-coder/shortvideo_history_efficiency/tree/5011c8247ebcfb46a6eed28aeafb73ecd6d72a1e). It does not change the Global serving algorithm or model. Historical experiment report paths are cataloged in [reports/README.md](reports/README.md). Old selector binaries can be restored locally from that snapshot when needed; see [artifact recovery](docs/history/README.md).

## Global benchmark suites

See [benchmark protocol](deploy/global/BENCHMARKS.md). The Docker suite exercises the canonical Global service; the cloud suite uses the same engine with a separate bounded-recent storage RPC and controlled link delays. Both suites replay the frozen workload and check every score against the cached predictions. [Recorded results](reports/global_release_v1/BENCHMARK_RESULTS.md).
