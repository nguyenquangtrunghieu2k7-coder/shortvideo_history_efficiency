# Global Policy v1 research dashboard

A local Streamlit dashboard for the committed Global Policy reports. It reads aggregate CSVs, calibration and provenance JSON, and the execution audit under `reports/global_release_v1/`.

## Launch

From the repository root, in a Python 3.11+ environment:

```bash
python -m pip install -r dashboard/requirements.txt
python -m streamlit run dashboard/app.py
```

Open the localhost URL printed by Streamlit. The dashboard uses the root `.streamlit/config.toml` because the launch command starts from the repository root. No model checkpoint, dataset, private workload, serving process, or credential is required.

## Views

| Page | Evidence and controls |
| --- | --- |
| Research Overview | Serving architecture, measured counts and offline findings |
| Dataset & Scalability | History distributions, keyed split audit, full-test replay, concurrency, offered and sustained load, synthetic storage and recovered cross-dataset studies |
| Quality–Cost Trade-off | AUC, gAUC and log-loss frontiers, equivalent assignments, canonical comparisons and matched measured frontiers |
| Docker Performance | Policy and worker filters, latency quantiles, throughput, stage timings, resource use and repeat variability |
| Cloud Sensitivity | Five controlled environments, RPC body and delay, relative heatmaps, and timing uncertainty warnings |
| Interactive Policy Explorer | The existing compiler over committed validation calibration, with synthetic stable assignments |
| Experimental Integrity | Complete trial grids, macOS sleep timeline, archived and replacement rows, and provenance |

Plotly supports hover, legend toggling, drag-to-zoom, and SVG export from the chart toolbar. Relative improvement uses the matched reference as the denominator. Quality differences are absolute (policy minus reference). Baselines with zero values produce an undefined percentage.

Offline quality uses an exploratory reused test set. Serving charts report medians of trial summaries and keep all reported repeats. The corrected Cloud Sensitivity suite archives and replaces all 41 audit-flagged local-direct trials across two passes. Reference the [execution integrity audit](../reports/global_release_v1/EXECUTION_INTEGRITY.md) when interpreting affected timings. The explorer reports validation expectations. Linear MACs and logical bytes are resource proxies.

## Verify

```bash
python -m unittest discover -s dashboard/tests -v
```

Tests cover report validation, metric directions, baseline calculations, compiler integration, corrected trial totals, caveat propagation and Streamlit navigation and filters.

Implementation verification ran six tests successfully with Python 3.13, Streamlit 1.68, and Plotly 6.9. The original release was also checked in Chrome at desktop and mobile widths with successful Plotly SVG export.

The final scientific extension passed the dashboard test suite across all seven pages. Chrome also checked the Dataset & Scalability tabs and measured frontier on a live local server.
