# Global benchmark execution integrity

## Subsequent replacement of all 25 timing-uncertain trials

The targeted follow-up replayed the exact 25 previously retained `local_direct` keys, with the original 256-example workload, ordered trials, policies, revisions, resource limits and compatible recommender image. All **6,400** replacement requests passed score and retrieval gates. Each replacement window was checked against the macOS power log and had zero observed sleep events. The Cloud aggregate now contains **41** authorized replacements across the two passes and **zero** remaining audit-flagged rows. The original 41 measurements are archived alongside both sets of replacements. The four other environments and the first 16 replacements remain intact. [Second-pass evidence](execution_integrity/second_pass_summary.json) · [Complete original rows](execution_integrity/original_trials.csv) · [Replacement windows](execution_integrity/replacement_windows.csv)

The following sections document the first-pass audit and its historical limitations.

## Sleep and wake timeline

Times are December 8, 2026, in Vietnam time (UTC+07:00).

| Time | Host and benchmark evidence |
| --- | --- |
| 01:12:24–01:14:05 | Docker and Cloud Sensitivity quick runs completed during an awake interval. |
| 01:14:06–01:30:55 | Full Docker ran and completed before the first logged sleep. |
| 01:30:55–01:35:22 | Full Cloud Sensitivity started in `local_direct`. macOS logged idle sleep at 01:35:22. |
| 01:35:22–07:02:50 | 27 logged sleep intervals interspersed with maintenance dark wakes. `local_direct` finished at 05:56:04, and `rpc_loopback` began during the dark-wake period. A keyboard wake restored the full session at 07:02:50. |
| 07:13:23–07:13:25 | Idle sleep and wake during `same_zone_fast`. |
| 07:18:45–07:25:05 | Idle sleep and wake during `remote_moderate`. |
| 07:29:41–07:37:55 | `remote_constrained` measured and the full Cloud Sensitivity run finished. `pmset` records no sleep in this interval. |

## Trial attribution

I matched all 530 original trial rows to their ordered benchmark log entries and rounded p95 values. The CSVs record elapsed time from `mach_absolute_time()` with no per-trial civil timestamps. Docker Desktop's host monitor logged exactly four policy checks for each scenario's gates, followed by one check per trial. I used the check before warm-up and the next check (or final trial CSV write) as outer bounds. I compared host and guest logs to identify clock discontinuities, using host timestamps for the timeline. The guest timestamps can lag or jump across wakes.

Forty-one trial windows intersected logged sleep or sleep transitions. For the 16 replacements, even the largest uninterrupted segment of the outer window was shorter than the measured trial. The bound allowed execution through the end of the logged sleep-acknowledgment second, plus a 0.1 s margin when comparing durations. For example, the one-worker repeat-2 `remote_moderate/budget_30` trial was bracketed by 07:18:38.526 and 07:25:11.429. It measured 15.06 s, while at most 9.47 s fit on either side of the interruption. Its p99 was 232.71 ms. The 25 remaining intersecting windows are all in `local_direct`. The bounds do not establish whether the sleep or transition occurred during measurement or adjacent setup and output. Those rows are retained.

| Environment | Confirmed and rerun | Retained with uncertain overlap |
| --- | ---: | ---: |
| `local_direct` | 12 | 25 |
| `rpc_loopback` | 2 | 0 |
| `same_zone_fast` | 1 | 0 |
| `remote_moderate` | 1 | 0 |
| `remote_constrained` | 0 | 0 |

The Codex disconnect has no independently verified timestamp in the benchmark evidence. The local benchmark process continued reporting trials after wake. The audit can establish host sleep overlap in the cases above, with limited evidence about any additional suspension or connection-only effects. [Trial windows](execution_integrity/trial_windows.csv)

## Data checks and corrective action

Both quick suites and both full suites had the expected unique environment, profile, worker and repeat keys. Every trial had its configured request count (16 quick, 256 full), matching action totals, zero errors, and throughput consistent with requests divided by measured elapsed time. I compared p95, p99, throughput and wall duration within matching repeated configurations. Screening flags used 1.5× the matched median for p95/p99, 1.25× for long duration, and below 80% for throughput. A flag alone did not invalidate a trial.

RPC counts and injected-delay counters matched the configured RTT and JSON body size at each link rate. For example, Full-2048 under `remote_constrained` had 16.25 ms mean injected delay, versus 10.74 ms for Fixed-50. Those are expected payload-dependent increases. The 583.27 ms p99 in the original eight-worker `local_direct/budget_50` repeat 3 occurred in a confirmed interruption with no RPC delay. The Docker eight-worker `q0.9` repeat 1 p99 of 137.31 ms occurred before the first sleep and was retained.

I reran only the 16 confirmed trials from 07:43:46 to 07:45:47 with idle sleep inhibited. The power log has no sleep event in that window. The reruns reused the frozen workload, ranker, runtime, Linux image manifests, policy revisions, worker counts, link settings, gates and per-trial warm-up. A fresh Compose deployment ran each affected environment and skipped the other measured repeats. The original local-direct image index had been superseded by the RPC build tag. The original build log showed both indexes point to the same runnable Linux recommender manifest. All 4,096 replacement requests passed. The full-suite tradeoff exporter requires matched baselines, so I validated the targeted output from its completed per-environment results and applied the standard exporter to the corrected full grid. [Rerun provenance](execution_integrity/rerun_summary.json) · [Original rows](execution_integrity/original_trials.csv) · [Replacement rows](execution_integrity/replacement_trials.csv) · [Replacement timestamps](execution_integrity/replacement_windows.csv)

The interrupted `local_direct/budget_50` example moved from 583.27 to 55.54 ms p99 and from 125.87 to 182.13 requests/s on rerun. After replacement, 11 trials still exceeded the p99 screening threshold. No trial exceeded the p95 or slow-throughput thresholds. The longest repeat in any matched configuration was at most 1.143× its shortest repeat across the two full suites. I retained the remaining tail-latency outliers.

## Verdict

The published trial grid is complete and all request-level gates passed. The 16 confirmed sleep-overlap trials were replaced, with original rows preserved. The remaining 25 timing-uncertain rows are disclosed and preserved. Interpret the affected `local_direct` timing aggregates with that limitation.
