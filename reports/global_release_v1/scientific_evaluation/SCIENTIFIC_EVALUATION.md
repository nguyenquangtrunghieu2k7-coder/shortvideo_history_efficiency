# Scientific evaluation of Global Policy v1

The final system retains the validation-selected M4 Behavior ranker and the existing signed, indexed serving architecture. The results below combine verified earlier evidence with targeted new measurements. Quality on the frozen KuaiRand split remains exploratory because the consumed train and test keys overlap in time.

| Supervisor requirement | Acceptance | Exact evidence and scope |
| --- | --- | --- |
| 1. Scalability | **PASS** | All 6,455 frozen test examples replayed through four Global policies, three-policy concurrency through 32 workers, bounded offered and sustained load, and verified storage cardinality through 10×. Single-host scope. [Measurement ledger](scalability/verified_measurements.json) |
| 2. Quality–Resource Frontier | **PASS** | Canonical and extended algorithmic frontiers, plus native CPU and Docker frontiers within matched cohorts. No cross-suite latency pooling. [Canonical offline](frontier/algorithmic_canonical_pareto.csv) · [Measured system](frontier/measured_canonical_pareto.csv) |
| 3. History Truncation and Policy Comparison | **PASS** | All 14 recent-K actions and all requested compatible families on the verified frozen cohort, with paired intervals, matched budgets and length strata. [Unified comparison](policy_comparison/unified_policies.csv) · [Cohorts](policy_comparison/history_cohorts.csv) |

[Canonical configurations](CANONICAL_CONFIGURATIONS.md) · [Coverage matrix](COVERAGE.md) · [Reproduction and remaining work](NEXT_EXPERIMENTS.md)

## 1. Scalability

**Research question.** How do cardinality, distinct requests, concurrency and offered load affect the existing system? Dataset size counts real observations, snapshot scale counts stored records, and replay counts HTTP requests. These axes are reported separately.

**Setup.** The new serving experiments used the unchanged Global compiler, ranker, indexed recent retrieval and original pinned Linux/ARM64 recommender image. The Mac16,8 host had 12 logical cores and 24 GiB RAM. Docker imposed **2 CPUs and 6 GiB** on the recommender. Tests used loopback HTTP with persistent connections. The cgroup CPU percentage is relative to one core, so 200% corresponds to the two-core allocation. RSS and container memory were sampled at 250 ms, with separately recorded process-lifetime RSS high-water marks. Our power-log audit found zero new measurement windows intersecting logged macOS sleep. Every applicable score, action, revision, hard-cap and retrieval check used the release gate and absolute score tolerance of 2e-5. [Environment and measurement provenance](scalability/verified_measurements.json)

### Dataset and signed history verification

The three KuaiRand-1K logs contain **11,756,073 raw interactions**, **1,000 users** and **4,371,868 distinct items**, from **2022-04-07 14:00:03 UTC** through **2022-05-08 15:52:09 UTC**. The 11,713,045 standard interactions supply histories. The random log contains 43,028 interactions. The event builder removes one repeated user/item/timestamp key, leaving **43,027 eligible labeled examples**. The `long_view` rate is 26.21% in the standard logs and 8.42% in the eligible random exposures.

| Frozen split consumed by ranker | Examples | Users | Positive labels | Mean / median history | SD | p90 / p95 / p99 | Max | Empty | At cap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Train | 30,118 | 1,000 | 2,532 (8.41%) | 576.97 / 421 | 503.50 | 1,297 / 1,765 / 2,048 | 2,048 | 74 (0.25%) | 1,031 (3.42%) |
| Validation | 6,454 | 915 | 554 (8.58%) | 574.98 / 415 | 509.80 | 1,308.7 / 1,828.8 / 2,048 | 2,048 | 11 (0.17%) | 236 (3.66%) |
| Test | 6,455 | 922 | 535 (8.29%) | 562.83 / 411 | 498.35 | 1,275 / 1,804.5 / 2,048 | 2,048 | 8 (0.12%) | 227 (3.52%) |
| Combined | 43,027 | 1,000 | 3,621 (8.42%) | 574.55 / 419 | 503.71 | 1,295 / 1,780.7 / 2,048 | 2,048 | 93 (0.22%) | 1,494 (3.47%) |

SD is population SD. We independently reconstructed ordered histories from the two standard logs using the interval `[t − 24 hours, t)` and retained the last 2,048 events at most. All 43,027 sequences and stored lengths matched. There were 216,223 instances of a same-user standard interaction exactly at a target timestamp across reconstructed windows. The strict upper boundary excluded them. There were no observed exact lower-boundary interactions. The reconstruction preserved original CSV ordering within tied historical timestamps. In 1,273 examples the cap cut through a timestamp tie. This establishes the observed input history contract. It does not establish point-in-time validity for every model feature or for split membership.

#### Split-key discrepancy

The actual ranker and cache join `eval_idx` from the legacy train/validation/test files to Phase 7 `evaluation_id`. Their stored timestamps disagree with the joined timestamps on **every row**. The joined evaluation IDs are disjoint, but their time ranges overlap. Train shares 922 users with test, of whom 898 have at least one training event at or after their earliest test event. The separate chronological Phase 7 splits have strict temporal order and different membership. Their nominal test set of 6,455 includes **4,385 consumed training IDs**, 935 consumed validation IDs, and 1,135 consumed test IDs. It cannot serve as an unused temporal holdout for this ranker.

The offline comparison uses the **ranker-consumed keyed membership** and the existing scores, with no retrospective reassignment. A fresh, truly prospective result requires a separate frozen evaluation with verified fit and holdout membership. The eight local rolling tests also contain consumed training IDs. External dataset-specific evidence is reported separately below. [Split evidence](dataset/dataset_audit.json) · [Holdout inventory](dataset/holdout_audit.json)

#### Storage and vocabulary

The shipped validation-plus-test snapshot has **12,909 stored histories**, **7,343,971 token rows**, and **235,529 block summary rows**. The eight SQLite files total **153,759,744 bytes**. Within them, the `meta` key index occupies **225,280 bytes**, and the token and block primary-key B-trees, which also store their rows, occupy **139,202,560** and **14,069,760 bytes**. Bloom sidecars occupy **19,366 bytes**. The snapshot totals **153,780,948 bytes** (~146.66 MiB), including its manifest. The audit verified all SQLite and Bloom checksums and compared every ordered model-index sequence with the corresponding Phase 7 history. The stored manifest has a signature. This read-only analysis did not reauthenticate its HMAC.

The frozen vocabulary contains **1,868,274 items** plus model index zero for padding. The raw log includes 2,503,594 distinct item IDs outside that vocabulary. There were **zero** OOV candidates and history tokens in the eligible evaluation set. These counts distinguish interactions, eligible targets, split examples, physical storage rows and replayed HTTP requests. [Raw data counts](dataset/raw_sources.csv) · [Split statistics](dataset/split_statistics.csv) · [Snapshot bytes by shard](dataset/snapshot_shards.csv)

### Framework-level generalization

We recovered the completed offline and native HTTP artifacts from the KuaiRec, VK-LSVD and WeChat branches. They use each dataset's separately trained Behavior checkpoint, vocabulary and validation calibration. The study compares controls within each dataset. It does not transfer KuaiRand weights or treat exposure and label definitions as interchangeable. Each local branch has 6,455 test examples and 7,680 measured native HTTP requests for Global policy operation, including parity, single-lookup and reload gates. VK-LSVD uses the ordered subset/validation-week protocol. WeChat is day-ordered and uses a ratio proxy. KuaiRec is warm-item observed-exposure replay.

| Dataset | Label | Full AUC | Fixed-50 AUC | Global q0.9 AUC | ExtraTrees q0.9 AUC |
| --- | --- | --- | --- | --- | --- |
| KuaiRec 2.0 big matrix | repeat-watch proxy | 0.588628 | 0.577472 | 0.576702 | 0.587118 |
| VK-LSVD up0.001_ip0.001 weeks 20-25 | watch time ≥10 seconds | 0.616639 | 0.601945 | 0.601945 | 0.615770 |
| WeChat D2Co days 1-14 | watch ratio ≥0.8 | 0.604149 | 0.598923 | 0.598923 | 0.596663 |

The learned-versus-Global q0.9 differences were +0.01042 for KuaiRec, +0.01383 for VK-LSVD and −0.00226 for WeChat. Only the VK-LSVD interval excluded zero in the reported comparisons. This supports portability of the experimental framework with dataset-specific training and shows variable policy results. It provides neither frozen checkpoint transfer nor prospective validation of the KuaiRand checkpoint. [Branch provenance and study limitations](scalability/framework_generalization.json)

### Full-test request diversity

The published full Docker and Cloud suites had 122,112 measured requests on 256 distinct frozen examples. The full-test extension used all **6,455 unique existing examples** at **eight workers**, with one complete repeat per policy. It measured **25,820 successful requests**, all with one indexed lookup and zero summary reads. The repeat-level count excludes gates and warm-up. This demonstrates broader request coverage, using the same reused test and checkpoint.

| Policy | Requests | Requests/s | p95 (ms) | Prediction max delta | Read tokens/request |
| --- | --- | --- | --- | --- | --- |
| Fixed-50 | 6,455 | 178.38 | 48.16 | 1.49e-07 | 48.84 |
| Full-2048 | 6,455 | 176.79 | 48.82 | 1.49e-07 | 562.83 |
| Global Budget-30 | 6,455 | 180.38 | 47.07 | 1.34e-07 | 29.93 |
| Global Budget-50 | 6,455 | 180.39 | 47.02 | 1.49e-07 | 49.84 |

### Closed-loop concurrency and offered load

Each closed-loop combination of the three representative policies and 1, 4, 8, 16 or 32 workers used three measured repeats of the matched 256-example workload. Low-worker controls were remeasured because the instrumentation changed. Each cell below reports median trial throughput / median trial p95. The full table retains p50/p95/p99, errors and timeouts, storage, model and selector durations, and cgroup and process memory.

| Policy | 1 | 4 | 8 | 16 | 32 |
| --- | --- | --- | --- | --- | --- |
| Fixed-50 | 20.2 / 52.3 | 81.6 / 52.8 | 179.6 / 49.3 | 348.0 / 56.0 | 522.9 / 74.0 |
| Full-2048 | 19.6 / 54.4 | 88.2 / 50.2 | 177.5 / 51.9 | 196.1 / 331.8 | 56.5 / 1430.6 |
| Global Budget-30 | 20.3 / 51.9 | 81.1 / 53.1 | 179.8 / 49.7 | 352.5 / 55.9 | 578.9 / 70.1 |

Full-2048's 32-worker median trial p99 reached **1,906 ms**, with model interval **207 ms**, storage interval **290 ms** and sampled container CPU **174% of one core**. The model interval includes inference-lock wait, and storage timing includes SQLite access and scheduling. Fixed-50 and Budget-30 continued to scale through 32 workers, with sampled container memory around 0.93–0.96 GB at that point, below the 6 GiB cap. The Full-2048 collapse under concurrency is an observed configuration limit. The instrumentation does not isolate lock, filesystem and scheduling causality. [Closed-loop summary](scalability/concurrency_summary.csv) · [Per-trial controls](scalability/concurrency.json)

The offered-load client scheduled arrivals independently of completions, with 32 persistent workers and a 64-slot FIFO. It recorded offered, admitted, completed, dropped and timed-out requests. Queueing includes any scheduler lateness from the planned arrival timestamp. The initial sweep tested 0.6× to 1.15× each policy's observed closed-loop ceiling. Four additional probes targeted overload at 1.5× and 2.0×. The two sustained runs each offered load for 300 seconds at a previously verified presaturation rate.

| Policy | Offered req/s | Achieved req/s | Dropped | p95 queue (ms) | p95 response (ms) |
| --- | --- | --- | --- | --- | --- |
| Global Budget-30 | 347.3 | 347.3 | 0 (0.00%) | 1.4 | 2.5 |
| Global Budget-30 | 492.1 | 490.2 | 46 (0.27%) | 30.1 | 48.9 |
| Global Budget-30 | 578.9 | 578.2 | 0 (0.00%) | 0.8 | 44.7 |
| Global Budget-30 | 665.7 | 663.5 | 50 (0.21%) | 51.1 | 47.8 |
| Global Budget-30 | 868.3 | 687.4 | 4,430 (20.41%) | 116.4 | 60.9 |
| Global Budget-30 | 1157.8 | 704.1 | 11,247 (38.86%) | 111.4 | 57.0 |
| Fixed-50 | 313.8 | 313.7 | 0 (0.00%) | 0.8 | 2.7 |
| Fixed-50 | 444.5 | 443.9 | 0 (0.00%) | 0.6 | 43.6 |
| Fixed-50 | 522.9 | 522.3 | 0 (0.00%) | 2.8 | 47.0 |
| Fixed-50 | 601.4 | 598.9 | 61 (0.29%) | 55.9 | 56.7 |
| Fixed-50 | 784.4 | 726.3 | 1,358 (6.93%) | 88.8 | 47.0 |
| Fixed-50 | 1045.8 | 646.4 | 9,890 (37.83%) | 149.7 | 69.8 |

| Sustained policy | Offered req/s | Completed | Achieved req/s | Dropped | p95 response (ms) | Timeouts |
| --- | --- | --- | --- | --- | --- | --- |
| Fixed-50 | 444.5 | 133,265 | 444.2 | 79 (0.059%) | 43.90 | 0 |
| Global Budget-30 | 347.3 | 104,174 | 347.2 | 25 (0.024%) | 3.18 | 0 |

Fixed-50 reached 726.3 completed requests/s in the sweep. At its highest offered rate (1045.8), it completed 646.4 per second and dropped 37.83% of scheduled arrivals. Global Budget-30 reached 704.1 completed requests/s in the sweep. At its highest offered rate (1157.8), it completed 704.1 per second and dropped 38.86% of scheduled arrivals. The sweep scheduled **235,242** arrivals, completed **208,160**, and dropped **27,082** before admission. The two sustained runs completed **237,439** of **237,543** arrivals. The loss and queue latency characterize the bounded 32-client setup, including pre-HTTP admission. Response p95 excludes client queueing. Its percentile cannot be added to the separately reported queue percentile. Intermittent drops at lower rates mean there is no single guaranteed no-drop threshold. The 300-second tests record every drop and completion. Admitted requests incurred no benchmark error or timeout. [Offered summary](scalability/offered_summary.csv) · [Sustained summary](scalability/sustained_summary.csv) · [30-second windows](scalability/sustained_windows.csv)

### Storage cardinality

The audited original served 12,909 histories and occupied 153,780,948 bytes. In a separate private namespace we rebuilt 1× through 10× snapshots using the original mapped token sequences and INT8 centroids. Each replica uses unique synthetic keys, and expansion reproduces the exact original history-length distribution. The 1× build is a controlled rebuild, while the original stays immutable. Every build passed SQLite structural checks, counts, signed reopen and Bloom verification. Sampled exact lookups returned the same ordered tokens as their original sources. Cloned keys are longer, so byte amplification includes key representation as well as cardinality.

Each storage configuration used 256 requests, three repeats, eight workers, and Fixed-50 or Full-2048. Fixed workloads reused the original 256 keys. Spanning workloads spread the same 256 examples across replica ranges. Lookup latency is a sequential warm native SQLite measurement, while p95 and throughput are measured over Docker HTTP. Physical I/O counters and cold-cache conditions were unavailable.

| Scale | Histories | Token rows | Snapshot MiB | Build/verify (s) | Native spanning Fixed-50 p95 (ms) | Docker Fixed-50 p95 fixed / spanning (ms) | Docker Full-2048 p95 spanning (ms) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1× | 12,909 | 7,343,971 | 145.8 | 1.6 | 0.119 | 48.40 / 48.11 | 54.27 |
| 2× | 25,818 | 14,687,942 | 389.8 | 6.8 | 0.119 | 48.00 / 48.02 | 59.02 |
| 5× | 64,545 | 36,719,855 | 1128.5 | 20.1 | 0.122 | 47.97 / 47.99 | 54.29 |
| 10× | 129,090 | 73,439,710 | 2358.2 | 44.8 | 0.122 | 48.05 / 48.89 | 51.35 |

The 10× snapshot held **129,090 histories** and **73,439,710 token rows**. Spanning Fixed-50 native lookup median trial p95 was 0.119 ms at 1× and 0.122 ms at 10×. Corresponding Docker throughput was 181.4 and 181.8 requests/s. Peak sampled container memory was 754 MiB in the 10× Fixed-50 spanning case. These warm, small-working-set results demonstrate lookup and serving over the larger keyspace. They do not establish I/O behavior when the entire database is actively accessed. [Storage build, latency, throughput and memory](scalability/storage_summary.csv)

### Execution integrity and conclusion

The remaining **25** audit-flagged Cloud direct trials were rerun with the original compatible image manifest, policies, revision sequence, workload, and worker counts. Their **6,400** requests passed, and no new trial window crossed logged sleep. These replacements resolve all audit-flagged rows. The archive retains all **41** originals across both passes and the other environments were preserved. The canonical Cloud suite still totals 80,640 requests, counting each replacement in place of its original. [Second-pass audit](../execution_integrity/second_pass_summary.json) · [Original and replacement archive](../EXECUTION_INTEGRITY.md)

The completed scalability evidence covers four distinct axes on this Mac and the pinned container limits. It does not establish an industrial deployment, a cold-storage workload, a public-cloud SLA or independent users at synthetic scale.

**Vector figures.** [History distribution SVG](figures/history_distribution.svg) · [PDF](figures/history_distribution.pdf) · [Concurrency SVG](figures/final_concurrency.svg) · [PDF](figures/final_concurrency.pdf) · [Offered and sustained load SVG](figures/final_offered_sustained.svg) · [PDF](figures/final_offered_sustained.pdf) · [Storage SVG](figures/final_storage_cardinality.svg) · [PDF](figures/final_storage_cardinality.pdf)

## 2. Quality–Resource Frontier

**Research question.** Which quality–resource compromises survive common constraints, and do the proxies predict measured cost for the optimized implementations?

**Canonical algorithmic setup.** We reused the 125-config frozen comparison and its paired bootstrap draws and interval outputs. The main algorithmic frontier shows the predesignated Fixed-0, Fixed-50, Full, Global, canonical learned, random, semantic and compression references. The separately published extended frontier preserves the full 14-K and 125-configuration experiment. Both maximize AUC and gAUC, minimize log loss, and show read tokens, model tokens, linear MACs, logical bytes, summary payload and the existing normalized resource proxy. Summary payload is compact summary rows × 48 bytes, derived from the compatible INT8 accounting. CPU time and real latency remain distinct measurements.

**Fixed-50 is a strong baseline.** It used 91.32% fewer read tokens than Full with ΔAUC −0.000787. Global q0.9 and Cap-50 are fixed recent-50 assignments under the evaluated conditions. Global's practical distinction is that the same compiler can change caps and expected budgets on request from the operator. Budget-30 mixes K=0 and K=50, with 61.26% assigned K=50 in expectation. Budget-50 mixes K=50 and K=100, with 2.23% assigned K=100. Budget-30 used **94.68% fewer tokens than Full** and 38.72% fewer than Fixed-50, with measured ΔAUC of −0.004251 versus Full.

**Global expands the fixed-only observed set on some axes.** Published Budget-5, 10, 20, 30 and 50 add non-dominated points for AUC versus read tokens when compared with the fixed grid. Once the matching semantic, learned, random and context-free comparators are included, **no distinct published Global point remains non-dominated for AUC versus read tokens, linear MACs or logical bytes**. Budget-20 and Budget-30 do remain non-dominated for log loss versus logical payload. These are empirical point comparisons. Small metric differences do not establish superiority. No-history has higher observed gAUC than Fixed-50 and Full despite its lower pooled AUC. This metric disagreement matters when interpreting frontier membership.

**Learned adaptation did not demonstrate a matched-cost quality advantage.** Each constraint selects validation-feasible options by BCE on the same 2,088 M6 validation examples from held-out validation users. The original Global plans remain as published and are screened against the common constraint. The optimum context-free mixture is computed from the original validation action grid. The extended test-only budgets do not enter validation policy selection. At a 30-token cap, the context-free comparator realized **29.95** test tokens and AUC **0.704638**. The selected M6 learned comparator realized **26.76** tokens and AUC **0.701876**. The paired difference was **−0.00276** (95% CI **[−0.01000, 0.00300]**). The learned policy's mean logical payload was **1,295 bytes**, versus **479 bytes** for the context-free comparator. Summary retrieval raised the normalized cost from **0.608** to **0.907** even though the learned policy read fewer tokens. At a normalized validation cap of 1.0, the selected learned policy realized **0.907** and the comparator **1.010**. The AUC difference was **−0.00510** (95% CI **[−0.01166, 0.00016]**).

The normalized index equally weights read tokens / 50, logical bytes / 800, and linear MACs / 336,096. Logical bytes include modeled or measured summary payload. Linear MACs describe the measured or modeled linear-operation proxy. Selector CPU, full FLOPs, physical I/O, energy and monetary costs are outside that index. Older M4 INT8 timing used the same test cohort in a native single-client service. Its adaptive path spent about **0.055 ms** in selection versus **0.001 ms** for Fixed-50, yet the reported p95 was **1.57 ms** versus **1.60 ms**. Merging raised p95 to **2.03 ms** while shrinking modeled tokens. The net effect of selection overhead therefore depends on the operator and serving path. [Offline frontiers](frontier/offline_pareto.csv) · [Matched budgets](frontier/matched_budget.csv) · [M4 native quality–latency points](frontier/m4_native_quality_latency.csv)

**Full remains a useful unconstrained reference.** It preserves all available context, and a tighter operating limit is justified only if the application accepts the observed uncertainty and cost trade-off. For AUC margins of 0.001, 0.002, 0.005 and 0.010, the minimum-read-token comparable points are Random-50 (48.84), Fixed-32 (31.57), M4 historical adaptive (15.90) and an M6 ExtraTrees operating point (4.67). Each lower confidence bound falls below its proposed margin. These are exploratory thresholds. Full's AUC is also slightly below Fixed-256 and Fixed-512 on this test, with intervals crossing zero for both differences. There is no evidence here that Full is universally preferable or that a lower-resource policy is established as non-inferior. [Quality-margin table](frontier/matched_quality.csv)

### Matched measured system frontier

The new native CPU pilot ran each optimized engine in its own process on the same CPU settings, signed INT8 snapshot, warm-up, 256 test keys, device and one-client HTTP protocol. Every configuration ran three repeats. The M4 measurement uses lazy fused retrieval. M5 uses FastPredictor and shortcuts, and its selected M6 operating point must match the archived per-key actions. Global uses its final policy compiler. No eager or unoptimized sklearn measurement substitutes for an optimized configuration. Quality below was computed from the same 256 HTTP-scored examples. The native CPU counter includes the client and HTTP server in the same process. Docker cgroup CPU measures the recommender container separately. This pilot is small and its paired subset rankings are distinct from the full offline quality estimates.

| Policy | 256-key AUC | p95 (ms) | Requests/s | Selector / storage (ms) | CPU ms/request | Sampled RSS MiB | Summaries/request |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Global Budget-30 | 0.717949 | 0.416 | 2539.9 | 0.022 / 0.100 | 0.372 | 591 | 0.00 |
| Full-2048 | 0.725524 | 1.173 | 1538.1 | 0.022 / 0.189 | 0.664 | 592 | 0.00 |
| Global Budget-50 | 0.718726 | 0.422 | 2526.5 | 0.021 / 0.104 | 0.374 | 591 | 0.00 |
| Fixed-50 | 0.718920 | 0.420 | 2537.4 | 0.021 / 0.103 | 0.373 | 592 | 0.00 |
| M4 Semantic-50 | 0.736014 | 0.624 | 1803.4 | 0.024 / 0.233 | 0.519 | 829 | 18.11 |
| M4 Random-50 | 0.725136 | 0.741 | 1494.0 | 0.022 / 0.346 | 0.630 | 830 | 0.00 |
| M4 lazy fused adaptive | 0.708819 | 0.646 | 1807.6 | 0.057 / 0.218 | 0.515 | 829 | 18.11 |
| M6 ExtraTrees q0.9 cap 50 | 0.701437 | 0.925 | 1250.6 | 0.266 / 0.224 | 0.755 | 830 | 18.11 |
| M5 FastPredictor q0.9 | 0.701437 | 0.913 | 1257.4 | 0.261 / 0.229 | 0.768 | 830 | 18.11 |
| M5 zero-quality shortcut | 0.697747 | 0.411 | 2631.0 | 0.012 / 0.100 | 0.361 | 830 | 0.00 |

Global Budget-30 averaged 0.022 ms in policy selection and 0.100 ms in retrieval. M4 fused adaptive averaged 0.057 and 0.218 ms respectively. The M6 ExtraTrees cap-50 operating point returned 1297 logical bytes/request versus 458 for Global Budget-30. The M5 zero-quality shortcut read 0 summary rows across the matched sample. The historical full-cohort paired comparison and the native sample differ in size. Small native quality gaps are descriptive, while the timing and counter differences reflect the tested retrieval behavior.

For Docker and Cloud, the measured frontier joins the **exact measured workload** to its parity-verified frozen predictions. Native timings remain in their own comparison group. RPC JSON bytes and end-to-end timings are only available in the published controlled network-emulation conditions. No matched contextual RPC results exist. The derived frontier never compares a native CPU point to a Docker point by pooling them. Cgroup or process CPU and memory metrics are compared only where measured. [Measured canonical points](frontier/measured_canonical_points.csv) · [Measured system dominance](frontier/measured_canonical_pareto.csv) · [Native probe summary](scalability/native_matched_summary.csv)

**Vector figures.** [Offline frontier SVG](figures/offline_pareto.svg) · [PDF](figures/offline_pareto.pdf) · [Matched-budget uncertainty SVG](figures/matched_budget_uncertainty.svg) · [PDF](figures/matched_budget_uncertainty.pdf) · [Measured frontier SVG](figures/final_measured_frontier.svg) · [PDF](figures/final_measured_frontier.pdf)

## 3. History Truncation and Policy Comparison

**Research question.** How do quality and cost move when the same original causal histories are shortened, selected or compressed?

**Setup.** The common input is the preceding 24-hour history, strictly before the target timestamp, capped at 2,048. Fixed recent-K uses min(K, available), so all original examples are present at each K. Random-50 selects positions by stable seeded sampling. Semantic selection ranks blocks and selects positions at a given budget. Context-aware adaptive selection chooses an action from request features. Lazy physical retrieval reads only selected ranges after assignment, and it can change storage cost without changing scores. Global compiles operator preferences into a fixed action or mixture and assigns its budget by stable hash. It does not infer per-request history relevance. Pruning, merging and hybrid change the representation after retrieval and are labeled in the historical HTTP resource evidence.

M5 provides all 14 requested recent-K test actions and 12 semantic actions. For fixed recent-K, the effective history is `min(K, available)` per request. All 6,455 examples are retained at each K. The action columns, labels, user groups, evaluation IDs, actual history lengths and M6 cache contract hashes were verified. The M4 INT8 native HTTP artifact shares the snapshot and frozen ranker, uses the same 6,455 ordered IDs and labels, and agrees with M5 on shared Full, recent-50 and semantic-50 scores within the existing `2e-5` parity tolerance. M4 supplies random, historical adaptive, pruning, merging and hybrid results. Its native resource measurements remain explicitly labeled. M4 FP32 and the earlier shared-variable-K checkpoint use different artifacts and remain separate. The cached analysis reused those outcomes. The new serving pilot runs only frozen inference.

M6's contextual variants use varying combinations of history length, embeddings and block summaries. Global uses preferences and validation calibration at compile time and a stable per-key hash for mixtures. It does not estimate per-request relevance to choose K. Across all families the comparison has **125 named configurations** and **97 exact paired-score and aggregate-resource equivalence classes**. Names are retained so an equivalent assignment remains visible in its original policy family.

| Policy | AUC | gAUC | Log loss | Mean read tokens | Mean model tokens | Logical bytes/request | ΔAUC vs Full [95% CI] |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| No history | 0.694793 | 0.587074 | 0.271774 | 0.00 | 0.00 | 0 | −0.013095 [−0.020322, −0.007241] |
| Fixed-32 | 0.706094 | 0.580618 | 0.269272 | 31.57 | 31.57 | 505 | −0.001793 [−0.005151, 0.001800] |
| Fixed-50 / Global q0.9 | 0.707100 | 0.577780 | 0.268726 | 48.84 | 48.84 | 781 | −0.000787 [−0.003615, 0.002125] |
| Full-2048 | 0.707887 | 0.579579 | 0.267994 | 562.83 | 562.83 | 9,005 | 0 |
| Global Budget-30 | 0.703636 | 0.576062 | 0.269333 | 29.93 | 29.93 | 479 | −0.004251 [−0.009217, 0.000729] |
| Global Budget-50 | 0.707184 | 0.578926 | 0.268704 | 49.84 | 49.84 | 797 | −0.000703 [−0.003573, 0.002190] |
| M4 Random-50 | 0.707801 | 0.577036 | 0.268455 | 48.84 | 48.84 | 781 | −0.000086 [−0.001832, 0.001871] |
| M4 token merging | 0.703946 | 0.572194 | 0.268430 | 31.57 | 16.26 | 1,372 | −0.003941 [−0.008453, 0.000296] |

gAUC is request-count-weighted within users who have both labels. Log loss is binary cross-entropy. Intervals are paired, pointwise percentile intervals from **500 user-cluster bootstrap replicates**, seed **42**, across **922 test users**. Comparisons share draws within each analysis, including matched-budget comparisons. Representative cohort policies use the same method within each cohort. These intervals describe sampling variation conditional on the frozen data and policies. They do not account for prior test inspection, temporal split issues, multiple comparisons, choice of mixture assignment seed, or variability in serving repeats. [Unified comparison](policy_comparison/unified_policies.csv) · [Cache provenance](policy_comparison/provenance.json)

### History-length cohorts

The six cohorts from 0–50 through 1025–2048 tokens have **337, 440, 1,309, 1,700, 1,710 and 959 examples**, with **38, 52, 147, 147, 114 and 37 positives**. The Full versus Fixed-50 AUC gap is not monotonic. Fixed-50 has ΔAUC **−0.00528** in 513–1024 (95% CI **[−0.01231, 0.00270]**) and **+0.00211** in 1025–2048 (**[−0.01503, 0.02297]**). The latter cohort has few positive labels.

The selected M6 contextual policy under the 30-token validation cap increases mean read tokens from **16.20** in 0–50 to **37.07** in 1025–2048. That shows length-responsive behavior. The quality pattern varies across cohorts and does not establish that the selector predicts who benefits from extra history. Aggregate native cost counters exist for M4 historical adaptive, pruning, merging and hybrid. Their missing per-request costs and actions remain blank for cohort analysis. [Cohort metrics](policy_comparison/history_cohorts.csv) · [Cohort intervals](policy_comparison/cohort_uncertainty.csv) · [Available action frequencies](policy_comparison/action_distribution.csv)

### Interpretation

The fixed grid covers **0, 1, 5, 10, 16, 20, 32, 50, 64, 100, 128, 256, 512 and 2048**. Fixed-32 used 31.57 tokens and had AUC 0.706094. Fixed-50 remains a strong, simple comparator at 48.84 tokens and AUC 0.707100. Longer histories did not yield a monotonic quality gain by cohort. The original Full policy is appropriate as an unconstrained assessment reference and where all available context is explicitly required. The test cannot establish a universally optimal truncation or confirm non-inferiority for any proposed production margin. The primary constraint comparison remains validation-selected, with actual test mismatches visible. [Matched budget](frontier/matched_budget.csv) · [Exploratory quality margins](frontier/matched_quality.csv)

**Vector figures.** [Fixed-K curves SVG](figures/fixed_k_quality_resources.svg) · [PDF](figures/fixed_k_quality_resources.pdf) · [Policy comparison SVG](figures/unified_policy_comparison.svg) · [PDF](figures/unified_policy_comparison.pdf) · [Cohorts SVG](figures/history_length_cohorts.svg) · [PDF](figures/history_length_cohorts.pdf)
