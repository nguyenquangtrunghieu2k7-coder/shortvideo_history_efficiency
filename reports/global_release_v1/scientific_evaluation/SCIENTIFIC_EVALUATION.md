# Scientific evaluation of Global Policy v1

This report covers the evidence audit, dataset characterization, and cache-only comparison. All quality estimates are exploratory. The dataset audit found that the frozen ranker consumed non-chronological split memberships, even though the legacy split files contain chronological timestamps. The serving measurements referenced below retain their original workload and integrity qualifications.

| Supervisor requirement | Status in this session |
| --- | --- |
| Dataset and scalability | Dataset, history contract, split membership and 1× storage footprint verified. Existing 1/4/8-worker results are cited. Full-test Global HTTP, higher concurrency, offered load, sustained load and storage expansion are pending. |
| History truncation and policy families | All 14 recent-K actions, semantic actions, original Global policies, M6 frozen contextual choices, and matching M4 INT8 histories compared using 6,455 paired examples. Historical cohort resource values are unavailable for four operators. |
| Quality–resource Pareto frontier | Offline frontiers, matched validation constraints, exploratory AUC tolerances, and paired uncertainty computed. Existing serving frontiers are kept within their measured configurations. |

[Coverage matrix](COVERAGE.md) · [Remaining execution checklist](NEXT_EXPERIMENTS.md)

## Dataset and causal history

The three KuaiRand-1K logs contain **11,756,073 raw interactions**, **1,000 users** and **4,371,868 distinct items**, from **2022-04-07 14:00:03 UTC** through **2022-05-08 15:52:09 UTC**. The 11,713,045 standard interactions supply histories. The random log contains 43,028 interactions. The event builder removes one repeated user/item/timestamp key, leaving **43,027 eligible labeled examples**. The `long_view` rate is 26.21% in the standard logs and 8.42% in the eligible random exposures.

| Frozen split consumed by ranker | Examples | Users | Positive labels | Mean / median history | SD | p90 / p95 / p99 | Max | Empty | At cap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Train | 30,118 | 1,000 | 2,532 (8.41%) | 576.97 / 421 | 503.50 | 1,297 / 1,765 / 2,048 | 2,048 | 74 (0.25%) | 1,031 (3.42%) |
| Validation | 6,454 | 915 | 554 (8.58%) | 574.98 / 415 | 509.80 | 1,308.7 / 1,828.8 / 2,048 | 2,048 | 11 (0.17%) | 236 (3.66%) |
| Test | 6,455 | 922 | 535 (8.29%) | 562.83 / 411 | 498.35 | 1,275 / 1,804.5 / 2,048 | 2,048 | 8 (0.12%) | 227 (3.52%) |
| Combined | 43,027 | 1,000 | 3,621 (8.42%) | 574.55 / 419 | 503.71 | 1,295 / 1,780.7 / 2,048 | 2,048 | 93 (0.22%) | 1,494 (3.47%) |

SD is population SD. We independently reconstructed ordered histories from the two standard logs using the interval `[t − 24 hours, t)` and retained the last 2,048 events at most. All 43,027 sequences and stored lengths matched. There were 216,223 instances of a same-user standard interaction exactly at a target timestamp across reconstructed windows. The strict upper boundary excluded them. There were no observed exact lower-boundary interactions. The reconstruction preserved original CSV ordering within tied historical timestamps. In 1,273 examples the cap cut through a timestamp tie. This establishes the observed input history contract. It does not establish point-in-time validity for every model feature or for split membership.

### Split-key discrepancy

The actual ranker and cache join `eval_idx` from the legacy train/validation/test files to Phase 7 `evaluation_id`. Their stored timestamps disagree with the joined timestamps on **every row**. The joined evaluation IDs are disjoint, but their time ranges overlap. Train shares 922 users with test, of whom 898 have at least one training event at or after their earliest test event. The separate chronological Phase 7 splits have strict temporal order and different membership. Their nominal test set of 6,455 includes **4,385 consumed training IDs**, 935 consumed validation IDs, and 1,135 consumed test IDs. It cannot serve as an unused temporal holdout for this ranker.

The offline comparison uses the **ranker-consumed keyed membership** and the existing scores, with no retrospective reassignment. A fresh, truly prospective result requires a separate frozen evaluation with verified fit and holdout membership. The eight local rolling tests also contain consumed training IDs. Local KuaiRec, VK-LSVD and WeChat artifacts have distinct checkpoint and vocabulary hashes, so direct frozen KuaiRand replay is incompatible. [Split evidence](dataset/dataset_audit.json) · [Holdout inventory](dataset/holdout_audit.json)

### Storage and vocabulary

The shipped validation-plus-test snapshot has **12,909 stored histories**, **7,343,971 token rows**, and **235,529 block summary rows**. The eight SQLite files total **153,759,744 bytes**. Within them, the `meta` key index occupies **225,280 bytes**, and the token and block primary-key B-trees, which also store their rows, occupy **139,202,560** and **14,069,760 bytes**. Bloom sidecars occupy **19,366 bytes**. The snapshot totals **153,780,948 bytes** (~146.66 MiB), including its manifest. The audit verified all SQLite and Bloom checksums and compared every ordered model-index sequence with the corresponding Phase 7 history. The stored manifest has a signature. This read-only analysis did not reauthenticate its HMAC.

The frozen vocabulary contains **1,868,274 items** plus model index zero for padding. The raw log includes 2,503,594 distinct item IDs outside that vocabulary. There were **zero** OOV candidates and history tokens in the eligible evaluation set. These counts distinguish interactions, eligible targets, split examples, physical storage rows and replayed HTTP requests. [Raw data counts](dataset/raw_sources.csv) · [Split statistics](dataset/split_statistics.csv) · [Snapshot bytes by shard](dataset/snapshot_shards.csv)

## Frozen policy comparison

M5 provides all 14 requested recent-K test actions and 12 semantic actions. For fixed recent-K, the effective history is `min(K, available)` per request. All 6,455 examples are retained at each K. The action columns, labels, user groups, evaluation IDs, actual history lengths and M6 cache contract hashes were verified. The M4 INT8 native HTTP artifact shares the snapshot and frozen ranker, uses the same 6,455 ordered IDs and labels, and agrees with M5 on shared Full, recent-50 and semantic-50 scores within the existing `2e-5` parity tolerance. M4 supplies random, historical adaptive, pruning, merging and hybrid results. Its native resource measurements remain explicitly labeled. M4 FP32 and the earlier shared-variable-K checkpoint use different artifacts and remain separate. No inference or training was run for this analysis.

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

## Resource constraints and Pareto frontiers

**Fixed-50 is a strong baseline.** It used 91.32% fewer read tokens than Full with ΔAUC −0.000787. Global q0.9 and Cap-50 are fixed recent-50 assignments under the evaluated conditions. Global's practical distinction is that the same compiler can change caps and expected budgets on request from the operator. Budget-30 mixes K=0 and K=50, with 61.26% assigned K=50 in expectation. Budget-50 mixes K=50 and K=100, with 2.23% assigned K=100. Budget-30 used **94.68% fewer tokens than Full** and 38.72% fewer than Fixed-50, with measured ΔAUC of −0.004251 versus Full.

**Global expands the fixed-only observed set on some axes.** Published Budget-5, 10, 20, 30 and 50 add non-dominated points for AUC versus read tokens when compared with the fixed grid. Once the matching semantic, learned, random and context-free comparators are included, **no distinct published Global point remains non-dominated for AUC versus read tokens, linear MACs or logical bytes**. Budget-20 and Budget-30 do remain non-dominated for log loss versus logical payload. These are empirical point comparisons. Small metric differences do not establish superiority. No-history has higher observed gAUC than Fixed-50 and Full despite its lower pooled AUC. This metric disagreement matters when interpreting frontier membership.

**Learned adaptation did not demonstrate a matched-cost quality advantage.** Each constraint selects validation-feasible options by BCE on the same 2,088 M6 validation examples from held-out validation users. The original Global plans remain as published and are screened against the common constraint. The optimum context-free mixture is computed from the original validation action grid. The extended test-only budgets do not enter validation policy selection. At a 30-token cap, the context-free comparator realized **29.95** test tokens and AUC **0.704638**. The selected M6 learned comparator realized **26.76** tokens and AUC **0.701876**. The paired difference was **−0.00276** (95% CI **[−0.01000, 0.00300]**). The learned policy's mean logical payload was **1,295 bytes**, versus **479 bytes** for the context-free comparator. Summary retrieval raised the normalized cost from **0.608** to **0.907** even though the learned policy read fewer tokens. At a normalized validation cap of 1.0, the selected learned policy realized **0.907** and the comparator **1.010**. The AUC difference was **−0.00510** (95% CI **[−0.01166, 0.00016]**).

The normalized index equally weights read tokens / 50, logical bytes / 800, and linear MACs / 336,096. Logical bytes include modeled or measured summary payload. Linear MACs describe the measured or modeled linear-operation proxy. Selector CPU, full FLOPs, physical I/O, energy and monetary costs are outside that index. Older M4 INT8 timing used the same test cohort in a native single-client service. Its adaptive path spent about **0.055 ms** in selection versus **0.001 ms** for Fixed-50, yet the reported p95 was **1.57 ms** versus **1.60 ms**. Merging raised p95 to **2.03 ms** while shrinking modeled tokens. The net effect of selection overhead therefore depends on the operator and serving path. [Offline frontiers](frontier/offline_pareto.csv) · [Matched budgets](frontier/matched_budget.csv) · [M4 native quality–latency points](frontier/m4_native_quality_latency.csv)

**Full remains a useful unconstrained reference.** It preserves all available context, and a tighter operating limit is justified only if the application accepts the observed uncertainty and cost trade-off. For AUC margins of 0.001, 0.002, 0.005 and 0.010, the minimum-read-token comparable points are Random-50 (48.84), Fixed-32 (31.57), M4 historical adaptive (15.90) and an M6 ExtraTrees operating point (4.67). Each lower confidence bound falls below its proposed margin. These are exploratory thresholds. Full's AUC is also slightly below Fixed-256 and Fixed-512 on this test, with intervals crossing zero for both differences. There is no evidence here that Full is universally preferable or that a lower-resource policy is established as non-inferior. [Quality-margin table](frontier/matched_quality.csv)

## Existing measured scalability evidence

The full Docker and corrected Cloud Sensitivity suites comprise **122,112 measured HTTP requests** with zero errors and a maximum absolute score difference of **1.19×10⁻⁷**. They replay **256 distinct frozen examples** across policies, environments, workers and repeats. The separately recorded quick runs account for 848 additional measurements. Neither total is the number of independent evaluation examples. The prior M4 native comparison exercised all 6,455 examples, while the same diversity on the final Global service remains pending.

The existing Docker Fixed-50 median throughput increased from **20.2** to **80.2** to **181.2 requests/s** at 1, 4 and 8 workers. Corresponding median trial p95 values were **51.65**, **53.79** and **47.83 ms**. This range gives no measurement of saturation above eight workers. System frontiers compare throughput with p95, logical bytes or RPC JSON body bytes within each suite, environment and worker count. They carry the Cloud `local_direct` timing-uncertainty count where applicable. The controlled Cloud lab uses separate Docker storage containers. Its latency and body bytes are specific to the measured workload and link configurations. [Serving efficiency table](frontier/serving_efficiency.csv) · [Docker and Cloud results](../BENCHMARK_RESULTS.md) · [Execution integrity](../EXECUTION_INTEGRITY.md)

## Vector figures and reproduction

| Figure | SVG | PDF |
| --- | --- | --- |
| Split history distributions | [SVG](figures/history_distribution.svg) | [PDF](figures/history_distribution.pdf) |
| Fixed-K quality and resource curves | [SVG](figures/fixed_k_quality_resources.svg) | [PDF](figures/fixed_k_quality_resources.pdf) |
| Representative unified policy comparison | [SVG](figures/unified_policy_comparison.svg) | [PDF](figures/unified_policy_comparison.pdf) |
| Offline Pareto frontiers | [SVG](figures/offline_pareto.svg) | [PDF](figures/offline_pareto.pdf) |
| Matched budgets and uncertainty | [SVG](figures/matched_budget_uncertainty.svg) | [PDF](figures/matched_budget_uncertainty.pdf) |
| History-length cohorts | [SVG](figures/history_length_cohorts.svg) | [PDF](figures/history_length_cohorts.pdf) |
| Existing Docker concurrency and latency | [SVG](figures/docker_existing_concurrency.svg) | [PDF](figures/docker_existing_concurrency.pdf) |

Use the native research environment and existing local artifacts:

```bash
python -m scripts.scientific_dataset
python -m scripts.scientific_policy
python -m scripts.scientific_figures --group all
python -m unittest discover -s tests -p test_scientific_policy.py -v
```

The scripts write aggregate tables only. This session started no serving benchmarks, model inference, storage expansion, training or downloads. The 25 Cloud `local_direct` uncertain trial rows and the dashboard expansion are carried forward to the [execution checklist](NEXT_EXPERIMENTS.md).
