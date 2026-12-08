# EVIDENCE_REGISTRY.md — Verified Scientific Evidence & Terminology Registry

- **Authoritative repository:** `~/shortvideo_history_efficiency`
- **Canonical release branch:** `release/global-policy-v1-clean`
- **Verified evidence revision:** `8561ac6790066b39171c30f026ad4118644eda8d`
- **Audit status (Batch 00):** All 18 authoritative source artifacts verified present at commit `8561ac6790066b39171c30f026ad4118644eda8d`. All seeded metrics cross-checked against committed reports and `unified_policies.csv` with **zero discrepancies**.

---

## 1. Terminology-to-Implementation Mapping

| Approved Report Term | Internal Repository Identifier(s) | Primary Source Module(s) | Role in Report |
|---|---|---|---|
| **Shared Behavioral Ranker** | `M4 Behavior` (`behavior`, epoch 1) | `src/integration/m4_ranker.py`, `src/integration/m4_behavior.py` | Frozen shared variable-budget scoring backbone |
| **Full History** | `full`, `recent_2048`, `fixed_2048` | `src/integration/global_serving.py`, `src/integration/m3_store.py` | Unconstrained upper-context reference ($K = 2048$) |
| **Fixed-K** (e.g., Fixed-50) | `recent_<K>`, `fixed_<K>` (14-point grid) | `src/integration/global_serving.py`, `src/integration/m3_store.py` | Simple truncation baseline ($K_{\mathrm{eff}} = \min(K, N)$) |
| **Random Selection** | `random50` (`M4 Random-50`) | `src/integration/m3_product.py` | Deterministic seeded sampling baseline |
| **Semantic Selection** | `semantic_<K>` (`M4 Semantic-50`, M5 semantic actions) | `src/integration/m3_product.py`, `src/integration/m3_store.py` | Block-summary semantic selection baseline |
| **Lazy Adaptive Selection** | `M4 adaptive` (INT8 lazy fused Ridge selector) | `src/integration/m3_product.py` | Historical lazy adaptive comparator and optimization ablation |
| **Learned Adaptive Selection** | `M5` ExtraTrees (`FastPredictor`, shortcuts) & `M6` winner (`m5_extra_trees`) | `src/integration/m5_selector.py`, `src/integration/m5_fast_predictor.py` | Strong preference-conditioned contextual comparator |
| **Global History Policy (GHP)** | `Global Policy v1` (`global_budget_*`, `global_q*`, `cap*`) | `src/integration/global_policy.py`, `src/integration/global_serving.py` | **Central proposed method** (compiled fixed or deterministic two-budget hash mixture; zero summary reads, one indexed lookup) |

---

## 2. Authoritative Source Artifact Index

All paths are relative to `~/shortvideo_history_efficiency` at revision `8561ac6790066b39171c30f026ad4118644eda8d`:

### Scientific & Benchmark Reports
- `reports/global_release_v1/scientific_evaluation/SCIENTIFIC_EVALUATION.md` — Verified present
- `reports/global_release_v1/scientific_evaluation/CANONICAL_CONFIGURATIONS.md` — Verified present
- `reports/global_release_v1/scientific_evaluation/COVERAGE.md` — Verified present
- `reports/global_release_v1/scientific_evaluation/scalability/verified_measurements.json` — Verified present
- `reports/global_release_v1/scientific_evaluation/policy_comparison/unified_policies.csv` — Verified present (125 policy rows)
- `reports/global_release_v1/scientific_evaluation/frontier/` — Verified present
- `reports/global_release_v1/scientific_evaluation/figures/` — Verified present
- `reports/global_release_v1/BENCHMARK_RESULTS.md` — Verified present
- `reports/m4_research_v3/REPORT.md` — Verified present
- `reports/m5_release_v1/REPORT.md` — Verified present

### Implementation Source Modules
- `src/integration/m4_ranker.py` — Verified present
- `src/integration/m4_behavior.py` — Verified present
- `src/integration/m3_store.py` — Verified present
- `src/integration/m3_product.py` — Verified present
- `src/integration/m5_fast_predictor.py` — Verified present
- `src/integration/m5_selector.py` — Verified present
- `src/integration/global_policy.py` — Verified present
- `src/integration/global_serving.py` — Verified present

---

## 3. Registered Scientific Claims (Seeded & Cross-Checked in Batch 00)

### 3.1 Dataset & History Construction

| Claim ID | Artifact & Revision | Experimental Configuration | Metric & Denominator | Numerical Result | Supported Interpretation | Scientific Scope / Caveats |
|---|---|---|---|---|---|---|
| `EV-DATA-01` | `SCIENTIFIC_EVALUATION.md` (`8561ac6`) | KuaiRand-1K raw interaction logs (2022-04-07 to 2022-05-08 UTC) | Counts across raw logs | 11,756,073 raw interactions; 1,000 distinct users; 4,371,868 distinct items; 1,868,274 frozen vocabulary items (excl. padding index 0); 0 OOV in eligible evaluation set | Establishes raw log scale and frozen vocabulary coverage | Raw interaction counts are distinct from eligible labeled examples and stored snapshot rows |
| `EV-DATA-02` | `SCIENTIFIC_EVALUATION.md` (`8561ac6`) | Eligible `long_view` examples from random log (1 duplicate key removed); consumed splits | Example counts & history lengths (`[t-24h, t)`, cap 2,048) | 43,027 eligible total (30,118 train / 6,454 val / 6,455 test); test history length mean = 562.832223, median = 411, max = 2,048 | Defines the exact frozen evaluation cohort and heavy-tailed history-length distribution | Quality on this split is exploratory due to the temporal split-key discrepancy (open for targeted verification in a later batch) |
| `EV-DATA-03` | `SCIENTIFIC_EVALUATION.md` (`8561ac6`) | Independent causal reconstruction of all 43,027 histories from standard logs | Exact sequence & length match rate across 43,027 examples | 43,027 / 43,027 matched; 216,223 exact target-timestamp interactions excluded by strict upper bound `[t-24h, t)` | Verifies causal input history construction contract | Establishes causal history input construction only; does **not** by itself establish point-in-time validity of split membership |
| `EV-DATA-04` | `data/raw/KuaiRand-1K/README.md` (line 182), `data/processed/splits/KFull/test.parquet` (read-only verified Batch 04) | Official KuaiRand-1K `long_view` definition & chronological test 6-cohort history-length distribution ($N_{\mathrm{test}} = 6{,}455$, $515$ positives) | Binary label rule; cohort counts & spread | `long_view = 1` iff `play_duration >= video_duration` when `video_duration <= 18s`, else `play_duration >= 18s`. Chronological test cohorts: `0–50`: 384 (52 pos), `51–100`: 404 (46), `101–256`: 1,400 (153), `257–512`: 1,537 (129), `513–1024`: 1,530 (91), `1025–2048`: 1,200 (44); mean = 598.69, median = 405.0, pop SD = 549.37, p90 = 1,395.8, p95 = p99 = 2,048.0, empty = 21 (0.33%), at cap = 362 (5.61%) | Grounds official target definition and direct visual comparison of retrospective vs. chronological test length strata | Chronological cohort stats are reported separately from canonical retrospective cohort stats (`mean = 562.83`, `SD = 498.35`, `p95 = 1,804.5`, `8` empty, `227` at cap) |

### 3.2 Canonical Ranker & Components

| Claim ID | Artifact & Revision | Experimental Configuration | Metric & Denominator | Numerical Result | Supported Interpretation | Scientific Scope / Caveats |
|---|---|---|---|---|---|---|
| `EV-RANK-01` | `CANONICAL_CONFIGURATIONS.md`, `m4_research_v3/REPORT.md` (`8561ac6`) | Shared variable-budget ranker architecture selection on validation across 7 predeclared operations | Mean validation AUC across 7 operations | Residual-only: 0.724048; Behavior: 0.728833; Behavior+Distill: 0.728833 (Behavior retained at epoch 1) | Behavioral co-occurrence representations improved validation selection score over residual-only; Behavior was retained by ordered selection | Do not claim distillation universally offers no benefit; applies to this training protocol |
| `EV-RANK-02` | `m4_ranker.py`, `m4_behavior.py`, `m4_train.py`, `m3_product.py`, `global_serving.py`, `m5_selector.py`, `m4_research_v3/config.json` (`8561ac6`; verified Batch 05B/06) | Exact Shared Behavioral Ranker, storage, training config, and accounting implementation | Layer dimensions, hashes, training args, and linear MACs | Additive item rep $\mathbf{e}_i = \mathbf{b}_i + \mathbf{r}_{h(i)}$ ($d=32$, 32,768 residual rows, $h(i)=1+((i-1)\bmod 32767)$); user table $4{,}096 \times 32$; valid length $L_{\mathrm{val}}$, tensor length $T=\max(L_{\mathrm{val}},1)$, 129-D token feature $\to$ `Linear(129,48)->GELU->Linear(48,2)` clipped `[-20,20]`, denom floor `1e-8`; 225-D head $\to$ `Linear(225,96)->LN->GELU->Dropout(0.25)->Linear(96,1)`; linear MACs $= 21{,}696 + 6{,}288\max(\Keff,1)$ (`27,984` at $K=0$, `336,096` at Fixed-50); `m4_train.py` CLI defaults `epochs=12, batch=32, patience=3, seed=42`, whereas executed canonical `m4_release.py` ran `epochs=10` (stopped ep. 4, best ep. 1) | Directly verifies every architectural equation, byte formula, executed training config, and linear-MAC constant in Chapters 4--5 and Appendices B & D | Recent-mode linear MACs count `nn.Linear` forward hooks only (excluding embedding lookups, additions, normalizations, activations, pooling, selector CPU, storage, network, and extra prune/merge gates) |
| `EV-GHP-01` | `global_policy.py`, `reports/global_release_v1/calibration.json`, `compiled_plans.json` (`8561ac6`; verified Batch 05B/06) | Canonical GHP compiler over 8-action grid `{0,1,5,10,20,50,100,2048}` calibrated on 4,366 user-grouped val-fit requests (2,088 remaining) | Validation calibration & compiled Budget-30 / q0.9 plans | Lower convex envelope vertices: `K={0,50,100,2048}` (`K={1,5,10,20}` lie strictly above the lower convex envelope and are dominated by feasible mixtures, e.g., Fixed-20 is not Pareto-dominated by Fixed-0 or Fixed-50 individually but is dominated by their feasible mixture); Budget-30 ($\alpha=1$): $(k_a,k_b)=(0,50)$, $p_{50}=30/48.975034=0.612557$, expected val tokens `30.0`, expected val BCE `0.282325`; `q0.9` selects fixed `K=50` ($J=0.190146$); deterministic assignment via SHA-256(`"global-v1:"+key`) uint64 $< \lfloor p_b 2^{64}\rfloor$ | Verifies exact GHP compilation geometry, existence of an optimal extreme point with $\le 2$ budgets (for 1 avg. constraint), and worked calibration example | Offline validation calibration evidence only (not test performance or latency guarantee); hash-mixture expectation assumes approx. uniform label-independent key hashing |
| `EV-COMP-01` | `CANONICAL_CONFIGURATIONS.md` (`8561ac6`) | Canonical serving & selector stack | Component inventory & validation selection | 8 signed sharded SQLite files (`b69bcdb96caf49bab627a1ce580c002c`), INT8 summaries where needed; M5 ExtraTrees + `FastPredictor` + zero-quality/zero-cap shortcut; recovered M6 winner is `m5_extra_trees` (same serving architecture); Global uses 1 indexed lookup and 0 summary reads | Establishes final canonical stack and clarifies M6 winner identity | Global compiles preferences offline/at update time into fixed or hash-mixture actions; no per-request learned contextual inference |

### 3.3 History Policy & Quality–Resource Evaluation

| Claim ID | Artifact & Revision | Experimental Configuration | Metric & Denominator | Numerical Result | Supported Interpretation | Scientific Scope / Caveats |
|---|---|---|---|---|---|---|
| `EV-POL-01` | `SCIENTIFIC_EVALUATION.md`, `unified_policies.csv` (`8561ac6`) | Unified frozen test evaluation (6,455 examples, 922 users); 14 fixed-$K$ grid `{0, 1, 5, 10, 16, 20, 32, 50, 64, 100, 128, 256, 512, 2048}` | Scope & statistical design | 125 named policies, 97 exact paired-score & aggregate-resource equivalence classes; 500 paired user-cluster bootstrap replicates (seed 42, 95% CI) | Comprehensive controlled policy comparison on shared ranker and snapshot | Pointwise CIs conditional on frozen cohort; do not adjust for prior test inspection, multiple testing, or split overlap |
| `EV-POL-02` | `unified_policies.csv` (`8561ac6`) | Frozen test cohort (6,455 examples): **Full History** (`recent_2048`) | AUC, mean read tokens, mean linear MACs, logical bytes | AUC = 0.707887093; read tokens = 562.832223; linear MACs = 3,560,792.812; logical bytes = 9,005.32 | Unconstrained context reference | Exploratory frozen split; linear MACs exclude non-linear ops |
| `EV-POL-03` | `unified_policies.csv` (`8561ac6`) | Frozen test cohort (6,455 examples): **Fixed-50** (`recent_50`) / **Global q0.9** (`global_q0.9`) | AUC, mean read tokens, mean linear MACs, ΔAUC vs Full | AUC = 0.707099646; read tokens = 48.838575 (−91.32% vs Full); linear MACs = 328,800.751; ΔAUC = −0.000787 (95% CI [−0.003615, 0.002125]) | Strong low-cost baseline; Global `q0.9` selects equivalent actions on KuaiRand | Does not formally establish non-inferiority margin |
| `EV-POL-04` | `unified_policies.csv`, `SCIENTIFIC_EVALUATION.md` (`8561ac6`) | Frozen test cohort (6,455 examples): **Global Budget-30** (`global_budget_30`, deterministic $K=0$/$K=50$ mixture) | AUC, mean read tokens, mean linear MACs, ΔAUC vs Full | AUC = 0.703636019; read tokens = 29.926569 (−94.68% vs Full); linear MACs = 212,309.585; ΔAUC = −0.004251 (95% CI [−0.009217, 0.000729]) | Demonstrates substantial read-token and linear-MAC reduction with compact observed AUC gap | Exploratory frozen cohort; deterministic hash mixture trades small AUC gap for lower expected retrieval |
| `EV-POL-05` | `unified_policies.csv` (`8561ac6`) | Frozen test cohort (6,455 examples): **Global Budget-50** (`global_budget_50`, deterministic $K=50$/$K=100$ mixture) | AUC, mean read tokens, mean linear MACs, ΔAUC vs Full | AUC = 0.707183632; read tokens = 49.842912; linear MACs = 335,116.027; ΔAUC = −0.000703 (95% CI [−0.003573, 0.002190]) | Matches expected 50-token budget closely with quality near Full History | Same exploratory frozen cohort scope |
| `EV-POL-06` | `unified_policies.csv`, `m4_research_v3/REPORT.md` (`8561ac6`) | Frozen test cohort (6,455 examples): **Optimized Lazy Adaptive** (`m4_adaptive`, INT8 fused Ridge) | AUC, mean read tokens, mean linear MACs, logical bytes | AUC = 0.703051907; read tokens = 15.897909; linear MACs = 121,669.842; logical bytes = 1,121.05 (includes compact summaries) | Low token count but carries summary retrieval overhead in logical bytes | Summary reads increase logical payload relative to summary-free recent policies |

### 3.4 Retrieval & Selector Optimization Evidence

| Claim ID | Artifact & Revision | Experimental Configuration | Metric & Denominator | Numerical Result | Supported Interpretation | Scientific Scope / Caveats |
|---|---|---|---|---|---|---|
| `EV-OPT-01` | `m4_research_v3/REPORT.md` (`8561ac6`) | Historical matched INT8 native single-client HTTP ablation (6,455 test examples) | Read tokens, AUC, p95 latency, mean selector time | Eager vs Lazy: 562.832223 vs 15.897909 read tokens; identical AUC = 0.703052; p95 = 1.847575 ms vs 1.572406 ms; pipeline vs fused selector = 0.158412 ms vs 0.055217 ms | Isolates benefits of lazy physical retrieval and fused linear selector arithmetic | Native single-client HTTP conditions only; **do not** transfer timings directly to Docker runtime |

### 3.5 Scalability, Concurrency, and Network Sensitivity

| Claim ID | Artifact & Revision | Experimental Configuration | Metric & Denominator | Numerical Result | Supported Interpretation | Scientific Scope / Caveats |
|---|---|---|---|---|---|---|
| `EV-SCALE-01` | `SCIENTIFIC_EVALUATION.md`, `BENCHMARK_RESULTS.md`, `verified_measurements.json` (`8561ac6`) | Host: Mac16,8 (12 logical CPUs, 24 GiB RAM), Linux ARM64 Docker; recommender container: 2 CPUs, 6 GiB RAM | Suite scale, errors, parity | Full Docker (41,472) + Full Cloud Sensitivity (80,640) = 122,112 measured HTTP requests across 5 controlled storage environments; 0 errors; max score delta ≈ 1.19e−7 (tolerance 2e−5) | Verifies serving correctness, parity, and error-free execution across environments | Single-host container lab with controlled network emulation; replayed 256-request set is not 122,112 independent examples |
| `EV-SCALE-02` | `SCIENTIFIC_EVALUATION.md` (`8561ac6`) | Full-test diversity replay: 6,455 unique frozen test examples × 4 policies, 8 workers, Docker (2 CPUs / 6 GiB) | Measured requests, parity, lookups | 25,820 successful measured requests; 1 indexed lookup and 0 summary reads per request; max delta ≤ 1.49e−7 | Confirms serving behavior and parity across the full distinct test cohort | Reuses the same frozen test set and checkpoint |
| `EV-SCALE-03` | `SCIENTIFIC_EVALUATION.md` (`8561ac6`) | Matched closed-loop concurrency sweep (256-example workload, 3 repeats, 1–32 workers, Docker 2 CPUs / 6 GiB) | Median trial throughput (req/s) | Workers [1, 4, 8, 16, 32] — Full History: [19.6, 88.2, 177.5, 196.1, 56.5]; Fixed-50: [20.2, 81.6, 179.6, 348.0, 522.9]; Global Budget-30: [20.3, 81.1, 179.8, 352.5, 578.9] | Bounded-history policies scale through 32 workers whereas Full History saturates and degrades past 16 workers under 2-CPU container limits | Single-host 2-CPU Docker configuration; instrumentation does not separate lock vs. filesystem vs. scheduler causality |
| `EV-SCALE-04` | `SCIENTIFIC_EVALUATION.md` (`8561ac6`) | Matched closed-loop concurrency at 32 workers (Docker 2 CPUs / 6 GiB) | Median trial p95 latency (ms) | Full History: 1,430.6 ms; Fixed-50: 74.0 ms; Global Budget-30: 70.1 ms | Truncated/Global policies avoid severe tail-latency collapse under concurrency | Same single-host container scope |
| `EV-SCALE-05` | `SCIENTIFIC_EVALUATION.md` (`8561ac6`) | Open-loop offered-load sweep (32 workers, 64-slot FIFO) & 300 s sustained runs | Scheduled/completed arrivals, drops, timeouts | Sweep: 235,242 scheduled, 208,160 completed, 27,082 pre-admission drops (0 admitted timeouts/errors); Sustained 300 s: Fixed-50 (444.5 req/s offered, 133,265 completed, 0.059% dropped, p95 resp 43.90 ms); Global Budget-30 (347.3 req/s offered, 104,174 completed, 0.024% dropped, p95 resp 3.18 ms) | Characterizes saturation, queue-drop behavior, and 300 s stability | Never sum offered arrivals with completed counts or add queue p95 to response p95 |
| `EV-SCALE-06` | `BENCHMARK_RESULTS.md` (`8561ac6`) | 5-environment controlled storage network sensitivity (8 workers, Docker RPC lab) | 8-worker median p95 & RPC JSON body bytes | Under `remote_constrained` (10 ms / 10 Mbps): Fixed-50 p95 = 62.87 ms (921 RPC bytes), Full-2048 p95 = 77.99 ms (7,816 RPC bytes), Budget-30 p95 = 58.12 ms | Bounded history limits network payload and latency sensitivity under constrained remote storage links | Controlled local Docker RPC lab; remote storage runs in separate container |

### 3.6 Storage Scalability

| Claim ID | Artifact & Revision | Experimental Configuration | Metric & Denominator | Numerical Result | Supported Interpretation | Scientific Scope / Caveats |
|---|---|---|---|---|---|---|
| `EV-STOR-01` | `SCIENTIFIC_EVALUATION.md` (`8561ac6`) | Original immutable signed snapshot (8 SQLite shards + Bloom sidecars + manifest) | Stored cardinality & byte footprint | 12,909 histories; 7,343,971 history-token rows; 235,529 compact summary rows; 153,780,948 bytes total (~146.66 MiB) | Documents exact shipped storage layout and compactness | Stored rows represent validation+test snapshot |
| `EV-STOR-02` | `SCIENTIFIC_EVALUATION.md` (`8561ac6`) | Isolated synthetic storage expansion (1× rebuild vs 10× replica keyspace, warm native indexed lookup) | Scale & warm spanning Fixed-50 lookup p95 | 10× snapshot: 129,090 histories, 73,439,710 token rows, ~2,358.2 MiB; native Fixed-50 spanning p95: 0.119 ms (1× rebuild) vs 0.122 ms (10×) | Indexed B-tree lookup latency remains nearly flat across 10× keyspace expansion under warm sampled working sets | Synthetic replicas (not independent real users); warm-cache small working set; physical disk I/O and cold-cache behavior unmeasured |

### 3.7 Cross-Dataset Framework Evaluation

| Claim ID | Artifact & Revision | Experimental Configuration | Metric & Denominator | Numerical Result | Supported Interpretation | Scientific Scope / Caveats |
|---|---|---|---|---|---|---|
| `EV-XDATA-01` | `SCIENTIFIC_EVALUATION.md`, `scalability/framework_generalization.json` (`8561ac6`), `kuairec_adapter.py` (`678188c`) | Dataset-specific Behavior ranker (`epochs=12, batch=32, seed=42`), vocabulary, and calibration across KuaiRand-1K, KuaiRec 2.0 (`watch_ratio > 2.0`), VK-LSVD (`up0.001_ip0.001` wks 20--25, `>=10s`), and WeChat D2Co (days 1--14, `>=0.8`); 6,455 test examples & 7,680 native Global HTTP reqs/external dataset | Full / Fixed-50 / Global q0.9 / ExtraTrees q0.9 AUC | KuaiRec: 0.588628 / 0.577472 / 0.576702 / 0.587118; VK-LSVD: 0.616639 / 0.601945 / 0.601945 / 0.615770; WeChat: 0.604149 / 0.598923 / 0.598923 / 0.596663 | Demonstrates framework portability across short-video datasets while showing policy rankings vary by dataset | Dataset-specific training and distinct labels/exposures; **not** zero-shot transfer of a frozen KuaiRand checkpoint; native HTTP tests Global serving only |

### 3.8 Literature-Supported Dataset Provenance & Evaluation Boundaries (Added in Batch 01)

| Claim ID | Artifact & Citation | Scope / Context | Verified Primary Provenance | Supported Interpretation | Scientific Scope / Caveats |
|---|---|---|---|---|---|
| `EV-LIT-01` | `framework_generalization.json` (`8561ac6`), `gao2022kuairand`, `gao2022kuairec`, `poslavsky2026vklsvd`, `zhao2023d2co` | Dataset provenance across all 4 evaluated short-video benchmarks | KuaiRand-1K (`10.1145/3511808.3557624`, CIKM '22); KuaiRec 2.0 big matrix (`10.1145/3511808.3557220`, CIKM '22); VK-LSVD `up0.001_ip0.001` weeks 20–25 (`10.1145/3774904.3792933`, WWW '26); WeChat D2Co days 1–14 (`10.1145/3604915.3608797`, RecSys '23 — preprocessed WeChat Channels / Big Data Challenge exposure logs, not an independent platform name) | Grounds dataset naming, label definitions, and exposure differences across benchmarks | Do not treat `D2Co` as an independent platform dataset or equate exposure/label protocols across benchmarks |
| `EV-LIT-02` | `SCIENTIFIC_EVALUATION.md` (`8561ac6`), `ji2023leakage`, `sun2023evaluation` | Temporal offline evaluation integrity | `ji2023leakage` (`10.1145/3569930`, ACM TOIS '23) and `sun2023evaluation` (`10.1145/3539618.3591931`, SIGIR '23) establish that global-timeline violations and future-interaction overlap can distort offline model comparisons | Provides authoritative methodological grounding for distinguishing legitimate user/window overlap from temporal split-membership leakage | Targeted audit and final interpretation of the KuaiRand split-key discrepancy remain scheduled for Batch 02; do not finalize validity conclusions in Batch 01 |

### 3.9 Corrected Strict-Chronological KuaiRand Evaluation Cohort (Added in Batch 02 — Separate Cohort)

*Provenance:* Isolated branch `experiment/chronological-validation-v1`, commit `891dc1cf6caf652a2b52569172499dee8f720922`, directory `reports/experiments/chronological_validation_v1/`. **Do not pool quality metrics from this cohort with canonical Docker/Cloud serving timings from `8561ac6`.**

| Claim ID | Artifact & Revision | Experimental Configuration | Metric & Denominator | Numerical Result | Supported Interpretation | Scientific Scope / Caveats |
|---|---|---|---|---|---|---|
| `EV-CHRONO-01` | `EVALUATION_INTEGRITY.md`, `dataset_audit.json` (`8561ac6`) | Event-identity join on `(user_id, video_id, time_ms)` between legacy split parquets and Phase 7 chronological splits | Split agreement & namespace alignment across 43,027 rows | 43,027/43,027 exact event-identity split agreement (30,118 / 6,454 / 6,455), but **0 / 43,027** have `eval_idx == evaluation_id` (`eval_idx` = user-major CSV order; `evaluation_id` = time-major order); `train_baseline.py` joined `eval_idx` to `evaluation_id` | **CONFIRMED** root cause of temporal overlap in canonical consumed splits; canonical offline quality is a retrospective time-overlapping warm-history evaluation | Each individual consumed event's history remains strictly causal (`[t-24h, t)`) and evaluation IDs remain disjoint across splits |
| `EV-CHRONO-02` | `chronological_validation_v1/summary.json` (`891dc1c`) | Strict chronological Phase 7 splits (`train` Apr 22–May 5, `val` May 5–7, `test` May 7–8; +6,177 ms / +7,434 ms gaps) with strictly train-only vocab (`1,460,193` items + `<UNK>`) | OOV rates & validation selection | Test candidate OOV = 76 / 6,455 (1.18%); **test history-token OOV = 2,775,418 / 3,864,518 (71.82%)**; best epoch = 2 (7-condition val AUC = 0.677400; train time = 73.85 s on MPS) | Quantifies high out-of-vocabulary rate of chronological test history tokens relative to the train-only item vocabulary | Absence from the train-only vocabulary does **not** prove all such items were uploaded after the training cutoff; zero test examples or unknown tokens removed; retrospective chronological cohort |
| `EV-CHRONO-03` | `chronological_validation_v1/policy_results.csv` (`891dc1c`) | Corrected chronological test (`6,455` examples, `761` users, `515` positives; 500 user-cluster bootstrap replicates, seed 42): Fixed-$K$ references | AUC, gAUC, Log Loss, mean read tokens, ΔAUC vs. Full [95% CI] | Full (`fixed_2048`): AUC `0.652010`, Log Loss `0.295681`, `598.69` tokens; Fixed-50: AUC `0.656131`, Log Loss `0.297796`, `48.63` tokens, ΔAUC `+0.004121` `[+0.000717, +0.007536]`; No History (`fixed_0`): AUC `0.661667`, Log Loss `0.297220`, ΔAUC `+0.009658` `[+0.003852, +0.016026]` | Full History retains the lowest Fixed-$K$ Log Loss (`0.295681`) while shorter/bounded histories obtain higher AUC on this chronological cohort | Separate checkpoint (`e0c56aa7...`) and cohort from canonical `8561ac6`; cross-cohort differences cannot be causally attributed to OOV alone because membership, vocabulary, and fitted parameters also differ |
| `EV-CHRONO-04` | `chronological_validation_v1/calibration.json`, `policy_results.csv`, `compiled_plans.json` (`891dc1c`) | Corrected chronological test: Global History Policy calibrated on 65% validation users (`457` of `704` val users, `4,219` fit / `2,235` remaining val requests) | Realized tokens, AUC, gAUC, Log Loss, logical bytes | Global Budget-30 ($K\in\{0,50\}$, $p_{50}=0.6158$): `30.08` tokens (−94.98% vs. Full), `481.34` bytes, AUC `0.661133` (`+0.009123`, CI `[+0.003125, +0.016400]`), gAUC `0.614067`, Log Loss `0.295906`; Global Budget-50: `50.11` tokens, AUC `0.656100`; Global `q0.9` / `cap50` = Fixed-50 (`48.63` tokens) | Validation-calibrated GHP budget compilation tracks target token budgets accurately out-of-time without ranker retraining | Realized test tokens remain empirical observations, not unconditional traffic guarantees; remaining val partition not independent of checkpoint selection |
| `EV-CHRONO-05` | `chronological_validation_v1/policy_results.csv` (`891dc1c`) | Corrected chronological test: **offline recalibrated** Learned Adaptive comparator (ExtraTrees over 8 original recent-$K$ actions with compact INT8 block summaries, fit on same 65% validation users) | AUC, gAUC, Log Loss, read tokens, logical bytes | `learned_et_q0.9`: AUC `0.655763`, gAUC `0.588488`, Log Loss `0.292630`, `37.88` tokens, **`1,526.01` logical bytes**; `learned_et_q0.9_cap50`: AUC `0.657515`, Log Loss `0.292866`, `13.37` tokens, **`1,133.96` logical bytes** | Offline summary-retrieval logical-byte overhead persists under strict chronology (3.17× `Global Budget-30` bytes) alongside lower Log Loss | Offline recalibrated comparator only—logical byte accounting (`((n+31)//32)*48` summary bytes) is **not** a newly executed optimized HTTP serving benchmark |

#### Mandatory Chronological Interpretation Boundaries (Author Review — Recorded Batch 03)

1. **Vocabulary absence vs. upload time:** The measured `71.82%` chronological test history-token OOV rate establishes absence from the train-only item vocabulary, **not** that all those items were uploaded after the training cutoff.
2. **No single-cause attribution across cohorts:** Differences between the canonical (`8561ac6`) and corrected chronological (`891dc1c`) cohorts cannot be causally attributed to OOV alone because split membership, vocabulary, and fitted model parameters all differ simultaneously.
3. **Unknown-item (`<UNK>`) representation:** The reserved unknown-item slot has a zero frozen behavioral vector (`weight[<UNK>] = 0`) but still passes through the learned hashed residual embedding (`residual(bucket)`). Never describe its complete item representation as a zero vector.
4. **Offline ExtraTrees comparator scope:** The chronological ExtraTrees policies (`learned_et_q0.9`, `learned_et_q0.9_cap50`) are offline recalibrated comparators; never describe their logical resource accounting as a newly executed optimized HTTP serving benchmark.

---

## 4. Open Verification Items (Scheduled for Later Batches)

1. ~~**Temporal split-key discrepancy (targeted audit):**~~ **RESOLVED in Batch 02 (`CONFIRMED`)** — see `EVALUATION_INTEGRITY.md` and Section 3.9 (`EV-CHRONO-01`..`05`). Both canonical and corrected chronological cohorts are preserved separately with explicit methodological scope.
2. ~~**Exact source-code equations:**~~ **RESOLVED in Batch 05B** — exact equations verified directly against `m4_ranker.py`, `m4_behavior.py`, `m4_train.py`, `m3_store.py`, `m3_product.py`, `m5_selector.py`, `m5_fast_predictor.py`, `global_policy.py`, `global_serving.py`, `calibration.json`, and `compiled_plans.json` (zero discrepancies; see `EV-RANK-02`, `EV-GHP-01`, Chapter 4, and Appendix B).
3. **Matched native CPU pilot details:** Expand registry with exact 256-key native CPU telemetry rows when drafting Chapters 6 and 7.

