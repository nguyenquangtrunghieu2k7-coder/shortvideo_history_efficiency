# FIGURE_TABLE_REGISTRY.md — Visual & Tabular Asset Registry

This registry tracks all planned and generated figures and tables, enforces the visual identity and readability contract, and maintains provenance links to verified data artifacts.

## 1. Visual Identity & Style Conventions (Revised in Batch 02)

- **Document prose, cover, headings, captions, hyperlinks, and tables:** Strictly traditional black-and-white academic typography (white pages, black text, black headings without ornamental rules, unobtrusive black links, monochrome `booktabs` tables with no color-filled cells or vertical rules).
- **Scientific plots and technical diagrams (color permitted where it improves information transmission):** White backgrounds, restrained colorblind-friendly palette distinguishable in grayscale via markers, line styles, and direct labels:
  - *Global History Policy (GHP)*: Deep Navy (`#1B365D`), solid line (`-`), circle marker (`o`)
  - *Fixed-K / Fixed-50*: Muted Teal (`#0F766E`), dashed line (`--`), square marker (`s`)
  - *Full History*: Charcoal (`#374151`), dotted line (`:`), diamond marker (`D`)
  - *Learned Adaptive Selection*: Burnt Orange (`#C25E00`), dash-dot line (`-.`), upward triangle (`^`)
  - *Lazy Adaptive Selection*: Slate Purple (`#6D4C9E`), densely dashed, downward triangle (`v`)
  - *Semantic / Random / Compression Baselines*: Muted Olive / Warm Gray, distinct open markers
- **Format & typography:** Vector PDF (`figures/*.pdf`) for LaTeX inclusion, with editable SVG or plotting scripts retained in `figures/source/` or `scripts/`. Embedded fonts, selectable text, white backgrounds, minimum practical label size ≈ 9 pt at A4 print size.
- **Tables:** Native monochrome LaTeX (`booktabs`, `siunitx`, no vertical rules, no color-filled cells). Distinguish measured, calculated, and expected values; include Full History and Fixed-50 references where appropriate.
- **Screenshots:** Permitted **only** in Chapter 8 to show the actual interactive application interface.

---

## 2. Planned Figure Register (Initialized in Batch 00)

| Fig ID | Label | Target Chapter | Type | Source / Generation Plan | Status |
|---|---|---|---|---|---|
| `FIG-01` | `fig:history_distribution` | Ch. 3 | Experimental (Vector PDF) | Regenerate/verify from KuaiRand split audit (`scientific_evaluation/figures/history_distribution.pdf`) | PLANNED |
| `FIG-02` | `fig:ranker_architecture` | Ch. 4 | Illustrative Diagram (Vector PDF) | **Preserved approved concept:** Shared Behavioral Ranker — shared history/candidate item representation (behavioral vectors + learned hashed residuals), user embeddings in candidate-aware two-head attention aggregation, feature interactions feeding 225-feature prediction head. Verify exact layer details against `m4_ranker.py` / `m4_behavior.py`. | PLANNED |
| `FIG-03` | `fig:ghp_serving_architecture` | Ch. 4 | Illustrative Diagram (Vector PDF) | End-to-end Global History Policy compilation, operator reload, sharded SQLite indexed lookup, and shared-ranker serving path (`global_policy.py`, `global_serving.py`, `m3_store.py`) | PLANNED |
| `FIG-04` | `fig:fixed_k_curves` | Ch. 6 | Experimental (Vector PDF) | 14-point Fixed-$K$ quality–resource curves from `unified_policies.csv` | PLANNED |
| `FIG-05` | `fig:offline_pareto_frontier` | Ch. 6 | Experimental (Vector PDF) | Canonical algorithmic quality–resource frontier & matched-budget paired uncertainty (`frontier/`, `unified_policies.csv`) | PLANNED |
| `FIG-06` | `fig:history_cohorts` | Ch. 6 | Experimental (Vector PDF) | History-length cohort stratification (0–50 through 1025–2048) from `policy_comparison/history_cohorts.csv` | PLANNED |
| `FIG-07` | `fig:concurrency_scaling` | Ch. 7 | Experimental (Vector PDF) | Closed-loop concurrency throughput and p95 latency (1–32 workers, Full vs Fixed-50 vs GHP Budget-30) from `scalability/concurrency_summary.csv` | PLANNED |
| `FIG-08` | `fig:offered_sustained_load` | Ch. 7 | Experimental (Vector PDF) | Open-loop offered-load sweep and 300 s sustained stability from `scalability/offered_summary.csv` and `sustained_windows.csv` | PLANNED |
| `FIG-09` | `fig:storage_network_scaling` | Ch. 7 | Experimental (Vector PDF) | 1×–10× storage cardinality scaling and 5-environment network sensitivity (`storage_summary.csv`, `cloud_sensitivity/comparison.csv`) | PLANNED |
| `FIG-10` | `fig:measured_system_frontier` | Ch. 7 | Experimental (Vector PDF) | Matched measured system quality–latency frontier (native CPU & Docker suites kept strictly separate) | PLANNED |
| `FIG-11` | `fig:interactive_dashboard` | Ch. 8 | Interface Screenshot | Actual interactive policy-exploration interface (captured in Chapter 8 batch; no dashboard code changes in Batch 00) | PLANNED |

---

## 3. Planned Table Register (Initialized in Batch 00)

| Tab ID | Label | Target Chapter | Content Summary | Authoritative Data Source | Status |
|---|---|---|---|---|---|
| `TAB-01` | `tab:literature_comparison` | Ch. 2 | **Compact related-work comparison (~0.5 A4 page, 9 rows × 6 cols):** SIM/TWIN/TWIN V2, Make It Long/SequenceO1, TransAct V2, SAR, Rendle & Zhang (2023), LAIN, DP-Rec, RecPipe/ESP, and GHP + Shared Ranker across mechanism, budget granularity, retraining-free budget change, retrieval vs. reduction order, and system evaluation | `LITERATURE_MATRIX.md` (§5), `RESEARCH_GAP_DRAFT.md` (§3.4), `references.bib` | DESIGNED (Batch 01) |
| `TAB-02` | `tab:dataset_splits` | Ch. 3 | KuaiRand-1K raw counts, eligible splits, history-length statistics, and snapshot cardinality | `SCIENTIFIC_EVALUATION.md`, `dataset/split_statistics.csv` | PLANNED |
| `TAB-03` | `tab:ranker_ablation` | Ch. 4 | Shared Behavioral Ranker validation architecture selection & shared vs. specialist comparison | `m4_research_v3/REPORT.md`, `CANONICAL_CONFIGURATIONS.md` | PLANNED |
| `TAB-04` | `tab:policy_taxonomy` | Ch. 4 / Ch. 5 | Approved policy families, mechanisms, summary reads, and implementation mappings | `EVIDENCE_REGISTRY.md`, `CANONICAL_CONFIGURATIONS.md` | PLANNED |
| `TAB-05` | `tab:unified_policy_results` | Ch. 6 | Representative frozen test results (Full, Fixed-32/50, GHP Budget-30/50, Random-50, Semantic-50, Lazy Adaptive, Learned Adaptive, Merging) with 95% paired bootstrap CIs | `policy_comparison/unified_policies.csv`, `SCIENTIFIC_EVALUATION.md` | PLANNED |
| `TAB-06` | `tab:matched_budget_comparison` | Ch. 6 | Validation-selected matched-budget comparison (GHP/context-free vs. Learned Adaptive) and cross-dataset framework summary (KuaiRec, VK-LSVD, WeChat) | `frontier/matched_budget.csv`, `scalability/framework_generalization.json` | PLANNED |
| `TAB-07` | `tab:concurrency_and_network` | Ch. 7 | Closed-loop 1–32 worker throughput/p95, full-test 6,455-example parity, and 5-environment network sensitivity | `scalability/concurrency_summary.csv`, `BENCHMARK_RESULTS.md` | PLANNED |
| `TAB-08` | `tab:storage_and_native_pilot` | Ch. 7 | 1×–10× storage cardinality table and matched native CPU pilot telemetry (kept separate from Docker) | `scalability/storage_summary.csv`, `scalability/native_matched_summary.csv` | PLANNED |
| `TAB-09` | `tab:reproducibility_artifacts` | Ch. 10 | Canonical git revision, artifact hashes, container image digests, and reproduction entrypoints | `CANONICAL_CONFIGURATIONS.md`, `canonical_artifact_hashes.json` | PLANNED |

