# PROGRESS.md — Technical Report Build & Batch Tracker

## Current Status

- **Completed batches:**
  - Batch 00 — Technical Report Initialization (**APPROVED**, commit `ba0dcbff36a2e5eba9cb68193ff9af13eda23f1e`)
  - Batch 01 — Focused Literature Review and Research Gap (**APPROVED**, commit `14ddc3c0ac36d99dba615c156bae6c905c933d8a`)
  - Batch 02 — Targeted Scientific Integrity Verification and Minimal Academic Layout (**APPROVED**, commit `2418ec4d768978a0ebb825ad63b1d8ccc2070e42`)
  - Batch 03 — Introduction and Theoretical Background (**APPROVED with minor revisions**, commit `1f2c53708a7b0c44996a5dc5307bbce899677bc4`)
  - Batch 04 — Dataset, Evaluation Protocols and Mathematical Problem Formulation (**APPROVED scientifically; refactored in 05A**, commit `e14b636a3706cb1e6d334d45fcf07f3620d03ac9`)
  - Batch 05A — Research-Oriented Report Refactoring and Appendix Organization (**APPROVED**, commit `bd55252139e2f3c05c56c4689fd5d909995eaa8d`)
  - Batch 05B — Proposed Framework and Supporting Algorithmic Derivations (**APPROVED with minor revisions**, commit `c680aa3e631f4e3fb28b17ad34d0825f646e1f5c`)
  - Batch 06 — Experimental Methodology and Targeted Technical Revisions (**APPROVED with minor editorial corrections**, commit `ff2b868e9e31d16b8444fe18a06093f8b1ccf990`)
  - Batch 07 — History Policy and Quality–Resource Evaluation (**APPROVED with minor editorial revisions**, commit `e207cfbee8812dbf5c329c62fd96e24d2ba05997`)
  - Batch 08 — System Performance, Scalability, and Operational Evaluation (**COMPLETE**, awaiting author review)
- **Next batch:** Batch 09 — Chapter 8 (Interactive Visualization), Chapter 9 (Conclusion), Abstract, and Final Editorial Audit *(awaiting explicit author instruction)*
- **Last updated:** 2026-12-09

---

## Workspace & Build Summary

- **Report workspace path:** `~/Documents/ShortVideo-Technical-Report`
- **Canonical research repository (immutable):** `~/shortvideo_history_efficiency` (`release/global-policy-v1-clean`, commit `8561ac6790066b39171c30f026ad4118644eda8d`)
- **Isolated corrective experiment branch (immutable):** `experiment/chronological-validation-v1`, commit `891dc1cf6caf652a2b52569172499dee8f720922`
- **Report Git branch:** `report/technical-report` (`build/main.pdf` tracked)
- **Compilation command:** `cd ~/Documents/ShortVideo-Technical-Report && latexmk`
- **PDF output path:** `~/Documents/ShortVideo-Technical-Report/build/main.pdf`
- **Author-updated page budget (Batch 07):** Main scientific body **~19–21 A4 pages**; complete PDF **~32–34 pages** (up to 35 acceptable; **absolute maximum 35 pages** including front matter, references, and appendices A–E).
- **Current actual compiled PDF page count:** **35 pages** (A4 `595.276 x 841.89 pts`; strictly ≤ 35-page limit; ToC fits cleanly on 1 page at PDF p. 3).

### Actual vs. Planned Page Allocations

| Component | Status | Actual Pages | Planned Pages |
|---|---|---:|---:|
| Front matter (Cover, Abstract, ToC) | Partial (Abstract skeleton) | 3.00 | 3.0 |
| Chapters 1–3 | Completed | 5.00 | 4.88 |
| Chapter 4 — Proposed Framework | Completed | 4.41 | 4.44 |
| Chapter 5 — Experimental Methodology | Completed | 2.20 | 2.17 |
| Chapter 6 — Quality–Resource Evaluation | Completed (Task A revised) | 4.84 | 3.5–4.0 |
| Chapter 7 — System Performance & Scalability | **Completed (Batch 08)** | **4.40** | 4.0–4.5 |
| Chapter 8 — Interactive Visualization | Skeleton (`~0.05` pp. now) | *(planned)* | 0.5–0.75 |
| Chapter 9 — Conclusion | Skeleton (`~0.09` pp. now) | *(planned)* | 0.5–0.75 |
| **Main Body (Ch. 1–7 actual; Ch. 1–9 projected)** | | **20.85 actual (Ch. 1–7)** | **~21.8–22.3 pre-audit** |
| References (24 verified entries) | Completed | 2.00 | ~2.0 |
| Appendix A — Dataset Integrity | Completed | 1.80 | ~1.8 |
| Appendix B — Algorithmic Details | Completed | 2.69 | ~2.6 |
| Appendix C — Extended Experimental Results | Completed (Task A revised) | 2.39 | ~2.0–2.2 |
| Appendix D — System & Reproducibility | **Extended (Batch 08)** | **1.07** | ~1.1–1.3 |
| Appendix E — Supplementary Material | Completed | 0.55 | ~0.8–1.0 |
| **Appendices (A–E actual)** | | **8.50 current** | **~8.5** |
| **Complete PDF (Actual vs. Projected Pre-Audit)** | | **35 actual (now)** | **~35.8 pre-audit (tighten ~1 pp. in Batch 09 to stay ≤ 35)** |

*(Note: Batch 08 prompt's arithmetic sum for Ch. 1–6 read `14.11` due to a typo; the exact Ch. 1–6 sum is `4.88 + 4.44 + 2.17 + 4.62 = 16.11` pp., now `16.45` pp. after Batch 08 Task A and float packing. Because the current PDF is 35 pages with Ch. 8–9 still as 0.14-page skeletons, Batch 09 will need ~0.9–1.2 pages of editorial tightening across Chapters 4–7 and/or Appendices C–E during final audit to keep the final complete PDF strictly ≤ 35 pages without shrinking margins or typography.)*

- **Compilation & verification status:**
  - `latexmk -g`: exit code `0`, **0 errors, 0 LaTeX warnings, 0 overfull/underfull hboxes**
  - `biber`: **0 warnings, 0 errors**, all **24 / 24** bibliography citations resolved cleanly
  - **0 duplicate labels**, embedded CID TrueType fonts verified in all 5 new scalability PDFs (`pdffonts`), visual inspection completed on ToC (p. 3), Chapter 7 (pp. 20–24), and Appendices D–E (pp. 34–35) with zero text or legend overlaps.

---

## Batch 08 Deliverables

### Task A — Targeted Chapter 6 & Appendix C Corrections (A1–A7)
- **A1:** Explicitly anchored Semantic-50 logical payload (`1,648.10` B) as more than double Fixed-50 (`781.42` B) while still well below Full History (`9,005.32` B) in `sections/06_quality_resource.tex`.
- **A2:** Replaced zero-crossing CI equivalence wording with accurate statistical language (*"paired comparisons do not establish a clear AUC difference between shared and specialist checkpoints..."*).
- **A3:** Clarified that GHP eliminates *learned per-request selector inference* while retaining lightweight policy-state checking and deterministic budget assignment.
- **A4:** Replaced continuous-looking `$\alpha \le 0.75$` with the discrete evaluated set `$\alpha \in \{0, 0.25, 0.50, 0.75\}$`.
- **A5:** Corrected external GHP logical payload range to `757–1,600` B (matching WeChat D2Co's `757.27` B).
- **A6:** Replaced *"retrospective warm-history plateau"* with *"retrospective AUC plateau"* in `appendices/C_extended_results.tex`.
- **A7:** Verified Full History reference wording, scoped chronological ExtraTrees lowest Log Loss to *"among the evaluated chronological configurations"*, and scoped summary-free payload advantage to *"at comparable low-to-moderate token budgets"*.

### Task B — Chapter 7 (`sections/07_scalability.tex`, `4.40` pp.)
- **§7.1 Matched Serving Efficiency and Optimization Evidence:** Historical INT8 native ablations (`−97.18%` raw tokens, `−14.89%` p95, `−7.98%` CPU at identical `0.703052` AUC; fused Ridge `0.055` vs. `0.158` ms = `0.349×`); 10-profile matched native CPU pilot (`TAB-SYS-01`; GHP Budget-30 `0.416` ms / `2,539.9` req/s / `−64.54%` p95 / `1.65×` RPS / `−44.00%` CPU vs. Full, alongside adverse/boundary points: learned zero-shortcut `0.411` ms, Semantic-50 `0.7360` 256-key AUC, Learned `q0.9 cap50` `0.925` ms); strictly separated Native CPU & Published Docker 8w frontiers (`FIG-SYS-01`).
- **§7.2 Request Diversity and Closed-Loop Concurrency:** Full-test diversity replay (`6,455` distinct keys × 4 policies = `25,820` reqs, 0 errors, `6,455` lookups, 0 summaries, max delta `≤ 1.49e-7`); extended 1–32w concurrency scaling (`FIG-SYS-02`, `11,520` reqs: at 32w, Budget-30 `578.89` req/s & `70.10` ms p95 vs. Full `56.47` req/s & `1,430.61` ms p95 = `10.25×` RPS & `−95.10%` p95, Fixed-50 `522.91` req/s & `74.03` ms p95, peak mem `0.93–0.96` GB).
- **§7.3 Open-Loop Offered Load and Sustained Operation:** 32w / 64-slot FIFO offered-load sweep (`FIG-SYS-03`, `235,242` offered, `208,160` completed, `27,082` pre-admission drops, 0 admitted HTTP errors; Fixed-50 peak `726.32` vs. Budget-30 `704.12` req/s, drops up to `38.86%`, queue p95 up to `149.7` ms kept strictly separate from response p95); two 300 s sustained runs at policy-specific presaturation rates (`237,439` completed, explicitly not compared as matched-load speed).
- **§7.4 Storage Cardinality Scaling:** Isolated `1×–10×` cloned-key snapshots (`FIG-SYS-04`, rebuilt `1×` `152,838,868` B vs. original `153,780,948` B; up to `2,358.15` MiB / `~2.30` GiB, `129,090` histories, `73,439,710` rows; warm native Fixed-50 lookup `0.119–0.122` ms; Docker 8w Fixed-50 spanning `48.11–48.89` ms vs. Full fixed-placement rising to `68.04` ms at `10×`).
- **§7.5 Controlled Network Sensitivity:** Exact injected per-flow delay formula (`eq:rpc_delay`, verified from `global_cloud_storage.py` lines 78–131); 5-environment 8w comparison (`FIG-SYS-05`, acknowledging non-monotonic low-delay variance; under `remote_constrained` `10 ms / 10 Mbps`, Budget-30 `−91.68%` RPC body, `−25.47%` p95, `+15.32%` throughput vs. Full).
- **§7.6 Operational Validity, RQ4 Synthesis, and Limitations:** `122,112` measured requests across original Docker (`41,472`) + network (`80,640`) with 0 errors and max delta `1.19e-7`; functional gate invariants; concise 5-axis RQ4 synthesis and explicit single-host lab scope limits.

### Task C — Appendix D Extension (`appendices/D_system_reproducibility.tex`)
- Added concise §D.3 (`\label{app:systems_telemetry}`) and non-duplicated 4-row telemetry summary (`TAB-APP-D2`: native stage timings & sampled RSS, full-test diversity p99 & 32w intervals, sustained 300 s counts, isolated build/reopen times & Fixed-50 10 ms/10 Mbps p99).
- Verified `Table D.1` + `Table D.2` fit cleanly together on PDF p. 34 without spilling past Appendix E.

### Vector Figures, Tables & Registries Updated
- `scripts/plotting/generate_scalability_figures.py` reading directly from committed Git revision `8561ac6`.
- `figures/scalability/fig_sys_01_matched_serving.pdf` through `fig_sys_05_network_sensitivity.pdf` (+ editable SVGs in `figures/source/`).
- `tables/scalability/tab_sys_native_matched.tex` (`TAB-SYS-01`) and `tables/scalability/tab_app_systems_telemetry.tex` (`TAB-APP-D2`).
- Updated `EVIDENCE_REGISTRY.md` (`EV-SCALE-06` updated, `EV-SCALE-07` added, Open Item #3 resolved), `FIGURE_TABLE_REGISTRY.md`, `CONTENT_MAP.md`, and `PROGRESS.md`.

---

## Decisions Requiring Author Review

1. **Final page-budget headroom for Batch 09:** Current compiled PDF is **35 pages** (`35/35` max, with Ch. 8–9 still as `0.14`-page skeletons). Confirm preference for reclaiming `~1.0–1.2` pages during Batch 09's final editorial audit (e.g., compacting Appendix C/B spacing or tightening 1–2 figure widths across Chapters 4–7 without shrinking body typography or margins) so the finalized report with Chapters 8–9 and Abstract stays strictly `≤ 35` pages.
2. **Cover page metadata placeholders (`main.tex`):** Still pending from Batch 00.
3. **Next batch authorization:** Confirm approval of Batch 08 and readiness to proceed to **Batch 09 (Chapter 8 — Interactive Visualization, Chapter 9 — Conclusion, Abstract, and Final Audit)**.
