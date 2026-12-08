# PROGRESS.md — Technical Report Build & Batch Tracker

## Current Status

- **Completed batches:**
  - Batch 00 — Technical Report Initialization (**APPROVED**, commit `ba0dcbff36a2e5eba9cb68193ff9af13eda23f1e`)
  - Batch 01 — Focused Literature Review and Research Gap (**APPROVED**, commit `14ddc3c0ac36d99dba615c156bae6c905c933d8a`)
  - Batch 02 — Targeted Scientific Integrity Verification and Minimal Academic Layout (**APPROVED**, commit `2418ec4d768978a0ebb825ad63b1d8ccc2070e42`)
  - Batch 03 — Introduction and Theoretical Background (**APPROVED with minor revisions**, commit `1f2c53708a7b0c44996a5dc5307bbce899677bc4`)
  - Batch 04 — Dataset, Evaluation Protocols and Mathematical Problem Formulation (**APPROVED scientifically; refactoring requested**, commit `e14b636a3706cb1e6d334d45fcf07f3620d03ac9`)
  - Batch 05A — Research-Oriented Report Refactoring and Appendix Organization (**COMPLETE**, awaiting author review)
- **Next batch:** Batch 05B — Proposed Framework (Chapter 4 + Appendix B extensions) *(awaiting explicit author instruction)*
- **Last updated:** 2026-12-08

---

## Workspace & Build Summary

- **Report workspace path:** `~/Documents/ShortVideo-Technical-Report`
- **Canonical research repository (immutable):** `~/shortvideo_history_efficiency` (`release/global-policy-v1-clean`, commit `8561ac6790066b39171c30f026ad4118644eda8d`)
- **Isolated corrective experiment branch (immutable):** `experiment/chronological-validation-v1`, commit `891dc1cf6caf652a2b52569172499dee8f720922`
- **Report Git branch:** `report/technical-report` (`build/main.pdf` tracked)
- **Compilation command:** `cd ~/Documents/ShortVideo-Technical-Report && latexmk`
- **PDF output path:** `~/Documents/ShortVideo-Technical-Report/build/main.pdf`
- **Current total PDF page count:** **17 pages** (A4 `595.276 x 841.89 pts`; front matter = 3 pages [Cover, Abstract skeleton, 1-page ToC], **Chapters 1–3 = ~4.88 pages** [Ch. 1 = 1.00 p. on p. 1; Ch. 2 = ~1.88 pp. across pp. 2–3; Ch. 3 = 2.00 pp. across pp. 4–5], remaining skeleton Ch. 4–9 ≈ 2.2 pp., References ≈ 1.9 pp., Technical Appendices A–E ≈ 4.5 pp. [pp. 10–14])
- **Compilation & verification status:**
  - `latexmk -g`: exit code `0`, **0 errors, 0 LaTeX warnings, 0 overfull/underfull hboxes**
  - `biber`: **0 warnings, 0 errors**, all **24 / 24** bibliography citations resolved cleanly
  - **0 duplicate labels** across `sections/`, `appendices/`, and `tables/`; all `\cref` appendix references render cleanly as `Appendix A`, `Appendix B`, `Appendix E`, `Table A.1`, `Figure A.1`, `Table B.1`, `Table E.1`, `Figure E.1`
  - Extractable text verified (`pdftotext`) and monochrome black-and-white typography verified (`0` non-black RGB operators outside embedded figures/patterns)
  - Visual inspection completed across ToC, Chapters 1–3, and Appendices A–E with zero overlap, clipping, or unnecessary blank pages

---

## Batch 05A Deliverables

### 1. Research-Oriented Hierarchy & Page Reduction (Chapters 1–3)
- **Previous vs. Revised Chapters 1–3 allocation:** Reduced from **~8.6 pages** (Batch 04: Ch. 1 = 1.00 p., Ch. 2 = ~3.85 pp., Ch. 3 = ~3.77 pp.) to **~4.88 pages** (Ch. 1 = 1.00 p., Ch. 2 = ~1.88 pp., Ch. 3 = 2.00 pp.), freeing ~3.7 pages in the main body without shrinking body font, margins, or legibility.
- **Chapter 1 (`sections/01_introduction.tex`, 1.00 p.):** Retained motivation, policy-level adaptation framing, standalone literature-backed research gap, verbatim RQ1–RQ4, and four contributions.
- **Chapter 2 (`sections/02_background.tex`, ~1.88 pp.):** Consolidated to `Background and Related Work` (§2.1–§2.4), retaining scoring & conceptual attention equations (`eq:bg_scoring`, `eq:bg_attention_concept`), history mechanisms & `FIG-BG-02`, resource-accounting distinctions, tie-aware AUC / gAUC / BCE & Pareto dominance (`eq:bg_metrics`), and concise 4-line related-work synthesis.
- **Chapter 3 (`sections/03_dataset_problem.tex`, 2.00 pp.):** Consolidated to §3.1–§3.3, retaining all nine mandatory core elements (KuaiRand-1K identity/rationale, `11,756,073` raw vs. `43,027` eligible, `long_view` definition, causal `[t-24h, t)` 2,048-cap window + Eq. (3.1), `FIG-DATA-01/02`, `43,027/43,027` causal reconstruction statement, external portability datasets, Retrospective vs. Chronological cohorts, confirmed split-key discrepancy summary, `71.82%` chronological history-token OOV finding with all five mandatory interpretation boundaries, and general multi-objective formulation Eq. (3.2) with hard-cap vs. expected-budget contrast).

### 2. Modular Technical Appendices (`appendices/A..E.tex`)
- **`appendices/A_dataset_integrity.tex` (Appendix A):** Relocated complete 6-row split statistics table (`Table A.1`), test percentiles/spread and serving-snapshot cardinality, empirical distribution & OOV figure (`Figure A.1`), exact causal reconstruction counts (`216,223` exact-$t$ occurrences, `1,273` cap ties), complete event-identity audit (`0/43,027` key matches, `898/922` users, `4,385` train IDs in chrono test, `+6,177/+7,434 ms` gaps), and full vocabulary/OOV denominators.
- **`appendices/B_algorithmic_details.tex` (Appendix B):** Relocated monochrome metric-definition table (`Table B.1`) and reserved §B.2 for Batch 05B ranker, policy-compiler, pseudocode, and resource-accounting derivations.
- **`appendices/C_extended_results.tex` (Appendix C):** Reserved skeleton for extended fixed-budget tables, ablations, secondary frontiers, history cohorts, and additional uncertainty estimates.
- **`appendices/D_system_reproducibility.tex` (Appendix D):** Migrated `sections/10_reproducibility.tex` cleanly (removed duplicate from `sections/`, preserved `\label{sec:reproducibility}` alongside `\label{app:system_reproducibility}`).
- **`appendices/E_supplementary_material.tex` (Appendix E):** Relocated extended 9-row related-work comparison table (`Table E.1`), supplementary serving-resource decomposition diagram (`Figure E.1`), and reserved §E.3 for optional interface material.
- **`FIG-BG-01` (`fig_bg_01_ranking_pipeline.pdf`):** Preserved in `figures/background/` and `figures/source/` but excluded from the PDF to avoid repeating §2.1 prose ahead of the richer Chapter 4 end-to-end architecture diagram (`FIG-03`).

### 3. Governance, Registries & Content Map Updated
- Created `CONTENT_MAP.md` recording every relocated, consolidated, and excluded content/visual block.
- Updated `REPORT_CONTRACT.md` (research-oriented hierarchy, selectively adopted SOICT writing rules, revised 28.5-page planning budget, persistent §11b Main-Body vs. Appendix rules), `AGENTS.md`, `README.md`, `NOTATION.md`, and `FIGURE_TABLE_REGISTRY.md`.

---

## Decisions Requiring Author Approval

1. **Batch 05A structure & page balance:** Chapters 1–3 occupy ~4.88 pages (Ch. 1 = 1.00 p., Ch. 2 = ~1.88 pp., Ch. 3 = 2.00 pp., strictly under 5.0 pages, down from ~8.6 pages), with Chapter 4 starting cleanly at the top of Page 6 and Appendices A–E under continuous pagination after References. Confirm approval of this layout and `CONTENT_MAP.md` relocations.
2. **Cover page metadata placeholders (`main.tex`):** Still pending from Batch 00 (School/Department/Lab, Supervisor(s), Research Partner, Submission Date).
3. **Next batch authorization:** Confirm readiness to proceed to **Batch 05B (Chapter 4 — Proposed Framework and Appendix B extensions)**.
