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
  - Batch 07 — History Policy and Quality–Resource Evaluation (**COMPLETE**, awaiting author review)
- **Next batch:** Batch 08 — Chapter 7: System Performance and Scalability *(awaiting explicit author instruction)*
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
- **Current total PDF page count:** **31 pages** (A4 `595.276 x 841.89 pts`).

### Actual vs. Planned Page Allocations

| Component | Status | Actual Pages | Planned Pages |
|---|---|---:|---:|
| Front matter (Cover, Abstract, ToC) | Partial (Abstract skeleton) | 3.00 | 3.0 |
| Chapters 1–3 | Completed | 4.88 | 4.88 |
| Chapter 4 — Proposed Framework | Completed | 4.44 | 4.44 |
| Chapter 5 — Experimental Methodology | Completed | 2.17 | 2.17 |
| Chapter 6 — Quality–Resource Evaluation | **Completed (Batch 07)** | **4.62** | 3.5–4.0 |
| Chapter 7 — System Performance & Scalability | Skeleton (`~0.50` pp. now) | *(planned)* | 3.5–4.0 |
| Chapter 8 — Interactive Visualization | Skeleton (`~0.20` pp. now) | *(planned)* | 0.5–0.75 |
| Chapter 9 — Conclusion | Skeleton (`~0.19` pp. now) | *(planned)* | 0.5–0.75 |
| **Projected Main Body (Ch. 1–9)** | | **16.11 actual (Ch. 1–6)** | **~20.6–21.6 total** |
| References (24 verified entries) | Completed | 2.00 | ~2.0 |
| Appendix A — Dataset Integrity | Completed | 1.79 | ~1.8 |
| Appendix B — Algorithmic Details | Completed | 2.59 | ~2.6 |
| Appendix C — Extended Experimental Results | **Completed (Batch 07)** | **2.16** | ~1.5–2.2 |
| Appendix D — System & Reproducibility | Populated (telemetry in Ch. 7) | 1.12 | ~1.1–1.3 |
| Appendix E — Supplementary Material | Completed | 1.10 | ~1.0 |
| **Projected Appendices (A–E)** | | **8.76 current** | **~8.7–9.0** |
| **Projected Complete Final PDF** | | **31 current** | **~34.3–35.0 (≤ 35 max)** |

- **Compilation & verification status:**
  - `latexmk -g`: exit code `0`, **0 errors, 0 LaTeX warnings, 0 overfull/underfull hboxes**
  - `biber`: **0 warnings, 0 errors**, all **24 / 24** bibliography citations resolved cleanly
  - **0 duplicate labels**, embedded fonts verified in all 4 new evaluation PDFs (`pdffonts`), visual inspection completed across Chapter 6 (pp. 13–17) and Appendix C (pp. 25–26).

---

## Batch 07 Deliverables

### Task A — Page-Budget Revision & Methodology Provenance Corrections
- Updated page-budget contract (main body ~19–21 pp.; complete PDF ~32–34 pp.; absolute maximum 35 pp.) across `AGENTS.md`, `REPORT_CONTRACT.md`, `README.md`, and `PROGRESS.md` with zero conflicting 30-page limits.
- Replaced `"No History (context-free)"` with `"No History (user–candidate prediction without historical interactions)"` in `sections/05_methodology.tex`.
- Clarified committed training provenance across `sections/05_methodology.tex`, `appendices/D_system_reproducibility.tex`, and `EVIDENCE_REGISTRY.md`: `m4_train.py` default 12 epochs, `m4_release.py` default 10 epochs, committed `behavior.training.json` recording 4 executed canonical epochs (selected ep. 1, score `0.7288332051`), chronological `training_log.json` recording 5 executed epochs (selected ep. 2, score `0.6774004472`), and explicitly noting local `config.json` is not committed at `8561ac6`.

### Task B — Chapter 6 (`sections/06_quality_resource.tex`, `4.62` pp.)
- **§6.1 History Length Sensitivity (RQ1):** Full 14-budget Fixed-$K$ analysis across separate retrospective (`8561ac6`) and chronological (`891dc1c`) cohorts (`FIG-QR-01`), gAUC vs. AUC, chronological AUC vs. Log Loss divergence under 71.82% OOV, $K=1$ dip, and 6-stratum history-length behavior (`16.20 → 37.07` learned tokens).
- **§6.2 Controlled History-Policy Comparison (RQ2):** Principal 11-row retrospective table (`TAB-QR-01`), integrated comparison of Random-50, Semantic-50, Lazy Adaptive, Learned `q0.9 cap50`, Merge, and GHP Budget-30/50, plus supporting shared-ranker & specialist checkpoint ablations (`244` MB vs. `488` MB).
- **§6.3 Quality–Resource Frontiers and Matched Comparisons (RQ2):** 125-config / 97-equivalence-class algorithmic frontiers (`FIG-QR-02`), transparent reporting of GHP frontier position (non-dominated vs. fixed-only; no distinct AUC points in extended all-family set; Budget-20 & Budget-30 non-dominated for Log Loss vs. logical bytes), validation-matched 30-token & 1.0-cost comparisons, and 4 exploratory matched-quality margins (none establishing noninferiority).
- **§6.4 Preference-to-Policy Translation (RQ3):** Discrete quality-weight sweep and expected average-budget tracking across retrospective (`5..100`) and chronological (`10..100`) cohorts (`FIG-QR-03`), plus chronological offline ExtraTrees `q0.9` comparator (`0.292630` Log Loss, `1,526.01` B).
- **§6.5 Cross-Dataset Framework Evidence & Synthesis:** KuaiRec 2.0, VK-LSVD, and WeChat D2Co portability table (`TAB-QR-03`) and paired Learned-minus-GHP forest plot (`FIG-QR-04`), closing with an RQ1–RQ3 synthesis transitioning to Chapter 7.

### Task C — Appendix C (`appendices/C_extended_results.tex`, `2.16` pp.)
- **§C.1:** Complete 14-budget dual-cohort Fixed-$K$ table (`TAB-APP-01`).
- **§C.2:** Supporting ranker, shared-vs-specialist, selector, and lazy/fused ablations (`TAB-APP-02`).
- **§C.3:** Validation-matched constraint table (`TAB-QR-02`), 6-stratum retrospective cohorts, and 4-margin exploratory matched-quality table (`TAB-APP-03`).

### Vector Figures & Tables Created
- `scripts/plotting/generate_evaluation_figures.py` reading directly from committed Git trees (`8561ac6`, `891dc1c`).
- `figures/evaluation/fig_qr_01_fixed_k_sensitivity.pdf`, `fig_qr_02_algorithmic_frontiers.pdf`, `fig_qr_03_preference_budget.pdf`, `fig_qr_04_cross_dataset_forest.pdf` (+ SVGs in `figures/source/`).
- `tables/evaluation/tab_qr_main_policies.tex`, `tab_qr_matched_budget.tex`, `tab_qr_cross_dataset.tex`, `tab_app_fixed_k_14.tex`, `tab_app_ablations.tex`, `tab_app_cohorts_margins.tex`.

---

## Decisions Requiring Author Review

1. **Chapter 6 (`4.62` pp.) and Appendix C (`2.16` pp.) budget vs. 35-page max:** Current projected final PDF is `~34.3–35.0` pages (main body `~20.6–21.6` pp., appendices `~8.8` pp.). Confirm whether to keep all 4 figures in Chapter 6 + all 4 tables in Appendix C (keeping Chapter 7 disciplined at `~3.5` pp. to stay strictly ≤ 35 pages) or condense ~0.5 page from Chapter 6/Appendix C during the final editorial audit.
2. **Cover page metadata placeholders (`main.tex`):** Still pending from Batch 00.
3. **Next batch authorization:** Confirm approval of Batch 07 and readiness to proceed to **Batch 08 (Chapter 7 — System Performance and Scalability)**.
