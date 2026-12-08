# PROGRESS.md — Technical Report Build & Batch Tracker

## Current Status

- **Completed batches:**
  - Batch 00 — Technical Report Initialization (**APPROVED**, commit `ba0dcbff36a2e5eba9cb68193ff9af13eda23f1e`)
  - Batch 01 — Focused Literature Review and Research Gap (**APPROVED**, commit `14ddc3c0ac36d99dba615c156bae6c905c933d8a`)
  - Batch 02 — Targeted Scientific Integrity Verification and Minimal Academic Layout (**APPROVED**, commit `2418ec4d768978a0ebb825ad63b1d8ccc2070e42`)
  - Batch 03 — Introduction and Theoretical Background (**COMPLETE**, awaiting author review)
- **Next batch:** Batch 04 — Dataset and Problem Formulation (Chapter 3) *(awaiting explicit author instruction)*
- **Last updated:** 2026-12-08

---

## Workspace & Build Summary

- **Report workspace path:** `~/Documents/ShortVideo-Technical-Report`
- **Canonical research repository (immutable):** `~/shortvideo_history_efficiency` (`release/global-policy-v1-clean`, commit `8561ac6790066b39171c30f026ad4118644eda8d`)
- **Isolated corrective experiment branch (immutable):** `experiment/chronological-validation-v1`, commit `891dc1cf6caf652a2b52569172499dee8f720922`
- **Report Git branch:** `report/technical-report` (`build/main.pdf` tracked)
- **Compilation command:** `cd ~/Documents/ShortVideo-Technical-Report && latexmk`
- **PDF output path:** `~/Documents/ShortVideo-Technical-Report/build/main.pdf`
- **Current total PDF page count:** **14 pages** (A4 `595.276 x 841.89 pts`; front matter = 3 pages [Cover, Abstract skeleton, 1-page ToC], Chapters 1–2 = **~5.6 pages** [Ch. 1 ≈ 1.25 pp., Ch. 2 ≈ 4.35 pp. incl. 3 vector diagrams + 2 tables], remaining skeleton Ch. 3–9 ≈ 3.4 pp., References + Reproducibility skeleton ≈ 2.0 pp.)
- **Compilation & verification status:**
  - `latexmk -g`: exit code `0`, **0 errors, 0 LaTeX warnings, 0 overfull/underfull hboxes**
  - `biber`: **0 warnings, 0 errors**, all **24 / 24** bibliography citations resolved cleanly
  - All figure (`\cref{fig:...}`), table (`\cref{tab:...}`), equation (`\cref{eq:...}`), and section cross-references resolved
  - Embedded selectable text verified in all 3 background vector PDFs via `pdftotext`
  - Visual page inspection performed on rendered PNGs of Cover, ToC, and Chapters 1–2
  - Minimal black-and-white document typography preserved (color restricted to scientific diagrams)

---

## Batch 03 Deliverables

### Chapters Written
- **Chapter 1 — Introduction** (`sections/01_introduction.tex`, ~1.25 pages): §1.1 Motivation and Research Context, §1.2 Research Gap, §1.3 Research Questions (RQ1–RQ4 verbatim), §1.4 Contributions.
- **Chapter 2 — Theoretical Background and Related Work** (`sections/02_background.tex`, ~4.35 pages): §2.1 Recommendation Ranking and Behavioral Histories, §2.2 Behavioral Representations and Candidate-Aware Attention, §2.3 History Management Mechanisms, §2.4 Efficient Retrieval and Serving Resources, §2.5 Evaluation Metrics and Pareto Optimality, §2.6 Related Work Synthesis.

### Figures & Tables Created
- `figures/background/fig_bg_01_ranking_pipeline.pdf` (+ `figures/source/...svg`): Conceptual candidate-conditioned ranking pipeline (`FIG-BG-01`)
- `figures/background/fig_bg_02_history_mechanisms.pdf` (+ `figures/source/...svg`): Illustrative comparison of four history-management mechanisms (`FIG-BG-02`)
- `figures/background/fig_bg_03_serving_decomposition.pdf` (+ `figures/source/...svg`): Logical serving-resource decomposition (`FIG-BG-03`)
- Reproducible script: `scripts/plotting/generate_background_figures.py`
- `tables/background/tab_bg_metrics.tex`: Monochrome core metrics table (`TAB-BG-01`)
- `tables/background/tab_bg_related_work.tex`: Monochrome 9-row related-work comparison table (`TAB-01`)

### Governance, Interpretation & Modular Structure Updates
- Created Batch 03 modular subdirectories (`figures/background/`, `tables/background/`, `scripts/plotting/`) and documented the complete topic-organized modular workspace structure in `AGENTS.md`, `REPORT_CONTRACT.md`, and `README.md`.
- Recorded all four author-review chronological interpretation corrections persistently in `EVIDENCE_REGISTRY.md` (§3.9): (1) 71.82% OOV establishes train-only vocabulary absence rather than post-cutoff upload time, (2) cross-cohort differences cannot be causally attributed to OOV alone, (3) `<UNK>` has a zero behavioral vector but still passes through the hashed residual embedding, and (4) the chronological ExtraTrees comparator is an offline recalibrated comparator, not a newly executed HTTP benchmark.
- Updated `NOTATION.md` with Chapter 2 symbols and `FIGURE_TABLE_REGISTRY.md` with completed Batch 03 assets.

---

## Decisions Requiring Author Approval

1. **Chapter 1 & Chapter 2 page allocation (~5.6 pages vs. ~4-page provisional target):** Chapters 1 and 2 occupy ~5.6 pages while retaining all three full-width readable diagrams and both tables (leaving comfortable room within the 30-page ceiling if later chapters stay disciplined, or we can trim ~0.8–1.0 page in a later polish pass if preferred). Confirm whether to keep this clean 5.6-page balance.
2. **Cover page metadata placeholders (`main.tex`):** Still pending from Batch 00 (School/Department/Lab, Supervisor(s), Research Partner, Submission Date).
3. **Next batch authorization:** Confirm approval of Batch 03 and readiness to proceed to Batch 04 (Chapter 3: Dataset and Problem Formulation).
