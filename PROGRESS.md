# PROGRESS.md — Technical Report Build & Batch Tracker

## Current Status

- **Completed batches:**
  - Batch 00 — Technical Report Initialization (**APPROVED**, commit `ba0dcbff36a2e5eba9cb68193ff9af13eda23f1e`)
  - Batch 01 — Focused Literature Review and Research Gap (**APPROVED**, commit `14ddc3c0ac36d99dba615c156bae6c905c933d8a`)
  - Batch 02 — Targeted Scientific Integrity Verification and Minimal Academic Layout (**COMPLETE**, awaiting author review)
- **Next batch:** Batch 03 — First Substantive Drafting Batch *(awaiting explicit author instruction)*
- **Last updated:** 2026-12-08

---

## Workspace & Build Summary

- **Report workspace path:** `~/Documents/ShortVideo-Technical-Report` (`/Users/nguyenquangtrunghieu/Documents/ShortVideo-Technical-Report`)
- **Report structure:** `main.tex` (includes `sections/00_abstract.tex` .. `sections/10_reproducibility.tex`), `preamble.tex`, `references.bib`, `build/main.pdf`
- **Canonical research repository (immutable):** `~/shortvideo_history_efficiency` (`release/global-policy-v1-clean`, commit `8561ac6790066b39171c30f026ad4118644eda8d`)
- **Isolated corrective experiment branch:** `experiment/chronological-validation-v1`, commit `891dc1cf6caf652a2b52569172499dee8f720922` (`reports/experiments/chronological_validation_v1/`)
- **Report Git branch:** `report/technical-report` (orphan branch on `https://github.com/nguyenquangtrunghieu2k7-coder/shortvideo_history_efficiency`; `build/main.pdf` tracked)
- **Compilation command:** `cd ~/Documents/ShortVideo-Technical-Report && latexmk`
- **PDF output path:** `~/Documents/ShortVideo-Technical-Report/build/main.pdf`
- **Current skeleton page count:** **7 pages** (3 front matter: Cover, Abstract/Overview, 1-page ToC; 4 body skeleton pages; target final length 27–29 pages, hard max 30 pages)
- **Verified minimal black-and-white layout checks (Batch 02 Task B):**
  - `latexmk -g`: exit code `0`, **0 errors, 0 overfull/underfull box warnings**
  - Page size: `595.276 x 841.89 pts` (**A4**), 11 pt Latin Modern, single-column
  - PDF stream color audit: **0 non-black RGB operators** (pure black-and-white document typography; no colored headings, rules, or link boxes; no subtitle or batch/Git metadata on visible cover)
  - Selectable text and active `\cref` / `\hyperref` cross-references verified

---

## Batch 02 Summary

### Task A — Scientific Integrity Verification (`EVALUATION_INTEGRITY.md`)
- **Integrity Verdict:** **`CONFIRMED`**
- **Root cause:** `src/models/train_baseline.py` (`KuaiRandDataset.__init__`, lines 489–555) joined legacy split `eval_idx` (user-major raw deduplicated CSV order) directly to Phase 7 `evaluation_id` (time-major chronological order). Although legacy and Phase 7 split files contain the exact same 43,027 chronological events (`43,027 / 43,027` exact `(user_id, video_id, time_ms)` split agreement), `eval_idx == evaluation_id` holds on **0 / 43,027** rows.
- **Corrected chronological evaluation executed (`experiment/chronological-validation-v1`, commit `891dc1c`):**
  - Strict global temporal split (`train` Apr 22–May 5, `val` May 5–7, `test` May 7–8), train-only vocabulary (`1,460,193` items + `<UNK>`), unchanged `Ranker` / `behavioral_vectors` / `compile_policy` (`156.97 s` total on MPS).
  - Test candidate OOV = `1.18%` (`76/6,455`); test history-token OOV = **`71.82%`** (`2,775,418/3,864,518`).
  - Representative chronological test outcomes (`6,455` examples, `761` users, 500 paired bootstrap replicates):
    - Full History (`fixed_2048`): AUC `0.652010`, Log Loss `0.295681`, `598.69` tokens
    - Fixed-50 / Global `q0.9` / `cap50`: AUC `0.656131` (`+0.004121`, CI `[+0.000717, +0.007536]`), Log Loss `0.297796`, `48.63` tokens
    - Global Budget-30: AUC `0.661133` (`+0.009123`, CI `[+0.003125, +0.016400]`), gAUC `0.614067`, Log Loss `0.295906`, **`30.08` tokens**, `481.34` bytes
    - Learned Adaptive (ExtraTrees `q0.9`): AUC `0.655763`, Log Loss `0.292630`, `37.88` tokens, **`1,526.01` logical bytes**
  - Both canonical (`8561ac6`) and corrected chronological (`891dc1c`) cohorts are preserved separately in `EVIDENCE_REGISTRY.md` (`EV-CHRONO-01`..`05`); serving/scalability benchmarks at `8561ac6` remain valid under their stated systems conditions.

### Task B — Minimal Black-and-White Academic Layout
- Updated `REPORT_CONTRACT.md`, `FIGURE_TABLE_REGISTRY.md`, `README.md`, `preamble.tex`, and `main.tex` to enforce pure black-and-white academic typography (color allowed only in scientific plots, technical diagrams, and Chapter 8 interface screenshots).
- Recorded Batch 02 editorial scoping rule in `REPORT_CONTRACT.md` for the future Introduction batch.

---

## Files Created / Updated in Batch 02

- **Created:** `EVALUATION_INTEGRITY.md`
- **Updated:** `EVIDENCE_REGISTRY.md`, `REPORT_CONTRACT.md`, `FIGURE_TABLE_REGISTRY.md`, `README.md`, `main.tex`, `preamble.tex`, `sections/02_background.tex`, `sections/03_dataset_problem.tex`, `sections/08_visualization.tex`, `sections/10_reproducibility.tex`, `PROGRESS.md`, `build/main.pdf`
- **Separate research branch (`experiment/chronological-validation-v1`, commit `891dc1c`):** `scripts/run_chronological_validation.py`, `reports/experiments/chronological_validation_v1/{summary.json,calibration.json,compiled_plans.json,policy_results.csv,training_log.json}`

---

## Decisions Requiring Author Approval

1. **Dual-cohort presentation in Chapters 3, 5, and 6:** Confirm approval to present both the canonical time-overlapping warm-history cohort (`8561ac6`, 125 policies + serving benchmarks) and the corrected strict-chronological cohort (`891dc1c`, 14 Fixed-$K$ + GHP + ExtraTrees) as explicitly separated cohorts per `EVALUATION_INTEGRITY.md` (§11).
2. **Cover page metadata placeholders (`main.tex`):** Still pending from Batch 00 (School/Department/Lab, Supervisor(s), Research Partner, Submission Date).
3. **Minimal black-and-white layout (`build/main.pdf`):** Confirm approval of the simplified monochrome cover, ToC, and heading typography.
4. **Next batch authorization:** Confirm readiness to begin Batch 03.
