# PROGRESS.md — Technical Report Build & Batch Tracker

## Current Status

- **Completed batches:**
  - Batch 00 — Technical Report Initialization (**APPROVED**, commit `ba0dcbff36a2e5eba9cb68193ff9af13eda23f1e`)
  - Batch 01 — Focused Literature Review and Research Gap (**APPROVED**, commit `14ddc3c0ac36d99dba615c156bae6c905c933d8a`)
  - Batch 02 — Targeted Scientific Integrity Verification and Minimal Academic Layout (**APPROVED**, commit `2418ec4d768978a0ebb825ad63b1d8ccc2070e42`)
  - Batch 03 — Introduction and Theoretical Background (**APPROVED with minor revisions**, commit `1f2c53708a7b0c44996a5dc5307bbce899677bc4`)
  - Batch 04 — Dataset, Evaluation Protocols and Mathematical Problem Formulation (**COMPLETE**, awaiting author review)
- **Next batch:** Batch 05 — Proposed Framework (Chapter 4) *(awaiting explicit author instruction)*
- **Last updated:** 2026-12-08

---

## Workspace & Build Summary

- **Report workspace path:** `~/Documents/ShortVideo-Technical-Report`
- **Canonical research repository (immutable):** `~/shortvideo_history_efficiency` (`release/global-policy-v1-clean`, commit `8561ac6790066b39171c30f026ad4118644eda8d`)
- **Isolated corrective experiment branch (immutable):** `experiment/chronological-validation-v1`, commit `891dc1cf6caf652a2b52569172499dee8f720922`
- **Report Git branch:** `report/technical-report` (`build/main.pdf` tracked)
- **Compilation command:** `cd ~/Documents/ShortVideo-Technical-Report && latexmk`
- **PDF output path:** `~/Documents/ShortVideo-Technical-Report/build/main.pdf`
- **Current total PDF page count:** **17 pages** (A4 `595.276 x 841.89 pts`; front matter = 3 pages [Cover, Abstract skeleton, 1-page ToC], **Chapters 1–2 = ~4.8 pages** [Ch. 1 = 1.00 p. on p. 1; Ch. 2 = ~3.85 pp. across pp. 2–5 with both tables landing cleanly inside Ch. 2 on p. 5], **Chapter 3 = ~3.77 pages** [pp. 6–9 incl. 2 two-panel vector figures, 1 split-statistics table, and 4 equations], remaining skeleton Ch. 4–9 ≈ 2.4 pp., References + Reproducibility skeleton ≈ 3.0 pp.)
- **Compilation & verification status:**
  - `latexmk -g`: exit code `0`, **0 errors, 0 LaTeX warnings, 0 overfull/underfull hboxes**
  - `biber`: **0 warnings, 0 errors**, all **24 / 24** bibliography citations resolved cleanly (dataset citations moved out of Ch. 2 into Ch. 3)
  - All figure (`\cref{fig:...}`), table (`\cref{tab:...}`), equation (`\cref{eq:...}`), and section cross-references resolved
  - Embedded selectable text verified in `build/main.pdf` (`pdftotext`) and all 5 vector PDFs (`pdffonts`)
  - Visual page inspection performed on rendered PNGs of Chapters 1–3 (Arabic pp. 1–9)
  - Monochrome black-and-white document typography verified (`0` non-black RGB operators outside embedded figures/patterns)

---

## Batch 04 Deliverables

### Task A — Targeted Revisions to Chapters 1 & 2
- **Page reduction:** Tightened Chapters 1 + 2 combined from ~5.6 pages down to **~4.8 pages** (Ch. 1 = 1.0 p., Ch. 2 = ~3.8 pp., with Table 2.1 and Table 2.2 both fitting cleanly on Page 5 before Chapter 3 begins on Page 6) without altering global body font, margins, or figure readability.
- **Mathematical & scientific corrections applied (`sections/02_background.tex`, `tables/background/*`, `scripts/plotting/generate_background_figures.py`):**
  1. Conceptual attention equation (`\cref{eq:bg_attention_concept}`): explicitly conditioned on $\Keff > 0$ with zero-vector default for $\Keff = 0$, and renamed attention weights from $a_j$ to $w_j$ to prevent symbol collision with policy action $a \in \mathcal{A}$ in Chapter 3.
  2. AUC definition: included explicit tie term $\Pr(s_{+} > s_{-}) + \tfrac{1}{2}\Pr(s_{+} = s_{-})$ in prose and Table 2.1.
  3. Probability terminology: replaced all "calibrated probabilities" phrasing with "predicted probabilities", explicitly noting sigmoid maps scores into $(0,1)$ without guaranteeing empirical calibration.
  4. Mechanism scoping: distinguished Fixed-$\Kbud$ specification from bounded suffix lookup, scoped Semantic Selection to our block-summary implementation (`FIG-BG-02` label updated to "Summary-Based Selective Retrieval"), scoped Random Selection to deterministic seeded sampling, and distinguished $\Nlen$, $\Kbud$, $\Keff$, $R_{\mathrm{read}}$, and $R_{\mathrm{model}}$.
  5. Removed unsupported universal/causal claims on sharding contention and uniform averaging.
  6. Table 2.2 (`tab_bg_related_work.tex`): conservatively scoped `No-Retrain Change` (`Not reported`, `Not evaluated`, `No (joint RL training)`, `Not established*`, `Length extrap. / Not reported`, `Stage switch / Yes`) and expanded abbreviations.
  7. Citation relocation: moved dataset citations (`gao2022kuairand`, `gao2022kuairec`, `poslavsky2026vklsvd`, `zhao2023d2co`) out of §2.6 into Chapter 3, keeping temporal evaluation citations (`ji2023leakage`, `sun2023evaluation`) in §3.4.

### Task B — Chapter 3 (`sections/03_dataset_problem.tex`, ~3.77 pages)
- **§3.1 Dataset and Target Construction:** KuaiRand-1K raw/standard/random/eligible statistics (`11,756,073` raw, `11,713,045` standard, `43,028` random minus 1 duplicate = `43,027` eligible, `3,621` positives / `8.42%`), verified official `long_view` definition (`KuaiRand-1K/README.md` line 182), benchmark selection rationale, and brief introduction of the three external portability datasets (KuaiRec 2.0, VK-LSVD, WeChat D2Co) with dataset-specific training/label caveats.
- **§3.2 Causal Behavioral History Construction:** Formalized $\hist = \mathrm{Recent}_{L_{\max}}(\{e_i^{\usr} \in \mathcal{E}_{\usr} : \ts - 24\,\mathrm{h} \le t_i < \ts\})$ (`L_max = 2,048`, chronological order + CSV-order tie break), Full History vs. lifetime clarification, recent-$\Kbud$ suffix (`\Keff = \min(\Kbud, \Nlen)`, retaining short/empty histories), verified `43,027/43,027` reconstruction and `216,223` exact-$\ts$ excluded occurrences across windows, and per-request causal history vs. split-level separation.
- **§3.3 Dataset Characterization:** Retrospective and chronological test spread statistics, shipped serving snapshot cardinality (`12,909` histories, `7,343,971` tokens, `235,529` summaries, `146.66 MiB`), OOV definition and train-only chronological OOV rates (`0.87%`/`1.18%` candidate; `48.50%`/`71.82%` history tokens) adhering to all four Batch 02 interpretation boundaries.
- **§3.4 Evaluation Protocols:** Retrospective cohort vs. Chronological cohort (`+6,177 ms` / `+7,434 ms` gaps), concise single-paragraph split-key root-cause summary (`eval_idx` vs. `evaluation_id`), and four explicit reporting/interpretation boundaries.
- **§3.5 Mathematical Problem Formulation:** Request $x = (\usr, \cand, \ts, \hist)$, action $a \in \mathcal{A}$, request-dependent vs. policy-level compiled policies over frozen shared ranker $\rparam$, four distinct resource functions ($R_{\mathrm{read}}$, $R_{\mathrm{model}}$, $B_{\mathrm{logical}}$, $C_{\mathrm{MAC}}$) with recent-$\Kbud$ special case, general multi-objective optimization over $\mathcal{D}$ with feasibility/hard-cap and optional expected-budget constraints, BCE vs. AUC/gAUC distinction, and compact conceptual contrast between expected average budget ($\bar{B} = 30$) and hard per-request cap ($K_{\max} = 30$).

### Figures, Tables & Registries Created/Updated
- `figures/dataset/fig_data_01_02_pipeline_and_window.pdf` (+ `figures/source/...svg`): Combined data construction + dual protocols & illustrative causal history window (`FIG-DATA-01/02`)
- `figures/dataset/fig_data_03_characterization.pdf` (+ `figures/source/...svg`): Empirical 6-cohort test history-length distribution & chronological OOV rates (`FIG-DATA-03`)
- Reproducible script: `scripts/plotting/generate_dataset_figures.py`
- `tables/dataset/tab_data_splits.tex`: Monochrome split statistics table comparing Retrospective and Chronological cohorts (`TAB-DATA-01`)
- Updated `NOTATION.md`, `FIGURE_TABLE_REGISTRY.md`, and `EVIDENCE_REGISTRY.md` (`EV-DATA-04`: official `long_view` definition and verified chronological test 6-cohort counts).

---

## Decisions Requiring Author Approval

1. **Chapter 3 page allocation (~3.77 pages vs. ~3.0-page provisional target):** Chapter 3 occupies ~3.77 pages (cleanly spanning Pages 6–9) while presenting two full two-panel vector figures, one complete dual-cohort split table, and four numbered equations at full print legibility (total Chapters 1–3 = ~8.6 pages, comfortably within the 30-page report budget). Confirm whether to retain this balanced layout.
2. **Cover page metadata placeholders (`main.tex`):** Still pending from Batch 00 (School/Department/Lab, Supervisor(s), Research Partner, Submission Date).
3. **Next batch authorization:** Confirm approval of Batch 04 and readiness to proceed to Batch 05 (Chapter 4: Proposed Framework).
