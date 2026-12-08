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
  - Batch 06 — Experimental Methodology and Targeted Technical Revisions (**COMPLETE**, awaiting author review)
- **Next batch:** Batch 07 — Chapter 6: Quality–Resource Evaluation *(awaiting explicit author instruction)*
- **Last updated:** 2026-12-09

---

## Workspace & Build Summary

- **Report workspace path:** `~/Documents/ShortVideo-Technical-Report`
- **Canonical research repository (immutable):** `~/shortvideo_history_efficiency` (`release/global-policy-v1-clean`, commit `8561ac6790066b39171c30f026ad4118644eda8d`)
- **Isolated corrective experiment branch (immutable):** `experiment/chronological-validation-v1`, commit `891dc1cf6caf652a2b52569172499dee8f720922`
- **Report Git branch:** `report/technical-report` (`build/main.pdf` tracked)
- **Compilation command:** `cd ~/Documents/ShortVideo-Technical-Report && latexmk`
- **PDF output path:** `~/Documents/ShortVideo-Technical-Report/build/main.pdf`
- **Current total PDF page count:** **25 pages** (A4 `595.276 x 841.89 pts`; front matter = 3.00 pp., Chapters 1–3 = 4.88 pp. [doc pp. 1–5], **Chapter 4 = 4.44 pp.** [doc pp. 6–10], **Chapter 5 = 2.17 pp.** [doc pp. 10–12], remaining skeleton Ch. 6–9 ≈ 1.23 pp., References = 2.04 pp., Technical Appendices A–E = 6.95 pp. [App. A = 1.84 pp., **App. B = 2.69 pp.**, App. C skeleton = 0.18 pp., **App. D = 1.08 pp.**, **App. E = 1.16 pp.**])
- **Revised projected final page budget (honest accounting under 30-page hard ceiling):**
  - Front matter: `3.00` pp. | Ch. 1–3 (actual): `4.88` pp. | Ch. 4 (actual, revised): `4.44` pp. | Ch. 5 (actual): `2.17` pp. | Ch. 6–9 (planned `3.0 + 3.0 + 0.5 + 0.5`, or `2.7 + 2.7 + 0.5 + 0.5`): `6.40–7.00` pp. | References (actual 24 entries): `~2.00` pp. | Appendices A–E (actual A `1.84` + B `2.69` + D `1.08` + E `~0.95` content + concise C `~0.50` referencing repository CSVs): `~7.06` pp.
  - **Projected total:** **`~29.9–30.5` pages** at full `3.0 + 3.0` Ch. 6–7 budgets, or **`~29.3–29.9` pages (strictly ≤ 30 pages)** with disciplined ~2.7-page Ch. 6–7 allocations (and/or optional ~0.4-page tightening of Ch. 5 in final polish).
- **Compilation & verification status:**
  - `latexmk -g`: exit code `0`, **0 errors, 0 LaTeX warnings, 0 overfull/underfull hboxes**
  - `biber`: **0 warnings, 0 errors**, all **24 / 24** bibliography citations resolved cleanly
  - **0 duplicate labels**, **0 remaining occurrences of `4,189`**, embedded fonts verified in all architecture PDFs (`pdffonts`), monochrome prose verified (`0` non-black RGB operators outside figures), visual inspection completed on regenerated `FIG-02`, `FIG-GHP`, Ch. 4, Ch. 5, App. B, and App. D/E.

---

## Batch 06 Deliverables

### Task A — Targeted Batch 05B Revisions
1. **A1 (Chronological calibration statistics):** Replaced `4,189` with verified `4,219` chronological validation-fit requests (`457` of `704` val users; `2,235` remaining; retrospective `4,366` fit / `2,088` remaining) across `sections/04_proposed_framework.tex`, `EVALUATION_INTEGRITY.md`, `EVIDENCE_REGISTRY.md`, and `PROGRESS.md`, noting validation reuse via checkpoint selection.
2. **A2 (Convex-envelope terminology):** Distinguished fixed-action Pareto dominance from mixture dominance in expected-resource space (noting Fixed-20 is not Pareto-dominated by Fixed-0 or Fixed-50 individually, yet lies strictly above the lower convex envelope `{0, 50, 100, 2048}` and is dominated by feasible mixtures) across `sections/04_proposed_framework.tex`, `tables/architecture/tab_arch_calibration.tex`, `scripts/plotting/generate_architecture_figures.py`, regenerated `fig_arch_03_ghp_compilation.{pdf,svg}`, `EVIDENCE_REGISTRY.md`, and `FIGURE_TABLE_REGISTRY.md`.
3. **A3 (Architecture terminology preserved):** Kept SHA-256 policy assignment, immutable signed sharded SQLite storage, indexed recent-K suffix retrieval, 1 counted lookup, and 0 summary reads intact.
4. **A4 (Mathematical precision):** Explicitly distinguished valid length $L_{\mathrm{val}}$, actual tensor length $T = \max(L_{\mathrm{val}}, 1)$ ($T = 1$ masked padding token on empty history), padding mask $m_j$, and effective model-token count $L_{\mathrm{model}}$ in `04_proposed_framework.tex`, `FIG-02`, `NOTATION.md`, and `tab_arch_tensors.tex`; clarified $10^{-8}$ attention denominator clamping without claiming exact unit sum in clamped edge cases; updated `tab_arch_tensors.tex` to describe excluded ops as uncounted by `nn.Linear` hooks; clarified LP proof establishes *existence* of an optimal solution with $\le 2$ budgets (not that all degenerate optima have support $\le 2$).
5. **A5 (~1.3 pages recovered):** Removed 8-row `tab_arch_calibration` from Ch. 4 (source updated and preserved in repo, citing `calibration.json` + `tab_arch_calibration.tex`, retaining `FIG-GHP` and Budget-30 worked example), condensed `Listing 1` in Appendix B, excluded superseded `FIG-BG-03` (`fig:bg_serving_decomposition`) from Appendix E (repaired Ch. 2 reference to `FIG-03`, vector source preserved), and trimmed duplicate prose—reducing Ch. 4 from `5.00` to **`4.44` pp.**, App. B from `~2.9` to **`2.69` pp.**, and App. E by ~0.55 p.

### Task B — Chapter 5 (Experimental Methodology) and Appendix D
- **Chapter 5 (`sections/05_methodology.tex`, `2.17` pp.):** Controlled RQ1–RQ4 design (14-budget sweep, 125 configs / 97 equivalence classes, preference compilation vs. gates, 6 scalability axes), verified training defaults (`m4_train.py`: 12 epochs) vs. executed runs (canonical `m4_release.py`: 10 epochs, epoch 1; chronological & external: 12 epochs, chrono epoch 2), 7-condition validation AUC selection, separate retrospective/chronological cohorts, user-grouped 65% calibration (`4,366/2,088` & `4,219/2,235`), baseline rationales & finalized comparator controls, 500-replicate paired user-cluster bootstrap (`eq:paired_bootstrap`) with conditional/pointwise boundaries, 3 separate Pareto domains, serving/concurrency/offered/300 s sustained/storage/5-environment network protocols, and cross-dataset portability (`KuaiRec 2.0` `watch_ratio > 2.0`, `VK-LSVD` `>= 10 s` compatibility ordinal, `WeChat D2Co` days 1–14 `>= 0.8`).
- **Appendix D (`appendices/D_system_reproducibility.tex`, `1.08` pp.):** Terminology-to-implementation mapping, provenance branches/commits (`8561ac6`, `891dc1c`), and compact reproducibility table (`tab:repro_config`).

---

## Decisions Requiring Author Approval

1. **Chapter 5 (`2.17` pp.) vs. remaining page budget:** Confirm whether to keep Chapter 5 at `2.17` pp. (retaining full self-contained protocol and caveat coverage, while targeting ~2.7–2.8 pp. each for Chapters 6–7 and a concise ~0.5-page Appendix C to stay ≤ 30 pages) or trim ~0.4–0.5 p. from Chapter 5 before drafting Chapter 6.
2. **Cover page metadata placeholders (`main.tex`):** Still pending from Batch 00.
3. **Next batch authorization:** Confirm approval of Batch 06 and readiness to proceed to **Batch 07 (Chapter 6 — Quality–Resource Evaluation)**.
