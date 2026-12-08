# PROGRESS.md — Technical Report Build & Batch Tracker

## Current Status

- **Completed batches:**
  - Batch 00 — Technical Report Initialization (**APPROVED**, commit `ba0dcbff36a2e5eba9cb68193ff9af13eda23f1e`)
  - Batch 01 — Focused Literature Review and Research Gap (**APPROVED**, commit `14ddc3c0ac36d99dba615c156bae6c905c933d8a`)
  - Batch 02 — Targeted Scientific Integrity Verification and Minimal Academic Layout (**APPROVED**, commit `2418ec4d768978a0ebb825ad63b1d8ccc2070e42`)
  - Batch 03 — Introduction and Theoretical Background (**APPROVED with minor revisions**, commit `1f2c53708a7b0c44996a5dc5307bbce899677bc4`)
  - Batch 04 — Dataset, Evaluation Protocols and Mathematical Problem Formulation (**APPROVED scientifically; refactored in 05A**, commit `e14b636a3706cb1e6d334d45fcf07f3620d03ac9`)
  - Batch 05A — Research-Oriented Report Refactoring and Appendix Organization (**APPROVED**, commit `bd55252139e2f3c05c56c4689fd5d909995eaa8d`)
  - Batch 05B — Proposed Framework and Supporting Algorithmic Derivations (**COMPLETE**, awaiting author review)
- **Next batch:** Batch 06 — Experimental Methodology (Chapter 5) *(awaiting explicit author instruction)*
- **Last updated:** 2026-12-08

---

## Workspace & Build Summary

- **Report workspace path:** `~/Documents/ShortVideo-Technical-Report`
- **Canonical research repository (immutable):** `~/shortvideo_history_efficiency` (`release/global-policy-v1-clean`, commit `8561ac6790066b39171c30f026ad4118644eda8d`)
- **Isolated corrective experiment branch (immutable):** `experiment/chronological-validation-v1`, commit `891dc1cf6caf652a2b52569172499dee8f720922`
- **Report Git branch:** `report/technical-report` (`build/main.pdf` tracked)
- **Compilation command:** `cd ~/Documents/ShortVideo-Technical-Report && latexmk`
- **PDF output path:** `~/Documents/ShortVideo-Technical-Report/build/main.pdf`
- **Current total PDF page count:** **23 pages** (A4 `595.276 x 841.89 pts`; front matter = 3.0 pp. [Cover, Abstract skeleton, 1-page ToC], Chapters 1–3 = 4.88 pp. [pp. 1–5], **Chapter 4 = 5.00 pp. [pp. 6–10]**, remaining skeleton Ch. 5–9 ≈ 1.5 pp. [pp. 11–12], References = 1.9 pp. [pp. 12–14], Technical Appendices A–E = 6.3 pp. [pp. 14–20: App. A ≈ 1.8 pp., **App. B ≈ 2.9 pp.**, App. C/D skeletons ≈ 0.4 pp., App. E ≈ 1.2 pp.])
- **Projected final page budget (honest accounting under 30-page hard ceiling):**
  - Front matter: `3.0` pp. | Ch. 1–3 (actual): `4.88` pp. | Ch. 4 (actual): `5.00` pp. | Ch. 5–9 (planned): `8.50` pp. (`1.5 + 3.0 + 3.0 + 0.5 + 0.5`) | References (actual 24 entries): `~1.9` pp. | Appendices A–E (currently A+B+E ≈ 5.9 pp.; keeping C+D concise at ~0.7–1.5 pp. by referencing repository artifacts): `~6.6–7.0` pp.
  - **Projected total:** **`~29.4–30.0` pages** (tight against the 30-page ceiling—requires keeping Chapters 5–9 and Appendices C–D concise, or trimming ~0.5–1.0 p. from Chapter 4 / Appendix B if needed during final polish).
- **Compilation & verification status:**
  - `latexmk -g`: exit code `0`, **0 errors, 0 LaTeX warnings, 0 overfull/underfull hboxes**
  - `biber`: **0 warnings, 0 errors**, all **24 / 24** bibliography citations resolved cleanly
  - **0 duplicate labels** across `sections/`, `appendices/`, and `tables/`; all `\cref` cross-references resolved
  - Extractable text verified (`pdftotext`), embedded vector fonts verified in all architecture PDFs (`pdffonts`), and monochrome black-and-white document typography verified (`0` non-black RGB operators outside embedded figures/patterns)
  - Visual inspection completed across Chapter 4 (pp. 6–10) and Appendix B (pp. 16–19)

---

## Batch 05B Deliverables

### 1. Chapter 4 — Proposed Framework (`sections/04_proposed_framework.tex`, 5.00 pages, pp. 6–10)
- **§4.1 Framework Overview:** Offline fitting/compilation vs. online ranking (`FIG-03`), 1 counted indexed lookup (metadata + bounded token query) and 0 block-summary reads, digest-checked reload behavior (not strictly zero overhead), design rationale.
- **§4.2 Shared Behavioral Ranker:** Exact additive item representation $\mathbf{e}_i = \mathbf{b}_i + \mathbf{r}_{h(i)}$ (`32D + 32D`, `32,768` hashed residual rows, `u mod 4096` user table, chronological `<UNK>` residual behavior), exact 129-D candidate- & user-conditioned two-head attention pooling (`Linear(129,48)->GELU->Linear(48,2)` clipped `[-20,20]`, reverse-rank recency $\rho_j$, zero vector on empty history, non-Transformer), exact 225-D prediction head (`7×32 + 1`, `Linear(225,96)->LayerNorm->GELU->Dropout(0.25)->Linear(96,1)`, `FIG-02`), and multi-mode shared variable-budget training (`recent/semantic/prune/merge/hybrid`, no explicit $K=0$ sampling, no distillation in retained Behavior model).
- **§4.3 Indexed Storage and Bounded Retrieval:** Eight read-only SQLite shards, SHA-256 routing (distinct from GHP hash), composite-indexed `meta`/`tokens`/`blocks`, HMAC-SHA256 manifest, `indexed_exact` suffix lookup (Bloom optional/unused by GHP), verified `semantic_embeddings` additive export + L2-scaled INT8 block centroids (`blocks <= 32`), exact logical byte accounting (`16 K_eff` vs. `16 R_read + 48 ceil(N/32)`), and exact linear MAC accounting (`21,696 + 6,288 max(K_eff, 1)`, `27,984` empty, `336,096` Fixed-50 nominal bound).
- **§4.4 Global History Policy Compilation and Serving:** Original 8-action grid `{0, 1, 5, 10, 20, 50, 100, 2048}`, validation calibration (`4,366` canonical / `4,189` chronological, `TAB-ARCH-01`), normalized resource cost $c(k)$ (`(50, 800, 336,096)`), exact scalar objective $J(k) = \alpha\Delta_\ell(k)/0.01 + (1-\alpha)c(k)$, nominal hard feasibility caps, LP mixture formulation & extreme-point existence ($\le 2$ actions), exact $O(A^2)$ enumeration, worked Budget-30 calibration example (`p_50 = 30/48.975034 ≈ 0.612557`, expected val BCE `0.282325`, `FIG-GHP`), deterministic SHA-256 `"global-v1:" + key` assignment, and atomic policy lifecycle/runtime invariants.
- **§4.5 Alternative Designs and Design Rationale:** Concise comparison of Fixed-$K$, seeded Random, Semantic & fused Lazy Adaptive Ridge, Learned Adaptive ExtraTrees (`74` features, native `FastPredictor`, shortcuts, distinct chronological comparator), and Representation Compression (pruning & consecutive-retrieved-token merging), concluding with balanced GHP rationale.

### 2. Appendix B Extensions (`appendices/B_algorithmic_details.tex`, ~2.9 pages, pp. 16–19)
- Retained §B.1 (`TAB-BG-01`).
- **§B.2:** Exact sparse PPMI & randomized truncated SVD behavioral representation derivation (`m4_behavior.py`).
- **§B.3:** Shared Behavioral Ranker tensor dimensions and exact linear-MAC derivation table (`TAB-ARCH-02`).
- **§B.4:** Concise LP extreme-point sufficiency proof ($\lvert \mathcal{S} \rvert \le 2$ for a single expected budget constraint) + compact `Listing 1` compiler and SHA-256 online assignment pseudocode (`global_policy.py`).
- **§B.5:** Supporting learned selector 74-D features, fused Ridge affine collapse, and pruning/pairwise-merging equations.

### 3. Figures, Tables & Registries Created/Updated
- `figures/architecture/fig_arch_01_framework_overview.pdf` (`FIG-03`), `fig_arch_02_shared_ranker.pdf` (`FIG-02`), `fig_arch_03_ghp_compilation.pdf` (`FIG-GHP`), plus editable SVGs in `figures/source/` and reproducible script `scripts/plotting/generate_architecture_figures.py`.
- `tables/architecture/tab_arch_calibration.tex` (`TAB-ARCH-01`) and `tab_arch_tensors.tex` (`TAB-ARCH-02`).
- Updated `NOTATION.md`, `FIGURE_TABLE_REGISTRY.md`, `EVIDENCE_REGISTRY.md` (`EV-RANK-02`, `EV-GHP-01`), and `CONTENT_MAP.md`.

---

## Decisions Requiring Author Approval

1. **Chapter 4 (~5.00 pp.) and Appendix B (~2.9 pp.) page allocations vs. 30-page ceiling:** Retaining all three full architecture/calibration figures, Table 4.1, and full equations cleanly takes 5.00 pages (pp. 6–10) for Chapter 4 and ~2.9 pages for Appendix B, putting the projected final PDF at ~29.4–30.0 pages if Chapters 5–9 stay on budget (8.5 pp.) and Appendices C–D stay concise (~1.0–1.5 pp.). Confirm whether to keep Chapter 4 at 5.00 pages (and enforce tight discipline in Chapters 5–9 & Appendices C–D) or trim ~0.5–1.0 page from Chapter 4/Appendix B now.
2. **Cover page metadata placeholders (`main.tex`):** Still pending from Batch 00.
3. **Next batch authorization:** Confirm approval of Batch 05B and readiness to proceed to **Batch 06 (Chapter 5 — Experimental Methodology)**.
