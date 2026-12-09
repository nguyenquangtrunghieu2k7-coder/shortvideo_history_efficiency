# FINAL_AUDIT.md — Final Scientific, Editorial, and Release Audit

**Report Title:** Adaptive Behavioral History Management for Resource-Efficient Short-Video Recommendation  
**Author:** Nguyen Quang Trung Hieu  
**Institution:** Hanoi University of Science and Technology  
**Audit Date:** 2026-12-09 (Batch 09B — Final Release)

---

## 1. Report Identity and Final Revisions

| Artifact / Repository | Branch | Final Verified SHA | Immutability / Role |
|---|---|---|---|
| Canonical research evidence (`~/shortvideo_history_efficiency`) | `release/global-policy-v1-clean` | `8561ac6790066b39171c30f026ad4118644eda8d` | Immutable canonical retrospective & serving evidence |
| Strict chronological experiment (`~/shortvideo_history_efficiency`) | `experiment/chronological-validation-v1` | `891dc1cf6caf652a2b52569172499dee8f720922` | Immutable strict-chronological offline quality cohort |
| Interactive *History Policy Explorer* (`~/Documents/ShortVideo-Policy-Explorer`) | `feature/policy-explorer` | `3dd436b9ab6fa9da6b2f539685c67d71b3fad760` | Isolated read-only exploration application (52 tests passing) |
| Technical Research Report (`~/Documents/ShortVideo-Technical-Report`) | `report/technical-report` | *(recorded in commit history after final Batch 09B push)* | Versioned LaTeX sources, vector assets, screenshot, `build/main.pdf` |

---

## 2. Research Question (RQ1–RQ4) Coverage

All four approved research questions appear verbatim in Section 1.3 and are linked across methodology, results, and conclusion:

- **RQ1 (*How much historical information is necessary to preserve recommendation quality?*):** Motivated in §1.1; 14-budget protocol in §5.1; retrospective plateau (`Fixed-50` 0.707100 vs. `Full` 0.707887, −91.32% read tokens) and chronological AUC/Log Loss divergence (`No History` 0.661667 vs. `Full` 0.652010, lowest Log Loss 0.295681 at Full) in §6.1, Figure 6.1, Table C.1; synthesized in §9.1.
- **RQ2 (*Which history-selection strategies offer favorable quality–resource trade-offs?*):** Motivated in §1.2 & §2.2; controlled baselines in §5.2; 125-configuration / 97-equivalence-class analysis, extended Pareto frontiers (preserving non-dominance of GHP on extended AUC–resource axes and non-dominance of Budget-20/30 on Log Loss vs. logical payload), validation-matched constraints, and cross-dataset refits (including VK-LSVD Learned advantage `+0.013825`) in §§6.2–6.5, Figures 6.2 & 6.4, Tables 6.1–6.2 & C.2–C.4; synthesized in §9.1.
- **RQ3 (*Can business preferences be translated into efficient serving policies without retraining the ranker?*):** Formulated in §3.3 & §4.4 (exact LP + extreme-point proof in Appendix B.4); preference and budget sweeps in §6.4 & Figure 6.3 (`Budget-30` realized 29.93 retrospective / 30.08 chronological tokens without retraining); interactive live compiler walkthrough in §8 & Figure 8.1; synthesized in §9.1.
- **RQ4 (*How does the proposed framework behave under increasing storage size, concurrency, and network constraints?*):** Protocols in §5.3 & Table D.1; matched native CPU pilot, diversity replay, 1–32w concurrency (`10.25×` RPS, `−95.10%` p95 at 32w), open-loop offered/sustained load, isolated `1×–10×` cloned-key storage scaling, and controlled 5-environment RPC network sensitivity in §§7.1–7.6, Figures 7.1–7.5, Tables 7.1 & D.2; synthesized in §9.1.

---

## 3. Numerical Consistency Audit (Independently Verified in Batch 09B)

| Location | Audited Claim / Value | Authoritative Source | Status | Correction Applied |
|---|---|---|---|---|
| All `.tex` files | Zero obsolete `4,189` chronological calibration counts (`4,219` requests / `457` users verified) | `891dc1c:calibration.json` | Verified | None needed (0 occurrences found) |
| Ch. 4 §4.4 (`sections/04_proposed_framework.tex:83`) | Continuous-looking `$\alpha \le 0.75$` phrasing | `8561ac6:compiled_plans.json` | Corrected | Updated to discrete evaluated set `$\alpha \in \{0, 0.25, 0.50, 0.75\}$` |
| Ch. 2 §2.2 (`sections/02_background.tex:32`) | `"physically retrieved tokens"` phrasing for `R_read` | `REPORT_CONTRACT.md`, Task D7 | Corrected | Updated to `"returned history-token rows"` and `"Lazy Adaptive Selection"` |
| Ch. 7 §7.4 (`sections/07_scalability.tex`) | Fixed-50 spanning Docker storage ranges across all 4 scales | `8561ac6:scalability/storage_summary.csv` | Verified (corrected 09A) | Confirmed `47.99–48.89 ms` and `181.38–183.14 req/s` throughout Ch. 7, Ch. 9, and `EVIDENCE_REGISTRY.md` |
| Ch. 8 & App. E §E.2 | Application commit SHA and automated test count | `feature/policy-explorer` @ `3dd436b` | Corrected | Updated `22518b6` → `3dd436b` and `39` → `52` tests (exact parity across all 27 archived plans) |
| Abstract & Ch. 6–9 | Budget-30 calibration estimates vs. realized test outcomes | `calibration.json`, `compiled_plans.json`, `unified_policies.csv` | Verified | Calibration (`30.00` tok, `480 B`, `212.8 k` exact row MACs, `0.282325` BCE) kept strictly separate from realized test (`29.93` tok, `0.703636` AUC) |
| Abstract & Ch. 6–7 | Request counts across separated serving suites | `verified_measurements.json`, `scalability/*.csv` | Verified | `41,472` Docker + `80,640` network = `122,112`; `25,820` diversity; `11,520` concurrency; `235,242` offered / `208,160` completed / `27,082` dropped; `237,439` sustained |
| All `.tex` files | Zero `\skeletonnote`, `TODO`, `FIXME`, or visible cover placeholders | Automated regex scan across all `.tex` files | Verified | 0 occurrences found |

---

## 4. Mathematical Consistency Verification

Cross-checked against `NOTATION.md` and canonical source code (`m4_ranker.py`, `m4_behavior.py`, `m5_selector.py`, `global_policy.py`, `global_cloud_storage.py`, previously audited in Batches 05B/06/08 and re-checked in 09B):
- Additive 32-D item embedding ($\mathbf{e}_i = \mathbf{b}_i + \mathbf{r}_{h(i)}$), 129-D per-token scoring features (`Linear(129,48)->GELU->Linear(48,2)`), 225-D prediction vector (`Linear(225,96)->LayerNorm->GELU->Dropout->Linear(96,1)`), reverse-rank recency $\rho_j$, denominator floor $10^{-8}$, masked empty-history padding ($T=1, L_{\mathrm{val}}=0, C_{\mathrm{MAC}}=27{,}984$).
- Recent-mode linear MAC formula $C_{\mathrm{MAC}}(\Keff) = 21{,}696 + 6{,}288\max(\Keff, 1)$ (`nn.Linear` hooks only, not full FLOPs); Fixed-50 nominal bound `336,096` MACs.
- Compiler action grid $\mathcal{K}_0 = \{0,1,5,10,20,50,100,2048\}$ distinct from 14-budget experimental sweep; quality scale `0.01`; normalization scales `(50, 800, 336,096)`; two-budget extreme-point existence proof scoped strictly to one expected average-resource constraint; exact SHA-256 64-bit threshold assignment `h < floor(p_b * 2^64)`.

---

## 5. Bibliography Verification Status (Independently Performed Live in Batch 09B)

All **24 / 24** entries in `references.bib` are cited in the report (`0` uncited, `0` undefined) and were queried live on 2026-12-09 against `https://api.crossref.org/works/<doi>` and `http://export.arxiv.org/api/query?id_list=<eprint>`:
- **23 / 23 peer-reviewed DOIs** resolved live (`HTTP 200`) with matching publication years and titles, including all seven 2026 publications (`guan2026makeitlong`, `guan2026sequenceo1`, `xia2026transactv2`, `zhang2026lain`, `katariya2026dprec`, `zhang2026esp`, `poslavsky2026vklsvd`), `rendle2023reducing`, `gao2022kuairand`, `gao2022kuairec`, `zhao2023d2co`, `ji2023leakage`, and `sun2023evaluation`.
- **1 preprint (`chen2021eta`)** resolved live on arXiv (`arXiv:2108.04468`) and is explicitly formatted as `@misc` with `note = {Preprint}` (not treated as peer-reviewed).
- **Abstract-only evidence boundary preserved:** `rendle2023reducing` retains explicit `*` boundary markings in Table E.1 where properties were not established from inspected publisher metadata/abstract.
- **Unresolved references:** None (`0`).

---

## 6. Application Hardening and Regression Results (Independently Performed in Batch 09B)

On `feature/policy-explorer` @ `3dd436b9ab6fa9da6b2f539685c67d71b3fad760`:
- **A1:** Replaced `1e-9` float tolerance with exact `global_policy.select()` uint64 threshold identity (`h < int(prob_b * 2**64)`), rejecting near-identical probabilities with distinct thresholds and preserving nonzero tiny probabilities as mixtures.
- **A2:** Replaced string-prefix static containment with resolved `Path.is_relative_to(static_root)` blocking sibling prefix directories (`static_secret/`) and encoded traversals (`%2e%2e`).
- **A3:** Enforced loopback-only host binding (`127.0.0.1`, `localhost`, `::1`); non-loopback hosts (`0.0.0.0`, `::`, LAN IPs, hostnames) are rejected with `ValueError` / CLI error.
- **A4:** Served exact archived extended Pareto datasets from `algorithmic_extended_pareto.csv` (all 125 compatible policies including 12 matched context-free operating points) and fixed filtered empirical frontier computation to preserve all exact objective ties.
- **A5:** Hardened HTTP JSON body parsing and field-type validation to return controlled HTTP 422/400 JSON errors.
- **Test suite:** **`52 passed in 1.71s`** (`~/shortvideo_history_efficiency/.venv/bin/python -m pytest apps/policy_explorer/tests -v`), verifying exact `<1e-12` parity across all **27 / 27** archived compiled plans (15 retrospective + 12 chronological).
- **Browser smoke check:** Verified live via headless Google Chrome against `PolicyExplorerServer`: Retrospective Budget-30 (`global_budget_30`), Chronological Budget-30 (`p_b = 0.61577457...`), custom plan (`average_tokens=37` → `archived_test_match: None`), extended Pareto view (`matched context-free` points), Scalability Lab (`578.9 req/s`), Evidence & Methodology (`17 Verified Pinned Artifacts`), and JSON export structure. Refreshed `apps/policy_explorer/screenshots/quality_resource_lab.png`.

---

## 7. Editorial and Pagination Corrections

- Drafted final standalone **Abstract** (`sections/00_abstract.tex`, **324 words** prose + 6 keywords, removing Executive Overview placeholder).
- Drafted complete **Chapter 9** (`sections/09_conclusion.tex`, ~1.0 page addressing RQ1–RQ4 proportionately plus prioritized limitations and 6 grounded future directions).
- Removed visible cover placeholders from `main.tex` (confirmed metadata only on cover; pending optional administrative fields documented in comments and Section 11 below); populated full PDF `hypersetup` metadata (`Title`, `Author`, `Subject`, `Keywords`).
- Removed superseded internal figure note from Appendix E (`appendices/E_supplementary_material.tex`) and eliminated orphaned subsection headings in Appendix C (`appendices/C_extended_results.tex`).
- Tightened duplicated protocol/table prose across Chapters 5–7 and Appendices B–D without altering global 11 pt Latin Modern typography, A4 margins (25 mm), or line spacing (`1.08`).

---

## 8. Final Visual Verification (All 35 Pages Inspected)

- Rendered all **35 pages** of `build/main.pdf` to PNG via `pdftoppm` and visually inspected every page (pp. 1–35) via `read_file`.
- Confirmed: clean confirmed-only cover (p. 1), crisp Abstract (p. 2), 1-page ToC (p. 3), clear figures/captions/tables/equations across Chapters 1–9 (pp. 4–25), clean 2-page References (pp. 26–27), clean Appendices A–E (pp. 28–35) with zero orphaned headings, zero clipping, zero text/legend overlaps, literal `--host 127.0.0.1 --port 8785` flags on p. 35.
- Verified via `pdffonts`: **17 / 17** included vector PDF figures have `0` unembedded fonts.
- Build log audit: `latexmk -g` exited `0` with **0 errors, 0 LaTeX warnings, 0 overfull/underfull hboxes, 0 Biber warnings, 0 duplicate labels**.

---

## 9. Actual Final Page Count and Allocations

- **Actual Final PDF Page Count:** **35 A4 pages** (`595.276 x 841.89 pts`, strictly within the 35-page hard maximum).
- **Front matter:** `3.00` pp. (Cover p. 1, Abstract p. 2, ToC p. 3).
- **Main body (Chapters 1–9):** `23.00` pp. (`Ch. 1`: 1.00, `Ch. 2`: 2.00, `Ch. 3`: 2.00, `Ch. 4`: 4.40, `Ch. 5`: 1.61, `Ch. 6`: 4.38, `Ch. 7`: 4.37, `Ch. 8`: 0.86, `Ch. 9`: 1.37 including Figure 8.1 float transition).
- **References:** `2.00` pp. (pp. 26–27, 24 entries).
- **Technical Appendices (A–E):** `8.00` pp. (`App. A`: 1.92, `App. B`: 2.20, `App. C`: 1.91, `App. D`: 0.88, `App. E`: 1.03).

---

## 10. Remaining Scientific and Operational Limitations

- Retrospective canonical splits contain verified temporal overlap; the corrected chronological cohort overlaps previously inspected examples and is not an untouched prospective deployment holdout.
- Chronological test history-token OOV is 71.82% (establishing absence from train-only vocabulary, not post-cutoff upload) and co-occurs with split and parameter differences.
- Bootstrap 95% CIs are pointwise and conditional on fitted checkpoints (omitting repeated-training variance and multiple testing).
- Serving benchmarks reflect single-host Docker containers (2 CPUs / 6 GiB), warm-access cloned-key storage snapshots, post-response `time.sleep` RPC delay injection, 5-minute sustained runs, and modeled resource proxies rather than multi-region clusters, cold disk I/O, energy, or monetary billing.
- *History Policy Explorer* requires locally reachable Git objects for pinned revisions `8561ac6` and `891dc1c` and does not compute new test AUC or live serving latency for arbitrary custom plans.

---

## 11. Pending Optional Cover Metadata (Awaiting Author Confirmation)

Omitted from the visible cover page (retained only in `main.tex` source comments):
1. School / Department / Laboratory affiliation.
2. Academic Supervisor name(s) and title(s).
3. Research Partner / Organization (if applicable).

Explicitly authorized visible cover metadata added in Final Polish Patch:
- **Date:** `[Date]` (the sole remaining intentional visible placeholder pending final submission date).
- **Repository:** Clickable verified HTTPS URL `https://github.com/nguyenquangtrunghieu2k7-coder/shortvideo_history_efficiency`.

---

## 12. Reproduction Instructions

- **Rebuild report PDF (requires no model retraining or benchmark execution):**
  ```bash
  cd ~/Documents/ShortVideo-Technical-Report && latexmk -g
  ```
- **Launch local History Policy Explorer:**
  ```bash
  cd ~/Documents/ShortVideo-Policy-Explorer
  ~/shortvideo_history_efficiency/.venv/bin/python -m apps.policy_explorer --host 127.0.0.1 --port 8785
  ```
- **Run full application test suite (52 tests):**
  ```bash
  cd ~/Documents/ShortVideo-Policy-Explorer
  ~/shortvideo_history_efficiency/.venv/bin/python -m pytest apps/policy_explorer/tests -v
  ```

---

## 13. Final Polish Patch Record (Presentation, Precision, and Figure Readability)

- **Three Clipped Figures Regenerated (PDF + SVG, `bbox_inches="tight", pad_inches=0.1` targeted override; unaffected plots untouched):**
  1. `Figure 2.1` (`fig_bg_02_history_mechanisms`): wrapped bottom italic note onto two centered lines inside `[0, 12.2]`, expanded bottom margin (`ylim=(-0.70, 5.12)`), `clip_on=False`.
  2. `Figure 3.1` (`fig_data_01_02_pipeline_and_window`): extended panel (b) lower y-limit (`ylim=(-0.34, 3.08)`), repositioned `Effective length K_eff = min(K, N)` cleanly with `clip_on=False`.
  3. `Figure A.1` (`fig_data_03_characterization`): widened panel (b) (`width_ratios=[1.38, 1.08]`) and wrapped title onto two lines `(b) Chronological OOV Rate / (Train-Only Vocab.)`.
- **Typography & Editorial Fixes:**
  - §4.2: replaced repetitive mode list with five unique modes (`recent`, `semantic`, `prune`, `merge`, `hybrid`) and explicit `2:2:1:1:1` sampling weights.
  - §4.4: removed leaked LaTeX fragment filename `tab_arch_calibration.tex`, referencing `calibration.json` only.
  - Table 7.1 (`tab_sys_native_matched.tex`): verified Fixed-50 displays `2,537.4` (comma thousands separator, consistent across all 10 throughput entries) in source, `pdftotext`, and rendered PDF.
  - Appendix E.2: formatted launch command on a single clean indented monospace line (`python -m apps.policy_explorer --host 127.0.0.1 --port 8785`) verified via `pdftotext` and visual inspection.
- **Numerical Precision & Over-Hedging Polish:**
  - Standardized AUC, gAUC, Log Loss, paired differences, and 95% CI endpoints in Abstract and main-body prose (including Ch. 5–9) to 4 decimal places rounded from authoritative full-precision values; preserved 6-decimal precision in Appendix C.1 and worked calibration derivations in §4.4 / §8.
  - Trimmed repetitive defensive parentheticals while keeping general boundaries in Section 5 and Section 9.2 and preserving all substantive caveats.
- **Cover Metadata & Build Verification:**
  - Added `Date: [Date]` and clickable wrapped `Repository` URL on p. 1 (`main.tex`).
  - Verified `build/main.pdf`: **35 A4 pages**, **0 LaTeX errors, 0 warnings, 0 overfull/underfull hboxes, 0 Biber warnings**, visually inspected across all affected pages.
  - Immutable research branches (`8561ac6`, `891dc1c`) and application branch (`3dd436b`) remain unmodified.

