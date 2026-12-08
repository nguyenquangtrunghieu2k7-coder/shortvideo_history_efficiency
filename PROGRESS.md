# PROGRESS.md — Technical Report Build & Batch Tracker

## Current Status

- **Completed batches:**
  - Batch 00 — Technical Report Initialization (**APPROVED**, commit `ba0dcbff36a2e5eba9cb68193ff9af13eda23f1e`)
  - Batch 01 — Focused Literature Review and Research Gap (**COMPLETE**, awaiting author review)
- **Next batch:** Batch 02 — Targeted Temporal Split Verification and Data/Methodology Audit *(awaiting explicit author instruction)*
- **Last updated:** 2026-12-08

---

## Workspace & Build Summary

- **Workspace path:** `~/Documents/ShortVideo-Technical-Report` (`/Users/nguyenquangtrunghieu/Documents/ShortVideo-Technical-Report`)
- **Research repository (untouched):** `~/shortvideo_history_efficiency` (`release/global-policy-v1-clean`, commit `8561ac6790066b39171c30f026ad4118644eda8d`)
- **Report Git branch:** `report/technical-report` (orphan branch on `https://github.com/nguyenquangtrunghieu2k7-coder/shortvideo_history_efficiency`; `build/main.pdf` tracked per author approval)
- **Compilation command:** `cd ~/Documents/ShortVideo-Technical-Report && latexmk`
- **PDF output path:** `~/Documents/ShortVideo-Technical-Report/build/main.pdf`
- **Current skeleton page count:** **7 pages** (layout intentionally unchanged in Batch 01; 3 front matter + 4 body skeleton pages; target final length 27–29 pages, hard max 30 pages)
- **Verified build & bibliography checks:**
  - `biber --tool --validate-datamodel references.bib`: **0 errors, 0 warnings** (24 unique entries, 23 unique verified DOIs, 1 preprint `chen2021eta`)
  - `latexmk -g`: exit code `0`, A4 (`595.276 x 841.89 pts`), no artificial citations inserted into skeleton

---

## Batch 01 Literature Verification Summary

- **Total verified publications:** **24** (23 peer-reviewed; 1 preprint: `chen2021eta`)
- **Full-text verified:** **13** (`antaris2021sar`, `zhang2026lain`, `katariya2026dprec`, `guan2026makeitlong`, `guan2026sequenceo1`, `xia2026transactv2`, `gupta2021recpipe`, `zhang2026esp`, `pi2020sim`, `chen2021eta`, `chang2023twin`, `si2024twinv2`, `poslavsky2026vklsvd`)
- **Abstract & primary publisher metadata verified:** **11** (`zhou2018din`, `he2023ubmsurvey`, `qin2020ubr4ctr`, `cao2022sdim`, `rendle2023reducing`, `gupta2020deeprecsys`, `gao2022kuairand`, `gao2022kuairec`, `zhao2023d2co`, `ji2023leakage`, `sun2023evaluation`)
- **Unresolved full-text item:** `rendle2023reducing` (`10.1145/3600097`, ACM TORS Vol. 1 No. 3 Art. 14) is behind the ACM Digital Library paywall; unverified internal details are explicitly marked *"not established from the inspected material"*.
- **Dataset provenance verified:** KuaiRand-1K (`gao2022kuairand`), KuaiRec 2.0 (`gao2022kuairec`), VK-LSVD `up0.001_ip0.001` (`poslavsky2026vklsvd`, WWW '26), and WeChat D2Co (`zhao2023d2co`, RecSys '23 — preprocessed WeChat Channels / Big Data Challenge exposure logs, not an independent platform name).

---

## Files Created / Updated in Batch 01

- **Created:** `RESEARCH_GAP_DRAFT.md`
- **Updated:**
  - `LITERATURE_MATRIX.md` (search log, 5-mechanism taxonomy, 14-row categorical comparison matrix, supporting references, condensed half-A4-page `TAB-01` draft)
  - `references.bib` (24 verified BibLaTeX entries validated with Biber)
  - `EVIDENCE_REGISTRY.md` (added Section 3.8 dataset provenance & temporal leakage boundaries: `EV-LIT-01`, `EV-LIT-02`)
  - `FIGURE_TABLE_REGISTRY.md` (updated `TAB-01` design specification)
  - `.gitignore` (enabled tracking `build/main.pdf`)
  - `PROGRESS.md`
  - `build/main.pdf` (rebuilt and tracked)

---

## Decisions Requiring Author Approval

1. **Research gap, contribution framing, and "Adaptive" terminology (`RESEARCH_GAP_DRAFT.md`):** Approve the proposed research-gap paragraph, the four calibrated contributions, the explicit policy-level vs. request-level definition of "Adaptive", and the compact `TAB-01` comparison table.
2. **Optional full-text check for `rendle2023reducing`:** Confirm whether the author has institutional ACM DL access to check full-text details of Rendle & Zhang (2023) (`10.1145/3600097`), or keep its current conservative abstract/metadata scoping.
3. **Cover page placeholders (`main.tex`):** Still pending from Batch 00 (School/Department/Lab, Supervisor(s), Research Partner, Submission Date).
4. **Next batch authorization:** Confirm readiness to proceed to Batch 02 (targeted temporal split-key verification and data/methodology preparation).
