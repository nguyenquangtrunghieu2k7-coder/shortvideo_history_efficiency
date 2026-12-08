# AGENTS.md — Technical Report Workspace Instructions

This file governs all AI agents and automated contributors operating in:

`~/Documents/ShortVideo-Technical-Report`

## Mandatory Pre-Task Reading

Before performing **any** planning, writing, plotting, editing, or verification task in this workspace, you **must** read:

1. `REPORT_CONTRACT.md` — persistent scientific, stylistic, structural, mathematical, and visual rules.
2. `PROGRESS.md` — current batch status, verified build state, open issues, and author decisions.
3. The registries relevant to the current batch:
   - `EVIDENCE_REGISTRY.md` (claims, exact artifact metrics, terminology mapping, scope limits)
   - `NOTATION.md` (authoritative mathematical symbols and LaTeX macros)
   - `FIGURE_TABLE_REGISTRY.md` (planned/completed figures, tables, styling, provenance)
   - `LITERATURE_MATRIX.md` and `references.bib` (verified citations and literature comparison)
   - `CONTENT_MAP.md` (main-body vs. appendix content relocation map)

## Workspace Separation & Repository Safety

- **Research repository (read-only evidence source):** `~/shortvideo_history_efficiency`
  - Canonical release branch: `release/global-policy-v1-clean`
  - Verified evidence revision: `8561ac6790066b39171c30f026ad4118644eda8d`
- **Never** modify, overwrite, retrain, or rerun experiments inside `~/shortvideo_history_efficiency` unless an approved batch explicitly authorizes a targeted experiment or dashboard update.
- **Git publishing rule (author-approved):** This report workspace is version-controlled on its own dedicated orphan branch `report/technical-report` pushed to `https://github.com/nguyenquangtrunghieu2k7-coder/shortvideo_history_efficiency`, keeping the local workspace separate and leaving `release/global-policy-v1-clean` completely untouched.
- **Backup before edit:** Never overwrite existing files in this workspace without first saving a timestamped backup copy in `backups/`.

## Modular Workspace Organization & Main-Body vs. Appendix Architecture

- Follow the research-oriented technical report structure established in **Batch 05A** (and page-budget updated in **Batch 07**): a concise, independently understandable main scientific body (Chapters 1–9, ~19–21 pages) supported by modular technical appendices (`appendices/A_dataset_integrity.tex` through `appendices/E_supplementary_material.tex`, ~7–9 pages), targeting **32–34 pages** complete PDF with an **absolute maximum of 35 pages** (including front matter, references, and all appendices; evaluate appendices separately when assessing main-body conciseness).
- Keep all substantive chapter prose outside `main.tex` in `sections/*.tex` (Chapters `00`–`09`) and all technical appendix prose in `appendices/*.tex` (`A`–`E`), imported via `\input{...}` with continuous pagination and no standalone empty appendix divider page.
- Never use appendices to conceal essential methodological limitations, unfavorable findings, or conditions required to interpret main conclusions. Enforce the per-chapter Main-Body vs. Appendix allocation rules specified in `REPORT_CONTRACT.md` (§11b).
- Log every substantial content relocation, consolidation, or PDF exclusion in `CONTENT_MAP.md`.
- Import substantial reusable table fragments via `\input{tables/<topic>/...}` and vector figure assets via `\includegraphics{figures/<topic>/...}`.
- Follow the modular directory convention (`sections/`, `appendices/`, `figures/{background,architecture,dataset,evaluation,scalability,interface,source}/`, `tables/{background,dataset,architecture,evaluation,scalability}/`, `scripts/{plotting,verification}/`), creating only subdirectories needed for the active batch and avoiding over-fragmentation into 1–2 paragraph files.

## Batch Execution Discipline

1. Work on **one explicitly requested batch at a time**. Do not automatically start the next batch.
2. Inspect only the source files and artifacts required for the current batch; reuse previously verified entries in `EVIDENCE_REGISTRY.md`.
3. Preserve approved content and terminology; do not redesign completed chapters without a concrete reason.
4. Keep detailed execution audits, scratch checks, and debugging notes out of the reader-facing LaTeX report.
5. After every writing or structural batch:
   - Compile the document with `latexmk`.
   - Resolve all LaTeX, BibLaTeX/Biber, and cross-reference errors introduced by the batch.
   - Verify A4 page geometry, layout readability, and actual PDF page count (main body ~19–21 pages; complete PDF ~32–34 pages; absolute hard maximum 35 pages).
   - Update `PROGRESS.md` and the affected registries.
   - Report the page count, unresolved issues, and decisions requiring author input, then **stop and wait** for the next explicit batch instruction.

