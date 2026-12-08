# ShortVideo-Technical-Report

LaTeX technical report workspace for:

**Adaptive Behavioral History Management for Resource-Efficient Short-Video Recommendation**  
Author: Nguyen Quang Trung Hieu — Hanoi University of Science and Technology

## Workspace Separation & Provenance

- **Report workspace:** `~/Documents/ShortVideo-Technical-Report`
- **Research repository (read-only evidence source):** `~/shortvideo_history_efficiency`
  - Canonical release branch: `release/global-policy-v1-clean`
  - Verified evidence revision: `8561ac6790066b39171c30f026ad4118644eda8d`
- **Git branch for this report:** `report/technical-report` (orphan branch on `https://github.com/nguyenquangtrunghieu2k7-coder/shortvideo_history_efficiency`, keeping the research branch untouched)

## Directory Layout

```text
ShortVideo-Technical-Report/
├── AGENTS.md                   # Mandatory instructions for future agents
├── REPORT_CONTRACT.md          # Persistent writing, math, visual, and integrity rules
├── PROGRESS.md                 # Batch status, build telemetry, open decisions
├── NOTATION.md                 # Authoritative mathematical notation registry
├── EVIDENCE_REGISTRY.md        # Verified scientific claims and terminology mappings
├── FIGURE_TABLE_REGISTRY.md    # Visual style rules and figure/table registry
├── LITERATURE_MATRIX.md        # Verified literature review comparison matrix
├── RESEARCH_GAP_DRAFT.md       # Research gap synthesis and contribution framing
├── EVALUATION_INTEGRITY.md     # Split-key verification and chronological audit
├── README.md                   # This file
├── main.tex                    # Master LaTeX entry point (includes sections/*)
├── preamble.tex                # Minimal black-and-white A4 typography & macros
├── references.bib              # Verified BibLaTeX bibliography (24 entries)
├── latexmkrc                   # latexmk build configuration (output in build/)
├── sections/                   # Modular report chapters (00 through 10)
├── figures/                    # Compiled vector PDF figures (and source/ for SVGs)
├── tables/                     # Reusable monochrome LaTeX table fragments
├── scripts/                    # Reproducible figure/table generation scripts
├── build/                      # Compiled PDF (build/main.pdf) and aux files
└── backups/                    # Pre-edit file backups
```

## Compilation Instructions

Requires a local TeX Live installation with `latexmk`, `pdflatex`, and `biber` (verified on TeX Live 2026).

### Standard build

```bash
cd ~/Documents/ShortVideo-Technical-Report
latexmk
```

The compiled PDF is written to `build/main.pdf`.

### Force full rebuild

```bash
latexmk -g
```

### Clean auxiliary files (keep PDF)

```bash
latexmk -c
```

### Clean all build outputs (including PDF)

```bash
latexmk -C
```

### Check page count and page dimensions

```bash
pdfinfo build/main.pdf | grep -E "Pages|Page size"
```

## Editing and Backup Policy

Before modifying any existing `.tex`, `.bib`, `.md`, or script file, copy the current version into `backups/` with a timestamped name. Follow the batch workflow documented in `AGENTS.md` and `REPORT_CONTRACT.md`.

