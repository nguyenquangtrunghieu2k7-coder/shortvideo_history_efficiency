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
├── CONTENT_MAP.md              # Main-body vs. appendix content relocation map
├── README.md                   # This file
├── main.tex                    # Master LaTeX entry point (sections/* + appendices/*)
├── preamble.tex                # Minimal black-and-white A4 typography & macros
├── references.bib              # Verified BibLaTeX bibliography (24 entries)
├── latexmkrc                   # latexmk build configuration (output in build/)
├── sections/                   # Modular main-body chapters (00 through 09, via \input)
├── appendices/                 # Modular technical appendices (A through E, via \input):
│   ├── A_dataset_integrity.tex #   Detailed splits, audits, and chronological OOV
│   ├── B_algorithmic_details.tex # Metric table & extended model/compiler derivations
│   ├── C_extended_results.tex  #   Extended Fixed-K, ablations, cohorts & matched tables
│   ├── D_system_reproducibility.tex # System config, telemetry & reproducibility
│   └── E_supplementary_material.tex # Extended related-work table & supplementary figs
├── figures/                    # Compiled vector PDF figures by topic:
│   ├── background/             #   Ch. 2 & App. E conceptual diagrams
│   ├── architecture/           #   Ch. 4 model, system & GHP compilation diagrams
│   ├── dataset/                #   Ch. 3 & App. A dataset construction & characterization
│   ├── evaluation/             #   Ch. 6 experimental quality–resource figures
│   ├── scalability/            #   [planned] Ch. 7 serving & scalability figures
│   ├── interface/              #   [planned] Ch. 8 interactive interface screenshots
│   └── source/                 #   Editable vector SVG sources
├── tables/                     # Reusable monochrome LaTeX booktabs fragments:
│   ├── background/             #   App. B metric definitions & App. E related-work table
│   ├── dataset/                #   App. A dual-cohort split statistics table
│   ├── architecture/           #   Ch. 4/App. B tensor & calibration table fragments
│   ├── evaluation/             #   Ch. 6 / App. C policy, ablation & cross-dataset tables
│   └── scalability/            #   [planned] Ch. 7 / App. D serving & storage tables
├── scripts/                    # Reproducible scripts (created as needed):
│   ├── plotting/               #   Vector figure-generation scripts
│   └── verification/           #   [planned] Targeted report verification scripts
├── build/                      # Compiled PDF (build/main.pdf) and aux files
└── backups/                    # Pre-edit timestamped backups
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

## Page Budget & Editing Policy

- **Author-approved page budget (Batch 07):** Main scientific body ~19–21 A4 pages; complete PDF ~32–34 pages (up to 35 pages acceptable; absolute maximum 35 pages including front matter, references, and technical appendices A–E).
- **Backup policy:** Before modifying any existing `.tex`, `.bib`, `.md`, or script file, copy the current version into `backups/` with a timestamped name. Follow the batch workflow documented in `AGENTS.md` and `REPORT_CONTRACT.md`.

