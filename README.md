# ShortVideo-Technical-Report

LaTeX technical research report workspace for:

**Adaptive Behavioral History Management for Resource-Efficient Short-Video Recommendation**  
Author: Nguyen Quang Trung Hieu — Hanoi University of Science and Technology

## Workspace Separation & Provenance

- **Technical report workspace:** `~/Documents/ShortVideo-Technical-Report` (`report/technical-report`)
- **Final compiled PDF:** `~/Documents/ShortVideo-Technical-Report/build/main.pdf` (**35 A4 pages**, complete)
- **Canonical research repository (immutable):** `~/shortvideo_history_efficiency`
  - Canonical release branch: `release/global-policy-v1-clean` @ `8561ac6790066b39171c30f026ad4118644eda8d`
  - Strict chronological cohort: `experiment/chronological-validation-v1` @ `891dc1cf6caf652a2b52569172499dee8f720922`
- **Interactive *History Policy Explorer* worktree:** `~/Documents/ShortVideo-Policy-Explorer`
  - Application branch: `feature/policy-explorer` @ `3dd436b9ab6fa9da6b2f539685c67d71b3fad760`

## Directory Layout

```text
ShortVideo-Technical-Report/
├── AGENTS.md                   # Persistent agent instructions
├── REPORT_CONTRACT.md          # Scientific, stylistic, math, and visual rules
├── PROGRESS.md                 # Final batch completion and page-allocation ledger
├── FINAL_AUDIT.md              # Final scientific, bibliography, visual, and release audit
├── NOTATION.md                 # Authoritative mathematical notation registry
├── EVIDENCE_REGISTRY.md        # Verified quantitative claims and terminology mappings
├── FIGURE_TABLE_REGISTRY.md    # Visual style rules and figure/table registry
├── LITERATURE_MATRIX.md        # Verified literature review comparison matrix
├── RESEARCH_GAP_DRAFT.md       # Research gap synthesis and contribution framing
├── EVALUATION_INTEGRITY.md     # Split-key verification and chronological audit
├── CONTENT_MAP.md              # Main-body vs. appendix content relocation map
├── main.tex                    # Master LaTeX entry point (sections/* + appendices/*)
├── preamble.tex                # Minimal black-and-white A4 typography & PDF metadata
├── references.bib              # Verified BibLaTeX bibliography (24 entries, all live-checked)
├── latexmkrc                   # latexmk build configuration (output in build/)
├── sections/                   # Modular main-body chapters (00 Abstract through 09 Conclusion)
├── appendices/                 # Modular technical appendices (A through E)
├── figures/                    # Compiled vector PDFs (17), Ch. 8 PNG screenshot, and SVGs
├── tables/                     # Reusable monochrome LaTeX booktabs fragments
├── scripts/plotting/           # Reproducible figure-generation scripts reading pinned Git blobs
├── build/main.pdf              # Final compiled 35-page A4 technical report
└── backups/                    # Local timestamped pre-edit backups (untracked)
```

## Rebuilding the Report PDF

Rebuilding `build/main.pdf` from tracked report assets requires **no model retraining, benchmark execution, raw datasets, or model checkpoints**—only a local TeX Live installation with `latexmk`, `pdflatex`, and `biber` (verified on TeX Live 2026):

```bash
cd ~/Documents/ShortVideo-Technical-Report
latexmk -g
```

Verify final page count and A4 geometry:

```bash
pdfinfo build/main.pdf | grep -E "Pages|Page size|Title|Author"
```

Regenerating vector plots from scratch (`scripts/plotting/*.py`) reads read-only aggregate CSV/JSON artifacts directly from pinned commits `8561ac6` and `891dc1c` inside `~/shortvideo_history_efficiency`.

## Launching & Testing *History Policy Explorer*

```bash
# Launch locally (loopback-only, offline, zero CDN)
cd ~/Documents/ShortVideo-Policy-Explorer
~/shortvideo_history_efficiency/.venv/bin/python -m apps.policy_explorer --host 127.0.0.1 --port 8785

# Run all 52 automated tests (27/27 archived-plan exact parity)
~/shortvideo_history_efficiency/.venv/bin/python -m pytest apps/policy_explorer/tests -v
```

## Reproducibility Scope & Untracked Artifacts

- Private raw datasets, trained PyTorch model checkpoints, signing keys, credentials, virtual environments, and serving SQLite snapshots are **not** distributed in this report workspace.
- Rebuilding `build/main.pdf` is fully self-contained using tracked LaTeX sources, vector PDFs, and the verified interface screenshot.
- Running `scripts/plotting/*.py` or *History Policy Explorer* requires locally reachable Git objects for pinned revisions `8561ac6` and `891dc1c` (no raw data or checkpoints required).
- Optional administrative cover fields (School/Department, Supervisor(s), Research Partner, Official Submission Date) remain unconfirmed and are recorded in `FINAL_AUDIT.md` and `main.tex` comments rather than visible placeholders.
