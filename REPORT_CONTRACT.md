# REPORT_CONTRACT.md — Persistent Technical Report Specification

## 1. Project Identity and Provenance

- **Title:** Adaptive Behavioral History Management for Resource-Efficient Short-Video Recommendation
- **Author:** Nguyen Quang Trung Hieu
- **Institution:** Hanoi University of Science and Technology
- **Report workspace:** `~/Documents/ShortVideo-Technical-Report`
- **Research repository:** `~/shortvideo_history_efficiency`
- **Canonical release branch:** `release/global-policy-v1-clean`
- **Verified evidence revision:** `8561ac6790066b39171c30f026ad4118644eda8d`
- **Report Git branch:** `report/technical-report` (dedicated orphan branch in `https://github.com/nguyenquangtrunghieu2k7-coder/shortvideo_history_efficiency`, keeping the local report workspace separate and leaving `release/global-policy-v1-clean` untouched)

Keep the report workspace strictly separate from the research repository. Preserve all existing experimental results, selected models, runtime artifacts, and the final architecture. Never overwrite existing files without first creating a backup in `backups/`.

---

## 2. Report Objective

The technical report must simultaneously:

1. Explain the complete research project to readers with introductory AI knowledge.
2. Present a rigorous scientific investigation.
3. Explain the rationale behind the selected architecture and implementation.
4. Demonstrate the final framework through verified experimental evidence.
5. Address the supervisors' three evaluation requirements: scalability, quality–resource frontiers, and controlled history policy comparison.
6. Communicate technical relevance without speculative business claims.

**Core framing rules:**
- The final implemented framework must remain the central subject.
- This is a technical research report, not a chronological development log, marketing document, or commercial proposal.
- **Do not** include a standalone Business Implications chapter.

---

## 3. Approved Research Questions

Preserve the following four research questions **verbatim** unless the author explicitly requests revisions:

- **RQ1.** How much historical information is necessary to preserve recommendation quality?
- **RQ2.** Which history-selection strategies offer favorable quality–resource trade-offs?
- **RQ3.** Can business preferences be translated into efficient serving policies without retraining the ranker?
- **RQ4.** How does the proposed framework behave under increasing storage size, concurrency, and network constraints?

Each research question must be explicitly connected to its experimental methodology, verified evidence, results, and conclusion.

---

## 4. Scientific Writing Style

- Write in formal, precise, natural academic English.
- Integrate experimental conditions and scope restrictions directly into each scientific claim rather than appending repetitive defensive disclaimers.
  - *Preferred:* "Under a two-CPU container allocation and 32 concurrent workers, the proposed policy achieved a median throughput of 578.9 requests/s."
  - *Avoid:* "The proposed system is highly scalable. However, it should be noted that this does not necessarily demonstrate production scalability."
- Use concise, coherent paragraphs with technically precise transitions between sections.
- Explain the significance of every major result.
- Avoid promotional language, exaggerated adjectives, generic AI-generated introductions, repetitive summaries, and unnecessary bullet lists in the main prose.
- Do not claim causation from descriptive observations alone.
- Do not claim universal superiority or state-of-the-art performance without appropriate evidence.
- Preserve material scientific limitations while stating them compactly.
- **Never** mention personal execution incidents, laptop sleep, interrupted sessions, or debugging history anywhere in the reader-facing report; keep execution audit details outside the report.

---

## 5. Educational Writing Approach

Assume the reader understands basic supervised learning (features, labels, loss functions, train/validation/test splits, classification metrics) but may be unfamiliar with recommendation systems, embeddings, attention, efficient storage retrieval, adaptive history selection, and Pareto optimization.

For every essential technical concept, explain:
1. What it is.
2. Why it is relevant to this project.
3. How it works.
4. What role it plays in the selected framework.

Introduce concepts before using their terminology. Keep theoretical background compact and directly relevant—do not turn the report into a general machine-learning or database textbook. Use small worked examples when they materially improve comprehension.

---

## 6. Architecture and Terminology

Use descriptive names rather than internal milestone identifiers in the main prose.

**Approved terminology:**
- Shared Behavioral Ranker
- Full History
- Fixed-K
- Random Selection
- Semantic Selection
- Lazy Adaptive Selection
- Learned Adaptive Selection
- Global History Policy (GHP)

**Framing rules:**
- The **Global History Policy (GHP)** is the central proposed method.
- Map approved descriptive names to actual repository implementations in `EVIDENCE_REGISTRY.md`.
- Internal labels (`M4`, `M5`, `M6`) may appear only in reproducibility references or compact artifact mappings where necessary; readers must not be required to memorize milestone numbers.
- Do not narrate every historical selector iteration. Present earlier optimized adaptive approaches as design alternatives, strong experimental comparators, and evidence supporting the final design decisions, proportionate to their role.
- **Do not** imply that Global History Policy performs learned request-dependent contextual selection.
- Avoid unnecessary emphasis on contextual feature engineering or labels not required by the final architecture.

---

## 7. Mathematical Presentation

Maintain `NOTATION.md` as the authoritative notation registry.

- Define every symbol, index, variable, and operator near its first use.
- Explain mathematical expressions compactly in surrounding paragraphs; avoid long, repetitive symbol-definition lists after every equation.
- Verify all implementation-specific equations against the actual source code in `~/shortvideo_history_efficiency`.
- Explicitly distinguish:
  - General problem formulations vs. the precise implemented optimization objective.
  - Nominal budgets ($K$), effective history lengths ($K_{\mathrm{eff}}$), physically retrieved tokens, and model input tokens.
  - Compact summary payloads, logical bytes, actual RPC bytes, and physical I/O.
  - Linear MAC counts vs. complete FLOPs.
  - Validation expectations vs. realized test results.
- Use consistent units, mathematical typography, and equation references (`\cref{eq:...}`).
- Never introduce unsupported mathematical guarantees.

---

## 8. Figures and Tables

Maintain `FIGURE_TABLE_REGISTRY.md` as the authoritative visual registry.

### Document Visual Identity (Revised in Batch 02 — Authoritative)
- **Traditional minimal black-and-white academic style:** white pages, plain black text, plain black headings, plain black captions, and unobtrusive black citations and hyperlinks (no colored link boxes).
- **No decorative color** in the cover page or report body; no decorative horizontal rules beneath section headings; no promotional subtitles or internal development/batch/Git metadata on the visible cover.
- **Monochrome tables:** native LaTeX `booktabs` tables in black and white, with no color-filled cells, no vertical rules, and no ornamental lines.
- **Simple pagination:** prefer plain page numbers alone (or a minimal monochrome running header only if genuinely useful).

### Figures
- Color is permitted **only** in scientific plots, technical diagrams, and actual interface screenshots (Chapter 8) when it improves information transmission.
- Prefer vector PDF for LaTeX inclusion; retain SVG or reproducible plotting scripts in `figures/source/` or `scripts/`.
- Use embedded fonts and selectable text for reliable PDF text extraction and review.
- Maintain consistent typography, mathematical notation, and restrained colorblind-friendly plot palettes.
- Target a minimum practical label size of approximately 9 pt at final A4 print size.
- Use white backgrounds; distinguish methods with markers, line styles, and direct labels—not color alone.
- Avoid overlapping labels, excessive whitespace, and unnecessary decoration.
- Include axis units, experimental conditions, and informative captions (black text).
- Use screenshots **only** when demonstrating the actual interactive interface (Chapter 8).
- Every experimental figure must originate from verified source data. Clearly distinguish illustrative architecture diagrams from experimental measurements.
- Preserve the approved **Shared Behavioral Ranker** diagram concept: history items and candidate items share a representation combining behavioral vectors and learned hashed residuals; user embeddings participate in candidate-aware two-head history aggregation; feature interactions feed the prediction head. Generate the final diagram in a later batch directly from the verified implementation.

### Tables
- Use native monochrome LaTeX tables with `booktabs`; avoid vertical rules and color-filled cells.
- Align numerical columns with `siunitx` where appropriate and maintain consistent precision.
- Clearly distinguish measured, calculated, and expected quantities.
- Include reference columns, baseline-relative differences, and uncertainty intervals where useful; use **Full History** and **Fixed-50** as comparison references when scientifically appropriate.
- Avoid tables so wide that they require unreadably small font sizes.

---

## 9. Literature Review and Research Gap

Maintain `LITERATURE_MATRIX.md` and `references.bib`.

- Establish the research gap through the dedicated literature-review batch (Batch 01), not in Batch 00.
- Use verified primary publications, official dataset papers, and reliable publisher metadata.
- Cover: long-sequence recommendation, history retrieval, adaptive computation, history compression, resource-aware inference, and efficient serving.
- Compare the proposed framework with the closest relevant approaches.
- Verify titles, authors, years, venues, DOIs, and arXiv identifiers; explicitly distinguish peer-reviewed publications from preprints.
- Never invent citations or claim novelty merely because a related work has not yet been identified.
- **Introduction editorial scoping rule (added Batch 02):** Avoid broad categorical claims that prior literature does not support history-budget control. Scope all comparisons strictly to the inspected methods and emphasize the specific architectural integration and empirical question addressed by Global History Policy (GHP).

---

## 10. Scientific Evidence and Integrity

Maintain `EVIDENCE_REGISTRY.md`. For every material scientific claim, record: Claim ID, supporting artifact and revision, experimental configuration, metric and denominator, numerical result, supported interpretation, and relevant scientific scope.

**Integrity constraints:**
- Treat the verified canonical release (`8561ac6790066b39171c30f026ad4118644eda8d`) as the source of truth.
- Preserve all selected optimizations; never substitute unoptimized historical implementations for optimized baselines.
- Never pool incompatible native CPU, MPS, Docker, or network-emulation measurements.
- Never interpret resource proxies (read tokens, logical bytes, linear MACs, normalized cost index) as actual financial costs.
- Never describe synthetic history records as independent real users, or replayed HTTP requests as independent evaluation examples.
- Do not sum overlapping experiment categories or mix offered arrivals with completed requests.
- **Dual KuaiRand evaluation cohorts (finalized Batch 02/03):** Preserve both the canonical retrospective time-overlapping cohort (`8561ac6`, comprehensive 125-policy comparisons and matched system benchmarks) and the corrected strict-chronological cohort (`891dc1c`, primary temporal quality evidence) as explicitly separate retrospective cohorts. Never pool corrected chronological quality scores with canonical serving latencies, and uphold all four chronological interpretation boundaries recorded in `EVIDENCE_REGISTRY.md` (§3.9).
- Never omit material evidence merely to improve appearance. Propose or execute targeted experiments only in an approved batch.
- If any seeded value differs from its authoritative artifact, preserve the authoritative artifact value and log the discrepancy.

---

## 11. Report Structure, Format, and Length

- **Format:** A4, single-column LaTeX, 11 pt Latin Modern body font, clean academic margins, traditional minimal black-and-white academic typography (color restricted strictly to scientific plots, technical diagrams, and Chapter 8 interface screenshots).
- **Modular workspace convention (added Batch 03):** `main.tex` performs master assembly and imports chapters via `\input{sections/...}` (preferring `\input` over `\include` to avoid unnecessary forced page breaks). Substantial reusable tables reside under `tables/{background,dataset,architecture,evaluation,scalability}/`, vector PDFs under `figures/{background,architecture,dataset,evaluation,scalability,interface}/` with editable sources in `figures/source/`, and scripts under `scripts/{plotting,verification}/`. Create only directories needed for the active batch and avoid excessive fragmentation into one- or two-paragraph files.
- **Target length:** 27–29 pages.
- **Absolute maximum:** 30 pages (including cover, contents, figures, tables, references, and reproducibility information).
- Avoid unnecessary forced page breaks between chapters/sections; the page budget below is a planning allocation.

| Section | File | Provisional Pages |
|---|---|---:|
| Cover page | `main.tex` | 1 |
| Abstract and Concise Executive Overview | `sections/00_abstract.tex` | 1 |
| Table of Contents | `main.tex` | 1 |
| Chapter 1. Introduction | `sections/01_introduction.tex` | 1 |
| Chapter 2. Theoretical Background and Related Work | `sections/02_background.tex` | 3 |
| Chapter 3. Dataset and Problem Formulation | `sections/03_dataset_problem.tex` | 3 |
| Chapter 4. Proposed Framework *(technical core)* | `sections/04_proposed_framework.tex` | 5 |
| Chapter 5. Experimental Methodology | `sections/05_methodology.tex` | 2 |
| Chapter 6. History Policy and Quality–Resource Evaluation | `sections/06_quality_resource.tex` | 4 |
| Chapter 7. System Performance and Scalability | `sections/07_scalability.tex` | 4 |
| Chapter 8. Interactive Visualization and Policy Exploration | `sections/08_visualization.tex` | 1 |
| Chapter 9. Conclusion and Research Scope | `sections/09_conclusion.tex` | 1 |
| References and Reproducibility | `references.bib`, `sections/10_reproducibility.tex` | 2 |
| **Total provisional allocation** | | **29** |

- Chapter 4 is the technical core.
- Chapters 6 and 7 directly address the supervisors' three evaluation requirements.
- Chapter 8 demonstrates the actual implemented framework interactively rather than merely repeating benchmark tables.

---

## 12. Batch Execution Discipline

**Before each batch:**
1. Read `REPORT_CONTRACT.md`, `PROGRESS.md`, and relevant registries.
2. Back up any existing files that will be modified into `backups/`.
3. Inspect only the sources needed for the batch; reuse verified registry entries.

**During each batch:**
1. Preserve approved content and avoid redesigning completed chapters without cause.
2. Do not modify unrelated research components or run unrequested experiments.
3. Do not start subsequent batches automatically.

**After each batch:**
1. Compile with `latexmk` and resolve all newly introduced errors.
2. Verify layout, typography, cross-references, and actual PDF page count.
3. Update registries and `PROGRESS.md`.
4. Report the actual PDF page count, open issues, and decisions needing author approval, then stop.

