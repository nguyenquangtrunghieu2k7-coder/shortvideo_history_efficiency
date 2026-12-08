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

### Selectively Adopted Research-Thesis Writing Principles (Added Batch 05A)
- **Adopted:** Develop one principal idea per paragraph with logically connected supporting sentences; connect problem, limitations, research direction, and contributions in the Introduction; keep Background strictly relevant; frame Related Work around methodological strengths, limitations, and motivation; open Proposed Method with an overview diagram and end-to-end workflow before component details; use pseudocode to supplement rather than replace algorithmic explanation; explain baseline selection, configurations, conditions, and repetitions in Experimental Methodology; interpret, compare, and discuss every major result rather than merely listing numbers; ensure every retained figure, table, equation, and citation serves a clear purpose and is referenced; keep Conclusions focused on established findings, unresolved limitations, and future directions; and write the eventual English abstract at ~200–350 words covering problem, direction, proposed solution, contributions, and quantitative findings.
- **Explicitly Not Adopted:** Graduation-thesis page minimums (e.g., 3–6-page Introduction or lengthy standalone theory chapter), duplicate cover/signature/declaration/acknowledgment forms, Vietnamese front matter, standalone Lists of Figures/Tables, mandatory repetitive chapter-summary subsections, physical binding constraints, or changing the BibLaTeX/Biber numerical citation toolchain.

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

## 11. Report Structure, Format, and Length (Updated Batch 07)

- **Format:** A4, single-column LaTeX, 11 pt Latin Modern body font, clean academic margins, traditional minimal black-and-white academic typography (color restricted strictly to scientific plots, technical diagrams, and Chapter 8 interface screenshots).
- **Research-oriented hierarchy:** Concise, independently understandable main scientific body (~19–21 pages) plus modular technical appendices A–E (~7–9 pages) under continuous pagination with `\appendix` after References and no blank standalone Appendix divider page. Appendices provide mathematical depth, implementation detail, extended evidence, and reproducibility—evaluated separately when assessing main-body conciseness—and never conceal material limitations, adverse findings, or interpretation boundaries required by main conclusions.
- **Modular workspace convention:** `main.tex` performs master assembly and imports chapters via `\input{sections/...}` (`00`–`09`) and technical appendices via `\input{appendices/...}` (`A`–`E`). Substantial reusable tables reside under `tables/{background,dataset,architecture,evaluation,scalability}/`, vector PDFs under `figures/{background,architecture,dataset,evaluation,scalability,interface}/` with editable sources in `figures/source/`, and scripts under `scripts/{plotting,verification}/`. Log all structural content relocations in `CONTENT_MAP.md`.
- **Target length (author-revised Batch 07):** Main scientific body **~19–21 A4 pages**; complete PDF **~32–34 pages** (up to 35 acceptable); **absolute maximum: 35 pages** (including cover, abstract, contents, main body, references, and all appendices). Use the increased allowance for meaningful experimental analysis, figures, tables, and supporting evidence—never to pad introductory chapters, repeat definitions, or force the PDF to reach 35 pages.
- Avoid unnecessary forced page breaks between chapters/sections; prioritize readability and never shrink global body font, margins, figure labels, or line spacing to artificially hit page targets. Track actual allocations separately from planned allocations in `PROGRESS.md`.

| Component | File(s) | Planned Pages (Batch 07) |
|---|---|---:|
| Cover, Abstract and Contents | `main.tex`, `sections/00_abstract.tex` | 3.0 |
| 1–3. Intro, Background & Dataset/Problem *(completed)* | `sections/01..03*.tex` | 4.88 *(actual)* |
| 4. Proposed Framework *(completed)* | `sections/04_proposed_framework.tex` | 4.44 *(actual)* |
| 5. Experimental Methodology *(completed)* | `sections/05_methodology.tex` | 2.17 *(actual)* |
| 6. Quality–Resource Evaluation | `sections/06_quality_resource.tex` | 3.5–4.0 |
| 7. System Performance and Scalability | `sections/07_scalability.tex` | 3.5–4.0 |
| 8. Interactive Visualization | `sections/08_visualization.tex` | 0.5–0.75 |
| 9. Conclusion | `sections/09_conclusion.tex` | 0.5–0.75 |
| References | `references.bib` | ~2.0 |
| Technical Appendices (A–E) | `appendices/A..E.tex` | ~7.0–9.0 |
| **Total planned allocation** | | **~32–34 (max 35)** |

### 11b. Main-Body vs. Appendix Allocation Rules (Persistent for Future Batches)

- **Appendix A (`appendices/A_dataset_integrity.tex`):** Detailed 6-row split statistics, exact UTC boundaries and millisecond gaps, causal-history reconstruction audit, event-identity discrepancy, corrected chronological protocol details, and full vocabulary/OOV denominators and distribution plots.
- **Chapter 4 (Proposed Framework) vs. Appendix B (`appendices/B_algorithmic_details.tex`):**
  - *Main body:* Overall architecture diagram, Shared Behavioral Ranker, essential behavioral representation and attention mathematics, exact GHP compiler objective and constraints, fixed and two-budget mixture solutions, deterministic assignment, indexed bounded serving path, and design rationale.
  - *Appendix B:* Metric-definition reference table, extended derivations, tensor-by-tensor specifications, detailed pseudocode, supporting selector/retrieval mechanisms, and full resource-accounting formulas.
- **Chapter 5 (Experimental Methodology) vs. Appendices:**
  - *Main body:* Evaluation protocols, baseline selection, comparison fairness, calibration methodology, metrics and statistical uncertainty, and essential workload/hardware conditions.
  - *Appendices (B/D):* Full hyperparameters, detailed environment configurations, complete experimental grids, and reproduction instructions.
- **Chapter 6 (Quality–Resource Evaluation) vs. Appendix C (`appendices/C_extended_results.tex`):**
  - *Main body:* Representative baseline results, main fixed-budget trends, principal Pareto frontiers, GHP budget calibration, chronological evaluation findings, comparisons with optimized alternatives, and cross-dataset findings needed to support conclusions (every result interpreted and tied to RQ1–RQ3).
  - *Appendix C:* Extended tables, secondary frontiers, additional ablations, cohort-level analysis, and additional uncertainty estimates. Do not dump all 125 configurations into the PDF; reference authoritative repository artifacts (`unified_policies.csv`).
- **Chapter 7 (System Performance and Scalability) vs. Appendix D (`appendices/D_system_reproducibility.tex`):**
  - *Main body:* Essential matched serving comparisons, concurrency scaling, offered-load and sustained-load findings, storage cardinality scaling, and network-sensitivity findings (tied to RQ4).
  - *Appendix D:* Detailed telemetry, hardware/Docker/network/storage benchmark configurations, extended numerical tables, terminology-to-artifact mappings (`M4`/`M5`/`M6`/`Global Policy v1`), hashes/digests, and reproduction commands.
- **Appendix E (`appendices/E_supplementary_material.tex`):** Extended related-work comparison table, supplementary serving-resource diagram, and optional supplementary interface material only if justified in Chapter 8.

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

