# History Policy Explorer

**Subtitle:** Resource-Efficient Short-Video Recommendation  
**Branch:** `feature/policy-explorer` (isolated from immutable canonical release `release/global-policy-v1-clean`)

## Purpose

History Policy Explorer is a local, offline-capable scientific analytics web application for exploring the **Global History Policy (GHP)** framework developed in *Adaptive Behavioral History Management for Resource-Efficient Short-Video Recommendation*. It enables operators and reviewers to:

1. Compile Global History Policies interactively using the actual Python GHP compiler (`src.integration.global_policy.compile_policy`).
2. Inspect hard nominal caps versus validation-calibrated expected average-token constraints and deterministic SHA-256 budget assignment (`select`).
3. Explore archived offline quality–resource evidence across both retrospective and strict chronological KuaiRand-1K cohorts plus dataset-specific external refits.
4. Explore archived serving, concurrency, open-loop offered/sustained load, cloned-key storage scaling, and controlled network-sensitivity benchmarks.

This application is a **read-only research exploration tool**, not a production recommender control plane. It never invokes `publish()`, overwrites active policy documents, loads model checkpoints, or mutates any serving runtime.

## Architecture

- **Backend:** Python standard-library `ThreadingHTTPServer` (`apps/policy_explorer/server.py`), enforcing loopback-only binding (`127.0.0.1`, `localhost`, `::1`; non-loopback hosts are rejected) and path-aware static containment (`Path.is_relative_to`).
- **Compiler Integration:** `apps/policy_explorer/compiler_adapter.py` directly imports and executes `compile_policy` and `select` from `src/integration/global_policy.py` together with preference validation and constants from `src/integration/m5_selector.py`.
- **Evidence Provenance:** `apps/policy_explorer/evidence.py` loads 17 aggregate CSV/JSON artifacts read-only from pinned Git commits via `git show` and verifies every blob against SHA-256 digests recorded in `apps/policy_explorer/evidence_manifest.json`. Arbitrary Git paths are never exposed over HTTP.
- **Frontend:** Vanilla HTML, CSS, and JavaScript (`apps/policy_explorer/static/`) with native SVG scientific charts and hover tooltips. Runs completely offline with zero CDN dependencies.

## Repository and Calibration Provenance

| Cohort | Git Branch | Pinned Commit | Calibration Artifact | Fit Sample |
|---|---|---|---|---|
| Retrospective | `release/global-policy-v1-clean` | `8561ac6790066b39171c30f026ad4118644eda8d` | `reports/global_release_v1/calibration.json` | 4,366 val-fit requests |
| Chronological | `experiment/chronological-validation-v1` | `891dc1cf6caf652a2b52569172499dee8f720922` | `reports/experiments/chronological_validation_v1/calibration.json` | 4,219 val-fit requests (457 val users) |

Both pinned commits must be locally reachable in the Git object store (satisfied automatically inside this worktree of `~/shortvideo_history_efficiency`). No raw interaction histories, labels, credentials, model weights, or serving snapshots are required.

## Required Dependencies

Uses the existing research virtual environment (`~/shortvideo_history_efficiency/.venv`):
- Python 3.10+ (tested on Python 3.13.9)
- `numpy` (existing dependency required by `src/integration/global_policy.py`)
- `pytest` (for running the test suite)

## Local Launch Command

```bash
cd ~/Documents/ShortVideo-Policy-Explorer
~/shortvideo_history_efficiency/.venv/bin/python -m apps.policy_explorer --host 127.0.0.1 --port 8785
```

Open `http://127.0.0.1:8785` in a local browser. Press `Ctrl+C` to stop.

## Verified Desktop Screenshots

- `screenshots/policy_studio_budget30.png` — Policy Studio with canonical Retrospective Budget-30 compiled (`K ∈ {0, 50}`, `61.26%`, `30.00` tokens, exact archived match `global_budget_30`).
- `screenshots/quality_resource_lab.png` — Quality–Resource Lab showing the 14-budget Fixed-$K$ curve, 125-configuration Pareto frontier, and sortable table.
- `screenshots/scalability_lab.png` — Scalability Lab showing strictly separated Native CPU pilot, 1–32w concurrency scaling, and open-loop offered load.
- `screenshots/evidence_methodology.png` — Evidence & Methodology cohort definitions, boundaries, and 17-artifact SHA-256 manifest.

## Four Functional Views

1. **Policy Studio (default view):** Cohort toggle, 7 archived presets per cohort, interactive quality weight $\alpha$ (`cost_weight = 1 - alpha`), resource cost weights, hard nominal caps (`max_read_tokens`, optional `max_logical_bytes`, optional `max_linear_macs`), optional expected `average_tokens`, calibration-estimate KPIs, exact archived test-result matcher (never interpolates custom plans), interactive validation-calibration geometry scatter plot, hard-caps vs. expected-constraints inspection table, synthetic-key `select()` assignment demonstration, and read-only JSON export.
2. **Quality–Resource Lab:** Separate Retrospective and Chronological toggles, 14-budget Fixed-$K$ sensitivity chart with metric switching and archived 95% CIs (omitting nonexistent chronological gAUC/Log Loss CIs), Pareto frontier explorer (authoritative full-set vs. explicitly labeled filtered empirical frontier), sortable 125-configuration comparison table with equivalence classes, and KuaiRec 2.0 / VK-LSVD / WeChat D2Co cross-dataset refit cards.
3. **Scalability Lab:** Strictly separated Native CPU pilot (`native_matched_summary.csv`) vs. Published Docker 8w (`measured_canonical_points.csv`), 1–32 worker closed-loop concurrency scaling (showing Full History's unclipped saturation), open-loop offered load and 300 s sustained 30 s windows, isolated `1×–10×` cloned-key storage scaling (fixed vs. spanning), 5-environment controlled network sensitivity, and a separately labeled analytical link-delay calculator.
4. **Evidence & Methodology:** Cohort definitions, split-key discrepancy summary, train-only chronological vocabulary (`71.82%` test history-token OOV), methodological boundaries, and the complete SHA-256 allowlisted artifact ledger.

## Running Tests

```bash
cd ~/Documents/ShortVideo-Policy-Explorer
~/shortvideo_history_efficiency/.venv/bin/python -m pytest apps/policy_explorer/tests -v
```

The test suite contains **52 automated tests** covering exact parity across all **27 archived compiled plans** (15 retrospective + 12 chronological), exact SHA-256 uint64 assignment threshold matching (`h < int(prob_b * 2**64)`), hard-cap and average-token constraint validation, extended Pareto comparator scope, loopback-only host enforcement, path-aware static containment, and controlled HTTP error handling.

## Policy Document Export

Policy Studio provides separate copy/download controls for:
- **Input Policy Document (`policy_input_<cohort>.json`):** `{"revision", "preferences", "average_tokens"}` suitable for operator review and deliberate downstream deployment under existing publication validation and monotonically increasing revision rules.
- **Compiled Plan (`compiled_plan_<cohort>.json`):** Full output returned by `compile_policy()`.

## Scientific Interpretation Boundaries

- **Calibration estimates** (`expected_tokens`, `expected_logical_bytes = 16 * expected_tokens`, exact calibration-row `expected_linear_macs`, `expected_bce`) describe validation-fit expectations, not realized test metrics, predicted test AUC, predicted HTTP latency, monetary cloud costs, or fleet-wide guarantees.
- Custom compiled plans without an exact SHA-256 assignment-threshold match to an archived evaluated plan display *"No archived test evaluation for this exact plan."* Test metrics are never interpolated, and numerically close mixture probabilities with distinct uint64 thresholds are not falsely labeled exact matches.
- In Quality–Resource Lab, the unfiltered retrospective Pareto view plots exact archived coordinates and non-dominated membership from `algorithmic_extended_pareto.csv` (all 125 compatible configurations including 12 matched context-free operating points); family filtering switches to an explicitly labeled filtered empirical frontier preserving exact objective ties.
- Synthetic keys (`demo-0001..demo-0100`) illustrate deterministic SHA-256 assignment and are not dataset users; no engagement probability is fabricated.
- Scalability Lab visualizes archived single-host benchmarks (`8561ac6`), not live monitoring; native CPU and Docker timings are never pooled, and client queue p95 is never summed with response p95.
