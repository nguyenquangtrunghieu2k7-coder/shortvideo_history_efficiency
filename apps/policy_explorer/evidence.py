"""Allowlisted, SHA-256-verified read-only loader for pinned Git evidence artifacts."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import subprocess
from pathlib import Path
from typing import Any

MANIFEST_PATH = Path(__file__).resolve().parent / "evidence_manifest.json"
DEFAULT_REPO_ROOT = Path(__file__).resolve().parents[2]

SUPPORTED_COHORTS = ("retrospective", "chronological")


class EvidenceError(RuntimeError):
    """Raised when a pinned evidence artifact is unavailable or fails integrity checks."""


def _parse_optional_float(val: str | None) -> float | None:
    if val is None:
        return None
    s = val.strip()
    if not s or s.lower() in {"none", "null", "nan", "na"}:
        return None
    return float(s)


def _parse_optional_int(val: str | None) -> int | None:
    if val is None:
        return None
    s = val.strip()
    if not s or s.lower() in {"none", "null", "na"}:
        return None
    return int(float(s))


def _parse_bool(val: str | None) -> bool:
    return (val or "").strip().lower() in {"true", "1", "yes"}


def effective_assignment_signature(k_a: int, k_b: int, prob_b: float) -> tuple[str, int, int, int]:
    """Compute exact global_policy.select() assignment identity using the 64-bit threshold.

    Matches src/integration/global_policy.py verbatim:
        h = int.from_bytes(sha256(("global-v1:" + key).encode()).digest()[:8], "big")
        return k_b if h < int(prob_b * 2**64) else k_a
    """
    ka = int(k_a)
    kb = int(k_b)
    p = float(prob_b)
    threshold = int(p * (1 << 64))
    if ka == kb or threshold <= 0:
        return ("fixed", ka, ka, 0)
    if threshold >= (1 << 64):
        return ("fixed", kb, kb, 0)
    return ("mixture", ka, kb, threshold)


class EvidenceStore:
    """Read-only, manifest-allowlisted access to pinned research aggregate artifacts."""

    def __init__(
        self,
        repo_root: Path | str | None = None,
        manifest_path: Path | str | None = None,
    ) -> None:
        self.repo_root = Path(repo_root) if repo_root is not None else DEFAULT_REPO_ROOT
        self.manifest_path = Path(manifest_path) if manifest_path is not None else MANIFEST_PATH
        if not self.manifest_path.is_file():
            raise EvidenceError(f"Evidence manifest not found: {self.manifest_path}")
        self.manifest: dict[str, Any] = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        if "artifacts" not in self.manifest or not isinstance(self.manifest["artifacts"], dict):
            raise EvidenceError("Invalid evidence manifest schema: missing 'artifacts' object.")
        self._cache: dict[str, Any] = {}

    def list_allowlisted_keys(self) -> tuple[str, ...]:
        return tuple(self.manifest["artifacts"].keys())

    def get_artifact_meta(self, key: str) -> dict[str, Any]:
        if key not in self.manifest["artifacts"]:
            raise EvidenceError(f"Artifact key {key!r} is not in the explicit allowlist.")
        return dict(self.manifest["artifacts"][key])

    def _read_git_blob(self, revision: str, rel_path: str) -> bytes:
        try:
            proc = subprocess.run(
                ["git", "-C", str(self.repo_root), "show", f"{revision}:{rel_path}"],
                capture_output=True,
                check=True,
            )
            return proc.stdout
        except subprocess.CalledProcessError as exc:
            stderr = exc.stderr.decode("utf-8", errors="replace").strip()
            raise EvidenceError(
                f"Unavailable pinned Git object {revision[:7]}:{rel_path} "
                f"(repo={self.repo_root}): {stderr or 'git show failed'}"
            ) from exc
        except OSError as exc:
            raise EvidenceError(f"Failed executing git for {revision[:7]}:{rel_path}: {exc}") from exc

    def load_raw_bytes(self, key: str) -> bytes:
        meta = self.get_artifact_meta(key)
        raw = self._read_git_blob(meta["revision"], meta["path"])
        actual_sha = hashlib.sha256(raw).hexdigest()
        expected_sha = meta["sha256"]
        if actual_sha != expected_sha:
            raise EvidenceError(
                f"SHA-256 mismatch for allowlisted artifact {key!r}: "
                f"expected {expected_sha}, got {actual_sha}"
            )
        return raw

    def load_json(self, key: str) -> dict[str, Any]:
        if key in self._cache:
            return self._cache[key]
        meta = self.get_artifact_meta(key)
        if meta["format"] != "json":
            raise EvidenceError(f"Artifact {key!r} is format {meta['format']!r}, expected 'json'.")
        data = json.loads(self.load_raw_bytes(key).decode("utf-8"))
        self._cache[key] = data
        return data

    def load_csv(self, key: str) -> list[dict[str, str]]:
        if key in self._cache:
            return self._cache[key]
        meta = self.get_artifact_meta(key)
        if meta["format"] != "csv":
            raise EvidenceError(f"Artifact {key!r} is format {meta['format']!r}, expected 'csv'.")
        text = self.load_raw_bytes(key).decode("utf-8")
        rows = list(csv.DictReader(io.StringIO(text)))
        if not rows:
            raise EvidenceError(f"CSV artifact {key!r} contains no data rows.")
        self._cache[key] = rows
        return rows

    def get_calibration(self, cohort: str) -> dict[str, Any]:
        if cohort not in SUPPORTED_COHORTS:
            raise ValueError(f"Unsupported cohort {cohort!r}; expected one of {SUPPORTED_COHORTS}.")
        key = f"{cohort}_calibration"
        cal = self.load_json(key)
        if "rows" not in cal or len(cal["rows"]) != 8:
            raise EvidenceError(f"Calibration artifact {key!r} must contain 8 original-grid rows.")
        return cal

    def get_compiled_plans(self, cohort: str) -> dict[str, dict[str, Any]]:
        if cohort not in SUPPORTED_COHORTS:
            raise ValueError(f"Unsupported cohort {cohort!r}; expected one of {SUPPORTED_COHORTS}.")
        return self.load_json(f"{cohort}_compiled_plans")

    def get_presets(self, cohort: str) -> list[dict[str, Any]]:
        """Build verified presets grounded directly in archived compiled_plans.json."""
        plans = self.get_compiled_plans(cohort)
        if cohort == "retrospective":
            preset_specs = [
                ("budget_30", "Published Budget-30", "budget_30", "Quality-only (alpha=1) with expected average 30 tokens; mixes K=0 and K=50."),
                ("budget_50", "Published Budget-50", "budget_50", "Quality-only (alpha=1) with expected average 50 tokens; mixes K=50 and K=100."),
                ("q0.9", "Published q0.9", "q0.9", "Quality weight alpha=0.9 with equal normalized resource weights; fixed K=50."),
                ("cap50", "Published Cap-50", "cap50", "Quality weight alpha=0.9 with hard max read-token cap of 50."),
                ("q1", "Quality-only (alpha=1)", "q1", "Pure quality objective without resource penalty or average budget; fixed K=2048."),
                ("q0", "Cost-only (alpha=0)", "q0", "Pure cost minimization with equal normalized resource weights; fixed K=0."),
                ("q0.5", "Balanced preference (alpha=0.5)", "q0.5", "Equal quality and cost weights (alpha=0.5); compiles to fixed K=0 on KuaiRand."),
            ]
        else:
            preset_specs = [
                ("global_budget_30", "Published Budget-30 (Chrono)", "global_budget_30", "Chronological quality-only (alpha=1) with expected average 30 tokens; mixes K=0 and K=50."),
                ("global_budget_50", "Published Budget-50 (Chrono)", "global_budget_50", "Chronological quality-only (alpha=1) with expected average 50 tokens."),
                ("global_q0.9", "Published q0.9 (Chrono)", "global_q0.9", "Chronological alpha=0.9 with equal normalized resource weights."),
                ("global_cap50", "Published Cap-50 (Chrono)", "global_cap50", "Chronological alpha=0.9 with hard max read-token cap of 50."),
                ("global_q1", "Quality-only (Chrono, alpha=1)", "global_q1", "Chronological quality-only objective without average cap."),
                ("global_q0", "Cost-only (Chrono, alpha=0)", "global_q0", "Chronological cost-only objective; fixed K=0."),
                ("global_q0.5", "Balanced preference (Chrono, alpha=0.5)", "global_q0.5", "Chronological balanced weights (alpha=0.5)."),
            ]

        presets: list[dict[str, Any]] = []
        for preset_id, label, plan_key, description in preset_specs:
            plan = plans[plan_key]
            presets.append(
                {
                    "id": preset_id,
                    "plan_key": plan_key,
                    "label": label,
                    "description": description,
                    "document": {
                        "revision": int(plan["revision"]),
                        "preferences": dict(plan["preferences"]),
                        "average_tokens": plan["average_tokens"],
                    },
                }
            )
        return presets

    def match_archived_test_result(
        self, cohort: str, plan: dict[str, Any]
    ) -> dict[str, Any] | None:
        """Strictly match a compiled plan against archived test evaluations.

        Uses exact SHA-256 uint64 threshold semantics from global_policy.select():
        h < int(prob_b * 2**64). Never approximates assignment thresholds with a
        floating-point tolerance and never interpolates test metrics.
        """
        target_sig = effective_assignment_signature(plan["k_a"], plan["k_b"], plan["prob_b"])

        if cohort == "retrospective":
            archived_plans = self.get_compiled_plans("retrospective")
            unified = self.load_csv("retrospective_unified_policies")
            by_policy = {r["policy"]: r for r in unified}

            # 1) Match against archived global compiled plans via exact assignment signature
            matched_keys: list[str] = []
            for pkey, aplan in archived_plans.items():
                asig = effective_assignment_signature(aplan["k_a"], aplan["k_b"], aplan["prob_b"])
                if target_sig == asig:
                    matched_keys.append(pkey)

            row = None
            matched_policy_id = None
            for pkey in matched_keys:
                cand_id = f"global_{pkey}"
                if cand_id in by_policy:
                    row = by_policy[cand_id]
                    matched_policy_id = cand_id
                    break

            # 2) Genuine constant-action fixed budgets on the original grid match recent_<K>
            if row is None and target_sig[0] == "fixed":
                cand_id = f"recent_{target_sig[1]}"
                if cand_id in by_policy:
                    row = by_policy[cand_id]
                    matched_policy_id = cand_id

            if row is None:
                return None

            return {
                "matched": True,
                "cohort": "retrospective",
                "policy_id": matched_policy_id,
                "matched_plan_keys": matched_keys,
                "assignment_algorithm": "sha256_global_v1_uint64",
                "assignment_threshold": target_sig[3],
                "family": row["family"],
                "equivalence_class": row["exact_score_resource_equivalence"],
                "examples": int(row["examples"]),
                "users": int(row["users"]),
                "auc": float(row["auc"]),
                "gauc": float(row["gauc"]),
                "logloss": float(row["logloss"]),
                "read_tokens": float(row["read_tokens"]),
                "model_tokens": float(row["model_tokens"]),
                "logical_bytes": float(row["logical_bytes"]),
                "linear_macs": float(row["linear_macs"]),
                "delta_auc": _parse_optional_float(row.get("delta_auc")),
                "delta_auc_lo95": _parse_optional_float(row.get("delta_auc_lo95")),
                "delta_auc_hi95": _parse_optional_float(row.get("delta_auc_hi95")),
                "artifact_key": "retrospective_unified_policies",
                "artifact_path": self.get_artifact_meta("retrospective_unified_policies")["path"],
                "revision": self.get_artifact_meta("retrospective_unified_policies")["revision"],
                "note": "Exact threshold match to archived retrospective test evaluation (6,455 examples, 922 users). Separate from validation calibration estimates.",
            }

        # Chronological cohort: verify exact assignment signature against archived compiled_plans & policy_results
        archived_plans_c = self.get_compiled_plans("chronological")
        rows = self.load_csv("chronological_policy_results")
        by_policy_c = {r["policy"]: r for r in rows}

        matched_keys_c: list[str] = []
        for pkey, aplan in archived_plans_c.items():
            asig = effective_assignment_signature(aplan["k_a"], aplan["k_b"], aplan["prob_b"])
            if target_sig == asig:
                matched_keys_c.append(pkey)

        best_row = None
        for pkey in matched_keys_c:
            if pkey in by_policy_c:
                best_row = by_policy_c[pkey]
                break

        if best_row is None and target_sig[0] == "fixed":
            cand_id = f"fixed_{target_sig[1]}"
            if cand_id in by_policy_c:
                best_row = by_policy_c[cand_id]

        if best_row is None:
            return None

        return {
            "matched": True,
            "cohort": "chronological",
            "policy_id": best_row["policy"],
            "matched_plan_keys": matched_keys_c,
            "assignment_algorithm": "sha256_global_v1_uint64",
            "assignment_threshold": target_sig[3],
            "family": best_row["family"],
            "equivalence_class": best_row["policy"],
            "examples": 6455,
            "users": 761,
            "auc": float(best_row["auc"]),
            "gauc": float(best_row["gauc"]),
            "logloss": float(best_row["logloss"]),
            "read_tokens": float(best_row["mean_read_tokens"]),
            "model_tokens": float(best_row["mean_model_tokens"]),
            "logical_bytes": float(best_row["mean_logical_bytes"]),
            "linear_macs": float(best_row["mean_linear_macs"]),
            "delta_auc": _parse_optional_float(best_row.get("delta_auc_vs_full")),
            "delta_auc_lo95": _parse_optional_float(best_row.get("ci95_vs_full_lo")),
            "delta_auc_hi95": _parse_optional_float(best_row.get("ci95_vs_full_hi")),
            "artifact_key": "chronological_policy_results",
            "artifact_path": self.get_artifact_meta("chronological_policy_results")["path"],
            "revision": self.get_artifact_meta("chronological_policy_results")["revision"],
            "note": "Exact threshold match to archived strict-chronological test evaluation (6,455 examples, 761 users, 71.82% test history-token OOV). Paired CIs exist for AUC only (not gAUC or Log Loss).",
        }

    def get_quality_resource_payload(self, cohort: str) -> dict[str, Any]:
        """Structured archived data for the Quality-Resource Lab."""
        if cohort not in SUPPORTED_COHORTS:
            raise ValueError(f"Unsupported cohort {cohort!r}")

        cross_dataset = self._build_cross_dataset_summary()

        if cohort == "retrospective":
            rows = self.load_csv("retrospective_unified_policies")
            pareto_rows = self.load_csv("retrospective_algorithmic_pareto")

            policies: list[dict[str, Any]] = []
            fixed_k_sweep: list[dict[str, Any]] = []
            for r in rows:
                entry = {
                    "policy": r["policy"],
                    "family": r["family"],
                    "source": r["source"],
                    "scope": r["scope"],
                    "examples": int(r["examples"]),
                    "users": int(r["users"]),
                    "auc": float(r["auc"]),
                    "gauc": float(r["gauc"]),
                    "logloss": float(r["logloss"]),
                    "read_tokens": float(r["read_tokens"]),
                    "model_tokens": float(r["model_tokens"]),
                    "linear_macs": float(r["linear_macs"]),
                    "logical_bytes": float(r["logical_bytes"]),
                    "summary_rows": float(r["summary_rows"]),
                    "normalized_cost": float(r["normalized_cost"]),
                    "equivalence_class": r["exact_score_resource_equivalence"],
                    "delta_auc": _parse_optional_float(r.get("delta_auc")),
                    "delta_auc_lo95": _parse_optional_float(r.get("delta_auc_lo95")),
                    "delta_auc_hi95": _parse_optional_float(r.get("delta_auc_hi95")),
                    "delta_gauc": _parse_optional_float(r.get("delta_gauc")),
                    "delta_gauc_lo95": _parse_optional_float(r.get("delta_gauc_lo95")),
                    "delta_gauc_hi95": _parse_optional_float(r.get("delta_gauc_hi95")),
                    "delta_logloss": _parse_optional_float(r.get("delta_logloss")),
                    "delta_logloss_lo95": _parse_optional_float(r.get("delta_logloss_lo95")),
                    "delta_logloss_hi95": _parse_optional_float(r.get("delta_logloss_hi95")),
                    "read_tokens_saved_pct": _parse_optional_float(r.get("read_tokens_saved_vs_full_pct")),
                }
                policies.append(entry)
                if r["policy"].startswith("recent_"):
                    k_val = int(r["policy"].split("_", 1)[1])
                    fixed_k_sweep.append({"k": k_val, **entry})
            fixed_k_sweep.sort(key=lambda x: x["k"])

            pareto_index: dict[str, dict[str, bool]] = {}
            extended_pareto_datasets: dict[str, list[dict[str, Any]]] = {}
            for pr in pareto_rows:
                key = f"{pr['quality_metric']}|{pr['resource_metric']}"
                nd = _parse_bool(pr["non_dominated"])
                pareto_index.setdefault(key, {})[pr["policy"]] = nd
                extended_pareto_datasets.setdefault(key, []).append(
                    {
                        "policy": pr["policy"],
                        "family": pr["family"],
                        "equivalence_class": pr["exact_score_resource_equivalence"],
                        "quality": float(pr["quality"]),
                        "resource": float(pr["resource"]),
                        "non_dominated": nd,
                        "dominated_by_fixed": _parse_bool(pr["dominated_by_fixed"]),
                    }
                )

            equiv_classes = len({p["equivalence_class"] for p in policies})
            families = sorted({p["family"] for p in policies})
            return {
                "cohort": "retrospective",
                "revision": self.manifest["canonical_revision"],
                "artifact_path": self.get_artifact_meta("retrospective_unified_policies")["path"],
                "pareto_artifact_path": self.get_artifact_meta("retrospective_algorithmic_pareto")["path"],
                "examples": 6455,
                "users": 922,
                "total_configurations": len(policies),
                "equivalence_classes": equiv_classes,
                "has_gauc_ci": True,
                "has_logloss_ci": True,
                "families": families,
                "fixed_k_sweep": fixed_k_sweep,
                "policies": policies,
                "archived_pareto_membership": pareto_index,
                "extended_pareto_datasets": extended_pareto_datasets,
                "cross_dataset": cross_dataset,
                "cohort_note": (
                    "Canonical retrospective KuaiRand-1K cohort (time-overlapping split, 6,455 examples, 922 users). "
                    "The unified comparison table and archived extended Pareto set cover 125 compatible configurations "
                    "(97 exact score-resource equivalence classes, including 12 matched context-free operating points)."
                ),
            }

        # Chronological cohort
        rows = self.load_csv("chronological_policy_results")
        policies = []
        fixed_k_sweep = []
        for r in rows:
            entry = {
                "policy": r["policy"],
                "family": r["family"],
                "source": "chronological_validation_v1",
                "scope": "strict_chronological_offline",
                "examples": 6455,
                "users": 761,
                "auc": float(r["auc"]),
                "gauc": float(r["gauc"]),
                "logloss": float(r["logloss"]),
                "read_tokens": float(r["mean_read_tokens"]),
                "model_tokens": float(r["mean_model_tokens"]),
                "linear_macs": float(r["mean_linear_macs"]),
                "logical_bytes": float(r["mean_logical_bytes"]),
                "summary_rows": None,
                "normalized_cost": None,
                "equivalence_class": r["policy"],
                "delta_auc": _parse_optional_float(r.get("delta_auc_vs_full")),
                "delta_auc_lo95": _parse_optional_float(r.get("ci95_vs_full_lo")),
                "delta_auc_hi95": _parse_optional_float(r.get("ci95_vs_full_hi")),
                "delta_gauc": None,
                "delta_gauc_lo95": None,
                "delta_gauc_hi95": None,
                "delta_logloss": None,
                "delta_logloss_lo95": None,
                "delta_logloss_hi95": None,
                "k_a": _parse_optional_int(r.get("k_a")),
                "k_b": _parse_optional_int(r.get("k_b")),
                "prob_b": _parse_optional_float(r.get("prob_b")),
            }
            policies.append(entry)
            if r["policy"].startswith("fixed_"):
                k_val = int(r["policy"].split("_", 1)[1])
                fixed_k_sweep.append({"k": k_val, **entry})
        fixed_k_sweep.sort(key=lambda x: x["k"])
        families = sorted({p["family"] for p in policies})
        return {
            "cohort": "chronological",
            "revision": self.manifest["chronological_revision"],
            "artifact_path": self.get_artifact_meta("chronological_policy_results")["path"],
            "pareto_artifact_path": None,
            "examples": 6455,
            "users": 761,
            "total_configurations": len(policies),
            "equivalence_classes": len(policies),
            "has_gauc_ci": False,
            "has_logloss_ci": False,
            "families": families,
            "fixed_k_sweep": fixed_k_sweep,
            "policies": policies,
            "archived_pareto_membership": {},
            "extended_pareto_datasets": {},
            "cross_dataset": cross_dataset,
            "cohort_note": (
                "Strict chronological KuaiRand-1K cohort (train-only vocabulary, 71.82% test history-token OOV, "
                "refitted ranker and calibration, 6,455 examples, 761 users). Paired 95% CIs are archived for AUC only."
            ),
        }

    def _build_cross_dataset_summary(self) -> dict[str, Any]:
        fg = self.load_json("cross_dataset_generalization")
        datasets = []
        for d in fg["datasets"]:
            comp = d.get("comparisons", {})
            et_vs_ghp = comp.get("extra_trees_q90_vs_global", {})
            q = d["quality"]
            datasets.append(
                {
                    "dataset": d["dataset"],
                    "label": d["label"],
                    "git_ref": d["git_ref"],
                    "git_commit": d["git_commit"],
                    "test_requests": d["examples"]["test_requests"],
                    "positive_rate": d["examples"]["positive_rate"],
                    "policies": {
                        "full": q["full"],
                        "fixed50": q["fixed50"],
                        "global_q0.9": q["global_q0.9"],
                        "extra_trees_q0.9": q["extra_trees_q0.9"],
                    },
                    "learned_minus_ghp": {
                        "delta_auc": et_vs_ghp.get("delta_auc"),
                        "ci95": et_vs_ghp.get("user_cluster_ci95"),
                    },
                }
            )
        return {
            "artifact_path": self.get_artifact_meta("cross_dataset_generalization")["path"],
            "revision": self.manifest["canonical_revision"],
            "note": (
                "Each external dataset uses its own refitted ranker, vocabulary, and calibration (not zero-shot transfer). "
                "Absolute AUCs are not comparable across datasets."
            ),
            "datasets": datasets,
        }

    def get_scalability_payload(self) -> dict[str, Any]:
        """Structured archived system measurements for the Scalability Lab."""
        native_rows = [
            {
                "profile": r["profile"],
                "engine": r["engine"],
                "requests": int(r["requests"]),
                "repeats": int(r["repeats"]),
                "auc": float(r["auc"]),
                "gauc": float(r["gauc"]),
                "logloss": float(r["logloss"]),
                "p50_ms": float(r["p50_ms"]),
                "p95_ms": float(r["p95_ms"]),
                "p99_ms": float(r["p99_ms"]),
                "rps": float(r["rps"]),
                "cpu_ms_per_req": float(r["cpu_seconds_per_request"]) * 1000.0,
                "rss_mib": float(r["process_peak_sampled_rss_bytes"]) / (1024.0 * 1024.0),
                "mean_selector_ms": float(r["mean_selector_ms"]),
                "mean_storage_ms": float(r["mean_storage_ms"]),
                "mean_model_ms": float(r["mean_model_ms"]),
                "mean_server_ms": float(r["mean_server_ms"]),
                "mean_read_tokens": float(r["mean_read_tokens"]),
                "mean_logical_bytes": float(r["mean_logical_bytes"]),
                "mean_linear_macs": float(r["mean_linear_macs"]),
                "quality_sample": r["quality_sample"],
                "quality_origin": r["quality_origin"],
            }
            for r in self.load_csv("native_matched_summary")
        ]

        # Published Docker 8w points strictly separated from Native CPU
        docker_8w_rows = [
            {
                "profile": r["profile"],
                "engine": r["engine"],
                "workers": int(r["workers"]),
                "auc": float(r["auc"]),
                "p95_ms": float(r["p95_ms"]),
                "p99_ms": float(r["p99_ms"]),
                "rps": float(r["rps"]),
                "mean_logical_bytes": _parse_optional_float(r.get("mean_logical_bytes")),
                "quality_origin": r["quality_origin"],
            }
            for r in self.load_csv("retrospective_measured_points")
            if r["suite"] == "Published Docker" and r["workers"] == "8"
        ]

        concurrency_rows = [
            {
                "profile": r["profile"],
                "workers": int(r["workers"]),
                "rps": float(r["rps"]),
                "p50_ms": float(r["p50_ms"]),
                "p95_ms": float(r["p95_ms"]),
                "p99_ms": float(r["p99_ms"]),
                "mean_selector_ms": float(r["mean_selector_ms"]),
                "mean_storage_ms": float(r["mean_storage_ms"]),
                "mean_model_ms": float(r["mean_model_ms"]),
                "container_cpu_pct": float(r["container_cpu_pct_of_one_core"]),
                "container_mem_gb": float(r["container_peak_sampled_bytes"]) / 1e9,
                "mean_read_tokens": float(r["mean_read_tokens"]),
            }
            for r in self.load_csv("concurrency_summary")
        ]

        offered_rows = [
            {
                "profile": r["profile"],
                "load_factor": float(r["load_factor"]),
                "offered_rps": float(r["offered_rps"]),
                "offered": int(r["offered"]),
                "admitted": int(r["admitted"]),
                "completed": int(r["completed"]),
                "dropped": int(r["dropped"]),
                "drop_pct": float(r["drop_pct"]),
                "timeouts": int(r["timeouts"]),
                "errors": int(r["errors"]),
                "queue_p95_ms": float(r["queue_p95_ms"]),
                "queue_p99_ms": float(r["queue_p99_ms"]),
                "achieved_rps": float(r["achieved_rps_during_offering"]),
                "p50_ms": float(r["p50_ms"]),
                "p95_ms": float(r["p95_ms"]),
                "p99_ms": float(r["p99_ms"]),
            }
            for r in self.load_csv("offered_summary")
        ]

        sustained_rows = [
            {
                "profile": r["profile"],
                "offered_rps": float(r["offered_rps"]),
                "offered": int(r["offered"]),
                "admitted": int(r["admitted"]),
                "completed": int(r["completed"]),
                "dropped": int(r["dropped"]),
                "drop_pct": float(r["drop_pct"]),
                "timeouts": int(r["timeouts"]),
                "errors": int(r["errors"]),
                "achieved_rps": float(r["achieved_rps_during_offering"]),
                "p50_ms": float(r["p50_ms"]),
                "p95_ms": float(r["p95_ms"]),
                "p99_ms": float(r["p99_ms"]),
                "queue_p95_ms": float(r["queue_p95_ms"]),
                "queue_p99_ms": float(r["queue_p99_ms"]),
                "duration_s": float(r["offering_duration_s"]),
            }
            for r in self.load_csv("sustained_summary")
        ]

        sustained_windows = [
            {
                "profile": r["profile"],
                "offset_s": float(r["offset_s"]),
                "completed": int(r["completed"]),
                "dropped": int(r["dropped"]),
                "rps": float(r["rps"]),
                "p50_ms": float(r["p50_ms"]),
                "p95_ms": float(r["p95_ms"]),
                "p99_ms": float(r["p99_ms"]),
                "queue_p95_ms": float(r["queue_p95_ms"]),
            }
            for r in self.load_csv("sustained_windows")
        ]

        storage_rows = [
            {
                "profile": r["profile"],
                "working_set": r["working_set"],
                "scale": int(r["scale"]),
                "histories": int(r["histories"]),
                "token_rows": int(r["token_rows"]),
                "snapshot_bytes": int(r["snapshot_bytes"]),
                "snapshot_mib": int(r["snapshot_bytes"]) / (1024.0 * 1024.0),
                "build_verify_s": float(r["build_verify_s"]),
                "signed_reopen_s": float(r["signed_reopen_s"]),
                "native_index_p50_ms": float(r["native_index_p50_ms"]),
                "native_index_p95_ms": float(r["native_index_p95_ms"]),
                "native_index_p99_ms": float(r["native_index_p99_ms"]),
                "p50_ms": float(r["p50_ms"]),
                "p95_ms": float(r["p95_ms"]),
                "p99_ms": float(r["p99_ms"]),
                "rps": float(r["rps"]),
            }
            for r in self.load_csv("storage_summary")
        ]

        env_params = {
            "local_direct": {"base_delay_ms": 0.0, "bandwidth_mbps": None, "uses_rpc": False, "label": "Local direct (no RPC)"},
            "rpc_loopback": {"base_delay_ms": 0.0, "bandwidth_mbps": None, "uses_rpc": True, "label": "RPC loopback (0 ms)"},
            "same_zone_fast": {"base_delay_ms": 0.5, "bandwidth_mbps": 1000.0, "uses_rpc": True, "label": "Same-zone fast (0.5 ms / 1,000 Mbps)"},
            "remote_moderate": {"base_delay_ms": 2.0, "bandwidth_mbps": 100.0, "uses_rpc": True, "label": "Remote moderate (2 ms / 100 Mbps)"},
            "remote_constrained": {"base_delay_ms": 10.0, "bandwidth_mbps": 10.0, "uses_rpc": True, "label": "Remote constrained (10 ms / 10 Mbps)"},
        }
        network_rows = [
            {
                "environment": r["environment"],
                "env_label": env_params[r["environment"]]["label"],
                "base_delay_ms": env_params[r["environment"]]["base_delay_ms"],
                "bandwidth_mbps": env_params[r["environment"]]["bandwidth_mbps"],
                "uses_rpc": env_params[r["environment"]]["uses_rpc"],
                "workers": int(r["workers"]),
                "profile": r["profile"],
                "rps": float(r["rps"]),
                "p50_ms": float(r["p50_ms"]),
                "p95_ms": float(r["p95_ms"]),
                "p99_ms": float(r["p99_ms"]),
                "mean_rpc_calls": float(r["mean_rpc_calls"]),
                "mean_rpc_body_bytes": float(r["mean_rpc_body_bytes"]),
                "mean_injected_ms": float(r["mean_injected_ms"]),
                "requests": int(r["requests"]),
                "errors": int(r["errors"]),
            }
            for r in self.load_csv("network_comparison")
        ]

        return {
            "revision": self.manifest["canonical_revision"],
            "scope_banner": (
                "Archived canonical retrospective measurements (commit 8561ac6; Apple Mac16,8 Linux/ARM64 Docker 2 CPUs / 6 GiB "
                "or native 2-thread CPU pilot). Not live monitoring; never pooled across execution domains or paired with chronological quality."
            ),
            "native_matched": {
                "artifact_path": self.get_artifact_meta("native_matched_summary")["path"],
                "rows": native_rows,
            },
            "docker_8w": {
                "artifact_path": self.get_artifact_meta("retrospective_measured_points")["path"],
                "rows": docker_8w_rows,
            },
            "concurrency": {
                "artifact_path": self.get_artifact_meta("concurrency_summary")["path"],
                "rows": concurrency_rows,
            },
            "offered_load": {
                "artifact_path": self.get_artifact_meta("offered_summary")["path"],
                "rows": offered_rows,
            },
            "sustained_load": {
                "artifact_path": self.get_artifact_meta("sustained_summary")["path"],
                "windows_artifact_path": self.get_artifact_meta("sustained_windows")["path"],
                "rows": sustained_rows,
                "windows": sustained_windows,
            },
            "storage_scaling": {
                "artifact_path": self.get_artifact_meta("storage_summary")["path"],
                "rows": storage_rows,
            },
            "network_sensitivity": {
                "artifact_path": self.get_artifact_meta("network_comparison")["path"],
                "environments": env_params,
                "rows": network_rows,
            },
        }

    def get_evidence_methodology_payload(self) -> dict[str, Any]:
        """Concise provenance and methodological boundary summary."""
        cal_r = self.get_calibration("retrospective")
        cal_c = self.get_calibration("chronological")
        chrono_summary = self.load_json("chronological_summary")

        return {
            "canonical_revision": self.manifest["canonical_revision"],
            "chronological_revision": self.manifest["chronological_revision"],
            "cohorts": [
                {
                    "name": "Canonical Retrospective Cohort",
                    "branch": "release/global-policy-v1-clean",
                    "revision": self.manifest["canonical_revision"],
                    "splits": "30,118 train / 6,454 val / 6,455 test (922 test users)",
                    "calibration": f"{cal_r['fit_requests']:,} validation-fit requests (2,088 remaining val requests); 8-action grid K0",
                    "checkpoint_sha256": cal_r["checkpoint_sha256"],
                    "snapshot_id": cal_r.get("snapshot_id"),
                    "vocab_sha256": cal_r["vocab_sha256"],
                    "scope": (
                        "Legacy split join (eval_idx vs. Phase 7 evaluation_id) produced time-overlapping partitions "
                        "(30,118/30,118 timestamp mismatches). Retains causal preceding 24h histories and supports comprehensive "
                        "125-configuration retrospective policy comparisons and all measured HTTP/Docker benchmarks."
                    ),
                },
                {
                    "name": "Strict Chronological Cohort",
                    "branch": "experiment/chronological-validation-v1",
                    "revision": self.manifest["chronological_revision"],
                    "splits": "30,118 train / 6,454 val / 6,455 test (761 test users; strict global UTC ordering)",
                    "calibration": f"{cal_c['fit_requests']:,} validation-fit requests ({cal_c['fit_users']} of 704 val users; 2,235 remaining); 8-action grid K0",
                    "checkpoint_sha256": cal_c["checkpoint_sha256"],
                    "snapshot_id": None,
                    "vocab_sha256": cal_c["vocab_sha256"],
                    "test_history_oov_rate": chrono_summary.get("splits", {}).get("test", {}).get("history_token_oov_rate", 0.7182),
                    "scope": (
                        "Strict chronological Phase 7 boundaries with train-only item vocabulary (71.82% test history-token OOV; "
                        "absent from train vocabulary, not proof of post-cutoff upload). Separately refitted ranker and calibration; "
                        "offline quality/resource evidence only (no matched new HTTP serving benchmark)."
                    ),
                },
            ],
            "methodological_boundaries": [
                "Calibration estimates (expected tokens, logical bytes, linear MACs, validation BCE) come from validation-fit tables and are not realized test metrics, predicted test AUC, predicted HTTP latency, monetary cloud cost, or fleet-wide guarantees.",
                "Expected logical bytes = 16 * expected_tokens; expected linear MACs = (1 - p) * cal[a].mean_macs + p * cal[b].mean_macs (exact calibration rows, preserving empty-history padding at 27,984 MACs).",
                "Hard caps constrain nominal budgets K (21,696 + 6,288 * max(K, 1) MACs; 16K logical bytes); expected average_tokens constrains validation expectation only and permits an upper mixture component above the average target.",
                "Paired 95% confidence intervals use 500 user-cluster bootstrap replicates (seed 42): retrospective archives AUC, gAUC, and Log Loss CIs; chronological archives AUC CIs vs. Full and Fixed-50 only.",
                "Native CPU pilot (256 keys, 1 client, 2 Torch threads) and Docker serving suites (2 CPUs / 6 GiB) are never pooled; queue p95 and response p95 are never summed; 1x-10x storage snapshots clone stored keys under warm-access conditions rather than simulating cold disk I/O or 10x genuine users.",
                "Controlled network sensitivity injects per-flow delay via time.sleep(base_ms/1000 + 8*rpc_body_bytes/(Mbps*1e6)) after receiving each /recent HTTP response, rather than hardware NIC throttling.",
            ],
            "allowlisted_artifacts": [
                {"key": k, **v} for k, v in self.manifest["artifacts"].items()
            ],
        }
