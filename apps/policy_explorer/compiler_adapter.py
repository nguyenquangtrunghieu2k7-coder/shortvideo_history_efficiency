"""Direct adapter over the canonical GHP compiler (src.integration.global_policy).

This module NEVER reimplements policy compilation or mutates canonical runtime
files (publish() is intentionally never imported or invoked).
"""

from __future__ import annotations

import math
from typing import Any

from src.integration import m5_selector as ms
from src.integration.global_policy import compile_policy, select

from .evidence import EvidenceStore

ORIGINAL_GRID = tuple(ms.ORIGINAL_BUDGETS)
HEAD_MACS = int(ms.HEAD_MACS)
TOKEN_MACS = int(ms.TOKEN_MACS)
EMPTY_HISTORY_MIN_MACS = HEAD_MACS + TOKEN_MACS  # 27,984


def nominal_logical_bytes(k: int) -> int:
    return 16 * int(k)


def nominal_linear_macs(k: int) -> int:
    return HEAD_MACS + TOKEN_MACS * max(int(k), 1)


def _validate_policy_document_strict(doc: dict[str, Any]) -> dict[str, Any]:
    """Validate incoming policy document strictly without silent clamping."""
    if not isinstance(doc, dict):
        raise ValueError("Policy document must be a JSON object.")
    required_top = {"revision", "preferences", "average_tokens"}
    if set(doc.keys()) != required_top:
        raise ValueError(
            f"Policy document must contain exactly keys {sorted(required_top)}; got {sorted(doc.keys())}."
        )
    rev = doc["revision"]
    if type(rev) is not int or rev < 1:
        raise ValueError("revision must be a positive integer (>= 1).")

    prefs = doc["preferences"]
    if not isinstance(prefs, dict):
        raise ValueError("preferences must be a JSON object.")

    allowed_pref_keys = {
        "quality_weight",
        "cost_weight",
        "cost_weights",
        "max_read_tokens",
        "max_logical_bytes",
        "max_linear_macs",
        "grid",
    }
    extra = set(prefs.keys()) - allowed_pref_keys
    if extra:
        raise ValueError(f"Unsupported preference keys: {sorted(extra)}")

    # Reject booleans explicitly where numbers are expected (Python bool is subclass of int).
    for num_key in ("quality_weight", "cost_weight"):
        val = prefs.get(num_key)
        if val is not None and (isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val)):
            raise ValueError(f"{num_key} must be a finite nonnegative number.")

    cw = prefs.get("cost_weights", list(ms.DEFAULT_COST_WEIGHTS))
    if not isinstance(cw, (list, tuple)) or len(cw) != 3:
        raise ValueError("cost_weights must be a 3-element list [tokens, logical_bytes, linear_macs].")
    for idx, w in enumerate(cw):
        if isinstance(w, bool) or not isinstance(w, (int, float)) or not math.isfinite(w) or w < 0:
            raise ValueError(f"cost_weights[{idx}] must be a finite nonnegative number.")

    for int_key in ("max_read_tokens", "max_logical_bytes", "max_linear_macs"):
        val = prefs.get(int_key)
        if val is not None and type(val) is not int:
            raise ValueError(f"{int_key} must be an integer (or null where optional).")

    avg = doc["average_tokens"]
    if avg is not None and (isinstance(avg, bool) or not isinstance(avg, (int, float)) or not math.isfinite(avg)):
        raise ValueError("average_tokens must be null or a finite number in [0, 2048].")

    # Delegate authoritative preference validation to canonical m5_selector.preference()
    canonical_pref = ms.preference(**prefs)
    if canonical_pref["grid"] != "original":
        raise ValueError("Global History Policy compiler requires grid='original'.")

    return {
        "revision": rev,
        "preferences": {
            "quality_weight": canonical_pref["quality_weight"],
            "cost_weight": canonical_pref["cost_weight"],
            "cost_weights": canonical_pref["cost_weights"],
            "max_read_tokens": canonical_pref["max_read_tokens"],
            "max_logical_bytes": canonical_pref["max_logical_bytes"],
            "max_linear_macs": canonical_pref["max_linear_macs"],
            "grid": canonical_pref["grid"],
        },
        "average_tokens": avg,
    }


def compute_constraint_table(
    calibration: dict[str, Any],
    preferences: dict[str, Any],
    average_tokens: float | None,
) -> list[dict[str, Any]]:
    """Evaluate hard nominal caps and expected average-token status for every original K."""
    pref = ms.preference(**preferences)
    rows_out: list[dict[str, Any]] = []
    for row in calibration["rows"]:
        k = int(row["k"])
        nom_tok = k
        nom_bytes = nominal_logical_bytes(k)
        nom_macs = nominal_linear_macs(k)

        pass_tok = nom_tok <= pref["max_read_tokens"]
        pass_bytes = True if pref["max_logical_bytes"] is None else (nom_bytes <= pref["max_logical_bytes"])
        pass_macs = True if pref["max_linear_macs"] is None else (nom_macs <= pref["max_linear_macs"])
        hard_feasible = pass_tok and pass_bytes and pass_macs

        mean_tokens = float(row["mean_tokens"])
        within_avg = True if average_tokens is None else (mean_tokens <= float(average_tokens) + 1e-10)
        rows_out.append(
            {
                "k": k,
                "nominal_read_tokens": nom_tok,
                "nominal_logical_bytes": nom_bytes,
                "nominal_linear_macs": nom_macs,
                "mean_tokens": mean_tokens,
                "mean_logical_bytes": 16.0 * mean_tokens,
                "mean_linear_macs": float(row["mean_macs"]),
                "mean_bce": float(row["mean_bce"]),
                "pass_max_read_tokens": pass_tok,
                "pass_max_logical_bytes": pass_bytes,
                "pass_max_linear_macs": pass_macs,
                "hard_feasible": hard_feasible,
                "fixed_within_average_budget": within_avg,
                "eligible_as_upper_mixture_arm": bool(
                    hard_feasible and average_tokens is not None and mean_tokens > float(average_tokens)
                ),
            }
        )
    return rows_out


def compute_lower_convex_envelope(points: list[tuple[float, float, int]]) -> list[int]:
    """Compute lower convex envelope of (x=mean_tokens, y=mean_bce, k) for visualization only.

    Used strictly as a visual reference when quality_weight == 1 and average_tokens is active;
    never selects the policy.
    """
    pts = sorted(points, key=lambda t: (t[0], t[1]))
    hull: list[tuple[float, float, int]] = []
    for p in pts:
        while len(hull) >= 2:
            x1, y1, _ = hull[-2]
            x2, y2, _ = hull[-1]
            x3, y3, _ = p
            cross = (x2 - x1) * (y3 - y1) - (y2 - y1) * (x3 - x1)
            if cross <= 1e-15:
                hull.pop()
            else:
                break
        hull.append(p)
    # Keep strictly monotone decreasing BCE prefix (non-dominated lower envelope)
    env: list[int] = []
    best_y = float("inf")
    for x, y, k in hull:
        if y < best_y - 1e-15:
            env.append(k)
            best_y = y
    return env


def compile_policy_view(
    store: EvidenceStore,
    cohort: str,
    raw_doc: dict[str, Any],
) -> dict[str, Any]:
    """Validate policy document, invoke canonical compile_policy(), and package rich UI view."""
    normalized_doc = _validate_policy_document_strict(raw_doc)
    calibration = store.get_calibration(cohort)
    # Invoke canonical compiler directly with the caller's validated document
    plan = compile_policy(calibration, raw_doc)

    row_by_k = {int(r["k"]): r for r in calibration["rows"]}
    k_a = int(plan["k_a"])
    k_b = int(plan["k_b"])
    prob_b = float(plan["prob_b"])
    prob_a = 1.0 - prob_b
    is_mixture = (k_a != k_b) and (prob_b > 0.0)

    # Exact calibration-row expectations (never approximated from mean tokens)
    expected_tokens = float(plan["expected_tokens"])
    expected_logical_bytes = 16.0 * expected_tokens
    expected_linear_macs = prob_a * float(row_by_k[k_a]["mean_macs"]) + prob_b * float(row_by_k[k_b]["mean_macs"])

    # Full History (K=2048) calibration reference
    full_row = row_by_k[2048]
    full_tokens = float(full_row["mean_tokens"])
    full_bytes = 16.0 * full_tokens
    full_macs = float(full_row["mean_macs"])
    full_bce = float(full_row["mean_bce"])

    # Support nominal bounds across actions with positive support
    support_ks = [k_a, k_b] if is_mixture else [k_a]
    max_support_k = max(support_ks)

    constraints = compute_constraint_table(calibration, plan["preferences"], plan["average_tokens"])

    # Compute normalized cost for every fixed K under current preferences for scatter plot inspection
    cw = plan["preferences"]["cost_weights"]
    ref_macs = float(HEAD_MACS + TOKEN_MACS * 50)
    for item in constraints:
        item["normalized_cost"] = (
            (item["mean_tokens"] / 50.0) * cw[0]
            + (item["mean_logical_bytes"] / 800.0) * cw[1]
            + (item["mean_linear_macs"] / ref_macs) * cw[2]
        )

    # Lower convex envelope visualization helper (valid reference only for quality-only expected-token mode)
    feasible_pts = [(c["mean_tokens"], c["mean_bce"], c["k"]) for c in constraints if c["hard_feasible"]]
    show_envelope = (
        abs(float(plan["preferences"]["quality_weight"]) - 1.0) <= 1e-12
        and abs(float(plan["preferences"]["cost_weight"])) <= 1e-12
    )
    envelope_ks = compute_lower_convex_envelope(feasible_pts) if show_envelope else []

    archived_match = store.match_archived_test_result(cohort, plan)

    return {
        "cohort": cohort,
        "calibration_meta": {
            "fit_requests": calibration["fit_requests"],
            "fit_users": calibration.get("fit_users"),
            "checkpoint_sha256": calibration["checkpoint_sha256"],
            "vocab_sha256": calibration["vocab_sha256"],
            "snapshot_id": calibration.get("snapshot_id"),
            "action_grid": list(ORIGINAL_GRID),
            "artifact_path": store.get_artifact_meta(f"{cohort}_calibration")["path"],
            "revision": store.get_artifact_meta(f"{cohort}_calibration")["revision"],
        },
        "input_document": normalized_doc,
        "compiled_plan": plan,
        "derived": {
            "policy_type": "Two-budget deterministic mixture" if is_mixture else "Fixed-budget policy",
            "is_mixture": is_mixture,
            "support_ks": support_ks,
            "prob_a": prob_a,
            "prob_b": prob_b,
            "expected_tokens": expected_tokens,
            "expected_logical_bytes": expected_logical_bytes,
            "expected_linear_macs": expected_linear_macs,
            "expected_bce": float(plan["expected_bce"]),
            "expected_cost": float(plan["expected_cost"]),
            "objective": float(plan["objective"]),
            "max_support_nominal_tokens": max_support_k,
            "max_support_nominal_bytes": nominal_logical_bytes(max_support_k),
            "max_support_nominal_macs": nominal_linear_macs(max_support_k),
            "full_reference": {
                "k": 2048,
                "mean_tokens": full_tokens,
                "mean_logical_bytes": full_bytes,
                "mean_linear_macs": full_macs,
                "mean_bce": full_bce,
            },
            "reduction_vs_full_pct": {
                "tokens": 100.0 * (1.0 - expected_tokens / full_tokens) if full_tokens > 0 else 0.0,
                "logical_bytes": 100.0 * (1.0 - expected_logical_bytes / full_bytes) if full_bytes > 0 else 0.0,
                "linear_macs": 100.0 * (1.0 - expected_linear_macs / full_macs) if full_macs > 0 else 0.0,
                "bce_delta": float(plan["expected_bce"]) - full_bce,
            },
            "label": "Calibration estimates",
        },
        "constraints_by_k": constraints,
        "geometry": {
            "show_lower_convex_envelope": show_envelope,
            "lower_convex_envelope_ks": envelope_ks,
            "envelope_disclaimer": (
                "Lower validation-BCE convex envelope is shown as a visualization reference for quality-only "
                "(alpha=1, cost_weight=0) compilation; arbitrary cost weights or hard caps optimize the scalar objective directly."
            ),
        },
        "archived_test_match": archived_match,
    }


def select_single_key(
    plan: dict[str, Any],
    key: str,
    available_history_length: int | None = None,
) -> dict[str, Any]:
    """Run actual global_policy.select() for a single synthetic history key."""
    if not isinstance(key, str) or not key.strip():
        raise ValueError("Synthetic history key must be a non-empty string.")
    selected_k = int(select(plan, key))
    result: dict[str, Any] = {
        "label": "Synthetic-key assignment demonstration",
        "key": key,
        "selected_k": selected_k,
        "nominal_logical_bytes_bound": nominal_logical_bytes(selected_k),
        "nominal_linear_macs_bound": nominal_linear_macs(selected_k),
    }
    if available_history_length is not None:
        if type(available_history_length) is not int or not (0 <= available_history_length <= 2048):
            raise ValueError("available_history_length must be an integer between 0 and 2048.")
        eff = min(selected_k, available_history_length)
        result["available_history_length"] = available_history_length
        result["effective_tokens"] = eff
        result["modeled_logical_bytes"] = nominal_logical_bytes(eff)
        result["modeled_linear_macs"] = nominal_linear_macs(eff)
    return result


def demo_batch_assignment(
    plan: dict[str, Any],
    prefix: str = "demo",
    count: int = 100,
) -> dict[str, Any]:
    """Run actual global_policy.select() over a bounded collection of synthetic keys."""
    if type(count) is not int or not (1 <= count <= 1000):
        raise ValueError("Synthetic batch count must be an integer between 1 and 1000.")
    if not isinstance(prefix, str) or not prefix.strip():
        raise ValueError("Synthetic key prefix must be a non-empty string.")
    counts: dict[int, int] = {}
    sample_assignments: list[dict[str, Any]] = []
    for idx in range(1, count + 1):
        key = f"{prefix}-{idx:04d}"
        k = int(select(plan, key))
        counts[k] = counts.get(k, 0) + 1
        if idx <= 12:
            sample_assignments.append({"key": key, "selected_k": k})
    distribution = [
        {"k": k, "count": cnt, "share": cnt / count}
        for k, cnt in sorted(counts.items())
    ]
    return {
        "label": "Synthetic-key assignment demonstration",
        "key_range": f"{prefix}-0001 .. {prefix}-{count:04d}",
        "count": count,
        "distribution": distribution,
        "samples": sample_assignments,
    }

