"""Compiler parity and deterministic assignment regression tests."""

from __future__ import annotations

import math

import pytest

from apps.policy_explorer.compiler_adapter import (
    compile_policy_view,
    demo_batch_assignment,
    select_single_key,
)
from apps.policy_explorer.evidence import EvidenceStore
from src.integration.global_policy import compile_policy, select


@pytest.fixture(scope="module")
def store() -> EvidenceStore:
    return EvidenceStore()


def test_retrospective_q09_regression_fixture(store: EvidenceStore) -> None:
    doc = {
        "revision": 5,
        "preferences": {
            "quality_weight": 0.9,
            "cost_weight": 0.1,
            "cost_weights": [1, 1, 1],
            "max_read_tokens": 2048,
            "max_logical_bytes": None,
            "max_linear_macs": None,
            "grid": "original",
        },
        "average_tokens": None,
    }
    res = compile_policy_view(store, "retrospective", doc)
    p = res["compiled_plan"]
    assert p["k_a"] == 50
    assert p["k_b"] == 50
    assert p["prob_b"] == 0.0
    assert p["expected_tokens"] == pytest.approx(48.97503435639029, rel=0, abs=1e-12)
    assert p["expected_bce"] == pytest.approx(0.28175824312427383, rel=0, abs=1e-12)
    assert p["expected_cost"] == pytest.approx(0.9799503546943745, rel=0, abs=1e-12)
    assert p["objective"] == pytest.approx(0.19014612253850638, rel=0, abs=1e-12)


def test_retrospective_budget30_regression_fixture(store: EvidenceStore) -> None:
    doc = {
        "revision": 12,
        "preferences": {
            "quality_weight": 1.0,
            "cost_weight": 0.0,
            "cost_weights": [1, 1, 1],
            "max_read_tokens": 2048,
            "max_logical_bytes": None,
            "max_linear_macs": None,
            "grid": "original",
        },
        "average_tokens": 30,
    }
    res = compile_policy_view(store, "retrospective", doc)
    p = res["compiled_plan"]
    d = res["derived"]
    assert (p["k_a"], p["k_b"]) == (0, 50)
    assert p["prob_b"] == pytest.approx(0.6125569975447211, rel=0, abs=1e-12)
    assert p["expected_tokens"] == pytest.approx(30.0, rel=0, abs=1e-12)
    assert p["expected_bce"] == pytest.approx(0.28232456059433386, rel=0, abs=1e-12)
    assert p["expected_cost"] == pytest.approx(0.6110285304397504, rel=0, abs=1e-12)
    assert p["objective"] == pytest.approx(0.15902184374941408, rel=0, abs=1e-12)
    assert d["expected_logical_bytes"] == pytest.approx(480.0, rel=0, abs=1e-12)

    # Verify exact calibration-row MAC mixture (accounts for K=0 empty-history padding at 27,984)
    cal = store.get_calibration("retrospective")
    row_by_k = {int(r["k"]): r for r in cal["rows"]}
    expected_macs = (1.0 - p["prob_b"]) * row_by_k[0]["mean_macs"] + p["prob_b"] * row_by_k[50]["mean_macs"]
    assert d["expected_linear_macs"] == pytest.approx(expected_macs, rel=0, abs=1e-9)
    naive_macs = 21696 + 6288 * 30.0
    assert not math.isclose(d["expected_linear_macs"], naive_macs, abs_tol=1.0)


def test_retrospective_budget50_regression_fixture(store: EvidenceStore) -> None:
    doc = {
        "revision": 13,
        "preferences": {
            "quality_weight": 1.0,
            "cost_weight": 0.0,
            "cost_weights": [1, 1, 1],
            "max_read_tokens": 2048,
            "max_logical_bytes": None,
            "max_linear_macs": None,
            "grid": "original",
        },
        "average_tokens": 50,
    }
    res = compile_policy_view(store, "retrospective", doc)
    p = res["compiled_plan"]
    assert (p["k_a"], p["k_b"]) == (50, 100)
    assert p["prob_b"] == pytest.approx(0.022266007891371734, rel=0, abs=1e-12)
    assert p["expected_tokens"] == pytest.approx(50.0, rel=0, abs=1e-9)
    assert p["expected_bce"] == pytest.approx(0.28174514201246775, rel=0, abs=1e-12)


def test_chronological_budget30_regression_fixture(store: EvidenceStore) -> None:
    archived = store.get_compiled_plans("chronological")["global_budget_30"]
    doc = {
        "revision": archived["revision"],
        "preferences": archived["preferences"],
        "average_tokens": archived["average_tokens"],
    }
    res = compile_policy_view(store, "chronological", doc)
    p = res["compiled_plan"]
    assert (p["k_a"], p["k_b"]) == (0, 50)
    assert p["prob_b"] == pytest.approx(archived["prob_b"], rel=0, abs=1e-12)
    assert p["prob_b"] == pytest.approx(0.6157745711422261, rel=0, abs=1e-9)
    # Must NOT equal retrospective mixture weight
    assert abs(p["prob_b"] - 0.6125569975447211) > 1e-3


@pytest.mark.parametrize("cohort", ["retrospective", "chronological"])
def test_all_archived_plans_exact_parity(store: EvidenceStore, cohort: str) -> None:
    plans = store.get_compiled_plans(cohort)
    assert len(plans) >= 12
    cal = store.get_calibration(cohort)
    for key, archived in plans.items():
        doc = {
            "revision": archived["revision"],
            "preferences": archived["preferences"],
            "average_tokens": archived["average_tokens"],
        }
        direct = compile_policy(cal, doc)
        adapted = compile_policy_view(store, cohort, doc)["compiled_plan"]
        for candidate in (direct, adapted):
            assert candidate["k_a"] == archived["k_a"], f"{cohort}:{key} k_a mismatch"
            assert candidate["k_b"] == archived["k_b"], f"{cohort}:{key} k_b mismatch"
            assert candidate["prob_b"] == pytest.approx(archived["prob_b"], rel=0, abs=1e-12)
            assert candidate["expected_tokens"] == pytest.approx(archived["expected_tokens"], rel=0, abs=1e-12)
            assert candidate["expected_bce"] == pytest.approx(archived["expected_bce"], rel=0, abs=1e-12)
            assert candidate["expected_cost"] == pytest.approx(archived["expected_cost"], rel=0, abs=1e-12)
            assert candidate["objective"] == pytest.approx(archived["objective"], rel=0, abs=1e-12)


def test_deterministic_tie_and_assignment(store: EvidenceStore) -> None:
    # Deterministic recompilation gives identical result
    b30_archived = store.get_compiled_plans("retrospective")["budget_30"]
    doc = {
        "revision": b30_archived["revision"],
        "preferences": b30_archived["preferences"],
        "average_tokens": b30_archived["average_tokens"],
    }
    r1 = compile_policy_view(store, "retrospective", doc)["compiled_plan"]
    r2 = compile_policy_view(store, "retrospective", doc)["compiled_plan"]
    assert r1 == r2

    # Same key + plan always yields same action via actual select()
    for key in ("demo-0001", "demo-0042", "synthetic-user-x"):
        k1 = select_single_key(r1, key)["selected_k"]
        k2 = select(r1, key)
        assert k1 == k2
        assert k1 in (r1["k_a"], r1["k_b"])

    # With available_history_length, effective_tokens = min(selected_k, available)
    out = select_single_key(r1, "demo-0001", available_history_length=12)
    assert out["effective_tokens"] == min(out["selected_k"], 12)
    assert out["modeled_logical_bytes"] == 16 * out["effective_tokens"]

    # Fixed plan always selects its single fixed budget
    q09_archived = store.get_compiled_plans("retrospective")["q0.9"]
    fixed_plan = compile_policy_view(
        store,
        "retrospective",
        {
            "revision": q09_archived["revision"],
            "preferences": q09_archived["preferences"],
            "average_tokens": q09_archived["average_tokens"],
        },
    )["compiled_plan"]
    batch_fixed = demo_batch_assignment(fixed_plan, prefix="demo", count=50)
    assert batch_fixed["distribution"] == [{"k": 50, "count": 50, "share": 1.0}]

    # Mixture batch selects only supported actions and matches select() directly
    batch_mix = demo_batch_assignment(r1, prefix="demo", count=100)
    assert {item["k"] for item in batch_mix["distribution"]}.issubset({0, 50})
    assert sum(item["count"] for item in batch_mix["distribution"]) == 100
    for sample in batch_mix["samples"]:
        assert sample["selected_k"] == select(r1, sample["key"])

