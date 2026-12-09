"""Constraint semantics, hard-cap bounds, and strict input validation tests."""

from __future__ import annotations

import math

import pytest

from apps.policy_explorer.compiler_adapter import (
    EMPTY_HISTORY_MIN_MACS,
    compile_policy_view,
)
from apps.policy_explorer.evidence import EvidenceStore


@pytest.fixture(scope="module")
def store() -> EvidenceStore:
    return EvidenceStore()


def _base_doc(**overrides):
    prefs = {
        "quality_weight": 1.0,
        "cost_weight": 0.0,
        "cost_weights": [1, 1, 1],
        "max_read_tokens": 2048,
        "max_logical_bytes": None,
        "max_linear_macs": None,
        "grid": "original",
    }
    if "preferences" in overrides:
        prefs.update(overrides.pop("preferences"))
    doc = {"revision": 1, "preferences": prefs, "average_tokens": None}
    doc.update(overrides)
    return doc


def test_zero_max_read_tokens(store: EvidenceStore) -> None:
    res = compile_policy_view(store, "retrospective", _base_doc(preferences={"max_read_tokens": 0}))
    assert (res["compiled_plan"]["k_a"], res["compiled_plan"]["k_b"]) == (0, 0)


def test_arbitrary_integer_hard_token_cap_off_grid(store: EvidenceStore) -> None:
    # 37 is not in {0,1,5,10,20,50,100,2048}; highest feasible nominal K is 20
    res = compile_policy_view(store, "retrospective", _base_doc(preferences={"max_read_tokens": 37}))
    assert res["compiled_plan"]["k_a"] == 20
    assert res["compiled_plan"]["k_b"] == 20
    by_k = {r["k"]: r for r in res["constraints_by_k"]}
    assert by_k[20]["hard_feasible"] is True
    assert by_k[50]["hard_feasible"] is False


def test_zero_expected_average_tokens(store: EvidenceStore) -> None:
    res = compile_policy_view(store, "retrospective", _base_doc(average_tokens=0))
    assert (res["compiled_plan"]["k_a"], res["compiled_plan"]["k_b"]) == (0, 0)
    assert res["compiled_plan"]["expected_tokens"] == 0.0


def test_no_average_constraint_selects_full_under_quality_only(store: EvidenceStore) -> None:
    res = compile_policy_view(store, "retrospective", _base_doc(average_tokens=None))
    assert (res["compiled_plan"]["k_a"], res["compiled_plan"]["k_b"]) == (2048, 2048)


def test_mixture_permits_upper_arm_above_average_target(store: EvidenceStore) -> None:
    res = compile_policy_view(store, "retrospective", _base_doc(average_tokens=30))
    p = res["compiled_plan"]
    assert (p["k_a"], p["k_b"]) == (0, 50)
    assert p["expected_tokens"] == pytest.approx(30.0, abs=1e-10)
    by_k = {r["k"]: r for r in res["constraints_by_k"]}
    assert by_k[50]["fixed_within_average_budget"] is False
    assert by_k[50]["eligible_as_upper_mixture_arm"] is True


def test_optional_logical_byte_cap(store: EvidenceStore) -> None:
    # 16 * 50 = 800 B passes; 799 B excludes K=50 and drops to K=20
    res_ok = compile_policy_view(store, "retrospective", _base_doc(preferences={"max_logical_bytes": 800}))
    assert res_ok["compiled_plan"]["k_a"] == 50
    res_tight = compile_policy_view(store, "retrospective", _base_doc(preferences={"max_logical_bytes": 799}))
    assert res_tight["compiled_plan"]["k_a"] == 20


def test_optional_mac_cap_and_infeasible_below_empty_minimum(store: EvidenceStore) -> None:
    # 21696 + 6288*50 = 336096 allows K=50
    res_50 = compile_policy_view(store, "retrospective", _base_doc(preferences={"max_linear_macs": 336096}))
    assert res_50["compiled_plan"]["k_a"] == 50

    # Empty-history minimum is 27,984; exact 27,984 allows K=0/1; 27,983 is infeasible
    assert EMPTY_HISTORY_MIN_MACS == 27984
    res_min = compile_policy_view(store, "retrospective", _base_doc(preferences={"max_linear_macs": 27984}))
    assert res_min["compiled_plan"]["k_a"] == 0

    with pytest.raises(ValueError, match="No feasible global policy"):
        compile_policy_view(store, "retrospective", _base_doc(preferences={"max_linear_macs": 27983}))


@pytest.mark.parametrize(
    "bad_doc",
    [
        _base_doc(preferences={"max_read_tokens": -1}),
        _base_doc(preferences={"max_read_tokens": 2049}),
        _base_doc(preferences={"max_logical_bytes": -16}),
        _base_doc(preferences={"max_linear_macs": -1}),
        _base_doc(preferences={"cost_weights": [0, 0, 0]}),
        _base_doc(preferences={"cost_weights": [-1, 1, 1]}),
        _base_doc(preferences={"quality_weight": math.nan, "cost_weight": 0.0}),
        _base_doc(preferences={"quality_weight": math.inf, "cost_weight": 0.0}),
        _base_doc(preferences={"cost_weights": [1, math.nan, 1]}),
        _base_doc(preferences={"grid": "extended"}),
        _base_doc(average_tokens=-1),
        _base_doc(average_tokens=2049),
        _base_doc(average_tokens=math.nan),
        _base_doc(average_tokens=True),
        _base_doc(revision=0),
    ],
)
def test_invalid_inputs_rejected_strictly(store: EvidenceStore, bad_doc: dict) -> None:
    with pytest.raises(ValueError):
        compile_policy_view(store, "retrospective", bad_doc)

