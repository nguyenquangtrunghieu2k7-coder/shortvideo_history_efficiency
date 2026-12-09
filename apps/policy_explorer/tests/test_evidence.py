"""Evidence provenance, cohort separation, and archived-plan matching tests."""

from __future__ import annotations

import inspect
from pathlib import Path

import pytest

from apps.policy_explorer import compiler_adapter
from apps.policy_explorer.compiler_adapter import compile_policy_view
from apps.policy_explorer.evidence import EvidenceError, EvidenceStore


@pytest.fixture(scope="module")
def store() -> EvidenceStore:
    return EvidenceStore()


def test_pinned_revisions_and_all_allowlisted_artifacts_verify(store: EvidenceStore) -> None:
    assert store.manifest["canonical_revision"] == "8561ac6790066b39171c30f026ad4118644eda8d"
    assert store.manifest["chronological_revision"] == "891dc1cf6caf652a2b52569172499dee8f720922"
    keys = store.list_allowlisted_keys()
    assert len(keys) == 17
    for k in keys:
        raw = store.load_raw_bytes(k)
        assert len(raw) > 0


def test_calibration_identities_and_cohort_separation(store: EvidenceStore) -> None:
    cal_r = store.get_calibration("retrospective")
    cal_c = store.get_calibration("chronological")
    assert cal_r["fit_requests"] == 4366
    assert cal_c["fit_requests"] == 4219
    assert cal_c["fit_users"] == 457
    assert cal_r["checkpoint_sha256"] != cal_c["checkpoint_sha256"]

    qr_r = store.get_quality_resource_payload("retrospective")
    qr_c = store.get_quality_resource_payload("chronological")
    assert qr_r["total_configurations"] == 125
    assert qr_r["equivalence_classes"] == 97
    assert len(qr_r["fixed_k_sweep"]) == 14
    assert qr_r["has_gauc_ci"] is True
    assert qr_r["has_logloss_ci"] is True

    assert len(qr_c["fixed_k_sweep"]) == 14
    assert qr_c["has_gauc_ci"] is False
    assert qr_c["has_logloss_ci"] is False
    assert all(p["delta_gauc_lo95"] is None and p["delta_logloss_lo95"] is None for p in qr_c["policies"])
    assert qr_r["revision"] != qr_c["revision"]


def test_archived_match_exact_vs_custom_plan_no_fake_results(store: EvidenceStore) -> None:
    # Exact published Budget-30 matches archived retrospective test evaluation
    b30_doc = store.get_presets("retrospective")[0]["document"]
    res_b30 = compile_policy_view(store, "retrospective", b30_doc)
    match = res_b30["archived_test_match"]
    assert match is not None
    assert match["policy_id"] == "global_budget_30"
    assert match["auc"] == pytest.approx(0.703636, abs=1e-5)
    assert match["read_tokens"] == pytest.approx(29.93, abs=0.02)

    # Custom average_tokens=37 has NO archived evaluation -> must return None (never interpolate)
    custom_doc = {
        "revision": 99,
        "preferences": {
            "quality_weight": 1.0,
            "cost_weight": 0.0,
            "cost_weights": [1, 1, 1],
            "max_read_tokens": 2048,
            "max_logical_bytes": None,
            "max_linear_macs": None,
            "grid": "original",
        },
        "average_tokens": 37,
    }
    res_custom = compile_policy_view(store, "retrospective", custom_doc)
    assert res_custom["archived_test_match"] is None


def test_scalability_domains_stay_separate(store: EvidenceStore) -> None:
    sc = store.get_scalability_payload()
    assert len(sc["native_matched"]["rows"]) == 10
    assert len(sc["docker_8w"]["rows"]) == 18
    assert len(sc["concurrency"]["rows"]) == 15
    assert len(sc["offered_load"]["rows"]) == 12
    assert len(sc["sustained_load"]["rows"]) == 2
    assert len(sc["sustained_load"]["windows"]) == 20
    assert len(sc["storage_scaling"]["rows"]) == 16
    assert len(sc["network_sensitivity"]["rows"]) == 105


def test_safe_errors_for_unallowlisted_or_unavailable_repo(store: EvidenceStore, tmp_path: Path) -> None:
    with pytest.raises(EvidenceError, match="allowlist"):
        store.load_raw_bytes("nonexistent_secret_file")

    bad_store = EvidenceStore(repo_root=tmp_path)
    with pytest.raises(EvidenceError, match="Unavailable pinned Git object"):
        bad_store.load_raw_bytes("retrospective_calibration")


def test_compiler_adapter_never_imports_publish() -> None:
    import ast
    tree = ast.parse(inspect.getsource(compiler_adapter))
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            assert all(alias.name != "publish" for alias in node.names)
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                assert node.func.id != "publish"
            elif isinstance(node.func, ast.Attribute):
                assert node.func.attr != "publish"
