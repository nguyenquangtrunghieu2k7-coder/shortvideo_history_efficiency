"""Recover validation selections and published external evidence from local Git refs."""

import csv
import io
import json
import subprocess

from scripts.scientific_dataset import GLOBAL, ROOT, sha
from scripts.scientific_serving import OUT, atomic

SCIENCE = OUT.parent


def read(path):
    return json.loads(path.read_text())


def joined(ref, path):
    return subprocess.check_output(["git", "show", f"{ref}:{path}"], cwd=ROOT, text=True)


def main():
    m4 = ROOT/"reports/m4_research_v3"
    m5 = ROOT/"reports/m5_release_v1"
    m6 = ROOT/"reports/m6_selector_v1"
    global_config = read(GLOBAL/"calibration.json")
    winners = {
        "m4": read(m4/"summary.json")["selected_on_validation"],
        "m5": read(m5/"summary.json")["selected_model"],
        "m6": read(m6/"frozen_selection.json")["winner"],
    }
    assert winners == {"m4": "behavior", "m5": "extra_trees", "m6": "m5_extra_trees"}
    hashes = {path.relative_to(ROOT).as_posix(): sha(path) for path in (
        m4/"behavior.pt", m4/"int8.joblib", m5/"selector.joblib", m6/"selector_alternatives.joblib",
        m6/"selected_actions.npz", m6/"frozen_selection.json", m5/"frozen_plan.json", m5/"predictions.npz", GLOBAL/"calibration.json", GLOBAL/"compiled_plans.json",
        GLOBAL/"runtime/snapshots"/global_config["snapshot_id"]/"manifest.json",
    )}
    assert hashes["reports/m4_research_v3/behavior.pt"] == global_config["checkpoint_sha256"]
    assert hashes["reports/m4_research_v3/int8.joblib"] == read(m4/"int8_prepared.json")["bundle_sha256"]
    assert read(m5/"summary.json")["checkpoint_sha256"] == global_config["checkpoint_sha256"]
    assert read(m5/"summary.json")["snapshot_id"] == global_config["snapshot_id"]
    assert hashes["reports/m5_release_v1/predictions.npz"] == read(
        ROOT/"reports/m6_cache_v1/contract.json")["test_predictions_sha256"]
    branch_labels = {"kuairec": "repeat-watch proxy", "vklsvd": "watch time ≥10 seconds",
                     "wechat": "watch ratio ≥0.8"}
    holdout = read(SCIENCE/"dataset/holdout_audit.json")
    verified_local = {r["dataset"]: r for r in holdout["external_local_artifacts"]}
    recovered = []
    for name, label in branch_labels.items():
        ref = f"research/{name}-generalization"
        commit = subprocess.check_output(["git", "rev-parse", ref], cwd=ROOT, text=True).strip()
        base = f"reports/{name}_v1"
        offline = json.loads(joined(commit, f"{base}/summary.json"))
        training = json.loads(joined(commit, f"{base}/training_contract.json"))
        http = json.loads(joined(commit, f"reports/{name}_http_v1/summary.json"))
        snapshot_contract = json.loads(joined(commit, f"reports/{name}_http_v1/snapshot_contract.json"))
        assert offline["checkpoint_sha256"] == http["checkpoint_sha256"] == verified_local[name]["checkpoint_sha256"]
        assert training["behavior"] and not training["distill"]
        snapshot = ROOT/f"reports/{name}_http_v1/snapshots"/http["snapshot_id"]/"manifest.json"
        signed = read(snapshot)
        assert signed["manifest"]["id"] == http["snapshot_id"]
        assert signed["manifest"]["metadata"]["checkpoint_sha256"] == offline["checkpoint_sha256"]
        assert signed["manifest"]["metadata"]["vocab_sha256"] == verified_local[name]["vocabulary_sha256"]
        rows = list(csv.DictReader(io.StringIO(joined(commit, f"{base}/quality_cost.csv"))))
        chosen = {(x["method"],x["profile"]):x for x in rows}
        external = {key: {k: float(chosen[p][k]) for k in ("auc", "gauc", "bce", "mean_k", "mean_bytes")}
                    for key,p in {"fixed50": ("fixed","K50"), "full": ("fixed","K2048"),
                                  "global_q0.9": ("global","q0.9"), "extra_trees_q0.9": ("extra_trees","q0.9")}.items()}
        assert http["status"] == "NATIVE_PASS" and all(http["gates"].values())
        recovered.append(dict(dataset=offline["dataset"], label=label, git_ref=ref, git_commit=commit,
                              snapshot_id=http["snapshot_id"], snapshot_manifest_sha256=sha(snapshot),
                              checkpoint_sha256=offline["checkpoint_sha256"],
                              vocabulary_sha256=verified_local[name]["vocabulary_sha256"],
                              examples={k: offline[k] for k in ("train_requests","validation_requests","test_requests","positive_rate")},
                              training=training, quality=external, comparisons=offline["comparisons"],
                              native_http_requests=http["http_requests"], native_scope=http["scope"],
                              native_gates=http["gates"], snapshot_contract_fields=sorted(snapshot_contract),
                              limitations=offline["limitations"]))
    atomic(SCIENCE/"canonical_artifact_hashes.json", {"selected": winners, "hashes": hashes})
    atomic(OUT/"framework_generalization.json", {"scope": "Previously trained local dataset-specific artifacts", "datasets": recovered})


if __name__ == "__main__":
    main()
