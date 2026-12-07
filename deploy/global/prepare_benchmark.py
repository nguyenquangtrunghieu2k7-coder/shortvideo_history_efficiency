"""Create private paired test workload from the existing frozen prediction cache."""
import argparse
import json
from pathlib import Path
import numpy as np
from src.integration import m3_product as p, m5_selector as s
from src.integration.global_policy import KS
from src.integration.m23_persistent_store import _sha


def prepare(runtime, m5, cache, output, sample, seed):
    table = json.loads((runtime / "calibration.json").read_text())
    prior = json.loads((m5 / "summary.json").read_text())
    contract = json.loads((cache / "contract.json").read_text())
    pred = m5 / "predictions.npz"
    ck = _sha(runtime / "ranker.pt")
    vocab = _sha(runtime / "data" / "video_vocab.parquet")
    if (ck != table["checkpoint_sha256"] or ck != contract["checkpoint"] or ck != prior["checkpoint_sha256"]
            or table["snapshot_id"] != contract["snapshot"] or table["snapshot_id"] != prior["snapshot_id"]
            or vocab != table["vocab_sha256"] or vocab != _sha(p.baseline.VIDEO_VOCAB_FILE)
            or _sha(pred) != contract["test_predictions_sha256"] or tuple(prior["actions"]) != s.ACTION_NAMES):
        raise ValueError("Frozen runtime/cache provenance mismatch")
    with np.load(pred, allow_pickle=False) as z, np.load(cache / "test_features.npz", allow_pickle=False) as t:
        ids = z["evaluation_ids"]
        n = t["N"]
        y, u = z["labels"], z["users"]
        if not np.array_equal(ids, t["ids"]) or len(set(ids)) != len(ids):
            raise ValueError("Test IDs mismatch")
        columns = [s.ACTION_NAMES.index("recent_" + str(k)) for k in KS]
        scores = z["action_predictions"][:, columns]
        if scores.shape != (len(ids), len(KS)) or not np.isfinite(scores).all() or not ((scores >= 0) & (scores <= 1)).all():
            raise ValueError("Invalid cached scores")
        if len(n) != len(ids) or not ((n >= 0) & (n <= 2048)).all():
            raise ValueError("Invalid history lengths")
        ev = p.events_only().set_index("evaluation_id").loc[ids]
        if not np.array_equal(ev.long_view.to_numpy(), y) or not np.array_equal(ev.user_id.to_numpy(), u):
            raise ValueError("Event alignment mismatch")
        ix = np.sort(np.random.default_rng(seed).choice(len(ids), min(sample, len(ids)), replace=False))
        rows = [{"request": {"history_key": str(int(ids[i])), "candidate_id": int(ev.candidate.iloc[i]),
                             "user_id": int(u[i]), "policy": "preference"},
                 "history_length": int(n[i]), "scores": scores[i].tolist()} for i in ix]
    data = {"schema": 1, "snapshot_id": table["snapshot_id"], "checkpoint_sha256": ck,
            "calibration_sha256": _sha(runtime / "calibration.json"), "predictions_sha256": _sha(pred),
            "seed": seed, "source_count": len(ids), "budgets": list(KS), "rows": rows}
    output.parent.mkdir(parents=True, exist_ok=True)
    import os
    fd = os.open(output, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w") as f:
        json.dump(data, f, separators=(",", ":"), allow_nan=False)
    print("WORKLOAD_READY", len(rows), output)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runtime", type=Path, default=Path("reports/global_release_v1/runtime"))
    ap.add_argument("--m5-dir", type=Path, default=Path("reports/m5_release_v1"))
    ap.add_argument("--cache", type=Path, default=Path("reports/m6_cache_v1"))
    ap.add_argument("--output", type=Path, default=Path("reports/global_release_v1/private/benchmark_workload.json"))
    ap.add_argument("--sample", type=int, default=256)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    if a.sample < 1:
        ap.error("Positive sample required")
    prepare(a.runtime, a.m5_dir, a.cache, a.output, a.sample, a.seed)


if __name__ == "__main__":
    main()
