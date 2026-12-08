"""Reconstruct causal KuaiRand histories and audit the frozen Global snapshot read-only."""

from collections import Counter
from hashlib import file_digest
from itertools import combinations, groupby
import json
from pathlib import Path
import sqlite3

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data/processed"
RAW = ROOT / "data/raw/KuaiRand-1K/data"
GLOBAL = ROOT / "reports/global_release_v1"
OUT = GLOBAL / "scientific_evaluation/dataset"
SPLITS = ("train", "validation", "test")
EVENT = ["user_id", "video_id", "time_ms", "long_view"]
DAY = 86_400_000
CAP = 2048


def sha(path):
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def iso(value):
    return pd.to_datetime(int(value), unit="ms", utc=True).isoformat()


def counts(data):
    assert not data[EVENT].isna().any().any()
    assert data.long_view.isin([0, 1]).all()
    return {
        "rows": len(data), "users": data.user_id.nunique(), "items": data.video_id.nunique(),
        "start_utc": iso(data.time_ms.min()), "end_utc": iso(data.time_ms.max()),
        "positive_count": int(data.long_view.sum()), "positive_fraction": data.long_view.mean(),
    }


def history_stats(h):
    q = h.quantile([.5, .9, .95, .99])
    return {
        "history_mean": h.mean(), "history_median": q[.5], "history_std_population": h.std(ddof=0),
        "history_p90": q[.9], "history_p95": q[.95], "history_p99": q[.99],
        "history_max": h.max(), "empty_count": h.eq(0).sum(), "empty_fraction": h.eq(0).mean(),
        "cap_count": h.eq(CAP).sum(), "cap_fraction": h.eq(CAP).mean(), "sum_tokens": h.sum(),
    }


def reconstruct(history, standard):
    """Independent bounds via binary search, preserving the builder's stable tie order."""
    source = {user: block[["time_ms", "video_id"]].to_numpy() for user, block in
              standard.sort_values(["user_id", "time_ms"]).groupby("user_id", sort=False)}
    audit = Counter(checked=len(history), ordered_mismatch=0, multiset_mismatch=0,
                    declared_length_mismatch=0, availability_flag_mismatch=0,
                    events_exactly_at_target_excluded=0, events_at_lower_boundary_included_before_cap=0,
                    cases_cutting_equal_timestamp_tie=0, distinct_id_windows_with_ties=0)
    empty = np.empty((0, 2), dtype=np.int64)
    for row in history.itertuples():
        events = source.get(row.user_id, empty)
        times = events[:, 0]
        low = np.searchsorted(times, row.time_ms - DAY, side="left")
        hi = np.searchsorted(times, row.time_ms, side="left")
        start = max(low, hi - CAP)
        frozen = row.history
        current = events[start:hi, 1]
        audit["declared_length_mismatch"] += len(frozen) != row.history_len or len(frozen) > CAP
        audit["availability_flag_mismatch"] += int(hi > low) != row.history_available
        audit["events_exactly_at_target_excluded"] += np.searchsorted(times, row.time_ms, side="right") - hi
        audit["events_at_lower_boundary_included_before_cap"] += (
            np.searchsorted(times, row.time_ms - DAY, side="right") - low
        )
        audit["cases_cutting_equal_timestamp_tie"] += start > low and times[start-1] == times[start]
        audit["distinct_id_windows_with_ties"] += bool(
            ((np.diff(times[start:hi]) == 0) & (np.diff(current) != 0)).any()
        )
        if not np.array_equal(current, frozen):
            audit["ordered_mismatch"] += 1
            audit["multiset_mismatch"] += Counter(current) != Counter(frozen)
    return {k: int(v) for k, v in audit.items()}


def storage(calibration, histories, vocab):
    root = GLOBAL / "runtime/snapshots" / calibration["snapshot_id"]
    envelope = json.loads((root / "manifest.json").read_text())
    manifest = envelope["manifest"]
    assert manifest["id"] == calibration["snapshot_id"]
    assert manifest["metadata"]["checkpoint_sha256"] == calibration["checkpoint_sha256"]
    assert manifest["metadata"]["vocab_sha256"] == calibration["vocab_sha256"]
    assert envelope.get("signature")
    for name, digest in manifest["files"].items():
        assert sha(root / name) == digest
    for index, info in enumerate(manifest["bloom"]):
        assert sha(root / f"shard_{index}.bloom") == info["sha256"]
    # Global stores the validation and test union. Keys are evaluation IDs.
    expected = {str(k): vocab.loc[v].to_numpy() for k, v in histories.items()}
    observed = set()
    per_shard = []
    for path in sorted(root.glob("shard_*.sqlite")):
        with sqlite3.connect(path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True) as connection:
            pages = dict(connection.execute("SELECT name, SUM(pgsize) FROM dbstat GROUP BY name"))
            meta = dict(connection.execute("SELECT key, n FROM meta"))
            assert not set(meta).intersection(observed)
            observed.update(meta)
            assert all(k in expected and len(expected[k]) == n for k, n in meta.items())
            seen_tokens = 0
            for key, rows in groupby(connection.execute("SELECT key, pos, item FROM tokens ORDER BY key, pos"),
                                     key=lambda row: row[0]):
                sequence = [(pos, item) for _, pos, item in rows]
                assert np.array_equal(np.asarray(sequence), np.column_stack((np.arange(meta[key]), expected[key])))
                seen_tokens += len(sequence)
            assert seen_tokens == sum(meta.values())
            per_shard.append({
                "shard": path.stem, "histories": len(meta), "history_token_rows": seen_tokens,
                "summary_block_rows": connection.execute("SELECT COUNT(*) FROM blocks").fetchone()[0],
                "sqlite_bytes": path.stat().st_size, "bloom_bytes": path.with_suffix(".bloom").stat().st_size,
                "meta_table_bytes": pages["meta"], "meta_key_index_bytes": pages["sqlite_autoindex_meta_1"],
                "token_table_primary_btree_bytes": pages["tokens"],
                "block_table_primary_btree_bytes": pages["blocks"],
            })
    assert observed == set(expected) and len(observed) == manifest["records"]
    metadata = {
        "snapshot_id": manifest["id"], "manifest_bytes": (root / "manifest.json").stat().st_size,
        "manifest_signature_present": True, "hmac_reverified": False,
        "sqlite_and_bloom_checksums_verified": True, "exact_mapped_history_sequences_verified": len(observed),
        "included_splits": ["validation", "test"],
    }
    return pd.DataFrame(per_shard), metadata



def holdout_audit():
    """Compare local alternative holdout memberships and frozen vocabulary identities."""
    base = {split: set(pd.read_parquet(PROCESSED/f"{split}.parquet", columns=["eval_idx"]).eval_idx)
            for split in SPLITS}
    rolling = []
    for path in sorted((PROCESSED/"experiments/sliding_window_1day").glob("fold_*/test.parquet")):
        test = set(pd.read_parquet(path, columns=["evaluation_id"]).evaluation_id)
        rolling.append({"name": path.parent.name, "test_examples": len(test),
                        "overlap": {s: len(ids & test) for s, ids in base.items()}})
    external = []
    global_cal = json.loads((GLOBAL/"calibration.json").read_text())
    for name in ("kuairec", "vklsvd", "wechat"):
        processed = ROOT/"data"/name/"processed"
        artifact = ROOT/"reports"/f"{name}_v1"
        contract = json.loads((artifact/"cache/contract.json").read_text())
        checkpoint = sha(artifact/"behavior.pt")
        vocabulary = sha(processed/"video_vocab.parquet")
        assert checkpoint == contract["checkpoint_sha256"]
        external.append({"dataset": name, "checkpoint_sha256": checkpoint, "vocabulary_sha256": vocabulary,
                         "matches_global_checkpoint": checkpoint == global_cal["checkpoint_sha256"],
                         "matches_global_vocabulary": vocabulary == global_cal["vocab_sha256"],
                         "frozen_transfer_eligible": False})
    report = {"status": "No verified unused frozen-compatible holdout",
              "rolling_tests": rolling, "external_local_artifacts": external,
              "notes": "All currently eligible KuaiRand evaluation IDs occur in the consumed splits. "
                       "External checkpoint and vocabulary mismatches rule out direct frozen replay. "
                       "The external label mapping and point-in-time protocol need separate verification."}
    (OUT/"holdout_audit.json").write_text(json.dumps(report, indent=2)+"\n")

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    records, frame = [], {}
    for path in sorted(RAW.glob("log_*.csv")):
        data = pd.read_csv(path, usecols=EVENT, dtype={
            "user_id": "int32", "video_id": "int32", "time_ms": "int64", "long_view": "int8",
        })
        frame[path.stem] = data
        records.append({"source": path.name, **counts(data)})
    assert len(frame) == 3
    standard = pd.concat([v for k, v in frame.items() if k.startswith("log_standard_")], ignore_index=True)
    random_log = next(v for k, v in frame.items() if k.startswith("log_random_"))
    combined = pd.concat([standard, random_log], ignore_index=True)
    records += [{"source": "standard_combined", **counts(standard)}, {"source": "all_logs", **counts(combined)}]
    print("Raw counts complete", flush=True)
    events = pd.read_parquet(PROCESSED / "evaluation_events.parquet", columns=["evaluation_id", *EVENT])
    assert events.evaluation_id.is_unique
    event_join = events.groupby(EVENT).size().rename("processed").to_frame().join(
        random_log.drop_duplicates(EVENT[:-1]).groupby(EVENT).size().rename("raw"), how="outer").fillna(0)
    assert event_join.processed.eq(event_join.raw).all()
    history = pd.read_parquet(PROCESSED / "phase7/history_KFull.parquet")
    assert history.evaluation_id.is_unique
    pd.testing.assert_frame_equal(
        events.set_index("evaluation_id")[EVENT].sort_index(),
        history.set_index("evaluation_id")[EVENT].sort_index(), check_dtype=False,
    )
    causal = reconstruct(history, standard)
    print("Raw history reconstruction:", causal, flush=True)
    vpath = PROCESSED / "video_vocab.parquet"
    vocab_table = pd.read_parquet(vpath)
    vocab = vocab_table.set_index("raw_video_id").video_idx + 1
    assert vocab.index.is_unique and vocab.is_unique and vocab.min() == 1 and vocab.max() == len(vocab)
    calibration = json.loads((GLOBAL / "calibration.json").read_text())
    assert sha(vpath) == calibration["vocab_sha256"]
    assert sha(GLOBAL / "runtime/ranker.pt") == calibration["checkpoint_sha256"]
    summary, distributions = [], []
    column_mismatches = {}
    full = history.set_index("evaluation_id")
    consumed, chronological = {}, {}
    for name in SPLITS:
        dataframe = pd.read_parquet(PROCESSED / f"{name}.parquet",
                                    columns=["eval_idx", "history_len_full", "history_full_len", *EVENT[:-1]])
        assert dataframe.eval_idx.is_unique
        rows = full.loc[dataframe.eval_idx]
        column_mismatches[name] = {
            key: int(np.count_nonzero(dataframe[key].to_numpy() != rows[replacement].to_numpy()))
            for key, replacement in zip([*EVENT[:-1], "history_len_full", "history_full_len"],
                                        [*EVENT[:-1], "history_len", "history_len"])
        }
        consumed[name] = rows
        ordered = pd.read_parquet(PROCESSED / f"splits/KFull/{name}.parquet",
                                  columns=["evaluation_id", "history_len", *EVENT]).set_index("evaluation_id")
        assert ordered.index.is_unique
        pd.testing.assert_frame_equal(ordered, full.loc[ordered.index, ordered.columns], check_dtype=False)
        chronological[name] = full.loc[ordered.index]
    memberships = {"ranker_consumed": consumed, "chronological_phase7": chronological}
    overlaps = []
    for protocol, split in memberships.items():
        assert sum(map(len, split.values())) == len(history)
        for name, rows in [*split.items(), ("all", full)]:
            if name == "all" and protocol != "ranker_consumed":
                continue
            history_items = np.concatenate(rows.history.to_numpy())
            summary.append({
                "protocol": protocol, "split": name, **counts(rows), **history_stats(rows.history_len),
                "candidate_oov_rows": (~rows.video_id.isin(vocab.index)).sum(),
                "history_oov_tokens": (~pd.Series(history_items).isin(vocab.index)).sum(),
            })
            for lower in range(0, CAP, 64):
                distributions.append({"protocol": protocol, "split": name, "lower_inclusive": lower,
                                      "upper_inclusive": lower+63,
                                      "examples": int(rows.history_len.between(lower, lower+63).sum())})
            distributions.append({"protocol": protocol, "split": name, "lower_inclusive": CAP,
                                  "upper_inclusive": CAP, "examples": int(rows.history_len.eq(CAP).sum())})
        for a, b in combinations(SPLITS, 2):
            wa, wb = split[a], split[b]
            ids = len(wa.index.intersection(wb.index))
            assert ids == 0
            shared_users = set(wa.user_id) & set(wb.user_id)
            a_max = wa.groupby("user_id").time_ms.max().loc[list(shared_users)]
            b_min = wb.groupby("user_id").time_ms.min().loc[list(shared_users)]
            overlaps.append({
                "protocol": protocol, "earlier_split": a, "later_split": b,
                "shared_evaluation_ids": ids, "shared_users": len(shared_users),
                "strict_global_time_order": bool(wa.time_ms.max() < wb.time_ms.min()),
                "between_split_gap_ms": int(wb.time_ms.min()-wa.time_ms.max()),
                "shared_users_not_strictly_ordered": int((a_max >= b_min).sum()),
            })
    snapshot, meta = storage(calibration, pd.concat([consumed[s] for s in ("validation", "test")]).history, vocab)
    meta.update({k: int(snapshot[k].sum()) for k in snapshot if k != "shard"})
    meta["snapshot_total_bytes"] = meta["sqlite_bytes"] + meta["bloom_bytes"] + meta["manifest_bytes"]
    evidence = {
        "protocol": {"window": "[t-86400000, t)", "cap": CAP, "source": "standard logs only",
                     "ties": "original CSV file and row order within equal (user,time) keys"},
        "causal_reconstruction": causal, "eligible_random_examples": len(events),
        "raw_random_duplicate_target_rows": len(random_log) - len(events),
        "vocabulary": {"items": len(vocab), "padding_index": 0, "raw_unique_items_outside_vocab": int(
            (~pd.Series(combined.video_id.unique()).isin(vocab.index)).sum()),
            "raw_rows_outside_vocab": int((~combined.video_id.isin(vocab.index)).sum())},
        "snapshot": meta, "split_overlap": overlaps,
        "legacy_split_columns_disagree_with_key_join": column_mismatches,
        "membership_intersection_by_split": {
            a: {b: len(consumed[a].index.intersection(chronological[b].index)) for b in SPLITS}
            for a in SPLITS
        },
    }
    pd.DataFrame(records).to_csv(OUT / "raw_sources.csv", index=False)
    pd.DataFrame(summary).to_csv(OUT / "split_statistics.csv", index=False)
    pd.DataFrame(distributions).to_csv(OUT / "history_distribution.csv", index=False)
    snapshot.to_csv(OUT / "snapshot_shards.csv", index=False)
    (OUT / "dataset_audit.json").write_text(json.dumps(evidence, indent=2) + "\n")
    holdout_audit()
    print("Dataset audit saved", flush=True)


if __name__ == "__main__":
    main()
