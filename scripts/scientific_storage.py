"""Build isolated signed snapshot replicas by copying exact frozen history records."""

import argparse
from collections import Counter
from contextlib import closing
import hashlib
import hmac
import json
import os
from pathlib import Path
import random
import shutil
import sqlite3
import tempfile
import time

import psutil

from scripts.scientific_dataset import sha
from scripts.scientific_serving import ARM_IMAGE, OUT, PRIVATE, RUNTIME, atomic, bench, closed, ledger, service, utc, workload
from src.integration.m3_store import Store, canonical, route
from src.bloom_pipeline.bloom_filter import BloomFilter

SCRATCH = PRIVATE/"scientific_storage"
SCHEMA = """
CREATE TABLE meta(key TEXT PRIMARY KEY,n INTEGER NOT NULL);
CREATE TABLE tokens(key TEXT NOT NULL,pos INTEGER NOT NULL,item INTEGER NOT NULL,PRIMARY KEY(key,pos)) WITHOUT ROWID;
CREATE TABLE blocks(key TEXT NOT NULL,b INTEGER NOT NULL,lo INTEGER NOT NULL,hi INTEGER NOT NULL,
                    centroid BLOB NOT NULL,PRIMARY KEY(key,b)) WITHOUT ROWID;
CREATE TEMP TABLE mapping(new TEXT PRIMARY KEY,old TEXT) WITHOUT ROWID;
"""


def clone_key(key, ordinal):
    return key if ordinal == 0 else f"synthetic-{ordinal}-{key}"


def database(path):
    return sqlite3.connect(path.resolve().as_uri()+"?mode=ro&immutable=1", uri=True)


def exact_counts(snapshot):
    counts = Counter()
    for shard in sorted(snapshot.glob("shard_*.sqlite")):
        with closing(database(shard)) as db:
            count, rows = db.execute("SELECT COUNT(*), COALESCE(SUM(n),0) FROM meta").fetchone()
            counts.update(records=count, expected_tokens=rows)
            for table in ("tokens", "blocks"):
                counts[table] += db.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
    assert counts["expected_tokens"] == counts["tokens"]
    return counts


def build_copy(original, scale, secret):
    SCRATCH.mkdir(parents=True, exist_ok=True, mode=0o700)
    source_digest = sha(original.path/"manifest.json")
    identity = hashlib.sha256(f"scientific-snapshot-v1:{source_digest}:{scale}".encode()).hexdigest()[:32]
    dest = SCRATCH/identity
    stat_path = SCRATCH/f"{identity}-build.json"
    if dest.exists():
        metadata = json.loads(stat_path.read_text())
        assert metadata["manifest_sha256"] == sha(dest/"manifest.json")
        Store(SCRATCH, identity, secret)
        return dest, metadata
    base_bytes = sum(p.stat().st_size for p in original.path.iterdir() if p.is_file())
    if shutil.disk_usage(SCRATCH).free < 4*scale*base_bytes:
        raise ValueError(f"Insufficient build headroom for {scale}x")
    process = psutil.Process()
    rss = []
    start, clock = time.time(), time.perf_counter()
    staging = Path(tempfile.mkdtemp(dir=SCRATCH, prefix=".build-"))
    temporary = staging/identity
    temporary.mkdir(mode=0o755)
    shards = original.manifest["shards"]
    records = []
    for i in range(shards):
        with original.connect(i) as db:
            records.append([k for k, in db.execute("SELECT key FROM meta ORDER BY key")])
    copies = [[[] for _ in range(shards)] for _ in range(shards)]
    for i, keys in enumerate(records):
        for key in keys:
            for replica in range(scale):
                cloned = clone_key(key, replica)
                copies[route(cloned, shards)][i].append((cloned, key))

    try:
        manifest = dict(original.manifest, id=identity, records=original.manifest["records"]*scale,
                        files={}, bloom=[])
        for out, sources in enumerate(copies):
            target = temporary/f"shard_{out}.sqlite"
            with closing(sqlite3.connect(target, uri=True)) as db:
                db.execute("PRAGMA temp_store=MEMORY")
                db.executescript(SCHEMA)
                for index, pairs in enumerate(sources):
                    if not pairs:
                        continue
                    source = (original.path/f"shard_{index}.sqlite").resolve().as_uri()+"?mode=ro&immutable=1"
                    db.execute("ATTACH DATABASE ? AS original", (source,))
                    db.executemany("INSERT INTO mapping VALUES (?, ?)", pairs)
                    db.execute("INSERT INTO meta SELECT m.new, n FROM mapping m CROSS JOIN original.meta src ON m.old=src.key")
                    db.execute("INSERT INTO tokens SELECT m.new, pos, item FROM mapping m CROSS JOIN original.tokens src ON m.old=src.key")
                    db.execute("INSERT INTO blocks SELECT m.new, b, lo, hi, centroid FROM mapping m CROSS JOIN original.blocks src ON m.old=src.key")
                    db.execute("DELETE FROM mapping")
                    db.commit()
                    db.execute("DETACH DATABASE original")
                    rss.append(process.memory_info().rss)
                assert db.execute("PRAGMA quick_check").fetchone() == ("ok",)
                keys = [k for k, in db.execute("SELECT key FROM meta")]
            bloom = BloomFilter(max(64, len(keys)*12), 7)
            for key in keys:
                bloom.add(key)
            bp = temporary/f"shard_{out}.bloom"
            bp.write_bytes(bloom.bit_array)
            manifest["bloom"].append(dict(m=bloom.m, k=bloom.k, sha256=sha(bp)))
            manifest["files"][target.name] = sha(target)
        counts = exact_counts(temporary)
        prior = exact_counts(original.path)
        assert all(counts[k] == prior[k]*scale for k in prior)
        payload = {"manifest": manifest, "signature": hmac.new(secret, canonical(manifest), hashlib.sha256).hexdigest()}
        (temporary/"manifest.json").write_bytes(canonical(payload))
        elapsed = time.perf_counter()-clock
        metadata = dict(scale=scale, snapshot_id=identity, source_manifest_sha256=source_digest,
                        manifest_sha256=sha(temporary/"manifest.json"),
                        snapshot_bytes=sum(p.stat().st_size for p in temporary.iterdir()),
                        sqlite_bytes=sum(p.stat().st_size for p in temporary.glob("*.sqlite")),
                        bloom_bytes=sum(p.stat().st_size for p in temporary.glob("*.bloom")),
                        build_verify_s=elapsed, utc_start=utc(start), utc_end=utc(),
                        peak_sampled_build_rss_bytes=max(rss), histories=counts["records"],
                        token_rows=counts["tokens"], block_rows=counts["blocks"])
        verify = time.perf_counter()
        verified = Store(staging, identity, secret)
        assert all(b is not None for b in verified.blooms)
        metadata["signed_reopen_s"] = time.perf_counter()-verify
        temporary.replace(dest)
        atomic(stat_path, metadata)
        return dest, metadata
    finally:
        shutil.rmtree(staging)


def replay(source, scale, kind):
    if kind == "fixed":
        return source
    ordinals = [i % scale for i in range(len(source))]
    random.Random(42).shuffle(ordinals)
    return [r | {"request": r["request"] | {"history_key": clone_key(r["request"]["history_key"], k)}}
            for r, k in zip(source, ordinals)]


def lookups(store, original, rows, source, budget):
    original_sequences = [original.lookup(r["request"]["history_key"], "recent", hi=budget,
                                          mode="indexed_exact")[0] for r in source]
    for r in rows[:8]:
        store.lookup(r["request"]["history_key"], "recent", hi=budget, mode="indexed_exact")
    times = []
    for row, reference in zip(rows, original_sequences):
        started = time.perf_counter()
        value, stats = store.lookup(row["request"]["history_key"], "recent", hi=budget, mode="indexed_exact")
        times.append((time.perf_counter()-started)*1000)
        assert stats["sqlite_lookups"] == 1 and stats["summary_rows"] == 0 and value == reference
    return {f"native_index_p{int(p*100)}_ms": bench.quantile(times, p) for p in (.5, .95, .99)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scales", type=int, nargs="+", default=[1, 2, 5, 10], choices=[1, 2, 5, 10])
    args = parser.parse_args()
    secret = bytes.fromhex(os.environ["M23_HMAC_KEY_HEX"])
    table = json.loads((RUNTIME/"calibration.json").read_text())
    original = Store(RUNTIME/"snapshots", table["snapshot_id"], secret)
    fixture = PRIVATE/"benchmark_workload.json"
    source = workload(fixture, table)
    for scale in args.scales:
        snapshot, build = build_copy(original, scale, secret)
        store = Store(snapshot.parent, snapshot.name, secret)
        with service(RUNTIME, ARM_IMAGE, snapshot=snapshot) as (s, provenance):
            s.gates(source)
            config = [(f"{profile}-{kind}-{rep}", dict(profile=profile, working_set=kind, scale=scale, workers=8, repeat=rep))
                      for rep in (1, 2, 3) for profile in ("fixed_50", "fixed_2048") for kind in ("fixed", "spanning")]

            def experiment(params):
                rows = replay(source, scale, params["working_set"])
                results = closed(s, rows, params["profile"], 8)
                budget = 50 if params["profile"] == "fixed_50" else 2048
                return results | lookups(store, original, rows, source, budget) | {
                    "synthetic_requests": sum(r["request"]["history_key"].startswith("synthetic-") for r in rows),
                    "requests_are_quality_samples": False,
                }

            ledger(OUT/f"storage_{scale}x.json", provenance | {"build": build,
                   "workload_sha256": sha(fixture), "workload_examples": len(source),
                   "lookup_scope": "sequential warm native SQLite, separate from Docker HTTP"}, config, experiment)


if __name__ == "__main__":
    main()
