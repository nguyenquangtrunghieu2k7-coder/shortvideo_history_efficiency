import csv
import json
from tempfile import TemporaryDirectory
from pathlib import Path
import unittest

from scripts.scientific_serving import GLOBAL, bench, ledger, original_revision, summarize
from scripts.scientific_storage import clone_key, replay


class ScientificServingTests(unittest.TestCase):
    def test_original_cloud_revisions_are_unique(self):
        table = json.loads((GLOBAL/"calibration.json").read_text())
        profiles = bench.profiles(table, "cloud")
        originals = [(p, w, r) for w in (1,4,8) for r in (1,2,3) for p in profiles]
        self.assertEqual(sorted(original_revision(*row, profiles) for row in originals), list(range(5,68)))
        with (GLOBAL/"execution_integrity/trial_windows.csv").open() as file:
            archived = list(csv.DictReader(file))
        self.assertEqual(len(archived), 41)

    def test_trial_ledger_resumes_and_rejects_changed_provenance(self):
        with TemporaryDirectory() as tmp:
            file = Path(tmp)/"trials.json"
            config = [("key", {"workers": 8})]
            calls = []
            def trial(params):
                calls.append(params)
                return {"status": "PASS", "requests": 256, "rps": 110., "p95_ms": 40.}
            ledger(file, {"sha": "a"}, config, trial)
            ledger(file, {"sha": "a"}, config, trial)
            self.assertEqual(len(calls), 1)
            with self.assertRaisesRegex(ValueError, "different workload"):
                ledger(file, {"sha": "b"}, config, trial)

    def test_synthetic_spanning_keys_preserve_request_metadata(self):
        source = [{"request": {"history_key": str(i), "user_id": i}, "scores": [0.5]} for i in range(100)]
        expanded = replay(source, 10, "spanning")
        self.assertEqual(len({r["request"]["history_key"] for r in expanded}), 100)
        self.assertEqual(sum(r["request"]["history_key"].startswith("synthetic-") for r in expanded), 90)
        self.assertEqual(clone_key("5", 0), "5")
        self.assertTrue(all(a["scores"] == b["scores"] and a["request"]["user_id"] == b["request"]["user_id"]
                            for a,b in zip(source, expanded)))

    def test_errors_and_timeouts_count_separately(self):
        row = summarize([{"failure": "timeout"}, {"failure": "http_503"}], 2.)
        self.assertEqual((row["requests"], row["completed"], row["errors"], row["timeouts"]), (2, 0, 2, 1))
        self.assertIsNone(row["p95_ms"])


if __name__ == "__main__":
    unittest.main()
