import importlib
import json
import os
import stat
from pathlib import Path
import tempfile
import threading
import unittest
from src.integration.global_cloud_storage import make_storage_server, RemoteStore, link_delay_seconds

b = importlib.import_module("deploy.global.benchmark")


class FakeStore:
    manifest = {"id": "fixture"}

    def __init__(self):
        self.calls = []

    def lookup(self, key, op, hi, mode):
        self.calls.append((key, op, hi, mode))
        n = 75
        k = min(n, hi)
        result = {"n": n, "tokens": [[i, i+1] for i in range(n-k,n)]} if key == "key" else None
        return result, {"sqlite_lookups": 1, "summary_rows": 0,
                        "token_rows": k if result else 0,
                        "logical_payload_bytes": 16*k if result else 0}


class TransportTests(unittest.TestCase):
    def setUp(self):
        self.store = FakeStore()
        self.server = make_storage_server(self.store, "token")
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.remote = RemoteStore(self.store.manifest, "127.0.0.1", self.server.server_port, "token")

    def tearDown(self):
        self.remote.close()
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()

    def test_bounded_recent(self):
        for k in (0, 50, 2048):
            result, stats = self.remote.lookup("key", "recent", hi=k)
            self.assertEqual(len(result["tokens"]), min(75,k))
            self.assertEqual(stats["rpc_calls"],1)
            self.assertEqual(stats["summary_rows"],0)
            self.assertEqual(stats["sqlite_lookups"],1)
            self.assertGreater(stats["rpc_body_bytes"],0)
            self.assertEqual(stats["injected_delay_us"],0)
        self.assertEqual(self.store.calls,[("key","recent",k,"indexed_exact") for k in (0,50,2048)])

    def test_reject_summary_and_invalid_k(self):
        for op,k in (("summaries",50),("recent",-1),("recent",2049),("recent",True)):
            with self.assertRaises(ValueError):
                self.remote.lookup("key",op,hi=k)
        self.assertEqual(self.store.calls,[])

    def test_missing(self):
        result,stats=self.remote.lookup("missing","recent",hi=50)
        self.assertIsNone(result)
        self.assertEqual(stats["rpc_calls"],1)

    def test_auth_and_snapshot(self):
        for manifest,token in ((self.store.manifest,"wrong"),({"id":"wrong"},"token")):
            remote=RemoteStore(manifest,"127.0.0.1",self.server.server_port,token)
            try:
                with self.assertRaises(RuntimeError):
                    remote.lookup("key","recent",hi=50)
            finally:
                remote.close()

    def test_delay(self):
        self.assertAlmostEqual(link_delay_seconds(2,100,12500),.003)
        self.assertEqual(link_delay_seconds(0,None,1000),0)
        with self.assertRaises(ValueError):
            link_delay_seconds(0,0,0)


class BenchmarkTests(unittest.TestCase):
    def test_calibration_profiles(self):
        table=json.loads(Path("reports/global_release_v1/calibration.json").read_text())
        plans=b.profiles(table,"docker")
        self.assertEqual(len(plans),18)
        self.assertEqual(len(b.profiles(table,"cloud")),7)
        for k in (0,50,2048):
            _,plan=plans["fixed_"+str(k)]
            self.assertEqual((plan["k_a"],plan["k_b"]),(k,k))
        _,plan=plans["budget_30"]
        from src.integration.global_policy import select
        for i in range(1000):
            self.assertEqual(b.chosen_k(plan,str(i)),select(plan,str(i)))

    def test_parity_gate_rejects_wrong_score(self):
        plan={"k_a":50,"k_b":50,"prob_b":0,
              "preferences":{"max_read_tokens":50,"max_logical_bytes":800,"max_linear_macs":336096}}
        row={"request":{"history_key":"k"},"history_length":60,"scores":[.2]*8}
        out=dict(policy_revision=2,policy_reload_error=False,budget=50,action="recent_50",
                 history_length=60,read_tokens=50,model_tokens=50,linear_macs=336096,score=.2,
                 storage=dict(sqlite_lookups=1,summary_rows=0,token_rows=50,logical_payload_bytes=800))
        self.assertEqual(b.check(out,row,plan,2),0)
        out["score"]=.21
        with self.assertRaisesRegex(RuntimeError, "score_parity: absolute_delta="):
            b.check(out,row,plan,2)
        out["score"]=.2
        out["policy_revision"]=1
        out["storage"]["summary_rows"]=1
        with self.assertRaisesRegex(RuntimeError, r"policy_revision: actual=1, expected=2; storage\.summary_rows: actual=1, expected=0"):
            b.check(out,row,plan,2)

    def test_atomic_policy_replacement_preserves_readability(self):
        from src.integration.global_policy import publish, PolicyStore
        table=json.loads(Path("reports/global_release_v1/calibration.json").read_text())
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"business.json"
            old_umask=os.umask(0o077)
            try:
                doc=lambda rev,q: dict(revision=rev,preferences={"quality_weight":q},average_tokens=None)
                publish(path,table,doc(1,.9))
                self.assertEqual(stat.S_IMODE(path.stat().st_mode),0o600)
                path.chmod(0o644)
                store=PolicyStore(path,table)
                publish(path,table,doc(2,0.))
                self.assertEqual(stat.S_IMODE(path.stat().st_mode),0o644)
                plan,error=store.get()
                self.assertFalse(error)
                self.assertEqual((plan["revision"],plan["k_a"]),(2,0))
                b.replace_policy_bytes(path,b"{")
                self.assertEqual(stat.S_IMODE(path.stat().st_mode),0o644)
                plan,error=store.get()
                self.assertTrue(error)
                self.assertEqual(plan["revision"],2)
                b.replace_policy_bytes(path,json.dumps(doc(3,.9)).encode())
                self.assertEqual(stat.S_IMODE(path.stat().st_mode),0o644)
                plan,error=store.get()
                self.assertFalse(error)
                self.assertEqual(plan["revision"],3)
            finally:
                os.umask(old_umask)

    def test_quantile(self):
        self.assertAlmostEqual(b.quantile([1,2,3,4],.5),2.5)

if __name__=="__main__":
    unittest.main()
