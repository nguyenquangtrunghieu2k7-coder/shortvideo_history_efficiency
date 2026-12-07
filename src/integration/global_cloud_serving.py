"""Global Engine with only its online storage transport replaced for the lab."""
import argparse
import json
from pathlib import Path
from src.integration.global_serving import Engine
from src.integration.global_cloud_storage import RemoteStore
from src.integration import m3_product as product


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", required=True, type=Path)
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--table", required=True, type=Path)
    ap.add_argument("--policy-file", required=True, type=Path)
    ap.add_argument("--bind", default="127.0.0.1")
    ap.add_argument("--port", default=8778, type=int)
    ap.add_argument("--storage-host", required=True)
    ap.add_argument("--storage-port", default=8779, type=int)
    ap.add_argument("--rtt-ms", default=0, type=float)
    ap.add_argument("--mbps", type=float)
    a = ap.parse_args()
    table = json.loads(a.table.read_text())
    engine = Engine(a.checkpoint, a.root, table, a.policy_file)
    _, token = product.credentials()
    # Engine startup validates the local signed snapshot; online access is remote.
    engine.store = RemoteStore(engine.store.manifest, a.storage_host, a.storage_port,
                               token, a.rtt_ms, a.mbps)
    with product.make_server(engine, token, a.port, host=a.bind) as server:
        print("READY", a.bind, server.server_port, engine.bundle["snapshot_id"], flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
