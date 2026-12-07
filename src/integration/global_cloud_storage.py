"""Authenticated, bounded-recent RPC for the Global sensitivity lab only."""
import argparse
import hmac
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import os
from pathlib import Path
import socket
import threading
import time


def make_storage_server(store, token, host="127.0.0.1", port=0):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def setup(self):
            super().setup()
            self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

        def log_message(self, *args):
            pass

        def reply(self, status, data):
            body = json.dumps(data, separators=(",", ":"), allow_nan=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            if status >= 400:
                self.close_connection = True
                self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body)

        def authorized(self):
            return hmac.compare_digest(self.headers.get("Authorization", ""), "Bearer " + token)

        def do_GET(self):
            if not self.authorized():
                return self.reply(401, {"error": "unauthorized"})
            if self.path != "/ready":
                return self.reply(404, {"error": "not_found"})
            return self.reply(200, {"snapshot_id": store.manifest["id"], "status": "ready"})

        def do_POST(self):
            if not self.authorized():
                return self.reply(401, {"error": "unauthorized"})
            if self.path != "/recent":
                return self.reply(404, {"error": "not_found"})
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= 4096:
                    raise ValueError("Bad length")
                req = json.loads(self.rfile.read(size))
                if not isinstance(req, dict) or set(req) != {"key", "k"}:
                    raise ValueError("Bad fields")
                key, k = req["key"], req["k"]
                if not isinstance(key, str) or not 0 < len(key) <= 128 or type(k) is not int or not 0 <= k <= 2048:
                    raise ValueError("Bad key or budget")
            except (ValueError, TypeError, KeyError):
                return self.reply(400, {"error": "invalid_request"})
            try:
                result, stats = store.lookup(key, "recent", hi=k, mode="indexed_exact")
            except Exception:
                return self.reply(503, {"error": "storage_unavailable"})
            return self.reply(200, {"snapshot": store.manifest["id"], "result": result, "stats": stats})

    class Server(ThreadingHTTPServer):
        daemon_threads = True
        block_on_close = False
        request_queue_size = 128

    return Server((host, port), Handler)


def link_delay_seconds(rtt_ms, mbps, body_bytes):
    if not math.isfinite(rtt_ms) or rtt_ms < 0 or (mbps is not None and (not math.isfinite(mbps) or mbps <= 0)) or body_bytes < 0:
        raise ValueError("Invalid link parameters")
    return rtt_ms / 1000 + (0 if mbps is None else body_bytes * 8 / (mbps * 1e6))


class RemoteStore:
    """One RPC per lookup; no meta/summary RPC, retry, full-read or fallback."""
    def __init__(self, manifest, host, port, token, rtt_ms=0, mbps=None):
        link_delay_seconds(rtt_ms, mbps, 0)
        self.manifest = manifest
        self.host, self.port, self.token = host, port, token
        self.rtt_ms, self.mbps = rtt_ms, mbps
        self.local = threading.local()

    def connection(self):
        c = getattr(self.local, "conn", None)
        if c is None:
            c = http.client.HTTPConnection(self.host, self.port, timeout=90)
            c.connect()
            c.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            self.local.conn = c
        return c

    def close(self):
        c = getattr(self.local, "conn", None)
        if c is not None:
            c.close()
            self.local.conn = None

    def lookup(self, key, op, lo=0, hi=0, mode="indexed_exact", ranges=None):
        if op != "recent" or mode != "indexed_exact" or lo != 0 or ranges is not None:
            raise ValueError("Only bounded recent indexed-exact RPC is supported")
        if type(hi) is not int or not 0 <= hi <= 2048:
            raise ValueError("Invalid recent budget")
        payload = json.dumps({"key": key, "k": hi}, separators=(",", ":")).encode()
        start = time.perf_counter()
        try:
            c = self.connection()
            c.request("POST", "/recent", payload, {"Authorization": "Bearer " + self.token, "Content-Type": "application/json"})
            res = c.getresponse()
            body = res.read()
            if res.status != 200:
                raise RuntimeError("Storage HTTP " + str(res.status))
            out = json.loads(body)
            if out["snapshot"] != self.manifest["id"]:
                raise RuntimeError("Storage snapshot mismatch")
            size = len(payload) + len(body)
            delay = link_delay_seconds(self.rtt_ms, self.mbps, size)
            if delay:
                time.sleep(delay)
            stats = dict(out["stats"], rpc_calls=1, rpc_body_bytes=size,
                         injected_delay_us=round(delay * 1e6),
                         rpc_elapsed_us=round((time.perf_counter() - start) * 1e6))
            return out["result"], stats
        except Exception:
            self.close()
            raise


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--snapshot", required=True)
    ap.add_argument("--bind", default="127.0.0.1")
    ap.add_argument("--port", default=8779, type=int)
    a = ap.parse_args()
    from src.integration.m3_store import Store
    secret = bytes.fromhex(os.environ["M23_HMAC_KEY_HEX"])
    token = os.environ["M23_API_TOKEN"]
    if len(secret) < 32 or len(token) < 32:
        raise ValueError("Missing credentials")
    store = Store(a.root, a.snapshot, secret)
    with make_storage_server(store, token, a.bind, a.port) as server:
        print("READY", a.bind, server.server_port, a.snapshot, flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
