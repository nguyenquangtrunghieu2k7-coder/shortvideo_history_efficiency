"""Loopback-only HTTP server for the History Policy Explorer.

Uses Python standard-library http.server; requires no external web framework or CDN.
"""

from __future__ import annotations

import ipaddress
import json
import mimetypes
import socket
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

from .compiler_adapter import (
    compile_policy_view,
    demo_batch_assignment,
    select_single_key,
)
from .evidence import EvidenceError, EvidenceStore

STATIC_DIR = Path(__file__).resolve().parent / "static"
MAX_BODY_BYTES = 256 * 1024


def validate_loopback_host(host: str) -> tuple[str, int]:
    """Enforce loopback-only binding and return (normalized_host, address_family)."""
    if not isinstance(host, str) or not host.strip():
        raise ValueError("Host must be a non-empty loopback address (e.g., 127.0.0.1, localhost, ::1).")
    h = host.strip()
    if h.lower() == "localhost":
        return ("127.0.0.1", socket.AF_INET)
    try:
        ip = ipaddress.ip_address(h)
    except ValueError as exc:
        raise ValueError(
            f"Non-loopback or invalid bind host {host!r} rejected: "
            "History Policy Explorer is restricted to loopback addresses only (127.0.0.1, localhost, ::1)."
        ) from exc
    if not ip.is_loopback:
        raise ValueError(
            f"Non-loopback bind host {host!r} rejected: "
            "History Policy Explorer is restricted to loopback addresses only (127.0.0.1, localhost, ::1)."
        )
    return (str(ip), socket.AF_INET6 if ip.version == 6 else socket.AF_INET)


def _json_bytes(payload: dict[str, Any]) -> bytes:
    return json.dumps(payload, allow_nan=False).encode("utf-8")


class PolicyExplorerServer(ThreadingHTTPServer):
    """ThreadingHTTPServer carrying a shared read-only EvidenceStore (loopback only)."""

    daemon_threads = True
    allow_reuse_address = True

    def __init__(
        self,
        server_address: tuple[str, int],
        store: EvidenceStore,
        static_dir: Path = STATIC_DIR,
    ) -> None:
        host, family = validate_loopback_host(server_address[0])
        self.address_family = family
        self.store = store
        self.static_dir = Path(static_dir)
        super().__init__((host, server_address[1]), PolicyExplorerHandler)


class PolicyExplorerHandler(BaseHTTPRequestHandler):
    """Read-only API and static file handler."""

    server: PolicyExplorerServer

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A003
        return  # Keep terminal output quiet during interactive/test runs

    def _send_bytes(self, status: int, content_type: str, body: bytes) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        self._send_bytes(status, "application/json; charset=utf-8", _json_bytes(payload))

    def _read_json_body(self) -> dict[str, Any]:
        raw_len = self.headers.get("Content-Length", "0")
        try:
            length = int(raw_len)
        except ValueError as exc:
            raise ValueError("Invalid Content-Length header.") from exc
        if length <= 0 or length > MAX_BODY_BYTES:
            raise ValueError(f"Request body length must be between 1 and {MAX_BODY_BYTES} bytes.")
        raw = self.rfile.read(length)
        try:
            data = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"Invalid JSON payload: {exc}") from exc
        if not isinstance(data, dict):
            raise ValueError("JSON request body must be an object.")
        return data

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        path = parsed.path
        qs = parse_qs(parsed.query)

        try:
            if path == "/api/health":
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "status": "ok",
                        "app": "History Policy Explorer",
                        "canonical_revision": self.server.store.manifest["canonical_revision"],
                        "chronological_revision": self.server.store.manifest["chronological_revision"],
                    },
                )
                return

            if path == "/api/bootstrap":
                cohort = (qs.get("cohort") or ["retrospective"])[0]
                presets = self.server.store.get_presets(cohort)
                default_preset = presets[0]
                initial_compile = compile_policy_view(self.server.store, cohort, default_preset["document"])
                initial_demo = demo_batch_assignment(initial_compile["compiled_plan"], prefix="demo", count=100)
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "cohort": cohort,
                        "presets": presets,
                        "default_preset_id": default_preset["id"],
                        "initial_compile": initial_compile,
                        "initial_demo_batch": initial_demo,
                    },
                )
                return

            if path == "/api/quality_resource":
                cohort = (qs.get("cohort") or ["retrospective"])[0]
                self._send_json(HTTPStatus.OK, self.server.store.get_quality_resource_payload(cohort))
                return

            if path == "/api/scalability":
                self._send_json(HTTPStatus.OK, self.server.store.get_scalability_payload())
                return

            if path == "/api/evidence":
                self._send_json(HTTPStatus.OK, self.server.store.get_evidence_methodology_payload())
                return

            # Static asset routing (strict path-aware containment inside static_dir)
            if path == "/":
                rel = "index.html"
            elif path.startswith("/static/"):
                rel = unquote(path[len("/static/"):])
            else:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Endpoint not found."})
                return

            if not rel or rel.startswith("/") or "\\" in rel:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Static asset not found."})
                return

            static_root = self.server.static_dir.resolve()
            target = (static_root / rel).resolve()
            if not target.is_relative_to(static_root) or not target.is_file():
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Static asset not found."})
                return

            ctype, _ = mimetypes.guess_type(str(target))
            if not ctype:
                ctype = "application/octet-stream"
            if ctype.startswith("text/") or ctype in {"application/javascript", "application/json"}:
                ctype = f"{ctype}; charset=utf-8"
            self._send_bytes(HTTPStatus.OK, ctype, target.read_bytes())
        except ValueError as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
        except EvidenceError as exc:
            self._send_json(HTTPStatus.SERVICE_UNAVAILABLE, {"error": str(exc)})

    def do_POST(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        path = parsed.path

        try:
            body = self._read_json_body()
            if path == "/api/compile":
                cohort = body.get("cohort", "retrospective")
                if not isinstance(cohort, str):
                    raise ValueError("cohort must be a string ('retrospective' or 'chronological').")
                doc = body.get("document")
                if not isinstance(doc, dict):
                    raise ValueError("Missing 'document' object in compile request.")
                result = compile_policy_view(self.server.store, cohort, doc)
                batch = demo_batch_assignment(result["compiled_plan"], prefix="demo", count=100)
                result["demo_batch"] = batch
                self._send_json(HTTPStatus.OK, result)
                return

            if path == "/api/assign":
                cohort = body.get("cohort", "retrospective")
                if not isinstance(cohort, str):
                    raise ValueError("cohort must be a string ('retrospective' or 'chronological').")
                doc = body.get("document")
                key = body.get("key", "demo-0001")
                avail = body.get("available_history_length")
                batch_prefix = body.get("batch_prefix", "demo")
                batch_count = body.get("batch_count", 100)
                if not isinstance(doc, dict):
                    raise ValueError("Missing 'document' object in assignment request.")
                if type(batch_count) is not int:
                    raise ValueError("batch_count must be an integer between 1 and 1000.")
                compiled = compile_policy_view(self.server.store, cohort, doc)
                single = select_single_key(compiled["compiled_plan"], key, avail)
                batch = demo_batch_assignment(
                    compiled["compiled_plan"],
                    prefix=batch_prefix,
                    count=batch_count,
                )
                self._send_json(HTTPStatus.OK, {"single": single, "batch": batch})
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Endpoint not found."})
        except (ValueError, TypeError) as exc:
            self._send_json(HTTPStatus.UNPROCESSABLE_ENTITY, {"error": str(exc)})
        except EvidenceError as exc:
            self._send_json(HTTPStatus.SERVICE_UNAVAILABLE, {"error": str(exc)})


def create_server(
    host: str = "127.0.0.1",
    port: int = 8785,
    repo_root: Path | str | None = None,
) -> PolicyExplorerServer:
    store = EvidenceStore(repo_root=repo_root)
    return PolicyExplorerServer((host, port), store=store)
