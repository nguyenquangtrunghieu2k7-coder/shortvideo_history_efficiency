"""CLI entrypoint for the local History Policy Explorer."""

from __future__ import annotations

import argparse
from pathlib import Path

from .server import create_server


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m apps.policy_explorer",
        description="Launch the local History Policy Explorer (loopback only, read-only evidence).",
    )
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1 loopback)")
    parser.add_argument("--port", type=int, default=8785, help="Bind port (default: 8785)")
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=None,
        help="Optional Git repository root containing pinned evidence commits",
    )
    args = parser.parse_args(argv)

    try:
        server = create_server(host=args.host, port=args.port, repo_root=args.repo_root)
    except ValueError as exc:
        parser.error(str(exc))
    host, port = server.server_address[:2]
    url_host = f"[{host}]" if ":" in host else host
    print(f"History Policy Explorer running at http://{url_host}:{port} (Ctrl+C to stop)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down History Policy Explorer.", flush=True)
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
