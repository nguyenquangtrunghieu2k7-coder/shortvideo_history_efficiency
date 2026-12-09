"""HTTP server integration tests over ephemeral loopback port."""

from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from typing import Any

import pytest

from apps.policy_explorer.server import create_server, validate_loopback_host


@pytest.fixture(scope="module")
def live_url() -> str:
    srv = create_server(host="127.0.0.1", port=0)
    host, port = srv.server_address
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    yield f"http://{host}:{port}"
    srv.shutdown()
    srv.server_close()


def _get(url: str) -> tuple[int, str]:
    with urllib.request.urlopen(url, timeout=10) as resp:
        return resp.status, resp.read().decode("utf-8")


def _post(url: str, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        return err.code, json.loads(err.read().decode("utf-8"))


def test_index_and_four_views_present(live_url: str) -> None:
    status, html = _get(f"{live_url}/")
    assert status == 200
    assert "History Policy Explorer" in html
    for view_id in ("view-studio", "view-qr", "view-scalability", "view-evidence"):
        assert f'id="{view_id}"' in html


def test_read_endpoints(live_url: str) -> None:
    s_h, body_h = _get(f"{live_url}/api/health")
    assert s_h == 200
    assert json.loads(body_h)["status"] == "ok"

    for cohort in ("retrospective", "chronological"):
        s_b, body_b = _get(f"{live_url}/api/bootstrap?cohort={cohort}")
        assert s_b == 200
        b = json.loads(body_b)
        assert b["cohort"] == cohort
        assert len(b["presets"]) == 7
        assert b["initial_compile"]["compiled_plan"]["k_a"] == 0
        assert b["initial_compile"]["compiled_plan"]["k_b"] == 50

        s_q, body_q = _get(f"{live_url}/api/quality_resource?cohort={cohort}")
        assert s_q == 200
        assert len(json.loads(body_q)["fixed_k_sweep"]) == 14

    s_s, body_s = _get(f"{live_url}/api/scalability")
    assert s_s == 200
    assert len(json.loads(body_s)["native_matched"]["rows"]) == 10

    s_e, body_e = _get(f"{live_url}/api/evidence")
    assert s_e == 200
    assert len(json.loads(body_e)["allowlisted_artifacts"]) == 17


def test_compile_and_assign_endpoints(live_url: str) -> None:
    status, data = _post(
        f"{live_url}/api/compile",
        {
            "cohort": "retrospective",
            "document": {
                "revision": 12,
                "preferences": {
                    "quality_weight": 1.0,
                    "cost_weight": 0.0,
                    "cost_weights": [1, 1, 1],
                    "max_read_tokens": 2048,
                    "max_logical_bytes": None,
                    "max_linear_macs": None,
                    "grid": "original",
                },
                "average_tokens": 30,
            },
        },
    )
    assert status == 200
    assert data["compiled_plan"]["k_a"] == 0
    assert data["compiled_plan"]["k_b"] == 50
    assert data["archived_test_match"]["policy_id"] == "global_budget_30"

    # Assignment endpoint
    s_a, assign_data = _post(
        f"{live_url}/api/assign",
        {
            "cohort": "retrospective",
            "document": data["input_document"],
            "key": "demo-0001",
            "available_history_length": 40,
        },
    )
    assert s_a == 200
    assert assign_data["single"]["selected_k"] in (0, 50)
    assert assign_data["single"]["effective_tokens"] == min(assign_data["single"]["selected_k"], 40)
    assert assign_data["batch"]["count"] == 100


def test_invalid_compile_returns_422_and_unknown_path_returns_404(live_url: str) -> None:
    status, err = _post(
        f"{live_url}/api/compile",
        {
            "cohort": "retrospective",
            "document": {
                "revision": 1,
                "preferences": {
                    "quality_weight": 1.0,
                    "cost_weight": 0.0,
                    "cost_weights": [1, 1, 1],
                    "max_read_tokens": 2048,
                    "max_logical_bytes": None,
                    "max_linear_macs": 20000,
                    "grid": "original",
                },
                "average_tokens": None,
            },
        },
    )
    assert status == 422
    assert "feasible" in err["error"].lower()

    with pytest.raises(urllib.error.HTTPError) as exc_info:
        urllib.request.urlopen(f"{live_url}/static/../evidence.py", timeout=5)
    assert exc_info.value.code == 404



@pytest.mark.parametrize("bad_host", ["0.0.0.0", "::", "192.168.1.5", "10.0.0.1", "example.com", ""])
def test_non_loopback_host_rejected(bad_host: str) -> None:
    with pytest.raises(ValueError, match="loopback"):
        validate_loopback_host(bad_host)
    with pytest.raises(ValueError, match="loopback"):
        create_server(host=bad_host, port=0)


@pytest.mark.parametrize("good_host", ["127.0.0.1", "localhost", "::1"])
def test_loopback_hosts_accepted(good_host: str) -> None:
    norm, _ = validate_loopback_host(good_host)
    assert norm in ("127.0.0.1", "::1")


def test_static_sibling_prefix_and_encoded_traversal_blocked(tmp_path) -> None:
    # Create sibling directory whose string prefix matches static_dir ("static" vs "static_secret")
    static_dir = tmp_path / "static"
    sibling_dir = tmp_path / "static_secret"
    static_dir.mkdir()
    sibling_dir.mkdir()
    (static_dir / "index.html").write_text("<html>ok</html>", encoding="utf-8")
    (sibling_dir / "leak.txt").write_text("secret", encoding="utf-8")

    from apps.policy_explorer.evidence import EvidenceStore
    from apps.policy_explorer.server import PolicyExplorerServer

    srv = PolicyExplorerServer(("127.0.0.1", 0), store=EvidenceStore(), static_dir=static_dir)
    host, port = srv.server_address[:2]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        base = f"http://{host}:{port}"
        assert _get(f"{base}/")[0] == 200
        for bad_path in (
            "/static/../static_secret/leak.txt",
            "/static/%2e%2e/static_secret/leak.txt",
            "/static/..%5cstatic_secret%5cleak.txt",
        ):
            with pytest.raises(urllib.error.HTTPError) as exc:
                urllib.request.urlopen(f"{base}{bad_path}", timeout=5)
            assert exc.value.code == 404
    finally:
        srv.shutdown()
        srv.server_close()


def test_malformed_json_and_bad_shapes_return_controlled_errors(live_url: str) -> None:
    # Malformed JSON body -> 422 JSON error (never 500)
    req = urllib.request.Request(
        f"{live_url}/api/compile",
        data=b"{not valid json",
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with pytest.raises(urllib.error.HTTPError) as exc:
        urllib.request.urlopen(req, timeout=5)
    assert exc.value.code == 422
    assert "error" in json.loads(exc.value.read().decode("utf-8"))

    # Non-object JSON & wrong field types
    for payload in (
        {"cohort": 123, "document": {}},
        {"cohort": "retrospective", "document": "not-a-dict"},
        {"cohort": "retrospective", "document": {"revision": 1, "preferences": [], "average_tokens": None}},
    ):
        code, body = _post(f"{live_url}/api/compile", payload)
        assert code == 422
        assert "error" in body
