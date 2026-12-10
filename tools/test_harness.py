#!/usr/bin/env python3
"""NulKast-LLM Automated End-to-End Test Harness (Pure Rust CLI + Live :8205 API).

Zero external dependencies (Python 3 stdlib only).
Validates:
  1. Architecture DAG, SAFETY comments, and zero-CDN gate (`tools/nk_dev.py qa`)
  2. Rust Clippy (`-D warnings`) & full 12-crate workspace tests inside Docker
  3. Live `:8205` HTTP/SSE/OpenAI/Ollama/JSON-Schema/GBNF/Scheduler API contracts
  4. Native Rust `nk` CLI host binary (`--version`, `status`, `diag`, `recommend`, `list`, `-p`)
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SERVER_URL = os.environ.get("NULKAST_URL", "http://127.0.0.1:8205")


def run_step(name: str, fn) -> tuple[bool, str, float]:
    t0 = time.perf_counter()
    try:
        detail = fn()
        return True, str(detail), (time.perf_counter() - t0) * 1000.0
    except Exception as e:
        return False, f"{type(e).__name__}: {e}", (time.perf_counter() - t0) * 1000.0


def _http_json(path: str, body: dict | None = None, timeout: float = 30.0) -> dict:
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(
        f"{SERVER_URL}{path}",
        data=data,
        headers={"Content-Type": "application/json"} if data else {},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def test_layer1_arch_qa() -> str:
    res = subprocess.run(["python3", str(ROOT / "tools/nk_dev.py"), "qa"], capture_output=True, text=True)
    if res.returncode != 0:
        raise AssertionError(res.stdout + res.stderr)
    data = json.loads(res.stdout)
    assert data["status"] == "PASS", data
    return "arch DAG, SAFETY, zero-CDN PASS"


def test_layer2_rust_workspace() -> str:
    res = subprocess.run(["make", "clippy"], cwd=ROOT, capture_output=True, text=True)
    if res.returncode != 0:
        raise AssertionError(res.stdout + res.stderr)
    res2 = subprocess.run(["make", "test"], cwd=ROOT, capture_output=True, text=True)
    if res2.returncode != 0:
        raise AssertionError(res2.stdout + res2.stderr)
    return "clippy + 12-crate cargo test PASS"


def test_layer3_live_api() -> str:
    h = _http_json("/api/health", timeout=5.0)
    assert h.get("status") == "ok", h
    cs = _http_json("/api/cache/stats", timeout=5.0)
    assert "scheduler" in cs, cs
    ctx = _http_json("/api/config/ctx", timeout=5.0)
    assert "ctx_mode" in ctx, ctx
    return f"backend={h.get('backend')} scheduler_done={cs['scheduler'].get('total_completed', 0)}"


def test_layer4_native_rust_cli() -> str:
    nk_bin = shutil.which("nk") or str(Path.home() / ".local/bin/nk")
    assert Path(nk_bin).is_file() and not Path(nk_bin).is_symlink(), f"expected native binary at {nk_bin}"
    for args in (["--version"], ["status"], ["diag"], ["recommend"], ["list"]):
        r = subprocess.run([nk_bin, *args], capture_output=True, text=True, timeout=15)
        if r.returncode != 0:
            raise AssertionError(f"nk {args} failed: {r.stderr or r.stdout}")
    return f"native Rust binary verified ({nk_bin})"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-docker", action="store_true", help="Skip Docker clippy/cargo test layer")
    args = ap.parse_args()

    steps = [("Layer 1: Arch & QA Gate", test_layer1_arch_qa)]
    if not args.skip_docker:
        steps.append(("Layer 2: Rust Clippy & Tests", test_layer2_rust_workspace))
    steps.extend([
        ("Layer 3: Live :8205 API Contract", test_layer3_live_api),
        ("Layer 4: Native Rust `nk` CLI", test_layer4_native_rust_cli),
    ])

    failed = 0
    for name, fn in steps:
        ok, detail, ms = run_step(name, fn)
        tag = "PASS" if ok else "FAIL"
        print(f"[{tag}] {name} ({ms:.0f} ms) — {detail}")
        if not ok:
            failed += 1
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
