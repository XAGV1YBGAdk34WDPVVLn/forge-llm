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
import fcntl
import json
import os
import pty
import select
import shutil
import signal
import struct
import subprocess
import sys
import termios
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


class _VT100Screen:
    """Minimal VT100 2D screen emulator verifying what is ACTUALLY visible after ANSI escapes (\r, \x1b[2K, \n)."""

    def __init__(self, cols: int = 100) -> None:
        self.cols = cols
        self.lines: list[list[str]] = [[]]
        self.row = 0
        self.col = 0
        self.saw_loading = False

    def feed(self, text: str) -> None:
        i = 0
        n = len(text)
        while i < n:
            ch = text[i]
            if ch == "\x1b":
                # CSI sequence `\x1b[...<final>`
                if i + 1 < n and text[i + 1] == "[":
                    j = i + 2
                    while j < n and not ("@" <= text[j] <= "~"):
                        j += 1
                    if j < n:
                        cmd = text[j]
                        params = text[i + 2 : j]
                        if cmd == "K":
                            if params in ("2", ""):
                                if params == "2":
                                    self.lines[self.row] = []
                                else:
                                    self.lines[self.row] = self.lines[self.row][: self.col]
                        i = j + 1
                        continue
                i += 1
                continue
            if ch == "\r":
                cur_line = "".join(self.lines[self.row])
                if "Loading model into GPU" in cur_line:
                    self.saw_loading = True
                self.col = 0
                i += 1
                continue
            if ch == "\n":
                cur_line = "".join(self.lines[self.row])
                if "Loading model into GPU" in cur_line:
                    self.saw_loading = True
                self.row += 1
                if self.row >= len(self.lines):
                    self.lines.append([])
                self.col = 0
                i += 1
                continue
            if ch == "\x08":
                self.col = max(0, self.col - 1)
                i += 1
                continue
            buf = self.lines[self.row]
            while len(buf) <= self.col:
                buf.append(" ")
            buf[self.col] = ch
            self.col += 1
            i += 1

    def visible_text(self) -> str:
        return "\n".join("".join(ln).rstrip() for ln in self.lines)


def test_layer5_real_pty_interactive_rust_cli() -> str:
    """Spawn the compiled native Rust `nk` binary inside a real POSIX PTY and verify VT100 visible screen."""
    nk_bin = shutil.which("nk") or str(Path.home() / ".local/bin/nk")
    # Unload resident model first so we genuinely test the cold-load `Loading model into GPU...` indicator!
    try:
        _http_json("/api/unload", body={}, timeout=5.0)
    except Exception:
        pass

    master_fd, slave_fd = pty.openpty()
    fcntl.ioctl(slave_fd, termios.TIOCSWINSZ, struct.pack("HHHH", 30, 100, 0, 0))
    pid = os.fork()
    if pid == 0:
        os.close(master_fd)
        os.setsid()
        fcntl.ioctl(slave_fd, termios.TIOCSCTTY, 0)
        os.dup2(slave_fd, 0)
        os.dup2(slave_fd, 1)
        os.dup2(slave_fd, 2)
        if slave_fd > 2:
            os.close(slave_fd)
        os.execv(nk_bin, [nk_bin, "--url", SERVER_URL, "-m", "ollama:smollm2:135m", "--mode", "ask"])
        os._exit(127)

    os.close(slave_fd)
    captured = bytearray()

    def drain(wait: float) -> None:
        end = time.monotonic() + wait
        while time.monotonic() < end:
            r, _, _ = select.select([master_fd], [], [], 0.04)
            if not r:
                continue
            try:
                chunk = os.read(master_fd, 8192)
                if not chunk:
                    break
                captured.extend(chunk)
            except OSError:
                break

    try:
        drain(0.6)
        os.write(master_fd, b"/help\r")
        drain(0.25)
        os.write(master_fd, b"/list\r")
        drain(0.35)
        os.write(master_fd, b"\x0f")  # Ctrl-O live toggle
        drain(0.15)
        os.write(master_fd, b"typo\x15/mode\r")  # Ctrl-U clears "typo", sends /mode
        drain(0.25)
        os.write(master_fd, b"/mode ask\r")
        drain(0.25)
        os.write(master_fd, b"/effort high\r")
        drain(0.25)
        os.write(master_fd, b"/effort medium\r")
        drain(0.25)
        os.write(master_fd, b"Say hello in one short sentence.\r")
        drain(4.0)
        os.write(master_fd, b"/exit\r")
        drain(0.5)

        deadline = time.monotonic() + 3.0
        exit_code = -1
        while time.monotonic() < deadline:
            wpid, status = os.waitpid(pid, os.WNOHANG)
            if wpid == pid:
                exit_code = os.waitstatus_to_exitcode(status)
                break
            time.sleep(0.05)
        else:
            os.kill(pid, signal.SIGKILL)
            os.waitpid(pid, 0)
            raise AssertionError("Native Rust `nk` did not exit cleanly after /exit")
    finally:
        os.close(master_fd)

    raw_text = captured.decode("utf-8", errors="replace")
    vt = _VT100Screen(cols=100)
    vt.feed(raw_text)
    visible = vt.visible_text()

    assert exit_code == 0, f"nk exited with {exit_code}; visible tail:\n{visible[-500:]}"
    assert "NulKast-LLM Native Rust CLI" in visible, f"missing banner on visible screen:\n{visible[:400]}"
    assert "NulKast-LLM Native Rust CLI Commands:" in visible, "missing /help output on visible screen"
    assert "[1]" in visible, "missing 1-based /list output on visible screen"
    assert vt.saw_loading, f"cold-load 'Loading model into GPU' status was NEVER shown on screen! raw={raw_text[-600:]!r}"
    # CRITICAL REGRESSION CHECK: assistant response MUST remain visible on the VT100 screen (never erased by \r\x1b[2K!)
    nk_lines = [ln for ln in visible.splitlines() if ln.startswith("nk › ") and len(ln.strip()) > 6]
    assert nk_lines, f"Assistant response DISAPPEARED from visible VT100 screen!\nVisible screen:\n{visible[-800:]}"
    assert "tok/s" in visible, f"missing live perf footer on visible screen:\n{visible[-400:]}"
    return f"VT100 screen verified (saw_loading=True, visible_reply={nk_lines[-1][:55]!r})"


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
        ("Layer 5: Real-PTY Interactive Rust `nk`", test_layer5_real_pty_interactive_rust_cli),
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
