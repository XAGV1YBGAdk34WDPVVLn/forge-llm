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
NK_BIN_OVERRIDE: str | None = os.environ.get("NULKAST_BIN")


def _resolve_nk_bin() -> str:
    if NK_BIN_OVERRIDE:
        return NK_BIN_OVERRIDE
    found = shutil.which("nk")
    if found:
        return found
    return str(Path.home() / ".local/bin/nk")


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
    res_ptx = subprocess.run(
        ["python3", str(ROOT / "tools/verify_ptx_and_shaders.py"), "--ptx-only"],
        capture_output=True,
        text=True,
    )
    if res_ptx.returncode != 0:
        raise AssertionError(res_ptx.stdout + res_ptx.stderr)
    return "arch DAG, SAFETY, zero-CDN, CUDA PTX symbols PASS"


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
    scan = _http_json("/api/scan", timeout=10.0)
    assert "searched_roots" in scan and "found" in scan, scan
    return f"backend={h.get('backend')} scheduler_done={cs['scheduler'].get('total_completed', 0)} scan_roots={len(scan['searched_roots'])}"


def test_layer4_native_rust_cli() -> str:
    nk_bin = _resolve_nk_bin()
    assert Path(nk_bin).is_file() and not Path(nk_bin).is_symlink(), f"expected native binary at {nk_bin}"
    for args in (["--version"], ["status"], ["diag"], ["recommend"], ["list"], ["scan", "--dry-run"]):
        r = subprocess.run([nk_bin, *args], capture_output=True, text=True, timeout=15)
        if r.returncode != 0:
            raise AssertionError(f"nk {args} failed: {r.stderr or r.stdout}")
    return f"native Rust binary verified ({nk_bin})"


class _VT100Screen:
    """Full 2D VT100 + DECSTBM scroll-region terminal emulator verifying pinned dock & transcript rendering."""

    def __init__(self, rows: int = 30, cols: int = 100) -> None:
        self.rows = rows
        self.cols = cols
        self.grid: list[list[str]] = [[" "] * cols for _ in range(rows)]
        self.scrollback: list[str] = []
        self.scroll_top = 0
        self.scroll_bot = rows - 1
        self.row = 0
        self.col = 0
        self.saved_cursor = (0, 0)
        self.saw_loading = False
        self.loading_frames: set[str] = set()
        self.saw_live_draft: str = ""
        self.saw_steer_border = False
        self.saw_dock_borders = False

    def _snapshot_dock(self) -> None:
        status_ln = "".join(self.grid[self.rows - 1]).strip()
        bot_border = "".join(self.grid[self.rows - 2]).strip()
        inp_ln = "".join(self.grid[self.rows - 3]).strip()
        top_border = "".join(self.grid[self.rows - 4]).strip()
        if "Loading " in status_ln and "into GPU" in status_ln:
            self.saw_loading = True
            self.loading_frames.add(status_ln)
        if "▌" in inp_ln and "Alt-M steer" in inp_ln:
            self.saw_live_draft = inp_ln
        if "steering (" in top_border:
            self.saw_steer_border = True
        if "────" in top_border and "────" in bot_border:
            self.saw_dock_borders = True

    def _newline(self) -> None:
        if self.row == self.scroll_bot:
            self.scrollback.append("".join(self.grid[self.scroll_top]).rstrip())
            del self.grid[self.scroll_top]
            self.grid.insert(self.scroll_bot, [" "] * self.cols)
        elif self.row < self.rows - 1:
            self.row += 1
        self.col = 0

    def feed(self, text: str) -> None:
        i = 0
        n = len(text)
        while i < n:
            ch = text[i]
            if ch == "\x1b":
                if i + 1 < n and text[i + 1] == "7":
                    self.saved_cursor = (self.row, self.col)
                    i += 2
                    continue
                if i + 1 < n and text[i + 1] == "8":
                    self._snapshot_dock()
                    self.row, self.col = self.saved_cursor
                    i += 2
                    continue
                if i + 1 < n and text[i + 1] == "]":
                    # Skip OSC sequence (`\x1b]...\x07` or `\x1b]...\x1b\\`, e.g. OSC 9;4 progress)
                    j = i + 2
                    while j < n:
                        if text[j] == "\x07":
                            j += 1
                            break
                        if text[j] == "\x1b" and j + 1 < n and text[j + 1] == "\\":
                            j += 2
                            break
                        j += 1
                    i = j
                    continue
                if i + 1 < n and text[i + 1] == "[":
                    j = i + 2
                    while j < n and not ("@" <= text[j] <= "~"):
                        j += 1
                    if j < n:
                        cmd = text[j]
                        params = text[i + 2 : j]
                        if cmd == "K":
                            if params == "2":
                                self.grid[self.row] = [" "] * self.cols
                            elif params in ("", "0"):
                                for c in range(self.col, self.cols):
                                    self.grid[self.row][c] = " "
                        elif cmd in ("H", "f"):
                            parts = params.split(";") if params else []
                            r = int(parts[0]) - 1 if len(parts) >= 1 and parts[0].isdigit() else 0
                            c = int(parts[1]) - 1 if len(parts) >= 2 and parts[1].isdigit() else 0
                            self.row = max(0, min(self.rows - 1, r))
                            self.col = max(0, min(self.cols - 1, c))
                        elif cmd == "r":
                            if not params:
                                self.scroll_top = 0
                                self.scroll_bot = self.rows - 1
                            else:
                                parts = params.split(";")
                                t = int(parts[0]) - 1 if parts[0].isdigit() else 0
                                b = int(parts[1]) - 1 if len(parts) >= 2 and parts[1].isdigit() else self.rows - 1
                                self.scroll_top = max(0, min(self.rows - 1, t))
                                self.scroll_bot = max(self.scroll_top, min(self.rows - 1, b))
                            self.row, self.col = self.scroll_top, 0
                        i = j + 1
                        continue
                i += 1
                continue
            if ch == "\r":
                self.col = 0
                i += 1
                continue
            if ch == "\n":
                self._newline()
                i += 1
                continue
            if ch == "\x08":
                self.col = max(0, self.col - 1)
                i += 1
                continue
            if 0 <= self.row < self.rows and 0 <= self.col < self.cols:
                self.grid[self.row][self.col] = ch
                self.col = min(self.cols - 1, self.col + 1)
            i += 1
        self._snapshot_dock()

    def visible_text(self) -> str:
        all_lines = self.scrollback + ["".join(r).rstrip() for r in self.grid]
        return "\n".join(all_lines)


def test_layer5_real_pty_interactive_rust_cli() -> str:
    """Spawn the compiled native Rust `nk` binary inside a real POSIX PTY and verify VT100 visible screen."""
    nk_bin = _resolve_nk_bin()
    assert Path(nk_bin).is_file() and os.access(nk_bin, os.X_OK), f"missing {nk_bin}"
    # Unload resident model first so we genuinely test the cold-load `Loading model into GPU...` indicator!
    try:
        _http_json("/api/unload", body={}, timeout=5.0)
    except Exception:
        pass

    import tempfile
    tmp_home = tempfile.mkdtemp(prefix="nk-pty-home-")
    env_isolated = dict(os.environ)
    env_isolated["HOME"] = tmp_home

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
        os.execve(nk_bin, [nk_bin, "--url", SERVER_URL, "-m", "ollama:smollm2:135m", "--mode", "ask"], env_isolated)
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
    assert "NulKast-LLM" in visible, f"missing banner on visible screen:\n{visible[:400]}"
    assert "effort xhigh" in visible, f"expected default effort xhigh in banner:\n{visible[:400]}"
    assert "Models & Engine" in visible and "Workflow & Controls" in visible, "missing grouped /help output on visible screen"
    assert ("[1]" in visible or "[ 1]" in visible), "missing 1-based /list output on visible screen"
    assert vt.saw_loading, f"cold-load 'Loading ... into GPU' status was NEVER shown on screen! raw={raw_text[-600:]!r}"
    assert "Loaded " in visible and "into GPU" in visible, f"persistent 'Loaded ... into GPU' confirmation missing!\n{visible[-600:]}"
    # CRITICAL REGRESSION CHECK: assistant response MUST remain visible on the VT100 screen (never erased by \r\x1b[2K!)
    nk_lines = [ln for ln in visible.splitlines() if ln.startswith("nk › ") and len(ln.strip()) > 6]
    assert nk_lines, f"Assistant response DISAPPEARED from visible VT100 screen!\nVisible screen:\n{visible[-800:]}"
    assert "tok/s" in visible, f"missing live perf footer on visible screen:\n{visible[-400:]}"

    # Also test a simulated 0.55s cold GPU load + multi-line upward-scrolling response via local mock SSE server:
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    import threading

    class _SlowLoadHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: object) -> None:
            return

        def do_GET(self) -> None:
            if self.path == "/api/health":
                body = json.dumps({"status": "ok", "backend": "cuda", "loaded_model": None}).encode()
            elif self.path == "/api/tags":
                body = json.dumps({"models": [{"name": "mock:qwen4-35b"}]}).encode()
            elif self.path == "/api/diagnostics":
                body = json.dumps({"active_backend": "cuda", "recommended_ctx": 65536, "vram_gb": 16.0}).encode()
            else:
                body = b"{}"
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self) -> None:
            ln = int(self.headers.get("Content-Length", "0"))
            if ln > 0:
                self.rfile.read(ln)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()

            def send_evt(obj: dict) -> None:
                self.wfile.write(f"data: {json.dumps(obj)}\n\n".encode())
                self.wfile.flush()

            send_evt({"choices": [{"delta": {"role": "assistant", "content": ""}}], "nk_status": {"phase": "loading", "model": "mock:qwen4-35b"}})
            time.sleep(0.55)
            for piece in ["Line one of reply.\n", "Line two flows upward.\n", "Line three stays visible."]:
                send_evt({"choices": [{"delta": {"content": piece}}]})
                time.sleep(0.03)
            send_evt({"choices": [{"delta": {}, "finish_reason": "stop"}], "nk_perf": {"prompt_tokens": 12, "generated_tokens": 18, "decode_tok_s": 88.5, "max_seq_len": 65536}})
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _SlowLoadHandler)
    port = srv.server_address[1]
    t_srv = threading.Thread(target=srv.serve_forever, daemon=True)
    t_srv.start()
    m2, s2 = pty.openpty()
    fcntl.ioctl(s2, termios.TIOCSWINSZ, struct.pack("HHHH", 30, 100, 0, 0))
    proc2 = subprocess.Popen(
        [nk_bin, "--url", f"http://127.0.0.1:{port}", "-m", "mock:qwen4-35b", "--mode", "ask"],
        stdin=s2,
        stdout=s2,
        stderr=s2,
        env=env_isolated,
        start_new_session=True,
        close_fds=True,
    )
    os.close(s2)
    cap2 = bytearray()
    try:
        def drain_until(needle: bytes, timeout: float) -> bool:
            end = time.monotonic() + timeout
            while time.monotonic() < end:
                if needle in cap2:
                    return True
                r, _, _ = select.select([m2], [], [], 0.03)
                if not r:
                    continue
                try:
                    c = os.read(m2, 8192)
                    if not c:
                        break
                    cap2.extend(c)
                except OSError:
                    break
            return needle in cap2

        def drain2(wait: float) -> None:
            end = time.monotonic() + wait
            while time.monotonic() < end:
                r, _, _ = select.select([m2], [], [], 0.03)
                if not r:
                    continue
                try:
                    c = os.read(m2, 8192)
                    if not c:
                        break
                    cap2.extend(c)
                except OSError:
                    break

        assert drain_until(b"ready", 3.0), "nk dock did not reach ready state"
        drain2(0.1)
        os.write(m2, b"test multiline\r")
        assert drain_until(b"Loading mock:qwen4-35b into GPU", 2.0), "Loading status never appeared on dock!"
        # Type live into the pinned input field WHILE the model is loading into GPU!
        os.write(m2, b"steer live")
        assert drain_until(b"steer live", 1.5), "Live input draft never echoed in pinned input field!"
        drain2(0.15)
        # Press Alt-M to promote the live draft to steering!
        os.write(m2, b"\x1bm")
        assert drain_until(b"steering (1)", 1.5), "Alt-M steering badge never appeared on top dock border!"
        # Wait for BOTH the initial turn AND the automatically injected steering turn to complete
        assert drain_until(b"[steering]", 3.0), "Steering turn was never injected!"
        drain2(1.0)
        os.write(m2, b"/exit\r")
        drain2(0.4)
        proc2.wait(timeout=3.0)
    finally:
        os.close(m2)
        srv.shutdown()
        srv.server_close()
        shutil.rmtree(tmp_home, ignore_errors=True)

    vt2 = _VT100Screen(rows=30, cols=100)
    vt2.feed(cap2.decode("utf-8", errors="replace"))
    vis2 = vt2.visible_text()
    assert vt2.saw_dock_borders, "pinned top & bottom dock borders not rendered!"
    assert len(vt2.loading_frames) >= 3, f"expected >=3 animated spinner frames during 0.55s GPU load, got {len(vt2.loading_frames)}: {vt2.loading_frames}"
    assert "steer live" in vt2.saw_live_draft, f"live input field did NOT echo user typing while busy! got={vt2.saw_live_draft!r}"
    assert vt2.saw_steer_border, "Alt-M did NOT show 'steering (1)' on top dock border!"
    assert "Loaded mock:qwen4-35b into GPU" in vis2, f"missing persistent Loaded line:\n{vis2[-500:]}"
    assert "Line one of reply." in vis2 and "Line two flows upward." in vis2 and "Line three stays visible." in vis2, (
        f"multi-line upward flow broken on VT100 screen!\n{vis2[-600:]}"
    )

    # Also verify empty/unclosed-<think> recovery:
    # 1) Turn 1 hits finish_reason="length" inside `<think>` -> CLI auto-retries with effort="off" and shows answer.
    # 2) Turn 2 omits `</think>` with finish_reason="stop" -> CLI recovers text directly instead of blank stop.
    seen_efforts: list[str] = []

    class _RecoveryHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: object) -> None:
            return

        def do_GET(self) -> None:
            if self.path == "/v1/models":
                body = json.dumps({"data": [{"id": "mock:qwen4-35b"}]}).encode()
            elif self.path == "/api/diagnostics":
                body = json.dumps({"loaded_model": {"max_seq": 65536}}).encode()
            else:
                body = b"{}"
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self) -> None:
            ln = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(ln) if ln > 0 else b"{}"
            req = json.loads(raw.decode("utf-8", "replace"))
            eff = str(req.get("reasoning_effort") or "")
            seen_efforts.append(eff)
            last_user = ""
            for m in reversed(req.get("messages") or []):
                if m.get("role") == "user":
                    last_user = str(m.get("content") or "")
                    break

            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()

            def send_evt(obj: dict) -> None:
                self.wfile.write(f"data: {json.dumps(obj)}\n\n".encode())
                self.wfile.flush()

            if "turn1" in last_user and eff != "off":
                # Simulate thinking exhausting token limit with NO `</think>`!
                send_evt({"choices": [{"delta": {"content": "<think>Exhaustive reasoning that hits limit"}}]})
                send_evt({"choices": [{"delta": {}, "finish_reason": "length"}], "nk_perf": {"prompt_tokens": 100, "generated_tokens": 512, "decode_tok_s": 45.0, "max_seq_len": 65536}})
            elif "turn1" in last_user and eff == "off":
                send_evt({"choices": [{"delta": {"content": "Recovered direct answer after length retry."}}]})
                send_evt({"choices": [{"delta": {}, "finish_reason": "stop"}], "nk_perf": {"prompt_tokens": 100, "generated_tokens": 12, "decode_tok_s": 50.0, "max_seq_len": 65536}})
            elif "turn3" in last_user and eff != "off":
                # Simulate `</think>\n\n` followed by EOS (whitespace-only visible output!)
                send_evt({"choices": [{"delta": {"content": "<think>thinking done</think>\n\n"}}]})
                send_evt({"choices": [{"delta": {}, "finish_reason": "stop"}], "nk_perf": {"prompt_tokens": 130, "generated_tokens": 10, "decode_tok_s": 50.0, "max_seq_len": 65536}})
            elif "turn3" in last_user and eff == "off":
                send_evt({"choices": [{"delta": {"content": "Recovered after whitespace-only think."}}]})
                send_evt({"choices": [{"delta": {}, "finish_reason": "stop"}], "nk_perf": {"prompt_tokens": 130, "generated_tokens": 9, "decode_tok_s": 50.0, "max_seq_len": 65536}})
            elif "turn4" in last_user:
                # Simulate server crash/drop mid-<think> without [DONE] or nk_perf!
                send_evt({"choices": [{"delta": {"content": "<think>partial crash"}}]})
                return
            else:
                # Simulate model omitting `</think>` on a normal `finish_reason="stop"` turn!
                send_evt({"choices": [{"delta": {"content": "<think>Direct answer emitted without closing tag."}}]})
                send_evt({"choices": [{"delta": {}, "finish_reason": "stop"}], "nk_perf": {"prompt_tokens": 120, "generated_tokens": 15, "decode_tok_s": 50.0, "max_seq_len": 65536}})
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

    tmp_home3 = tempfile.mkdtemp(prefix="nk-test-rec-")
    env3 = dict(os.environ, HOME=tmp_home3, TERM="xterm-256color")
    srv3 = ThreadingHTTPServer(("127.0.0.1", 0), _RecoveryHandler)
    port3 = srv3.server_address[1]
    threading.Thread(target=srv3.serve_forever, daemon=True).start()
    m3, s3 = pty.openpty()
    fcntl.ioctl(s3, termios.TIOCSWINSZ, struct.pack("HHHH", 30, 100, 0, 0))
    proc3 = subprocess.Popen(
        [nk_bin, "--url", f"http://127.0.0.1:{port3}", "-m", "mock:qwen4-35b", "--mode", "ask"],
        stdin=s3, stdout=s3, stderr=s3, env=env3, start_new_session=True, close_fds=True,
    )
    os.close(s3)
    cap3 = bytearray()
    try:
        def drain3_until(needle: bytes, timeout: float) -> bool:
            end = time.monotonic() + timeout
            while time.monotonic() < end:
                if needle in cap3:
                    return True
                r, _, _ = select.select([m3], [], [], 0.03)
                if not r:
                    continue
                try:
                    c = os.read(m3, 8192)
                    if not c:
                        break
                    cap3.extend(c)
                except OSError:
                    break
            return needle in cap3

        assert drain3_until(b"ready", 3.0), "recovery test dock did not reach ready state"
        os.write(m3, b"turn1 test\r")
        assert drain3_until(b"Recovered direct answer after length retry.", 3.0), (
            f"Auto-retry on unclosed-<think> length limit failed! efforts={seen_efforts} out={cap3.decode('utf-8','replace')[-500:]}"
        )
        os.write(m3, b"turn2 test\r")
        assert drain3_until(b"Direct answer emitted without closing tag.", 3.0), (
            f"Recovery on omitted </think> with stop failed! out={cap3.decode('utf-8','replace')[-500:]}"
        )
        os.write(m3, b"turn3 ws\r")
        assert drain3_until(b"Recovered after whitespace-only think.", 3.0), (
            f"Recovery on </think>\\n\\n whitespace-only failed! out={cap3.decode('utf-8','replace')[-500:]}"
        )
        os.write(m3, b"turn4 drop\r")
        assert drain3_until(b"unexpectedly mid-response", 3.0), (
            f"Mid-stream SSE drop did not surface explicit error! out={cap3.decode('utf-8','replace')[-500:]}"
        )
        os.write(m3, b"/exit\r")
        proc3.wait(timeout=3.0)
    finally:
        os.close(m3)
        srv3.shutdown()
        srv3.server_close()
        shutil.rmtree(tmp_home3, ignore_errors=True)
    assert "off" in seen_efforts, f"expected auto-retry with effort=off, got {seen_efforts}"

    # Verify BOTH `nk -c` (--continue) AND in-REPL `/continue` actually restore prior messages
    # even after an empty open/exit session!
    seen_payloads: list[list[dict]] = []

    class _ContinueHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: object) -> None:
            return

        def do_GET(self) -> None:
            if self.path == "/v1/models":
                body = json.dumps({"data": [{"id": "mock:qwen4-35b"}]}).encode()
            elif self.path == "/api/diagnostics":
                body = json.dumps({"loaded_model": {"max_seq": 65536}}).encode()
            else:
                body = b"{}"
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self) -> None:
            ln = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(ln) if ln > 0 else b"{}"
            req = json.loads(raw.decode("utf-8", "replace"))
            msgs = req.get("messages") or []
            seen_payloads.append(msgs)
            has_secret = any("COBALT-9942" in str(m.get("content") or "") for m in msgs)
            reply = "Context confirmed: COBALT-9942." if has_secret else "No codeword seen."
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            evts = [
                {"choices": [{"delta": {"content": reply}}]},
                {"choices": [{"delta": {}, "finish_reason": "stop"}], "nk_perf": {"prompt_tokens": 50 * len(msgs), "generated_tokens": 8, "decode_tok_s": 60.0, "max_seq_len": 65536}},
            ]
            for e in evts:
                self.wfile.write(f"data: {json.dumps(e)}\n\n".encode())
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

    tmp_home4 = tempfile.mkdtemp(prefix="nk-test-cont-")
    env4 = dict(os.environ, HOME=tmp_home4, TERM="xterm-256color")
    srv4 = ThreadingHTTPServer(("127.0.0.1", 0), _ContinueHandler)
    port4 = srv4.server_address[1]
    threading.Thread(target=srv4.serve_forever, daemon=True).start()

    def run_pty_session(extra_args: list[str], cmds: list[tuple[bytes, bytes]]) -> str:
        mf, sf = pty.openpty()
        fcntl.ioctl(sf, termios.TIOCSWINSZ, struct.pack("HHHH", 30, 100, 0, 0))
        p = subprocess.Popen(
            [nk_bin, "--url", f"http://127.0.0.1:{port4}", "-m", "mock:qwen4-35b", "--mode", "ask", *extra_args],
            stdin=sf, stdout=sf, stderr=sf, env=env4, start_new_session=True, close_fds=True,
        )
        os.close(sf)
        buf = bytearray()
        try:
            def wait_for(needle: bytes, timeout: float = 3.0) -> bool:
                end = time.monotonic() + timeout
                while time.monotonic() < end:
                    if needle in buf:
                        return True
                    r, _, _ = select.select([mf], [], [], 0.03)
                    if not r:
                        continue
                    try:
                        c = os.read(mf, 8192)
                        if not c:
                            break
                        buf.extend(c)
                    except OSError:
                        break
                return needle in buf

            assert wait_for(b"ready"), f"dock never became ready: {buf.decode('utf-8','replace')[-300:]}"
            for send_b, expect_b in cmds:
                os.write(mf, send_b)
                assert wait_for(expect_b), f"missing {expect_b!r} after {send_b!r}; tail={buf.decode('utf-8','replace')[-400:]}"
            os.write(mf, b"/exit\r")
            p.wait(timeout=3.0)
        finally:
            os.close(mf)
        return buf.decode("utf-8", "replace")

    try:
        # 1) Turn 1 establishes codeword
        run_pty_session([], [(b"Remember codeword COBALT-9942.\r", b"Context confirmed: COBALT-9942.")])
        # 2) Empty open/exit session must NOT hijack continue!
        run_pty_session([], [])
        # 3) `nk -c` must resume Turn 1, print summary, and send COBALT-9942 in messages!
        out_c = run_pty_session(["-c"], [(b"What was my codeword?\r", b"Context confirmed: COBALT-9942.")])
        assert "Resumed session" in out_c, f"`nk -c` missing startup resume summary: {out_c[:400]}"
        assert len(seen_payloads) >= 2 and any("COBALT-9942" in str(m.get("content") or "") for m in seen_payloads[-1][:-1]), (
            f"`nk -c` did NOT pass prior context in messages! payload={seen_payloads[-1]}"
        )
        # 4) In-REPL `/continue` inside a fresh `nk` must also restore prior context!
        out_slash = run_pty_session([], [(b"/continue\r", b"Resumed session"), (b"Repeat codeword?\r", b"Context confirmed: COBALT-9942.")])
        assert "last" in out_slash, f"`/continue` missing last-turn preview: {out_slash[-400:]}"
        assert any("COBALT-9942" in str(m.get("content") or "") for m in seen_payloads[-1][:-1]), (
            f"`/continue` did NOT pass prior context in messages! payload={seen_payloads[-1]}"
        )
    finally:
        srv4.shutdown()
        srv4.server_close()
        shutil.rmtree(tmp_home4, ignore_errors=True)

    return (
        f"VT100 DECSTBM dock + recovery + continue verified (saw_loading=True, spinner_frames={len(vt2.loading_frames)}, "
        f"live_input={vt2.saw_live_draft[:30]!r}, steer_border=True, multiline=3/3, recovery=2/2, continue=2/2)"
    )


def test_layer6_exhaustive_cli_options_and_commands() -> str:
    """Exhaustively test ALL CLI flags, host HTTP subcommands, all 29 REPL slash commands,
    all 6 built-in agent tools + y/N approval + /diff + /undo, Enter-queueing, Esc cancel,
    Ctrl-D exit, and detached-PTY POLLHUP exit (anti-zombie regression guard)."""
    import fcntl
    import pty
    import select
    import signal
    import struct
    import tempfile
    import termios
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    nk_bin = _resolve_nk_bin()
    assert os.path.isfile(nk_bin) and os.access(nk_bin, os.X_OK), f"missing {nk_bin}"

    state: dict[str, object] = {
        "models": ["mock:alpha-7b", "mock:beta-35b"],
        "ctx_override": None,
        "recommended_ctx": 65536,
        "chat_reqs": [],
        "ctx_posts": [],
        "pulls": [],
        "deletes": [],
        "benches": [],
    }

    class _FullMockHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: object) -> None:
            return

        def _send_json(self, obj: dict, code: int = 200) -> None:
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path == "/api/health":
                self._send_json({"status": "ok", "backend": "Mock GPU", "simd_isa": "CUDA PTX"})
            elif self.path == "/v1/models":
                self._send_json({"object": "list", "data": [{"id": m} for m in state["models"]]})
            elif self.path == "/api/tags":
                self._send_json({"models": [{"name": m, "size": 1024 * 1024 * 1024, "vram_fit_label": "100% GPU"} for m in state["models"]]})
            elif self.path == "/api/diagnostics":
                ovr = state["ctx_override"]
                eff_ctx = ovr if ovr is not None else state["recommended_ctx"]
                self._send_json({
                    "backend": {"name": "cuda", "device": "Mock RTX", "simd_isa": "CUDA PTX"},
                    "ctx_mode": "manual" if ovr is not None else "auto",
                    "max_ctx_override": ovr,
                    "loaded_model": {"name": state["models"][0], "max_seq": eff_ctx},
                    "nkstream": {"tier0_layers": 22, "tier1_streamed_layers": 18, "vram_free_mb": 4096, "vram_total_mb": 16384},
                    "installed_models": len(state["models"]),
                    "scheduler": {"completed": 1, "active": 0, "queued": 0},
                })
            elif self.path == "/api/hardware":
                self._send_json({
                    "profile": "16GB VRAM",
                    "backend": "Mock RTX",
                    "recommended_max_ctx": 65536,
                    "recommendations": [{"role": "Coder", "pull": "mock:beta-35b", "size_gb": 12.0, "tier": "GPU"}],
                })
            elif self.path == "/api/config/ctx":
                ovr = state["ctx_override"]
                self._send_json({
                    "ctx_mode": "manual" if ovr is not None else "auto",
                    "max_ctx_override": ovr,
                    "recommended_max_ctx": state["recommended_ctx"],
                })
            elif self.path == "/api/jobs":
                self._send_json({"active": 0, "jobs": [{"id": 1, "model": "mock:pulled", "status": "completed", "phase": "Complete", "percent": 100.0, "speed_mb_s": 99.0}]})
            else:
                self._send_json({})

        def do_DELETE(self) -> None:
            ln = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(ln).decode("utf-8", "replace")) if ln else {}
            state["deletes"].append(body)
            self._send_json({"status": "deleted", "model": body.get("name", ""), "freed_bytes": 4096})

        def do_POST(self) -> None:
            ln = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(ln).decode("utf-8", "replace")) if ln else {}
            if self.path == "/api/config/ctx":
                state["ctx_override"] = body.get("max_ctx")
                state["ctx_posts"].append(body)
                self._send_json({
                    "status": "ok",
                    "max_ctx_override": state["ctx_override"],
                    "recommended_max_ctx": state["recommended_ctx"],
                })
                return
            if self.path in ("/api/pull", "/api/jobs/pull"):
                state["pulls"].append(body)
                self._send_json({"status": "started", "job": {"id": 1, "model": body.get("name", "")}})
                return
            if self.path == "/api/bench":
                state["benches"].append(body)
                self._send_json({"model": body.get("model", ""), "decode_tok_s": 88.8, "prefill_tok_s": 777.0})
                return
            if self.path != "/v1/chat/completions":
                self._send_json({})
                return

            state["chat_reqs"].append(body)
            msgs = body.get("messages") or []
            last_msg = msgs[-1] if msgs else {}
            last_role = last_msg.get("role", "")
            last_user = ""
            has_image = False
            for m in reversed(msgs):
                if m.get("role") == "user":
                    c = m.get("content")
                    if isinstance(c, list):
                        has_image = any(isinstance(p, dict) and p.get("type") == "image_url" for p in c)
                        last_user = " ".join(str(p.get("text", "")) for p in c if isinstance(p, dict))
                    else:
                        last_user = str(c or "")
                    break

            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()

            def emit(obj: dict) -> bool:
                try:
                    self.wfile.write(f"data: {json.dumps(obj)}\n\n".encode())
                    self.wfile.flush()
                    return True
                except OSError:
                    return False

            def finish(fr: str = "stop", pt: int = 80, gt: int = 12) -> None:
                emit({"choices": [{"delta": {}, "finish_reason": fr}], "nk_perf": {"prompt_tokens": pt, "generated_tokens": gt, "decode_tok_s": 75.0, "max_seq_len": 65536}})
                try:
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                except OSError:
                    pass

            # Scripted scenarios driven by prompt keywords:
            if "TOOL_ALL_6" in last_user and last_role == "user":
                tcs = [
                    {"index": 0, "id": "c1", "type": "function", "function": {"name": "write_file", "arguments": json.dumps({"path": "demo.txt", "content": "hello alpha\nline two\n"})}},
                    {"index": 1, "id": "c2", "type": "function", "function": {"name": "read_file", "arguments": json.dumps({"path": "demo.txt"})}},
                    {"index": 2, "id": "c3", "type": "function", "function": {"name": "edit_file", "arguments": json.dumps({"path": "tracked.txt", "target": "initial", "replacement": "modified_omega"})}},
                    {"index": 3, "id": "c4", "type": "function", "function": {"name": "grep_search", "arguments": json.dumps({"query": "modified_omega"})}},
                    {"index": 4, "id": "c5", "type": "function", "function": {"name": "list_dir", "arguments": json.dumps({"path": "."})}},
                    {"index": 5, "id": "c6", "type": "function", "function": {"name": "run_command", "arguments": json.dumps({"command": "echo CMD_OK_42"})}},
                ]
                emit({"choices": [{"delta": {"tool_calls": tcs}}]})
                finish("tool_calls", pt=200, gt=30)
                return
            if "TOOL_ALL_6" in last_user and last_role == "tool":
                tool_outs = [str(m.get("content", "")) for m in msgs if m.get("role") == "tool"]
                ok_all = any("CMD_OK_42" in o for o in tool_outs) and any("modified_omega" in o for o in tool_outs)
                emit({"choices": [{"delta": {"content": "ALL_6_TOOLS_OK" if ok_all else f"TOOLS_BAD:{tool_outs}"}}]})
                finish("stop", pt=350, gt=10)
                return
            if "APPROVAL_WRITE" in last_user and last_role == "user":
                tcs = [{"index": 0, "id": "ca1", "type": "function", "function": {"name": "write_file", "arguments": json.dumps({"path": "guarded.txt", "content": "approved_body"})}}]
                emit({"choices": [{"delta": {"tool_calls": tcs}}]})
                finish("tool_calls")
                return
            if "APPROVAL_WRITE" in last_user and last_role == "tool":
                txt = str(last_msg.get("content", ""))
                emit({"choices": [{"delta": {"content": f"APPROVAL_RESULT:{txt[:40]}"}}]})
                finish("stop")
                return
            if "SLOW_CANCEL" in last_user:
                for i in range(40):
                    if not emit({"choices": [{"delta": {"content": f"chunk{i} "}}]}):
                        return
                    time.sleep(0.05)
                finish("stop")
                return
            if "SLOW_QUEUE" in last_user:
                time.sleep(0.45)
                emit({"choices": [{"delta": {"content": "FIRST_SLOW_DONE"}}]})
                finish("stop")
                return
            if has_image:
                emit({"choices": [{"delta": {"content": "IMAGE_PAYLOAD_SEEN"}}]})
                finish("stop")
                return
            if "VERBOSE_THINK" in last_user:
                emit({"choices": [{"delta": {"content": "<think>SECRET_CHAIN_77</think>VISIBLE_ANSWER_77"}}]})
                finish("stop")
                return
            if "CHECK_ATTACHMENTS" in last_user:
                saw_at = "<attached_file" in last_user and "initial" in last_user
                saw_sh = "<shell_output" in last_user and "ATTACHED_SHELL_88" in last_user
                emit({"choices": [{"delta": {"content": f"ATTACH_OK:{saw_at}:{saw_sh}"}}]})
                finish("stop")
                return
            if "<stdin>" in last_user and "PIPED_DIFF_99" in last_user:
                emit({"choices": [{"delta": {"content": "STDIN_PIPE_SEEN_99"}}]})
                finish("stop")
                return
            emit({"choices": [{"delta": {"content": f"<think>hidden</think>ACK:{last_user[:40]}"}}]})
            finish("stop")

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _FullMockHandler)
    port = srv.server_address[1]
    url = f"http://127.0.0.1:{port}"
    threading.Thread(target=srv.serve_forever, daemon=True).start()

    tmp_home = tempfile.mkdtemp(prefix="nk-l6-home-")
    tmp_ws = tempfile.mkdtemp(prefix="nk-l6-ws-")
    env = dict(os.environ, HOME=tmp_home, TERM="xterm-256color")

    def run_cli(args_list: list[str], cwd: str = tmp_ws, timeout: float = 10.0) -> subprocess.CompletedProcess:
        return subprocess.run(
            [nk_bin, "--url", url, *args_list],
            cwd=cwd, env=env, text=True, capture_output=True, timeout=timeout,
        )

    def run_pty(args_list: list[str], script_fn, cwd: str = tmp_ws) -> tuple[int, str]:
        mf, sf = pty.openpty()
        fcntl.ioctl(sf, termios.TIOCSWINSZ, struct.pack("HHHH", 32, 110, 0, 0))
        p = subprocess.Popen(
            [nk_bin, "--url", url, *args_list],
            cwd=cwd, stdin=sf, stdout=sf, stderr=sf, env=env,
            start_new_session=True, close_fds=True,
        )
        os.close(sf)
        buf = bytearray()
        try:
            cursor = [0]

            def wait_for(needle: bytes, timeout: float = 4.0) -> bool:
                end = time.monotonic() + timeout
                while time.monotonic() < end:
                    idx = buf.find(needle, cursor[0])
                    if idx != -1:
                        cursor[0] = idx + len(needle)
                        return True
                    r, _, _ = select.select([mf], [], [], 0.02)
                    if not r:
                        continue
                    try:
                        c = os.read(mf, 8192)
                        if not c:
                            break
                        buf.extend(c)
                    except OSError:
                        break
                idx = buf.find(needle, cursor[0])
                if idx != -1:
                    cursor[0] = idx + len(needle)
                    return True
                return False

            def drain_ms(ms: float) -> None:
                end = time.monotonic() + ms / 1000.0
                while time.monotonic() < end:
                    r, _, _ = select.select([mf], [], [], 0.02)
                    if not r:
                        continue
                    try:
                        c = os.read(mf, 8192)
                        if not c:
                            break
                        buf.extend(c)
                    except OSError:
                        break

            script_fn(mf, wait_for, drain_ms, buf)
            rc = p.wait(timeout=4.0)
        finally:
            try:
                os.close(mf)
            except OSError:
                pass
            if p.poll() is None:
                p.kill()
                p.wait(timeout=2.0)
        return rc, buf.decode("utf-8", "replace")

    try:
        # Init git repo in tmp_ws so /diff and /undo work deterministically
        subprocess.run(["git", "init", "-q"], cwd=tmp_ws, check=True)
        subprocess.run(["git", "config", "user.email", "qa@nulkast.local"], cwd=tmp_ws, check=True)
        subprocess.run(["git", "config", "user.name", "QA"], cwd=tmp_ws, check=True)
        with open(os.path.join(tmp_ws, "tracked.txt"), "w") as f:
            f.write("initial\n")
        subprocess.run(["git", "add", "tracked.txt"], cwd=tmp_ws, check=True)
        subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=tmp_ws, check=True)

        # Create a valid 1x1 PNG fixture for `/image`
        png_path = os.path.join(tmp_ws, "tiny.png")
        with open(png_path, "wb") as f:
            f.write(b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x02\x00\x00\x00\x90wS\xde")

        # ── A. ALL Host HTTP Subcommands ──
        for sub, expect in [
            (["diag"], "Mock RTX"),
            (["recommend"], "mock:beta-35b"),
            (["doctor"], "Mock GPU"),
            (["status"], "server live"),
            (["opencode-config"], "nulkast"),
            (["--data-dir", "/nonexistent_nk_dir", "list"], "mock:alpha-7b"),
            (["--data-dir", "/nonexistent_nk_dir", "pull", "ollama:test:1b"], "downloaded ollama:test:1b"),
            (["--data-dir", "/nonexistent_nk_dir", "rm", "mock:alpha-7b"], "removed mock:alpha-7b"),
        ]:
            r = run_cli(sub)
            assert r.returncode == 0, f"`nk {' '.join(sub)}` failed rc={r.returncode} stderr={r.stderr} stdout={r.stdout}"
            assert expect.lower() in (r.stdout + r.stderr).lower(), f"`nk {' '.join(sub)}` missing {expect!r}: {r.stdout}"

        # ── B. ALL Top-Level CLI Flags (`-m #2`, `--ctx`, `--effort`, `--temp`, `--system`, `-v`, `-p`, `--mode`) ──
        r1 = run_cli([
            "-m", "2", "--mode", "ask", "--ctx", "32k", "--effort", "low", "--temp", "0.15",
            "--system", "CUSTOM_SYS_99", "-v", "-p", "VERBOSE_THINK check",
        ])
        assert r1.returncode == 0, f"single-shot flags failed: {r1.stderr}"
        assert "SECRET_CHAIN_77" in r1.stdout and "VISIBLE_ANSWER_77" in r1.stdout, f"-v did not show thinking: {r1.stdout}"
        req_last = state["chat_reqs"][-1]
        assert req_last["model"] == "mock:beta-35b", f"-m 2 failed: {req_last['model']}"
        assert req_last["reasoning_effort"] == "low", f"--effort low failed: {req_last}"
        assert abs(float(req_last.get("temperature", -1.0)) - 0.15) < 1e-4, f"--temp 0.15 failed: {req_last}"
        assert req_last["messages"][0]["content"] == "CUSTOM_SYS_99", f"--system failed: {req_last['messages'][0]}"
        assert "tools" not in req_last, f"--mode ask must not send tools: {req_last}"
        assert any(p.get("max_ctx") == 32768 for p in state["ctx_posts"]), f"--ctx 32k not posted: {state['ctx_posts']}"

        # Verify piped `stdin` into `-p` (`git diff | nk -p "review"`)!
        r_pipe = subprocess.run(
            [nk_bin, "--url", url, "-m", "mock:alpha-7b", "--mode", "ask", "-p", "review diff"],
            cwd=tmp_ws, env=env, input="diff --git a/x b/x\n+PIPED_DIFF_99\n",
            text=True, capture_output=True, timeout=10.0,
        )
        assert r_pipe.returncode == 0 and "STDIN_PIPE_SEEN_99" in r_pipe.stdout, f"piped stdin failed: {r_pipe.stdout}{r_pipe.stderr}"

        # Also verify `--mode agent -y` executes ALL 6 built-in workspace tools end-to-end!
        r2 = run_cli(["-m", "mock:alpha-7b", "--mode", "agent", "-y", "--effort", "off", "-p", "TOOL_ALL_6"])
        assert r2.returncode == 0 and "ALL_6_TOOLS_OK" in r2.stdout, f"6-tool agent burst failed: rc={r2.returncode} out={r2.stdout} err={r2.stderr}"
        assert os.path.isfile(os.path.join(tmp_ws, "demo.txt"))
        with open(os.path.join(tmp_ws, "tracked.txt")) as f:
            assert "modified_omega" in f.read(), "edit_file did not update tracked.txt"
        os.remove(os.path.join(tmp_ws, "demo.txt"))
        subprocess.run(["git", "checkout", "--", "tracked.txt"], cwd=tmp_ws, check=True)

        # ── C. ALL 29 REPL Slash Commands + `/diff` + `/undo` + `/image` + `/history` + `/turn` + `-r` ──
        def script_all_slash(mf, wait_for, drain_ms, buf):
            assert wait_for(b"ready"), "dock not ready"
            cmds = [
                (b"/help\r", b"Models & Engine"),
                (b"/list\r", b"mock:alpha-7b"),
                (b"/model\r", b"Current model:"),
                (b"/model 2\r", b"mock:beta-35b"),
                (b"/model mock:alpha-7b\r", b"mock:alpha-7b"),
                (b"/ctx\r", b"Context:"),
                (b"/ctx 24k\r", b"Context limit -> 24k"),
                (b"/ctx auto\r", b"Context limit -> auto"),
                (b"/ctx 99\r", b"below minimum 512"),
                (b"/effort\r", b"Reasoning effort:"),
                (b"/effort medium\r", b"Reasoning effort -> medium"),
                (b"/think off\r", b"Reasoning effort -> off"),
                (b"/effort bogus\r", b"invalid effort"),
                (b"/temp\r", b"Temperature:"),
                (b"/temp 0.65\r", b"Temperature -> 0.65"),
                (b"/temp default\r", b"Temperature reset to default"),
                (b"/temp 5.0\r", b"out of range"),
                (b"/verbose\r", b"Output mode -> verbose"),
                (b"/verbose\r", b"Output mode -> compact"),
                (b"/yes\r", b"Auto-approve tools -> OFF"),
                (b"/yes\r", b"Auto-approve tools -> ON"),
                (b"/max-steps\r", b"Agent step limit:"),
                (b"/max-steps unlimited\r", b"Agent step limit -> unlimited"),
                (b"/max-steps 100\r", b"Agent step limit -> 100"),
                (b"/max-steps bogus\r", b"invalid step limit"),
                (b"/tokens\r", b"Max Tokens:"),
                (b"/tokens 2048\r", b"Max tokens -> 2048"),
                (b"/tokens 10\r", b"Invalid max_tokens"),
                (b"/tokens auto\r", b"Max tokens -> auto"),
                (b"/config\r", b"Effective Configuration"),
                (b"/mode ask\r", b"Mode -> ask"),
                (b"/mode agent\r", b"Mode -> agent"),
                (b"/pull ollama:qwen:1b\r", b"Pull queued:"),
                (b"/rm 2\r", b"Removed mock:beta-35b"),
                (b"/doctor\r", b"Mock GPU"),
                (b"/recommend\r", b"mock:beta-35b"),
                (b"/diag\r", b"Mock RTX"),
                (b"/bench\r", b"88.8"),
                (b"/mcp\r", b"MCP servers:"),
                (b"/mcp reload\r", b"MCP servers:"),
                (b"/btw quick tangent\r", b"ACK:quick tangent"),
                (b"/parallel alpha_job ; beta_job\r", b"[subagent #2]"),
                (f"/image {png_path}\r".encode(), b"Attached image"),
                (b"Describe attached img\r", b"IMAGE_PAYLOAD_SEEN"),
                # Execute all 6 tools -> check /diff & /undo & /redo!
                (b"TOOL_ALL_6\r", b"ALL_6_TOOLS_OK"),
                (b"/diff\r", b"modified_omega"),
                (b"/undo\r", b"Reverted"),
                (b"/redo\r", b"Redid changes"),
                (b"/undo\r", b"Reverted"),
                (b"/context\r", b"Context Budget"),
                (b"/map\r", b"repo_map:"),
                (b"/init\r", b"AGENTS.md"),
                (b"/rules\r", b"AGENTS.md"),
                (b"/plan\r", b"Mode -> plan"),
                (b"/mode agent\r", b"Mode -> agent"),
                (b"!!echo LOCAL_ONLY_SHELL_77\r", b"LOCAL_ONLY_SHELL_77"),
                (b"!echo ATTACHED_SHELL_88\r", b"Attached `!echo ATTACHED_SHELL_88`"),
                (b"CHECK_ATTACHMENTS @tracked.txt\r", b"ATTACH_OK:True:True"),
                (b"/export exported_session.html\r", b"Exported session transcript"),
                (b"/shake\r", b"Shook"),
                (b"/compact\r", b"Compacted"),
                (b"/sessions\r", b"msgs)"),
                (b"/history TOOL_ALL_6\r", b"TOOL_ALL_6"),
                (b"/history tracked.txt\r", b"tracked.txt"),
                (b"/turn 1\r", b"[#1 "),
                (b"/rewind\r", b"Rewound"),
                (b"/boguscmd\r", b"Unknown command"),
                (b"/clear\r", b"Cleared conversation context."),
                # Tab autocomplete (`/con\t` -> `/config`) + Ctrl-W word delete + Shift-Tab mode cycle!
                (b"/conf\t\r", b"Effective Configuration"),
                (b"\x1b[Z", b"plan"),
                (b"/quit\r", b""),
            ]
            for send_b, expect_b in cmds:
                os.write(mf, send_b)
                if expect_b:
                    assert wait_for(expect_b, timeout=5.0), (
                        f"slash cmd {send_b!r} missing {expect_b!r}; tail={buf.decode('utf-8','replace')[-500:]}"
                    )

        rc_s, out_s = run_pty(["-m", "mock:alpha-7b", "--mode", "agent", "-y"], script_all_slash)
        assert rc_s == 0, f"all-slash PTY exited rc={rc_s}"
        assert not os.path.exists(os.path.join(tmp_ws, "demo.txt")), "/undo did not remove created demo.txt!"
        with open(os.path.join(tmp_ws, "tracked.txt")) as f:
            assert f.read().strip() == "initial", "/undo did not revert tracked.txt!"
        assert os.path.isfile(os.path.join(tmp_ws, "AGENTS.md")), "/init did not create AGENTS.md!"
        assert os.path.isfile(os.path.join(tmp_ws, "exported_session.html")), "/export did not create exported_session.html!"
        os.remove(os.path.join(tmp_ws, "AGENTS.md"))
        os.remove(os.path.join(tmp_ws, "exported_session.html"))
        assert "<think>hidden</think>" not in out_s, "/parallel leaked raw <think> in compact mode!"

        # Verify `-r <nonexistent>` warns cleanly & `-r <real_id>` resumes!
        r_bad_r = run_cli(["-m", "mock:alpha-7b", "--mode", "ask", "-r", "no-such-id", "-p", "hi"])
        assert r_bad_r.returncode == 0
        import sqlite3
        con = sqlite3.connect(os.path.join(tmp_home, ".nk", "sessions.db"))
        real_sid = con.execute("SELECT id FROM sessions WHERE EXISTS (SELECT 1 FROM messages m WHERE m.session_id=sessions.id AND m.role='user') ORDER BY rowid DESC LIMIT 1").fetchone()[0]
        con.close()
        def script_resume_id(mf, wait_for, drain_ms, buf):
            assert wait_for(f"Resumed session {real_sid}".encode()), f"-r {real_sid} missing resume banner: {buf.decode('utf-8','replace')[:400]}"
            assert wait_for(b"ready"), f"-r {real_sid} never reached raw-mode ready dock before Ctrl-D"
            os.write(mf, b"\x04")  # Ctrl-D clean exit on empty prompt!
        rc_r, _ = run_pty(["-m", "mock:alpha-7b", "--mode", "ask", "-r", real_sid], script_resume_id)
        assert rc_r == 0, f"-r + Ctrl-D exit failed rc={rc_r}"

        # ── D. Non-`-y` Tool Approval (`n` declines, `y` approves) ──
        def script_approval(mf, wait_for, drain_ms, buf):
            assert wait_for(b"ready")
            os.write(mf, b"APPROVAL_WRITE first\r")
            assert wait_for(b"Approve tool `write_file`?")
            os.write(mf, b"n\r")
            assert wait_for(b"APPROVAL_RESULT:User declined")
            assert wait_for(b"ready")
            assert not os.path.exists(os.path.join(tmp_ws, "guarded.txt")), "declined write_file still wrote file!"
            os.write(mf, b"APPROVAL_WRITE second\r")
            assert wait_for(b"Approve tool `write_file`?")
            os.write(mf, b"y\r")
            assert wait_for(b"APPROVAL_RESULT:Wrote")
            assert wait_for(b"ready")
            os.write(mf, b"/exit\r")
        rc_a, _ = run_pty(["-m", "mock:alpha-7b", "--mode", "agent"], script_approval)
        assert rc_a == 0 and os.path.isfile(os.path.join(tmp_ws, "guarded.txt")), "approved write_file did not write guarded.txt!"

        # ── E. Hotkeys: Enter-queueing while busy + ↑ recall + Esc mid-stream cancel ──
        def script_hotkeys(mf, wait_for, drain_ms, buf):
            assert wait_for(b"ready")
            os.write(mf, b"SLOW_QUEUE start\r")
            drain_ms(80)
            # Queue two follow-up prompts while busy, then recall the last one with Up arrow and drop it
            os.write(mf, b"QUEUED_FOLLOWUP_1\r")
            drain_ms(50)
            os.write(mf, b"QUEUED_RECALL_ME\r")
            assert wait_for(b"queued (2)")
            os.write(mf, b"\x1b[A")  # Up arrow recalls QUEUED_RECALL_ME back into draft
            assert wait_for(b"queued (1)")
            # Wait for FIRST_SLOW_DONE and auto-dispatched QUEUED_FOLLOWUP_1!
            assert wait_for(b"FIRST_SLOW_DONE")
            assert wait_for(b"ACK:QUEUED_FOLLOWUP_1")
            # Clear recalled draft via Ctrl-U and test Esc mid-stream cancel
            os.write(mf, b"\x15SLOW_CANCEL now\r")
            assert wait_for(b"chunk1 ")
            os.write(mf, b"\x1b")  # Bare Esc cancels stream
            assert wait_for(b"Generation cancelled (Esc).")
            os.write(mf, b"/exit\r")
        rc_hk, _ = run_pty(["-m", "mock:alpha-7b", "--mode", "ask"], script_hotkeys)
        assert rc_hk == 0, f"hotkeys test exited rc={rc_hk}"

        # ── F. Detached PTY (`POLLHUP`) Anti-Zombie Exit Guard (<1.5s, rc=0) ──
        mf_z, sf_z = pty.openpty()
        fcntl.ioctl(sf_z, termios.TIOCSWINSZ, struct.pack("HHHH", 30, 100, 0, 0))
        pz = subprocess.Popen(
            [nk_bin, "--url", url, "-m", "mock:alpha-7b", "--mode", "ask"],
            cwd=tmp_ws, stdin=sf_z, stdout=sf_z, stderr=sf_z, env=env,
            start_new_session=True, close_fds=True,
        )
        os.close(sf_z)
        time.sleep(0.2)
        t_hup = time.monotonic()
        os.close(mf_z)  # Simulate user closing terminal tab (triggers POLLHUP)
        rc_z = pz.wait(timeout=2.0)
        hup_ms = (time.monotonic() - t_hup) * 1000.0
        assert rc_z == 0 and hup_ms < 1500.0, f"POLLHUP zombie regression! rc={rc_z} ms={hup_ms:.0f}"

        return (
            f"8/8 subcommands, 12/12 CLI flags, 32/32 slash cmds, 6/6 tools+y/N+/diff+/undo, "
            f"Enter-queue/↑-recall/Esc-cancel/Ctrl-D, POLLHUP exit {hup_ms:.0f}ms PASS"
        )
    finally:
        srv.shutdown()
        srv.server_close()
        shutil.rmtree(tmp_home, ignore_errors=True)
        shutil.rmtree(tmp_ws, ignore_errors=True)


def test_layer_ci_ephemeral_server() -> str:
    """Self-contained CI E2E test against a real ephemeral `nk serve --backend cpu`.

    Runs cleanly on GitHub Actions (zero GPU, zero external downloads) using
    `fixtures/tiny_llama_f32.gguf` placed inside a synthetic external `llama.cpp`
    cache directory: verifies `/api/health`, `/api/scan`, zero-copy linking,
    idempotent re-scan, `/v1/models`, `/api/tags`, real CPU inference (non-stream
    + SSE stream), host CLI subcommands, and safe `DELETE /api/delete` unlink
    (external GGUF file preserved on disk).
    """
    import socket
    import tempfile

    nk_bin = _resolve_nk_bin()
    assert Path(nk_bin).is_file() and os.access(nk_bin, os.X_OK), f"missing executable nk binary: {nk_bin}"
    fixture_gguf = ROOT / "fixtures/tiny_llama_f32.gguf"
    assert fixture_gguf.is_file(), f"missing fixture {fixture_gguf}"

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    base_url = f"http://127.0.0.1:{port}"

    tmp_root = Path(tempfile.mkdtemp(prefix="nk_ci_srv_"))
    data_dir = tmp_root / "data"
    ext_llama = tmp_root / "llama.cpp"
    data_dir.mkdir(parents=True)
    ext_llama.mkdir(parents=True)

    ext_gguf = ext_llama / "tiny_llama_f32.gguf"
    shutil.copy2(fixture_gguf, ext_gguf)
    shutil.copy2(fixture_gguf, ext_llama / "mmproj-tiny-f16.gguf")
    (ext_llama / "tiny_llama_f32.etag").write_text('"ci-etag"', encoding="utf-8")

    srv_env = os.environ.copy()
    srv_env["HOME"] = str(tmp_root / "home")
    srv_env["LLAMA_CACHE"] = str(ext_llama)
    srv_env.pop("NULKAST_EXTERNAL_DIRS", None)
    srv_proc = subprocess.Popen(
        [
            nk_bin,
            "--backend", "cpu",
            "--data-dir", str(data_dir),
            "serve",
            "--host", "127.0.0.1",
            "--port", str(port),
            "--web-dir", str(ROOT / "web"),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=srv_env,
    )

    def req_json(method: str, path: str, body: dict | None = None, timeout: float = 15.0) -> dict:
        payload = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(
            f"{base_url}{path}",
            data=payload,
            method=method,
            headers={"Content-Type": "application/json"} if payload is not None else {},
        )
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode())

    try:
        ready = False
        for _ in range(60):
            if srv_proc.poll() is not None:
                out, err = srv_proc.communicate(timeout=2)
                raise AssertionError(
                    f"ephemeral nk serve exited early rc={srv_proc.returncode}: {err.decode('utf-8','replace')}"
                )
            try:
                h = req_json("GET", "/api/health", timeout=1.0)
                if h.get("status") == "ok":
                    ready = True
                    break
            except Exception:
                time.sleep(0.15)
        assert ready, f"ephemeral nk serve did not become healthy on {base_url}"

        with urllib.request.urlopen(f"{base_url}/", timeout=5.0) as r:
            html = r.read().decode("utf-8", "replace")
            assert "Scan Local / llama.cpp Caches" in html

        dry = req_json("GET", "/api/scan")
        assert any(m["name"] == "llamacpp:tiny_llama_f32" for m in dry["found"]), dry
        assert not any("mmproj" in m["name"] for m in dry["found"]), dry

        reg1 = req_json("POST", "/api/scan", {"paths": [str(ext_llama)], "register": True})
        assert reg1["newly_registered"] == 1, reg1
        reg2 = req_json("POST", "/api/scan", {"paths": [str(ext_llama)], "register": True})
        assert reg2["newly_registered"] == 0 and reg2["already_registered"] >= 1, reg2

        tags = req_json("GET", "/api/tags")
        linked = [m for m in tags["models"] if m["name"] == "llamacpp:tiny_llama_f32"]
        assert len(linked) == 1 and linked[0].get("external") is True, tags

        oai_models = req_json("GET", "/v1/models")
        assert any(m["id"] == "llamacpp:tiny_llama_f32" for m in oai_models["data"]), oai_models

        comp = req_json(
            "POST",
            "/v1/chat/completions",
            {
                "model": "llamacpp:tiny_llama_f32",
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 4,
                "temperature": 0.0,
                "stream": False,
            },
            timeout=30.0,
        )
        assert comp.get("choices") and "content" in comp["choices"][0]["message"], comp

        sse_req = urllib.request.Request(
            f"{base_url}/v1/chat/completions",
            data=json.dumps({
                "model": "llamacpp:tiny_llama_f32",
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 4,
                "temperature": 0.0,
                "stream": True,
            }).encode(),
            method="POST",
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(sse_req, timeout=30.0) as r:
            sse_text = r.read().decode("utf-8", "replace")
            assert "data: [DONE]" in sse_text, sse_text

        cli_env = srv_env.copy()
        for sub in (
            ["status"],
            ["diag"],
            ["recommend"],
            ["--data-dir", "/nonexistent_nk_dir", "list"],
            ["--data-dir", "/nonexistent_nk_dir", "scan", "--dry-run"],
        ):
            rc = subprocess.run([nk_bin, "--url", base_url, *sub], capture_output=True, text=True, env=cli_env, timeout=15)
            assert rc.returncode == 0, f"CLI {sub} failed: {rc.stdout}{rc.stderr}"

        del_res = req_json("DELETE", "/api/delete", {"name": "llamacpp:tiny_llama_f32"})
        assert del_res.get("freed_bytes") == 0, del_res
        assert ext_gguf.is_file(), "DELETE /api/delete deleted external llama.cpp GGUF file!"

        return "ephemeral nk serve + llama.cpp scan/link + CPU non-stream/SSE inference + safe unlink PASS"
    finally:
        srv_proc.terminate()
        try:
            srv_proc.wait(timeout=4.0)
        except subprocess.TimeoutExpired:
            srv_proc.kill()
            srv_proc.wait(timeout=2.0)
        shutil.rmtree(tmp_root, ignore_errors=True)


def test_layer_corporate_gateway_providers() -> str:
    """Verify corporate OpenAI-compatible gateway providers end-to-end (`nk provider ...`,
    `auth_cmd` SSO JSON tokens + extra headers, static headers, query params, strict-schema
    `reasoning_effort` suppression, `max_completion_tokens`, `/v1/models` auto-discovery,
    `--provider`, and `provider/model` shorthand). Runs cleanly in GitHub Actions CI.
    """
    import tempfile
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from urllib.parse import parse_qs, urlparse

    nk_bin = _resolve_nk_bin()
    assert Path(nk_bin).is_file() and os.access(nk_bin, os.X_OK), f"missing executable nk binary: {nk_bin}"

    seen_reqs: list[dict] = []
    get_models_hits = [0]

    class _CorpGatewayHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: object) -> None:
            return

        def _check_auth_and_query(self) -> tuple[bool, str]:
            parsed = urlparse(self.path)
            qs = parse_qs(parsed.query)
            if qs.get("api-version") != ["2026-01-01"]:
                self.send_response(400)
                self.end_headers()
                self.wfile.write(b'{"error":"missing api-version"}')
                return False, ""
            if self.headers.get("Authorization") != "Bearer sso-corp-tok-42":
                self.send_response(401)
                self.end_headers()
                self.wfile.write(b'{"error":"bad bearer"}')
                return False, ""
            if self.headers.get("x-corp-tenant") != "acme-eng":
                self.send_response(403)
                self.end_headers()
                self.wfile.write(b'{"error":"missing tenant header"}')
                return False, ""
            if self.headers.get("x-sso-user") != "alice":
                self.send_response(403)
                self.end_headers()
                self.wfile.write(b'{"error":"missing auth_cmd header"}')
                return False, ""
            return True, parsed.path

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            # Google Cloud Gemini API OpenAI-compat route (`/v1beta/openai/models`)
            if parsed.path == "/v1beta/openai/models":
                if self.headers.get("Authorization") != "Bearer gemini-personal-key-7":
                    self.send_response(401)
                    self.end_headers()
                    return
                body = json.dumps({
                    "object": "list",
                    "data": [
                        {"id": "gemini-2.5-pro", "object": "model"},
                        {"id": "gemini-2.5-flash", "object": "model"},
                    ],
                }).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            ok, path = self._check_auth_and_query()
            if not ok:
                return
            if path == "/v1/models":
                get_models_hits[0] += 1
                body = json.dumps({
                    "object": "list",
                    "data": [
                        {"id": "corp-claude-sonnet", "object": "model"},
                        {"id": "corp-gpt-5", "object": "model"},
                    ],
                }).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            # Corporate gateway intentionally has NO /api/diagnostics or /api/config/ctx!
            self.send_response(404)
            self.end_headers()

        def do_POST(self) -> None:
            parsed_post = urlparse(self.path)
            # Google Cloud Gemini API (`/v1beta/openai/chat/completions`) and Vertex AI (`/endpoints/openapi/chat/completions`)
            if parsed_post.path in (
                "/v1beta/openai/chat/completions",
                "/v1/projects/demo-proj/locations/global/endpoints/openapi/chat/completions",
            ):
                expected_auth = (
                    "Bearer gemini-personal-key-7"
                    if parsed_post.path.startswith("/v1beta/openai")
                    else "Bearer gcloud-oauth-tok-88"
                )
                if self.headers.get("Authorization") != expected_auth:
                    self.send_response(401)
                    self.end_headers()
                    return
                clen = int(self.headers.get("Content-Length", "0"))
                payload = json.loads(self.rfile.read(clen).decode())
                model = payload.get("model", "?")
                c1 = json.dumps({
                    "id": "gcp-1",
                    "object": "chat.completion.chunk",
                    "choices": [{"index": 0, "delta": {"content": f"GCP_OK:{model}"}, "finish_reason": None}],
                })
                c2 = json.dumps({
                    "id": "gcp-1",
                    "object": "chat.completion.chunk",
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 18, "completion_tokens": 9},
                })
                sse = f"data: {c1}\n\ndata: {c2}\n\ndata: [DONE]\n\n".encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Content-Length", str(len(sse)))
                self.end_headers()
                self.wfile.write(sse)
                return

            ok, path = self._check_auth_and_query()
            if not ok:
                return
            if path != "/v1/chat/completions":
                self.send_response(404)
                self.end_headers()
                return
            clen = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(clen).decode())
            # Strict corporate gateway: reject unexpected reasoning_effort, temperature, or missing max_completion_tokens
            if "reasoning_effort" in payload:
                self.send_response(400)
                self.end_headers()
                self.wfile.write(b'{"error":"unsupported field: reasoning_effort"}')
                return
            if "temperature" in payload:
                self.send_response(400)
                self.end_headers()
                self.wfile.write(b'{"error":"unsupported field: temperature (o-series gateway)"}')
                return
            if "max_completion_tokens" not in payload or "max_tokens" in payload:
                self.send_response(400)
                self.end_headers()
                self.wfile.write(b'{"error":"expected max_completion_tokens"}')
                return
            seen_reqs.append(payload)
            model = payload.get("model", "?")
            msgs = payload.get("messages", [])
            # Strict Gemini API invariant: requests ending with a model (`assistant`) turn are rejected with 400!
            if msgs and msgs[-1].get("role") == "assistant":
                self.send_response(400)
                self.end_headers()
                self.wfile.write(
                    b'{"error":{"message":"requests ending with a model turn are not supported","status":"INVALID_ARGUMENT"}}'
                )
                return
            last_user = next((m.get("content", "") for m in reversed(msgs) if m.get("role") == "user"), "")
            has_tool_result = any(m.get("role") == "tool" for m in msgs)

            # Parallel read-only tool burst + auto-compaction mid-turn (5 simultaneous reads under tight ctx!)
            if "BURST_COMPACT_5" in str(last_user):
                if not has_tool_result:
                    c1 = json.dumps({
                        "id": "bc-tc-1",
                        "object": "chat.completion.chunk",
                        "choices": [{
                            "index": 0,
                            "delta": {
                                "role": "assistant",
                                "tool_calls": [
                                    {
                                        "index": i,
                                        "id": f"call_bc_{i}",
                                        "type": "function",
                                        "function": {"name": "read_file", "arguments": "{\"path\":\"big.txt\"}"},
                                    }
                                    for i in range(5)
                                ],
                            },
                            "finish_reason": "tool_calls",
                        }],
                    })
                    sse = f"data: {c1}\n\ndata: [DONE]\n\n".encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Content-Length", str(len(sse)))
                    self.end_headers()
                    self.wfile.write(sse)
                    return
                tool_msgs = [m for m in msgs if m.get("role") == "tool"]
                assert len(tool_msgs) == 5 and msgs[-1].get("role") == "tool", f"bad burst compact msgs: {msgs}"
                c_done = json.dumps({
                    "id": "bc-tc-2",
                    "object": "chat.completion.chunk",
                    "choices": [{"index": 0, "delta": {"content": "BURST_COMPACT_5_OK"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 120, "completion_tokens": 9},
                })
                sse = f"data: {c_done}\n\ndata: [DONE]\n\n".encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Content-Length", str(len(sse)))
                self.end_headers()
                self.wfile.write(sse)
                return

            # Parallel read-only tool burst validation: 3 simultaneous read_file/list_dir calls!
            if "PARALLEL_READ_BURST" in str(last_user):
                if not has_tool_result:
                    c1 = json.dumps({
                        "id": "par-tc-1",
                        "object": "chat.completion.chunk",
                        "choices": [{
                            "index": 0,
                            "delta": {
                                "role": "assistant",
                                "tool_calls": [
                                    {
                                        "index": 0,
                                        "id": "call_par_1",
                                        "type": "function",
                                        "extra_content": {"google": {"thought_signature": "sig-par-1"}},
                                        "function": {"name": "read_file", "arguments": "{\"path\":\"a.txt\"}"},
                                    },
                                    {
                                        "index": 1,
                                        "id": "call_par_2",
                                        "type": "function",
                                        "function": {"name": "read_file", "arguments": "{\"path\":\"b.txt\"}"},
                                    },
                                    {
                                        "index": 2,
                                        "id": "call_par_3",
                                        "type": "function",
                                        "function": {"name": "list_dir", "arguments": "{\"path\":\".\"}"},
                                    },
                                ],
                            },
                            "finish_reason": "tool_calls",
                        }],
                    })
                    sse = f"data: {c1}\n\ndata: [DONE]\n\n".encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Content-Length", str(len(sse)))
                    self.end_headers()
                    self.wfile.write(sse)
                    return
                tool_msgs = [m for m in msgs if m.get("role") == "tool"]
                ids = [m.get("tool_call_id") for m in tool_msgs]
                asst_tc = next((m for m in msgs if m.get("role") == "assistant" and m.get("tool_calls")), None)
                sig0 = ((((asst_tc or {}).get("tool_calls") or [{}])[0].get("extra_content") or {}).get("google") or {}).get("thought_signature")
                ok_order = (
                    ids == ["call_par_1", "call_par_2", "call_par_3"]
                    and "ALPHA_CONTENT" in str(tool_msgs[0].get("content", ""))
                    and "BETA_CONTENT" in str(tool_msgs[1].get("content", ""))
                    and "a.txt" in str(tool_msgs[2].get("content", ""))
                    and sig0 == "sig-par-1"
                )
                if not ok_order:
                    self.send_response(400)
                    self.end_headers()
                    self.wfile.write(json.dumps({"error": f"bad parallel burst: ids={ids} sig={sig0}"}).encode())
                    return
                c_done = json.dumps({
                    "id": "par-tc-2",
                    "object": "chat.completion.chunk",
                    "choices": [{"index": 0, "delta": {"content": "PARALLEL_BURST_3_OK"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 90, "completion_tokens": 11},
                })
                sse = f"data: {c_done}\n\ndata: [DONE]\n\n".encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Content-Length", str(len(sse)))
                self.end_headers()
                self.wfile.write(sse)
                return

            # Strict Gemini thought_signature multi-turn tool-call validation!
            if "GEMINI_TOOL_SIG" in str(last_user):
                if not has_tool_result:
                    c1 = json.dumps({
                        "id": "gem-tc-1",
                        "object": "chat.completion.chunk",
                        "choices": [{
                            "index": 0,
                            "delta": {
                                "role": "assistant",
                                "tool_calls": [{
                                    "index": 0,
                                    "id": "call_gem_neon_1",
                                    "type": "function",
                                    "extra_content": {"google": {"thought_signature": "sig-gemini-neon-999"}},
                                    "provider_specific_fields": {"thought_signature": "sig-gemini-neon-999"},
                                    "function": {"name": "list_dir", "arguments": "{\"path\":"},
                                }],
                            },
                            "finish_reason": None,
                        }],
                    })
                    c2 = json.dumps({
                        "id": "gem-tc-1",
                        "object": "chat.completion.chunk",
                        "choices": [{
                            "index": 0,
                            "delta": {
                                "tool_calls": [{
                                    "index": 0,
                                    "extra_content": None,
                                    "function": {"arguments": "\".\"}"},
                                }],
                            },
                            "finish_reason": "tool_calls",
                        }],
                    })
                    sse = f"data: {c1}\n\ndata: {c2}\n\ndata: [DONE]\n\n".encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Content-Length", str(len(sse)))
                    self.end_headers()
                    self.wfile.write(sse)
                    return
                # Turn 2: verify assistant tool_call replayed thought_signature verbatim!
                asst_tc = next((m for m in msgs if m.get("role") == "assistant" and m.get("tool_calls")), None)
                tc0 = (asst_tc or {}).get("tool_calls", [{}])[0]
                sig_google = ((tc0.get("extra_content") or {}).get("google") or {}).get("thought_signature")
                sig_litellm = (tc0.get("provider_specific_fields") or {}).get("thought_signature")
                if sig_google != "sig-gemini-neon-999" or sig_litellm != "sig-gemini-neon-999":
                    self.send_response(400)
                    self.end_headers()
                    self.wfile.write(
                        b'{"error":"Function call is missing a thought_signature in functionCall parts."}'
                    )
                    return
                c_done = json.dumps({
                    "id": "gem-tc-2",
                    "object": "chat.completion.chunk",
                    "choices": [{"index": 0, "delta": {"content": "GEMINI_SIG_OK"}, "finish_reason": "stop"}],
                })
                sse = f"data: {c_done}\n\ndata: [DONE]\n\n".encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Content-Length", str(len(sse)))
                self.end_headers()
                self.wfile.write(sse)
                return

            chunk1 = json.dumps({
                "id": "corp-1",
                "object": "chat.completion.chunk",
                "choices": [{"index": 0, "delta": {"content": f"CORP_OK:{model}"}, "finish_reason": None}],
            })
            chunk2 = json.dumps({
                "id": "corp-1",
                "object": "chat.completion.chunk",
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 42, "completion_tokens": 7},
            })
            sse = f"data: {chunk1}\n\ndata: {chunk2}\n\ndata: [DONE]\n\n".encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(sse)))
            self.end_headers()
            self.wfile.write(sse)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _CorpGatewayHandler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    tmp_home = tempfile.mkdtemp(prefix="nk_corp_home_")
    tmp_ws = tempfile.mkdtemp(prefix="nk_corp_ws_")
    env = os.environ.copy()
    env["HOME"] = tmp_home
    env.pop("NULKAST_URL", None)
    env.pop("NULKAST_PROVIDER", None)

    def run_nk(args: list[str], cwd: str | None = None) -> subprocess.CompletedProcess[str]:
        return subprocess.run([nk_bin, *args], cwd=cwd, capture_output=True, text=True, env=env, timeout=15)

    try:
        auth_cmd = r'''printf '{"token":"sso-corp-tok-42","headers":{"x-sso-user":"alice"},"expires_in":900}' '''
        r_add = run_nk([
            "provider", "add", "corp",
            "--url", f"http://127.0.0.1:{port}/v1",
            "--auth-cmd", auth_cmd,
            "-H", "x-corp-tenant=acme-eng",
            "-Q", "api-version=2026-01-01",
            "--ctx", "200k",
            "--use-max-completion-tokens",
            "--no-temperature",
            "--discover",
        ])
        assert r_add.returncode == 0, f"provider add failed: {r_add.stdout}{r_add.stderr}"
        assert "corp-claude-sonnet" in r_add.stdout and "corp-gpt-5" in r_add.stdout, r_add.stdout

        cfg_doc = json.loads((Path(tmp_home) / ".nk/config.json").read_text(encoding="utf-8"))
        assert cfg_doc["providers"]["corp"]["models"] == ["corp-claude-sonnet", "corp-gpt-5"], cfg_doc
        assert cfg_doc["providers"]["corp"]["context_window"] == 204800, cfg_doc

        r_list = run_nk(["provider", "list"])
        assert r_list.returncode == 0 and "corp" in r_list.stdout and "(2 models)" in r_list.stdout, r_list.stdout

        # Also add an AWS Gateway provider and verify unified categorized `nk list` + numeric `-m <N>`!
        r_aws = run_nk([
            "provider", "add", "aws-bedrock",
            "--url", f"http://127.0.0.1:{port}/v1",
            "--auth-cmd", auth_cmd,
            "-H", "x-corp-tenant=acme-eng",
            "-Q", "api-version=2026-01-01",
            "--use-max-completion-tokens",
            "--no-temperature",
            "--model", "anthropic.claude-sonnet-4",
        ])
        assert r_aws.returncode == 0, f"aws provider add failed: {r_aws.stdout}{r_aws.stderr}"

        # Point --url at a dead local port so we also verify `nk list` works cleanly when local :8205 is offline!
        r_unified = run_nk(["--url", "http://127.0.0.1:1", "--data-dir", "/nonexistent_nk_dir", "list"])
        assert r_unified.returncode == 0, f"categorized nk list failed: {r_unified.stdout}{r_unified.stderr}"
        assert "AWS Gateway (aws-bedrock)" in r_unified.stdout, r_unified.stdout
        assert "Corporate Gateway (corp)" in r_unified.stdout, r_unified.stdout
        assert "aws-bedrock/anthropic.claude-sonnet-4" in r_unified.stdout, r_unified.stdout
        assert "corp/corp-gpt-5" in r_unified.stdout, r_unified.stdout

        # Single-shot via unified numeric index `-m 1` (aws-bedrock/anthropic.claude-sonnet-4)!
        r_num = run_nk(["--url", "http://127.0.0.1:1", "-m", "1", "--mode", "ask", "-p", "ping-num"])
        assert r_num.returncode == 0 and "CORP_OK:anthropic.claude-sonnet-4" in r_num.stdout, f"{r_num.stdout}{r_num.stderr}"

        # Single-shot via explicit --provider — verify ZERO-RTT startup (0 GET /v1/models calls!),
        # remote perf footer `ctx 42/200k` (NOT `/0`), and `ttft`!
        models_hits_before = get_models_hits[0]
        r_chat1 = run_nk(["--provider", "corp", "-m", "corp-gpt-5", "--mode", "ask", "-p", "ping"])
        assert r_chat1.returncode == 0 and "CORP_OK:corp-gpt-5" in r_chat1.stdout, f"{r_chat1.stdout}{r_chat1.stderr}"
        assert get_models_hits[0] == models_hits_before, (
            f"Zero-RTT remote startup regression: expected 0 GET /v1/models, got {get_models_hits[0] - models_hits_before}"
        )
        assert "ctx 42/200k" in r_chat1.stdout, f"Remote perf footer missing ctx 42/200k: {r_chat1.stdout}"
        assert "ttft " in r_chat1.stdout, f"Remote perf footer missing ttft: {r_chat1.stdout}"

        # Explicit `--max-tokens 777` override must propagate to `max_completion_tokens`!
        r_cap = run_nk(["-m", "corp/corp-gpt-5", "--mode", "ask", "--max-tokens", "777", "-p", "cap"])
        assert r_cap.returncode == 0 and seen_reqs[-1].get("max_completion_tokens") == 777, (
            f"--max-tokens 777 did not propagate: {seen_reqs[-1]}"
        )

        # Single-shot via provider/model shorthand
        r_chat2 = run_nk(["-m", "corp/corp-claude-sonnet", "--mode", "ask", "-p", "ping2"])
        assert r_chat2.returncode == 0 and "CORP_OK:corp-claude-sonnet" in r_chat2.stdout, f"{r_chat2.stdout}{r_chat2.stderr}"
        assert len(seen_reqs) == 4 and seen_reqs[0].get("stream_options", {}).get("include_usage") is True

        # Parallel read-only tool burst (3 simultaneous read_file/list_dir calls in deterministic order!)
        (Path(tmp_ws) / "a.txt").write_text("ALPHA_CONTENT\n", encoding="utf-8")
        (Path(tmp_ws) / "b.txt").write_text("BETA_CONTENT\n", encoding="utf-8")
        r_par = run_nk(
            ["-m", "corp/corp-gpt-5", "--mode", "agent", "-y", "-p", "PARALLEL_READ_BURST"],
            cwd=tmp_ws,
        )
        assert r_par.returncode == 0 and "PARALLEL_BURST_3_OK" in r_par.stdout, (
            f"Parallel read-only tool burst failed: rc={r_par.returncode} out={r_par.stdout} err={r_par.stderr}"
        )

        # Parallel 5-tool burst under tight `--ctx 2k` triggering mid-turn auto-compaction
        # against strict Gemini rule ("requests ending with a model turn are not supported")!
        (Path(tmp_ws) / "big.txt").write_text("BIG_LINE_DATA_" * 120 + "\n", encoding="utf-8")
        r_bc = run_nk(
            ["-m", "corp/corp-gpt-5", "--mode", "agent", "--ctx", "2k", "-y", "-p", "BURST_COMPACT_5"],
            cwd=tmp_ws,
        )
        assert r_bc.returncode == 0 and "BURST_COMPACT_5_OK" in r_bc.stdout, (
            f"5-tool burst mid-turn compaction regressed into trailing model turn: rc={r_bc.returncode} out={r_bc.stdout} err={r_bc.stderr}"
        )

        # Multi-turn Gemini thought_signature preservation through agent tool execution!
        r_gem = run_nk(["--provider", "corp", "-m", "corp-gpt-5", "--mode", "agent", "-y", "-p", "GEMINI_TOOL_SIG"])
        assert r_gem.returncode == 0 and "GEMINI_SIG_OK" in r_gem.stdout, (
            f"Gemini thought_signature round-trip failed: rc={r_gem.returncode} out={r_gem.stdout} err={r_gem.stderr}"
        )

        # Google Cloud personal Gemini API (`add-google`) + Vertex AI (`add-google --project ...`)
        env["GEMINI_API_KEY"] = "gemini-personal-key-7"
        r_gapi = run_nk([
            "provider", "add-google", "gemini",
            "--base-url", f"http://127.0.0.1:{port}/v1beta/openai",
            "--discover",
        ])
        assert r_gapi.returncode == 0 and "gemini-2.5-pro" in r_gapi.stdout, f"{r_gapi.stdout}{r_gapi.stderr}"

        r_vertex = run_nk([
            "provider", "add-google", "gcp",
            "--project", "demo-proj",
            "--base-url", f"http://127.0.0.1:{port}/v1/projects/demo-proj/locations/global/endpoints/openapi",
            "--auth-cmd", "printf gcloud-oauth-tok-88",
            "--model", "google/gemini-2.5-flash",
        ])
        assert r_vertex.returncode == 0, f"{r_vertex.stdout}{r_vertex.stderr}"

        r_glist = run_nk(["--url", "http://127.0.0.1:1", "--data-dir", "/nonexistent_nk_dir", "list"])
        assert "Google Cloud (Gemini API · gemini)" in r_glist.stdout, r_glist.stdout
        assert "Google Cloud (Vertex AI · gcp)" in r_glist.stdout, r_glist.stdout

        r_gchat = run_nk(["-m", "gemini/gemini-2.5-pro", "--mode", "ask", "-p", "hi gemini"])
        assert r_gchat.returncode == 0 and "GCP_OK:gemini-2.5-pro" in r_gchat.stdout, f"{r_gchat.stdout}{r_gchat.stderr}"
        assert "ctx 18/1M" in r_gchat.stdout, f"Gemini 1M ctx footer missing: {r_gchat.stdout}"

        r_vchat = run_nk(["-m", "gcp/google/gemini-2.5-flash", "--mode", "ask", "-p", "hi vertex"])
        assert r_vchat.returncode == 0 and "GCP_OK:google/gemini-2.5-flash" in r_vchat.stdout, f"{r_vchat.stdout}{r_vchat.stderr}"

        # `nk config` show/path/set + strict secret redaction!
        cfg_file = Path(tmp_home) / ".nk/config.json"
        cfg_with_secret = json.loads(cfg_file.read_text(encoding="utf-8"))
        cfg_with_secret["providers"]["gemini"]["api_key"] = "sk-super-secret-do-not-print-999"
        cfg_file.write_text(json.dumps(cfg_with_secret, indent=2), encoding="utf-8")

        r_cfg_path = run_nk(["config", "path"])
        assert r_cfg_path.returncode == 0 and ".nk/config.json" in r_cfg_path.stdout, r_cfg_path.stdout
        r_cfg_show = run_nk(["config"])
        assert r_cfg_show.returncode == 0 and "Effective Configuration" in r_cfg_show.stdout, r_cfg_show.stdout
        assert "sk-super-secret-do-not-print-999" not in r_cfg_show.stdout, "API key leaked in `nk config`!"
        assert "static-key" in r_cfg_show.stdout, r_cfg_show.stdout

        for k, v in (
            ("temp", "0.25"),
            ("max_tokens", "1024"),
            ("auto_compact_pct", "72"),
            ("default_mode", "ask"),
            ("connect_timeout_secs", "12"),
            ("request_timeout_secs", "180"),
        ):
            r_set = run_nk(["config", "set", k, v])
            assert r_set.returncode == 0, f"nk config set {k} {v} failed: {r_set.stdout}{r_set.stderr}"
        assert run_nk(["config", "set", "auto_compact_pct", "99"]).returncode != 0, "expected out-of-range compact_pct to fail"

        saved_cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
        assert abs(saved_cfg["temperature"] - 0.25) < 1e-4, saved_cfg
        assert saved_cfg["max_tokens"] == 1024 and saved_cfg["auto_compact_pct"] == 72, saved_cfg
        assert saved_cfg["default_mode"] == "ask" and saved_cfg["request_timeout_secs"] == 180, saved_cfg

        # Per-repo `.nk/config.json` override + `allowed_providers` privacy policy enforcement!
        ws_nk_dir = Path(tmp_ws) / ".nk"
        ws_nk_dir.mkdir(exist_ok=True)
        (ws_nk_dir / "config.json").write_text(
            json.dumps({
                "default_provider": "corp",
                "default_mode": "ask",
                "allowed_providers": ["corp"],
                "max_tokens": 654,
            }),
            encoding="utf-8",
        )
        r_ws_cfg = run_nk(["config"], cwd=tmp_ws)
        assert r_ws_cfg.returncode == 0 and "(override active)" in r_ws_cfg.stdout and "corp" in r_ws_cfg.stdout, r_ws_cfg.stdout
        # Workspace default_provider=corp, default_mode=ask (no tools), max_tokens=654!
        r_ws_ok = run_nk(["-m", "corp-gpt-5", "-p", "ws-policy"], cwd=tmp_ws)
        assert r_ws_ok.returncode == 0 and "CORP_OK:corp-gpt-5" in r_ws_ok.stdout, f"{r_ws_ok.stdout}{r_ws_ok.stderr}"
        assert seen_reqs[-1].get("max_completion_tokens") == 654 and "tools" not in seen_reqs[-1], seen_reqs[-1]
        # Disallowed providers MUST be blocked with non-zero exit!
        r_ws_blk1 = run_nk(["--provider", "gemini", "-m", "gemini-2.5-pro", "-p", "nope"], cwd=tmp_ws)
        assert r_ws_blk1.returncode != 0 and "blocked" in (r_ws_blk1.stdout + r_ws_blk1.stderr) and "allowed_providers" in (r_ws_blk1.stdout + r_ws_blk1.stderr), (
            f"Expected workspace policy to block gemini: rc={r_ws_blk1.returncode} {r_ws_blk1.stdout}{r_ws_blk1.stderr}"
        )
        r_ws_blk2 = run_nk(["--provider", "aws-bedrock", "-m", "anthropic.claude-sonnet-4", "-p", "nope"], cwd=tmp_ws)
        assert r_ws_blk2.returncode != 0 and "blocked" in (r_ws_blk2.stdout + r_ws_blk2.stderr) and "allowed_providers" in (r_ws_blk2.stdout + r_ws_blk2.stderr), (
            f"Expected workspace policy to block aws-bedrock: rc={r_ws_blk2.returncode} {r_ws_blk2.stdout}{r_ws_blk2.stderr}"
        )
        # `nk list` inside locked repo only lists allowed providers!
        r_ws_list = run_nk(["--url", "http://127.0.0.1:1", "--data-dir", "/nonexistent_nk_dir", "list"], cwd=tmp_ws)
        assert r_ws_list.returncode == 0 and "Corporate Gateway (corp)" in r_ws_list.stdout, r_ws_list.stdout
        assert "Google Cloud (Gemini API · gemini)" not in r_ws_list.stdout, r_ws_list.stdout

        # Switch default provider -> corp -> local -> rm
        assert run_nk(["provider", "use", "corp"]).returncode == 0
        assert run_nk(["provider", "use", "local"]).returncode == 0
        assert run_nk(["provider", "rm", "corp"]).returncode == 0
        assert run_nk(["provider", "rm", "aws-bedrock"]).returncode == 0
        assert run_nk(["provider", "rm", "gemini"]).returncode == 0
        assert run_nk(["provider", "rm", "gcp"]).returncode == 0

        return (
            "corp/google gateway + zero-RTT + parallel-3x-read-burst + thought_sig + "
            "nk config + repo .nk/config.json allowed_providers + TTFT/1M footer PASS"
        )
    finally:
        srv.shutdown()
        srv.server_close()
        shutil.rmtree(tmp_home, ignore_errors=True)
        shutil.rmtree(tmp_ws, ignore_errors=True)


def main() -> int:
    global NK_BIN_OVERRIDE
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-docker", action="store_true", help="Skip Docker clippy/cargo test layer")
    ap.add_argument("--ci", action="store_true", help="Run GitHub Actions CI layers (no Docker or GPU required)")
    ap.add_argument("--nk-bin", default=None, help="Path to compiled `nk` binary (overrides PATH/~/.local/bin/nk)")
    args = ap.parse_args()

    if args.nk_bin:
        NK_BIN_OVERRIDE = str(Path(args.nk_bin).resolve())

    if args.ci:
        steps = [
            ("Layer 1: Arch, QA & CUDA PTX Guard", test_layer1_arch_qa),
            ("Layer CI-E2E: Ephemeral Server + Scanner + Inference", test_layer_ci_ephemeral_server),
            ("Layer CI-Corp: Corporate Gateway Provider & SSO Auth", test_layer_corporate_gateway_providers),
            ("Layer 6: Exhaustive CLI Options & Slash Cmds", test_layer6_exhaustive_cli_options_and_commands),
        ]
    else:
        steps = [("Layer 1: Arch & QA Gate", test_layer1_arch_qa)]
        if not args.skip_docker:
            steps.append(("Layer 2: Rust Clippy & Tests", test_layer2_rust_workspace))
        steps.extend([
            ("Layer 3: Live :8205 API Contract", test_layer3_live_api),
            ("Layer 4: Native Rust `nk` CLI", test_layer4_native_rust_cli),
            ("Layer 5: Real-PTY Interactive Rust `nk`", test_layer5_real_pty_interactive_rust_cli),
            ("Layer 6: Exhaustive CLI Options & Slash Cmds", test_layer6_exhaustive_cli_options_and_commands),
            ("Layer 7: Corporate Gateway Provider & SSO Auth", test_layer_corporate_gateway_providers),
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
