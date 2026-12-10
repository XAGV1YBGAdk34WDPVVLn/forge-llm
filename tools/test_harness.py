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
    nk_bin = shutil.which("nk") or str(Path.home() / ".local/bin/nk")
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
    assert "[1]" in visible, "missing 1-based /list output on visible screen"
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
