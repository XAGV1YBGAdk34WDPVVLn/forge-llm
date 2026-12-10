#!/usr/bin/env python3
"""Deterministic unit & real-PTY VT100 regression tests for the `nk` interactive CLI dock and streaming."""

from __future__ import annotations

import fcntl
import io
import os
import pty
import select
import struct
import sys
import termios
import time
import unittest
from pathlib import Path
from unittest.mock import patch

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from nk_cli import client as nk_client
from nk_cli.dock_input import wrap_input_buffer


class _VT100:
    """Minimal VT100 screen-buffer emulator (DECSTBM, CUP, EL, DECSC/DECRC, CR, LF)."""

    def __init__(self, rows: int, cols: int) -> None:
        self.rows = rows
        self.cols = cols
        self.grid = [[" "] * cols for _ in range(rows)]
        self.r = 0
        self.c = 0
        self.top = 0
        self.bot = rows - 1
        self.saved = (0, 0)

    def _scroll_up(self) -> None:
        for r in range(self.top, self.bot):
            self.grid[r] = self.grid[r + 1]
        self.grid[self.bot] = [" "] * self.cols

    def feed(self, data: str) -> None:
        i, n = 0, len(data)
        while i < n:
            ch = data[i]
            if ch == "\x1b":
                if i + 1 >= n:
                    break
                nxt = data[i + 1]
                if nxt == "7":
                    self.saved = (self.r, self.c)
                    i += 2
                    continue
                if nxt == "8":
                    self.r, self.c = self.saved
                    i += 2
                    continue
                if nxt == "[":
                    j = i + 2
                    while j < n and not (0x40 <= ord(data[j]) <= 0x7E):
                        j += 1
                    if j >= n:
                        break
                    params, cmd = data[i + 2 : j], data[j]
                    i = j + 1
                    if cmd in ("H", "f"):
                        parts = params.split(";") if params else []
                        rr = int(parts[0]) - 1 if len(parts) >= 1 and parts[0] else 0
                        cc = int(parts[1]) - 1 if len(parts) >= 2 and parts[1] else 0
                        self.r = max(0, min(self.rows - 1, rr))
                        self.c = max(0, min(self.cols - 1, cc))
                    elif cmd == "r":
                        if not params:
                            self.top, self.bot = 0, self.rows - 1
                        else:
                            parts = params.split(";")
                            self.top = max(0, int(parts[0]) - 1) if parts[0] else 0
                            self.bot = (
                                min(self.rows - 1, int(parts[1]) - 1)
                                if len(parts) > 1 and parts[1]
                                else self.rows - 1
                            )
                        self.r, self.c = 0, 0
                    elif cmd == "K":
                        mode = int(params) if params.isdigit() else 0
                        if mode == 2:
                            self.grid[self.r] = [" "] * self.cols
                        elif mode == 0:
                            for cc in range(self.c, self.cols):
                                self.grid[self.r][cc] = " "
                    continue
                i += 2
                continue
            elif ch == "\r":
                self.c = 0
            elif ch == "\n":
                if self.r == self.bot:
                    self._scroll_up()
                elif self.r < self.rows - 1:
                    self.r += 1
            elif ch >= " ":
                if self.c >= self.cols:
                    self.c = 0
                    if self.r == self.bot:
                        self._scroll_up()
                    elif self.r < self.rows - 1:
                        self.r += 1
                self.grid[self.r][self.c] = ch
                self.c += 1
            i += 1

    def line(self, row_1based: int) -> str:
        return "".join(self.grid[row_1based - 1]).rstrip()


class TestCliTerminal(unittest.TestCase):
    def test_wrap_input_buffer(self) -> None:
        vlines, r, c = wrap_input_buffer("hello", 5, 30, 5, 5)
        self.assertEqual(vlines, [("hello", True)])
        self.assertEqual((r, c), (0, 10))

        vlines, r, c = wrap_input_buffer("a" * 30, 30, 30, 5, 5)
        self.assertEqual(len(vlines), 2)
        self.assertEqual((r, c), (1, 11))

        vlines, r, c = wrap_input_buffer("line1\nline2", 11, 30, 5, 5)
        self.assertEqual(vlines, [("line1", True), ("line2", False)])
        self.assertEqual((r, c), (1, 10))

    def test_dock_expands_upward_without_clobbering_border_or_statusbar(self) -> None:
        rows, cols = 20, 50
        master_fd, slave_fd = pty.openpty()
        fcntl.ioctl(slave_fd, termios.TIOCSWINSZ, struct.pack("HHHH", rows, cols, 0, 0))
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
            from nk_cli.dock_input import read_dock_input
            from nk_cli.statusbar import StatusBar

            sb = StatusBar(enabled=True)
            sb.start()
            sb.set_idle_info("qwen4", "code", 12.0, verbose=False)
            print("Assistant: final answer line")
            sb.begin_input_prompt()
            res = read_dock_input("nk › ", 5, sb)
            sb.end_input_prompt(res)
            sb.stop()
            os._exit(0 if res == "first line\nsecond line" else 1)

        os.close(slave_fd)
        vt = _VT100(rows, cols)

        def drain(wait: float = 0.2) -> None:
            end = time.monotonic() + wait
            while time.monotonic() < end:
                r, _, _ = select.select([master_fd], [], [], 0.03)
                if not r:
                    continue
                try:
                    chunk = os.read(master_fd, 4096)
                    if not chunk:
                        break
                    vt.feed(chunk.decode("utf-8", errors="replace"))
                except OSError:
                    break

        try:
            drain(0.3)
            os.write(master_fd, ("A" * 44 + "B" * 44 + "C" * 12).encode())
            drain(0.25)
            self.assertTrue(vt.line(19).startswith("────────"))
            self.assertIn("ready", vt.line(20))
            self.assertTrue(vt.line(15).startswith("────────"))
            self.assertIn("AAAA", vt.line(16))
            self.assertIn("BBBB", vt.line(17))
            self.assertIn("CCCC", vt.line(18))

            os.write(master_fd, b"\x15first line\nsecond line")
            drain(0.2)
            self.assertTrue(vt.line(19).startswith("────────"))
            self.assertTrue(vt.line(16).startswith("────────"))
            self.assertIn("first line", vt.line(17))
            self.assertIn("second line", vt.line(18))

            os.write(master_fd, b"\r")
            drain(0.3)
        finally:
            _, status = os.waitpid(pid, 0)
            os.close(master_fd)
        self.assertTrue(os.WIFEXITED(status) and os.WEXITSTATUS(status) == 0)

    def test_tool_call_status_never_overwrites_last_response_line(self) -> None:
        class _FakeResp:
            def __init__(self, lines: list[str]) -> None:
                self._lines = [ln.encode("utf-8") for ln in lines]

            def __enter__(self):
                return self

            def __exit__(self, *a):
                pass

            def __iter__(self):
                return iter(self._lines)

        class _DummySB:
            def __init__(self, enabled: bool) -> None:
                self.enabled = enabled

            def start_task(self, *a) -> None:
                pass

            def update_task(self, *a) -> None:
                pass

            def finish_task(self, *a) -> None:
                pass

        sse_lines = [
            'data: {"nk_status":{"phase":"prefill","done":10,"total":10,"tok_s":100.0}}\n',
            'data: {"choices":[{"delta":{"content":"Let me inspect main.rs"}}]}\n',
            'data: {"nk_status":{"phase":"tool_call","tokens":14}}\n',
            'data: {"choices":[{"delta":{"tool_calls":[{"function":{"name":"read_file","arguments":"{\\"path\\":\\"main.rs\\"}"}}]},"finish_reason":"tool_calls"}]}\n',
            "data: [DONE]\n",
        ]

        for sb_enabled in (True, False):
            buf = io.StringIO()
            with patch("urllib.request.urlopen", return_value=_FakeResp(sse_lines)), patch.object(
                sys, "stdout", buf
            ):
                nk_client.stream_chat_completion(
                    "qwen4",
                    [{"role": "user", "content": "hi"}],
                    None,
                    100,
                    0.2,
                    statusbar=_DummySB(sb_enabled),
                    verbose=True,
                )
                print("⚙ Tool: read_file({'path': 'main.rs'})")
            vt = _VT100(10, 80)
            vt.feed(buf.getvalue())
            rendered = [vt.line(r) for r in range(1, 11) if vt.line(r)]
            idx_resp = next((i for i, ln in enumerate(rendered) if "Let me inspect main.rs" in ln), -1)
            idx_tool = next((i for i, ln in enumerate(rendered) if "⚙ Tool: read_file" in ln), -1)
            self.assertGreaterEqual(idx_resp, 0, f"Assistant line missing (sb={sb_enabled}): {rendered}")
            self.assertGreater(idx_tool, idx_resp, f"Tool line overwrote response (sb={sb_enabled}): {rendered}")

    def test_theme_colorizer_and_tool_categories(self) -> None:
        from nk_cli import theme

        col = theme.StreamColorizer(enabled=True)
        out = col.feed("# Title\nUse `foo()` now:\n```py\nx = 1\n```\ndone") + col.reset_seq()
        self.assertIn("Title", out)
        self.assertIn("`foo()`", out)
        self.assertIn("x = 1", out)
        self.assertIn("done", out)
        # Ensure tool category styles are distinct
        self.assertEqual(theme.tool_style("edit_file")[1], "✎")
        self.assertEqual(theme.tool_style("run_command")[1], "⚡")
        self.assertEqual(theme.tool_style("read_file")[1], "▸")
        self.assertIn("edit_file", theme.format_compact_tool("edit_file", {"path": "a.py"}, "OK"))
        self.assertIn("Error: boom", theme.format_compact_tool("run_command", {"command": "false"}, "Error: boom"))

    def test_typeahead_recall_steer_and_rich_statusbar(self) -> None:
        from nk_cli.statusbar import StatusBar
        from nk_cli.terminal import TypeaheadQueue

        ta = TypeaheadQueue()
        for ch in "first queued msg\n":
            ta.feed_char(ch)
        self.assertEqual(ta.queued_count(), 1)
        # Recall last queued prompt back into editable draft
        recalled = ta.recall_last_queued()
        self.assertEqual(recalled, "first queued msg")
        self.assertEqual(ta.queued_count(), 0)
        self.assertEqual(ta.peek_draft(), "first queued msg")
        # Edit draft and submit as live Alt-M steering
        ta.feed_char("!")
        steered = ta.submit_steer()
        self.assertEqual(steered, "first queued msg!")
        self.assertEqual(ta.steer_count(), 1)
        self.assertEqual(ta.pop_steer_all(), ["first queued msg!"])

        # Rich status bar command preview + expandable detail
        sb = StatusBar(enabled=False, typeahead=ta)
        sb.start_task("tool", "cmd:cargo test -p nk-model", detail="cargo test -p nk-model --nocapture")
        line = sb.format_line(120)
        self.assertIn("cmd:cargo test -p nk-model", line)
        details = sb.active_task_details()
        self.assertEqual(len(details), 1)
        self.assertIn("--nocapture", details[0][1])
        sb.finish_task("tool")

    def test_real_pty_esc_monitor_recall_alt_m_steer_and_ctrl_o(self) -> None:
        """Drive EscCancelMonitor over a real POSIX PTY with raw escape bytes."""
        master_fd, slave_fd = pty.openpty()
        pid = os.fork()
        if pid == 0:
            os.close(master_fd)
            os.setsid()
            fcntl.ioctl(slave_fd, termios.TIOCSCTTY, 0)
            os.dup2(slave_fd, 0)
            os.dup2(slave_fd, 1)
            if slave_fd > 2:
                os.close(slave_fd)
            from nk_cli.terminal import EscCancelMonitor, TypeaheadQueue

            ta = TypeaheadQueue()
            toggled = [0]

            with EscCancelMonitor(
                typeahead=ta,
                on_toggle_verbose=lambda: toggled.__setitem__(0, toggled[0] + 1),
            ) as mon:
                # Wait up to 2s for parent to drive all sequences ending with bare Esc
                deadline = time.monotonic() + 2.5
                while not mon.cancelled.is_set() and time.monotonic() < deadline:
                    time.sleep(0.02)
            steers = ta.pop_steer_all()
            ok = (
                steers == ["hello nk"]
                and ta.queued_count() == 0
                and toggled[0] == 1
                and mon.cancelled.is_set()
            )
            os._exit(0 if ok else 1)

        os.close(slave_fd)
        try:
            time.sleep(0.15)
            # 1. Type "hello world" + Enter -> queues it
            os.write(master_fd, b"hello world\r")
            time.sleep(0.08)
            # 2. Press Up arrow (\x1b[A) -> recalls "hello world" into draft
            os.write(master_fd, b"\x1b[A")
            time.sleep(0.08)
            # 3. Backspace 5 chars ("world") and type "nk" -> draft is "hello nk"
            os.write(master_fd, b"\x7f\x7f\x7f\x7f\x7fnk")
            time.sleep(0.08)
            # 4. Press Alt-M (\x1bm) -> submits "hello nk" as live steering (does NOT cancel!)
            os.write(master_fd, b"\x1bm")
            time.sleep(0.08)
            # 5. Press Ctrl-O (\x0f) -> toggles verbose
            os.write(master_fd, b"\x0f")
            time.sleep(0.08)
            # 6. Press bare Esc (\x1b) -> sets cancelled
            os.write(master_fd, b"\x1b")
            _, status = os.waitpid(pid, 0)
            self.assertEqual(os.waitstatus_to_exitcode(status), 0, "Real PTY EscCancelMonitor sequence failed")
        finally:
            os.close(master_fd)

    def test_think_stream_filter_zero_holdback_on_normal_sentences(self) -> None:
        from nk_cli.client import ThinkStreamFilter

        tf = ThinkStreamFilter()
        # Normal sentence ending in '.' MUST flush 100% immediately (zero chars held back before tool_call)
        self.assertEqual(tf.feed("Let me check the config file now."), "Let me check the config file now.")
        # Partial tag prefix '<th' IS held back, then suppressed once 'ink>' completes it
        self.assertEqual(tf.feed("Wait <th"), "Wait ")
        self.assertEqual(tf.feed("ink>hidden reasoning</think>Ready."), "Ready.")
        self.assertEqual(tf.flush(), "")

    def test_statusbar_throttling_and_context_connection_reuse(self) -> None:
        import tempfile
        from pathlib import Path
        from nk_cli.statusbar import StatusBar
        from nk_context import ContextManager

        # 1. Unchanged label update_task must be a 0-refresh no-op, and rapid changes throttled
        sb = StatusBar(enabled=False)
        refreshes = [0]
        sb.refresh = lambda: refreshes.__setitem__(0, refreshes[0] + 1)  # type: ignore[method-assign]
        sb.start_task("llm", "streaming qwen4")
        refreshes[0] = 0
        for _ in range(500):
            sb.update_task("llm", "streaming qwen4")
        self.assertEqual(refreshes[0], 0, "unchanged label must not trigger redraws")
        for i in range(100):
            sb.update_task("llm", f"thinking ({i} tok)")
        self.assertLessEqual(refreshes[0], 2, "rapid updates must be throttled")

        # 2. ContextManager reuses a single SQLite connection & never gets pinned at 100%
        with tempfile.TemporaryDirectory() as td:
            ctx = ContextManager(Path(td), db_path=Path(td) / "s.db", context_window=2048)
            c1 = ctx._conn()
            for i in range(25):
                ctx.append("user", f"turn {i}")
            c2 = ctx._conn()
            self.assertIs(c1, c2, "ContextManager must reuse single persistent SQLite connection")
            ctx.last_prompt_tokens = 2048
            res = ctx.enforce_budget("sys", tool_overhead=100)
            self.assertLess(res["tokens_after"], 1500, "enforce_budget must clear stale 100% last_prompt_tokens")
            ctx.close()


if __name__ == "__main__":
    unittest.main()
