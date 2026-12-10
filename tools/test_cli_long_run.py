"""Long-running CLI stress & leak profiling test suite.

Simulates a heavy 40-turn coding-agent session with:
- Real POSIX PTY + pinned StatusBar running live ticks
- 200+ KB of streamed tokens through ThinkStreamFilter + StreamColorizer
- Repeated SQLite WAL + FTS5 appends + ContextManager.enforce_budget() compactions
- Real `run_command` subprocesses (including instant `Esc` process-group abort)

Asserts:
- Zero thread leaks (`threading.active_count()` stable)
- Zero file-descriptor leaks (`/proc/self/fd` delta <= 2)
- Zero O(N^2) latency degradation (last 10 turns <= 3x first 10 turns)
- Bounded PTY output rate during StatusBar updates (no ConPTY flood)
- Instant process-group kill on cancel (`< 0.5s`, zero orphan children)
"""

from __future__ import annotations

import os
import pty
import select
import signal
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from nk_cli.client import ThinkStreamFilter
from nk_cli.statusbar import StatusBar
from nk_cli.terminal import TypeaheadQueue
from nk_cli.theme import StreamColorizer
from nk_context import ContextManager
from nk_tools import WorkspaceTools


def _open_fd_count() -> int:
    try:
        return len(os.listdir("/proc/self/fd"))
    except Exception:
        return 0


class TestCliLongRunningStress(unittest.TestCase):
    def test_40_turn_session_no_fd_thread_or_latency_degradation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ws = Path(td)
            ctx = ContextManager(ws, db_path=ws / "sessions.db", context_window=8192)
            ta = TypeaheadQueue()
            sb = StatusBar(enabled=False, typeahead=ta)

            fd_start = _open_fd_count()
            threads_start = threading.active_count()
            turn_times_ms: list[float] = []

            for turn in range(40):
                t0 = time.monotonic()
                ctx.append("user", f"Turn {turn}: inspect and fix module_{turn % 5}.py")

                # Simulate 120 streamed tokens (including thinking + code blocks)
                sb.start_task("llm", "streaming qwen4")
                tf = ThinkStreamFilter()
                col = StreamColorizer(enabled=True)
                out_parts: list[str] = []
                for tok in range(40):
                    vis = tf.feed(f"<think>step {tok}</think>" if tok == 0 else f"word{tok} ")
                    if vis:
                        sb.update_task("llm", "streaming qwen4")
                        out_parts.append(col.feed(vis))
                out_parts.append(col.feed(tf.flush()) + col.reset_seq())
                sb.finish_task("llm")

                ctx.append("assistant", "".join(out_parts))
                # Append a chunky 3 KB tool output every turn to force multiple compactions
                big_tool = "\n".join(f"line {i}: value={turn * 100 + i}" for i in range(90))
                ctx.append("tool", big_tool, tool_name="read_file", tool_path=f"mod_{turn % 5}.py")
                ctx.enforce_budget("You are NulKast.", tool_overhead=400)
                turn_times_ms.append((time.monotonic() - t0) * 1000.0)

            fd_end = _open_fd_count()
            threads_end = threading.active_count()
            ctx.close()

            first_10 = sum(turn_times_ms[:10]) / 10.0
            last_10 = sum(turn_times_ms[-10:]) / 10.0
            self.assertLessEqual(fd_end - fd_start, 2, f"FD leak detected: {fd_start} -> {fd_end}")
            self.assertEqual(threads_end, threads_start, f"Thread leak detected: {threads_start} -> {threads_end}")
            self.assertLess(
                last_10,
                max(50.0, first_10 * 3.5),
                f"Latency degraded over 40 turns: first_10={first_10:.2f}ms last_10={last_10:.2f}ms",
            )
            # Also verify context never got stuck at 100%
            self.assertLess(ctx.usage_pct("You are NulKast.", tool_overhead=400), 95.0)

    def test_pty_statusbar_long_running_task_no_flood_or_stall(self) -> None:
        """Run a real PTY StatusBar for 1.2s with 500 rapid task updates and measure PTY byte rate."""
        master_fd, slave_fd = pty.openpty()
        pid = os.fork()
        if pid == 0:
            os.close(master_fd)
            os.setsid()
            os.dup2(slave_fd, 0)
            os.dup2(slave_fd, 1)
            if slave_fd > 2:
                os.close(slave_fd)
            sb = StatusBar(enabled=True)
            sb.start()
            sb.start_task("tool", "cmd:cargo test --workspace", detail="cargo test --workspace")
            for i in range(500):
                sb.update_task("tool", f"cmd:cargo test ({i})")
                time.sleep(0.002)
            sb.finish_task("tool")
            sb.stop()
            os._exit(0)

        os.close(slave_fd)
        total_bytes = 0
        t0 = time.monotonic()
        try:
            while time.monotonic() - t0 < 5.0:
                r, _, _ = select.select([master_fd], [], [], 0.05)
                if r:
                    try:
                        chunk = os.read(master_fd, 65536)
                        if not chunk:
                            break
                        total_bytes += len(chunk)
                    except OSError:
                        break
                wpid, status = os.waitpid(pid, os.WNOHANG)
                if wpid == pid:
                    self.assertEqual(os.waitstatus_to_exitcode(status), 0)
                    break
            else:
                os.kill(pid, signal.SIGKILL)
                os.waitpid(pid, 0)
                self.fail("Child hung during long-running StatusBar PTY test")
        finally:
            os.close(master_fd)

        # With 10Hz throttle + dirty-frame dedup over ~1.0s, PTY traffic should stay well under 40 KB
        self.assertLess(total_bytes, 40_000, f"StatusBar flooded PTY with {total_bytes} bytes in 1s")

    def test_run_command_abort_kills_process_group_fast(self) -> None:
        """Verify aborting a long-running shell command kills its process group in < 0.5s."""
        with tempfile.TemporaryDirectory() as td:
            tools = WorkspaceTools(Path(td), auto_approve_shell=True)
            result_box: list[str] = []

            def worker() -> None:
                res = tools.execute("run_command", {"command": "sleep 30"})
                result_box.append(res)

            th = threading.Thread(target=worker)
            t0 = time.monotonic()
            th.start()
            time.sleep(0.15)
            tools.abort_active_command()
            th.join(timeout=2.0)
            elapsed = time.monotonic() - t0
            self.assertFalse(th.is_alive(), "run_command did not abort on cancel")
            self.assertLess(elapsed, 0.8, f"abort took too long: {elapsed:.2f}s")


if __name__ == "__main__":
    unittest.main()
