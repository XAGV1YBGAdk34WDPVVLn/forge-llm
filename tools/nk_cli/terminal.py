"""Terminal input handling: readline ANSI wrapping, multi-line input, and Esc/Ctrl-C cancellation."""

from __future__ import annotations

import os
import re
import select
import sys
import threading

from .config import C_DIM, C_RESET

try:
    import termios
except ImportError:
    termios = None  # type: ignore[assignment]

_ANSI_SGR_RE = re.compile(r"\x1b\[[0-9;]*m")


def rl_prompt(prompt: str) -> str:
    """Wrap ANSI escape sequences in RL_PROMPT_START/END_IGNORE (\\001/\\002) so GNU readline
    computes exact visible column width and wraps long lines cleanly onto subsequent rows."""
    if not prompt or "\x1b[" not in prompt:
        return prompt
    return _ANSI_SGR_RE.sub(lambda m: f"\x01{m.group(0)}\x02", prompt)


def read_multiline_input(prompt: str, input_fn=input) -> str:
    """Read a user prompt with proper readline line-wrapping and multi-line support.

    Supports:
    - Natural terminal wrapping for long single prompts (via `rl_prompt` width markers)
    - Trailing `\\` line continuation (`... ` prompt)
    - Triple-quoted `\"\"\"` multi-line blocks (type or paste multiple lines, end with `\"\"\"`)
    """
    cont_prompt = rl_prompt(f"{C_DIM}... {C_RESET}")
    first = input_fn(rl_prompt(prompt))
    stripped = first.strip()

    if stripped.startswith('"""'):
        after = stripped[3:]
        if after.endswith('"""') and len(after) >= 3:
            return after[:-3].strip()
        lines: list[str] = [after] if after else []
        while True:
            nxt = input_fn(cont_prompt)
            if nxt.strip().endswith('"""'):
                tail = nxt.rstrip()[:-3]
                if tail:
                    lines.append(tail)
                break
            lines.append(nxt)
        return "\n".join(lines).strip()

    lines = [first]
    while lines[-1].rstrip().endswith("\\") and not lines[-1].rstrip().endswith("\\\\"):
        lines[-1] = lines[-1].rstrip()[:-1]
        lines.append(input_fn(cont_prompt))
    return "\n".join(lines).strip()


class TurnCancelled(Exception):
    """Raised when the user presses Esc or Ctrl-C to stop the current turn."""


class EscCancelMonitor:
    """Watches TTY stdin for bare `Esc` presses during streaming/prefill without breaking Ctrl-C."""

    def __init__(self, on_cancel=None) -> None:
        self.cancelled = threading.Event()
        self._stop = threading.Event()
        self._on_cancel = on_cancel
        self._orig_attrs = None
        self._fd: int | None = None
        self._thread: threading.Thread | None = None

    def __enter__(self) -> "EscCancelMonitor":
        if termios is None or not sys.stdin.isatty():
            return self
        try:
            self._fd = sys.stdin.fileno()
            self._orig_attrs = termios.tcgetattr(self._fd)
            new_attrs = termios.tcgetattr(self._fd)
            # Disable canonical line buffering & echo, keep ISIG so Ctrl-C raises KeyboardInterrupt.
            new_attrs[3] &= ~(termios.ICANON | termios.ECHO)
            new_attrs[6][termios.VMIN] = 0
            new_attrs[6][termios.VTIME] = 0
            termios.tcsetattr(self._fd, termios.TCSADRAIN, new_attrs)
            self._thread = threading.Thread(target=self._watch, daemon=True)
            self._thread.start()
        except Exception:
            self._orig_attrs = None
            self._fd = None
        return self

    def _watch(self) -> None:
        fd = self._fd
        if fd is None:
            return
        while not self._stop.is_set():
            try:
                ready, _, _ = select.select([fd], [], [], 0.05)
            except Exception:
                break
            if not ready:
                continue
            try:
                ch = os.read(fd, 1)
            except OSError:
                break
            if ch == b"\x1b":
                try:
                    more, _, _ = select.select([fd], [], [], 0.025)
                except Exception:
                    more = []
                if more:
                    try:
                        os.read(fd, 16)
                    except OSError:
                        pass
                    continue
                self.cancelled.set()
                if self._on_cancel is not None:
                    try:
                        self._on_cancel()
                    except Exception:
                        pass
                break

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=0.2)
        if self._fd is not None and self._orig_attrs is not None and termios is not None:
            try:
                termios.tcsetattr(self._fd, termios.TCSADRAIN, self._orig_attrs)
            except Exception:
                pass
