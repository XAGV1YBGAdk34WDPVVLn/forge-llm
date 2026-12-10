"""Terminal input handling: readline ANSI wrapping, multi-line input, and Esc/Ctrl-C cancellation."""

from __future__ import annotations

import os
import re
import readline
import select
import sys
import threading
from collections import deque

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


class TypeaheadQueue:
    """Thread-safe keystroke buffer & FIFO follow-up queue captured while the LLM is working."""

    def __init__(self, on_change=None) -> None:
        self._lock = threading.Lock()
        self._draft: list[str] = []
        self._queued: deque[str] = deque()
        self._steer: deque[str] = deque()
        self._on_change = on_change

    def _notify(self) -> None:
        if self._on_change is not None:
            try:
                self._on_change()
            except Exception:
                pass

    def feed_char(self, ch: str) -> str | None:
        """Process one decoded character. Returns the queued line if Enter submitted one."""
        queued_line: str | None = None
        changed = False
        with self._lock:
            if ch in ("\r", "\n"):
                line = "".join(self._draft).strip()
                self._draft.clear()
                changed = True
                if line:
                    self._queued.append(line)
                    queued_line = line
            elif ch in ("\x7f", "\x08"):  # Backspace
                if self._draft:
                    self._draft.pop()
                    changed = True
            elif ch == "\x15":  # Ctrl-U clears current draft
                if self._draft:
                    self._draft.clear()
                    changed = True
            elif ch.isprintable() or ch == "\t":
                self._draft.append(" " if ch == "\t" else ch)
                changed = True
        if changed:
            self._notify()
        return queued_line

    def has_queued(self) -> bool:
        with self._lock:
            return bool(self._queued)

    def queued_count(self) -> int:
        with self._lock:
            return len(self._queued)

    def steer_count(self) -> int:
        with self._lock:
            return len(self._steer)

    def pop_queued(self) -> str | None:
        with self._lock:
            return self._queued.popleft() if self._queued else None

    def recall_last_queued(self) -> str | None:
        """Pop the most recently queued prompt back into the editable draft buffer."""
        recalled: str | None = None
        with self._lock:
            if not self._draft and self._queued:
                recalled = self._queued.pop()
                self._draft = list(recalled)
        if recalled is not None:
            self._notify()
        return recalled

    def submit_steer(self) -> str | None:
        """Send current draft (or oldest queued item) as a mid-turn steering message (Alt-M)."""
        msg: str | None = None
        with self._lock:
            draft = "".join(self._draft).strip()
            if draft:
                self._draft.clear()
                self._steer.append(draft)
                msg = draft
            elif self._queued:
                msg = self._queued.popleft()
                self._steer.append(msg)
        if msg is not None:
            self._notify()
        return msg

    def pop_steer_all(self) -> list[str]:
        items: list[str] = []
        with self._lock:
            while self._steer:
                items.append(self._steer.popleft())
        if items:
            self._notify()
        return items

    def take_draft(self) -> str:
        with self._lock:
            text = "".join(self._draft)
            self._draft.clear()
            return text

    def peek_draft(self) -> str:
        with self._lock:
            return "".join(self._draft)

    def clear_all(self) -> None:
        with self._lock:
            self._draft.clear()
            self._queued.clear()
            self._steer.clear()

    def status_suffix(self) -> str:
        """Compact status badge appended to live working indicators."""
        with self._lock:
            parts: list[str] = []
            if self._steer:
                parts.append(f"steer:{len(self._steer)}")
            if self._queued:
                parts.append(f"queued:{len(self._queued)}")
            if self._draft:
                d = "".join(self._draft)
                preview = d if len(d) <= 22 else ("…" + d[-21:])
                parts.append(f'typing:"{preview}"')
            return (" | " + " · ".join(parts)) if parts else ""


def read_multiline_input(prompt: str, input_fn=input, prefill: str = "") -> str:
    """Read a user prompt with proper readline line-wrapping, optional typeahead prefill, and multi-line support.

    Supports:
    - Natural terminal wrapping for long single prompts (via `rl_prompt` width markers)
    - Typeahead pre-fill via `readline.set_startup_hook`
    - Trailing `\\` line continuation (`... ` prompt)
    - Triple-quoted `\"\"\"` multi-line blocks (type or paste multiple lines, end with `\"\"\"`)
    """
    cont_prompt = rl_prompt(f"{C_DIM}... {C_RESET}")
    if prefill and input_fn is input:
        def _hook() -> None:
            readline.insert_text(prefill)
        readline.set_startup_hook(_hook)
    try:
        first = input_fn(rl_prompt(prompt))
    finally:
        if prefill and input_fn is input:
            readline.set_startup_hook(None)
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
    """Watches TTY stdin for bare `Esc` (cancel), `Ctrl-O` (live verbose toggle), and typeahead."""

    def __init__(self, on_cancel=None, typeahead: TypeaheadQueue | None = None, on_toggle_verbose=None) -> None:
        self.cancelled = threading.Event()
        self._stop = threading.Event()
        self._on_cancel = on_cancel
        self._typeahead = typeahead
        self._on_toggle_verbose = on_toggle_verbose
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
                    seq = b""
                    try:
                        seq = os.read(fd, 16)
                    except OSError:
                        pass
                    if self._typeahead is not None:
                        # Alt-M (\x1bm / \x1bM): inject mid-turn steering command without aborting tool
                        if seq in (b"m", b"M"):
                            self._typeahead.submit_steer()
                        # Up arrow (\x1b[A) or Alt-Up (\x1b[1;3A): recall last queued prompt to edit
                        elif seq in (b"[A", b"OA", b"[1;3A"):
                            self._typeahead.recall_last_queued()
                    continue
                self.cancelled.set()
                if self._on_cancel is not None:
                    try:
                        self._on_cancel()
                    except Exception:
                        pass
                break
            elif ch == b"\x0f" and self._on_toggle_verbose is not None:  # Ctrl-O live verbose toggle
                try:
                    self._on_toggle_verbose()
                except Exception:
                    pass
            elif self._typeahead is not None and ch:
                try:
                    decoded = ch.decode("utf-8", errors="ignore")
                    if decoded:
                        self._typeahead.feed_char(decoded)
                except Exception:
                    pass

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=0.2)
        if self._fd is not None and self._orig_attrs is not None and termios is not None:
            try:
                termios.tcsetattr(self._fd, termios.TCSADRAIN, self._orig_attrs)
            except Exception:
                pass
