"""Pinned bottom-row live status & task bar (DECSTBM scroll region, zero pip deps).

Reserves only the bottom terminal row (row H) so native scrollback, readline input,
copy/paste, and streaming output all work normally in rows 1..(H-1), while active
tasks, subagents, elapsed timers, and live typeahead drafts stay visible underneath
the typing area.
"""

from __future__ import annotations

import atexit
import os
import re
import shutil
import signal
import sys
import threading
import time
from dataclasses import dataclass

from .config import C_CYAN, C_DIM, C_GREEN, C_MAGENTA, C_RESET, C_YELLOW, IS_TTY

_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
_SPINNER = ("⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏")


def _visible_len(text: str) -> int:
    return len(_ANSI_RE.sub("", text))


def _fit_plain(text: str, max_cols: int) -> str:
    if max_cols <= 1:
        return ""
    if len(text) <= max_cols:
        return text
    return text[: max(1, max_cols - 1)] + "…"


@dataclass
class _ActiveTask:
    task_id: str
    label: str
    started_at: float


class StatusBar:
    """Thread-safe pinned bottom status/task bar using ANSI scroll regions (DECSTBM)."""

    def __init__(self, enabled: bool | None = None, typeahead=None) -> None:
        if enabled is None:
            enabled = (
                IS_TTY
                and sys.stdin.isatty()
                and os.environ.get("NULKAST_NO_STATUSBAR", "") not in ("1", "true", "yes")
            )
        self.enabled: bool = bool(enabled)
        self._typeahead = typeahead
        self._lock = threading.Lock()
        self._tasks: dict[str, _ActiveTask] = {}
        self._idle_model: str = "no-model"
        self._idle_mode: str = "code"
        self._idle_ctx_pct: float = 0.0
        self._active: bool = False
        self._rows: int = 24
        self._cols: int = 80
        self._tick: int = 0
        self._stop_ev = threading.Event()
        self._thread: threading.Thread | None = None
        self._prev_winch = None

    def set_typeahead(self, typeahead) -> None:
        with self._lock:
            self._typeahead = typeahead

    def start(self) -> None:
        if not self.enabled:
            return
        size = shutil.get_terminal_size((80, 24))
        if size.lines < 8 or size.columns < 24:
            self.enabled = False
            return
        self._rows, self._cols = size.lines, size.columns
        self._active = True
        self._apply_scroll_region(place_cursor_inside=True)
        atexit.register(self.stop)
        if hasattr(signal, "SIGWINCH"):
            try:
                self._prev_winch = signal.getsignal(signal.SIGWINCH)
                signal.signal(signal.SIGWINCH, self._on_resize)
            except Exception:
                pass
        self._stop_ev.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        self.refresh()

    def stop(self) -> None:
        if not self._active:
            return
        self._active = False
        self._stop_ev.set()
        if self._thread is not None:
            self._thread.join(timeout=0.3)
            self._thread = None
        if hasattr(signal, "SIGWINCH") and self._prev_winch is not None:
            try:
                signal.signal(signal.SIGWINCH, self._prev_winch)
            except Exception:
                pass
        with self._lock:
            try:
                # Reset scroll region to full screen, clear bottom bar, and leave cursor on bottom row.
                sys.stdout.write(f"\x1b[r\x1b[{self._rows};1H\x1b[2K")
                sys.stdout.flush()
            except Exception:
                pass

    def _on_resize(self, _signum, _frame) -> None:
        size = shutil.get_terminal_size((80, 24))
        if size.lines >= 8 and size.columns >= 24:
            self._rows, self._cols = size.lines, size.columns
            self._apply_scroll_region(place_cursor_inside=True)
            self.refresh()

    def _apply_scroll_region(self, place_cursor_inside: bool = True) -> None:
        with self._lock:
            try:
                # VT100/xterm rule: DECSTBM (`\x1b[1;H-1r`) resets cursor to (1,1).
                # NEVER restore a pre-existing cursor that was on row H (outside the scroll region!),
                # because printing `\n` below the bottom margin does NOT scroll and collapses all
                # output onto a single line. Always park the cursor INSIDE rows 1..(H-1).
                if place_cursor_inside:
                    sys.stdout.write(f"\n\x1b[1;{self._rows - 1}r\x1b[{self._rows - 1};1H")
                else:
                    sys.stdout.write(f"\x1b[1;{self._rows - 1}r\x1b[{self._rows - 1};1H")
                sys.stdout.flush()
            except Exception:
                pass

    def set_idle_info(self, model: str, mode: str, ctx_pct: float) -> None:
        with self._lock:
            self._idle_model = model
            self._idle_mode = mode
            self._idle_ctx_pct = ctx_pct
        self.refresh()

    def start_task(self, task_id: str, label: str) -> None:
        with self._lock:
            self._tasks[task_id] = _ActiveTask(task_id=task_id, label=label, started_at=time.monotonic())
        self.refresh()

    def update_task(self, task_id: str, label: str) -> None:
        with self._lock:
            t = self._tasks.get(task_id)
            if t is not None:
                t.label = label
            else:
                self._tasks[task_id] = _ActiveTask(task_id=task_id, label=label, started_at=time.monotonic())
        self.refresh()

    def finish_task(self, task_id: str) -> None:
        with self._lock:
            self._tasks.pop(task_id, None)
        self.refresh()

    def format_line(self, max_cols: int | None = None) -> str:
        """Render the single-line plain text summary for the pinned bottom bar (unit-testable)."""
        cols = max_cols or self._cols
        with self._lock:
            tasks = list(self._tasks.values())
            model = self._idle_model
            mode = self._idle_mode
            ctx_pct = self._idle_ctx_pct
            ta = self._typeahead
            spin = _SPINNER[self._tick % len(_SPINNER)]

        now = time.monotonic()
        ta_suffix = ta.status_suffix() if ta is not None else ""
        if tasks:
            segs = []
            for t in tasks[:3]:
                elapsed = max(0.0, now - t.started_at)
                el_s = f" {elapsed:.1f}s" if elapsed >= 0.5 else ""
                segs.append(f"{t.label}{el_s}")
            extra = f" (+{len(tasks) - 3})" if len(tasks) > 3 else ""
            raw = f" {spin} " + " │ ".join(segs) + extra + ta_suffix
        else:
            raw = f" ● ready │ {mode} · {model} · ctx:{ctx_pct:.0f}%{ta_suffix} │ Esc stops · /help"
        return _fit_plain(raw, max(10, cols - 1))

    def refresh(self) -> None:
        if not self._active:
            return
        plain = self.format_line(self._cols)
        with self._lock:
            has_tasks = bool(self._tasks)
            row = self._rows
        # Subtle reverse/dim bar style so it visually anchors below the typing prompt.
        color = C_CYAN if has_tasks else C_DIM
        if has_tasks and "subagent" in plain.lower():
            color = C_MAGENTA
        elif not has_tasks and "queued:" in plain:
            color = C_YELLOW
        elif not has_tasks and "ready" in plain:
            color = C_DIM
        bar = f"\x1b[7m{color}{plain.ljust(max(1, self._cols - 1))}{C_RESET}"
        with self._lock:
            if not self._active:
                return
            try:
                sys.stdout.write(f"\x1b7\x1b[{row};1H\x1b[2K{bar}\x1b8")
                sys.stdout.flush()
            except Exception:
                pass

    def _loop(self) -> None:
        while not self._stop_ev.wait(0.15):
            if not self._active:
                break
            with self._lock:
                need_tick = bool(self._tasks)
                if need_tick:
                    self._tick += 1
            if need_tick:
                self.refresh()
