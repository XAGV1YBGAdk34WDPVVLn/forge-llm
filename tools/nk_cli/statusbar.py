"""Pinned dynamic bottom dock (top border + expandable input box + bottom border + status bar) via DECSTBM.

Layout on a terminal of height H with N input rows (1 <= N <= max_input_rows, default 1):
  Rows 1 .. H-(N+3)       : Scrolling transcript (banner, streaming tokens, tool diffs, subagent summaries)
  Row  H-(N+2)            : Top border divider (shows queued message count when messages are queued)
  Rows H-(N+1) .. H-2     : Dedicated pinned input box (expands upward as you wrap/add lines; never overwrites border)
  Row  H-1                : Bottom border divider (clean visual separation above the status bar)
  Row  H                  : Pinned live status & task bar (spinner, active tasks/subagents, elapsed time, model/ctx)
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

from .config import C_BOLD, C_CYAN, C_DIM, C_GREEN, C_MAGENTA, C_RESET, C_YELLOW, IS_TTY

_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
_SPINNER = ("⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏")
DOCK_ROWS = 4  # H-3 top border, H-2 input row, H-1 bottom border, H status/task bar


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
    detail: str = ""


class StatusBar:
    """Thread-safe 3-row pinned bottom dock (divider + input row + live task bar)."""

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
        self._verbose: bool = False
        self._active: bool = False
        self._reading_input: bool = False
        self._rows: int = 24
        self._cols: int = 80
        self._input_rows: int = 1
        self._tick: int = 0
        self._last_refresh_ts: float = 0.0
        self._last_frame: str = ""
        self._stop_ev = threading.Event()
        self._thread: threading.Thread | None = None
        self._prev_winch = None

    @property
    def cols(self) -> int:
        return self._cols

    @property
    def max_input_rows(self) -> int:
        return max(1, min(6, (self._rows - 6) // 2))

    @property
    def input_rows(self) -> int:
        return self._input_rows

    @property
    def dock_rows(self) -> int:
        return 3 + self._input_rows

    @property
    def transcript_bottom_row(self) -> int:
        return max(1, self._rows - self.dock_rows)

    @property
    def divider_row(self) -> int:
        return max(2, self._rows - self.dock_rows + 1)

    @property
    def input_top_row(self) -> int:
        return self.divider_row + 1

    @property
    def input_row(self) -> int:
        return self.input_top_row

    @property
    def bottom_border_row(self) -> int:
        return max(4, self._rows - 1)

    @property
    def status_row(self) -> int:
        return self._rows

    def set_typeahead(self, typeahead) -> None:
        with self._lock:
            self._typeahead = typeahead

    def start(self) -> None:
        if not self.enabled:
            return
        size = shutil.get_terminal_size((80, 24))
        if size.lines < 10 or size.columns < 28:
            self.enabled = False
            return
        self._rows, self._cols = size.lines, size.columns
        self._active = True
        self._apply_scroll_region()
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
        self._reading_input = False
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
                # Reset scroll region to full screen, clear all dock rows, park cursor cleanly.
                clear_seq = "".join(
                    f"\x1b[{r};1H\x1b[2K" for r in range(self.divider_row, self.status_row + 1)
                )
                sys.stdout.write(f"\x1b[r{clear_seq}\x1b[{self.divider_row};1H")
                sys.stdout.flush()
            except Exception:
                pass

    def _on_resize(self, _signum, _frame) -> None:
        size = shutil.get_terminal_size((80, 24))
        if size.lines >= 10 and size.columns >= 28:
            self._rows, self._cols = size.lines, size.columns
            self._input_rows = max(1, min(self._input_rows, self.max_input_rows))
            self._apply_scroll_region()
            self.refresh()

    def _apply_scroll_region(self) -> None:
        with self._lock:
            self._last_frame = ""
            try:
                # Give dock_rows of breathing room, set DECSTBM to rows 1..(H-dock_rows),
                # and explicitly park the transcript cursor INSIDE row H-dock_rows (never outside!).
                pad = "\n" * self.dock_rows
                sys.stdout.write(
                    f"{pad}\x1b[1;{self.transcript_bottom_row}r\x1b[{self.transcript_bottom_row};1H"
                )
                sys.stdout.flush()
            except Exception:
                pass

    def set_input_rows(self, rows: int) -> int:
        """Dynamically resize the pinned input box (1..max_input_rows), adjusting DECSTBM upward."""
        with self._lock:
            target = max(1, min(self.max_input_rows, int(rows)))
            if not self._active or target == self._input_rows:
                return self._input_rows
            old_rows = self._input_rows
            old_transcript_bottom = self.transcript_bottom_row
            old_div = self.divider_row
            self._input_rows = target
            self._last_frame = ""
            new_transcript_bottom = self.transcript_bottom_row
            new_div = self.divider_row
            bot_r = self.bottom_border_row
            try:
                parts: list[str] = []
                if target > old_rows:
                    # Scroll the transcript up by delta lines inside the OLD scroll region
                    # so the last response line stays visible above the expanding top border.
                    delta = target - old_rows
                    parts.append(f"\x1b[{old_transcript_bottom};1H" + ("\n" * delta))
                    parts.append(f"\x1b[1;{new_transcript_bottom}r")
                    for r in range(new_div, bot_r):
                        parts.append(f"\x1b[{r};1H\x1b[2K")
                else:
                    parts.append(f"\x1b[1;{new_transcript_bottom}r")
                    for r in range(old_div, new_div + 1):
                        parts.append(f"\x1b[{r};1H\x1b[2K")
                sys.stdout.write("".join(parts))
                sys.stdout.flush()
            except Exception:
                pass
        self.refresh()
        return self._input_rows

    def begin_input_prompt(self) -> None:
        """Position cursor on the dedicated pinned input area for user input."""
        if not self._active:
            return
        self._reading_input = True
        with self._lock:
            self._last_frame = ""
        self.refresh()
        with self._lock:
            try:
                clear_seq = "".join(
                    f"\x1b[{r};1H\x1b[2K" for r in range(self.input_top_row, self.bottom_border_row)
                )
                sys.stdout.write(f"{clear_seq}\x1b[{self.input_top_row};1H")
                sys.stdout.flush()
            except Exception:
                pass

    def end_input_prompt(self, submitted_line: str = "") -> None:
        """Clear input rows, collapse dock back to 1 input row, restore transcript cursor, and echo turn."""
        if not self._active:
            return
        self._reading_input = False
        with self._lock:
            self._last_frame = ""
            try:
                parts = [
                    f"\x1b[{r};1H\x1b[2K" for r in range(self.divider_row, self.bottom_border_row)
                ]
                if self._input_rows > 1:
                    self._input_rows = 1
                    parts.append(f"\x1b[1;{self.transcript_bottom_row}r")
                parts.append(f"\x1b[{self.transcript_bottom_row};1H")
                sys.stdout.write("".join(parts))
                if submitted_line:
                    lines = submitted_line.splitlines() or [submitted_line]
                    sys.stdout.write(f"\n{C_BOLD}{C_CYAN}you ›{C_RESET} {lines[0]}\n")
                    for extra in lines[1:]:
                        sys.stdout.write(f"{C_DIM}    │{C_RESET} {extra}\n")
                sys.stdout.flush()
            except Exception:
                pass
        self.refresh()

    def set_idle_info(self, model: str, mode: str, ctx_pct: float, verbose: bool | None = None) -> None:
        with self._lock:
            self._idle_model = model
            self._idle_mode = mode
            self._idle_ctx_pct = ctx_pct
            if verbose is not None:
                self._verbose = verbose
        self.refresh()

    def set_verbose(self, verbose: bool) -> None:
        with self._lock:
            self._verbose = bool(verbose)
        self.refresh()

    def start_task(self, task_id: str, label: str, detail: str = "") -> None:
        with self._lock:
            self._tasks[task_id] = _ActiveTask(
                task_id=task_id, label=label, started_at=time.monotonic(), detail=detail
            )
        self.refresh()

    def active_task_details(self) -> list[tuple[str, str, float]]:
        now = time.monotonic()
        with self._lock:
            return [
                (t.label, t.detail, max(0.0, now - t.started_at))
                for t in self._tasks.values()
            ]

    def update_task(self, task_id: str, label: str) -> None:
        now = time.monotonic()
        should_refresh = False
        with self._lock:
            t = self._tasks.get(task_id)
            if t is not None:
                if t.label == label:
                    return
                t.label = label
            else:
                self._tasks[task_id] = _ActiveTask(task_id=task_id, label=label, started_at=now)
            # Throttle rapid per-token updates (e.g. thinking/prefill counters) to <=10 Hz;
            # `_loop()` also ticks at ~7 Hz so the UI stays crisp without flooding ConPTY/stdout.
            if (now - self._last_refresh_ts) >= 0.10:
                self._last_refresh_ts = now
                should_refresh = True
        if should_refresh:
            self.refresh()

    def finish_task(self, task_id: str) -> None:
        with self._lock:
            self._tasks.pop(task_id, None)
        self.refresh()

    def format_input_line(self, max_cols: int | None = None) -> str:
        """Render the live input row (H-1) shown while the model/tools are working."""
        cols = max_cols or self._cols
        with self._lock:
            ta = self._typeahead
            has_tasks = bool(self._tasks)
        draft = ta.peek_draft() if ta is not None else ""
        if draft:
            prefix = " › "
            hint = " [Alt-M steer · Enter queue]"
            avail = max(8, cols - 1 - len(prefix) - len(hint) - 1)
            shown = draft if len(draft) <= avail else ("…" + draft[-(avail - 1):])
            return f"{prefix}{shown}▌{hint}"
        if has_tasks:
            q_cnt = ta.queued_count() if ta is not None else 0
            if q_cnt:
                return _fit_plain(
                    " › ↑ recall queued to edit · Alt-M steer live · ^O expand · Esc stop",
                    max(10, cols - 1),
                )
            return _fit_plain(
                " › Type to queue (Enter) · Alt-M steer live · ^O expand · Esc stop",
                max(10, cols - 1),
            )
        return " › "

    def format_line(self, max_cols: int | None = None) -> str:
        """Render the single-line plain text summary for the pinned bottom status/task bar (row H)."""
        cols = max_cols or self._cols
        with self._lock:
            tasks = list(self._tasks.values())
            model = self._idle_model
            mode = self._idle_mode
            ctx_pct = self._idle_ctx_pct
            ta = self._typeahead
            spin = _SPINNER[self._tick % len(_SPINNER)]

        now = time.monotonic()
        q_cnt = ta.queued_count() if ta is not None else 0
        s_cnt = ta.steer_count() if ta is not None else 0
        q_tag = f" │ queued:{q_cnt}" if q_cnt else ""
        s_tag = f" │ steer:{s_cnt}" if s_cnt else ""
        v_tag = "verbose" if self._verbose else "compact"
        if tasks:
            segs = []
            for t in tasks[:3]:
                elapsed = max(0.0, now - t.started_at)
                el_s = f" {elapsed:.1f}s" if elapsed >= 0.5 else ""
                segs.append(f"{t.label}{el_s}")
            extra = f" (+{len(tasks) - 3})" if len(tasks) > 3 else ""
            raw = f" {spin} " + " │ ".join(segs) + extra + f" │ {v_tag} (^O)" + s_tag + q_tag
        else:
            raw = f" ● ready │ {mode} · {model} · ctx:{ctx_pct:.0f}% · {v_tag}{s_tag}{q_tag} │ ^O verbose · Esc stops"
        return _fit_plain(raw, max(10, cols - 1))

    def refresh(self) -> None:
        if not self._active:
            return
        status_plain = self.format_line(self._cols)
        input_plain = self.format_input_line(self._cols)
        with self._lock:
            has_tasks = bool(self._tasks)
            reading = self._reading_input
            cols = self._cols
            div_r = self.divider_row
            inp_r = self.input_row
            bot_r = self.bottom_border_row
            st_r = self.status_row
            q_cnt = self._typeahead.queued_count() if self._typeahead is not None else 0
            s_cnt = self._typeahead.steer_count() if self._typeahead is not None else 0
            has_draft = bool(self._typeahead.peek_draft()) if self._typeahead is not None else False

        # Top border and bottom border framing the input area (color-coded by dock state)
        border_color = C_MAGENTA if s_cnt else (C_YELLOW if q_cnt else (C_CYAN if reading else C_DIM))
        rule = f"{border_color}{'─' * max(1, cols - 1)}{C_RESET}"
        if s_cnt:
            label = f" steering ({s_cnt}) — will inject after step "
            rem = max(0, cols - 1 - len(label) - 2)
            top_border = f"{C_MAGENTA}──{C_BOLD}{label}{C_RESET}{C_MAGENTA}{'─' * rem}{C_RESET}"
        elif q_cnt:
            label = f" queued ({q_cnt}) · ↑ recall · Alt-M steer "
            rem = max(0, cols - 1 - len(label) - 2)
            top_border = f"{C_YELLOW}──{C_BOLD}{label}{C_RESET}{C_YELLOW}{'─' * rem}{C_RESET}"
        else:
            top_border = rule

        # Status bar row (H): color-coded by active task type (subagent=magenta, tool=yellow, llm=cyan, ready=green)
        low = status_plain.lower()
        if has_tasks:
            if "subagent" in low or "sub:" in low:
                color = C_MAGENTA
            elif any(k in low for k in ("tool:", "read:", "mcp:", "cmd:", "edit:", "write:", "grep:", "ls:")):
                color = C_YELLOW
            else:
                color = C_CYAN
        elif q_cnt:
            color = C_YELLOW
        else:
            color = C_GREEN
        status_bar = f"\x1b[7m{color}{status_plain.ljust(max(1, cols - 1))}{C_RESET}"

        # Input row (H-2) — only paint when NOT currently inside readline `input()`!
        inp_seq = ""
        if not reading:
            inp_color = C_GREEN if has_draft else C_DIM
            inp_seq = f"\x1b[{inp_r};1H\x1b[2K{inp_color}{input_plain}{C_RESET}"

        frame = (
            f"\x1b7"
            f"\x1b[{div_r};1H\x1b[2K{top_border}"
            f"{inp_seq}"
            f"\x1b[{bot_r};1H\x1b[2K{rule}"
            f"\x1b[{st_r};1H\x1b[2K{status_bar}"
            f"\x1b8"
        )
        with self._lock:
            if not self._active:
                return
            if frame == self._last_frame:
                return
            self._last_frame = frame
            self._last_refresh_ts = time.monotonic()
            try:
                sys.stdout.write(frame)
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
