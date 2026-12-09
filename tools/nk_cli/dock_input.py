"""Raw-TTY multi-line input editor for the pinned StatusBar dock (zero pip dependencies).

Dynamically expands the pinned input box upward via `statusbar.set_input_rows(n)` as
lines wrap or explicit newlines are inserted, and strictly confines rendering to
`[statusbar.input_top_row .. statusbar.bottom_border_row - 1]` so typing NEVER
overwrites the bottom border or status bar.
"""

from __future__ import annotations

import os
import readline
import select
import sys
from typing import Callable

try:
    import termios
except ImportError:
    termios = None  # type: ignore

from .config import C_DIM, C_RESET
from .terminal import read_multiline_input


def wrap_input_buffer(
    buf: str,
    cursor: int,
    width: int,
    first_prefix_len: int,
    cont_prefix_len: int,
) -> tuple[list[tuple[str, bool]], int, int]:
    """Soft-wrap `buf` (with explicit `\\n` support) and map `cursor` to `(row, col)`.

    Leaves a 1-column right-edge safety margin so the terminal never triggers
    hardware auto-wrap onto the bottom border row.
    """
    cursor = max(0, min(len(buf), cursor))
    avail_first = max(4, width - first_prefix_len - 1)
    avail_cont = max(4, width - cont_prefix_len - 1)

    vlines: list[tuple[str, bool]] = []
    cur_row = 0
    cur_col = first_prefix_len
    found_cursor = False

    logical_lines = buf.split("\n")
    offset = 0
    for l_idx, ltext in enumerate(logical_lines):
        line_start = offset
        line_end = line_start + len(ltext)
        if not ltext:
            is_first = len(vlines) == 0
            plen = first_prefix_len if is_first else cont_prefix_len
            if not found_cursor and cursor == line_start:
                cur_row = len(vlines)
                cur_col = plen
                found_cursor = True
            vlines.append(("", is_first))
        else:
            pos = 0
            while pos < len(ltext):
                is_first = len(vlines) == 0
                plen = first_prefix_len if is_first else cont_prefix_len
                avail = avail_first if is_first else avail_cont
                chunk = ltext[pos : pos + avail]
                c_start = line_start + pos
                c_end = c_start + len(chunk)
                is_last_chunk = (pos + len(chunk)) >= len(ltext)
                if not found_cursor and (
                    (c_start <= cursor < c_end) or (is_last_chunk and cursor == c_end)
                ):
                    cur_row = len(vlines)
                    cur_col = plen + (cursor - c_start)
                    found_cursor = True
                vlines.append((chunk, is_first))
                pos += len(chunk)
        offset = line_end + 1  # skip '\n'

    if not vlines:
        vlines.append(("", True))
    return vlines, cur_row, cur_col


def _read_utf8_char(fd: int, first_byte: bytes) -> str:
    b0 = first_byte[0]
    if b0 < 0x80:
        return first_byte.decode("ascii", errors="ignore")
    need = 1 if (b0 & 0xE0) == 0xC0 else (2 if (b0 & 0xF0) == 0xE0 else 3)
    buf = bytearray(first_byte)
    for _ in range(need):
        r, _, _ = select.select([fd], [], [], 0.02)
        if not r:
            break
        nxt = os.read(fd, 1)
        if not nxt:
            break
        buf.extend(nxt)
    return buf.decode("utf-8", errors="ignore")


def _read_escape_seq(fd: int) -> bytes:
    """Read the rest of an escape sequence after `\\x1b`."""
    seq = bytearray()
    while len(seq) < 16:
        r, _, _ = select.select([fd], [], [], 0.015)
        if not r:
            break
        b = os.read(fd, 1)
        if not b:
            break
        seq.extend(b)
        if len(seq) == 1 and seq[0] not in (ord("["), ord("O")):
            break
        if len(seq) >= 2 and (0x40 <= seq[-1] <= 0x7E):
            break
    return bytes(seq)


def _load_history() -> list[str]:
    n = readline.get_current_history_length()
    return [readline.get_history_item(i) for i in range(1, n + 1) if readline.get_history_item(i)]


def _move_vertical(buf: str, cursor: int, delta: int) -> int | None:
    """Move cursor up (-1) or down (+1) across explicit newlines; returns None if at boundary."""
    lines = buf.split("\n")
    if len(lines) <= 1:
        return None
    offsets: list[int] = []
    pos = 0
    for ln in lines:
        offsets.append(pos)
        pos += len(ln) + 1
    row = 0
    for idx, start in enumerate(offsets):
        if start <= cursor <= start + len(lines[idx]):
            row = idx
            break
    target_row = row + delta
    if target_row < 0 or target_row >= len(lines):
        return None
    col = cursor - offsets[row]
    return offsets[target_row] + min(col, len(lines[target_row]))


def read_dock_input(
    prompt_ansi: str,
    prompt_plain_len: int,
    statusbar,
    prefill: str = "",
    on_toggle_verbose: Callable[[], None] | None = None,
) -> str:
    """Read multi-line user input inside the pinned StatusBar dock without overflowing borders."""
    if termios is None or not sys.stdin.isatty() or not getattr(statusbar, "_active", False):
        return read_multiline_input(prompt_ansi, prefill=prefill)

    cont_prefix_ansi = f"{C_DIM}   · {C_RESET}"
    cont_prefix_len = 5

    fd = sys.stdin.fileno()
    orig_attrs = termios.tcgetattr(fd)
    new_attrs = termios.tcgetattr(fd)
    # Raw-ish input: disable canonical buffering, echo, XON/XOFF, and CR->NL translation
    # so we can distinguish Enter (\r) from Ctrl-J (\n).
    new_attrs[0] &= ~(termios.ICRNL | termios.IXON)
    new_attrs[3] &= ~(termios.ICANON | termios.ECHO | termios.ISIG)
    new_attrs[6][termios.VMIN] = 1
    new_attrs[6][termios.VTIME] = 0

    buf = prefill or ""
    cursor = len(buf)
    scroll_top = 0
    in_paste = False
    history = _load_history()
    hist_idx = len(history)
    saved_draft = ""

    def _render() -> None:
        nonlocal scroll_top
        width = max(20, statusbar.cols)
        vlines, cur_row, cur_col = wrap_input_buffer(
            buf, cursor, width, prompt_plain_len, cont_prefix_len
        )
        vis_rows = statusbar.set_input_rows(len(vlines))
        if cur_row < scroll_top:
            scroll_top = cur_row
        elif cur_row >= scroll_top + vis_rows:
            scroll_top = cur_row - vis_rows + 1
        max_scroll = max(0, len(vlines) - vis_rows)
        scroll_top = max(0, min(scroll_top, max_scroll))

        with statusbar._lock:
            top_r = statusbar.input_top_row
            bot_r = statusbar.bottom_border_row
            parts: list[str] = []
            for slot in range(vis_rows):
                term_r = top_r + slot
                if term_r >= bot_r:
                    break
                v_idx = scroll_top + slot
                parts.append(f"\x1b[{term_r};1H\x1b[2K")
                if v_idx < len(vlines):
                    text_slice, is_first = vlines[v_idx]
                    prefix = prompt_ansi if is_first else cont_prefix_ansi
                    parts.append(f"{prefix}{text_slice}")
            park_r = min(bot_r - 1, top_r + (cur_row - scroll_top))
            park_c = min(width, cur_col + 1)
            parts.append(f"\x1b[{park_r};{park_c}H")
            sys.stdout.write("".join(parts))
            sys.stdout.flush()

    termios.tcsetattr(fd, termios.TCSADRAIN, new_attrs)
    try:
        # Enable bracketed paste so multi-line pastes insert newlines instead of submitting.
        sys.stdout.write("\x1b[?2004h")
        sys.stdout.flush()
        _render()

        while True:
            ch = os.read(fd, 1)
            if not ch:
                raise EOFError

            if ch == b"\x03":  # Ctrl-C
                raise KeyboardInterrupt
            if ch == b"\x04":  # Ctrl-D
                if not buf:
                    raise EOFError
                if cursor < len(buf):
                    buf = buf[:cursor] + buf[cursor + 1 :]
                    _render()
                continue
            if ch == b"\x0f":  # Ctrl-O live verbose toggle
                if on_toggle_verbose is not None:
                    on_toggle_verbose()
                _render()
                continue
            if ch == b"\r":  # Enter
                if in_paste:
                    buf = buf[:cursor] + "\n" + buf[cursor:]
                    cursor += 1
                    _render()
                    continue
                # Support `"""` multi-line fence and trailing `\` continuation
                if buf.count('"""') % 2 == 1:
                    buf = buf[:cursor] + "\n" + buf[cursor:]
                    cursor += 1
                    _render()
                    continue
                if cursor > 0 and buf[cursor - 1] == "\\" and not (cursor > 1 and buf[cursor - 2] == "\\"):
                    buf = buf[: cursor - 1] + "\n" + buf[cursor:]
                    _render()
                    continue
                break
            if ch == b"\n":  # Ctrl-J -> explicit newline
                buf = buf[:cursor] + "\n" + buf[cursor:]
                cursor += 1
                _render()
                continue
            if ch in (b"\x7f", b"\x08"):  # Backspace
                if cursor > 0:
                    buf = buf[: cursor - 1] + buf[cursor:]
                    cursor -= 1
                    _render()
                continue
            if ch == b"\x01":  # Ctrl-A -> start of logical line
                nl = buf.rfind("\n", 0, cursor)
                cursor = nl + 1 if nl >= 0 else 0
                _render()
                continue
            if ch == b"\x05":  # Ctrl-E -> end of logical line
                nl = buf.find("\n", cursor)
                cursor = nl if nl >= 0 else len(buf)
                _render()
                continue
            if ch == b"\x15":  # Ctrl-U -> kill to start of line
                nl = buf.rfind("\n", 0, cursor)
                start = nl + 1 if nl >= 0 else 0
                buf = buf[:start] + buf[cursor:]
                cursor = start
                _render()
                continue
            if ch == b"\x0b":  # Ctrl-K -> kill to end of line
                nl = buf.find("\n", cursor)
                end = nl if nl >= 0 else len(buf)
                buf = buf[:cursor] + buf[end:]
                _render()
                continue
            if ch == b"\x17":  # Ctrl-W -> delete previous word
                i = cursor
                while i > 0 and buf[i - 1] in (" ", "\t"):
                    i -= 1
                while i > 0 and buf[i - 1] not in (" ", "\t", "\n"):
                    i -= 1
                buf = buf[:i] + buf[cursor:]
                cursor = i
                _render()
                continue
            if ch == b"\x1b":  # Escape sequence
                seq = _read_escape_seq(fd)
                if seq == b"[200~":
                    in_paste = True
                elif seq == b"[201~":
                    in_paste = False
                elif seq in (b"\r", b"\n", b"[13;2u", b"[27;2;13~"):  # Alt+Enter / Shift+Enter
                    buf = buf[:cursor] + "\n" + buf[cursor:]
                    cursor += 1
                elif seq == b"[D":  # Left
                    if cursor > 0:
                        cursor -= 1
                elif seq == b"[C":  # Right
                    if cursor < len(buf):
                        cursor += 1
                elif seq in (b"[H", b"[1~", b"OH"):  # Home
                    nl = buf.rfind("\n", 0, cursor)
                    cursor = nl + 1 if nl >= 0 else 0
                elif seq in (b"[F", b"[4~", b"OF"):  # End
                    nl = buf.find("\n", cursor)
                    cursor = nl if nl >= 0 else len(buf)
                elif seq == b"[3~":  # Delete
                    if cursor < len(buf):
                        buf = buf[:cursor] + buf[cursor + 1 :]
                elif seq == b"[A":  # Up
                    moved = _move_vertical(buf, cursor, -1)
                    if moved is not None:
                        cursor = moved
                    elif history and hist_idx > 0:
                        if hist_idx == len(history):
                            saved_draft = buf
                        hist_idx -= 1
                        buf = history[hist_idx]
                        cursor = len(buf)
                elif seq == b"[B":  # Down
                    moved = _move_vertical(buf, cursor, +1)
                    if moved is not None:
                        cursor = moved
                    elif hist_idx < len(history):
                        hist_idx += 1
                        buf = saved_draft if hist_idx == len(history) else history[hist_idx]
                        cursor = len(buf)
                _render()
                continue
            if ch[0] >= 0x20:
                text = _read_utf8_char(fd, ch)
                if text:
                    buf = buf[:cursor] + text + buf[cursor:]
                    cursor += len(text)
                    _render()
    finally:
        try:
            sys.stdout.write("\x1b[?2004l")
            sys.stdout.flush()
        except Exception:
            pass
        termios.tcsetattr(fd, termios.TCSADRAIN, orig_attrs)

    result = buf.strip()
    if result.startswith('"""') and result.endswith('"""') and len(result) >= 6:
        result = result[3:-3].strip()
    if result:
        n = readline.get_current_history_length()
        last = readline.get_history_item(n) if n > 0 else None
        if last != result:
            readline.add_history(result)
    return result
