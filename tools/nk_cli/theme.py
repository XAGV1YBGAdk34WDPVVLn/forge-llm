"""Semantic ANSI color coding & streaming Markdown highlighter for the `nk` interactive CLI.

Respects TTY detection and the standard `NO_COLOR` environment variable.
"""

from __future__ import annotations

import json
import os
import sys

_USE_COLOR = sys.stdout.isatty() and not os.environ.get("NO_COLOR")

C_RESET = "\033[0m" if _USE_COLOR else ""
C_BOLD = "\033[1m" if _USE_COLOR else ""
C_DIM = "\033[2m" if _USE_COLOR else ""
C_ITALIC = "\033[3m" if _USE_COLOR else ""
C_RED = "\033[31m" if _USE_COLOR else ""
C_GREEN = "\033[32m" if _USE_COLOR else ""
C_YELLOW = "\033[33m" if _USE_COLOR else ""
C_BLUE = "\033[34m" if _USE_COLOR else ""
C_MAGENTA = "\033[35m" if _USE_COLOR else ""
C_CYAN = "\033[36m" if _USE_COLOR else ""
C_BRIGHT_CYAN = "\033[96m" if _USE_COLOR else ""
C_BRIGHT_GREEN = "\033[92m" if _USE_COLOR else ""
C_BRIGHT_YELLOW = "\033[93m" if _USE_COLOR else ""
C_BRIGHT_WHITE = "\033[97m" if _USE_COLOR else ""

_READ_TOOLS = frozenset({"read_file", "list_dir", "grep_search", "search_history", "read_turn", "load_skill"})
_WRITE_TOOLS = frozenset({"edit_file", "write_file", "create_document"})
_EXEC_TOOLS = frozenset({"run_command"})


def tool_style(tname: str) -> tuple[str, str]:
    """Return `(color_ansi, icon)` for a tool by semantic category."""
    if tname in _WRITE_TOOLS:
        return C_YELLOW, "✎"
    if tname in _EXEC_TOOLS:
        return C_MAGENTA, "⚡"
    if tname in _READ_TOOLS:
        return C_CYAN, "▸"
    if tname.startswith("mcp__"):
        return C_BLUE, "🔌"
    if tname == "spawn_agent":
        return C_MAGENTA, "↳"
    return C_BLUE, "⚙"


def _extract_target(targs: dict) -> str:
    target = (
        targs.get("path")
        or targs.get("command")
        or targs.get("pattern")
        or targs.get("url")
        or targs.get("query")
        or targs.get("name")
        or targs.get("role")
        or ""
    )
    return str(target).strip().splitlines()[0][:64] if target else ""


def _is_tool_failure(result: str) -> bool:
    first = result.splitlines()[0].strip() if result else ""
    return first.startswith(("Error:", "Tool error", "Denied")) or (
        first.startswith("Exit code:") and not first.startswith("Exit code: 0")
    )


def format_tool_call_header(tname: str, targs: dict) -> str:
    """Color-coded tool invocation header for verbose mode."""
    color, icon = tool_style(tname)
    args_preview = json.dumps(targs)[:120]
    return f"{color}{C_BOLD}{icon} Tool: {tname}{C_RESET}{C_DIM}({args_preview}){C_RESET}"


def format_tool_result_preview(result: str, max_chars: int = 240) -> str:
    """Color-coded tool result preview for verbose mode (highlights errors & unified diffs)."""
    if not result:
        return f"{C_DIM}↳ (empty){C_RESET}"
    failed = _is_tool_failure(result)
    snippet = result[:max_chars] + ("…" if len(result) > max_chars else "")
    if failed:
        return f"{C_RED}↳ {snippet}{C_RESET}"
    lines = snippet.splitlines()
    if any(ln.startswith(("+++", "---", "@@")) for ln in lines):
        colored: list[str] = []
        for ln in lines:
            if ln.startswith("@@"):
                colored.append(f"{C_CYAN}{ln}{C_RESET}")
            elif ln.startswith("+") and not ln.startswith("+++"):
                colored.append(f"{C_GREEN}{ln}{C_RESET}")
            elif ln.startswith("-") and not ln.startswith("---"):
                colored.append(f"{C_RED}{ln}{C_RESET}")
            else:
                colored.append(f"{C_DIM}{ln}{C_RESET}")
        return "\n".join(colored)
    return f"{C_DIM}↳ {snippet}{C_RESET}"


def format_compact_tool(tname: str, targs: dict, result: str) -> str:
    """Crisp color-coded 1-line tool activity summary for compact mode."""
    color, cat_icon = tool_style(tname)
    target_s = _extract_target(targs)
    arg_s = f"{C_DIM}({target_s}){C_RESET}" if target_s else ""
    first = result.splitlines()[0].strip() if result else ""
    failed = _is_tool_failure(result)
    if failed:
        icon = f"{C_RED}✗{C_RESET}"
        name_s = f"{C_RED}{tname}{C_RESET}"
    else:
        icon = f"{C_GREEN}{cat_icon}{C_RESET}" if tname in _WRITE_TOOLS else f"{C_GREEN}✓{C_RESET}"
        name_s = f"{color}{tname}{C_RESET}"
    note = ""
    if tname == "run_command" and first.startswith("Exit code:"):
        exit_color = C_RED if failed else C_GREEN
        note = f" {exit_color}[{first}]{C_RESET}"
    elif failed:
        note = f" {C_RED}{first[:80]}{C_RESET}"
    return f"  {icon} {name_s}{arg_s}{note}"


def format_perf_line(perf: dict, ctx_pct: float) -> str:
    """Color-coded performance & context telemetry footer."""
    cached = perf.get("cached_prompt_tokens", 0)
    cache_tag = f" | {C_GREEN}cached: {cached} tok{C_RESET}{C_DIM}" if cached else ""
    ctx_color = C_RED if ctx_pct >= 80 else (C_YELLOW if ctx_pct >= 60 else C_GREEN)
    dec_tps = perf.get("decode_tok_s", 0.0)
    pre_tps = perf.get("prefill_tok_s", 0.0)
    return (
        f"{C_DIM}[prefill: {pre_tps:.1f} tok/s{cache_tag} | "
        f"decode: {C_RESET}{C_CYAN}{dec_tps:.1f} tok/s{C_RESET}{C_DIM} | "
        f"ctx: {C_RESET}{ctx_color}{ctx_pct:.0f}%{C_RESET}{C_DIM}]{C_RESET}"
    )


class StreamColorizer:
    """Zero-latency streaming ANSI highlighter for Markdown code fences, inline code, and headings."""

    def __init__(self, enabled: bool | None = None) -> None:
        self.enabled = _USE_COLOR if enabled is None else enabled
        self._in_fence = False
        self._in_inline = False
        self._in_heading = False
        self._at_line_start = True
        self._fence_buf = ""

    def feed(self, text: str) -> str:
        if not self.enabled or not text:
            return text
        out: list[str] = []
        i = 0
        n = len(text)
        while i < n:
            ch = text[i]
            # Handle line start for headings & triple-backtick fences
            if self._at_line_start and ch == "`":
                self._fence_buf += "`"
                if self._fence_buf == "```":
                    self._fence_buf = ""
                    self._in_fence = not self._in_fence
                    self._at_line_start = False
                    if self._in_fence:
                        out.append(f"{C_DIM}```{C_CYAN}")
                    else:
                        out.append(f"{C_DIM}```{C_RESET}")
                i += 1
                continue
            if self._fence_buf:
                # Was 1 or 2 backticks at line start, not a ``` fence
                fb = self._fence_buf
                self._fence_buf = ""
                self._at_line_start = False
                for bch in fb:
                    if not self._in_fence:
                        self._in_inline = not self._in_inline
                        out.append(f"{C_BRIGHT_CYAN}`" if self._in_inline else f"`{C_RESET}")
                    else:
                        out.append(bch)

            if ch == "\n":
                if self._in_heading:
                    out.append(C_RESET)
                    self._in_heading = False
                if self._in_inline:
                    out.append(C_RESET)
                    self._in_inline = False
                out.append("\n")
                if self._in_fence:
                    out.append(C_CYAN)
                self._at_line_start = True
                i += 1
                continue

            if self._at_line_start and not self._in_fence and ch == "#":
                self._in_heading = True
                self._at_line_start = False
                out.append(f"{C_BOLD}{C_BRIGHT_WHITE}#")
                i += 1
                continue

            self._at_line_start = False
            if not self._in_fence and ch == "`":
                self._in_inline = not self._in_inline
                out.append(f"{C_BRIGHT_CYAN}`" if self._in_inline else f"`{C_RESET}")
                i += 1
                continue

            out.append(ch)
            i += 1
        return "".join(out)

    def reset_seq(self) -> str:
        """Return any pending buffered backticks + ANSI reset at end of stream."""
        if not self.enabled:
            return ""
        tail = self._fence_buf
        self._fence_buf = ""
        need_reset = self._in_fence or self._in_inline or self._in_heading
        self._in_fence = False
        self._in_inline = False
        self._in_heading = False
        self._at_line_start = True
        return tail + (C_RESET if need_reset else "")
