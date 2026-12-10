#!/usr/bin/env python3
"""Modular, sandboxed workspace coding & document tools for NulKast-LLM CLI."""

from __future__ import annotations

import difflib
import html as html_lib
import json
import os
import re
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import threading
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

IS_TTY = sys.stdout.isatty()
C_DIM = "\033[2m" if IS_TTY else ""
C_CYAN = "\033[36m" if IS_TTY else ""
C_GREEN = "\033[32m" if IS_TTY else ""
C_YELLOW = "\033[33m" if IS_TTY else ""
C_RED = "\033[31m" if IS_TTY else ""
C_RESET = "\033[0m" if IS_TTY else ""

SKIP_DIRS = {".git", "target", "node_modules", "__pycache__", ".venv", "venv", "dist", "build"}

AGENT_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "list_dir",
            "description": "List files and directories inside the workspace.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string", "description": "Relative path (default '.')"}},
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a text file with line numbers.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "start_line": {"type": "integer"},
                    "end_line": {"type": "integer"},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Create or overwrite a workspace file.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": "Exact search-and-replace edit in an existing workspace file. Include enough surrounding lines so `target` matches uniquely, or set `replace_all: true`.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "target": {"type": "string"},
                    "replacement": {"type": "string"},
                    "replace_all": {"type": "boolean", "description": "Replace every occurrence of target (default false)"},
                },
                "required": ["path", "target", "replacement"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "grep_search",
            "description": "Search for a regex/text pattern across workspace files.",
            "parameters": {
                "type": "object",
                "properties": {"pattern": {"type": "string"}, "path": {"type": "string"}},
                "required": ["pattern"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_command",
            "description": "Run a shell command in the workspace (tests, git, build).",
            "parameters": {
                "type": "object",
                "properties": {"command": {"type": "string"}},
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "create_document",
            "description": "Create a formatted document ('md', 'html', or 'csv').",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "title": {"type": "string"},
                    "format": {"type": "string", "enum": ["md", "html", "csv"]},
                    "content": {"type": "string"},
                },
                "required": ["path", "title", "format", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "web_fetch",
            "description": "Fetch an HTTP/HTTPS URL or JSON API directly (no curl/jq needed); supports optional json_path extraction.",
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {"type": "string", "description": "Full http:// or https:// URL"},
                    "json_path": {"type": "string", "description": "Optional dot/index path for JSON responses, e.g. 'market_data.market_cap.usd' or 'items[0].name'"},
                },
                "required": ["url"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_history",
            "description": "Search earlier or compacted turns from SQLite FTS5 (current session, or prior workspace sessions via all_sessions=true).",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Keywords, symbol name, error string, or file path"},
                    "limit": {"type": "integer", "description": "Max hits (default 6)"},
                    "all_sessions": {"type": "boolean", "description": "Search across all prior sessions in this workspace"},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_turn",
            "description": "Read exact verbatim text of an earlier or elided session turn by its turn_id.",
            "parameters": {
                "type": "object",
                "properties": {
                    "turn_id": {"type": "integer", "description": "Turn ID from an elided pointer or search_history"},
                    "offset": {"type": "integer", "description": "Optional character offset for long turns (default 0)"},
                },
                "required": ["turn_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "load_skill",
            "description": "Load full instructions for a named skill on demand.",
            "parameters": {
                "type": "object",
                "properties": {"name": {"type": "string", "description": "Skill name from Available Skills"}},
                "required": ["name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "spawn_agent",
            "description": "Run an isolated subagent ('research' read-only, 'worker', or custom role) to keep noisy searches/builds out of main context and return a concise summary.",
            "parameters": {
                "type": "object",
                "properties": {
                    "task": {"type": "string", "description": "Self-contained task & what to return"},
                    "role": {"type": "string", "description": "Subagent role (default 'research')"},
                    "readonly": {"type": "boolean", "description": "Override read-only restriction"},
                    "model": {"type": "string", "description": "Optional installed model override"},
                },
                "required": ["task"],
            },
        },
    },
]


def extract_json_path(data, path: str):
    """Evaluate dot/bracket JSON path (e.g. 'market_data.market_cap.usd' or 'items[0].name')."""
    cur = data
    expr = path.strip().lstrip(".")
    if not expr:
        return cur
    tokens = re.findall(r"[^.\[\]]+|\[\d+\]|\[\]", expr)
    for tok in tokens:
        if tok == "[]":
            if isinstance(cur, list):
                continue
            if isinstance(cur, dict):
                cur = list(cur.values())
                continue
            raise KeyError("cannot iterate non-container with []")
        if tok.startswith("[") and tok.endswith("]"):
            idx = int(tok[1:-1])
            cur = cur[idx]
        elif isinstance(cur, list):
            cur = [item[tok] for item in cur if isinstance(item, dict) and tok in item]
        elif isinstance(cur, dict):
            cur = cur[tok]
        else:
            raise KeyError(f"cannot traverse '{tok}' on {type(cur).__name__}")
    return cur


def _strip_html(raw: str) -> str:
    txt = re.sub(r"(?is)<(script|style|noscript)[^>]*>.*?</\1>", " ", raw)
    txt = re.sub(r"(?s)<[^>]+>", " ", txt)
    txt = html_lib.unescape(txt)
    return re.sub(r"\s+", " ", txt).strip()


_JQ_SHIM_CODE = r'''#!/usr/bin/env python3
"""Zero-dependency Python fallback shim when host `jq` is not installed."""
import json, re, sys

raw_out = False
compact = False
expr = "."
files = []
args = sys.argv[1:]
i = 0
while i < len(args):
    a = args[i]
    if a in ("-r", "--raw-output"):
        raw_out = True
    elif a in ("-c", "--compact-output"):
        compact = True
    elif a in ("-e", "-M", "-S", "--monochrome-output"):
        pass
    elif expr == "." and not a.startswith("-"):
        expr = a
    elif not a.startswith("-"):
        files.append(a)
    i += 1

def eval_one(data, part):
    p = part.strip()
    if p in ("", "."):
        return data
    if p == "length":
        return len(data)
    if p == "keys":
        return sorted(data.keys()) if isinstance(data, dict) else list(range(len(data)))
    cur = data
    for tok in re.findall(r"[^.\[\]]+|\[\d+\]|\[\]", p.lstrip(".")):
        if tok == "[]":
            if isinstance(cur, dict):
                cur = list(cur.values())
        elif tok.startswith("[") and tok.endswith("]"):
            cur = cur[int(tok[1:-1])]
        elif isinstance(cur, list):
            cur = [x[tok] for x in cur if isinstance(x, dict) and tok in x]
        elif isinstance(cur, dict):
            cur = cur[tok]
        else:
            raise KeyError(tok)
    return cur

src = open(files[0], encoding="utf-8").read() if files else sys.stdin.read()
val = json.loads(src)
for stage in expr.split("|"):
    val = eval_one(val, stage)
if raw_out and isinstance(val, str):
    print(val)
else:
    print(json.dumps(val, indent=None if compact else 2))
'''


def _build_jq_shim_dir() -> str:
    shim_dir = Path(tempfile.gettempdir()) / "nulkast_llm_shims"
    shim_dir.mkdir(parents=True, exist_ok=True)
    jq_path = shim_dir / "jq"
    if not jq_path.exists() or jq_path.read_text(encoding="utf-8", errors="ignore") != _JQ_SHIM_CODE:
        jq_path.write_text(_JQ_SHIM_CODE, encoding="utf-8")
        jq_path.chmod(jq_path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return str(shim_dir)


def safe_workspace_path(workspace: Path, rel: str) -> Path:
    p = (workspace / rel).resolve()
    ws = workspace.resolve()
    if p != ws and ws not in p.parents:
        raise ValueError(f"Path '{rel}' escapes workspace {ws}")
    return p


def show_colored_diff(path_str: str, old: str, new: str) -> None:
    diff = list(
        difflib.unified_diff(
            old.splitlines(), new.splitlines(), fromfile=f"a/{path_str}", tofile=f"b/{path_str}", lineterm=""
        )
    )
    if not diff:
        return
    for line in diff[:60]:
        if line.startswith("+") and not line.startswith("+++"):
            print(f"{C_GREEN}{line}{C_RESET}")
        elif line.startswith("-") and not line.startswith("---"):
            print(f"{C_RED}{line}{C_RESET}")
        elif line.startswith("@@"):
            print(f"{C_CYAN}{line}{C_RESET}")
        else:
            print(f"{C_DIM}{line}{C_RESET}")
    if len(diff) > 60:
        print(f"{C_DIM}... ({len(diff) - 60} more diff lines){C_RESET}")


class WorkspaceTools:
    def __init__(
        self,
        workspace: Path,
        auto_approve_shell: bool = False,
        auto_approve_web: bool | None = None,
        context_manager=None,
        skill_loader=None,
        subagent_runner=None,
        verbose: bool = True,
    ) -> None:
        self.workspace = workspace.resolve()
        self.auto_approve_shell = auto_approve_shell
        self.auto_approve_web = auto_approve_shell if auto_approve_web is None else auto_approve_web
        self.context_manager = context_manager
        self.skill_loader = skill_loader
        self.subagent_runner = subagent_runner
        self.verbose = verbose
        self.undo_stack: list[tuple[Path, str | None]] = []
        self.files_touched: list[str] = []
        self._proc_lock = threading.Lock()
        self._active_proc: subprocess.Popen | None = None

    def abort_active_command(self) -> None:
        """Immediately terminate any active `run_command` process group (e.g. on Esc)."""
        with self._proc_lock:
            proc = self._active_proc
        if proc is None:
            return
        try:
            if hasattr(os, "killpg"):
                os.killpg(proc.pid, signal.SIGKILL)
            else:
                proc.kill()
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass

    def _track_file(self, rel_path: str) -> None:
        if rel_path not in self.files_touched:
            self.files_touched.append(rel_path)

    def undo_last(self) -> str:
        if not self.undo_stack:
            return "Nothing to undo."
        path, prev = self.undo_stack.pop()
        rel = path.relative_to(self.workspace)
        if prev is None:
            if path.exists():
                path.unlink()
            return f"Reverted: deleted newly created {rel}"
        path.write_text(prev, encoding="utf-8")
        return f"Reverted: restored {rel}"

    def execute(self, name: str, args: dict) -> str:
        try:
            if name == "list_dir":
                target = safe_workspace_path(self.workspace, args.get("path", "."))
                if not target.is_dir():
                    return f"Error: {target} is not a directory"
                entries = sorted(target.iterdir(), key=lambda p: (not p.is_dir(), p.name))
                lines = [
                    f"{'[dir] ' if e.is_dir() else '      '}{e.name}"
                    for e in entries
                    if e.name not in SKIP_DIRS
                ]
                return "\n".join(lines[:100]) or "(empty directory)"

            if name == "read_file":
                p = safe_workspace_path(self.workspace, args["path"])
                if not p.is_file():
                    return f"Error: file not found: {args['path']}"
                self._track_file(args["path"])
                lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
                total_lines = len(lines)
                s = max(1, int(args.get("start_line", 1)))
                e = min(total_lines, int(args.get("end_line", s + 199)))
                max_chars = max(500, min(20000, int(args.get("max_chars", 6000))))
                out: list[str] = []
                used_chars = 0
                actual_end = s - 1
                truncated = False
                for i in range(s, e + 1):
                    row = f"{i}: {lines[i - 1]}"
                    if len(row) > max_chars and not out:
                        # Single giant line (e.g. minified JS/JSON): slice safely so we never blow context
                        out.append(row[:max_chars] + f" ... [line {i} truncated at {max_chars} chars]")
                        actual_end = i
                        truncated = True
                        break
                    if out and used_chars + len(row) + 1 > max_chars:
                        truncated = True
                        break
                    out.append(row)
                    used_chars += len(row) + 1
                    actual_end = i
                header = f"File: {args['path']} (lines {s}-{max(s, actual_end)} of {total_lines})"
                body = "\n".join(out)
                if truncated or actual_end < total_lines:
                    next_line = actual_end + 1
                    if next_line <= total_lines:
                        body += (
                            f"\n... [capped at {max_chars} chars; showing lines {s}-{actual_end} of {total_lines}. "
                            f"Call read_file(path=\"{args['path']}\", start_line={next_line}) to continue]"
                        )
                return f"{header}\n{body}"

            if name == "write_file":
                p = safe_workspace_path(self.workspace, args["path"])
                old = p.read_text(encoding="utf-8", errors="replace") if p.exists() else None
                new = args["content"]
                self.undo_stack.append((p, old))
                self._track_file(args["path"])
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(new, encoding="utf-8")
                if self.verbose:
                    show_colored_diff(args["path"], old or "", new)
                return f"Wrote {len(new)} bytes to {args['path']}."

            if name == "edit_file":
                p = safe_workspace_path(self.workspace, args["path"])
                if not p.is_file():
                    return f"Error: file not found: {args['path']}"
                old = p.read_text(encoding="utf-8")
                target_txt = args["target"]
                replace_all = bool(args.get("replace_all", False))
                if not target_txt:
                    return f"Error: empty target text for {args['path']}"
                if target_txt not in old:
                    hint = ""
                    first_nonempty = next((ln.strip() for ln in target_txt.splitlines() if ln.strip()), "")
                    if first_nonempty:
                        for idx, ln in enumerate(old.splitlines(), 1):
                            if first_nonempty in ln:
                                hint = (
                                    f" Hint: similar text appears around line {idx}: `{ln.strip()[:100]}`. "
                                    f"Call read_file(path=\"{args['path']}\", start_line={max(1, idx - 3)}, end_line={idx + 12}) "
                                    "and match exact indentation/newlines."
                                )
                                break
                    return f"Error: target text not found in {args['path']}.{hint}"
                count = old.count(target_txt)
                if count > 1 and not replace_all:
                    match_lines: list[int] = []
                    pos = 0
                    while len(match_lines) < 5:
                        found = old.find(target_txt, pos)
                        if found == -1:
                            break
                        match_lines.append(old.count("\n", 0, found) + 1)
                        pos = found + max(1, len(target_txt))
                    return (
                        f"Error: target text matched {count} times in {args['path']} (lines {match_lines}). "
                        "Include more surrounding lines so target is unique, or pass replace_all=true."
                    )
                new = old.replace(target_txt, args["replacement"]) if replace_all else old.replace(target_txt, args["replacement"], 1)
                self.undo_stack.append((p, old))
                self._track_file(args["path"])
                p.write_text(new, encoding="utf-8")
                if self.verbose:
                    show_colored_diff(args["path"], old, new)
                return f"Edited {args['path']} successfully ({count if replace_all else 1} replacement(s))."

            if name == "grep_search":
                base = safe_workspace_path(self.workspace, args.get("path", "."))
                if not base.exists():
                    return f"Error: path not found: {args.get('path', '.')}"
                rx = re.compile(args["pattern"], re.IGNORECASE)
                hits = []
                if base.is_file():
                    files_to_scan = [base]
                else:
                    files_to_scan = []
                    for root, dirs, files in os.walk(base):
                        dirs[:] = sorted(d for d in dirs if d not in SKIP_DIRS)
                        for fn in sorted(files):
                            files_to_scan.append(Path(root) / fn)
                for fp in files_to_scan:
                    try:
                        for idx, ln in enumerate(fp.read_text(encoding="utf-8", errors="ignore").splitlines(), 1):
                            if rx.search(ln):
                                hits.append(f"{fp.relative_to(self.workspace)}:{idx}: {ln.strip()[:140]}")
                                if len(hits) >= 40:
                                    hits.append("... [truncated at 40 matches; narrow pattern or path]")
                                    return "\n".join(hits)
                    except Exception:
                        continue
                return "\n".join(hits) or "No matches found."

            if name == "create_document":
                p = safe_workspace_path(self.workspace, args["path"])
                fmt = args.get("format", "md").lower()
                title = args.get("title", "Document")
                body = args.get("content", "")
                old = p.read_text(encoding="utf-8", errors="replace") if p.exists() else None
                if fmt == "html":
                    doc = (
                        f"<!doctype html>\n<html lang=\"en\"><head><meta charset=\"utf-8\">"
                        f"<title>{html_lib.escape(title)}</title>"
                        f"<style>body{{font-family:system-ui,sans-serif;max-width:860px;margin:40px auto;padding:0 20px;line-height:1.6;color:#1e293b;}}"
                        f"pre{{background:#f1f5f9;padding:12px;border-radius:6px;overflow:auto;}}</style>"
                        f"</head><body><h1>{html_lib.escape(title)}</h1>\n{body}\n</body></html>\n"
                    )
                elif fmt == "md":
                    doc = body if body.lstrip().startswith("#") else f"# {title}\n\n{body}\n"
                else:
                    doc = body
                self.undo_stack.append((p, old))
                self._track_file(args["path"])
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(doc, encoding="utf-8")
                return f"Created {fmt.upper()} document at {args['path']} ({len(doc)} bytes)."

            if name == "web_fetch":
                url = str(args["url"]).strip()
                parsed = urllib.parse.urlparse(url)
                if parsed.scheme not in ("http", "https") or not parsed.netloc:
                    return f"Error: web_fetch only allows http:// or https:// URLs (got {url!r})"
                if not self.auto_approve_web:
                    if sys.stdin.isatty():
                        ans = input(f"{C_YELLOW}Allow web fetch `{url}`? [y]es / [n]o / [a]lways: {C_RESET}").strip().lower()
                        if ans == "a":
                            self.auto_approve_web = True
                        elif ans != "y":
                            return "Web fetch cancelled by user."
                    else:
                        return "Web fetch requires interactive approval."
                req = urllib.request.Request(
                    url,
                    headers={"User-Agent": "NulKast-LLM-Agent/1.0 (Python-stdlib)", "Accept": "application/json, text/plain, text/html"},
                )
                try:
                    with urllib.request.urlopen(req, timeout=15) as r:
                        ctype = r.headers.get("Content-Type", "")
                        raw_bytes = r.read(262144)
                        body = raw_bytes.decode("utf-8", errors="replace")
                except urllib.error.HTTPError as e:
                    return f"HTTP {e.code} fetching {url}: {e.read().decode('utf-8', errors='replace')[:400]}"

                jpath = args.get("json_path")
                if "json" in ctype.lower() or body.lstrip().startswith(("{", "[")):
                    try:
                        parsed_json = json.loads(body)
                        if jpath:
                            extracted = extract_json_path(parsed_json, str(jpath))
                            return f"URL: {url}\njson_path({jpath}):\n{json.dumps(extracted, indent=2)[:3500]}"
                        return f"URL: {url}\n{json.dumps(parsed_json, indent=2)[:3500]}"
                    except Exception as je:
                        if jpath:
                            return f"JSON path error ({jpath}) on {url}: {je}"
                if "<html" in body.lower() or "text/html" in ctype.lower():
                    body = _strip_html(body)
                return f"URL: {url}\n{body[:3500]}"

            if name == "run_command":
                cmd = args["command"]
                if not self.auto_approve_shell:
                    if sys.stdin.isatty():
                        ans = input(f"{C_YELLOW}Allow shell command `{cmd}`? [y]es / [n]o / [a]lways: {C_RESET}").strip().lower()
                        if ans == "a":
                            self.auto_approve_shell = True
                        elif ans != "y":
                            return "Command cancelled by user."
                    else:
                        return "Command requires interactive approval."
                env = os.environ.copy()
                if re.search(r"\bjq\b", cmd) and shutil.which("jq") is None:
                    # Transparent Python fallback when host `jq` is not installed!
                    env["PATH"] = _build_jq_shim_dir() + os.pathsep + env.get("PATH", "")
                proc = subprocess.Popen(
                    cmd,
                    shell=True,
                    cwd=self.workspace,
                    env=env,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    start_new_session=True,
                )
                with self._proc_lock:
                    self._active_proc = proc
                try:
                    stdout, stderr = proc.communicate(timeout=60)
                except KeyboardInterrupt:
                    self.abort_active_command()
                    try:
                        proc.wait(timeout=2)
                    except subprocess.TimeoutExpired:
                        pass
                    raise
                except subprocess.TimeoutExpired:
                    self.abort_active_command()
                    try:
                        proc.communicate(timeout=2)
                    except Exception:
                        pass
                    return "Error: command timed out after 60s (process group terminated)."
                finally:
                    with self._proc_lock:
                        if self._active_proc is proc:
                            self._active_proc = None
                out = (stdout + ("\nSTDERR:\n" + stderr if stderr else "")).strip()
                return f"Exit code: {proc.returncode}\n{out[:4000]}"

            if name == "search_history":
                if self.context_manager is None:
                    return "Session history store not attached."
                hits = self.context_manager.search_history(
                    args.get("query", ""),
                    limit=int(args.get("limit", 6)),
                    all_sessions=bool(args.get("all_sessions", False)),
                )
                if not hits:
                    return "No matching turns in session history."
                lines = []
                for h in hits:
                    tag = f" {h['tool_name']}({h['tool_path']})" if h["tool_name"] else ""
                    sid = h.get("session_id")
                    sid_tag = f" sess={sid}" if (sid and sid != self.context_manager.session_id) else ""
                    lines.append(f"[turn #{h['turn_id']}{sid_tag} | {h['role']}{tag}] {h['snippet']}")
                return "\n".join(lines)

            if name == "read_turn":
                if self.context_manager is None:
                    return "Session history store not attached."
                raw_tid = str(args.get("turn_id", "")).strip().lstrip("#")
                if not raw_tid.isdigit():
                    return f"Invalid turn_id: {args.get('turn_id')!r}"
                turn = self.context_manager.read_turn(
                    int(raw_tid),
                    max_chars=int(args.get("max_chars", 3000)),
                    offset=int(args.get("offset", 0)),
                )
                if not turn:
                    return f"Turn #{raw_tid} not found in current session."
                tag = f" ({turn['tool_name']} {turn['tool_path']})" if turn["tool_name"] else ""
                return f"Turn #{turn['turn_id']} [{turn['role']}{tag}]:\n{turn['content']}"

            if name == "load_skill":
                if self.skill_loader is None:
                    return "Skills registry not attached."
                return self.skill_loader(str(args.get("name", "")))

            if name == "spawn_agent":
                if self.subagent_runner is None:
                    return "Subagent runner not attached."
                return self.subagent_runner(
                    task=str(args.get("task", "")),
                    role=str(args.get("role", "research") or "research"),
                    readonly_override=args.get("readonly"),
                    model_override=args.get("model"),
                )

            return f"Unknown tool: {name}"
        except Exception as e:
            return f"Tool error ({name}): {e}"
