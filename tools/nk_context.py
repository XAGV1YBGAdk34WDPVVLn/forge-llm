#!/usr/bin/env python3
"""NulKast-LLM Context, Compaction & SQLite WAL + FTS5 Session Engine.

Architecture:
- Non-destructive SQLite WAL + FTS5 session persistence (lossless raw transcript always retained)
- Prefix-pinned prompt layout: `messages[0]` (system + tools + repo map) stays byte-for-byte
  immutable across compactions so NkStream's VRAM KV/SSM prefix cache never invalidates!
- WorkingSet file-read deduplication: older `read_file` outputs for a path are superseded
  lazily during `/shake` or `enforce_budget()` (keeping normal edits strictly append-only so
  NkStream's VRAM KV/SSM prefix cache stays 100% hot across multi-step edit loops).
- Stage 1 (`/shake`): Salience-aware mechanical elision of verbose tool outputs with exact
  `turn_id` pointers for lossless `read_turn(id)` / `search_history(query)` recall.
- Stage 2 (`/compact` / auto-compact): Structured 7-section engineering handoff (User Requests,
  Verified Progress, Errors & Fixes, Active Working Set, Constraints, Next Steps, Recall Pointer)
  with deterministic zero-LLM fast mode and grounded `--llm` mode.
"""

from __future__ import annotations

import datetime
import json
import os
import re
import sqlite3
import uuid
from pathlib import Path
from typing import Callable

DEFAULT_DB_PATH = Path.home() / ".nk_sessions.db"
SKIP_DIRS = {".git", "target", "node_modules", "__pycache__", ".venv", "venv", "dist", "build"}
SIG_RE = re.compile(
    r"^\s*(?:pub\s+)?(?:async\s+)?(?:fn|struct|enum|trait|impl|def|class|function|export\s+(?:async\s+)?function|export\s+class)\s+([A-Za-z0-9_<>:]+)"
)
CONSTRAINT_RE = re.compile(
    r"\b(never|always|must|do not|don't|dont|only|strictly|forbidden|rule|constraint|requirement)\b",
    re.IGNORECASE,
)
ERROR_RE = re.compile(
    r"(Exit code:\s*[1-9]\d*|Traceback|AssertionError|Error:|FAILED|error\[E\d+\]|panicked at)",
    re.IGNORECASE,
)
PASS_RE = re.compile(r"(Exit code:\s*0|\bPASS\b|\bpassed\b|0 failed|ok\.)", re.IGNORECASE)
THINK_BLOCK_RE = re.compile(r"(?is)<think>.*?</think>|\[THINK\].*?\[/THINK\]")
READ_RANGE_RE = re.compile(r"^File: .*\(lines (\d+)-(\d+) of \d+\)")


def strip_think_blocks(text: str) -> str:
    """Strip closed `<think>...</think>` / `[THINK]...[/THINK]` blocks from assistant turns.

    Matches Qwen3/Qwen4's chat template contract: keeping verbatim thinking traces from
    earlier turns bloats context by 2x-4x and triggers premature compaction.
    """
    if not text or ("<think>" not in text.lower() and "[think]" not in text.lower()):
        return text
    cleaned = THINK_BLOCK_RE.sub("", text).strip()
    return cleaned


def _parse_read_file_range(content: str) -> tuple[int, int] | None:
    first = content.splitlines()[0] if content else ""
    m = READ_RANGE_RE.match(first)
    if not m:
        return None
    return int(m.group(1)), int(m.group(2))


def build_repo_map(workspace: Path, max_chars: int = 1400) -> str:
    """Aider-inspired compact structural repo map (file paths + top symbol signatures)."""
    lines: list[str] = []
    used = 0
    for root, dirs, files in os.walk(workspace):
        dirs[:] = sorted(d for d in dirs if d not in SKIP_DIRS)
        for fn in sorted(files):
            fp = Path(root) / fn
            if fp.suffix not in {".rs", ".py", ".ts", ".tsx", ".js", ".go", ".c", ".cpp", ".h", ".toml", ".md"}:
                continue
            rel = str(fp.relative_to(workspace))
            sigs: list[str] = []
            if fp.suffix in {".rs", ".py", ".ts", ".tsx", ".js", ".go"}:
                try:
                    for ln in fp.read_text(encoding="utf-8", errors="ignore").splitlines()[:200]:
                        m = SIG_RE.match(ln)
                        if m:
                            sigs.append(m.group(1))
                            if len(sigs) >= 6:
                                break
                except Exception:
                    pass
            entry = f"- {rel}" + (f": {', '.join(sigs)}" if sigs else "")
            if used + len(entry) + 1 > max_chars:
                lines.append("... (repo map truncated to token budget)")
                return "\n".join(lines)
            lines.append(entry)
            used += len(entry) + 1
    return "\n".join(lines) or "(empty workspace)"


def load_project_rules(workspace: Path, max_chars: int = 1200) -> str | None:
    """Claude Code-inspired pinned project rules loader (NULKAST.md -> AGENTS.md -> CLAUDE.md)."""
    for fname in ("NULKAST.md", "AGENTS.md", "CLAUDE.md"):
        p = workspace / fname
        if p.is_file():
            txt = p.read_text(encoding="utf-8", errors="ignore").strip()
            if txt:
                return f"# Pinned Project Rules ({fname})\n" + txt[:max_chars]
    return None


def estimate_tokens(text: str) -> int:
    """Conservative token estimator (~3.0 chars/token for code/Markdown/JSON + framing overhead)."""
    if not text:
        return 4
    return max(1, int(len(text) / 3.0)) + 4


def estimate_messages_tokens(messages: list[dict]) -> int:
    total = 0
    for m in messages:
        total += estimate_tokens(str(m.get("content", "")))
        if m.get("tool_calls"):
            total += estimate_tokens(json.dumps(m["tool_calls"]))
    return total


def score_message_salience(msg: dict) -> int:
    """Deterministic salience score (0..100) for smart eviction & structured handoff extraction."""
    role = msg.get("role", "")
    content = str(msg.get("content", ""))
    tname = msg.get("_tool_name") or ""
    score = 30

    if content.startswith("[elided") or content.startswith("[superseded"):
        return 5

    if role == "user":
        score = 55
        if CONSTRAINT_RE.search(content):
            score += 35
    elif role == "tool":
        if ERROR_RE.search(content):
            score = 80
        elif tname in ("write_file", "edit_file", "create_document"):
            score = 65
        elif tname == "run_command" and PASS_RE.search(content):
            score = 50
        elif tname in ("list_dir", "grep_search"):
            score = 20
        else:
            score = 30
    elif role == "assistant":
        score = 45
        if msg.get("tool_calls"):
            score += 10
        if ERROR_RE.search(content):
            score += 15
    return max(0, min(100, score))


def _sanitize_fts_query(query: str) -> str:
    """Convert free-form user/model search query into a safe SQLite FTS5 MATCH expression."""
    tokens = re.findall(r"[A-Za-z0-9_./:-]+", query)
    if not tokens:
        return ""
    return " OR ".join(f'"{t.replace(chr(34), "")}"' for t in tokens[:10])


class ContextManager:
    def __init__(
        self,
        workspace: Path,
        db_path: Path = DEFAULT_DB_PATH,
        context_window: int = 16384,
        reserve_tokens: int | None = None,
        keep_recent_msgs: int = 6,
    ) -> None:
        self.workspace = str(workspace.resolve())
        self.db_path = db_path
        self.context_window = max(512, int(context_window))
        self.reserve_tokens = (
            int(reserve_tokens)
            if reserve_tokens is not None
            else min(3072, max(1024, self.context_window // 6))
        )
        self.keep_recent_msgs = keep_recent_msgs
        self.session_id: str = ""
        self.active_messages: list[dict] = []
        self.compaction_summary: str | None = None
        self.structured_state: dict[str, list[str]] = {
            "user_requests": [],
            "verified_progress": [],
            "errors_and_fixes": [],
            "constraints": [],
            "last_report": [],
        }
        self.last_prompt_tokens: int | None = None
        self.working_set: dict[str, dict] = {}
        self.dedup_saved_tokens: int = 0
        self._fts_enabled: bool = False
        self._db: sqlite3.Connection | None = None
        self._init_db()
        self.new_session()

    def sync_context_window(self, max_seq: int) -> None:
        """Dynamically align client compaction budget with the live NulKast-LLM server `max_seq`."""
        if max_seq >= 512:
            self.context_window = int(max_seq)
            self.reserve_tokens = min(3072, max(1024, self.context_window // 6))

    def _conn(self) -> sqlite3.Connection:
        if self._db is None:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(self.db_path, check_same_thread=False)
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA synchronous=NORMAL;")
            self._db = conn
        return self._db

    def close(self) -> None:
        if self._db is not None:
            try:
                self._db.close()
            except Exception:
                pass
            self._db = None

    def _init_db(self) -> None:
        with self._conn() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    id TEXT PRIMARY KEY,
                    workspace TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    title TEXT NOT NULL DEFAULT ''
                );
                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    tool_calls TEXT,
                    tool_name TEXT,
                    tool_path TEXT,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS compactions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    summary TEXT NOT NULL,
                    tokens_before INTEGER NOT NULL,
                    tokens_after INTEGER NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_msg_session ON messages(session_id, id);
                """
            )
            # Schema migration for pre-existing DBs created before tool_name/tool_path columns existed
            cols = {row[1] for row in conn.execute("PRAGMA table_info(messages)").fetchall()}
            if "tool_name" not in cols:
                conn.execute("ALTER TABLE messages ADD COLUMN tool_name TEXT")
            if "tool_path" not in cols:
                conn.execute("ALTER TABLE messages ADD COLUMN tool_path TEXT")
            ccols = {row[1] for row in conn.execute("PRAGMA table_info(compactions)").fetchall()}
            if "state_json" not in ccols:
                conn.execute("ALTER TABLE compactions ADD COLUMN state_json TEXT")

            # Lossless FTS5 full-text index across all raw messages & tool outputs (auto-backfills legacy DBs!)
            try:
                conn.execute(
                    """
                    CREATE VIRTUAL TABLE IF NOT EXISTS messages_fts USING fts5(
                        session_id UNINDEXED,
                        role,
                        content,
                        tool_name,
                        tool_path
                    )
                    """
                )
                conn.execute(
                    """
                    INSERT INTO messages_fts (rowid, session_id, role, content, tool_name, tool_path)
                    SELECT id, session_id, role, content, COALESCE(tool_name, ''), COALESCE(tool_path, '')
                    FROM messages
                    WHERE id NOT IN (SELECT rowid FROM messages_fts)
                    """
                )
                self._fts_enabled = True
            except sqlite3.OperationalError:
                self._fts_enabled = False

    def _now(self) -> str:
        return datetime.datetime.now(datetime.timezone.utc).isoformat()

    def new_session(self, title: str = "") -> str:
        self.session_id = uuid.uuid4().hex[:10]
        self.active_messages = []
        self.compaction_summary = None
        self.structured_state = {
            "user_requests": [],
            "verified_progress": [],
            "errors_and_fixes": [],
            "constraints": [],
            "last_report": [],
        }
        self.last_prompt_tokens = None
        self.working_set = {}
        self.dedup_saved_tokens = 0
        now = self._now()
        with self._conn() as conn:
            conn.execute(
                "INSERT INTO sessions (id, workspace, created_at, updated_at, title) VALUES (?, ?, ?, ?, ?)",
                (self.session_id, self.workspace, now, now, title),
            )
        return self.session_id

    def list_sessions(
        self,
        limit: int = 15,
        workspace_only: bool = False,
        non_empty_only: bool = False,
    ) -> list[dict]:
        where_clauses: list[str] = []
        q_params: list = []
        if workspace_only:
            where_clauses.append("s.workspace = ?")
            q_params.append(self.workspace)
        if non_empty_only:
            where_clauses.append("(SELECT COUNT(*) FROM messages m WHERE m.session_id = s.id) > 0")
        where_sql = ("WHERE " + " AND ".join(where_clauses)) if where_clauses else ""
        q_params.append(limit)
        with self._conn() as conn:
            rows = conn.execute(
                f"""
                SELECT s.id, s.workspace, s.updated_at, s.title,
                       (SELECT COUNT(*) FROM messages m WHERE m.session_id = s.id) AS msg_cnt,
                       (SELECT COUNT(*) FROM compactions c WHERE c.session_id = s.id) AS cmp_cnt
                FROM sessions s
                {where_sql}
                ORDER BY s.updated_at DESC
                LIMIT ?
                """,
                tuple(q_params),
            ).fetchall()
        return [
            {
                "id": r[0],
                "workspace": r[1],
                "updated_at": r[2],
                "title": r[3] or "(untitled)",
                "messages": r[4],
                "compactions": r[5],
            }
            for r in rows
        ]

    def latest_workspace_session(self, exclude_current: bool = True) -> dict | None:
        """Return the most recent non-empty session for the current workspace."""
        for s in self.list_sessions(limit=10, workspace_only=True, non_empty_only=True):
            if exclude_current and s["id"] == self.session_id:
                continue
            return s
        return None

    def delete_if_empty(self, session_id: str) -> None:
        """Remove an unused 0-message session stub (e.g. when immediately resuming another session)."""
        with self._conn() as conn:
            cnt = conn.execute(
                "SELECT COUNT(*) FROM messages WHERE session_id = ?", (session_id,)
            ).fetchone()[0]
            if cnt == 0:
                conn.execute("DELETE FROM sessions WHERE id = ?", (session_id,))

    def recent_workspace_brief(self, limit: int = 3, max_chars: int = 480) -> str:
        """Ultra-compact pointer (~35-60 tokens) to recent non-empty sessions in this workspace.

        Injected once into immutable `messages[0]` for fresh sessions so the agent knows what was
        done previously and can drill in via `search_history(query, all_sessions=true)` on demand.
        Returns "" if there are no prior sessions in this workspace (0 tokens).
        """
        prior = [
            s for s in self.list_sessions(limit=limit + 2, workspace_only=True, non_empty_only=True)
            if s["id"] != self.session_id
        ][:limit]
        if not prior:
            return ""
        lines = ["# Recent Workspace Sessions (call `search_history(query, all_sessions=true)` if referencing prior work)"]
        used = len(lines[0])
        with self._conn() as conn:
            for s in prior:
                frows = conn.execute(
                    """
                    SELECT DISTINCT tool_path FROM messages
                    WHERE session_id = ? AND tool_path IS NOT NULL AND tool_path != ''
                    ORDER BY id DESC LIMIT 3
                    """,
                    (s["id"],),
                ).fetchall()
                files = [r[0] for r in frows if r[0]]
                file_tag = f" [files: {', '.join(files)}]" if files else ""
                day = (s["updated_at"] or "")[:10]
                entry = f"- {s['id']} ({day}, {s['messages']} msgs): {s['title'][:70]}{file_tag}"
                if used + len(entry) + 1 > max_chars:
                    break
                lines.append(entry)
                used += len(entry) + 1
        return "\n".join(lines) if len(lines) > 1 else ""

    def resume_session(self, session_id: str) -> bool:
        with self._conn() as conn:
            row = conn.execute("SELECT id FROM sessions WHERE id = ?", (session_id,)).fetchone()
            if not row:
                return False
            cmp_row = conn.execute(
                "SELECT summary, state_json FROM compactions WHERE session_id = ? ORDER BY id DESC LIMIT 1",
                (session_id,),
            ).fetchone()
            msg_rows = conn.execute(
                "SELECT id, role, content, tool_calls, tool_name, tool_path FROM messages WHERE session_id = ? ORDER BY id ASC",
                (session_id,),
            ).fetchall()

        self.session_id = session_id
        self.compaction_summary = cmp_row[0] if cmp_row else None
        self.structured_state = {
            "user_requests": [],
            "verified_progress": [],
            "errors_and_fixes": [],
            "constraints": [],
            "last_report": [],
        }
        if cmp_row and cmp_row[1]:
            try:
                loaded = json.loads(cmp_row[1])
                for k in self.structured_state:
                    if isinstance(loaded.get(k), list):
                        self.structured_state[k] = [str(x) for x in loaded[k]]
            except json.JSONDecodeError:
                pass
        self.working_set = {}
        msgs = []
        for mid, role, content, tc_json, tname, tpath in msg_rows:
            active_content = content
            if role == "assistant":
                stripped = strip_think_blocks(content)
                if stripped or tc_json:
                    active_content = stripped
            m: dict = {"role": role, "content": active_content, "_turn_id": mid}
            if tc_json:
                m["tool_calls"] = json.loads(tc_json)
            if tname:
                m["_tool_name"] = tname
            if tpath:
                m["_tool_path"] = tpath
                self.working_set[tpath] = {"turn_id": mid, "action": tname or role}
            if role == "tool" and tname == "read_file":
                rng = _parse_read_file_range(content)
                if rng:
                    m["_tool_range"] = rng
            msgs.append(m)
        self.active_messages = msgs[-self.keep_recent_msgs:] if self.compaction_summary else msgs
        self.last_prompt_tokens = None
        return True

    def dedup_working_set(self) -> tuple[int, int]:
        """Lazily supersede stale `read_file` outputs when a later turn mutated the same file
        or re-read overlapping lines.

        Called during `/shake` and `enforce_budget()` (NOT eagerly on every `append()`) so
        multi-step edit loops stay strictly append-only and keep 100% VRAM KV/SSM prefix cache hits.
        Disjoint paginated `read_file` chunks (e.g. lines 1-149 followed by 150-278) are preserved.
        """
        pruned = 0
        saved = 0
        n = len(self.active_messages)
        for i in range(n):
            m = self.active_messages[i]
            if (
                m.get("role") != "tool"
                or m.get("_tool_name") != "read_file"
                or not m.get("_tool_path")
                or str(m.get("content", "")).startswith(("[elided", "[superseded"))
            ):
                continue
            tool_path = m["_tool_path"]
            old_range = m.get("_tool_range")
            superseder: tuple[str, int] | None = None
            for j in range(i + 1, n):
                later = self.active_messages[j]
                if later.get("role") != "tool" or later.get("_tool_path") != tool_path:
                    continue
                lname = later.get("_tool_name") or ""
                if lname in ("write_file", "edit_file", "create_document"):
                    superseder = (lname, int(later.get("_turn_id", 0)))
                    break
                if lname == "read_file":
                    new_range = later.get("_tool_range")
                    if old_range is not None and new_range is not None:
                        if new_range[0] > old_range[1] or old_range[0] > new_range[1]:
                            continue
                    superseder = (lname, int(later.get("_turn_id", 0)))
                    break
            if superseder is not None:
                old_len = estimate_tokens(m["content"])
                old_id = m.get("_turn_id", "?")
                sname, stid = superseder
                m["content"] = (
                    f"[superseded turn #{old_id}: older read_file({tool_path}) replaced by "
                    f"{sname} at turn #{stid} — call read_turn({old_id}) if needed]"
                )
                saved += max(0, old_len - estimate_tokens(m["content"]))
                pruned += 1
        if pruned > 0:
            self.dedup_saved_tokens += saved
            self.last_prompt_tokens = None
        return pruned, saved

    def append(
        self,
        role: str,
        content: str,
        tool_calls: list[dict] | None = None,
        tool_name: str | None = None,
        tool_path: str | None = None,
    ) -> int:
        now = self._now()
        with self._conn() as conn:
            cur = conn.execute(
                """
                INSERT INTO messages (session_id, role, content, tool_calls, tool_name, tool_path, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    self.session_id,
                    role,
                    content,
                    json.dumps(tool_calls) if tool_calls else None,
                    tool_name,
                    tool_path,
                    now,
                ),
            )
            turn_id = int(cur.lastrowid)
            if self._fts_enabled:
                fts_content = strip_think_blocks(content) if role == "assistant" else content
                if not fts_content:
                    fts_content = content
                conn.execute(
                    "INSERT INTO messages_fts (rowid, session_id, role, content, tool_name, tool_path) VALUES (?, ?, ?, ?, ?, ?)",
                    (turn_id, self.session_id, role, fts_content, tool_name or "", tool_path or ""),
                )
            if role == "user":
                title = content.strip().splitlines()[0][:60] if content.strip() else "(empty)"
                conn.execute(
                    "UPDATE sessions SET updated_at = ?, title = CASE WHEN title = '' THEN ? ELSE title END WHERE id = ?",
                    (now, title, self.session_id),
                )
            else:
                conn.execute("UPDATE sessions SET updated_at = ? WHERE id = ?", (now, self.session_id))

        # When a new user turn begins, strip `<think>` blocks from all prior assistant turns
        # (matches Qwen4 `preserve_thinking=false` and prevents cross-turn thinking bloat).
        if role == "user":
            for prev in self.active_messages:
                if prev.get("role") == "assistant" and isinstance(prev.get("content"), str):
                    stripped_prev = strip_think_blocks(prev["content"])
                    if stripped_prev or prev.get("tool_calls"):
                        prev["content"] = stripped_prev

        active_content = content
        if role == "assistant" and not tool_calls:
            # Final assistant turn (no tool calls): strip `<think>` immediately so Turn N+1 stays lean.
            stripped = strip_think_blocks(content)
            if stripped:
                active_content = stripped

        msg: dict = {"role": role, "content": active_content, "_turn_id": turn_id}
        if tool_calls:
            msg["tool_calls"] = tool_calls
        if tool_name:
            msg["_tool_name"] = tool_name
        if tool_path:
            msg["_tool_path"] = tool_path
        read_range = _parse_read_file_range(content) if (role == "tool" and tool_name == "read_file") else None
        if read_range:
            msg["_tool_range"] = read_range
        self.active_messages.append(msg)

        # Track active WorkingSet files (dedup runs lazily in /shake & enforce_budget
        # so normal edits stay strictly append-only and preserve 100% KV/SSM prefix cache hits).
        if role == "tool" and tool_path and tool_name in ("read_file", "write_file", "edit_file", "create_document"):
            self.working_set[tool_path] = {"turn_id": turn_id, "action": tool_name}
        return turn_id

    def search_history(self, query: str, limit: int = 6, all_sessions: bool = False) -> list[dict]:
        """Lossless FTS5 search across raw session history (current session, or all sessions in this workspace)."""
        q = query.strip()
        if not q:
            return []
        limit = max(1, min(20, int(limit)))

        def _query_scope(scope_all: bool) -> list:
            with self._conn() as conn:
                rows = []
                if self._fts_enabled:
                    fts_q = _sanitize_fts_query(q)
                    if fts_q:
                        try:
                            if scope_all:
                                rows = conn.execute(
                                    """
                                    SELECT m.id, m.role, m.tool_name, m.tool_path,
                                           snippet(messages_fts, 2, '[', ']', '...', 24) AS snip,
                                           m.created_at, m.session_id
                                    FROM messages_fts
                                    JOIN messages m ON m.id = messages_fts.rowid
                                    JOIN sessions s ON s.id = m.session_id
                                    WHERE s.workspace = ? AND messages_fts MATCH ?
                                    ORDER BY bm25(messages_fts), m.id DESC
                                    LIMIT ?
                                    """,
                                    (self.workspace, fts_q, limit),
                                ).fetchall()
                            else:
                                rows = conn.execute(
                                    """
                                    SELECT m.id, m.role, m.tool_name, m.tool_path,
                                           snippet(messages_fts, 2, '[', ']', '...', 24) AS snip,
                                           m.created_at, m.session_id
                                    FROM messages_fts
                                    JOIN messages m ON m.id = messages_fts.rowid
                                    WHERE messages_fts.session_id = ? AND messages_fts MATCH ?
                                    ORDER BY bm25(messages_fts), m.id DESC
                                    LIMIT ?
                                    """,
                                    (self.session_id, fts_q, limit),
                                ).fetchall()
                        except sqlite3.OperationalError:
                            rows = []
                if not rows:
                    like = f"%{q}%"
                    if scope_all:
                        rows = conn.execute(
                            """
                            SELECT m.id, m.role, m.tool_name, m.tool_path, substr(m.content, 1, 240), m.created_at, m.session_id
                            FROM messages m
                            JOIN sessions s ON s.id = m.session_id
                            WHERE s.workspace = ? AND (m.content LIKE ? OR COALESCE(m.tool_path, '') LIKE ?)
                            ORDER BY m.id DESC
                            LIMIT ?
                            """,
                            (self.workspace, like, like, limit),
                        ).fetchall()
                    else:
                        rows = conn.execute(
                            """
                            SELECT id, role, tool_name, tool_path, substr(content, 1, 240), created_at, session_id
                            FROM messages
                            WHERE session_id = ? AND (content LIKE ? OR COALESCE(tool_path, '') LIKE ?)
                            ORDER BY id DESC
                            LIMIT ?
                            """,
                            (self.session_id, like, like, limit),
                        ).fetchall()
                return rows

        rows = _query_scope(all_sessions)
        # If current session has no hits (e.g. brand-new fresh session), auto-fallback to workspace history.
        if not rows and not all_sessions:
            rows = _query_scope(True)
        return [
            {
                "turn_id": r[0],
                "role": r[1],
                "tool_name": r[2] or "",
                "tool_path": r[3] or "",
                "snippet": r[4],
                "created_at": r[5],
                "session_id": r[6],
            }
            for r in rows
        ]

    def read_turn(self, turn_id: int, max_chars: int = 3000, offset: int = 0) -> dict | None:
        """Exact lossless drill-down into any turn stored in SQLite WAL (current or prior workspace session)."""
        with self._conn() as conn:
            row = conn.execute(
                "SELECT id, role, content, tool_name, tool_path, created_at FROM messages WHERE session_id = ? AND id = ?",
                (self.session_id, int(turn_id)),
            ).fetchone()
            if not row:
                row = conn.execute(
                    """
                    SELECT m.id, m.role, m.content, m.tool_name, m.tool_path, m.created_at
                    FROM messages m
                    JOIN sessions s ON s.id = m.session_id
                    WHERE s.workspace = ? AND m.id = ?
                    """,
                    (self.workspace, int(turn_id)),
                ).fetchone()
        if not row:
            return None
        content = row[2]
        if row[1] == "assistant":
            visible = strip_think_blocks(content)
            if visible:
                content = visible
        start = max(0, min(len(content), int(offset)))
        end = min(len(content), start + max(100, int(max_chars)))
        chunk = content[start:end]
        truncated = end < len(content)
        return {
            "turn_id": row[0],
            "role": row[1],
            "tool_name": row[3] or "",
            "tool_path": row[4] or "",
            "content": chunk
            + (f"\n... (showing chars {start}-{end} of {len(content)}; call read_turn({row[0]}, offset={end}) for more)" if truncated else ""),
            "total_chars": len(content),
            "created_at": row[5],
        }

    def _clean_message(self, m: dict) -> dict:
        out = {"role": m["role"], "content": m["content"]}
        if m.get("tool_calls"):
            out["tool_calls"] = m["tool_calls"]
        return out

    def build_request_messages(self, base_system: str) -> list[dict]:
        """Prefix-pinned prompt assembly: `messages[0]` NEVER mutates across compactions!

        Keeping `messages[0]` byte-for-byte identical guarantees NkStream's VRAM
        system+tools KV/SSM prefix checkpoint hits 100% immediately after `/compact`.
        """
        msgs: list[dict] = [{"role": "system", "content": base_system}]
        if self.compaction_summary:
            msgs.append(
                {
                    "role": "user",
                    "content": f"# Prior Session Checkpoint (Session {self.session_id})\n{self.compaction_summary}",
                }
            )
            msgs.append(
                {
                    "role": "assistant",
                    "content": "Checkpoint loaded. Continuing from this state; I will call search_history or read_turn if I need verbatim earlier details.",
                }
            )
        msgs.extend(self._clean_message(m) for m in self.active_messages)
        return msgs

    def current_tokens(self, base_system: str = "", tool_overhead: int = 0) -> int:
        est = estimate_messages_tokens(self.build_request_messages(base_system)) + max(0, int(tool_overhead))
        return max(est, self.last_prompt_tokens or 0)

    def usage_pct(self, base_system: str = "", tool_overhead: int = 0) -> float:
        if self.context_window <= 0:
            return 0.0
        return min(100.0, (self.current_tokens(base_system, tool_overhead) / self.context_window) * 100.0)

    def needs_auto_compact(self, base_system: str = "", tool_overhead: int = 0) -> bool:
        threshold = max(256, self.context_window - self.reserve_tokens)
        return self.current_tokens(base_system, tool_overhead) >= threshold

    def trim_oversized_recent(
        self,
        base_system: str = "",
        target_tokens: int | None = None,
        tool_overhead: int = 0,
    ) -> tuple[int, int]:
        """Stage 3 hard guardrail: trim oversized recent tool outputs (e.g. parallel multi-file reads)
        to fit strictly under `target_tokens`. Full verbatim text stays lossless in SQLite FTS5.
        """
        threshold = max(256, self.context_window - self.reserve_tokens)
        target = target_tokens if target_tokens is not None else max(256, int(threshold * 0.85))
        before = estimate_messages_tokens(self.build_request_messages(base_system)) + max(0, int(tool_overhead))
        if before <= target:
            return 0, 0

        trimmed_count = 0
        # Pass 1: proportionally cap oversized tool outputs (largest first), keeping head + lossless pointer
        tool_indices = [
            i for i, m in enumerate(self.active_messages)
            if m.get("role") == "tool" and len(str(m.get("content", ""))) > 420
        ]
        if tool_indices:
            excess_tok = before - target
            tool_sizes = [(i, len(str(self.active_messages[i]["content"]))) for i in tool_indices]
            tool_sizes.sort(key=lambda pair: pair[1], reverse=True)
            total_reducible_chars = sum(max(0, sz - 360) for _, sz in tool_sizes)
            need_chars = int(excess_tok * 3.1) + 400
            if total_reducible_chars > 0:
                ratio = min(1.0, need_chars / total_reducible_chars)
                for idx, orig_len in tool_sizes:
                    reducible = max(0, orig_len - 360)
                    cut = int(reducible * ratio)
                    if cut < 120:
                        continue
                    keep_chars = max(320, orig_len - cut)
                    m = self.active_messages[idx]
                    raw = str(m["content"])
                    tid = m.get("_turn_id", "?")
                    tpath = m.get("_tool_path") or ""
                    path_hint = f' or read_file(path="{tpath}", start_line=...)' if tpath else ""
                    snippet = raw[:keep_chars].rstrip()
                    m["content"] = (
                        f"{snippet}\n... [trimmed from {orig_len} chars to fit {self.context_window}-tok context; "
                        f"full verbatim output saved in SQLite turn #{tid} — call read_turn({tid}){path_hint}]"
                    )
                    trimmed_count += 1

        # Pass 2: if still over target, greedily shrink the single largest tool/non-last message until under target
        for _ in range(len(self.active_messages) * 2):
            cur = estimate_messages_tokens(self.build_request_messages(base_system)) + max(0, int(tool_overhead))
            if cur <= target:
                break
            candidates = [
                (i, len(str(m.get("content", ""))))
                for i, m in enumerate(self.active_messages)
                if len(str(m.get("content", ""))) > 360
                and (m.get("role") == "tool" or i < len(self.active_messages) - 1)
            ]
            if not candidates:
                break
            idx, orig_len = max(candidates, key=lambda pair: pair[1])
            m = self.active_messages[idx]
            tid = m.get("_turn_id", "?")
            new_len = max(240, orig_len // 2)
            m["content"] = (
                f"{str(m['content'])[:new_len].rstrip()}\n"
                f"... [trimmed to fit context; call read_turn({tid}) for full verbatim text]"
            )
            trimmed_count += 1

        after = estimate_messages_tokens(self.build_request_messages(base_system)) + max(0, int(tool_overhead))
        if trimmed_count > 0:
            self.last_prompt_tokens = None
        return trimmed_count, max(0, before - after)

    def enforce_budget(
        self,
        base_system: str = "",
        files_touched: list[str] | None = None,
        tool_overhead: int = 0,
    ) -> dict:
        """Hard pre-send context budget gate (Stage 1 /shake -> Stage 2 /compact -> Stage 3 tail trim).

        Guarantees requests stay strictly under `context_window - reserve_tokens` even when a model
        issues multiple large parallel tool calls in a single turn.
        """
        threshold = max(256, self.context_window - self.reserve_tokens)
        target = max(256, int(threshold * 0.75))
        before = self.current_tokens(base_system, tool_overhead)
        if before < threshold:
            return {"action": "none", "tokens_before": before, "tokens_after": before}

        shook, shook_saved = self.shake()
        compacted = False
        trimmed = 0

        # Compact aggressively down to ~55-60% of threshold so we get a long runway of 100% KV
        # prefix cache hits instead of sawtooth-thrashing & busting the KV cache every 1-2 tool calls!
        compact_trigger = int(threshold * 0.60) if shook > 0 else int(threshold * 0.80)
        if self.current_tokens(base_system, tool_overhead) >= compact_trigger and len(self.active_messages) > self.keep_recent_msgs:
            # Only compact older slice if it holds meaningful tokens (avoid net-positive handoff bloat)
            older_tok = estimate_messages_tokens(self.active_messages[:-self.keep_recent_msgs])
            if older_tok >= 350:
                self.compact(files_touched=files_touched)
                compacted = True

        if self.current_tokens(base_system, tool_overhead) >= threshold:
            trimmed, _ = self.trim_oversized_recent(base_system, target_tokens=target, tool_overhead=tool_overhead)

        # Prevent stale `last_prompt_tokens` from pinning `usage_pct()` at 100% if estimated
        # tokens are already well below threshold after shake/compact/trim.
        est_after = estimate_messages_tokens(self.build_request_messages(base_system)) + max(0, int(tool_overhead))
        if (shook > 0 or compacted or trimmed > 0) or (
            self.last_prompt_tokens is not None and est_after < int(threshold * 0.70)
        ):
            self.last_prompt_tokens = None

        after = self.current_tokens(base_system, tool_overhead)
        action = "trim" if trimmed else ("compact" if compacted else ("shake" if shook else "none"))
        return {
            "action": action,
            "tokens_before": before,
            "tokens_after": after,
            "shook": shook,
            "shook_saved": shook_saved,
            "compacted": compacted,
            "trimmed": trimmed,
        }

    def shake(self, keep_last_n: int = 4) -> tuple[int, int]:
        """Stage 1 (`/shake`): Lazy WorkingSet dedup + salience-aware zero-LLM elision with `turn_id` pointers."""
        before = estimate_messages_tokens(self.active_messages)
        dedup_pruned, _ = self.dedup_working_set()
        cutoff = max(0, len(self.active_messages) - keep_last_n)
        pruned = dedup_pruned
        for i in range(cutoff):
            m = self.active_messages[i]
            content = str(m.get("content", ""))
            if m["role"] == "tool" and len(content) > 220 and not content.startswith(("[elided", "[superseded")):
                lines = content.splitlines()
                tid = m.get("_turn_id", "?")
                tname = m.get("_tool_name") or "tool"
                tpath = m.get("_tool_path") or ""
                tag = f"{tname}({tpath})" if tpath else tname
                if ERROR_RE.search(content):
                    # High-salience failure: keep error head + tail so agent never forgets why it failed
                    head = lines[0][:100] if lines else ""
                    tail = lines[-1][:100] if len(lines) > 1 else ""
                    m["content"] = (
                        f"[elided ERROR turn #{tid} | {tag} | {len(lines)} lines | "
                        f"{head} ... {tail} — call read_turn({tid}) for full trace]"
                    )
                else:
                    first = lines[0][:80] if lines else ""
                    m["content"] = (
                        f"[elided turn #{tid} | {tag} | {len(lines)} lines, {len(content)} chars | "
                        f"{first}... — call read_turn({tid}) or search_history() if needed]"
                    )
                pruned += 1
        after = estimate_messages_tokens(self.active_messages)
        if pruned > 0:
            # Clear cached server prompt token count so `current_tokens()` immediately reflects reclaimed space!
            self.last_prompt_tokens = None
        return pruned, max(0, before - after)

    def _merge_bounded(self, prev: list[str], added: list[str], cap: int) -> list[str]:
        merged = list(prev)
        seen = set(merged)
        for item in added:
            if item not in seen:
                merged.append(item)
                seen.add(item)
        return merged[-cap:]

    def _extract_structured_state(self, older: list[dict], files_touched: list[str] | None = None) -> tuple[str, dict[str, list[str]]]:
        """Build a lossless-feel, multi-compaction-safe 7-section deterministic state handoff.

        Merges cleanly per section across arbitrary compaction rounds so early user constraints
        and Error->Fix history are NEVER dropped or nested into repeated carryover headers.
        """
        new_requests: list[str] = []
        new_progress: list[str] = []
        new_errors: list[str] = []
        new_constraints: list[str] = []
        latest_report: str | None = None

        pending_error: str | None = None
        for m in older:
            role = m.get("role", "")
            raw_content = str(m.get("content", "")).strip()
            content = strip_think_blocks(raw_content) if role == "assistant" else raw_content
            tid = m.get("_turn_id", "?")
            tname = m.get("_tool_name") or ""
            tpath = m.get("_tool_path") or ""
            first_line = content.splitlines()[0][:140] if content else ""

            if role == "user" and first_line:
                new_requests.append(f"[#{tid}] {first_line}")
                if CONSTRAINT_RE.search(content):
                    new_constraints.append(f"[#{tid}] {first_line}")
            elif role == "tool":
                if ERROR_RE.search(content):
                    err_lines = [ln.strip() for ln in content.splitlines() if ln.strip()]
                    err_sig = err_lines[0][:100] if err_lines else first_line
                    if len(err_lines) > 1 and err_sig.lower().startswith("exit code:"):
                        err_sig = f"{err_sig} | {err_lines[1][:100]}"
                    pending_error = f"[#{tid} {tname or 'tool'}] {err_sig}"
                elif tname in ("write_file", "edit_file", "create_document"):
                    note = f"[#{tid}] {tname}({tpath or '?'})"
                    new_progress.append(note)
                    if pending_error:
                        new_errors.append(f"Error {pending_error} -> addressed by {note}")
                        pending_error = None
                elif tname == "run_command" and PASS_RE.search(content):
                    note = f"[#{tid}] command passed ({first_line})"
                    new_progress.append(note)
                    if pending_error:
                        new_errors.append(f"Error {pending_error} -> verified fixed at [#{tid}]")
                        pending_error = None
            elif role == "assistant" and first_line and not m.get("tool_calls"):
                new_progress.append(f"[#{tid}] {first_line}")
                if len(content) >= 160:
                    latest_report = f"[turn #{tid}]\n{content[:1800]}" + ("..." if len(content) > 1800 else "")

        if pending_error:
            new_errors.append(f"UNRESOLVED: {pending_error}")

        # If a later edit or passing command happened in this round, resolve any stale prior UNRESOLVED entries!
        prior_errors = list(self.structured_state["errors_and_fixes"])
        if not pending_error and any("edit_file(" in p or "write_file(" in p or "command passed" in p for p in new_progress):
            latest_fix = new_progress[-1]
            prior_errors = [
                (e.replace("UNRESOLVED: ", "Error ", 1) + f" -> resolved later by {latest_fix}")
                if e.startswith("UNRESOLVED: ")
                else e
                for e in prior_errors
            ]

        last_reports = [latest_report] if latest_report else list(self.structured_state.get("last_report", []))
        merged_state = {
            "user_requests": self._merge_bounded(self.structured_state["user_requests"], new_requests, 8),
            "verified_progress": self._merge_bounded(self.structured_state["verified_progress"], new_progress, 10),
            "errors_and_fixes": self._merge_bounded(prior_errors, new_errors, 8),
            "constraints": self._merge_bounded(self.structured_state["constraints"], new_constraints, 8),
            "last_report": last_reports[-1:],
        }

        ws_files: list[str] = []
        seen_paths: set[str] = set()
        for path, info in list(self.working_set.items())[-12:]:
            ws_files.append(f"{path} ({info['action']} @ #{info['turn_id']})")
            seen_paths.add(path)
        for p in files_touched or []:
            if p not in seen_paths:
                ws_files.append(p)
                seen_paths.add(p)

        with self._conn() as conn:
            total_raw = conn.execute(
                "SELECT COUNT(*) FROM messages WHERE session_id = ?", (self.session_id,)
            ).fetchone()[0]

        sections: list[str] = []
        if merged_state["user_requests"]:
            sections.append("## 1. User Requests\n" + "\n".join(f"- {u}" for u in merged_state["user_requests"]))
        if merged_state["verified_progress"]:
            sections.append("## 2. Verified Progress\n" + "\n".join(f"- {v}" for v in merged_state["verified_progress"]))
        if merged_state["last_report"]:
            sections.append("## 2b. Latest Findings / Plan\n" + merged_state["last_report"][-1])
        if merged_state["errors_and_fixes"]:
            sections.append("## 3. Errors & Fixes\n" + "\n".join(f"- {e}" for e in merged_state["errors_and_fixes"]))
        if ws_files:
            sections.append("## 4. Active Working Set\n" + "\n".join(f"- {f}" for f in ws_files[-12:]))
        if merged_state["constraints"]:
            sections.append("## 5. Constraints & Commitments\n" + "\n".join(f"- {c}" for c in merged_state["constraints"]))
        next_hint = pending_error or (
            merged_state["user_requests"][-1] if merged_state["user_requests"] else "Continue active task."
        )
        sections.append(f"## 6. Open Next Steps\n- {next_hint}")
        sections.append(
            f"## 7. Lossless Recall\n- All {total_raw} raw turns are indexed in SQLite FTS5 (session `{self.session_id}`). "
            "Use `search_history(query)` or `read_turn(turn_id)` to retrieve exact earlier outputs."
        )
        return "\n\n".join(sections), merged_state

    def compact(
        self,
        files_touched: list[str] | None = None,
        summarizer: Callable[[str], str] | None = None,
    ) -> dict:
        """Stage 2 (`/compact`): Shake stale outputs, preserve high-salience tail, build structured handoff."""
        tokens_before = estimate_messages_tokens(self.active_messages) + (
            estimate_tokens(self.compaction_summary) if self.compaction_summary else 0
        )
        self.shake(keep_last_n=self.keep_recent_msgs)

        if len(self.active_messages) <= self.keep_recent_msgs:
            tokens_after = estimate_messages_tokens(self.active_messages) + (
                estimate_tokens(self.compaction_summary) if self.compaction_summary else 0
            )
            return {
                "compacted": False,
                "tokens_before": tokens_before,
                "tokens_after": tokens_after,
                "saved_tokens": max(0, tokens_before - tokens_after),
                "note": "Already within recent tail window (shook stale tool outputs only).",
            }

        older = self.active_messages[:-self.keep_recent_msgs]
        recent = self.active_messages[-self.keep_recent_msgs:]

        grounded_state, merged_state = self._extract_structured_state(older, files_touched=files_touched)

        if summarizer is not None:
            # Sort older transcript excerpts prioritizing high salience while preserving chronological order
            ranked = sorted(
                enumerate(older),
                key=lambda pair: score_message_salience(pair[1]),
                reverse=True,
            )[:16]
            ranked.sort(key=lambda pair: pair[0])
            transcript = "\n".join(
                f"[#{m.get('_turn_id', '?')}] {m['role'].upper()}: {str(m['content'])[:450]}"
                for _, m in ranked
            )
            prompt = (
                "Refine this grounded engineering session handoff into a crisp, faithful summary "
                "(keep exact file paths, turn IDs, error->fix pairs, and constraints):\n\n"
                f"{grounded_state}\n\nHigh-salience excerpts:\n{transcript[:6000]}"
            )
            llm_out = summarizer(prompt).strip()
            summary = llm_out if llm_out else grounded_state
        else:
            summary = grounded_state

        self.structured_state = merged_state
        self.compaction_summary = summary
        self.active_messages = recent
        self.last_prompt_tokens = None

        tokens_after = estimate_messages_tokens(self.active_messages) + estimate_tokens(summary)
        with self._conn() as conn:
            conn.execute(
                "INSERT INTO compactions (session_id, summary, tokens_before, tokens_after, created_at, state_json) VALUES (?, ?, ?, ?, ?, ?)",
                (self.session_id, summary, tokens_before, tokens_after, self._now(), json.dumps(merged_state)),
            )
        return {
            "compacted": True,
            "tokens_before": tokens_before,
            "tokens_after": tokens_after,
            "saved_tokens": max(0, tokens_before - tokens_after),
            "summary": summary,
        }

    def stats(self, base_system: str = "") -> dict:
        """Live telemetry snapshot for `/ctx` and diagnostics."""
        with self._conn() as conn:
            raw_turns = conn.execute(
                "SELECT COUNT(*) FROM messages WHERE session_id = ?", (self.session_id,)
            ).fetchone()[0]
            compactions = conn.execute(
                "SELECT COUNT(*) FROM compactions WHERE session_id = ?", (self.session_id,)
            ).fetchone()[0]
        return {
            "session_id": self.session_id,
            "context_window": self.context_window,
            "reserve_tokens": self.reserve_tokens,
            "used_tokens": self.current_tokens(base_system),
            "usage_pct": round(self.usage_pct(base_system), 1),
            "active_messages": len(self.active_messages),
            "raw_turns_indexed": raw_turns,
            "compactions": compactions,
            "working_set_files": len(self.working_set),
            "dedup_saved_tokens": self.dedup_saved_tokens,
            "fts5_enabled": self._fts_enabled,
            "prefix_pinned": True,
        }

    def export_markdown(self, out_path: Path) -> int:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT id, role, content, tool_name, tool_path, created_at FROM messages WHERE session_id = ? ORDER BY id ASC",
                (self.session_id,),
            ).fetchall()
        lines = [f"# NulKast-LLM Session `{self.session_id}`\n", f"Workspace: `{self.workspace}`\n"]
        for mid, role, content, tname, tpath, ts in rows:
            meta = f" `{tname}({tpath})`" if tname else ""
            lines.append(f"## #{mid} {role.upper()}{meta} ({ts})\n\n{content}\n")
        text = "\n".join(lines)
        out_path.write_text(text, encoding="utf-8")
        return len(rows)
