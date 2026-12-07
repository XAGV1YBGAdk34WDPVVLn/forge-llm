#!/usr/bin/env python3
"""ForgeLLM Context, Compaction & SQLite WAL Session Engine (oh-my-pi inspired).

Provides:
- Non-destructive SQLite WAL session persistence (full raw transcript always retained)
- Live token budget tracking against `context_window - reserve_tokens`
- Stage 1 (`/shake`): Zero-LLM-cost mechanical elision of stale verbose tool outputs
- Stage 2 (`/compact` / auto-compact): Structured `CompactionEntry` summary + verbatim recent tail
- Support for both LLM-generated summaries and instant deterministic (`--fast`) compaction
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

DEFAULT_DB_PATH = Path.home() / ".forge_sessions.db"
SKIP_DIRS = {".git", "target", "node_modules", "__pycache__", ".venv", "venv", "dist", "build"}
SIG_RE = re.compile(r"^\s*(?:pub\s+)?(?:async\s+)?(?:fn|struct|enum|trait|impl|def|class|function|export\s+(?:async\s+)?function|export\s+class)\s+([A-Za-z0-9_<>:]+)")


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
    """Claude Code-inspired pinned project rules loader (FORGE.md -> AGENTS.md -> CLAUDE.md)."""
    for fname in ("FORGE.md", "AGENTS.md", "CLAUDE.md"):
        p = workspace / fname
        if p.is_file():
            txt = p.read_text(encoding="utf-8", errors="ignore").strip()
            if txt:
                return f"# Pinned Project Rules ({fname})\n" + txt[:max_chars]
    return None


def estimate_tokens(text: str) -> int:
    """Fast, conservative token estimator (~3.6 chars/token + message framing overhead)."""
    if not text:
        return 4
    return max(1, int(len(text) / 3.6)) + 4


def estimate_messages_tokens(messages: list[dict]) -> int:
    total = 0
    for m in messages:
        total += estimate_tokens(str(m.get("content", "")))
        if m.get("tool_calls"):
            total += estimate_tokens(json.dumps(m["tool_calls"]))
    return total


class ContextManager:
    def __init__(
        self,
        workspace: Path,
        db_path: Path = DEFAULT_DB_PATH,
        context_window: int = 4096,
        reserve_tokens: int = 768,
        keep_recent_msgs: int = 6,
    ) -> None:
        self.workspace = str(workspace.resolve())
        self.db_path = db_path
        self.context_window = context_window
        self.reserve_tokens = reserve_tokens
        self.keep_recent_msgs = keep_recent_msgs
        self.session_id: str = ""
        self.active_messages: list[dict] = []
        self.compaction_summary: str | None = None
        self.last_prompt_tokens: int | None = None
        self._init_db()
        self.new_session()

    def _conn(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self.db_path)
        conn.execute("PRAGMA journal_mode=WAL;")
        return conn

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

    def _now(self) -> str:
        return datetime.datetime.now(datetime.timezone.utc).isoformat()

    def new_session(self, title: str = "") -> str:
        self.session_id = uuid.uuid4().hex[:10]
        self.active_messages = []
        self.compaction_summary = None
        self.last_prompt_tokens = None
        now = self._now()
        with self._conn() as conn:
            conn.execute(
                "INSERT INTO sessions (id, workspace, created_at, updated_at, title) VALUES (?, ?, ?, ?, ?)",
                (self.session_id, self.workspace, now, now, title),
            )
        return self.session_id

    def list_sessions(self, limit: int = 15) -> list[dict]:
        with self._conn() as conn:
            rows = conn.execute(
                """
                SELECT s.id, s.workspace, s.updated_at, s.title,
                       (SELECT COUNT(*) FROM messages m WHERE m.session_id = s.id) AS msg_cnt,
                       (SELECT COUNT(*) FROM compactions c WHERE c.session_id = s.id) AS cmp_cnt
                FROM sessions s
                ORDER BY s.updated_at DESC
                LIMIT ?
                """,
                (limit,),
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

    def resume_session(self, session_id: str) -> bool:
        with self._conn() as conn:
            row = conn.execute("SELECT id FROM sessions WHERE id = ?", (session_id,)).fetchone()
            if not row:
                return False
            cmp_row = conn.execute(
                "SELECT summary FROM compactions WHERE session_id = ? ORDER BY id DESC LIMIT 1",
                (session_id,),
            ).fetchone()
            msg_rows = conn.execute(
                "SELECT role, content, tool_calls FROM messages WHERE session_id = ? ORDER BY id ASC",
                (session_id,),
            ).fetchall()

        self.session_id = session_id
        self.compaction_summary = cmp_row[0] if cmp_row else None
        msgs = []
        for role, content, tc_json in msg_rows:
            m: dict = {"role": role, "content": content}
            if tc_json:
                m["tool_calls"] = json.loads(tc_json)
            msgs.append(m)
        # If previously compacted, restore only the recent tail alongside the saved CompactionEntry
        self.active_messages = msgs[-self.keep_recent_msgs:] if self.compaction_summary else msgs
        self.last_prompt_tokens = None
        return True

    def append(self, role: str, content: str, tool_calls: list[dict] | None = None) -> None:
        msg: dict = {"role": role, "content": content}
        if tool_calls:
            msg["tool_calls"] = tool_calls
        self.active_messages.append(msg)
        now = self._now()
        with self._conn() as conn:
            conn.execute(
                "INSERT INTO messages (session_id, role, content, tool_calls, created_at) VALUES (?, ?, ?, ?, ?)",
                (self.session_id, role, content, json.dumps(tool_calls) if tool_calls else None, now),
            )
            if role == "user":
                title = content.strip().splitlines()[0][:60]
                conn.execute(
                    "UPDATE sessions SET updated_at = ?, title = CASE WHEN title = '' THEN ? ELSE title END WHERE id = ?",
                    (now, title, self.session_id),
                )
            else:
                conn.execute("UPDATE sessions SET updated_at = ? WHERE id = ?", (now, self.session_id))

    def build_request_messages(self, base_system: str) -> list[dict]:
        sys_text = base_system
        if self.compaction_summary:
            sys_text = f"{base_system}\n\n# Prior Session Summary (Compacted)\n{self.compaction_summary}"
        return [{"role": "system", "content": sys_text}, *self.active_messages]

    def current_tokens(self, base_system: str = "") -> int:
        est = estimate_messages_tokens(self.build_request_messages(base_system))
        return max(est, self.last_prompt_tokens or 0)

    def usage_pct(self, base_system: str = "") -> float:
        if self.context_window <= 0:
            return 0.0
        return min(100.0, (self.current_tokens(base_system) / self.context_window) * 100.0)

    def needs_auto_compact(self, base_system: str = "") -> bool:
        threshold = max(256, self.context_window - self.reserve_tokens)
        return self.current_tokens(base_system) >= threshold and len(self.active_messages) > self.keep_recent_msgs

    def shake(self, keep_last_n: int = 4) -> tuple[int, int]:
        """Stage 1 (`/shake`): Zero-LLM-cost mechanical elision of stale verbose tool outputs."""
        before = estimate_messages_tokens(self.active_messages)
        cutoff = max(0, len(self.active_messages) - keep_last_n)
        pruned = 0
        for i in range(cutoff):
            m = self.active_messages[i]
            if m["role"] == "tool" and len(m["content"]) > 220 and not m["content"].startswith("[elided"):
                lines = m["content"].splitlines()
                first = lines[0][:80] if lines else ""
                m["content"] = f"[elided tool output: {len(lines)} lines, {len(m['content'])} chars | {first}... (full text in session {self.session_id})]"
                pruned += 1
        after = estimate_messages_tokens(self.active_messages)
        return pruned, max(0, before - after)

    def compact(
        self,
        files_touched: list[str] | None = None,
        summarizer: Callable[[str], str] | None = None,
    ) -> dict:
        """Stage 2 (`/compact`): First shake stale tool outputs, then collapse older turns into a CompactionEntry."""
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

        if summarizer is not None:
            transcript = "\n".join(
                f"{m['role'].upper()}: {m['content'][:400]}" for m in older
            )
            prior = f"Prior summary:\n{self.compaction_summary}\n\n" if self.compaction_summary else ""
            prompt = (
                f"{prior}Summarize the following older conversation turns concisely into 4 bullet sections:\n"
                "- Goal\n- Files Touched\n- Key Decisions\n- Open TODOs\n\n"
                f"Turns:\n{transcript[:4000]}"
            )
            summary = summarizer(prompt).strip()
        else:
            # Instant deterministic structured summary (zero LLM wait)
            user_goals = [m["content"].strip().splitlines()[0][:120] for m in older if m["role"] == "user"]
            asst_notes = [m["content"].strip().splitlines()[0][:120] for m in older if m["role"] == "assistant" and m["content"].strip()]
            parts = []
            if self.compaction_summary:
                parts.append(self.compaction_summary)
            if user_goals:
                parts.append("Goals / Requests:\n" + "\n".join(f"- {g}" for g in user_goals[-5:]))
            if files_touched:
                parts.append("Files Touched: " + ", ".join(files_touched[-12:]))
            if asst_notes:
                parts.append("Completed Actions:\n" + "\n".join(f"- {a}" for a in asst_notes[-4:]))
            summary = "\n".join(parts) or "Prior turns compacted."

        self.compaction_summary = summary
        self.active_messages = recent
        self.last_prompt_tokens = None

        tokens_after = estimate_messages_tokens(self.active_messages) + estimate_tokens(summary)
        with self._conn() as conn:
            conn.execute(
                "INSERT INTO compactions (session_id, summary, tokens_before, tokens_after, created_at) VALUES (?, ?, ?, ?, ?)",
                (self.session_id, summary, tokens_before, tokens_after, self._now()),
            )
        return {
            "compacted": True,
            "tokens_before": tokens_before,
            "tokens_after": tokens_after,
            "saved_tokens": max(0, tokens_before - tokens_after),
            "summary": summary,
        }

    def export_markdown(self, out_path: Path) -> int:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT role, content, created_at FROM messages WHERE session_id = ? ORDER BY id ASC",
                (self.session_id,),
            ).fetchall()
        lines = [f"# ForgeLLM Session `{self.session_id}`\n", f"Workspace: `{self.workspace}`\n"]
        for role, content, ts in rows:
            lines.append(f"## {role.upper()} ({ts})\n\n{content}\n")
        text = "\n".join(lines)
        out_path.write_text(text, encoding="utf-8")
        return len(rows)
