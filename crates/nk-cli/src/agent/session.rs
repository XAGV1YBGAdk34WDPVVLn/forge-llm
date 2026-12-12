//! SQLite WAL + FTS5 persistent session store & context compaction (`/shake`, `/compact`).

use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use rusqlite::{Connection, params};

use super::config::nk_home_dir;

#[derive(Debug, Clone)]
pub struct SessionSummary {
    pub id: String,
    pub model: String,
    pub cwd: String,
    pub msg_count: usize,
    #[allow(dead_code)]
    pub updated_at: i64,
}

#[derive(Debug, Clone)]
pub struct TurnMatch {
    pub id: i64,
    pub role: String,
    pub snippet: String,
}

#[derive(Debug)]
pub struct SessionStore {
    conn: Connection,
}

impl Drop for SessionStore {
    fn drop(&mut self) {
        // Keep SQLite WAL bounded cleanly across long multi-session runs.
        let _ = self.conn.execute_batch("PRAGMA wal_checkpoint(PASSIVE);");
    }
}

impl SessionStore {
    pub fn open_default() -> Result<Self, String> {
        let dir = nk_home_dir();
        std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
        Self::open(&dir.join("sessions.db"))
    }

    pub fn open(path: &Path) -> Result<Self, String> {
        let conn = Connection::open(path).map_err(|e| e.to_string())?;
        conn.execute_batch(
            "PRAGMA journal_mode=WAL;
             PRAGMA synchronous=NORMAL;
             PRAGMA busy_timeout=5000;
             CREATE TABLE IF NOT EXISTS sessions (
                 id TEXT PRIMARY KEY,
                 model TEXT NOT NULL,
                 cwd TEXT NOT NULL,
                 created_at INTEGER NOT NULL,
                 updated_at INTEGER NOT NULL
             );
             CREATE TABLE IF NOT EXISTS messages (
                 id INTEGER PRIMARY KEY AUTOINCREMENT,
                 session_id TEXT NOT NULL,
                 role TEXT NOT NULL,
                 content TEXT NOT NULL,
                 raw_json TEXT NOT NULL,
                 created_at INTEGER NOT NULL
             );
             CREATE INDEX IF NOT EXISTS idx_messages_session_id ON messages(session_id, id);
             CREATE VIRTUAL TABLE IF NOT EXISTS messages_fts USING fts5(
                 content,
                 session_id UNINDEXED,
                 role UNINDEXED,
                 content='messages',
                 content_rowid='id'
             );
             CREATE TRIGGER IF NOT EXISTS messages_ai AFTER INSERT ON messages BEGIN
                 INSERT INTO messages_fts(rowid, content, session_id, role)
                 VALUES (new.id, new.content, new.session_id, new.role);
             END;",
        )
        .map_err(|e| e.to_string())?;
        Ok(Self { conn })
    }

    fn now_secs() -> i64 {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs() as i64)
            .unwrap_or(0)
    }

    pub fn create_session(&self, model: &str, cwd: &Path) -> Result<String, String> {
        use std::sync::atomic::{AtomicU64, Ordering};
        static NEXT_SEQ: AtomicU64 = AtomicU64::new(1);
        let now = Self::now_secs();
        let pid = std::process::id();
        let seq = NEXT_SEQ.fetch_add(1, Ordering::Relaxed);
        let id = format!("s{now}-{pid:x}-{seq}");
        self.conn
            .execute(
                "INSERT INTO sessions(id, model, cwd, created_at, updated_at) VALUES (?1, ?2, ?3, ?4, ?4)",
                params![id, model, cwd.display().to_string(), now],
            )
            .map_err(|e| e.to_string())?;
        Ok(id)
    }

    /// Return the most recent **non-empty** session ID (contains at least one user/assistant/tool
    /// message beyond the system prompt), preferring `cwd` and optionally excluding `exclude_id`
    /// (so `/continue` inside a fresh REPL never resumes its own empty session!).
    pub fn latest_session_id(
        &self,
        cwd: Option<&Path>,
        exclude_id: Option<&str>,
    ) -> Option<String> {
        let excl = exclude_id.filter(|s| !s.is_empty());
        if let Some(dir) = cwd {
            let cwd_s = dir.display().to_string();
            if let Ok(id) = self.conn.query_row(
                "SELECT s.id FROM sessions s
                 WHERE s.cwd = ?1
                   AND (?2 IS NULL OR s.id != ?2)
                   AND EXISTS (SELECT 1 FROM messages m WHERE m.session_id = s.id AND m.role != 'system')
                 ORDER BY s.updated_at DESC, s.rowid DESC LIMIT 1",
                params![cwd_s, excl],
                |r| r.get::<_, String>(0),
            ) {
                return Some(id);
            }
        }
        self.conn
            .query_row(
                "SELECT s.id FROM sessions s
                 WHERE (?1 IS NULL OR s.id != ?1)
                   AND EXISTS (SELECT 1 FROM messages m WHERE m.session_id = s.id AND m.role != 'system')
                 ORDER BY s.updated_at DESC, s.rowid DESC LIMIT 1",
                params![excl],
                |r| r.get::<_, String>(0),
            )
            .ok()
    }

    pub fn list_sessions(&self, limit: usize) -> Result<Vec<SessionSummary>, String> {
        let mut stmt = self
            .conn
            .prepare(
                "SELECT s.id, s.model, s.cwd, s.updated_at,
                        (SELECT COUNT(*) FROM messages m WHERE m.session_id = s.id)
                 FROM sessions s
                 WHERE EXISTS (SELECT 1 FROM messages m WHERE m.session_id = s.id AND m.role != 'system')
                 ORDER BY s.updated_at DESC, s.rowid DESC LIMIT ?1",
            )
            .map_err(|e| e.to_string())?;
        let rows = stmt
            .query_map(params![limit as i64], |r| {
                Ok(SessionSummary {
                    id: r.get(0)?,
                    model: r.get(1)?,
                    cwd: r.get(2)?,
                    updated_at: r.get(3)?,
                    msg_count: r.get::<_, i64>(4)? as usize,
                })
            })
            .map_err(|e| e.to_string())?;
        let mut out = Vec::new();
        for row in rows {
            out.push(row.map_err(|e| e.to_string())?);
        }
        Ok(out)
    }

    pub fn append_message(&self, session_id: &str, msg: &serde_json::Value) -> Result<(), String> {
        let now = Self::now_secs();
        let role = msg.get("role").and_then(|v| v.as_str()).unwrap_or("user");
        let content = msg.get("content").and_then(|v| v.as_str()).unwrap_or("");
        let raw_json = serde_json::to_string(msg).map_err(|e| e.to_string())?;
        // Single transaction combines message insert + session timestamp update (halves WAL write barriers!).
        let tx = self
            .conn
            .unchecked_transaction()
            .map_err(|e| e.to_string())?;
        tx.execute(
            "INSERT INTO messages(session_id, role, content, raw_json, created_at) VALUES (?1, ?2, ?3, ?4, ?5)",
            params![session_id, role, content, raw_json, now],
        )
        .map_err(|e| e.to_string())?;
        let _ = tx.execute(
            "UPDATE sessions SET updated_at = ?1 WHERE id = ?2",
            params![now, session_id],
        );
        tx.commit().map_err(|e| e.to_string())?;
        Ok(())
    }

    /// Persist a batch of messages (e.g. a parallel read-only tool burst) in a SINGLE SQLite WAL transaction.
    pub fn append_messages_batch(
        &self,
        session_id: &str,
        msgs: &[serde_json::Value],
    ) -> Result<(), String> {
        if msgs.is_empty() {
            return Ok(());
        }
        let now = Self::now_secs();
        let tx = self
            .conn
            .unchecked_transaction()
            .map_err(|e| e.to_string())?;
        {
            let mut stmt = tx
                .prepare_cached(
                    "INSERT INTO messages(session_id, role, content, raw_json, created_at) VALUES (?1, ?2, ?3, ?4, ?5)",
                )
                .map_err(|e| e.to_string())?;
            for msg in msgs {
                let role = msg.get("role").and_then(|v| v.as_str()).unwrap_or("user");
                let content = msg.get("content").and_then(|v| v.as_str()).unwrap_or("");
                let raw_json = serde_json::to_string(msg).map_err(|e| e.to_string())?;
                stmt.execute(params![session_id, role, content, raw_json, now])
                    .map_err(|e| e.to_string())?;
            }
        }
        let _ = tx.execute(
            "UPDATE sessions SET updated_at = ?1 WHERE id = ?2",
            params![now, session_id],
        );
        tx.commit().map_err(|e| e.to_string())?;
        Ok(())
    }

    pub fn load_messages(&self, session_id: &str) -> Result<Vec<serde_json::Value>, String> {
        const MAX_LOAD_MSGS: usize = 120;
        let mut stmt = self
            .conn
            .prepare("SELECT raw_json FROM messages WHERE session_id = ?1 ORDER BY id ASC")
            .map_err(|e| e.to_string())?;
        let rows = stmt
            .query_map(params![session_id], |r| r.get::<_, String>(0))
            .map_err(|e| e.to_string())?;
        let mut all = Vec::new();
        for raw in rows {
            let s = raw.map_err(|e| e.to_string())?;
            if let Ok(val) = serde_json::from_str::<serde_json::Value>(&s) {
                all.push(val);
            }
        }
        // Cap resumed history to the latest 120 messages (preserving `messages[0]` system prompt),
        // align past any orphaned leading `tool` message, and strip old `<think>` blocks so
        // `/continue` never breaks tool-call ordering or floods RAM/context on resume.
        let mut out = if all.len() > MAX_LOAD_MSGS {
            let has_sys = all
                .first()
                .and_then(|m| m.get("role"))
                .and_then(|r| r.as_str())
                == Some("system");
            let mut trimmed = Vec::with_capacity(MAX_LOAD_MSGS + 1);
            if has_sys {
                trimmed.push(all[0].clone());
            }
            let start = usize::from(has_sys);
            let mut tail_start = all.len().saturating_sub(MAX_LOAD_MSGS).max(start);
            // Step backward over `tool` messages to keep their owning `assistant(tool_calls)` intact,
            // and if that lands on an `assistant` preceded by a `user` prompt, include the `user`
            // prompt so resumed conversations always begin with a `user` turn (required by Gemini/Vertex).
            while tail_start > start
                && all[tail_start].get("role").and_then(|r| r.as_str()) == Some("tool")
            {
                tail_start -= 1;
            }
            if tail_start > start
                && all[tail_start].get("role").and_then(|r| r.as_str()) == Some("assistant")
                && all[tail_start - 1].get("role").and_then(|r| r.as_str()) == Some("user")
            {
                tail_start -= 1;
            }
            while tail_start < all.len()
                && all[tail_start].get("role").and_then(|r| r.as_str()) == Some("tool")
            {
                tail_start += 1;
            }
            trimmed.extend_from_slice(&all[tail_start..]);
            trimmed
        } else {
            all
        };
        strip_completed_turn_thinking(&mut out);
        Ok(out)
    }

    pub fn search_history(
        &self,
        session_id: &str,
        query: &str,
        limit: usize,
    ) -> Result<Vec<TurnMatch>, String> {
        let trimmed = query.trim();
        if trimmed.is_empty() {
            return Ok(Vec::new());
        }
        let safe_q = sanitize_fts5_query(trimmed);
        if !safe_q.is_empty()
            && let Ok(mut stmt) = self.conn.prepare(
                "SELECT rowid, role, substr(content, 1, 140)
                 FROM messages_fts
                 WHERE session_id = ?1 AND role != 'system' AND messages_fts MATCH ?2
                 ORDER BY rowid DESC LIMIT ?3",
            )
            && let Ok(rows) = stmt.query_map(params![session_id, safe_q, limit as i64], |r| {
                Ok(TurnMatch {
                    id: r.get(0)?,
                    role: r.get(1)?,
                    snippet: r.get(2)?,
                })
            })
        {
            let mut out = Vec::new();
            for row in rows.flatten() {
                out.push(row);
            }
            if !out.is_empty() {
                return Ok(out);
            }
        }
        // Fallback substring LIKE search when FTS5 tokenization misses punctuation/substrings (e.g. `foo.rs`, `::`).
        let like_pat = format!("%{}%", trimmed.replace('%', "\\%").replace('_', "\\_"));
        let mut stmt = self
            .conn
            .prepare(
                "SELECT id, role, substr(content, 1, 140)
                 FROM messages
                 WHERE session_id = ?1 AND role != 'system' AND content LIKE ?2 ESCAPE '\\'
                 ORDER BY id DESC LIMIT ?3",
            )
            .map_err(|e| e.to_string())?;
        let rows = stmt
            .query_map(params![session_id, like_pat, limit as i64], |r| {
                Ok(TurnMatch {
                    id: r.get(0)?,
                    role: r.get(1)?,
                    snippet: r.get(2)?,
                })
            })
            .map_err(|e| e.to_string())?;
        let mut out = Vec::new();
        for row in rows {
            out.push(row.map_err(|e| e.to_string())?);
        }
        Ok(out)
    }

    pub fn read_turn(&self, id: i64) -> Result<Option<(String, String)>, String> {
        match self.conn.query_row(
            "SELECT role, content FROM messages WHERE id = ?1",
            params![id],
            |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?)),
        ) {
            Ok(pair) => Ok(Some(pair)),
            Err(rusqlite::Error::QueryReturnedNoRows) => Ok(None),
            Err(e) => Err(e.to_string()),
        }
    }

    /// Read a turn by ID with `<think>...</think>` stripped so agent tool recall stays concise.
    pub fn read_turn_clean(&self, id: i64) -> Result<Option<(String, String)>, String> {
        Ok(self.read_turn(id)?.map(|(role, content)| {
            let clean = if role == "assistant" {
                strip_think_blocks(&content)
            } else {
                content
            };
            (role, clean)
        }))
    }
}

/// Sanitize free-form developer queries (`foo.rs`, `nk-cli`, `std::io`, `/api/scan`) into valid FTS5 phrase queries.
fn sanitize_fts5_query(raw: &str) -> String {
    let mut out = Vec::new();
    let tokens: Vec<&str> = raw.split_whitespace().collect();
    for (idx, tok) in tokens.iter().enumerate() {
        let has_neighbors = idx > 0 && idx + 1 < tokens.len();
        if has_neighbors && matches!(*tok, "AND" | "OR" | "NOT") {
            out.push((*tok).to_string());
            continue;
        }
        let stripped = tok.trim_matches('"');
        if stripped.is_empty() {
            continue;
        }
        let escaped = stripped.replace('"', "\"\"");
        out.push(format!("\"{escaped}\""));
    }
    out.join(" ")
}

/// Strip `<think>...</think>` and `[THINK]...[/THINK]` reasoning blocks from completed assistant text
/// so `xhigh` multi-thousand-token thinking traces never bloat subsequent user turns.
pub fn strip_think_blocks(raw: &str) -> String {
    let mut s = raw.to_string();
    for (open, close) in [("<think>", "</think>"), ("[THINK]", "[/THINK]")] {
        while let Some(start) = s.find(open) {
            if let Some(rel_end) = s[start + open.len()..].find(close) {
                let end = start + open.len() + rel_end + close.len();
                s.replace_range(start..end, "");
            } else {
                // Unclosed trailing think block: drop from `<think>` onward if visible prose precedes it.
                if start > 0 {
                    s.truncate(start);
                }
                break;
            }
        }
    }
    s.trim().to_string()
}

/// Strip `<think>...</think>` blocks from all older assistant messages once a user turn completes
/// (matching `jinja.rs` `preserve_thinking=false` and preventing quadratic context bloat across turns).
pub fn strip_completed_turn_thinking(messages: &mut [serde_json::Value]) -> usize {
    let mut stripped = 0usize;
    for msg in messages.iter_mut() {
        if msg.get("role").and_then(|v| v.as_str()) == Some("assistant")
            && let Some(content) = msg.get("content").and_then(|v| v.as_str())
            && (content.contains("<think>") || content.contains("[THINK]"))
        {
            let clean = strip_think_blocks(content);
            if clean.len() < content.len() {
                msg["content"] = serde_json::Value::String(clean);
                stripped += 1;
            }
        }
    }
    stripped
}

/// Supersede stale `read_file` tool outputs for `path` after a mutating `edit_file` / `write_file`.
/// Matches exact `[file:<path> ` or `[file:<path>]` headers so editing `a.rs` NEVER wipes `beta_a.rs`!
pub fn supersede_file_reads(messages: &mut [serde_json::Value], path: &str) -> usize {
    let clean_path = path.trim().trim_start_matches("./");
    if clean_path.is_empty() {
        return 0;
    }
    let hdr_space = format!("[file:{clean_path} ");
    let hdr_bracket = format!("[file:{clean_path}]");
    let hdr_dot_space = format!("[file:./{clean_path} ");
    let hdr_dot_bracket = format!("[file:./{clean_path}]");
    let mut count = 0usize;
    let limit = messages.len().saturating_sub(1);
    for msg in messages.iter_mut().take(limit) {
        if msg.get("role").and_then(|v| v.as_str()) == Some("tool")
            && msg.get("name").and_then(|v| v.as_str()) == Some("read_file")
            && let Some(content) = msg.get("content").and_then(|v| v.as_str())
            && content.len() > 240
            && (content.starts_with(&hdr_space)
                || content.starts_with(&hdr_bracket)
                || content.starts_with(&hdr_dot_space)
                || content.starts_with(&hdr_dot_bracket))
        {
            msg["content"] = serde_json::Value::String(format!(
                "[superseded read_file({clean_path}): file was subsequently modified; re-read if needed]"
            ));
            count += 1;
        }
    }
    count
}

/// Tier-1 observation masking (`/shake`): masks bulky old tool outputs while preserving error signatures
/// on failed commands and keeping recent turns intact.
pub fn shake_messages(messages: &mut [serde_json::Value], keep_tail: usize) -> usize {
    let cutoff = messages.len().saturating_sub(keep_tail);
    let mut masked = 0usize;
    for msg in messages.iter_mut().take(cutoff) {
        if msg.get("role").and_then(|v| v.as_str()) == Some("tool")
            && let Some(content) = msg.get("content").and_then(|v| v.as_str())
            && content.len() > 240
            && !content.starts_with("[shaken ")
            && !content.starts_with("[superseded ")
        {
            let name = msg.get("name").and_then(|v| v.as_str()).unwrap_or("tool");
            let is_err = content.starts_with("ERROR:")
                || (content.starts_with("exit_code=") && !content.starts_with("exit_code=0\n"));
            let summary = if is_err && content.len() > 360 {
                let head: String = content.chars().take(140).collect();
                let tail: String = content
                    .chars()
                    .rev()
                    .take(120)
                    .collect::<String>()
                    .chars()
                    .rev()
                    .collect();
                format!(
                    "[shaken {name} error ({} bytes; call search_history / /history for full log): {} … {}]",
                    content.len(),
                    head.replace('\n', " "),
                    tail.replace('\n', " ")
                )
            } else {
                format!(
                    "[shaken {name} output: {} bytes omitted; call search_history or /history to inspect]",
                    content.len()
                )
            };
            msg["content"] = serde_json::Value::String(summary);
            masked += 1;
        }
    }
    masked
}

/// Tier-2 structured handoff compaction (`/compact`): keeps immutable `messages[0]` system prompt +
/// a balanced `user`/`assistant` compaction boundary pair (preserving strict role alternation and
/// 100% server `system_checkpoint` KV prefix cache reuse!) + last `keep_tail` messages.
pub fn compact_messages(messages: &mut Vec<serde_json::Value>, keep_tail: usize) -> usize {
    if messages.len() <= keep_tail + 2 {
        return 0;
    }
    let has_sys = messages
        .first()
        .and_then(|m| m.get("role"))
        .and_then(|r| r.as_str())
        == Some("system");
    let start = usize::from(has_sys);
    // Align `split` BACKWARD past any `tool` messages so an active `(assistant(tool_calls), tool...)`
    // burst is NEVER split apart AND `split` can NEVER walk to `messages.len()` leaving a trailing
    // synthetic `summary_ack` (`role: "assistant"`) that Gemini rejects with 400 INVALID_ARGUMENT!
    let mut split = messages.len().saturating_sub(keep_tail).max(start);
    while split > start && messages[split].get("role").and_then(|r| r.as_str()) == Some("tool") {
        split -= 1;
    }
    if split <= start {
        return 0;
    }
    let dropped = split - start;

    let mut prior_compaction = String::new();
    let mut user_requests = Vec::new();
    let mut tool_actions = Vec::new();
    let mut errors_seen = Vec::new();
    let mut latest_findings = String::new();

    for m in &messages[start..split] {
        let role = m.get("role").and_then(|r| r.as_str()).unwrap_or("msg");
        let raw = m.get("content").and_then(|c| c.as_str()).unwrap_or("");
        match role {
            "user" => {
                if raw.starts_with("[Compacted earlier conversation") {
                    // Carry forward earlier compaction summary cleanly instead of truncating it to 140 chars!
                    prior_compaction = raw.chars().take(1000).collect();
                } else {
                    let preview: String = raw
                        .lines()
                        .next()
                        .unwrap_or(raw)
                        .chars()
                        .take(160)
                        .collect();
                    if !preview.trim().is_empty() {
                        user_requests.push(format!("- {}", preview.trim()));
                    }
                }
            }
            "assistant" => {
                if let Some(tcs) = m.get("tool_calls").and_then(|v| v.as_array()) {
                    for tc in tcs {
                        let tname = tc
                            .pointer("/function/name")
                            .and_then(|v| v.as_str())
                            .unwrap_or("tool");
                        let targs = tc
                            .pointer("/function/arguments")
                            .and_then(|v| v.as_str())
                            .unwrap_or("");
                        let short_arg: String =
                            if let Ok(v) = serde_json::from_str::<serde_json::Value>(targs) {
                                v.get("path")
                                    .or_else(|| v.get("command"))
                                    .or_else(|| v.get("query"))
                                    .and_then(|x| x.as_str())
                                    .unwrap_or("")
                                    .chars()
                                    .take(72)
                                    .collect()
                            } else {
                                targs.chars().take(72).collect()
                            };
                        let action = if short_arg.is_empty() {
                            tname.to_string()
                        } else {
                            format!("{tname}({short_arg})")
                        };
                        if !tool_actions.contains(&action) {
                            tool_actions.push(action);
                        }
                    }
                }
                let clean = strip_think_blocks(raw);
                if !clean.is_empty()
                    && clean != "Understood — continuing from the compacted context above."
                {
                    latest_findings = clean.chars().take(1200).collect();
                }
            }
            "tool"
                if raw.starts_with("ERROR:")
                    || (raw.starts_with("exit_code=") && !raw.starts_with("exit_code=0")) =>
            {
                let tname = m.get("name").and_then(|v| v.as_str()).unwrap_or("tool");
                let first_ln: String = raw
                    .lines()
                    .take(2)
                    .collect::<Vec<_>>()
                    .join(" ")
                    .chars()
                    .take(140)
                    .collect();
                errors_seen.push(format!("- {tname}: {first_ln}"));
            }
            _ => {}
        }
    }

    let mut sections = Vec::new();
    sections.push(format!(
        "[Compacted earlier conversation ({dropped} messages; full verbatim log in SQLite — call search_history(query) / read_turn(id) or user /history)]:"
    ));
    if !prior_compaction.is_empty() {
        let body = prior_compaction
            .lines()
            .skip(1)
            .collect::<Vec<_>>()
            .join("\n");
        if !body.trim().is_empty() {
            sections.push(format!("0. Earlier Summary:\n{}", body.trim()));
        }
    }
    if !user_requests.is_empty() {
        let tail_reqs: Vec<_> = user_requests.iter().rev().take(8).rev().cloned().collect();
        sections.push(format!("1. User Requests:\n{}", tail_reqs.join("\n")));
    }
    if !tool_actions.is_empty() {
        let tail_tools: Vec<_> = tool_actions.iter().rev().take(16).rev().cloned().collect();
        sections.push(format!(
            "2. Actions & Files Touched: {}",
            tail_tools.join(", ")
        ));
    }
    if !errors_seen.is_empty() {
        let tail_errs: Vec<_> = errors_seen.iter().rev().take(4).rev().cloned().collect();
        sections.push(format!("3. Errors Seen:\n{}", tail_errs.join("\n")));
    }
    if !latest_findings.is_empty() {
        sections.push(format!("4. Latest Findings / Plan:\n{latest_findings}"));
    }

    let summary_user = serde_json::json!({
        "role": "user",
        "content": sections.join("\n")
    });
    let summary_ack = serde_json::json!({
        "role": "assistant",
        "content": "Understood — continuing from the compacted context above."
    });
    let mut next = Vec::with_capacity((messages.len() - split) + 3);
    if has_sys {
        next.push(messages[0].clone());
    }
    next.push(summary_user);
    // Only insert assistant ack if there ARE kept messages after `split` and the next kept message
    // isn't already an assistant message (never terminate the array on a synthetic model turn!).
    let next_is_assistant = messages
        .get(split)
        .and_then(|m| m.get("role"))
        .and_then(|r| r.as_str())
        == Some("assistant");
    if split < messages.len() && !next_is_assistant {
        next.push(summary_ack);
    }
    next.extend_from_slice(&messages[split..]);
    *messages = next;
    dropped
}

/// Conservative char-based token estimator (~3.0 chars/tok for code/JSON + optional tool schema overhead).
pub fn estimate_messages_tokens_with_tools(
    messages: &[serde_json::Value],
    tool_schema_tokens: usize,
) -> usize {
    let chars: usize = messages
        .iter()
        .map(|m| {
            let content_len = match m.get("content") {
                Some(serde_json::Value::String(s)) => s.len(),
                Some(other) => other.to_string().len(),
                None => 0,
            };
            let tc_len = m
                .get("tool_calls")
                .map(|tc| tc.to_string().len())
                .unwrap_or(0);
            content_len + tc_len + 24
        })
        .sum();
    (chars / 3).saturating_add(tool_schema_tokens).max(1)
}

/// Rough char-based token estimator (~3.0 chars/tok) for pre-send auto-budget checks.
#[allow(dead_code)]
pub fn estimate_messages_tokens(messages: &[serde_json::Value]) -> usize {
    estimate_messages_tokens_with_tools(messages, 0)
}

/// Stage-3 safety net: proportionally trim oversized recent `tool` outputs if the conversation STILL
/// exceeds `threshold` after `/shake` and `/compact` (e.g. a burst of multi-file reads on Step 1).
fn trim_oversized_recent(messages: &mut [serde_json::Value], max_tool_chars: usize) -> usize {
    let mut trimmed = 0usize;
    for msg in messages.iter_mut() {
        if msg.get("role").and_then(|v| v.as_str()) == Some("tool")
            && let Some(content) = msg.get("content").and_then(|v| v.as_str())
            && content.len() > max_tool_chars
        {
            let head: String = content.chars().take(max_tool_chars).collect();
            msg["content"] = serde_json::Value::String(format!(
                "{head}\n...[auto-trimmed {} bytes to fit context; full verbatim output in SQLite /history]",
                content.len().saturating_sub(head.len())
            ));
            trimmed += 1;
        }
    }
    trimmed
}

/// Anti-sawtooth 3-stage context budget enforcement before sending to `:8205`:
/// 1. Strip old `<think>` blocks + `/shake` bulky old tool outputs.
/// 2. Anti-sawtooth escalation: if still >= 68% of threshold, immediately `/compact` down to ~40%
///    so the next 10+ steps hit 100% server KV/SSM prefix cache instead of thrashing every step!
/// 3. Stage-3 `trim_oversized_recent` if a single turn's tool burst still exceeds budget.
#[allow(dead_code)]
pub fn auto_enforce_budget(
    messages: &mut Vec<serde_json::Value>,
    max_ctx: usize,
    last_prompt_tokens: Option<usize>,
    tool_schema_tokens: usize,
) -> Option<String> {
    auto_enforce_budget_pct(
        messages,
        max_ctx,
        last_prompt_tokens,
        tool_schema_tokens,
        80,
    )
}

pub fn auto_enforce_budget_pct(
    messages: &mut Vec<serde_json::Value>,
    max_ctx: usize,
    last_prompt_tokens: Option<usize>,
    tool_schema_tokens: usize,
    compact_pct: u8,
) -> Option<String> {
    if max_ctx < 1024 {
        return None;
    }
    let pct = compact_pct.clamp(50, 95) as usize;
    let pct_threshold = (max_ctx * pct) / 100;
    let reserve = (max_ctx / 5).clamp(1024, 4096);
    let threshold = pct_threshold.min(max_ctx.saturating_sub(reserve.min(max_ctx / 4)));
    let est = estimate_messages_tokens_with_tools(messages, tool_schema_tokens);
    let current = est.max(last_prompt_tokens.unwrap_or(0));
    if current < threshold {
        return None;
    }
    // Strip any bulky `<think>` traces from older assistant messages (preserve the very latest assistant message if in-turn).
    let older_end = messages.len().saturating_sub(2);
    let thinks_stripped = strip_completed_turn_thinking(&mut messages[..older_end]);
    let shook = shake_messages(messages, 4);
    let est_after_shake = estimate_messages_tokens_with_tools(messages, tool_schema_tokens);
    let mut compacted = 0usize;
    // Anti-sawtooth escalation: if shake leaves usage >= 68% of threshold, compact aggressively NOW
    // to avoid busting the KV prefix cache on every single subsequent tool step!
    if est_after_shake >= (threshold * 68 / 100) && messages.len() > 5 {
        compacted = compact_messages(messages, 4);
    }
    let mut trimmed = 0usize;
    let est_after_compact = estimate_messages_tokens_with_tools(messages, tool_schema_tokens);
    if est_after_compact >= threshold {
        let cap_chars = (threshold.saturating_sub(tool_schema_tokens) * 3 / 4).clamp(1200, 4800);
        trimmed = trim_oversized_recent(messages, cap_chars);
    }
    if thinks_stripped == 0 && shook == 0 && compacted == 0 && trimmed == 0 {
        return None;
    }
    let after = estimate_messages_tokens_with_tools(messages, tool_schema_tokens);
    Some(format!(
        "auto-budget: {current} -> ~{after} tok (shook {shook}, compacted {compacted}, trimmed {trimmed}; full FTS5 history in SQLite)"
    ))
}

#[derive(Debug, Clone, Default)]
pub struct ContextBreakdown {
    pub system_tokens: usize,
    pub tool_schema_tokens: usize,
    pub user_tokens: usize,
    pub assistant_tokens: usize,
    pub tool_output_tokens: usize,
    pub total_tokens: usize,
    pub user_msgs: usize,
    pub assistant_msgs: usize,
    pub tool_msgs: usize,
    pub shaken_or_superseded: usize,
}

pub fn compute_context_breakdown(
    messages: &[serde_json::Value],
    tool_schema_tokens: usize,
) -> ContextBreakdown {
    let mut b = ContextBreakdown {
        tool_schema_tokens,
        ..ContextBreakdown::default()
    };
    for m in messages {
        let role = m.get("role").and_then(|v| v.as_str()).unwrap_or("");
        let content_str = match m.get("content") {
            Some(serde_json::Value::String(s)) => s.as_str(),
            _ => "",
        };
        let content_len = match m.get("content") {
            Some(serde_json::Value::String(s)) => s.len(),
            Some(other) => other.to_string().len(),
            None => 0,
        };
        let tc_len = m
            .get("tool_calls")
            .map(|tc| tc.to_string().len())
            .unwrap_or(0);
        let toks = (content_len + tc_len + 24) / 3;
        match role {
            "system" => b.system_tokens += toks,
            "user" => {
                b.user_tokens += toks;
                b.user_msgs += 1;
            }
            "assistant" => {
                b.assistant_tokens += toks;
                b.assistant_msgs += 1;
            }
            "tool" => {
                b.tool_output_tokens += toks;
                b.tool_msgs += 1;
                if content_str.starts_with("[shaken ") || content_str.starts_with("[superseded ") {
                    b.shaken_or_superseded += 1;
                }
            }
            _ => b.user_tokens += toks,
        }
    }
    b.total_tokens = (b.system_tokens
        + b.tool_schema_tokens
        + b.user_tokens
        + b.assistant_tokens
        + b.tool_output_tokens)
        .max(1);
    b
}

#[allow(dead_code)]
pub fn default_db_path() -> PathBuf {
    nk_home_dir().join("sessions.db")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sqlite_wal_fts5_session_and_compaction_work() {
        let p = std::env::temp_dir().join(format!("nk_sess_test_{}.db", std::process::id()));
        let _ = std::fs::remove_file(&p);
        let store = SessionStore::open(&p).unwrap();
        let sid = store.create_session("qwen4", Path::new("/tmp")).unwrap();
        store
            .append_message(
                &sid,
                &serde_json::json!({"role":"user","content":"fix cuda allocator"}),
            )
            .unwrap();
        store
            .append_message(
                &sid,
                &serde_json::json!({"role":"tool","name":"read_file","content":"x".repeat(500)}),
            )
            .unwrap();

        let hits = store.search_history(&sid, "cuda", 5).unwrap();
        assert_eq!(hits.len(), 1);
        assert!(hits[0].snippet.contains("cuda"));

        // Verify punctuation queries (`foo.rs`, `nk-cli`, `std::io`, `/api/scan`) never throw FTS5 syntax errors!
        store
            .append_message(
                &sid,
                &serde_json::json!({"role":"user","content":"inspect crates/nk-cli/src/main.rs and std::io::Write"}),
            )
            .unwrap();
        assert_eq!(
            store
                .search_history(&sid, "crates/nk-cli/src/main.rs", 5)
                .unwrap()
                .len(),
            1
        );
        assert_eq!(
            store
                .search_history(&sid, "std::io::Write", 5)
                .unwrap()
                .len(),
            1
        );

        // Verify supersede_file_reads only matches exact file header (`a.rs` must NEVER wipe `beta_a.rs`)
        let mut sup_msgs = vec![
            serde_json::json!({"role":"tool","name":"read_file","content": format!("[file:beta_a.rs L1-L10/10]\n{}", "x".repeat(300))}),
            serde_json::json!({"role":"tool","name":"read_file","content": format!("[file:a.rs L1-L10/10]\n{}", "y".repeat(300))}),
            serde_json::json!({"role":"user","content":"latest"}),
        ];
        assert_eq!(supersede_file_reads(&mut sup_msgs, "a.rs"), 1);
        assert!(
            sup_msgs[0]["content"]
                .as_str()
                .unwrap()
                .starts_with("[file:beta_a.rs ")
        );
        assert!(
            sup_msgs[1]["content"]
                .as_str()
                .unwrap()
                .starts_with("[superseded read_file(a.rs)")
        );

        let mut msgs = store.load_messages(&sid).unwrap();
        assert_eq!(msgs.len(), 3);
        assert_eq!(shake_messages(&mut msgs, 0), 1);
        assert!(msgs[1]["content"].as_str().unwrap().contains("shaken"));

        // Auto-budget enforcement compacts bulky histories cleanly below threshold
        let mut big_msgs = vec![serde_json::json!({"role":"system","content":"sys"})];
        for i in 0..12 {
            big_msgs.push(serde_json::json!({"role":"user","content": format!("u{i}")}));
            big_msgs.push(serde_json::json!({"role":"assistant","content": format!("<think>{}</think>answer {i}", "t".repeat(400))}));
            big_msgs.push(
                serde_json::json!({"role":"tool","name":"read_file","content":"y".repeat(600)}),
            );
        }
        let note = auto_enforce_budget(&mut big_msgs, 2048, Some(1900), 256);
        assert!(
            note.is_some(),
            "expected auto_enforce_budget to compact near threshold"
        );
        assert!(estimate_messages_tokens_with_tools(&big_msgs, 256) < 1600);
        // Verify Stage-3 trims giant single-turn burst even when messages.len() <= 5
        let mut burst = vec![
            serde_json::json!({"role":"system","content":"sys"}),
            serde_json::json!({"role":"user","content":"inspect big file"}),
            serde_json::json!({"role":"tool","name":"read_file","content":"z".repeat(12000)}),
        ];
        let bnote = auto_enforce_budget(&mut burst, 2048, None, 256);
        assert!(
            bnote.is_some(),
            "expected Stage-3 trim on giant single-turn tool output"
        );
        assert!(burst[2]["content"].as_str().unwrap().len() < 4000);
        // Verify strip_think_blocks preserves visible answer
        assert_eq!(
            strip_think_blocks("<think>long chain</think>\nFinal answer."),
            "Final answer."
        );

        // Verify latest_session_id skips empty system-only sessions and honors exclude_id!
        let empty_sid = store.create_session("qwen4", Path::new("/tmp")).unwrap();
        store
            .append_message(
                &empty_sid,
                &serde_json::json!({"role":"system","content":"sys only"}),
            )
            .unwrap();
        assert_eq!(
            store
                .latest_session_id(Some(Path::new("/tmp")), None)
                .as_deref(),
            Some(sid.as_str()),
            "latest_session_id must skip system-only empty sessions"
        );
        assert_eq!(
            store.latest_session_id(Some(Path::new("/tmp")), Some(&sid)),
            None,
            "latest_session_id must honor exclude_id"
        );
        let listed = store.list_sessions(10).unwrap();
        assert_eq!(
            listed.len(),
            1,
            "list_sessions must filter out empty system-only sessions"
        );
        assert_eq!(listed[0].id, sid);

        // Verify >120-message resume never leaves an orphaned leading `tool` message at index 1!
        let big_sid = store.create_session("qwen4", Path::new("/tmp")).unwrap();
        store
            .append_message(
                &big_sid,
                &serde_json::json!({"role":"system","content":"sys"}),
            )
            .unwrap();
        for i in 0..70 {
            store
                .append_message(
                    &big_sid,
                    &serde_json::json!({"role":"user","content": format!("q{i}")}),
                )
                .unwrap();
            store
                .append_message(&big_sid, &serde_json::json!({"role":"tool","tool_call_id": format!("c{i}"),"name":"read_file","content":"ok"}))
                .unwrap();
        }
        let loaded_big = store.load_messages(&big_sid).unwrap();
        assert_eq!(loaded_big[0]["role"], "system");
        assert_ne!(
            loaded_big[1]["role"], "tool",
            "resumed history must not start with orphaned tool msg"
        );

        // Verify customizable auto_enforce_budget_pct threshold (e.g. 60% triggers where 90% does not)
        let mut mid_msgs = vec![serde_json::json!({"role":"system","content":"sys"})];
        for i in 0..8 {
            mid_msgs.push(serde_json::json!({"role":"user","content": format!("u{i}")}));
            mid_msgs.push(
                serde_json::json!({"role":"tool","name":"read_file","content":"a".repeat(450)}),
            );
        }
        let mut mid_90 = mid_msgs.clone();
        assert!(
            auto_enforce_budget_pct(&mut mid_90, 2048, Some(1400), 100, 90).is_none(),
            "90% threshold should not trigger at 1400/2048"
        );
        let mut mid_60 = mid_msgs;
        assert!(
            auto_enforce_budget_pct(&mut mid_60, 2048, Some(1400), 100, 60).is_some(),
            "60% threshold must trigger at 1400/2048"
        );

        // Regression test: compact_messages after a 5-tool burst MUST NOT walk `split` to the end
        // and leave a trailing `assistant` (`summary_ack`) turn that Gemini rejects with 400!
        let mut tool_burst = vec![
            serde_json::json!({"role": "system", "content": "sys"}),
            serde_json::json!({"role": "user", "content": "old turn 1"}),
            serde_json::json!({"role": "assistant", "content": "old reply 1"}),
            serde_json::json!({"role": "user", "content": "read 5 files"}),
            serde_json::json!({
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": "{\"path\":\"1\"}"}},
                    {"id": "c2", "type": "function", "function": {"name": "read_file", "arguments": "{\"path\":\"2\"}"}},
                    {"id": "c3", "type": "function", "function": {"name": "read_file", "arguments": "{\"path\":\"3\"}"}},
                    {"id": "c4", "type": "function", "function": {"name": "read_file", "arguments": "{\"path\":\"4\"}"}},
                    {"id": "c5", "type": "function", "function": {"name": "read_file", "arguments": "{\"path\":\"5\"}"}}
                ]
            }),
            serde_json::json!({"role": "tool", "tool_call_id": "c1", "name": "read_file", "content": "f1"}),
            serde_json::json!({"role": "tool", "tool_call_id": "c2", "name": "read_file", "content": "f2"}),
            serde_json::json!({"role": "tool", "tool_call_id": "c3", "name": "read_file", "content": "f3"}),
            serde_json::json!({"role": "tool", "tool_call_id": "c4", "name": "read_file", "content": "f4"}),
            serde_json::json!({"role": "tool", "tool_call_id": "c5", "name": "read_file", "content": "f5"}),
        ];
        let dropped = compact_messages(&mut tool_burst, 4);
        assert!(dropped > 0, "expected older turns to be compacted");
        assert_eq!(
            tool_burst
                .last()
                .and_then(|m| m.get("role"))
                .and_then(|v| v.as_str()),
            Some("tool"),
            "compacted tool burst MUST end on `tool`, never `assistant`: {tool_burst:?}"
        );
        let kept_tool_count = tool_burst
            .iter()
            .filter(|m| m.get("role").and_then(|v| v.as_str()) == Some("tool"))
            .count();
        assert_eq!(
            kept_tool_count, 5,
            "all 5 active tool responses must stay intact"
        );

        let _ = std::fs::remove_file(&p);
    }
}
