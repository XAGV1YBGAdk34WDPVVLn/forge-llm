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
        let now = Self::now_secs();
        let pid = std::process::id();
        let id = format!("s{now}-{pid:x}");
        self.conn
            .execute(
                "INSERT INTO sessions(id, model, cwd, created_at, updated_at) VALUES (?1, ?2, ?3, ?4, ?4)",
                params![id, model, cwd.display().to_string(), now],
            )
            .map_err(|e| e.to_string())?;
        Ok(id)
    }

    pub fn latest_session_id(&self, cwd: Option<&Path>) -> Option<String> {
        if let Some(dir) = cwd {
            let cwd_s = dir.display().to_string();
            if let Ok(id) = self.conn.query_row(
                "SELECT id FROM sessions WHERE cwd = ?1 ORDER BY updated_at DESC LIMIT 1",
                params![cwd_s],
                |r| r.get::<_, String>(0),
            ) {
                return Some(id);
            }
        }
        self.conn
            .query_row(
                "SELECT id FROM sessions ORDER BY updated_at DESC LIMIT 1",
                [],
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
                 FROM sessions s ORDER BY s.updated_at DESC LIMIT ?1",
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
        let content = msg
            .get("content")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();
        let raw_json = serde_json::to_string(msg).map_err(|e| e.to_string())?;
        self.conn
            .execute(
                "INSERT INTO messages(session_id, role, content, raw_json, created_at) VALUES (?1, ?2, ?3, ?4, ?5)",
                params![session_id, role, content, raw_json, now],
            )
            .map_err(|e| e.to_string())?;
        let _ = self.conn.execute(
            "UPDATE sessions SET updated_at = ?1 WHERE id = ?2",
            params![now, session_id],
        );
        Ok(())
    }

    pub fn load_messages(&self, session_id: &str) -> Result<Vec<serde_json::Value>, String> {
        let mut stmt = self
            .conn
            .prepare("SELECT raw_json FROM messages WHERE session_id = ?1 ORDER BY id ASC")
            .map_err(|e| e.to_string())?;
        let rows = stmt
            .query_map(params![session_id], |r| r.get::<_, String>(0))
            .map_err(|e| e.to_string())?;
        let mut out = Vec::new();
        for raw in rows {
            let s = raw.map_err(|e| e.to_string())?;
            if let Ok(val) = serde_json::from_str::<serde_json::Value>(&s) {
                out.push(val);
            }
        }
        Ok(out)
    }

    pub fn search_history(&self, session_id: &str, query: &str, limit: usize) -> Result<Vec<TurnMatch>, String> {
        let mut stmt = self
            .conn
            .prepare(
                "SELECT rowid, role, substr(content, 1, 140)
                 FROM messages_fts
                 WHERE session_id = ?1 AND messages_fts MATCH ?2
                 ORDER BY rowid DESC LIMIT ?3",
            )
            .map_err(|e| e.to_string())?;
        let rows = stmt
            .query_map(params![session_id, query, limit as i64], |r| {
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
}

/// Tier-1 observation masking (`/shake`): masks bulky old tool outputs while keeping recent turns intact.
pub fn shake_messages(messages: &mut [serde_json::Value], keep_tail: usize) -> usize {
    let cutoff = messages.len().saturating_sub(keep_tail);
    let mut masked = 0usize;
    for msg in messages.iter_mut().take(cutoff) {
        if msg.get("role").and_then(|v| v.as_str()) == Some("tool")
            && let Some(content) = msg.get("content").and_then(|v| v.as_str())
            && content.len() > 240
        {
            let name = msg
                .get("name")
                .and_then(|v| v.as_str())
                .unwrap_or("tool");
            let summary = format!(
                "[shaken {name} output: {} bytes omitted; use /history to inspect]",
                content.len()
            );
            msg["content"] = serde_json::Value::String(summary);
            masked += 1;
        }
    }
    masked
}

/// Tier-2 structured handoff compaction (`/compact`): keeps system prompt + summary + last `keep_tail` messages.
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
    let split = messages.len().saturating_sub(keep_tail);
    if split <= start {
        return 0;
    }
    let dropped = split - start;
    let mut bullets = Vec::new();
    for m in &messages[start..split] {
        let role = m.get("role").and_then(|r| r.as_str()).unwrap_or("msg");
        let text = m.get("content").and_then(|c| c.as_str()).unwrap_or("");
        let preview: String = text.chars().take(120).collect();
        if !preview.trim().is_empty() {
            bullets.push(format!("- [{role}] {}", preview.replace('\n', " ")));
        }
    }
    let summary_msg = serde_json::json!({
        "role": "user",
        "content": format!(
            "[Compacted earlier conversation ({dropped} messages)]:\n{}",
            bullets.into_iter().take(24).collect::<Vec<_>>().join("\n")
        )
    });
    let mut next = Vec::with_capacity(keep_tail + 2);
    if has_sys {
        next.push(messages[0].clone());
    }
    next.push(summary_msg);
    next.extend_from_slice(&messages[split..]);
    *messages = next;
    dropped
}

/// Rough char-based token estimator (~3.6 chars/tok) for pre-send auto-budget checks.
pub fn estimate_messages_tokens(messages: &[serde_json::Value]) -> usize {
    let chars: usize = messages
        .iter()
        .map(|m| {
            m.get("content")
                .map(|c| c.to_string().len())
                .unwrap_or(0)
                + m.get("tool_calls")
                    .map(|tc| tc.to_string().len())
                    .unwrap_or(0)
                + 24
        })
        .sum();
    (chars / 4).max(1)
}

/// Auto-enforce context budget before sending: shakes bulky tool outputs and compacts older
/// turns down to ~55% when estimated or last-reported prompt tokens approach `max_ctx`.
/// Returns `Some(summary_note)` if any compaction occurred.
pub fn auto_enforce_budget(
    messages: &mut Vec<serde_json::Value>,
    max_ctx: usize,
    last_prompt_tokens: Option<usize>,
) -> Option<String> {
    if max_ctx < 1024 {
        return None;
    }
    let reserve = (max_ctx / 6).clamp(1024, 3072);
    let threshold = max_ctx.saturating_sub(reserve);
    let est = estimate_messages_tokens(messages);
    let current = est.max(last_prompt_tokens.unwrap_or(0));
    if current < threshold {
        return None;
    }
    let shook = shake_messages(messages, 4);
    let est_after_shake = estimate_messages_tokens(messages);
    let mut compacted = 0usize;
    if est_after_shake >= (threshold * 60 / 100) && messages.len() > 6 {
        compacted = compact_messages(messages, 4);
    }
    if shook == 0 && compacted == 0 {
        return None;
    }
    let after = estimate_messages_tokens(messages);
    Some(format!(
        "auto-budget: {current} -> ~{after} tok (shook {shook}, compacted {compacted}; full FTS5 history in SQLite)"
    ))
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
            .append_message(&sid, &serde_json::json!({"role":"user","content":"fix cuda allocator"}))
            .unwrap();
        store
            .append_message(&sid, &serde_json::json!({"role":"tool","name":"read_file","content":"x".repeat(500)}))
            .unwrap();

        let hits = store.search_history(&sid, "cuda", 5).unwrap();
        assert_eq!(hits.len(), 1);
        assert!(hits[0].snippet.contains("cuda"));

        let mut msgs = store.load_messages(&sid).unwrap();
        assert_eq!(msgs.len(), 2);
        assert_eq!(shake_messages(&mut msgs, 0), 1);
        assert!(msgs[1]["content"].as_str().unwrap().contains("shaken"));

        // Auto-budget enforcement compacts bulky histories cleanly below threshold
        let mut big_msgs = vec![serde_json::json!({"role":"system","content":"sys"})];
        for i in 0..12 {
            big_msgs.push(serde_json::json!({"role":"user","content": format!("u{i}")}));
            big_msgs.push(serde_json::json!({"role":"tool","name":"read_file","content":"y".repeat(600)}));
        }
        let note = auto_enforce_budget(&mut big_msgs, 2048, Some(1900));
        assert!(note.is_some(), "expected auto_enforce_budget to compact near threshold");
        assert!(estimate_messages_tokens(&big_msgs) < 1500);

        let _ = std::fs::remove_file(&p);
    }
}
