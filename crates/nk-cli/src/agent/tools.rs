//! Sandboxed workspace tools (`list_dir`, `read_file`, `grep_search`, `edit_file`, `write_file`, `run_command`).

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

/// OpenAI `tools` JSON schema array advertised to the model in `agent` mode.
pub fn builtin_tool_schemas() -> Vec<serde_json::Value> {
    vec![
        serde_json::json!({
            "type": "function",
            "function": {
                "name": "list_dir",
                "description": "List files and directories under a relative path in the workspace.",
                "parameters": {
                    "type": "object",
                    "properties": { "path": { "type": "string", "description": "Relative directory path (default '.')" } }
                }
            }
        }),
        serde_json::json!({
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "Read a workspace file with optional 1-based start_line and end_line.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": { "type": "string" },
                        "start_line": { "type": "integer" },
                        "end_line": { "type": "integer" }
                    },
                    "required": ["path"]
                }
            }
        }),
        serde_json::json!({
            "type": "function",
            "function": {
                "name": "grep_search",
                "description": "Search workspace text files for a substring pattern (case-insensitive option).",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": { "type": "string" },
                        "path": { "type": "string" }
                    },
                    "required": ["query"]
                }
            }
        }),
        serde_json::json!({
            "type": "function",
            "function": {
                "name": "edit_file",
                "description": "Replace an exact target snippet in a workspace file.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": { "type": "string" },
                        "target": { "type": "string" },
                        "replacement": { "type": "string" }
                    },
                    "required": ["path", "target", "replacement"]
                }
            }
        }),
        serde_json::json!({
            "type": "function",
            "function": {
                "name": "write_file",
                "description": "Create or overwrite a workspace file with full content.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": { "type": "string" },
                        "content": { "type": "string" }
                    },
                    "required": ["path", "content"]
                }
            }
        }),
        serde_json::json!({
            "type": "function",
            "function": {
                "name": "run_command",
                "description": "Execute a shell command inside the workspace directory.",
                "parameters": {
                    "type": "object",
                    "properties": { "command": { "type": "string" } },
                    "required": ["command"]
                }
            }
        }),
    ]
}

/// Resolve `rel` safely inside `root`, blocking `..` escapes outside the workspace.
pub fn resolve_sandboxed(root: &Path, rel: &str) -> Result<PathBuf, String> {
    let canon_root = root.canonicalize().map_err(|e| e.to_string())?;
    let candidate = if Path::new(rel).is_absolute() {
        PathBuf::from(rel)
    } else {
        canon_root.join(rel)
    };
    let resolved = if candidate.exists() {
        candidate.canonicalize().map_err(|e| e.to_string())?
    } else {
        // Normalize parent for new files
        let parent = candidate
            .parent()
            .ok_or_else(|| "invalid target path".to_string())?;
        let fname = candidate
            .file_name()
            .ok_or_else(|| "missing file name".to_string())?;
        let base = if parent.exists() {
            parent.canonicalize().map_err(|e| e.to_string())?
        } else {
            // Walk up until existing ancestor
            let mut cur = parent.to_path_buf();
            let mut tail = Vec::new();
            while !cur.exists() {
                if let Some(n) = cur.file_name() {
                    tail.push(n.to_os_string());
                }
                if !cur.pop() {
                    break;
                }
            }
            let mut c = cur.canonicalize().map_err(|e| e.to_string())?;
            for seg in tail.into_iter().rev() {
                c.push(seg);
            }
            c
        };
        base.join(fname)
    };
    if !resolved.starts_with(&canon_root) {
        return Err(format!("sandbox blocked path outside workspace: {rel}"));
    }
    Ok(resolved)
}

/// Execute a built-in workspace tool and return `(compact_summary, full_output)`.
pub fn execute_tool(root: &Path, name: &str, args: &serde_json::Value) -> Result<(String, String), String> {
    match name {
        "list_dir" => {
            let rel = args.get("path").and_then(|v| v.as_str()).unwrap_or(".");
            let dir = resolve_sandboxed(root, rel)?;
            let mut entries = Vec::new();
            for e in fs::read_dir(&dir).map_err(|e| e.to_string())?.flatten() {
                let n = e.file_name().to_string_lossy().to_string();
                if n.starts_with('.') && n != ".env.example" {
                    continue;
                }
                let is_dir = e.file_type().map(|t| t.is_dir()).unwrap_or(false);
                entries.push(if is_dir { format!("{n}/") } else { n });
            }
            entries.sort();
            let count = entries.len();
            Ok((format!("{rel} ({count} entries)"), entries.join("\n")))
        }
        "read_file" => {
            let rel = args
                .get("path")
                .and_then(|v| v.as_str())
                .ok_or("missing `path`")?;
            let path = resolve_sandboxed(root, rel)?;
            let raw = fs::read_to_string(&path).map_err(|e| e.to_string())?;
            let lines: Vec<&str> = raw.lines().collect();
            let total = lines.len();
            let start = args
                .get("start_line")
                .and_then(|v| v.as_u64())
                .map(|v| (v as usize).saturating_sub(1))
                .unwrap_or(0)
                .min(total);
            let end = args
                .get("end_line")
                .and_then(|v| v.as_u64())
                .map(|v| (v as usize).min(total))
                .unwrap_or((start + 250).min(total));
            let mut out = String::new();
            for (i, line) in lines[start..end].iter().enumerate() {
                out.push_str(&format!("{:>4}: {line}\n", start + i + 1));
            }
            Ok((format!("{rel} (L{}-L{}/{total})", start + 1, end), out))
        }
        "grep_search" => {
            let query = args
                .get("query")
                .and_then(|v| v.as_str())
                .ok_or("missing `query`")?;
            let rel = args.get("path").and_then(|v| v.as_str()).unwrap_or(".");
            let target = resolve_sandboxed(root, rel)?;
            let mut hits = Vec::new();
            grep_walk(&target, root, query, &mut hits, 80);
            let summary = format!("'{query}' ({} match(es))", hits.len());
            Ok((summary, hits.join("\n")))
        }
        "edit_file" => {
            let rel = args.get("path").and_then(|v| v.as_str()).ok_or("missing `path`")?;
            let target = args.get("target").and_then(|v| v.as_str()).ok_or("missing `target`")?;
            let repl = args.get("replacement").and_then(|v| v.as_str()).ok_or("missing `replacement`")?;
            let path = resolve_sandboxed(root, rel)?;
            let raw = fs::read_to_string(&path).map_err(|e| e.to_string())?;
            if !raw.contains(target) {
                return Err(format!("target snippet not found in {rel}"));
            }
            let updated = raw.replacen(target, repl, 1);
            fs::write(&path, updated).map_err(|e| e.to_string())?;
            Ok((format!("edited {rel}"), format!("Successfully edited {rel}")))
        }
        "write_file" => {
            let rel = args.get("path").and_then(|v| v.as_str()).ok_or("missing `path`")?;
            let content = args.get("content").and_then(|v| v.as_str()).ok_or("missing `content`")?;
            let path = resolve_sandboxed(root, rel)?;
            if let Some(p) = path.parent() {
                fs::create_dir_all(p).map_err(|e| e.to_string())?;
            }
            fs::write(&path, content).map_err(|e| e.to_string())?;
            Ok((
                format!("wrote {rel} ({} bytes)", content.len()),
                format!("Wrote {} bytes to {rel}", content.len()),
            ))
        }
        "run_command" => {
            let cmd = args.get("command").and_then(|v| v.as_str()).ok_or("missing `command`")?;
            let out = Command::new("bash")
                .args(["-lc", cmd])
                .current_dir(root)
                .output()
                .map_err(|e| e.to_string())?;
            let code = out.status.code().unwrap_or(-1);
            let mut combined = String::from_utf8_lossy(&out.stdout).to_string();
            let stderr = String::from_utf8_lossy(&out.stderr);
            if !stderr.is_empty() {
                if !combined.is_empty() {
                    combined.push('\n');
                }
                combined.push_str(&stderr);
            }
            if combined.len() > 8000 {
                combined.truncate(8000);
                combined.push_str("\n...[truncated]");
            }
            Ok((format!("exit {code}"), format!("exit_code={code}\n{combined}")))
        }
        other => Err(format!("unknown tool: {other}")),
    }
}

fn grep_walk(dir: &Path, root: &Path, query: &str, hits: &mut Vec<String>, max_hits: usize) {
    if hits.len() >= max_hits {
        return;
    }
    if dir.is_file() {
        grep_file(dir, root, query, hits, max_hits);
        return;
    }
    let Ok(rd) = fs::read_dir(dir) else {
        return;
    };
    for e in rd.flatten() {
        if hits.len() >= max_hits {
            break;
        }
        let name = e.file_name().to_string_lossy().to_string();
        if matches!(name.as_str(), ".git" | "target" | "node_modules" | "__pycache__") {
            continue;
        }
        let p = e.path();
        if p.is_dir() {
            grep_walk(&p, root, query, hits, max_hits);
        } else if p.is_file() {
            grep_file(&p, root, query, hits, max_hits);
        }
    }
}

fn grep_file(path: &Path, root: &Path, query: &str, hits: &mut Vec<String>, max_hits: usize) {
    let Ok(meta) = fs::metadata(path) else {
        return;
    };
    if meta.len() > 512 * 1024 {
        return;
    }
    let Ok(txt) = fs::read_to_string(path) else {
        return;
    };
    let rel = path.strip_prefix(root).unwrap_or(path).display();
    for (idx, line) in txt.lines().enumerate() {
        if line.contains(query) {
            hits.push(format!("{rel}:{}: {}", idx + 1, line.trim()));
            if hits.len() >= max_hits {
                break;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sandbox_blocks_escape_and_tools_edit_and_grep() {
        let dir = std::env::temp_dir().join(format!("nk_tools_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        assert!(resolve_sandboxed(&dir, "../../etc/passwd").is_err());

        execute_tool(&dir, "write_file", &serde_json::json!({"path": "demo.txt", "content": "alpha\nbeta\n"})).unwrap();
        execute_tool(&dir, "edit_file", &serde_json::json!({"path": "demo.txt", "target": "beta", "replacement": "gamma"})).unwrap();
        let (_, grep_out) = execute_tool(&dir, "grep_search", &serde_json::json!({"query": "gamma"})).unwrap();
        assert!(grep_out.contains("demo.txt:2: gamma"));

        let _ = fs::remove_dir_all(&dir);
    }
}
