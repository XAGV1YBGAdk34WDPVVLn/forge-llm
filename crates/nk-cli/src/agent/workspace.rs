//! Workspace intelligence for `nk`:
//! - Automatic project rules discovery (`AGENTS.md`, `CLAUDE.md`, `.nk/AGENTS.md`, `.nk/instructions.md`)
//! - Structural repository symbol map (`/map` & `repo_map` tool across Rust, Python, TS/JS, Go, C/C++/CUDA)
//! - Inline `@file[:start-end]` context mention expansion
//! - Contextual `<Tab>` completion for `/slash` commands and `@workspace/paths`
//! - Session transcript exporter (`/export` / `/share` -> Markdown, standalone dark-theme HTML, or JSON)

use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};

use super::session::strip_think_blocks;
use super::tools::resolve_sandboxed;

const MAX_RULES_TOTAL_CHARS: usize = 12_000;
const RULE_CANDIDATES: &[&str] = &[
    "AGENTS.md",
    "CLAUDE.md",
    ".nk/AGENTS.md",
    ".nk/instructions.md",
    ".nk/rules.md",
];

#[derive(Debug, Clone, Default)]
pub struct ProjectRules {
    pub files: Vec<String>,
    pub combined_block: String,
    pub est_tokens: usize,
}

/// Discover and load workspace instruction files (`AGENTS.md`, `CLAUDE.md`, `.nk/instructions.md`),
/// deduplicating canonical paths and capping total characters so a 16k local context stays roomy.
pub fn load_project_rules(workspace: &Path) -> ProjectRules {
    let mut seen_canon = BTreeSet::new();
    let mut files = Vec::new();
    let mut sections = Vec::new();
    let mut used_chars = 0usize;

    for rel in RULE_CANDIDATES {
        let p = workspace.join(rel);
        if !p.is_file() {
            continue;
        }
        if let Ok(canon) = p.canonicalize()
            && !seen_canon.insert(canon)
        {
            continue;
        }
        let Ok(raw) = fs::read_to_string(&p) else {
            continue;
        };
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            continue;
        }
        let remain = MAX_RULES_TOTAL_CHARS.saturating_sub(used_chars);
        if remain < 128 {
            break;
        }
        let body: String = if trimmed.chars().count() > remain {
            let mut s: String = trimmed.chars().take(remain).collect();
            s.push_str("\n...[truncated project rules to fit context budget]");
            s
        } else {
            trimmed.to_string()
        };
        used_chars += body.len();
        files.push((*rel).to_string());
        sections.push(format!(
            "<project_rules source=\"{rel}\">\n{body}\n</project_rules>"
        ));
    }

    let combined_block = sections.join("\n\n");
    let est_tokens = combined_block.len() / 3;
    ProjectRules {
        files,
        combined_block,
        est_tokens,
    }
}

/// Assemble the prefix-pinned `messages[0]` system prompt with workspace rules appended cleanly.
/// Kept mode-independent so switching `agent` <-> `plan` <-> `ask` preserves 100% KV prefix cache reuse!
pub fn compose_system_prompt(base_system: &str, rules: &ProjectRules) -> String {
    let mut out = base_system.trim().to_string();
    if !rules.combined_block.is_empty() {
        out.push_str("\n\n");
        out.push_str(&rules.combined_block);
    }
    out
}

/// Build a compact Aider-style structural symbol & file tree map of the workspace (or subdirectory).
pub fn build_repo_map(
    root: &Path,
    sub_path: Option<&str>,
    max_chars: usize,
) -> Result<String, String> {
    let rel = sub_path
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(".");
    let target = resolve_sandboxed(root, rel)?;
    let canon_root = root.canonicalize().map_err(|e| e.to_string())?;

    let mut files = Vec::new();
    collect_workspace_files(&target, &canon_root, &mut files, 400);
    files.sort();

    if files.is_empty() {
        return Ok(format!("[repo_map:{rel}] (no source files found)"));
    }

    let cap = max_chars.clamp(800, 24_000);
    let mut out = format!("[repo_map:{rel} ({} files scanned)]\n", files.len());

    for (shown_files, rel_file) in files.iter().enumerate() {
        let full = canon_root.join(rel_file);
        let symbols = extract_file_symbols(&full, 14);
        let mut entry = format!("{rel_file}\n");
        for (line_no, sig) in symbols {
            entry.push_str(&format!("  L{line_no}: {sig}\n"));
        }
        if out.len() + entry.len() > cap && shown_files > 0 {
            let omitted = files.len().saturating_sub(shown_files);
            out.push_str(&format!(
                "...[repo_map capped at {cap} chars; {omitted} more file(s) — pass a narrower `path`]\n"
            ));
            break;
        }
        out.push_str(&entry);
    }

    Ok(out)
}

fn is_ignored_dir(name: &str) -> bool {
    matches!(
        name,
        ".git"
            | "target"
            | "node_modules"
            | "__pycache__"
            | ".venv"
            | "venv"
            | "dist"
            | "build"
            | ".next"
            | ".cache"
            | ".pytest_cache"
            | ".mypy_cache"
    )
}

fn collect_workspace_files(dir: &Path, canon_root: &Path, out: &mut Vec<String>, max_files: usize) {
    if out.len() >= max_files {
        return;
    }
    if dir.is_file() {
        if let Ok(rel) = dir.strip_prefix(canon_root) {
            out.push(rel.to_string_lossy().replace('\\', "/"));
        }
        return;
    }
    let Ok(rd) = fs::read_dir(dir) else {
        return;
    };
    let mut entries: Vec<_> = rd.flatten().collect();
    entries.sort_by_key(|e| e.file_name());
    for e in entries {
        if out.len() >= max_files {
            break;
        }
        let name = e.file_name().to_string_lossy().to_string();
        if is_ignored_dir(&name) || (name.starts_with('.') && name != ".github") {
            continue;
        }
        let p = e.path();
        let Ok(ft) = e.file_type() else {
            continue;
        };
        if ft.is_dir() {
            collect_workspace_files(&p, canon_root, out, max_files);
        } else if ft.is_file()
            && let Ok(rel) = p.strip_prefix(canon_root)
        {
            out.push(rel.to_string_lossy().replace('\\', "/"));
        }
    }
}

fn extract_file_symbols(path: &Path, max_per_file: usize) -> Vec<(usize, String)> {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    if !matches!(
        ext.as_str(),
        "rs" | "py" | "ts" | "tsx" | "js" | "jsx" | "go" | "c" | "h" | "cpp" | "hpp" | "cu" | "cuh"
    ) {
        return Vec::new();
    }
    let Ok(meta) = fs::metadata(path) else {
        return Vec::new();
    };
    if meta.len() > 384 * 1024 {
        return Vec::new();
    }
    let Ok(txt) = fs::read_to_string(path) else {
        return Vec::new();
    };

    let mut out = Vec::new();
    for (idx, raw_line) in txt.lines().enumerate() {
        if out.len() >= max_per_file {
            break;
        }
        let trimmed = raw_line.trim();
        if trimmed.is_empty()
            || trimmed.starts_with("//")
            || trimmed.starts_with('#')
            || trimmed.starts_with('*')
        {
            continue;
        }
        let is_sym = match ext.as_str() {
            "rs" => {
                // Top-level or 1-indent items
                let indent = raw_line.len() - raw_line.trim_start().len();
                indent <= 4
                    && (trimmed.starts_with("pub fn ")
                        || trimmed.starts_with("pub async fn ")
                        || trimmed.starts_with("pub const fn ")
                        || trimmed.starts_with("pub struct ")
                        || trimmed.starts_with("pub enum ")
                        || trimmed.starts_with("pub trait ")
                        || trimmed.starts_with("pub mod ")
                        || trimmed.starts_with("struct ")
                        || trimmed.starts_with("enum ")
                        || trimmed.starts_with("trait ")
                        || trimmed.starts_with("impl ")
                        || trimmed.starts_with("impl<")
                        || (indent == 0
                            && (trimmed.starts_with("fn ") || trimmed.starts_with("async fn "))))
            }
            "py" => {
                let indent = raw_line.len() - raw_line.trim_start().len();
                indent <= 4
                    && (trimmed.starts_with("class ")
                        || trimmed.starts_with("def ")
                        || trimmed.starts_with("async def "))
            }
            "ts" | "tsx" | "js" | "jsx" => {
                trimmed.starts_with("export function ")
                    || trimmed.starts_with("export async function ")
                    || trimmed.starts_with("export class ")
                    || trimmed.starts_with("export interface ")
                    || trimmed.starts_with("export type ")
                    || trimmed.starts_with("class ")
                    || trimmed.starts_with("function ")
                    || trimmed.starts_with("interface ")
            }
            "go" => trimmed.starts_with("func ") || trimmed.starts_with("type "),
            "c" | "h" | "cpp" | "hpp" | "cu" | "cuh" => {
                let indent = raw_line.len() - raw_line.trim_start().len();
                indent == 0
                    && (trimmed.starts_with("__global__ ")
                        || trimmed.starts_with("class ")
                        || trimmed.starts_with("struct ")
                        || (trimmed.contains('(') && !trimmed.ends_with(';')))
            }
            _ => false,
        };
        if is_sym {
            let clean = trimmed.trim_end_matches('{').trim_end_matches(':').trim();
            let clipped: String = if clean.chars().count() > 100 {
                let h: String = clean.chars().take(99).collect();
                format!("{h}…")
            } else {
                clean.to_string()
            };
            out.push((idx + 1, clipped));
        }
    }
    out
}

/// Expand inline `@path/to/file` and `@path/to/file:10-50` mentions in a user prompt.
/// Ignores email/domain patterns (`user@host`) and fenced code blocks.
/// Returns `(expanded_prompt, attached_summaries)`.
pub fn expand_at_mentions(root: &Path, prompt: &str) -> (String, Vec<String>) {
    if !prompt.contains('@') {
        return (prompt.to_string(), Vec::new());
    }

    let mut seen = BTreeSet::new();
    let mut blocks = Vec::new();
    let mut attached = Vec::new();
    let mut in_fence = false;

    for line in prompt.lines() {
        if line.trim_start().starts_with("```") {
            in_fence = !in_fence;
            continue;
        }
        if in_fence {
            continue;
        }
        let chars: Vec<char> = line.chars().collect();
        let mut i = 0usize;
        while i < chars.len() {
            if chars[i] == '@' {
                let valid_boundary = i == 0
                    || matches!(
                        chars[i - 1],
                        ' ' | '\t' | '(' | '[' | '{' | '"' | '\'' | ',' | ';'
                    );
                if valid_boundary {
                    let mut j = i + 1;
                    while j < chars.len()
                        && !chars[j].is_whitespace()
                        && !matches!(chars[j], ')' | ']' | '}' | '"' | '\'' | ',' | ';' | '?')
                    {
                        j += 1;
                    }
                    let token: String = chars[i + 1..j]
                        .iter()
                        .collect::<String>()
                        .trim_end_matches('.')
                        .to_string();
                    if !token.is_empty()
                        && seen.insert(token.clone())
                        && let Some((label, block)) = resolve_at_token(root, &token)
                    {
                        attached.push(label);
                        blocks.push(block);
                    }
                    i = j;
                    continue;
                }
            }
            i += 1;
        }
    }

    if blocks.is_empty() {
        return (prompt.to_string(), Vec::new());
    }
    let expanded = format!("{prompt}\n\n{}", blocks.join("\n\n"));
    (expanded, attached)
}

fn parse_path_and_range(token: &str) -> (&str, Option<(usize, usize)>) {
    if let Some((path_part, range_part)) = token.rsplit_once(':') {
        let r = range_part.trim_start_matches(['L', 'l']);
        if let Some((s_str, e_str)) = r.split_once('-') {
            let e_clean = e_str.trim_start_matches(['L', 'l']);
            if let (Ok(s), Ok(e)) = (s_str.parse::<usize>(), e_clean.parse::<usize>())
                && s >= 1
                && e >= s
            {
                return (path_part, Some((s, e)));
            }
        } else if let Ok(single) = r.parse::<usize>()
            && single >= 1
        {
            let s = single.saturating_sub(15).max(1);
            let e = single + 25;
            return (path_part, Some((s, e)));
        }
    }
    (token, None)
}

fn resolve_at_token(root: &Path, token: &str) -> Option<(String, String)> {
    const MAX_MENTION_CHARS: usize = 8000;
    let (rel_path, line_range) = parse_path_and_range(token);
    if rel_path.is_empty() {
        return None;
    }
    let resolved = resolve_sandboxed(root, rel_path).ok()?;
    if resolved.is_dir() {
        let mut entries = Vec::new();
        for e in fs::read_dir(&resolved).ok()?.flatten() {
            let n = e.file_name().to_string_lossy().to_string();
            if n.starts_with('.') {
                continue;
            }
            let is_d = e.file_type().map(|t| t.is_dir()).unwrap_or(false);
            entries.push(if is_d { format!("{n}/") } else { n });
        }
        entries.sort();
        let label = format!("@{rel_path}/ ({} entries)", entries.len());
        let block = format!(
            "<attached_directory path=\"{rel_path}\">\n{}\n</attached_directory>",
            entries.join("\n")
        );
        return Some((label, block));
    }
    if !resolved.is_file() {
        return None;
    }
    let raw = fs::read_to_string(&resolved).ok()?;
    let lines: Vec<&str> = raw.lines().collect();
    let total = lines.len();
    let (start_idx, end_idx) = match line_range {
        Some((s, e)) => (s.saturating_sub(1).min(total), e.min(total)),
        None => (0, total.min(300)),
    };
    let mut snippet = String::new();
    let mut actual_end = start_idx;
    let mut truncated = false;
    for (offset, ln) in lines[start_idx..end_idx].iter().enumerate() {
        let row = format!("{:>4}: {ln}\n", start_idx + offset + 1);
        if snippet.len() + row.len() > MAX_MENTION_CHARS && offset > 0 {
            truncated = true;
            break;
        }
        snippet.push_str(&row);
        actual_end = start_idx + offset + 1;
    }
    if truncated || actual_end < total {
        snippet.push_str(&format!(
            "...[showing L{}-L{actual_end} of {total} lines]\n",
            start_idx + 1
        ));
    }
    let label = format!("@{rel_path} (L{}-L{actual_end}/{total})", start_idx + 1);
    let block = format!(
        "<attached_file path=\"{rel_path}\" lines=\"L{}-L{actual_end}\" total_lines=\"{total}\">\n{snippet}</attached_file>",
        start_idx + 1
    );
    Some((label, block))
}

/// Built-in slash command names advertised to `<Tab>` autocomplete.
pub const SLASH_COMMANDS: &[&str] = &[
    "/bench",
    "/btw",
    "/clear",
    "/compact",
    "/config",
    "/context",
    "/continue",
    "/ctx",
    "/diag",
    "/diff",
    "/doctor",
    "/effort",
    "/exit",
    "/export",
    "/help",
    "/history",
    "/image",
    "/init",
    "/list",
    "/map",
    "/max-steps",
    "/max-tokens",
    "/mcp",
    "/mode",
    "/model",
    "/new",
    "/opencode",
    "/parallel",
    "/plan",
    "/provider",
    "/pull",
    "/quit",
    "/recommend",
    "/redo",
    "/resume",
    "/rewind",
    "/rm",
    "/rules",
    "/sessions",
    "/settings",
    "/shake",
    "/share",
    "/steps",
    "/switch",
    "/system",
    "/temp",
    "/temperature",
    "/think",
    "/tokens",
    "/turn",
    "/undo",
    "/verbose",
    "/yes",
    "/yolo",
];

/// Compute `<Tab>` completion candidates for the token immediately before `cursor_chars`.
/// Returns `Some((token_start_char_idx, token_end_char_idx, candidates))` when completing `/cmd` or `@path`.
pub fn complete_token_at_cursor(
    root: &Path,
    buf: &str,
    cursor_chars: usize,
) -> Option<(usize, usize, Vec<String>)> {
    let chars: Vec<char> = buf.chars().collect();
    let cur = cursor_chars.min(chars.len());

    // Find start of current whitespace-delimited token
    let mut start = cur;
    while start > 0 && !chars[start - 1].is_whitespace() {
        start -= 1;
    }
    let token: String = chars[start..cur].iter().collect();
    if token.is_empty() {
        return None;
    }

    // 1. Slash command at start of prompt (only leading whitespace allowed before `/`)
    let only_ws_before = chars[..start].iter().all(|c| c.is_whitespace());
    if only_ws_before && token.starts_with('/') {
        let low = token.to_ascii_lowercase();
        let matches: Vec<String> = SLASH_COMMANDS
            .iter()
            .filter(|cmd| cmd.starts_with(&low))
            .map(|cmd| (*cmd).to_string())
            .collect();
        if !matches.is_empty() {
            return Some((start, cur, matches));
        }
        return None;
    }

    // 2. `@path` workspace file/directory completion
    if let Some(raw_rel) = token.strip_prefix('@') {
        let candidates = complete_workspace_paths(root, raw_rel);
        if !candidates.is_empty() {
            let prefixed = candidates.into_iter().map(|p| format!("@{p}")).collect();
            return Some((start, cur, prefixed));
        }
    }

    None
}

fn complete_workspace_paths(root: &Path, partial: &str) -> Vec<String> {
    let clean = partial.trim_start_matches("./");
    let mut out = Vec::new();

    // Fast exact directory prefix match first (e.g. `crates/nk-c` -> `crates/nk-cli/`)
    let (dir_prefix, name_prefix) = match clean.rsplit_once('/') {
        Some((d, f)) => (format!("{d}/"), f.to_ascii_lowercase()),
        None => (String::new(), clean.to_ascii_lowercase()),
    };
    let search_dir = if dir_prefix.is_empty() {
        root.to_path_buf()
    } else {
        root.join(&dir_prefix)
    };
    if let Ok(rd) = fs::read_dir(&search_dir) {
        let mut entries: Vec<_> = rd.flatten().collect();
        entries.sort_by_key(|e| e.file_name());
        for e in entries {
            let fname = e.file_name().to_string_lossy().to_string();
            if is_ignored_dir(&fname) || (fname.starts_with('.') && !name_prefix.starts_with('.')) {
                continue;
            }
            if fname.to_ascii_lowercase().starts_with(&name_prefix) {
                let is_d = e.file_type().map(|t| t.is_dir()).unwrap_or(false);
                let suffix = if is_d { "/" } else { "" };
                out.push(format!("{dir_prefix}{fname}{suffix}"));
                if out.len() >= 16 {
                    return out;
                }
            }
        }
    }

    // Fuzzy filename substring fallback when no direct prefix matched and user typed >= 2 chars
    if out.is_empty()
        && !clean.contains('/')
        && clean.len() >= 2
        && let Ok(canon_root) = root.canonicalize()
    {
        let mut all_files = Vec::new();
        collect_workspace_files(&canon_root, &canon_root, &mut all_files, 800);
        let needle = clean.to_ascii_lowercase();
        // Prefer basename prefix matches before general substring matches
        for f in &all_files {
            let base = f.rsplit('/').next().unwrap_or(f).to_ascii_lowercase();
            if base.starts_with(&needle) {
                out.push(f.clone());
                if out.len() >= 12 {
                    break;
                }
            }
        }
        if out.len() < 12 {
            for f in &all_files {
                if f.to_ascii_lowercase().contains(&needle) && !out.contains(f) {
                    out.push(f.clone());
                    if out.len() >= 12 {
                        break;
                    }
                }
            }
        }
    }

    out
}

/// Generate a deterministic starter `AGENTS.md` scaffold from detected workspace manifests
/// when the user runs `/init` (or used as context for LLM-assisted `/init`).
pub fn generate_agents_md_scaffold(workspace: &Path) -> String {
    let proj_name = workspace
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("Project");
    let has_cargo = workspace.join("Cargo.toml").is_file();
    let has_pyproject =
        workspace.join("pyproject.toml").is_file() || workspace.join("requirements.txt").is_file();
    let has_package_json = workspace.join("package.json").is_file();
    let has_go_mod = workspace.join("go.mod").is_file();
    let has_makefile = workspace.join("Makefile").is_file();
    let has_docker =
        workspace.join("Dockerfile").is_file() || workspace.join("docker-compose.yml").is_file();

    let mut stack = Vec::new();
    if has_cargo {
        stack.push("Rust (Cargo)");
    }
    if has_pyproject {
        stack.push("Python");
    }
    if has_package_json {
        stack.push("TypeScript / Node.js");
    }
    if has_go_mod {
        stack.push("Go");
    }
    if has_docker {
        stack.push("Docker");
    }
    if stack.is_empty() {
        stack.push("General Software");
    }

    let mut cmds = Vec::new();
    if has_makefile {
        cmds.push("- `make test` / `make build` — Primary project Makefile targets");
    }
    if has_cargo {
        cmds.push(
            "- `cargo test --workspace` / `cargo clippy --workspace --all-targets -- -D warnings`",
        );
    }
    if has_pyproject {
        cmds.push("- `pytest` — Python test suite");
    }
    if has_package_json {
        cmds.push("- `npm test` / `npm run build`");
    }
    if has_go_mod {
        cmds.push("- `go test ./...`");
    }
    if cmds.is_empty() {
        cmds.push("- Document build, lint, and test commands here.");
    }

    let map_preview = build_repo_map(workspace, None, 2200).unwrap_or_default();

    format!(
        "# {proj_name} — Agent Engineering Guide (`AGENTS.md`)\n\n\
         ## Tech Stack\n\
         - {}\n\n\
         ## Build, Lint & Test Commands\n\
         {}\n\n\
         ## Coding Conventions\n\
         - Inspect target files (`read_file` / `grep_search` / `repo_map`) before editing.\n\
         - Keep diffs surgical and minimal; avoid unrelated reformatting.\n\
         - Run relevant tests after modifying behavior.\n\n\
         ## Repository Layout Snapshot\n\
         ```text\n\
         {}\
         ```\n",
        stack.join(" · "),
        cmds.join("\n"),
        map_preview
    )
}

fn html_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 16);
    for ch in s.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            _ => out.push(ch),
        }
    }
    out
}

/// Export the active session transcript to `.md`, standalone zero-CDN `.html`, or `.json`.
pub fn export_session(
    workspace: &Path,
    raw_dest: Option<&str>,
    session_id: &str,
    model: &str,
    provider: &str,
    messages: &[serde_json::Value],
) -> Result<PathBuf, String> {
    let sid_label = if session_id.is_empty() {
        "draft"
    } else {
        session_id
    };
    let dest: PathBuf = match raw_dest.map(str::trim).filter(|s| !s.is_empty()) {
        Some(p) => {
            let pb = PathBuf::from(p);
            if pb.is_absolute() {
                pb
            } else {
                workspace.join(pb)
            }
        }
        None => workspace
            .join(".nk")
            .join("exports")
            .join(format!("{sid_label}.html")),
    };

    if let Some(parent) = dest.parent() {
        fs::create_dir_all(parent)
            .map_err(|e| format!("failed to create export directory: {e}"))?;
    }

    let ext = dest
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("md")
        .to_ascii_lowercase();

    match ext.as_str() {
        "json" => {
            let doc = serde_json::json!({
                "session_id": sid_label,
                "provider": provider,
                "model": model,
                "workspace": workspace.display().to_string(),
                "messages": messages,
            });
            let pretty = serde_json::to_string_pretty(&doc).map_err(|e| e.to_string())?;
            fs::write(&dest, pretty).map_err(|e| e.to_string())?;
        }
        "html" | "htm" => {
            let mut body = String::with_capacity(8192);
            body.push_str(&format!(
                "<!DOCTYPE html>\n<html lang=\"en\"><head><meta charset=\"utf-8\">\
                 <meta name=\"viewport\" content=\"width=device-width,initial-scale=1\">\
                 <title>NulKast-LLM Session · {}</title>\
                 <style>\
                 :root{{--bg:#0b0e14;--panel:#131924;--border:#243044;--fg:#e6edf3;--muted:#8b949e;--cyan:#39c5cf;--green:#3fb950;--amber:#d29922;--purple:#bc8cff;}}\
                 *{{box-sizing:border-box}}body{{margin:0;padding:28px 16px;background:var(--bg);color:var(--fg);font:14px/1.6 ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;}}\
                 main{{max-width:920px;margin:0 auto;}}header{{padding:16px 20px;background:var(--panel);border:1px solid var(--border);border-radius:10px;margin-bottom:20px;}}\
                 h1{{margin:0 0 6px;font-size:18px;color:var(--cyan);}}.meta{{color:var(--muted);font-size:12px;}}\
                 .turn{{padding:14px 18px;margin-bottom:12px;border-radius:8px;background:var(--panel);border:1px solid var(--border);}}\
                 .role{{font-weight:700;font-size:12px;text-transform:uppercase;letter-spacing:.06em;margin-bottom:8px;}}\
                 .role.user{{color:var(--cyan);}}.role.assistant{{color:var(--green);}}.role.tool{{color:var(--amber);}}\
                 pre{{margin:0;white-space:pre-wrap;word-break:break-word;font:inherit;}}\
                 details{{margin-top:6px;}}summary{{cursor:pointer;color:var(--muted);font-size:12px;}}\
                 </style></head><body><main>\
                 <header><h1>NulKast-LLM Session Transcript</h1>\
                 <div class=\"meta\">session: <b>{}</b> · model: <b>{}</b> · provider: <b>{}</b> · workspace: {}</div></header>\n",
                html_escape(sid_label),
                html_escape(sid_label),
                html_escape(model),
                html_escape(provider),
                html_escape(&workspace.display().to_string()),
            ));

            for msg in messages {
                let role = msg.get("role").and_then(|v| v.as_str()).unwrap_or("msg");
                if role == "system" {
                    continue;
                }
                let raw_content = match msg.get("content") {
                    Some(serde_json::Value::String(s)) => s.clone(),
                    Some(other) => other.to_string(),
                    None => String::new(),
                };
                if role == "tool" {
                    let tname = msg.get("name").and_then(|v| v.as_str()).unwrap_or("tool");
                    let preview: String = raw_content
                        .lines()
                        .next()
                        .unwrap_or("")
                        .chars()
                        .take(90)
                        .collect();
                    body.push_str(&format!(
                        "<div class=\"turn\"><div class=\"role tool\">tool · {}</div>\
                         <details><summary>{}</summary><pre>{}</pre></details></div>\n",
                        html_escape(tname),
                        html_escape(&preview),
                        html_escape(&raw_content),
                    ));
                } else if role == "assistant" {
                    let clean = strip_think_blocks(&raw_content);
                    body.push_str("<div class=\"turn\"><div class=\"role assistant\">nk</div>");
                    if !clean.is_empty() {
                        body.push_str(&format!("<pre>{}</pre>", html_escape(&clean)));
                    }
                    if let Some(tcs) = msg.get("tool_calls").and_then(|v| v.as_array())
                        && !tcs.is_empty()
                    {
                        let calls_txt = serde_json::to_string_pretty(tcs).unwrap_or_default();
                        body.push_str(&format!(
                            "<details><summary>{} tool call(s)</summary><pre>{}</pre></details>",
                            tcs.len(),
                            html_escape(&calls_txt),
                        ));
                    }
                    body.push_str("</div>\n");
                } else {
                    body.push_str(&format!(
                        "<div class=\"turn\"><div class=\"role user\">you</div><pre>{}</pre></div>\n",
                        html_escape(&raw_content),
                    ));
                }
            }
            body.push_str("</main></body></html>\n");
            fs::write(&dest, body).map_err(|e| e.to_string())?;
        }
        _ => {
            let mut md = format!(
                "# NulKast-LLM Session `{sid_label}`\n\n\
                 - **Model**: `{model}` (`{provider}`)\n\
                 - **Workspace**: `{}`\n\n---\n\n",
                workspace.display()
            );
            for msg in messages {
                let role = msg.get("role").and_then(|v| v.as_str()).unwrap_or("msg");
                if role == "system" {
                    continue;
                }
                let raw_content = match msg.get("content") {
                    Some(serde_json::Value::String(s)) => s.clone(),
                    Some(other) => other.to_string(),
                    None => String::new(),
                };
                match role {
                    "user" => {
                        md.push_str(&format!("### You\n\n{raw_content}\n\n"));
                    }
                    "assistant" => {
                        let clean = strip_think_blocks(&raw_content);
                        md.push_str("### NulKast\n\n");
                        if !clean.is_empty() {
                            md.push_str(&format!("{clean}\n\n"));
                        }
                        if let Some(tcs) = msg.get("tool_calls").and_then(|v| v.as_array()) {
                            for tc in tcs {
                                let n = tc
                                    .pointer("/function/name")
                                    .and_then(|v| v.as_str())
                                    .unwrap_or("tool");
                                let a = tc
                                    .pointer("/function/arguments")
                                    .and_then(|v| v.as_str())
                                    .unwrap_or("{}");
                                md.push_str(&format!("- Tool call `{n}`: `{a}`\n"));
                            }
                            md.push('\n');
                        }
                    }
                    "tool" => {
                        let tname = msg.get("name").and_then(|v| v.as_str()).unwrap_or("tool");
                        let clipped: String = if raw_content.chars().count() > 1200 {
                            let h: String = raw_content.chars().take(1200).collect();
                            format!("{h}\n...[truncated]")
                        } else {
                            raw_content
                        };
                        md.push_str(&format!(
                            "<details><summary>Tool output: <code>{tname}</code></summary>\n\n```text\n{clipped}\n```\n\n</details>\n\n"
                        ));
                    }
                    _ => {}
                }
            }
            fs::write(&dest, md).map_err(|e| e.to_string())?;
        }
    }

    Ok(dest)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loads_rules_expands_at_mentions_completes_and_maps_repo() {
        let dir = std::env::temp_dir().join(format!("nk_ws_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(dir.join("src")).unwrap();

        fs::write(dir.join("AGENTS.md"), "# Rules\nAlways run cargo test.\n").unwrap();
        fs::write(
            dir.join("src/lib.rs"),
            "pub struct Engine {\n    pub dim: usize,\n}\n\npub fn run_step(x: f32) -> f32 {\n    x * 2.0\n}\n",
        )
        .unwrap();

        let rules = load_project_rules(&dir);
        assert_eq!(rules.files, vec!["AGENTS.md"]);
        assert!(rules.combined_block.contains("Always run cargo test."));

        let map = build_repo_map(&dir, None, 4000).unwrap();
        assert!(map.contains("src/lib.rs"), "map missing src/lib.rs: {map}");
        assert!(
            map.contains("pub struct Engine"),
            "map missing struct: {map}"
        );
        assert!(map.contains("pub fn run_step"), "map missing fn: {map}");

        // @file:range mention expansion + email safety + sandbox escape rejection
        let (expanded, attached) = expand_at_mentions(
            &dir,
            "Contact dev@acme.com and optimize @src/lib.rs:5-7 (ignore @../../etc/passwd)",
        );
        assert_eq!(attached.len(), 1);
        assert!(attached[0].contains("@src/lib.rs (L5-L7/7)"));
        assert!(expanded.contains("pub fn run_step"));
        assert!(
            !expanded.contains("pub struct Engine"),
            "line range 5-7 should exclude line 1"
        );

        // Tab completion for /slash and @path
        let (_, _, slash_hits) = complete_token_at_cursor(&dir, "/co", 3).unwrap();
        assert!(
            slash_hits.contains(&"/compact".to_string())
                && slash_hits.contains(&"/context".to_string())
        );

        let (_, _, path_hits) = complete_token_at_cursor(&dir, "inspect @src/l", 14).unwrap();
        assert_eq!(path_hits, vec!["@src/lib.rs".to_string()]);

        // Session export to HTML & Markdown
        let msgs = vec![
            serde_json::json!({"role": "system", "content": "sys"}),
            serde_json::json!({"role": "user", "content": "Explain Engine"}),
            serde_json::json!({"role": "assistant", "content": "<think>secret</think>Engine holds dim."}),
        ];
        let html_path =
            export_session(&dir, Some("out.html"), "s1", "qwen4", "local", &msgs).unwrap();
        let html = fs::read_to_string(&html_path).unwrap();
        assert!(html.contains("Engine holds dim.") && !html.contains("secret"));

        let _ = fs::remove_dir_all(&dir);
    }
}
