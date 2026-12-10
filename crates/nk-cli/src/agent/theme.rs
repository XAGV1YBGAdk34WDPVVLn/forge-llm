//! Semantic ANSI color palette & streaming Markdown/thinking highlighter.
//! Respects `NO_COLOR` and `CLICOLOR=0`.

use std::sync::OnceLock;

pub const RESET: &str = "\x1b[0m";
pub const BOLD: &str = "\x1b[1m";
pub const DIM: &str = "\x1b[2m";
pub const ITALIC: &str = "\x1b[3m";
pub const CYAN: &str = "\x1b[36m";
pub const BRIGHT_CYAN: &str = "\x1b[96m";
pub const BLUE: &str = "\x1b[94m";
pub const GREEN: &str = "\x1b[92m";
pub const YELLOW: &str = "\x1b[93m";
pub const MAGENTA: &str = "\x1b[95m";
pub const RED: &str = "\x1b[91m";
pub const GRAY: &str = "\x1b[90m";

pub fn color_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        if std::env::var_os("NO_COLOR").is_some() {
            return false;
        }
        if std::env::var("CLICOLOR").ok().as_deref() == Some("0") {
            return false;
        }
        true
    })
}

pub fn paint(code: &str, text: &str) -> String {
    if !color_enabled() || code.is_empty() {
        return text.to_string();
    }
    format!("{code}{text}{RESET}")
}

pub fn tool_color(name: &str) -> &'static str {
    match name {
        "read_file" | "list_dir" | "grep_search" => CYAN,
        "edit_file" | "write_file" => YELLOW,
        "run_command" => MAGENTA,
        n if n.starts_with("mcp_") => BLUE,
        _ => GRAY,
    }
}

pub fn tool_header(name: &str, detail: &str) -> String {
    let c = tool_color(name);
    if detail.is_empty() {
        format!("{} {}", paint(c, "●"), paint(&format!("{BOLD}{c}"), name))
    } else {
        format!(
            "{} {} {}",
            paint(c, "●"),
            paint(&format!("{BOLD}{c}"), name),
            paint(GRAY, detail)
        )
    }
}

pub fn tool_compact(name: &str, summary: &str) -> String {
    let c = tool_color(name);
    format!(
        "  {} {} {}",
        paint(c, "▸"),
        paint(c, name),
        paint(GRAY, summary)
    )
}

pub fn ok_msg(msg: &str) -> String {
    format!("{} {}", paint(GREEN, "✓"), msg)
}

pub fn warn_msg(msg: &str) -> String {
    format!("{} {}", paint(YELLOW, "⚠"), paint(YELLOW, msg))
}

pub fn err_msg(msg: &str) -> String {
    format!("{} {}", paint(RED, "✗"), paint(RED, msg))
}

pub fn colorize_diff(diff: &str) -> String {
    if !color_enabled() {
        return diff.to_string();
    }
    let mut out = String::with_capacity(diff.len() + 64);
    for line in diff.lines() {
        if line.starts_with("+++") || line.starts_with("---") || line.starts_with("diff ") {
            out.push_str(&paint(&format!("{BOLD}{BLUE}"), line));
        } else if line.starts_with("@@") {
            out.push_str(&paint(CYAN, line));
        } else if line.starts_with('+') {
            out.push_str(&paint(GREEN, line));
        } else if line.starts_with('-') {
            out.push_str(&paint(RED, line));
        } else {
            out.push_str(line);
        }
        out.push('\n');
    }
    out
}

pub fn perf_footer(gen_toks: usize, tok_s: f64, prompt_toks: usize, max_ctx: usize) -> String {
    let pct = if max_ctx > 0 {
        (prompt_toks as f64 / max_ctx as f64) * 100.0
    } else {
        0.0
    };
    let ctx_col = if pct >= 80.0 {
        RED
    } else if pct >= 60.0 {
        YELLOW
    } else {
        GREEN
    };
    let stats = format!(
        "{gen_toks} tok · {tok_s:.1} tok/s · ctx {prompt_toks}/{max_ctx} ({pct:.0}%)"
    );
    paint(&format!("{DIM}{ctx_col}"), &format!("  [{stats}]"))
}

/// Stateful streaming Markdown + `<think>` ANSI colorizer.
#[derive(Debug, Default)]
pub struct StreamColorizer {
    in_code_fence: bool,
    in_think: bool,
    line_buf: String,
}

impl StreamColorizer {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn push(&mut self, chunk: &str, verbose: bool) -> String {
        let mut out = String::new();
        for ch in chunk.chars() {
            self.line_buf.push(ch);
            if ch == '\n' {
                let line = std::mem::take(&mut self.line_buf);
                out.push_str(&self.render_line(&line, verbose));
            }
        }
        out
    }

    pub fn flush(&mut self, verbose: bool) -> String {
        if self.line_buf.is_empty() {
            return String::new();
        }
        let line = std::mem::take(&mut self.line_buf);
        self.render_line(&line, verbose)
    }

    fn render_line(&mut self, line: &str, verbose: bool) -> String {
        let trimmed = line.trim();
        if trimmed == "<think>" {
            self.in_think = true;
            return if verbose {
                paint(&format!("{DIM}{MAGENTA}"), "  💭 thinking...\n")
            } else {
                String::new()
            };
        }
        if trimmed == "</think>" {
            self.in_think = false;
            return String::new();
        }
        if self.in_think {
            return if verbose {
                paint(&format!("{DIM}{ITALIC}{GRAY}"), line)
            } else {
                String::new()
            };
        }
        if trimmed.starts_with("```") {
            self.in_code_fence = !self.in_code_fence;
            return paint(&format!("{DIM}{CYAN}"), line);
        }
        if self.in_code_fence {
            return paint(BRIGHT_CYAN, line);
        }
        if trimmed.starts_with('#') {
            return paint(&format!("{BOLD}{BLUE}"), line);
        }
        highlight_inline(line)
    }
}

fn highlight_inline(line: &str) -> String {
    if !color_enabled() || (!line.contains('`') && !line.contains("**")) {
        return line.to_string();
    }
    let mut out = String::with_capacity(line.len() + 16);
    let bytes = line.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'`'
            && let Some(end) = line[i + 1..].find('`')
        {
            out.push_str(&paint(BRIGHT_CYAN, &line[i..=i + 1 + end]));
            i += end + 2;
            continue;
        }
        if line[i..].starts_with("**")
            && let Some(end) = line[i + 2..].find("**")
        {
            out.push_str(&paint(BOLD, &line[i + 2..i + 2 + end]));
            i += end + 4;
            continue;
        }
        let ch = line[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stream_colorizer_handles_fences_and_think_blocks() {
        let mut c = StreamColorizer::new();
        let hidden = c.push("<think>\nsecret thought\n</think>\n", false);
        assert!(!hidden.contains("secret thought"));
        let shown = c.push("# Title\n```rust\nlet x = 1;\n```\n", true);
        assert!(shown.contains("Title"));
        assert!(shown.contains("let x = 1;"));
    }
}
