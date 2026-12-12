//! Semantic ANSI color palette & streaming Markdown/thinking highlighter.
//! Respects `NO_COLOR` and `CLICOLOR=0`.

use std::sync::OnceLock;

pub const RESET: &str = "\x1b[0m";
pub const BOLD: &str = "\x1b[1m";
#[allow(dead_code)]
pub const DIM: &str = "\x1b[2m";
#[allow(dead_code)]
pub const ITALIC: &str = "\x1b[3m";
pub const WHITE: &str = "\x1b[97m";
pub const CYAN: &str = "\x1b[96m";
pub const BRIGHT_CYAN: &str = "\x1b[96m";
pub const BLUE: &str = "\x1b[38;5;117m";
pub const GREEN: &str = "\x1b[92m";
pub const SOFT_GREEN: &str = "\x1b[38;5;114m";
pub const YELLOW: &str = "\x1b[93m";
pub const MAGENTA: &str = "\x1b[95m";
pub const RED: &str = "\x1b[91m";
/// High-contrast light silver (legible on pure black backgrounds — never dark ANSI 90!).
pub const GRAY: &str = "\x1b[38;5;250m";
/// Soft steel gray for subtle borders & fence markers (still clearly visible on #000000).
pub const BORDER_GRAY: &str = "\x1b[38;5;245m";
/// Readable soft lavender italic for `<think>` reasoning blocks on black backgrounds.
pub const THINK_COLOR: &str = "\x1b[3;38;5;147m";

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
        paint(&format!("{BOLD}{c}"), name),
        paint(GRAY, summary)
    )
}

/// Format verbose tool output with a clean left gutter (`│`) and truncation badge.
pub fn tool_output_block(output: &str, max_chars: usize) -> String {
    let total = output.chars().count();
    let shown: String = output.chars().take(max_chars).collect();
    let mut out = String::with_capacity(shown.len() + 128);
    let gutter = paint(BORDER_GRAY, "  │ ");
    for line in shown.lines() {
        out.push_str(&gutter);
        out.push_str(&paint(GRAY, line));
        out.push('\n');
    }
    if total > max_chars {
        let omitted = total - max_chars;
        out.push_str(&gutter);
        out.push_str(&paint(
            BORDER_GRAY,
            &format!("… (+{omitted} chars omitted; use /history to inspect)"),
        ));
        out.push('\n');
    }
    out
}

pub fn ok_msg(msg: &str) -> String {
    format!("{} {}", paint(&format!("{BOLD}{GREEN}"), "✓"), paint(WHITE, msg))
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

pub fn perf_footer(
    gen_toks: usize,
    tok_s: f64,
    prompt_toks: usize,
    max_ctx: usize,
    ttft_ms: f64,
) -> String {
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
        SOFT_GREEN
    };
    let ttft_part = if ttft_ms >= 1000.0 {
        format!(" · ttft {:.2}s", ttft_ms / 1000.0)
    } else if ttft_ms > 0.0 {
        format!(" · ttft {:.0}ms", ttft_ms.round().max(1.0))
    } else {
        String::new()
    };
    let max_ctx_s = super::config::format_ctx_short(max_ctx);
    let stats = format!(
        "{gen_toks} tok · {tok_s:.1} tok/s{ttft_part} · ctx {prompt_toks}/{max_ctx_s} ({pct:.0}%)"
    );
    paint(ctx_col, &format!("  [{stats}]"))
}

/// Zero-latency token-by-token streaming Markdown + `<think>` ANSI colorizer.
/// Renders headings, `**bold**`, `` `inline code` ``, ` ```lang ` code fences, cyan list bullets,
/// and framed `<think>` blocks without buffering whole lines or repeating ANSI codes per token.
#[derive(Debug)]
pub struct StreamColorizer {
    in_code_fence: bool,
    in_fence_lang: bool,
    in_inline: bool,
    in_heading: bool,
    in_bold: bool,
    pending_star: bool,
    pending_bullet: Option<char>,
    in_think: bool,
    think_header_emitted: bool,
    prose_color_active: bool,
    think_bytes: usize,
    at_line_start: bool,
    fence_buf: String,
    tag_buf: String,
}

impl Default for StreamColorizer {
    fn default() -> Self {
        Self::new()
    }
}

impl StreamColorizer {
    pub fn new() -> Self {
        Self {
            in_code_fence: false,
            in_fence_lang: false,
            in_inline: false,
            in_heading: false,
            in_bold: false,
            pending_star: false,
            pending_bullet: None,
            in_think: false,
            think_header_emitted: false,
            prose_color_active: false,
            think_bytes: 0,
            at_line_start: true,
            fence_buf: String::new(),
            tag_buf: String::new(),
        }
    }

    pub fn is_in_think(&self) -> bool {
        self.in_think
    }

    pub fn think_est_tokens(&self) -> usize {
        (self.think_bytes / 4).max(usize::from(self.think_bytes > 0))
    }

    fn trailing_tag_prefix_len(text: &str, tags: &[&str]) -> usize {
        let max_len = text.len().min(tags.iter().map(|t| t.len()).max().unwrap_or(1) - 1);
        for k in (1..=max_len).rev() {
            if !text.is_char_boundary(text.len() - k) {
                continue;
            }
            let suf = &text[text.len() - k..];
            if tags.iter().any(|t| t.starts_with(suf)) {
                return k;
            }
        }
        0
    }

    fn inside_code_after(mut in_fence: bool, mut in_inline: bool, text: &str) -> bool {
        let mut chars = text.chars().peekable();
        while let Some(c) = chars.next() {
            if c == '`' {
                let mut n = 1usize;
                while chars.peek() == Some(&'`') {
                    chars.next();
                    n += 1;
                }
                if n >= 3 {
                    in_fence = !in_fence;
                    in_inline = false;
                } else if !in_fence {
                    in_inline = !in_inline;
                }
            } else if c == '\n' && !in_fence {
                in_inline = false;
            }
        }
        in_fence || in_inline
    }

    pub fn push(&mut self, chunk: &str, verbose: bool) -> String {
        const OPEN: &[&str] = &["<think>", "[THINK]"];
        const CLOSE: &[&str] = &["</think>", "[/THINK]"];
        self.tag_buf.push_str(chunk);
        let mut visible = String::new();
        let mut think_text = String::new();
        let mut out = String::new();
        let mut closed_think_now = false;

        while !self.tag_buf.is_empty() {
            if !self.in_think {
                // Strip stray closing tags if a template prefilled `<think>` without echoing it.
                if let Some((cidx, ctag)) = CLOSE
                    .iter()
                    .filter_map(|&t| self.tag_buf.find(t).map(|i| (i, t)))
                    .min_by_key(|(i, _)| *i)
                    && OPEN.iter().all(|&o| self.tag_buf.find(o).is_none_or(|oi| cidx < oi))
                {
                    let in_code = Self::inside_code_after(
                        self.in_code_fence,
                        self.in_inline,
                        &format!("{visible}{}", &self.tag_buf[..cidx]),
                    );
                    if in_code {
                        visible.push_str(&self.tag_buf[..cidx + ctag.len()]);
                        self.tag_buf.drain(..cidx + ctag.len());
                    } else {
                        visible.push_str(&self.tag_buf[..cidx]);
                        self.tag_buf.drain(..cidx + ctag.len());
                    }
                    continue;
                }
                if let Some((idx, tag)) = OPEN
                    .iter()
                    .filter_map(|&t| self.tag_buf.find(t).map(|i| (i, t)))
                    .min_by_key(|(i, _)| *i)
                {
                    let in_code = Self::inside_code_after(
                        self.in_code_fence,
                        self.in_inline,
                        &format!("{visible}{}", &self.tag_buf[..idx]),
                    );
                    if in_code {
                        visible.push_str(&self.tag_buf[..idx + tag.len()]);
                        self.tag_buf.drain(..idx + tag.len());
                    } else {
                        visible.push_str(&self.tag_buf[..idx]);
                        self.tag_buf.drain(..idx + tag.len());
                        self.in_think = true;
                    }
                    continue;
                }
                let hold = Self::trailing_tag_prefix_len(&self.tag_buf, OPEN)
                    .max(Self::trailing_tag_prefix_len(&self.tag_buf, CLOSE));
                let safe = self.tag_buf.len() - hold;
                if safe > 0 {
                    visible.push_str(&self.tag_buf[..safe]);
                    self.tag_buf.drain(..safe);
                }
                break;
            } else {
                if let Some((idx, tag)) = CLOSE
                    .iter()
                    .filter_map(|&t| self.tag_buf.find(t).map(|i| (i, t)))
                    .min_by_key(|(i, _)| *i)
                {
                    if verbose {
                        think_text.push_str(&self.tag_buf[..idx]);
                    }
                    self.tag_buf.drain(..idx + tag.len());
                    self.in_think = false;
                    closed_think_now = true;
                    continue;
                }
                let hold = Self::trailing_tag_prefix_len(&self.tag_buf, CLOSE);
                let safe = self.tag_buf.len() - hold;
                if safe > 0 {
                    self.think_bytes += safe;
                    if verbose {
                        think_text.push_str(&self.tag_buf[..safe]);
                    }
                    self.tag_buf.drain(..safe);
                }
                break;
            }
        }

        if !think_text.is_empty() {
            if !self.think_header_emitted {
                self.think_header_emitted = true;
                out.push_str(&paint(BORDER_GRAY, "\n  ╭─ thinking\n"));
            }
            out.push_str(&paint(THINK_COLOR, &think_text));
            self.prose_color_active = false;
        }
        if closed_think_now && self.think_header_emitted {
            self.think_header_emitted = false;
            out.push_str(&paint(BORDER_GRAY, "\n  ╰─\n"));
            self.prose_color_active = false;
            self.at_line_start = true;
        }
        if !visible.is_empty() {
            out.push_str(&self.colorize_chars(&visible));
        }
        out
    }

    pub fn flush(&mut self, verbose: bool) -> String {
        let mut out = String::new();
        let rem = std::mem::take(&mut self.tag_buf);
        if !rem.is_empty() {
            if self.in_think {
                if verbose {
                    out.push_str(&paint(THINK_COLOR, &rem));
                }
            } else {
                out.push_str(&self.colorize_chars(&rem));
            }
        }
        if self.think_header_emitted {
            self.think_header_emitted = false;
            out.push_str(&paint(BORDER_GRAY, "\n  ╰─\n"));
        }
        if let Some(b) = self.pending_bullet.take() {
            out.push(b);
        }
        if self.pending_star {
            self.pending_star = false;
            out.push('*');
        }
        if !self.fence_buf.is_empty() {
            out.push_str(&std::mem::take(&mut self.fence_buf));
        }
        let had_active_style = self.in_code_fence
            || self.in_fence_lang
            || self.in_inline
            || self.in_heading
            || self.in_bold
            || self.prose_color_active;
        if color_enabled() && (had_active_style || !out.is_empty()) {
            out.push_str(RESET);
        }
        self.in_code_fence = false;
        self.in_fence_lang = false;
        self.in_inline = false;
        self.in_heading = false;
        self.in_bold = false;
        self.prose_color_active = false;
        self.at_line_start = true;
        out
    }

    fn colorize_chars(&mut self, text: &str) -> String {
        if !color_enabled() {
            return text.to_string();
        }
        let mut out = String::with_capacity(text.len() + 24);
        // Emit crisp bright-white prose ONCE when entering prose (never repeat `\x1b[97m` on every 2-byte token!).
        if !self.prose_color_active
            && !self.in_code_fence
            && !self.in_inline
            && !self.in_heading
            && !self.in_bold
        {
            out.push_str(WHITE);
            self.prose_color_active = true;
        }
        for ch in text.chars() {
            // Handle 1-char line-start bullet lookahead (`- ` or `* `)
            if let Some(bch) = self.pending_bullet.take() {
                if ch == ' ' {
                    out.push_str(CYAN);
                    out.push_str("• ");
                    out.push_str(WHITE);
                    self.prose_color_active = true;
                    self.at_line_start = false;
                    continue;
                } else if bch == '*' && ch == '*' {
                    // Line started with `**bold**`!
                    self.in_bold = !self.in_bold;
                    self.at_line_start = false;
                    if self.in_bold {
                        out.push_str(BOLD);
                        out.push_str(WHITE);
                        self.prose_color_active = false;
                    } else {
                        out.push_str(RESET);
                        out.push_str(WHITE);
                        self.prose_color_active = true;
                    }
                    continue;
                } else {
                    out.push(bch);
                    self.at_line_start = false;
                    // Fall through to process `ch` normally.
                }
            }

            // Handle 1-char `*` lookahead for `**bold**`
            if self.pending_star {
                self.pending_star = false;
                if ch == '*' {
                    self.in_bold = !self.in_bold;
                    if self.in_bold {
                        out.push_str(BOLD);
                        out.push_str(WHITE);
                        self.prose_color_active = false;
                    } else {
                        out.push_str(RESET);
                        if self.in_heading {
                            out.push_str(BOLD);
                            out.push_str(BLUE);
                        } else {
                            out.push_str(WHITE);
                            self.prose_color_active = true;
                        }
                    }
                    continue;
                } else {
                    out.push('*');
                    // Fall through to process `ch` normally.
                }
            }

            if self.at_line_start && ch == '`' {
                self.fence_buf.push('`');
                if self.fence_buf == "```" {
                    self.fence_buf.clear();
                    self.in_code_fence = !self.in_code_fence;
                    self.at_line_start = false;
                    if self.in_code_fence {
                        self.in_fence_lang = true;
                        out.push_str(BORDER_GRAY);
                        out.push_str("```");
                        out.push_str(YELLOW);
                        self.prose_color_active = false;
                    } else {
                        self.in_fence_lang = false;
                        out.push_str(RESET);
                        out.push_str(BORDER_GRAY);
                        out.push_str("```");
                        out.push_str(RESET);
                        out.push_str(WHITE);
                        self.prose_color_active = true;
                    }
                }
                continue;
            }
            if !self.fence_buf.is_empty() {
                let fb = std::mem::take(&mut self.fence_buf);
                self.at_line_start = false;
                for bch in fb.chars() {
                    if !self.in_code_fence {
                        self.in_inline = !self.in_inline;
                        if self.in_inline {
                            out.push_str(BRIGHT_CYAN);
                            out.push(bch);
                            self.prose_color_active = false;
                        } else {
                            out.push(bch);
                            out.push_str(RESET);
                            out.push_str(WHITE);
                            self.prose_color_active = true;
                        }
                    } else {
                        out.push(bch);
                    }
                }
            }
            if ch == '\n' {
                if self.in_fence_lang {
                    self.in_fence_lang = false;
                    out.push('\n');
                    out.push_str(BRIGHT_CYAN);
                } else if self.in_heading || self.in_inline || self.in_bold {
                    out.push_str(RESET);
                    self.in_heading = false;
                    self.in_inline = false;
                    self.in_bold = false;
                    out.push('\n');
                    if self.in_code_fence {
                        out.push_str(BRIGHT_CYAN);
                        self.prose_color_active = false;
                    } else {
                        out.push_str(WHITE);
                        self.prose_color_active = true;
                    }
                } else {
                    out.push('\n');
                }
                self.at_line_start = true;
                continue;
            }
            if self.at_line_start && !self.in_code_fence && ch == '#' {
                self.in_heading = true;
                self.prose_color_active = false;
                self.at_line_start = false;
                out.push_str(RESET);
                out.push_str(BOLD);
                out.push_str(BLUE);
                out.push('#');
                continue;
            }
            if self.at_line_start && !self.in_code_fence && !self.in_inline && matches!(ch, '-' | '*') {
                self.pending_bullet = Some(ch);
                continue;
            }
            self.at_line_start = false;
            if !self.in_code_fence && !self.in_inline && ch == '*' {
                self.pending_star = true;
                continue;
            }
            if !self.in_code_fence && ch == '`' {
                self.in_inline = !self.in_inline;
                if self.in_inline {
                    out.push_str(BRIGHT_CYAN);
                    out.push('`');
                    self.prose_color_active = false;
                } else {
                    out.push('`');
                    out.push_str(RESET);
                    if self.in_bold {
                        out.push_str(BOLD);
                        out.push_str(WHITE);
                    } else {
                        out.push_str(WHITE);
                        self.prose_color_active = true;
                    }
                }
                continue;
            }
            out.push(ch);
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stream_colorizer_handles_fences_and_think_blocks() {
        let mut c = StreamColorizer::new();
        // Zero-latency: normal sentence flushes immediately without waiting for '\n'
        let imm = c.push("Let me check that now.", false);
        assert!(imm.contains("Let me check that now."), "must flush immediately without newline: {imm:?}");
        // Split <think> tag across chunks is suppressed in compact mode
        let p1 = c.push("<thi", false);
        assert!(p1.is_empty());
        let p2 = c.push("nk>secret thought</think>Done.", false);
        assert!(!p2.contains("secret thought"));
        assert!(p2.contains("Done."));
        let shown = c.push("\n# Title\n```rust\nlet x = 1;\n```\n", true);
        assert!(shown.contains("Title"));
        assert!(shown.contains("let x = 1;"));
        // High-contrast dark-background invariant: never emit unreadable ANSI 90 (dark gray) or DIM in responses
        assert!(!shown.contains("\x1b[90m"), "dark gray ANSI 90 should not be used");
        assert!(!shown.contains("\x1b[2m"), "DIM should not leak into responses/code");
        let thought = c.push("<think>reasoning</think>Answer", true);
        assert!(!thought.contains("\x1b[90m") && !thought.contains("\x1b[2m"));
        assert!(thought.contains(THINK_COLOR) && thought.contains(WHITE));
        assert!(thought.contains("╭─ thinking") && thought.contains("╰─"), "verbose think frame should open and close immediately: {thought:?}");

        // Verify WHITE is emitted ONCE across consecutive prose tokens (no redundant ANSI flood!)
        let mut c2 = StreamColorizer::new();
        let first = c2.push("Hello", false);
        let second = c2.push(" world", false);
        let third = c2.push(" again", false);
        assert!(first.contains(WHITE));
        assert!(!second.contains(WHITE), "redundant WHITE emitted on token 2: {second:?}");
        assert!(!third.contains(WHITE), "redundant WHITE emitted on token 3: {third:?}");

        // Verify **bold**, cyan bullets, and code fence language highlighting
        let mut c3 = StreamColorizer::new();
        let md = c3.push("**Key:**\n- item one\n```rust\nfn f() {}\n```\n", false);
        assert!(md.contains(BOLD) && !md.contains("**"), "bold delimiters should render cleanly: {md:?}");
        assert!(md.contains("• "), "bullet marker should render as cyan dot: {md:?}");
        assert!(md.contains(YELLOW) && md.contains("rust"), "fence language should be highlighted: {md:?}");

        // Hidden-only `<think>` in compact mode MUST flush empty (never a stray RESET that fakes visible text!)
        let mut c4 = StreamColorizer::new();
        assert!(c4.push("<think>hidden thoughts only", false).is_empty());
        assert!(c4.flush(false).is_empty(), "hidden-only think must flush empty");

        // Literal `<think>` quoted inside inline code or a code fence must NOT swallow subsequent prose!
        let mut c5 = StreamColorizer::new();
        let quoted = c5.push("```rust\nlet tag = \"<think>\";\n```\nAfter fence.", false);
        assert!(quoted.contains("After fence."), "code-fenced <think> swallowed prose: {quoted:?}");
    }

    #[test]
    fn perf_footer_formats_1m_ctx_and_ttft() {
        let f_sec = perf_footer(120, 205.4, 583, 1_048_576, 1240.0);
        assert!(f_sec.contains("120 tok"), "missing token count: {f_sec}");
        assert!(f_sec.contains("205.4 tok/s"), "missing tok/s: {f_sec}");
        assert!(f_sec.contains("ctx 583/1M"), "expected compact 1M ctx: {f_sec}");
        assert!(f_sec.contains("ttft 1.24s"), "expected ttft in seconds: {f_sec}");

        let f_ms = perf_footer(42, 88.2, 310, 131_072, 245.0);
        assert!(f_ms.contains("ctx 310/128k"), "expected 128k ctx: {f_ms}");
        assert!(f_ms.contains("ttft 245ms"), "expected ttft in ms: {f_ms}");

        let f_no_ttft = perf_footer(10, 50.0, 100, 16_384, 0.0);
        assert!(f_no_ttft.contains("ctx 100/16k"), "expected 16k ctx: {f_no_ttft}");
        assert!(!f_no_ttft.contains("ttft"), "0ms ttft should be omitted: {f_no_ttft}");
    }
}
