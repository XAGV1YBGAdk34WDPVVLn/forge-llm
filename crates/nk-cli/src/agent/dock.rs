//! Pure-Rust pinned DECSTBM bottom dock (top border + auto-expanding input box + bottom border + status bar).
//!
//! Layout on a terminal of height `H` with `N` input rows (`1 <= N <= max_input_rows`, default `1`):
//! - Rows `1 .. H-(N+3)`     : Scrolling transcript (banner, `✓ Loaded ...`, streaming tokens, tools, diffs)
//! - Row  `H-(N+2)`          : Top border divider (shows `queued (N)` or `steering (N)` badges)
//! - Rows `H-(N+1) .. H-2`   : Dedicated always-visible input box (expands upward while typing; live typeahead while busy!)
//! - Row  `H-1`              : Bottom border divider (clean 1-line padding above status bar)
//! - Row  `H`                : Pinned inverse-video live status/task bar (spinner, elapsed timer, active task, model/ctx)

use std::collections::VecDeque;
use std::io::{self, BufRead, Write};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use super::theme::{self, BOLD, BORDER_GRAY, CYAN, GRAY, GREEN, MAGENTA, RESET, WHITE, YELLOW};
use super::tools::ActiveCommandHandle;
use super::typeahead::TypeaheadQueue;

const SPINNER_FRAMES: [char; 10] = ['⠋', '⠙', '⠹', '⠸', '⠼', '⠴', '⠦', '⠧', '⠇', '⠏'];

#[cfg(unix)]
mod tty_ffi {
    use std::mem::MaybeUninit;

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct Termios {
        pub c_iflag: u32,
        pub c_oflag: u32,
        pub c_cflag: u32,
        pub c_lflag: u32,
        pub c_line: u8,
        pub c_cc: [u8; 32],
        pub c_ispeed: u32,
        pub c_ospeed: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct Winsize {
        pub ws_row: u16,
        pub ws_col: u16,
        pub ws_xpixel: u16,
        pub ws_ypixel: u16,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct PollFd {
        pub fd: i32,
        pub events: i16,
        pub revents: i16,
    }

    const POLLIN: i16 = 0x0001;
    const POLLERR: i16 = 0x0008;
    const POLLHUP: i16 = 0x0010;
    const POLLNVAL: i16 = 0x0020;

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum ReadByte {
        Byte(u8),
        Timeout,
        Eof,
    }
    const TCSANOW: i32 = 0;
    const TIOCGWINSZ: u64 = 0x5413;
    const ICANON: u32 = 0x0002;
    const ECHO: u32 = 0x0008;
    const ISIG: u32 = 0x0001;
    const ICRNL: u32 = 0x0100;
    const IXON: u32 = 0x0400;
    const VMIN: usize = 6;
    const VTIME: usize = 5;

    unsafe extern "C" {
        fn isatty(fd: i32) -> i32;
        fn tcgetattr(fd: i32, termios: *mut Termios) -> i32;
        fn tcsetattr(fd: i32, optional_actions: i32, termios: *const Termios) -> i32;
        fn ioctl(fd: i32, request: u64, ...) -> i32;
        fn read(fd: i32, buf: *mut std::ffi::c_void, count: usize) -> isize;
        fn poll(fds: *mut PollFd, nfds: u64, timeout: i32) -> i32;
    }

    pub fn is_tty() -> bool {
        // SAFETY: `isatty` is a standard POSIX syscall taking an integer fd (0 = stdin, 1 = stdout).
        unsafe { isatty(0) == 1 && isatty(1) == 1 }
    }

    pub fn terminal_size() -> (usize, usize) {
        let mut ws = MaybeUninit::<Winsize>::zeroed();
        // SAFETY: `ioctl(1, TIOCGWINSZ, &mut ws)` writes a valid `Winsize` struct on Linux/x86_64.
        let rc = unsafe { ioctl(1, TIOCGWINSZ, ws.as_mut_ptr()) };
        if rc == 0 {
            // SAFETY: `ioctl` returned 0, so `ws` is initialized.
            let w = unsafe { ws.assume_init() };
            if w.ws_col > 10 && w.ws_row > 5 {
                return (w.ws_col as usize, w.ws_row as usize);
            }
        }
        (100, 30)
    }

    pub struct RawModeGuard {
        orig: Termios,
    }

    impl RawModeGuard {
        pub fn enter(raw_crnl: bool) -> Option<Self> {
            let mut orig = MaybeUninit::<Termios>::zeroed();
            // SAFETY: `tcgetattr` populates `orig` for stdin fd 0.
            if unsafe { tcgetattr(0, orig.as_mut_ptr()) } != 0 {
                return None;
            }
            // SAFETY: `tcgetattr` succeeded, so `orig` is initialized.
            let orig = unsafe { orig.assume_init() };
            let mut raw = orig;
            raw.c_lflag &= !(ICANON | ECHO | ISIG);
            raw.c_iflag &= !IXON;
            if raw_crnl {
                raw.c_iflag &= !ICRNL;
            }
            raw.c_cc[VMIN] = 0;
            raw.c_cc[VTIME] = 0; // Non-blocking read; waiting is driven by `poll(2)` for <15ms wakeups!
            // SAFETY: `tcsetattr` applies the valid modified `Termios` struct to stdin fd 0.
            if unsafe { tcsetattr(0, TCSANOW, &raw) } != 0 {
                return None;
            }
            Some(Self { orig })
        }
    }

    impl Drop for RawModeGuard {
        fn drop(&mut self) {
            // SAFETY: Restores the original `Termios` saved in `enter()` on stdin fd 0.
            unsafe {
                tcsetattr(0, TCSANOW, &self.orig);
            }
        }
    }

    pub fn poll_stdin_ms(timeout_ms: i32) -> bool {
        let mut pfd = PollFd {
            fd: 0,
            events: POLLIN,
            revents: 0,
        };
        // SAFETY: `pfd` is a valid 1-element `PollFd` struct on the stack for stdin fd 0.
        let rc = unsafe { poll(&mut pfd as *mut PollFd, 1, timeout_ms) };
        rc > 0 && (pfd.revents & POLLIN) != 0
    }

    pub fn read_byte_poll(timeout_ms: i32) -> ReadByte {
        let mut pfd = PollFd {
            fd: 0,
            events: POLLIN,
            revents: 0,
        };
        // SAFETY: `pfd` is a valid 1-element `PollFd` struct on the stack for stdin fd 0.
        let rc = unsafe { poll(&mut pfd as *mut PollFd, 1, timeout_ms) };
        if rc == 0 {
            return ReadByte::Timeout;
        }
        if rc < 0 {
            let err = std::io::Error::last_os_error();
            if err.kind() == std::io::ErrorKind::Interrupted {
                return ReadByte::Timeout;
            }
            return ReadByte::Eof;
        }
        if (pfd.revents & POLLIN) != 0 {
            let mut b = 0u8;
            // SAFETY: `read(0, &mut b, 1)` reads at most 1 byte into a valid 1-byte stack buffer.
            let n = unsafe { read(0, (&mut b as *mut u8).cast::<std::ffi::c_void>(), 1) };
            return if n == 1 {
                ReadByte::Byte(b)
            } else {
                // `POLLIN` signaled but `read` returned 0 (EOF) or <0 (EIO on detached PTY):
                // exit cleanly instead of busy-spinning at 100% CPU!
                ReadByte::Eof
            };
        }
        if (pfd.revents & (POLLHUP | POLLERR | POLLNVAL)) != 0 {
            return ReadByte::Eof;
        }
        ReadByte::Timeout
    }

    /// Decode a full UTF-8 scalar starting from `first` (handles 1–4 byte sequences cleanly).
    pub fn finish_utf8_char(first: u8) -> Option<char> {
        if first < 0x80 {
            return Some(first as char);
        }
        let need = if (first & 0xE0) == 0xC0 {
            1
        } else if (first & 0xF0) == 0xE0 {
            2
        } else if (first & 0xF8) == 0xF0 {
            3
        } else {
            return None;
        };
        let mut bytes = [0u8; 4];
        bytes[0] = first;
        for slot in bytes.iter_mut().take(need + 1).skip(1) {
            let ReadByte::Byte(b) = read_byte_poll(15) else {
                return None;
            };
            *slot = b;
        }
        std::str::from_utf8(&bytes[..=need]).ok()?.chars().next()
    }

    /// Read the remainder of an ANSI escape sequence after `\x1b` (12ms timeout for crisp bare-Esc detection).
    pub fn read_escape_seq() -> Vec<u8> {
        let mut seq = Vec::with_capacity(16);
        while seq.len() < 16 {
            let ReadByte::Byte(b) = read_byte_poll(12) else {
                break;
            };
            seq.push(b);
            if seq.len() == 1 && b != b'[' && b != b'O' {
                break;
            }
            if seq.len() >= 2 && (0x40..=0x7E).contains(&b) {
                break;
            }
        }
        seq
    }
}

fn fit_plain(text: &str, max_cols: usize) -> String {
    if max_cols <= 1 {
        return String::new();
    }
    let count = text.chars().count();
    if count <= max_cols {
        return text.to_string();
    }
    let mut s: String = text.chars().take(max_cols.saturating_sub(1)).collect();
    s.push('…');
    s
}

/// Soft-wrap `text` into visual lines of at most `width` chars (preserving explicit `\n`).
#[allow(dead_code)]
pub fn soft_wrap(text: &str, width: usize) -> Vec<String> {
    let w = width.max(4);
    let mut lines = Vec::new();
    for para in text.split('\n') {
        if para.is_empty() {
            lines.push(String::new());
            continue;
        }
        let mut cur = String::new();
        let mut count = 0usize;
        for ch in para.chars() {
            if count >= w {
                lines.push(std::mem::take(&mut cur));
                count = 0;
            }
            cur.push(ch);
            count += 1;
        }
        lines.push(cur);
    }
    if lines.is_empty() {
        lines.push(String::new());
    }
    lines
}

/// Soft-wrap a multi-line input buffer (char-indexed) and map `cursor` (char index) to `(visual_row, visual_col)`.
/// Leaves a 1-column right-edge safety margin so terminals never hardware-wrap onto the bottom border.
pub fn wrap_input_buffer(
    buf: &str,
    cursor_chars: usize,
    width: usize,
    first_prefix_len: usize,
    cont_prefix_len: usize,
) -> (Vec<(String, bool)>, usize, usize) {
    let total_chars = buf.chars().count();
    let cursor = cursor_chars.min(total_chars);
    let avail_first = width.saturating_sub(first_prefix_len + 1).max(4);
    let avail_cont = width.saturating_sub(cont_prefix_len + 1).max(4);

    let mut vlines: Vec<(String, bool)> = Vec::new();
    let mut cur_row = 0usize;
    let mut cur_col = first_prefix_len;
    let mut found = false;

    let mut offset = 0usize;
    for ltext in buf.split('\n') {
        if ltext.is_empty() {
            let line_start = offset;
            let is_first = vlines.is_empty();
            let plen = if is_first {
                first_prefix_len
            } else {
                cont_prefix_len
            };
            if !found && cursor == line_start {
                cur_row = vlines.len();
                cur_col = plen;
                found = true;
            }
            vlines.push((String::new(), is_first));
            offset = line_start + 1;
            continue;
        }
        // Zero-alloc ASCII fast path (99.9% of prompts) — avoids per-line `Vec<char>` allocation!
        if ltext.is_ascii() {
            let line_start = offset;
            let line_len = ltext.len();
            let mut pos = 0usize;
            while pos < line_len {
                let is_first = vlines.is_empty();
                let plen = if is_first {
                    first_prefix_len
                } else {
                    cont_prefix_len
                };
                let avail = if is_first { avail_first } else { avail_cont };
                let end = (pos + avail).min(line_len);
                let c_start = line_start + pos;
                let c_end = line_start + end;
                let is_last_chunk = end >= line_len;
                if !found
                    && ((c_start <= cursor && cursor < c_end) || (is_last_chunk && cursor == c_end))
                {
                    cur_row = vlines.len();
                    cur_col = plen + (cursor - c_start);
                    found = true;
                }
                vlines.push((ltext[pos..end].to_string(), is_first));
                pos = end;
            }
            offset = line_start + line_len + 1;
            continue;
        }
        let chars: Vec<char> = ltext.chars().collect();
        let line_start = offset;
        let line_end = line_start + chars.len();
        let mut pos = 0usize;
        while pos < chars.len() {
            let is_first = vlines.is_empty();
            let plen = if is_first {
                first_prefix_len
            } else {
                cont_prefix_len
            };
            let avail = if is_first { avail_first } else { avail_cont };
            let end = (pos + avail).min(chars.len());
            let chunk: String = chars[pos..end].iter().collect();
            let c_start = line_start + pos;
            let c_end = line_start + end;
            let is_last_chunk = end >= chars.len();
            if !found
                && ((c_start <= cursor && cursor < c_end) || (is_last_chunk && cursor == c_end))
            {
                cur_row = vlines.len();
                cur_col = plen + (cursor - c_start);
                found = true;
            }
            vlines.push((chunk, is_first));
            pos = end;
        }
        offset = line_end + 1; // skip '\n'
    }
    if vlines.is_empty() {
        vlines.push((String::new(), true));
    }
    (vlines, cur_row, cur_col)
}

fn char_to_byte_idx(s: &str, char_idx: usize) -> usize {
    s.char_indices()
        .nth(char_idx)
        .map(|(b, _)| b)
        .unwrap_or(s.len())
}

fn is_word_boundary_char(c: char) -> bool {
    c.is_whitespace()
        || matches!(
            c,
            '/' | '\\' | ':' | '.' | '-' | ',' | ';' | '(' | ')' | '[' | ']'
        )
}

/// Delete one word (or path segment) backward from `cursor` (`Ctrl-W` / `Alt-Backspace`).
pub fn delete_prev_word(buf: &mut String, cursor: &mut usize) -> bool {
    if *cursor == 0 || buf.is_empty() {
        return false;
    }
    let chars: Vec<char> = buf.chars().collect();
    let cur = (*cursor).min(chars.len());
    let mut i = cur;
    while i > 0 && chars[i - 1].is_whitespace() {
        i -= 1;
    }
    if i > 0 && is_word_boundary_char(chars[i - 1]) {
        i -= 1;
    } else {
        while i > 0 && !is_word_boundary_char(chars[i - 1]) {
            i -= 1;
        }
    }
    if i == cur {
        return false;
    }
    let start_b = char_to_byte_idx(buf, i);
    let end_b = char_to_byte_idx(buf, cur);
    buf.replace_range(start_b..end_b, "");
    *cursor = i;
    true
}

/// Kill from `cursor` to end of current line (or join next line if already at `\n`) (`Ctrl-K`).
pub fn kill_to_eol(buf: &mut String, cursor: usize) -> bool {
    let chars: Vec<char> = buf.chars().collect();
    let cur = cursor.min(chars.len());
    if cur >= chars.len() {
        return false;
    }
    let end = if chars[cur] == '\n' {
        cur + 1
    } else {
        chars[cur..]
            .iter()
            .position(|&c| c == '\n')
            .map(|rel| cur + rel)
            .unwrap_or(chars.len())
    };
    let start_b = char_to_byte_idx(buf, cur);
    let end_b = char_to_byte_idx(buf, end);
    buf.replace_range(start_b..end_b, "");
    true
}

pub fn word_left(buf: &str, cursor: usize) -> usize {
    let chars: Vec<char> = buf.chars().collect();
    let mut i = cursor.min(chars.len());
    while i > 0 && chars[i - 1].is_whitespace() {
        i -= 1;
    }
    if i > 0 && is_word_boundary_char(chars[i - 1]) {
        i -= 1;
    } else {
        while i > 0 && !is_word_boundary_char(chars[i - 1]) {
            i -= 1;
        }
    }
    i
}

pub fn word_right(buf: &str, cursor: usize) -> usize {
    let chars: Vec<char> = buf.chars().collect();
    let len = chars.len();
    let mut i = cursor.min(len);
    while i < len && chars[i].is_whitespace() {
        i += 1;
    }
    if i < len && is_word_boundary_char(chars[i]) {
        i += 1;
    } else {
        while i < len && !is_word_boundary_char(chars[i]) {
            i += 1;
        }
    }
    i
}

fn osc94_enabled() -> bool {
    static OSC: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *OSC.get_or_init(|| {
        if std::env::var("NULKAST_NO_STATUSBAR").ok().as_deref() == Some("1") {
            return false;
        }
        if let Ok(v) = std::env::var("NULKAST_OSC94").or_else(|_| std::env::var("AGY_CLI_OSC94")) {
            let low = v.trim().to_ascii_lowercase();
            if matches!(low.as_str(), "1" | "on" | "true" | "yes") {
                return true;
            }
            if matches!(low.as_str(), "0" | "off" | "false" | "no") {
                return false;
            }
        }
        if std::env::var_os("TMUX").is_some() {
            return false;
        }
        if std::env::var_os("WT_SESSION").is_some() {
            return true;
        }
        if let Ok(tp) = std::env::var("TERM_PROGRAM") {
            return matches!(tp.as_str(), "ghostty" | "WezTerm" | "iTerm.app");
        }
        false
    })
}

fn osc94_seq(busy: bool, status_text: &str) -> &'static str {
    if !osc94_enabled() {
        return "";
    }
    if !busy {
        return "\x1b]9;4;0;0\x07";
    }
    // Indeterminate native terminal progress indicator while thinking, prefilling, or running tools
    let _ = status_text;
    "\x1b]9;4;3;0\x07"
}

#[derive(Debug)]
struct DockState {
    rows: usize,
    cols: usize,
    input_rows: usize,
    reading_input: bool,
    busy: bool,
    awaiting_approval: Option<String>,
    completion_hint: String,
    status_text: String,
    model_short: String,
    mode: String,
    effort: String,
    ctx_pct: f32,
    phase_started: Instant,
    spinner_idx: usize,
    last_top: String,
    last_inp: String,
    last_bot: String,
    last_status: String,
    last_layout: (usize, usize, usize),
    last_render: Instant,
}

impl DockState {
    fn invalidate_frame(&mut self) {
        self.last_top.clear();
        self.last_inp.clear();
        self.last_bot.clear();
        self.last_status.clear();
        self.last_layout = (0, 0, 0);
    }
    fn max_input_rows(&self) -> usize {
        self.rows.saturating_sub(6).div_ceil(2).clamp(1, 6)
    }

    fn dock_rows(&self) -> usize {
        3 + self.input_rows
    }

    fn transcript_bottom_row(&self) -> usize {
        self.rows.saturating_sub(self.dock_rows()).max(1)
    }

    fn divider_row(&self) -> usize {
        (self.rows.saturating_sub(self.dock_rows()) + 1).max(2)
    }

    fn input_top_row(&self) -> usize {
        self.divider_row() + 1
    }

    fn bottom_border_row(&self) -> usize {
        self.rows.saturating_sub(1).max(4)
    }

    fn status_row(&self) -> usize {
        self.rows.max(5)
    }

    fn format_input_line(&self, typeahead: &TypeaheadQueue) -> (String, bool) {
        let draft = typeahead.peek_draft();
        let max_c = self.cols.saturating_sub(1).max(10);
        if !draft.is_empty() {
            let prefix = " › ";
            let hint = " [Alt-M steer · Enter queue]";
            let avail = max_c
                .saturating_sub(prefix.chars().count() + hint.chars().count() + 1)
                .max(6);
            let shown: String = if draft.chars().count() <= avail {
                draft
            } else {
                let tail: String = draft
                    .chars()
                    .rev()
                    .take(avail.saturating_sub(1))
                    .collect::<String>()
                    .chars()
                    .rev()
                    .collect();
                format!("…{tail}")
            };
            return (format!("{prefix}{shown}▌{hint}"), true);
        }
        if self.busy {
            if typeahead.queued_count() > 0 {
                return (
                    fit_plain(
                        " › ↑ recall queued to edit · Alt-M steer live · ^O expand · Esc stop",
                        max_c,
                    ),
                    false,
                );
            }
            return (
                fit_plain(
                    " › Type to queue (Enter) · Alt-M steer live · ^O expand · Esc stop",
                    max_c,
                ),
                false,
            );
        }
        (" › ".to_string(), false)
    }

    fn format_status_line(&self, verbose: bool, typeahead: &TypeaheadQueue) -> String {
        let max_c = self.cols.saturating_sub(1).max(10);
        let spin = SPINNER_FRAMES[self.spinner_idx % SPINNER_FRAMES.len()];
        let v_tag = if verbose { "verbose" } else { "compact" };
        let q_cnt = typeahead.queued_count();
        let s_cnt = typeahead.steer_count();
        let q_tag = if q_cnt > 0 {
            format!(" │ queued:{q_cnt}")
        } else {
            String::new()
        };
        let s_tag = if s_cnt > 0 {
            format!(" │ steer:{s_cnt}")
        } else {
            String::new()
        };
        let ctx_tag = if self.ctx_pct >= 1.0 {
            format!(" · ctx:{:.0}%", self.ctx_pct)
        } else {
            String::new()
        };
        let elapsed = self.phase_started.elapsed().as_secs_f64();

        let raw = if let Some(ref tool) = self.awaiting_approval {
            format!(
                " ● approve `{tool}`? │ [y] approve · [a] always (session) · [n] decline │ {}",
                self.model_short
            )
        } else if self.busy {
            let is_loading = self.status_text.starts_with("Loading");
            let is_queued = self.status_text.starts_with("Queued");
            if is_loading {
                format!(
                    " {spin} Loading {} into GPU... {elapsed:.1}s │ {v_tag} (^O){s_tag}{q_tag}",
                    self.model_short
                )
            } else if is_queued {
                format!(
                    " {spin} {} · {} ({elapsed:.1}s) │ {v_tag} (^O){s_tag}{q_tag}",
                    self.model_short, self.status_text
                )
            } else if elapsed >= 0.4 {
                format!(
                    " {spin} {} {elapsed:.1}s │ {}{ctx_tag} · {v_tag} (^O){s_tag}{q_tag}",
                    self.status_text, self.model_short
                )
            } else {
                format!(
                    " {spin} {} │ {}{ctx_tag} · {v_tag} (^O){s_tag}{q_tag}",
                    self.status_text, self.model_short
                )
            }
        } else {
            format!(
                " ● ready │ {} · {} · eff:{} · ctx:{:.0}% · {v_tag}{s_tag}{q_tag} │ Shift-Tab mode · ^O verbose",
                self.mode, self.model_short, self.effort, self.ctx_pct
            )
        };
        fit_plain(&raw, max_c)
    }

    /// Build a minimal row-diffed ANSI update for the pinned bottom dock.
    /// During steady streaming/spinner ticks, ONLY Row `H` (status bar, ~95 bytes) is emitted instead
    /// of rewriting all 4 dock rows (~600 bytes) on every tick!
    fn build_dock_diff(&mut self, verbose: bool, typeahead: &TypeaheadQueue) -> Option<String> {
        let cols = self.cols.max(20);
        let rule_len = cols.saturating_sub(1).max(1);
        let q_cnt = typeahead.queued_count();
        let s_cnt = typeahead.steer_count();

        let border_color = if s_cnt > 0 {
            MAGENTA
        } else if q_cnt > 0 {
            YELLOW
        } else if self.reading_input {
            CYAN
        } else {
            BORDER_GRAY
        };
        let rule = format!("{border_color}{}{RESET}", "─".repeat(rule_len));
        let top_border = if s_cnt > 0 {
            let label = format!(" steering ({s_cnt}) — will inject after step ");
            let rem = rule_len.saturating_sub(label.chars().count() + 2);
            format!(
                "{MAGENTA}──{BOLD}{label}{RESET}{MAGENTA}{}{RESET}",
                "─".repeat(rem)
            )
        } else if q_cnt > 0 {
            let label = format!(" queued ({q_cnt}) · ↑ recall · Alt-M steer ");
            let rem = rule_len.saturating_sub(label.chars().count() + 2);
            format!(
                "{YELLOW}──{BOLD}{label}{RESET}{YELLOW}{}{RESET}",
                "─".repeat(rem)
            )
        } else if !self.completion_hint.is_empty() {
            let label = fit_plain(
                &format!(" {} ", self.completion_hint),
                rule_len.saturating_sub(4),
            );
            let rem = rule_len.saturating_sub(label.chars().count() + 2);
            format!(
                "{CYAN}──{BOLD}{label}{RESET}{CYAN}{}{RESET}",
                "─".repeat(rem)
            )
        } else {
            rule.clone()
        };

        let status_plain = self.format_status_line(verbose, typeahead);
        let low = status_plain.to_ascii_lowercase();
        // High-contrast bold black text on bright color pill (WCAG AAA on #000000 black backgrounds).
        let status_style = if self.awaiting_approval.is_some() {
            "\x1b[1;30;103m"
        } else if self.busy {
            if self.status_text.starts_with("Loading") || self.status_text.starts_with("Queued") {
                "\x1b[1;30;103m"
            } else if low.contains("subagent") || low.contains("sub:") {
                "\x1b[1;30;105m"
            } else if low.contains("cmd:")
                || low.contains("read_file:")
                || low.contains("edit_file:")
                || low.contains("write_file:")
                || low.contains("grep:")
                || low.contains("list_dir:")
                || low.contains("tool:")
            {
                "\x1b[1;30;103m"
            } else {
                "\x1b[1;30;106m"
            }
        } else if q_cnt > 0 {
            "\x1b[1;30;103m"
        } else if self.mode == "plan" {
            "\x1b[1;30;105m"
        } else {
            "\x1b[1;30;102m"
        };
        let pad_len = rule_len.saturating_sub(status_plain.chars().count());
        let status_bar = format!("{status_style}{status_plain}{}{RESET}", " ".repeat(pad_len));

        let inp_row_content = if self.reading_input {
            String::new()
        } else {
            let (input_plain, has_draft) = self.format_input_line(typeahead);
            let inp_color = if has_draft { GREEN } else { GRAY };
            format!("{inp_color}{input_plain}{RESET}")
        };

        let div_r = self.divider_row();
        let inp_r = self.input_top_row();
        let bot_r = self.bottom_border_row();
        let st_r = self.status_row();
        let cur_layout = (div_r, inp_r, st_r);
        let layout_changed = cur_layout != self.last_layout;

        let mut body = String::with_capacity(256);
        if layout_changed || top_border != self.last_top {
            body.push_str(&format!("\x1b[{div_r};1H\x1b[2K{top_border}"));
            self.last_top = top_border;
        }
        if !self.reading_input && (layout_changed || inp_row_content != self.last_inp) {
            body.push_str(&format!("\x1b[{inp_r};1H\x1b[2K{inp_row_content}"));
            self.last_inp = inp_row_content;
        }
        if layout_changed || rule != self.last_bot {
            body.push_str(&format!("\x1b[{bot_r};1H\x1b[2K{rule}"));
            self.last_bot = rule;
        }
        if layout_changed || status_bar != self.last_status {
            body.push_str(&format!("\x1b[{st_r};1H\x1b[2K{status_bar}"));
            self.last_status = status_bar;
        }
        self.last_layout = cur_layout;
        if body.is_empty() {
            return None;
        }
        Some(format!("\x1b7{body}\x1b8"))
    }
}

const MAX_HISTORY_ITEMS: usize = 200;
const MAX_HISTORY_CHARS: usize = 4096;

/// Thread-safe handle to the pinned DECSTBM bottom dock.
pub struct DockTerminal {
    is_tty: bool,
    workspace: std::path::PathBuf,
    active: Arc<AtomicBool>,
    state: Arc<Mutex<DockState>>,
    typeahead: TypeaheadQueue,
    verbose: Arc<AtomicBool>,
    history: VecDeque<String>,
    stop_tick: Arc<AtomicBool>,
    tick_thread: Option<JoinHandle<()>>,
}

impl std::fmt::Debug for DockTerminal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DockTerminal")
            .field("is_tty", &self.is_tty)
            .field("active", &self.active.load(Ordering::Relaxed))
            .finish()
    }
}

impl DockTerminal {
    pub fn new(model_short: String, mode: String, effort: String) -> Self {
        #[cfg(unix)]
        let (is_tty, (cols, rows)) = if tty_ffi::is_tty() {
            (true, tty_ffi::terminal_size())
        } else {
            (false, (100, 30))
        };
        #[cfg(not(unix))]
        let (is_tty, (cols, rows)) = (false, (100, 30));

        let now = Instant::now();
        Self {
            is_tty,
            workspace: std::env::current_dir().unwrap_or_else(|_| std::path::PathBuf::from(".")),
            active: Arc::new(AtomicBool::new(false)),
            state: Arc::new(Mutex::new(DockState {
                rows,
                cols,
                input_rows: 1,
                reading_input: false,
                busy: false,
                awaiting_approval: None,
                completion_hint: String::new(),
                status_text: "Ready".into(),
                model_short,
                mode,
                effort,
                ctx_pct: 0.0,
                phase_started: now,
                spinner_idx: 0,
                last_top: String::new(),
                last_inp: String::new(),
                last_bot: String::new(),
                last_status: String::new(),
                last_layout: (0, 0, 0),
                last_render: now - Duration::from_secs(1),
            })),
            typeahead: TypeaheadQueue::new(),
            verbose: Arc::new(AtomicBool::new(false)),
            history: VecDeque::new(),
            stop_tick: Arc::new(AtomicBool::new(false)),
            tick_thread: None,
        }
    }

    pub fn is_tty(&self) -> bool {
        self.is_tty
    }

    pub fn is_dock_active(&self) -> bool {
        self.active.load(Ordering::Relaxed)
    }

    pub fn set_workspace(&mut self, ws: std::path::PathBuf) {
        self.workspace = ws;
    }

    pub fn current_mode(&self) -> String {
        self.state
            .lock()
            .map(|s| s.mode.clone())
            .unwrap_or_else(|_| "agent".to_string())
    }

    /// Activate the pinned DECSTBM bottom dock (top border + input box + bottom border + status bar)
    /// and spawn the 140ms spinner/resize background thread. Call once at interactive REPL startup.
    pub fn start(&mut self, typeahead: TypeaheadQueue, verbose: Arc<AtomicBool>) {
        self.typeahead = typeahead;
        self.verbose = verbose;
        if !self.is_tty || std::env::var("NULKAST_NO_STATUSBAR").ok().as_deref() == Some("1") {
            return;
        }
        #[cfg(unix)]
        let (cols, rows) = tty_ffi::terminal_size();
        #[cfg(not(unix))]
        let (cols, rows) = (100usize, 30usize);

        if rows < 10 || cols < 28 {
            return;
        }
        if let Ok(mut st) = self.state.lock() {
            st.cols = cols;
            st.rows = rows;
            st.input_rows = 1;
            st.invalidate_frame();
            let tb = st.transcript_bottom_row();
            let pad = "\n".repeat(st.dock_rows());
            let mut out = io::stdout().lock();
            let _ = write!(out, "{pad}\x1b[1;{tb}r\x1b[{tb};1H");
            let _ = out.flush();
        }
        self.active.store(true, Ordering::Relaxed);
        self.stop_tick.store(false, Ordering::Relaxed);
        self.refresh_force();

        let active_bg = Arc::clone(&self.active);
        let state_bg = Arc::clone(&self.state);
        let ta_bg = self.typeahead.clone();
        let v_bg = Arc::clone(&self.verbose);
        let stop_bg = Arc::clone(&self.stop_tick);
        self.tick_thread = Some(thread::spawn(move || {
            let mut ticks = 0u32;
            while !stop_bg.load(Ordering::Relaxed) {
                let is_busy_now = state_bg.lock().map(|s| s.busy).unwrap_or(false);
                // Sleep 500ms while idle (near-zero CPU while reading/typing), 180ms while busy for smooth spinner.
                thread::sleep(Duration::from_millis(if is_busy_now { 180 } else { 500 }));
                if stop_bg.load(Ordering::Relaxed) || !active_bg.load(Ordering::Relaxed) {
                    break;
                }
                ticks = ticks.wrapping_add(1);
                let mut resized = false;
                let mut need_refresh = false;
                if let Ok(mut st) = state_bg.lock() {
                    #[cfg(unix)]
                    if !is_busy_now || ticks.is_multiple_of(4) {
                        let (nc, nr) = tty_ffi::terminal_size();
                        if nr >= 10 && nc >= 28 && (nr != st.rows || nc != st.cols) {
                            st.rows = nr;
                            st.cols = nc;
                            st.input_rows = st.input_rows.min(st.max_input_rows()).max(1);
                            st.invalidate_frame();
                            let tb = st.transcript_bottom_row();
                            let mut out = io::stdout().lock();
                            let _ = write!(out, "\x1b[1;{tb}r\x1b[{tb};1H");
                            let _ = out.flush();
                            resized = true;
                        }
                    }
                    if st.busy {
                        st.spinner_idx = st.spinner_idx.wrapping_add(1);
                        need_refresh = true;
                    }
                }
                if resized || need_refresh {
                    Self::refresh_shared(&active_bg, &state_bg, &ta_bg, &v_bg, resized);
                }
            }
        }));
    }

    pub fn stop(&mut self) {
        self.stop_tick.store(true, Ordering::Relaxed);
        if let Some(h) = self.tick_thread.take() {
            let _ = h.join();
        }
        if !self.active.swap(false, Ordering::Relaxed) {
            return;
        }
        if let Ok(mut st) = self.state.lock() {
            st.reading_input = false;
            st.busy = false;
            st.awaiting_approval = None;
            let div = st.divider_row();
            let sr = st.status_row();
            let mut seq = format!("{}\x1b[r", osc94_seq(false, ""));
            for r in div..=sr {
                seq.push_str(&format!("\x1b[{r};1H\x1b[2K"));
            }
            seq.push_str(&format!("\x1b[{div};1H"));
            let mut out = io::stdout().lock();
            let _ = out.write_all(seq.as_bytes());
            let _ = out.flush();
        }
    }

    fn refresh_shared(
        active: &AtomicBool,
        state: &Mutex<DockState>,
        typeahead: &TypeaheadQueue,
        verbose: &AtomicBool,
        force: bool,
    ) {
        if !active.load(Ordering::Relaxed) {
            return;
        }
        let v_now = verbose.load(Ordering::Relaxed);
        let frame_opt = {
            let Ok(mut st) = state.lock() else {
                return;
            };
            let now = Instant::now();
            if !force && now.duration_since(st.last_render) < Duration::from_millis(120) {
                return;
            }
            let diff = st.build_dock_diff(v_now, typeahead);
            if diff.is_some() {
                st.last_render = now;
            }
            diff
        };
        if let Some(frame) = frame_opt {
            let mut out = io::stdout().lock();
            let _ = out.write_all(frame.as_bytes());
            let _ = out.flush();
        }
    }

    pub fn refresh_force(&self) {
        Self::refresh_shared(
            &self.active,
            &self.state,
            &self.typeahead,
            &self.verbose,
            true,
        );
    }

    pub fn set_meta(&mut self, model_short: String, mode: String) {
        if let Ok(mut st) = self.state.lock() {
            st.model_short = model_short;
            st.mode = mode;
        }
        self.refresh_force();
    }

    pub fn set_effort(&mut self, effort: String) {
        if let Ok(mut st) = self.state.lock() {
            st.effort = effort;
        }
        self.refresh_force();
    }

    pub fn set_ctx_pct(&mut self, pct: f32) {
        if let Ok(mut st) = self.state.lock() {
            st.ctx_pct = pct.clamp(0.0, 100.0);
        }
        self.refresh_force();
    }

    pub fn set_status(&mut self, status: &str) {
        let mut emit_busy_osc = false;
        if let Ok(mut st) = self.state.lock() {
            if !st.busy {
                emit_busy_osc = true;
            }
            st.busy = true;
            st.awaiting_approval = None;
            if st.status_text != status {
                let old_key = st.status_text.split_whitespace().next().unwrap_or("");
                let new_key = status.split_whitespace().next().unwrap_or("");
                if old_key != new_key {
                    st.phase_started = Instant::now();
                }
                st.status_text = status.to_string();
            }
        }
        if emit_busy_osc && self.is_tty {
            let osc = osc94_seq(true, status);
            if !osc.is_empty() {
                let mut out = io::stdout().lock();
                let _ = out.write_all(osc.as_bytes());
                let _ = out.flush();
            }
        }
    }

    pub fn set_awaiting_approval(&mut self, tool_name: &str) {
        if let Ok(mut st) = self.state.lock() {
            st.busy = false;
            st.awaiting_approval = Some(tool_name.to_string());
        }
        self.refresh_force();
    }

    pub fn set_idle(&mut self) {
        let mut was_busy = false;
        if let Ok(mut st) = self.state.lock() {
            was_busy = st.busy || st.awaiting_approval.is_some();
            st.busy = false;
            st.awaiting_approval = None;
            st.completion_hint.clear();
            st.status_text = "Ready".into();
        }
        if was_busy && self.is_tty {
            let osc = osc94_seq(false, "");
            if !osc.is_empty() {
                let mut out = io::stdout().lock();
                let _ = out.write_all(osc.as_bytes());
                let _ = out.flush();
            }
        }
        self.refresh_force();
    }

    /// Update the pinned bottom status bar (or inline status line when dock is inactive, e.g. `-p` mode).
    pub fn render_status_line(&mut self, verbose: bool, typeahead: &TypeaheadQueue, force: bool) {
        if self.active.load(Ordering::Relaxed) {
            self.verbose.store(verbose, Ordering::Relaxed);
            Self::refresh_shared(&self.active, &self.state, typeahead, &self.verbose, force);
            return;
        }
        // Fallback when DECSTBM dock is inactive (e.g. non-interactive `-p` single-prompt mode on a TTY)
        if !self.is_tty {
            return;
        }
        let Ok(mut st) = self.state.lock() else {
            return;
        };
        let now = Instant::now();
        if !force && now.duration_since(st.last_render) < Duration::from_millis(100) {
            return;
        }
        st.spinner_idx = st.spinner_idx.wrapping_add(1);
        let plain = st.format_status_line(verbose, typeahead);
        let bar = if st.status_text.starts_with("Loading") || st.status_text.starts_with("Queued") {
            theme::paint("\x1b[1;33m", &plain)
        } else {
            theme::paint(CYAN, &plain)
        };
        if bar == st.last_status {
            return;
        }
        st.last_status = bar.clone();
        st.last_render = now;
        let mut out = io::stdout().lock();
        let _ = write!(out, "\r\x1b[2K{bar}\r");
        let _ = out.flush();
    }

    pub fn clear_status_line(&mut self) {
        if self.active.load(Ordering::Relaxed) {
            // In DECSTBM dock mode, the status bar lives on row H (never on the transcript row!) —
            // just reset to idle/ready and refresh the pinned bar!
            self.set_idle();
            return;
        }
        if let Ok(mut st) = self.state.lock() {
            st.invalidate_frame();
        }
        Self::clear_status_line_if_tty(self.is_tty);
    }

    pub fn clear_status_line_if_tty(is_tty: bool) {
        if !is_tty {
            return;
        }
        let mut out = io::stdout().lock();
        let _ = write!(out, "\r\x1b[2K");
        let _ = out.flush();
    }

    fn set_input_rows(&self, target_rows: usize) -> usize {
        let mut changed = false;
        let res = if let Ok(mut st) = self.state.lock() {
            let target = target_rows.clamp(1, st.max_input_rows());
            if target != st.input_rows {
                let old_rows = st.input_rows;
                let old_tb = st.transcript_bottom_row();
                let old_div = st.divider_row();
                st.input_rows = target;
                st.invalidate_frame();
                let new_tb = st.transcript_bottom_row();
                let new_div = st.divider_row();
                let bot_r = st.bottom_border_row();
                let mut seq = String::new();
                if target > old_rows {
                    let delta = target - old_rows;
                    seq.push_str(&format!("\x1b[{old_tb};1H{}", "\n".repeat(delta)));
                    seq.push_str(&format!("\x1b[1;{new_tb}r"));
                    for r in new_div..bot_r {
                        seq.push_str(&format!("\x1b[{r};1H\x1b[2K"));
                    }
                } else {
                    seq.push_str(&format!("\x1b[1;{new_tb}r"));
                    for r in old_div..=new_div {
                        seq.push_str(&format!("\x1b[{r};1H\x1b[2K"));
                    }
                }
                let mut out = io::stdout().lock();
                let _ = out.write_all(seq.as_bytes());
                let _ = out.flush();
                changed = true;
            }
            st.input_rows
        } else {
            1
        };
        if changed {
            self.refresh_force();
        }
        res
    }

    fn begin_input_prompt(&self) {
        if !self.active.load(Ordering::Relaxed) {
            return;
        }
        if let Ok(mut st) = self.state.lock() {
            st.reading_input = true;
            st.invalidate_frame();
        }
        self.refresh_force();
        if let Ok(st) = self.state.lock() {
            let mut seq = String::new();
            for r in st.input_top_row()..st.bottom_border_row() {
                seq.push_str(&format!("\x1b[{r};1H\x1b[2K"));
            }
            seq.push_str(&format!("\x1b[{};1H", st.input_top_row()));
            let mut out = io::stdout().lock();
            let _ = out.write_all(seq.as_bytes());
            let _ = out.flush();
        }
    }

    fn end_input_prompt(&self, submitted: &str) {
        if !self.active.load(Ordering::Relaxed) {
            return;
        }
        if let Ok(mut st) = self.state.lock() {
            st.reading_input = false;
            st.invalidate_frame();
            let mut seq = String::new();
            for r in st.divider_row()..st.bottom_border_row() {
                seq.push_str(&format!("\x1b[{r};1H\x1b[2K"));
            }
            if st.input_rows > 1 {
                st.input_rows = 1;
                seq.push_str(&format!("\x1b[1;{}r", st.transcript_bottom_row()));
            }
            let tb = st.transcript_bottom_row();
            seq.push_str(&format!("\x1b[{tb};1H"));
            if !submitted.trim().is_empty() {
                let mut lines = submitted.lines();
                if let Some(first) = lines.next() {
                    seq.push_str(&format!(
                        "\n{BOLD}{CYAN}you ›{RESET} {WHITE}{first}{RESET}\n"
                    ));
                }
                for extra in lines {
                    seq.push_str(&format!(
                        "{BORDER_GRAY}    │{RESET} {WHITE}{extra}{RESET}\n"
                    ));
                }
            }
            let mut out = io::stdout().lock();
            let _ = out.write_all(seq.as_bytes());
            let _ = out.flush();
        }
        self.refresh_force();
    }

    /// Read a user prompt inside the pinned auto-expanding bottom input box (with history, cursor editing,
    /// multi-line wrap, bracketed paste, `Ctrl-J` newline, `Ctrl-U` clear, and `Ctrl-O` live verbose toggle).
    pub fn read_prompt(
        &mut self,
        verbose: &Arc<AtomicBool>,
        prefill: &str,
    ) -> io::Result<Option<String>> {
        if !self.is_tty {
            let mut line = String::new();
            let n = io::stdin().lock().read_line(&mut line)?;
            if n == 0 {
                return Ok(None);
            }
            return Ok(Some(line.trim_end_matches(['\r', '\n']).to_string()));
        }

        #[cfg(unix)]
        {
            if self.active.load(Ordering::Relaxed) {
                return self.read_prompt_docked(verbose, prefill);
            }
            // Fallback non-docked TTY reader
            let mut line = String::new();
            {
                let mut out = io::stdout().lock();
                write!(out, "{} {prefill}", theme::paint(CYAN, "nk ›"))?;
                out.flush()?;
            }
            let n = io::stdin().lock().read_line(&mut line)?;
            if n == 0 {
                return Ok(None);
            }
            Ok(Some(format!(
                "{prefill}{}",
                line.trim_end_matches(['\r', '\n'])
            )))
        }
        #[cfg(not(unix))]
        {
            let _ = (verbose, prefill);
            let mut line = String::new();
            let n = io::stdin().lock().read_line(&mut line)?;
            Ok(if n == 0 {
                None
            } else {
                Some(line.trim_end_matches(['\r', '\n']).to_string())
            })
        }
    }

    #[cfg(unix)]
    fn read_prompt_docked(
        &mut self,
        verbose: &Arc<AtomicBool>,
        prefill: &str,
    ) -> io::Result<Option<String>> {
        self.begin_input_prompt();
        let Some(_guard) = tty_ffi::RawModeGuard::enter(true) else {
            self.end_input_prompt("");
            let mut line = String::new();
            let n = io::stdin().lock().read_line(&mut line)?;
            return Ok(if n == 0 {
                None
            } else {
                Some(line.trim_end_matches(['\r', '\n']).to_string())
            });
        };

        let prompt_ansi = format!("{BOLD}{CYAN} › {RESET}{WHITE}");
        let prompt_plain_len = 3usize;
        let cont_ansi = format!("{BORDER_GRAY} · {RESET}{WHITE}");
        let cont_plain_len = 3usize;

        let mut buf = prefill.to_string();
        let mut cursor = buf.chars().count();
        let mut scroll_top = 0usize;
        let mut in_paste = false;
        let mut hist_idx = self.history.len();
        let mut saved_draft = String::new();
        // Tab completion cycle state: `(token_start_chars, last_end_chars, candidates, next_idx)`
        let mut tab_cycle: Option<(usize, usize, Vec<String>, usize)> = None;
        let mut raw_guard = Some(_guard);

        // Enable bracketed paste so multi-line pastes insert newlines instead of submitting immediately
        {
            let mut out = io::stdout().lock();
            let _ = out.write_all(b"\x1b[?2004h");
            let _ = out.flush();
        }

        let mut last_box_seq = String::new();
        let render_box = |this: &Self,
                          buf: &str,
                          cursor: usize,
                          scroll_top: &mut usize,
                          last_seq: &mut String| {
            let cols = this.state.lock().map(|s| s.cols).unwrap_or(100).max(20);
            let (vlines, cur_row, cur_col) =
                wrap_input_buffer(buf, cursor, cols, prompt_plain_len, cont_plain_len);
            let vis_rows = this.set_input_rows(vlines.len());
            if cur_row < *scroll_top {
                *scroll_top = cur_row;
            } else if cur_row >= *scroll_top + vis_rows {
                *scroll_top = cur_row + 1 - vis_rows;
            }
            let max_scroll = vlines.len().saturating_sub(vis_rows);
            *scroll_top = (*scroll_top).min(max_scroll);

            if let Ok(st) = this.state.lock() {
                let top_r = st.input_top_row();
                let bot_r = st.bottom_border_row();
                let mut seq = String::with_capacity(vis_rows * 96);
                for slot in 0..vis_rows {
                    let term_r = top_r + slot;
                    if term_r >= bot_r {
                        break;
                    }
                    let v_idx = *scroll_top + slot;
                    seq.push_str(&format!("\x1b[{term_r};1H\x1b[2K"));
                    if let Some((slice, is_first)) = vlines.get(v_idx) {
                        let pref = if *is_first { &prompt_ansi } else { &cont_ansi };
                        seq.push_str(pref);
                        seq.push_str(slice);
                    }
                }
                let park_r =
                    (top_r + cur_row.saturating_sub(*scroll_top)).min(bot_r.saturating_sub(1));
                let park_c = (cur_col + 1).min(cols);
                seq.push_str(&format!("\x1b[{park_r};{park_c}H"));
                if seq != *last_seq {
                    let mut out = io::stdout().lock();
                    let _ = out.write_all(seq.as_bytes());
                    let _ = out.flush();
                    *last_seq = seq;
                }
            }
        };

        render_box(self, &buf, cursor, &mut scroll_top, &mut last_box_seq);

        let result: Option<String> = loop {
            let first_b = match tty_ffi::read_byte_poll(50) {
                tty_ffi::ReadByte::Byte(b) => b,
                tty_ffi::ReadByte::Timeout => continue,
                tty_ffi::ReadByte::Eof => break None,
            };
            // Drain all immediately buffered stdin bytes (e.g. fast typing or multi-KB paste)
            // BEFORE calling `render_box` ONCE — eliminates O(N^2) paste freezes completely!
            let mut dirty = false;
            let mut done: Option<Option<String>> = None;
            let mut cur_opt = Some(first_b);
            let mut burst_count = 0usize;
            while let Some(b) = cur_opt {
                if b != b'\t' && tab_cycle.is_some() {
                    tab_cycle = None;
                    if let Ok(mut st) = self.state.lock()
                        && !st.completion_hint.is_empty()
                    {
                        st.completion_hint.clear();
                    }
                    self.refresh_force();
                }
                match b {
                    0x03 => {
                        done = Some(None);
                        break;
                    }
                    0x04 => {
                        if buf.is_empty() {
                            done = Some(None);
                            break;
                        }
                        let len = buf.chars().count();
                        if cursor < len {
                            let start_b = char_to_byte_idx(&buf, cursor);
                            let end_b = char_to_byte_idx(&buf, cursor + 1);
                            buf.replace_range(start_b..end_b, "");
                            dirty = true;
                        }
                    }
                    0x07 => {
                        // Ctrl-G: Hand off current prompt buffer to external `$VISUAL` / `$EDITOR` (like `agy`!)
                        let editor = std::env::var("VISUAL")
                            .ok()
                            .filter(|s| !s.trim().is_empty())
                            .or_else(|| {
                                std::env::var("EDITOR")
                                    .ok()
                                    .filter(|s| !s.trim().is_empty())
                            })
                            .unwrap_or_else(|| "nano".to_string());
                        let tmp_file = std::env::temp_dir()
                            .join(format!("nk_prompt_{}.md", std::process::id()));
                        if std::fs::write(&tmp_file, &buf).is_ok() {
                            drop(raw_guard.take());
                            {
                                let mut out = io::stdout().lock();
                                let _ = out.write_all(b"\x1b[?2004l\x1b[r");
                                let _ = out.flush();
                            }
                            let _ = std::process::Command::new("sh")
                                .arg("-c")
                                .arg(format!("{editor} \"{}\"", tmp_file.display()))
                                .status();
                            if let Ok(edited) = std::fs::read_to_string(&tmp_file) {
                                buf = edited.trim_end_matches(['\r', '\n']).to_string();
                                cursor = buf.chars().count();
                            }
                            let _ = std::fs::remove_file(&tmp_file);
                            raw_guard = tty_ffi::RawModeGuard::enter(true);
                            if let Ok(mut st) = self.state.lock() {
                                let (cols, rows) = tty_ffi::terminal_size();
                                st.cols = cols;
                                st.rows = rows;
                                st.invalidate_frame();
                                let tb = st.transcript_bottom_row();
                                let mut out = io::stdout().lock();
                                let _ = write!(out, "\x1b[2J\x1b[1;{tb}r\x1b[?2004h");
                                let _ = out.flush();
                            }
                            last_box_seq.clear();
                            self.refresh_force();
                            dirty = true;
                        }
                    }
                    b'\r' | b'\n' => {
                        if in_paste {
                            let idx = char_to_byte_idx(&buf, cursor);
                            buf.insert(idx, '\n');
                            cursor += 1;
                            dirty = true;
                        } else if cursor > 0 && buf.chars().nth(cursor - 1) == Some('\\') {
                            let bs_b = char_to_byte_idx(&buf, cursor - 1);
                            let end_b = char_to_byte_idx(&buf, cursor);
                            buf.replace_range(bs_b..end_b, "\n");
                            dirty = true;
                        } else {
                            done = Some(Some(buf.clone()));
                            break;
                        }
                    }
                    0x01 => {
                        cursor = 0;
                        dirty = true;
                    }
                    0x05 => {
                        cursor = buf.chars().count();
                        dirty = true;
                    }
                    0x0B => {
                        // Ctrl-K: kill to end of line
                        if kill_to_eol(&mut buf, cursor) {
                            dirty = true;
                        }
                    }
                    0x0C => {
                        // Ctrl-L: clear visible transcript & redraw dock cleanly
                        if let Ok(mut st) = self.state.lock() {
                            st.invalidate_frame();
                            let tb = st.transcript_bottom_row();
                            let mut out = io::stdout().lock();
                            let _ = write!(out, "\x1b[2J\x1b[1;{tb}r\x1b[1;1H");
                            let _ = out.flush();
                        }
                        last_box_seq.clear();
                        self.refresh_force();
                        dirty = true;
                    }
                    0x15 => {
                        buf.clear();
                        cursor = 0;
                        dirty = true;
                    }
                    0x17 => {
                        // Ctrl-W: delete previous word / path segment
                        if delete_prev_word(&mut buf, &mut cursor) {
                            dirty = true;
                        }
                    }
                    0x0F => {
                        let next = !verbose.load(Ordering::Relaxed);
                        verbose.store(next, Ordering::Relaxed);
                        self.refresh_force();
                        dirty = true;
                    }
                    0x7f | 0x08 => {
                        if cursor > 0 {
                            let start_b = char_to_byte_idx(&buf, cursor - 1);
                            let end_b = char_to_byte_idx(&buf, cursor);
                            buf.replace_range(start_b..end_b, "");
                            cursor -= 1;
                            dirty = true;
                        }
                    }
                    0x1b => {
                        let seq = tty_ffi::read_escape_seq();
                        match seq.as_slice() {
                            b"[200~" => in_paste = true,
                            b"[201~" => {
                                in_paste = false;
                                dirty = true;
                            }
                            b"[Z" => {
                                // Shift+Tab: cycle execution mode live (`agent` -> `plan` -> `ask` -> `agent`)
                                if let Ok(mut st) = self.state.lock() {
                                    st.mode = match st.mode.as_str() {
                                        "agent" => "plan".to_string(),
                                        "plan" => "ask".to_string(),
                                        _ => "agent".to_string(),
                                    };
                                }
                                self.refresh_force();
                                dirty = true;
                            }
                            b"\x7f" | b"\x08" => {
                                // Alt+Backspace: delete previous word
                                if delete_prev_word(&mut buf, &mut cursor) {
                                    dirty = true;
                                }
                            }
                            b"b" | b"B" | b"[1;5D" | b"[1;3D" => {
                                // Alt-B / Ctrl-Left / Alt-Left: word jump left
                                let next = word_left(&buf, cursor);
                                if next != cursor {
                                    cursor = next;
                                    dirty = true;
                                }
                            }
                            b"f" | b"F" | b"[1;5C" | b"[1;3C" => {
                                // Alt-F / Ctrl-Right / Alt-Right: word jump right
                                let next = word_right(&buf, cursor);
                                if next != cursor {
                                    cursor = next;
                                    dirty = true;
                                }
                            }
                            b"\r" | b"\n" | b"[13;2u" | b"[27;2;13~" => {
                                let idx = char_to_byte_idx(&buf, cursor);
                                buf.insert(idx, '\n');
                                cursor += 1;
                                dirty = true;
                            }
                            b"[A" | b"OA" => {
                                if hist_idx > 0 {
                                    if hist_idx == self.history.len() {
                                        saved_draft = buf.clone();
                                    }
                                    hist_idx -= 1;
                                    buf = self.history[hist_idx].clone();
                                    cursor = buf.chars().count();
                                    dirty = true;
                                }
                            }
                            b"[B" | b"OB" => {
                                if hist_idx < self.history.len() {
                                    hist_idx += 1;
                                    buf = if hist_idx == self.history.len() {
                                        saved_draft.clone()
                                    } else {
                                        self.history[hist_idx].clone()
                                    };
                                    cursor = buf.chars().count();
                                    dirty = true;
                                }
                            }
                            b"[C" | b"OC" => {
                                let len = buf.chars().count();
                                if cursor < len {
                                    cursor += 1;
                                    dirty = true;
                                }
                            }
                            b"[D" | b"OD" => {
                                if cursor > 0 {
                                    cursor -= 1;
                                    dirty = true;
                                }
                            }
                            b"[H" | b"OH" | b"[1~" => {
                                cursor = 0;
                                dirty = true;
                            }
                            b"[F" | b"OF" | b"[4~" => {
                                cursor = buf.chars().count();
                                dirty = true;
                            }
                            b"[3~" => {
                                let len = buf.chars().count();
                                if cursor < len {
                                    let start_b = char_to_byte_idx(&buf, cursor);
                                    let end_b = char_to_byte_idx(&buf, cursor + 1);
                                    buf.replace_range(start_b..end_b, "");
                                    dirty = true;
                                }
                            }
                            _ => {}
                        }
                    }
                    b'\t' => {
                        // Contextual `<Tab>` autocomplete for `/slash` commands and `@workspace/paths`!
                        let cycled =
                            if let Some((t_start, ref mut t_end, ref cands, ref mut next_idx)) =
                                tab_cycle
                                && cursor == *t_end
                                && !cands.is_empty()
                            {
                                let pick_idx = *next_idx % cands.len();
                                *next_idx = (*next_idx + 1) % cands.len();
                                let replacement = &cands[pick_idx];
                                let sb = char_to_byte_idx(&buf, t_start);
                                let eb = char_to_byte_idx(&buf, *t_end);
                                buf.replace_range(sb..eb, replacement);
                                let new_end = t_start + replacement.chars().count();
                                *t_end = new_end;
                                cursor = new_end;
                                let preview = cands
                                    .iter()
                                    .take(5)
                                    .cloned()
                                    .collect::<Vec<_>>()
                                    .join(" · ");
                                if let Ok(mut st) = self.state.lock() {
                                    st.completion_hint = format!(
                                        "tab ({}/{}): {preview}",
                                        pick_idx + 1,
                                        cands.len()
                                    );
                                }
                                self.refresh_force();
                                true
                            } else {
                                false
                            };
                        if !cycled {
                            if let Some((t_start, t_end, cands)) =
                                super::workspace::complete_token_at_cursor(
                                    &self.workspace,
                                    &buf,
                                    cursor,
                                )
                            {
                                let first = &cands[0];
                                let single_final = if cands.len() == 1 && !first.ends_with('/') {
                                    format!("{first} ")
                                } else {
                                    first.clone()
                                };
                                let sb = char_to_byte_idx(&buf, t_start);
                                let eb = char_to_byte_idx(&buf, t_end);
                                buf.replace_range(sb..eb, &single_final);
                                let new_end = t_start + single_final.chars().count();
                                cursor = new_end;
                                if cands.len() > 1 {
                                    let preview = cands
                                        .iter()
                                        .take(5)
                                        .cloned()
                                        .collect::<Vec<_>>()
                                        .join(" · ");
                                    if let Ok(mut st) = self.state.lock() {
                                        st.completion_hint =
                                            format!("tab (1/{}): {preview}", cands.len());
                                    }
                                    tab_cycle = Some((t_start, new_end, cands, 1));
                                    self.refresh_force();
                                }
                            } else {
                                let idx = char_to_byte_idx(&buf, cursor);
                                buf.insert(idx, ' ');
                                cursor += 1;
                            }
                        }
                        dirty = true;
                    }
                    c if c >= 0x20 => {
                        if let Some(ch) = tty_ffi::finish_utf8_char(c) {
                            let idx = char_to_byte_idx(&buf, cursor);
                            buf.insert(idx, ch);
                            cursor += 1;
                            dirty = true;
                        }
                    }
                    _ => {}
                }
                burst_count += 1;
                if burst_count >= 1024 {
                    break;
                }
                cur_opt = match tty_ffi::read_byte_poll(0) {
                    tty_ffi::ReadByte::Byte(b) => Some(b),
                    tty_ffi::ReadByte::Timeout => None,
                    tty_ffi::ReadByte::Eof => {
                        done = Some(None);
                        break;
                    }
                };
            }
            if let Some(res) = done {
                break res;
            }
            if dirty && (!in_paste || !tty_ffi::poll_stdin_ms(0)) {
                render_box(self, &buf, cursor, &mut scroll_top, &mut last_box_seq);
            }
        };

        // Disable bracketed paste
        {
            let mut out = io::stdout().lock();
            let _ = out.write_all(b"\x1b[?2004l");
            let _ = out.flush();
        }

        if let Some(ref submitted) = result {
            let trimmed = submitted.trim();
            if !trimmed.is_empty() {
                let capped: String = if submitted.chars().count() > MAX_HISTORY_CHARS {
                    submitted.chars().take(MAX_HISTORY_CHARS).collect()
                } else {
                    submitted.clone()
                };
                if self.history.back().map(String::as_str) != Some(capped.as_str()) {
                    if self.history.len() >= MAX_HISTORY_ITEMS {
                        self.history.pop_front();
                    }
                    self.history.push_back(capped);
                }
            }
            self.end_input_prompt(submitted);
        } else {
            self.end_input_prompt("");
        }
        Ok(result)
    }

    /// Spawn a background key listener during streaming & tool execution that:
    /// - Captures live typing right into the visible pinned input box (`Row H-2`) with instant redraw!
    /// - Queues follow-up prompts on `Enter`, recalls queued prompts with `↑` / `Alt-↑`
    /// - Submits live non-interrupting steering with `Alt-M`
    /// - Toggles verbose + expands active tool command on `Ctrl-O`
    /// - Immediately cancels & kills hung tool process groups on bare `Esc` / `Ctrl-C`
    pub fn spawn_stream_hotkey_guard(
        &self,
        cancel: Arc<AtomicBool>,
        verbose: Arc<AtomicBool>,
        typeahead: TypeaheadQueue,
        active_cmd: ActiveCommandHandle,
        active_detail: Arc<Mutex<String>>,
    ) -> Option<(Arc<AtomicBool>, JoinHandle<()>)> {
        if !self.is_tty {
            return None;
        }
        #[cfg(unix)]
        {
            let stop = Arc::new(AtomicBool::new(false));
            let stop_bg = Arc::clone(&stop);
            let active_bg = Arc::clone(&self.active);
            let state_bg = Arc::clone(&self.state);
            let handle = thread::spawn(move || {
                let Some(_guard) = tty_ffi::RawModeGuard::enter(false) else {
                    return;
                };
                while !stop_bg.load(Ordering::Relaxed) {
                    let first_b = match tty_ffi::read_byte_poll(15) {
                        tty_ffi::ReadByte::Byte(b) => b,
                        tty_ffi::ReadByte::Timeout => continue,
                        tty_ffi::ReadByte::Eof => break,
                    };
                    let mut touched = false;
                    let mut aborted = false;
                    let mut cur_opt = Some(first_b);
                    let mut burst = 0usize;
                    while let Some(b) = cur_opt {
                        match b {
                            0x03 => {
                                cancel.store(true, Ordering::Relaxed);
                                active_cmd.abort();
                                aborted = true;
                                break;
                            }
                            0x1b => {
                                let seq = tty_ffi::read_escape_seq();
                                if seq.is_empty() {
                                    cancel.store(true, Ordering::Relaxed);
                                    active_cmd.abort();
                                    aborted = true;
                                    break;
                                }
                                if matches!(seq.as_slice(), [b'm'] | [b'M']) {
                                    let _ = typeahead.submit_steer();
                                    touched = true;
                                } else if matches!(
                                    seq.as_slice(),
                                    b"[A" | b"OA" | b"[1;3A" | b"[1;2A"
                                ) {
                                    let _ = typeahead.recall_last_queued();
                                    touched = true;
                                }
                            }
                            0x0F => {
                                let next = !verbose.load(Ordering::Relaxed);
                                verbose.store(next, Ordering::Relaxed);
                                touched = true;
                                if next
                                    && let Ok(d) = active_detail.lock()
                                    && !d.is_empty()
                                {
                                    println!(
                                        "\n{}",
                                        theme::paint(YELLOW, &format!("▸ [running] {d}"))
                                    );
                                }
                            }
                            other => {
                                if let Some(ch) = tty_ffi::finish_utf8_char(other) {
                                    let _ = typeahead.feed_char(ch);
                                    touched = true;
                                }
                            }
                        }
                        burst += 1;
                        if burst >= 512 {
                            break;
                        }
                        cur_opt = match tty_ffi::read_byte_poll(0) {
                            tty_ffi::ReadByte::Byte(b) => Some(b),
                            tty_ffi::ReadByte::Timeout => None,
                            tty_ffi::ReadByte::Eof => {
                                aborted = true;
                                break;
                            }
                        };
                    }
                    if aborted {
                        break;
                    }
                    if touched {
                        Self::refresh_shared(&active_bg, &state_bg, &typeahead, &verbose, true);
                    }
                }
            });
            Some((stop, handle))
        }
        #[cfg(not(unix))]
        {
            let _ = (cancel, verbose, typeahead, active_cmd, active_detail);
            None
        }
    }
}

impl Drop for DockTerminal {
    fn drop(&mut self) {
        self.stop();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn soft_wrap_breaks_long_lines_cleanly() {
        let wrapped = soft_wrap("abcdefghij\nkl", 4);
        assert_eq!(wrapped, vec!["abcd", "efgh", "ij", "kl"]);
    }

    #[test]
    fn wrap_input_buffer_tracks_multiline_and_cursor() {
        let (vlines, row, col) = wrap_input_buffer("hello\nworld", 8, 20, 3, 3);
        assert_eq!(vlines.len(), 2);
        assert_eq!(vlines[0], ("hello".to_string(), true));
        assert_eq!(vlines[1], ("world".to_string(), false));
        assert_eq!(row, 1);
        assert_eq!(col, 5); // 3 prefix + 2 chars into "world"
    }

    #[test]
    fn docked_input_line_shows_live_typeahead_draft() {
        let ta = TypeaheadQueue::new();
        for ch in "check tests".chars() {
            ta.feed_char(ch);
        }
        let mut st = DockState {
            rows: 30,
            cols: 100,
            input_rows: 1,
            reading_input: false,
            busy: true,
            awaiting_approval: None,
            completion_hint: String::new(),
            status_text: "Loading model into GPU...".into(),
            model_short: "Qwen4-35B-A3B".into(),
            mode: "agent".into(),
            effort: "xhigh".into(),
            ctx_pct: 12.0,
            phase_started: Instant::now(),
            spinner_idx: 0,
            last_top: String::new(),
            last_inp: String::new(),
            last_bot: String::new(),
            last_status: String::new(),
            last_layout: (0, 0, 0),
            last_render: Instant::now(),
        };
        let (inp, has_draft) = st.format_input_line(&ta);
        assert!(has_draft);
        assert!(inp.contains("check tests▌"));
        assert!(inp.contains("Alt-M steer"));
        let status = st.format_status_line(false, &ta);
        assert!(status.contains("Loading Qwen4-35B-A3B into GPU..."));

        // Row-level diffing: first draw emits all 4 dock rows; spinner tick emits ONLY Row 30!
        let first = st.build_dock_diff(false, &ta).expect("initial draw");
        assert!(
            first.contains("\x1b[27;1H")
                && first.contains("\x1b[28;1H")
                && first.contains("\x1b[29;1H")
                && first.contains("\x1b[30;1H")
        );
        assert!(
            st.build_dock_diff(false, &ta).is_none(),
            "unchanged frame must emit nothing"
        );
        st.spinner_idx += 1;
        let tick = st.build_dock_diff(false, &ta).expect("spinner tick diff");
        assert!(
            tick.contains("\x1b[30;1H"),
            "status row must update on spinner tick"
        );
        assert!(
            !tick.contains("\x1b[27;1H")
                && !tick.contains("\x1b[28;1H")
                && !tick.contains("\x1b[29;1H"),
            "unchanged borders/input must not redraw on spinner tick"
        );
    }

    #[test]
    fn word_editing_helpers_handle_paths_and_multiline_cleanly() {
        let mut s = "inspect @crates/nk-cli/src/main.rs".to_string();
        let mut cur = s.chars().count();
        assert!(delete_prev_word(&mut s, &mut cur));
        assert_eq!(s, "inspect @crates/nk-cli/src/main.");
        assert!(delete_prev_word(&mut s, &mut cur));
        assert_eq!(s, "inspect @crates/nk-cli/src/main");
        assert!(delete_prev_word(&mut s, &mut cur));
        assert_eq!(s, "inspect @crates/nk-cli/src/");

        let mut ml = "first line\nsecond line".to_string();
        assert!(kill_to_eol(&mut ml, 6));
        assert_eq!(ml, "first \nsecond line");
        assert_eq!(word_right(&ml, 0), 5);
        assert_eq!(word_left(&ml, 5), 0);
    }
}
