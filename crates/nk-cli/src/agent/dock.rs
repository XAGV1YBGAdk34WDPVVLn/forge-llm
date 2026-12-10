//! Pure-Rust expandable bottom-dock terminal & live throttled status bar (zero external crates).
//!
//! Supports:
//! - Live typeahead queuing (`Enter`), `↑` recall queued prompt, `Alt-M` live mid-turn steering
//! - `Ctrl-O` live verbose toggle + active tool command expansion
//! - `Esc` / `Ctrl-C` instant cancellation (including process-group kill of hung commands)
//! - 10Hz redraw throttle + dirty-frame deduplication (zero ConPTY/terminal flooding)

use std::io::{self, BufRead, Write};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use super::theme::{self, CYAN, DIM, GRAY, MAGENTA, YELLOW};
use super::tools::ActiveCommandHandle;
use super::typeahead::TypeaheadQueue;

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

    const TCSANOW: i32 = 0;
    const TIOCGWINSZ: u64 = 0x5413;
    const ICANON: u32 = 0x0002;
    const ECHO: u32 = 0x0008;
    const IXON: u32 = 0x0400;
    const VMIN: usize = 6;
    const VTIME: usize = 5;

    unsafe extern "C" {
        fn isatty(fd: i32) -> i32;
        fn tcgetattr(fd: i32, termios: *mut Termios) -> i32;
        fn tcsetattr(fd: i32, optional_actions: i32, termios: *const Termios) -> i32;
        fn ioctl(fd: i32, request: u64, ...) -> i32;
        fn read(fd: i32, buf: *mut std::ffi::c_void, count: usize) -> isize;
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
        pub fn enter() -> Option<Self> {
            let mut orig = MaybeUninit::<Termios>::zeroed();
            // SAFETY: `tcgetattr` populates `orig` for stdin fd 0.
            if unsafe { tcgetattr(0, orig.as_mut_ptr()) } != 0 {
                return None;
            }
            // SAFETY: `tcgetattr` succeeded, so `orig` is initialized.
            let orig = unsafe { orig.assume_init() };
            let mut raw = orig;
            raw.c_lflag &= !(ICANON | ECHO);
            raw.c_iflag &= !IXON;
            raw.c_cc[VMIN] = 0;
            raw.c_cc[VTIME] = 1; // 100ms poll timeout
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

    pub fn read_byte_timeout() -> Option<u8> {
        let mut b = 0u8;
        // SAFETY: `read(0, &mut b, 1)` reads at most 1 byte into a valid 1-byte stack buffer.
        let n = unsafe { read(0, (&mut b as *mut u8).cast::<std::ffi::c_void>(), 1) };
        if n == 1 { Some(b) } else { None }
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
            *slot = read_byte_timeout()?;
        }
        std::str::from_utf8(&bytes[..=need]).ok()?.chars().next()
    }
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

const SPINNER_FRAMES: [char; 10] = ['⠋', '⠙', '⠹', '⠸', '⠼', '⠴', '⠦', '⠧', '⠇', '⠏'];

#[derive(Debug)]
pub struct DockTerminal {
    is_tty: bool,
    history: Vec<String>,
    status_text: String,
    model_short: String,
    mode: String,
    last_render: Instant,
    phase_started: Instant,
    spinner_idx: usize,
    last_frame: String,
}

impl DockTerminal {
    pub fn new(model_short: String, mode: String) -> Self {
        #[cfg(unix)]
        let is_tty = tty_ffi::is_tty();
        #[cfg(not(unix))]
        let is_tty = false;
        let now = Instant::now();
        Self {
            is_tty,
            history: Vec::new(),
            status_text: "Ready".into(),
            model_short,
            mode,
            last_render: now - Duration::from_secs(1),
            phase_started: now,
            spinner_idx: 0,
            last_frame: String::new(),
        }
    }

    pub fn is_tty(&self) -> bool {
        self.is_tty
    }

    pub fn set_meta(&mut self, model_short: String, mode: String) {
        self.model_short = model_short;
        self.mode = mode;
    }

    pub fn set_status(&mut self, status: &str) {
        if self.status_text != status {
            let old_key = self.status_text.split_whitespace().next().unwrap_or("");
            let new_key = status.split_whitespace().next().unwrap_or("");
            if old_key != new_key {
                self.phase_started = Instant::now();
            }
            self.status_text = status.to_string();
        }
    }

    /// Render the live animated status/task bar. When `force == false`, throttles to <=10 Hz with dirty-frame dedup.
    /// Phase transitions (`Loading`, `Queued`, `Sending`, tool start) MUST pass `force = true` so they are never dropped.
    pub fn render_status_line(&mut self, verbose: bool, typeahead: &TypeaheadQueue, force: bool) {
        if !self.is_tty {
            return;
        }
        let now = Instant::now();
        if !force && now.duration_since(self.last_render) < Duration::from_millis(100) {
            return;
        }
        #[cfg(unix)]
        let max_cols = tty_ffi::terminal_size().0.saturating_sub(2).max(20);
        #[cfg(not(unix))]
        let max_cols = 98usize;

        let spin = SPINNER_FRAMES[self.spinner_idx % SPINNER_FRAMES.len()];
        self.spinner_idx = self.spinner_idx.wrapping_add(1);
        let elapsed = now.duration_since(self.phase_started).as_secs_f64();
        let is_loading = self.status_text.starts_with("Loading");
        let is_queued = self.status_text.starts_with("Queued");

        let v_tag = if verbose { "verbose" } else { "compact" };
        let ta_badge = typeahead.status_badge();
        let plain_body = if !ta_badge.is_empty() {
            format!(
                "  {spin} {} · {} · {} │ {}",
                self.model_short, v_tag, self.status_text, ta_badge
            )
        } else if is_loading {
            format!(
                "  {spin} Loading {} into GPU... {elapsed:.1}s  (Esc cancel)",
                self.model_short
            )
        } else if is_queued {
            format!(
                "  {spin} {} · {} ({elapsed:.1}s)  (Esc cancel)",
                self.model_short, self.status_text
            )
        } else if elapsed >= 0.4 {
            format!(
                "  {spin} {} · {} · {} · {} ({elapsed:.1}s)  (^O · Alt-M · Esc)",
                self.model_short, self.mode, v_tag, self.status_text
            )
        } else {
            format!(
                "  {spin} {} · {} · {} · {}  (^O · Alt-M · Esc)",
                self.model_short, self.mode, v_tag, self.status_text
            )
        };
        let fitted: String = if plain_body.chars().count() > max_cols {
            let mut s: String = plain_body.chars().take(max_cols.saturating_sub(1)).collect();
            s.push('…');
            s
        } else {
            plain_body
        };
        let bar = if typeahead.steer_count() > 0 {
            theme::paint(MAGENTA, &fitted)
        } else if is_loading || is_queued {
            theme::paint("\x1b[1;33m", &fitted)
        } else if !ta_badge.is_empty() {
            theme::paint(YELLOW, &fitted)
        } else {
            theme::paint(CYAN, &fitted)
        };
        if bar == self.last_frame {
            return;
        }
        self.last_frame = bar.clone();
        self.last_render = now;
        let mut out = io::stdout();
        let _ = write!(out, "\r\x1b[2K{bar}\r");
        let _ = out.flush();
    }

    pub fn clear_status_line(&mut self) {
        self.last_frame.clear();
        Self::clear_status_line_if_tty(self.is_tty);
    }

    pub fn clear_status_line_if_tty(is_tty: bool) {
        if !is_tty {
            return;
        }
        let mut out = io::stdout();
        let _ = write!(out, "\r\x1b[2K");
        let _ = out.flush();
    }

    /// Read a user prompt with optional prefill (from typeahead draft), history, and Ctrl-O toggle.
    pub fn read_prompt(&mut self, verbose: &Arc<AtomicBool>, prefill: &str) -> io::Result<Option<String>> {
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
            let (cols, _) = tty_ffi::terminal_size();
            let rule = "─".repeat(cols.saturating_sub(2).min(100));
            let v_tag = if verbose.load(Ordering::Relaxed) { "verbose" } else { "compact" };
            let mut out = io::stdout();
            writeln!(out, "\n{}", theme::paint(&format!("{DIM}{GRAY}"), &rule))?;
            write!(
                out,
                "{} {prefill}",
                theme::paint(CYAN, &format!("nk [{}|{}|{}] ›", self.model_short, self.mode, v_tag))
            )?;
            out.flush()?;

            let Some(_guard) = tty_ffi::RawModeGuard::enter() else {
                let mut line = String::new();
                let n = io::stdin().lock().read_line(&mut line)?;
                return Ok(if n == 0 { None } else { Some(line.trim_end_matches(['\r', '\n']).to_string()) });
            };

            let mut buf = prefill.to_string();
            let mut hist_idx = self.history.len();
            loop {
                let Some(b) = tty_ffi::read_byte_timeout() else {
                    continue;
                };
                match b {
                    b'\r' | b'\n' => {
                        writeln!(out)?;
                        writeln!(out, "{}", theme::paint(&format!("{DIM}{GRAY}"), &rule))?;
                        out.flush()?;
                        if !buf.trim().is_empty() {
                            self.history.push(buf.clone());
                        }
                        return Ok(Some(buf));
                    }
                    0x03 | 0x04 => {
                        writeln!(out)?;
                        out.flush()?;
                        return Ok(None);
                    }
                    0x15 => {
                        // Ctrl-U clears input line
                        buf.clear();
                        let tag = if verbose.load(Ordering::Relaxed) { "verbose" } else { "compact" };
                        write!(out, "\r\x1b[2K{} ", theme::paint(CYAN, &format!("nk [{}|{}|{}] ›", self.model_short, self.mode, tag)))?;
                        out.flush()?;
                    }
                    0x0F => {
                        let next = !verbose.load(Ordering::Relaxed);
                        verbose.store(next, Ordering::Relaxed);
                        let tag = if next { "verbose" } else { "compact" };
                        write!(out, "\r\x1b[2K{} {}", theme::paint(CYAN, &format!("nk [{}|{}|{}] ›", self.model_short, self.mode, tag)), buf)?;
                        out.flush()?;
                    }
                    0x7f | 0x08 => {
                        if buf.pop().is_some() {
                            write!(out, "\x08 \x08")?;
                            out.flush()?;
                        }
                    }
                    0x1b => {
                        if let Some(b'[') = tty_ffi::read_byte_timeout()
                            && let Some(code) = tty_ffi::read_byte_timeout()
                        {
                            let tag = if verbose.load(Ordering::Relaxed) { "verbose" } else { "compact" };
                            if code == b'A' && hist_idx > 0 {
                                hist_idx -= 1;
                                buf = self.history[hist_idx].clone();
                                write!(out, "\r\x1b[2K{} {}", theme::paint(CYAN, &format!("nk [{}|{}|{}] ›", self.model_short, self.mode, tag)), buf)?;
                                out.flush()?;
                            } else if code == b'B' {
                                if hist_idx + 1 < self.history.len() {
                                    hist_idx += 1;
                                    buf = self.history[hist_idx].clone();
                                } else {
                                    hist_idx = self.history.len();
                                    buf.clear();
                                }
                                write!(out, "\r\x1b[2K{} {}", theme::paint(CYAN, &format!("nk [{}|{}|{}] ›", self.model_short, self.mode, tag)), buf)?;
                                out.flush()?;
                            }
                        }
                    }
                    c if c >= 0x20 => {
                        if let Some(ch) = tty_ffi::finish_utf8_char(c) {
                            buf.push(ch);
                            write!(out, "{ch}")?;
                            out.flush()?;
                        }
                    }
                    _ => {}
                }
            }
        }
        #[cfg(not(unix))]
        {
            let _ = prefill;
            let mut line = String::new();
            let n = io::stdin().lock().read_line(&mut line)?;
            Ok(if n == 0 { None } else { Some(line.trim_end_matches(['\r', '\n']).to_string()) })
        }
    }

    /// Spawn a background key listener during streaming & tool execution supporting:
    /// - Typeahead queuing (`Enter`), Backspace, `Ctrl-U`
    /// - `↑` / `Alt-↑` recall last queued prompt into draft
    /// - `Alt-M` live mid-turn steering (non-interrupting!)
    /// - `Ctrl-O` live verbose toggle + active tool detail expansion
    /// - Bare `Esc` / `Ctrl-C` immediate cancellation + process-group kill
    pub fn spawn_stream_hotkey_guard(
        &self,
        cancel: Arc<AtomicBool>,
        verbose: Arc<AtomicBool>,
        typeahead: TypeaheadQueue,
        active_cmd: ActiveCommandHandle,
        active_detail: Arc<Mutex<String>>,
    ) -> Option<(Arc<AtomicBool>, std::thread::JoinHandle<()>)> {
        if !self.is_tty {
            return None;
        }
        #[cfg(unix)]
        {
            let stop = Arc::new(AtomicBool::new(false));
            let stop_bg = Arc::clone(&stop);
            let handle = std::thread::spawn(move || {
                let Some(_guard) = tty_ffi::RawModeGuard::enter() else {
                    return;
                };
                while !stop_bg.load(Ordering::Relaxed) {
                    if let Some(b) = tty_ffi::read_byte_timeout() {
                        match b {
                            0x03 => {
                                cancel.store(true, Ordering::Relaxed);
                                active_cmd.abort();
                                break;
                            }
                            0x1b => {
                                // Check for escape sequence (Alt-M, Up arrow, Alt-Up) vs bare Esc
                                if let Some(b1) = tty_ffi::read_byte_timeout() {
                                    if matches!(b1, b'm' | b'M') {
                                        let _ = typeahead.submit_steer();
                                    } else if (b1 == b'[' || b1 == b'O')
                                        && let Some(b2) = tty_ffi::read_byte_timeout()
                                    {
                                        if b2 == b'A' {
                                            let _ = typeahead.recall_last_queued();
                                        } else if b2 == b'1' {
                                            // Consume `;3A` for Alt-Up
                                            let _ = tty_ffi::read_byte_timeout();
                                            let _ = tty_ffi::read_byte_timeout();
                                            if tty_ffi::read_byte_timeout() == Some(b'A') {
                                                let _ = typeahead.recall_last_queued();
                                            }
                                        }
                                    }
                                } else {
                                    cancel.store(true, Ordering::Relaxed);
                                    active_cmd.abort();
                                    break;
                                }
                            }
                            0x0F => {
                                let next = !verbose.load(Ordering::Relaxed);
                                verbose.store(next, Ordering::Relaxed);
                                if next
                                    && let Ok(d) = active_detail.lock()
                                    && !d.is_empty()
                                {
                                    println!("\n{}", theme::paint(YELLOW, &format!("▸ [running] {d}")));
                                }
                            }
                            other => {
                                if let Some(ch) = tty_ffi::finish_utf8_char(other) {
                                    let _ = typeahead.feed_char(ch);
                                }
                            }
                        }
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn soft_wrap_breaks_long_lines_cleanly() {
        let wrapped = soft_wrap("abcdefghij\nkl", 4);
        assert_eq!(wrapped, vec!["abcd", "efgh", "ij", "kl"]);
    }
}
