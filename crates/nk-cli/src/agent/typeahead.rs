//! Thread-safe typeahead buffer, FIFO follow-up queue, `↑` queue recall, and `Alt-M` live steering.

use std::collections::VecDeque;
use std::sync::{Arc, Mutex};

#[derive(Debug, Default)]
struct Inner {
    draft: String,
    queued: VecDeque<String>,
    steer: VecDeque<String>,
}

/// Shared typeahead & steering state captured while the LLM or tools are running.
#[derive(Debug, Clone, Default)]
pub struct TypeaheadQueue {
    inner: Arc<Mutex<Inner>>,
}

const MAX_DRAFT_CHARS: usize = 8192;
const MAX_QUEUE_ITEMS: usize = 32;

impl TypeaheadQueue {
    pub fn new() -> Self {
        Self::default()
    }

    /// Process a single ASCII/UTF-8 character while busy. Returns `Some(line)` if Enter queued a prompt.
    pub fn feed_char(&self, ch: char) -> Option<String> {
        let mut g = self.inner.lock().ok()?;
        match ch {
            '\r' | '\n' => {
                let line = g.draft.trim().to_string();
                g.draft.clear();
                if !line.is_empty() {
                    if g.queued.len() >= MAX_QUEUE_ITEMS {
                        g.queued.pop_front();
                    }
                    g.queued.push_back(line.clone());
                    return Some(line);
                }
                None
            }
            '\x7f' | '\x08' => {
                g.draft.pop();
                None
            }
            '\x15' => {
                // Ctrl-U clears current draft
                g.draft.clear();
                None
            }
            '\x17' => {
                // Ctrl-W deletes previous word in live typeahead draft
                let trimmed_len = g.draft.trim_end().len();
                g.draft.truncate(trimmed_len);
                while let Some(last) = g.draft.chars().next_back() {
                    if last.is_whitespace() {
                        break;
                    }
                    g.draft.pop();
                }
                None
            }
            '\t' => {
                if g.draft.chars().count() < MAX_DRAFT_CHARS {
                    g.draft.push(' ');
                }
                None
            }
            c if !c.is_control() => {
                if g.draft.chars().count() < MAX_DRAFT_CHARS {
                    g.draft.push(c);
                }
                None
            }
            _ => None,
        }
    }

    /// Pop the most recently queued prompt back into the editable draft buffer (`↑` / `Alt-↑`).
    pub fn recall_last_queued(&self) -> Option<String> {
        let mut g = self.inner.lock().ok()?;
        if !g.draft.is_empty() {
            return None;
        }
        let recalled = g.queued.pop_back()?;
        g.draft = recalled.clone();
        Some(recalled)
    }

    /// Submit current draft (or oldest queued item) as a non-interrupting mid-turn steering message (`Alt-M`).
    pub fn submit_steer(&self) -> Option<String> {
        let mut g = self.inner.lock().ok()?;
        let draft = g.draft.trim().to_string();
        if !draft.is_empty() {
            g.draft.clear();
            if g.steer.len() >= MAX_QUEUE_ITEMS {
                g.steer.pop_front();
            }
            g.steer.push_back(draft.clone());
            return Some(draft);
        }
        let q = g.queued.pop_front()?;
        if g.steer.len() >= MAX_QUEUE_ITEMS {
            g.steer.pop_front();
        }
        g.steer.push_back(q.clone());
        Some(q)
    }

    pub fn pop_steer_all(&self) -> Vec<String> {
        let Ok(mut g) = self.inner.lock() else {
            return Vec::new();
        };
        g.steer.drain(..).collect()
    }

    pub fn pop_queued(&self) -> Option<String> {
        self.inner.lock().ok()?.queued.pop_front()
    }

    pub fn take_draft(&self) -> String {
        self.inner
            .lock()
            .ok()
            .map(|mut g| std::mem::take(&mut g.draft))
            .unwrap_or_default()
    }

    pub fn peek_draft(&self) -> String {
        self.inner
            .lock()
            .ok()
            .map(|g| g.draft.clone())
            .unwrap_or_default()
    }

    pub fn queued_count(&self) -> usize {
        self.inner.lock().map(|g| g.queued.len()).unwrap_or(0)
    }

    pub fn steer_count(&self) -> usize {
        self.inner.lock().map(|g| g.steer.len()).unwrap_or(0)
    }

    pub fn clear_all(&self) {
        if let Ok(mut g) = self.inner.lock() {
            g.draft.clear();
            g.queued.clear();
            g.steer.clear();
        }
    }

    /// Compact badge rendered in the live status bar while busy.
    #[allow(dead_code)]
    pub fn status_badge(&self) -> String {
        let Ok(g) = self.inner.lock() else {
            return String::new();
        };
        let mut parts = Vec::new();
        if !g.steer.is_empty() {
            parts.push(format!("steer:{}", g.steer.len()));
        }
        if !g.queued.is_empty() {
            parts.push(format!("queued:{}", g.queued.len()));
        }
        if !g.draft.is_empty() {
            let preview: String = if g.draft.chars().count() <= 24 {
                g.draft.clone()
            } else {
                let tail: String = g
                    .draft
                    .chars()
                    .rev()
                    .take(23)
                    .collect::<String>()
                    .chars()
                    .rev()
                    .collect();
                format!("…{tail}")
            };
            parts.push(format!("typing:\"{preview}\""));
        }
        parts.join(" · ")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn queue_recall_edit_and_alt_m_steer_work() {
        let ta = TypeaheadQueue::new();
        for ch in "check tests\n".chars() {
            ta.feed_char(ch);
        }
        assert_eq!(ta.queued_count(), 1);
        assert_eq!(ta.recall_last_queued().as_deref(), Some("check tests"));
        assert_eq!(ta.queued_count(), 0);
        assert_eq!(ta.peek_draft(), "check tests");
        // Backspace 1 char and append "!"
        ta.feed_char('\x7f');
        ta.feed_char('!');
        assert_eq!(ta.submit_steer().as_deref(), Some("check test!"));
        assert_eq!(ta.steer_count(), 1);
        assert_eq!(ta.pop_steer_all(), vec!["check test!"]);
        assert_eq!(ta.steer_count(), 0);
    }
}
