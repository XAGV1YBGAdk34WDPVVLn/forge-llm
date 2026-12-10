//! Zero-dependency incremental RFC 8259 JSON grammar state machine for constrained sampling.

use nk_tokenizer::Tokenizer;

#[derive(Debug, Clone, PartialEq, Eq)]
enum Container {
    ObjectExpectKeyOrEnd,
    ObjectExpectColon,
    ObjectExpectValue,
    ObjectExpectCommaOrEnd,
    ObjectExpectKey,
    ArrayExpectValueOrEnd,
    ArrayExpectCommaOrEnd,
    ArrayExpectValue,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum LexState {
    Ready,
    InString { escape: bool, unicode_rem: u8 },
    InNumber { has_dot: bool, has_exp: bool, need_digit: bool },
    InLiteral { target: &'static [u8], pos: usize },
    Done,
}

/// Incremental byte-level RFC 8259 JSON grammar state machine.
#[derive(Debug, Clone)]
pub struct JsonGrammarState {
    stack: Vec<Container>,
    lex: LexState,
    started: bool,
}

impl Default for JsonGrammarState {
    fn default() -> Self {
        Self::new()
    }
}

impl JsonGrammarState {
    pub fn new() -> Self {
        Self {
            stack: Vec::with_capacity(16),
            lex: LexState::Ready,
            started: false,
        }
    }

    #[inline]
    pub fn is_complete(&self) -> bool {
        self.stack.is_empty()
            && matches!(
                self.lex,
                LexState::Done | LexState::InNumber { need_digit: false, .. }
            )
    }

    fn finish_value(&mut self) {
        if let Some(top) = self.stack.last_mut() {
            match top {
                Container::ObjectExpectKeyOrEnd | Container::ObjectExpectKey => {
                    *top = Container::ObjectExpectColon;
                    self.lex = LexState::Ready;
                }
                Container::ObjectExpectValue => {
                    *top = Container::ObjectExpectCommaOrEnd;
                    self.lex = LexState::Ready;
                }
                Container::ArrayExpectValueOrEnd | Container::ArrayExpectValue => {
                    *top = Container::ArrayExpectCommaOrEnd;
                    self.lex = LexState::Ready;
                }
                _ => {
                    self.lex = LexState::Ready;
                }
            }
        } else {
            self.lex = LexState::Done;
        }
    }

    pub fn step_byte(&mut self, b: u8) -> bool {
        match self.lex.clone() {
            LexState::InString { escape, unicode_rem } => {
                if unicode_rem > 0 {
                    if !b.is_ascii_hexdigit() {
                        return false;
                    }
                    self.lex = LexState::InString {
                        escape: false,
                        unicode_rem: unicode_rem - 1,
                    };
                    return true;
                }
                if escape {
                    if b == b'u' {
                        self.lex = LexState::InString { escape: false, unicode_rem: 4 };
                        return true;
                    }
                    if matches!(b, b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't') {
                        self.lex = LexState::InString { escape: false, unicode_rem: 0 };
                        return true;
                    }
                    return false;
                }
                if b == b'\\' {
                    self.lex = LexState::InString { escape: true, unicode_rem: 0 };
                    return true;
                }
                if b == b'"' {
                    self.finish_value();
                    return true;
                }
                if b < 0x20 {
                    return false;
                }
                return true;
            }
            LexState::InLiteral { target, pos } => {
                if pos < target.len() && b == target[pos] {
                    if pos + 1 == target.len() {
                        self.finish_value();
                    } else {
                        self.lex = LexState::InLiteral { target, pos: pos + 1 };
                    }
                    return true;
                }
                return false;
            }
            LexState::InNumber { has_dot, has_exp, need_digit } => {
                if b.is_ascii_digit() {
                    self.lex = LexState::InNumber { has_dot, has_exp, need_digit: false };
                    return true;
                }
                if !need_digit && !has_dot && !has_exp && b == b'.' {
                    self.lex = LexState::InNumber { has_dot: true, has_exp, need_digit: true };
                    return true;
                }
                if !need_digit && !has_exp && (b == b'e' || b == b'E') {
                    self.lex = LexState::InNumber { has_dot, has_exp: true, need_digit: true };
                    return true;
                }
                if need_digit && has_exp && (b == b'+' || b == b'-') {
                    return true;
                }
                if need_digit {
                    return false;
                }
                self.finish_value();
            }
            LexState::Done => {
                return matches!(b, b' ' | b'\t' | b'\r' | b'\n');
            }
            LexState::Ready => {}
        }

        if matches!(b, b' ' | b'\t' | b'\r' | b'\n') {
            return true;
        }
        if self.lex == LexState::Done {
            return false;
        }

        match self.stack.last().cloned() {
            None => {
                if self.started {
                    return false;
                }
                self.started = true;
                self.start_value(b)
            }
            Some(Container::ObjectExpectKeyOrEnd) => {
                if b == b'}' {
                    self.stack.pop();
                    self.finish_value();
                    true
                } else if b == b'"' {
                    self.lex = LexState::InString { escape: false, unicode_rem: 0 };
                    true
                } else {
                    false
                }
            }
            Some(Container::ObjectExpectKey) => {
                if b == b'"' {
                    self.lex = LexState::InString { escape: false, unicode_rem: 0 };
                    true
                } else {
                    false
                }
            }
            Some(Container::ObjectExpectColon) => {
                if b == b':' {
                    *self.stack.last_mut().unwrap() = Container::ObjectExpectValue;
                    true
                } else {
                    false
                }
            }
            Some(Container::ObjectExpectValue) => self.start_value(b),
            Some(Container::ObjectExpectCommaOrEnd) => {
                if b == b',' {
                    *self.stack.last_mut().unwrap() = Container::ObjectExpectKey;
                    true
                } else if b == b'}' {
                    self.stack.pop();
                    self.finish_value();
                    true
                } else {
                    false
                }
            }
            Some(Container::ArrayExpectValueOrEnd) => {
                if b == b']' {
                    self.stack.pop();
                    self.finish_value();
                    true
                } else {
                    self.start_value(b)
                }
            }
            Some(Container::ArrayExpectValue) => self.start_value(b),
            Some(Container::ArrayExpectCommaOrEnd) => {
                if b == b',' {
                    *self.stack.last_mut().unwrap() = Container::ArrayExpectValue;
                    true
                } else if b == b']' {
                    self.stack.pop();
                    self.finish_value();
                    true
                } else {
                    false
                }
            }
        }
    }

    fn start_value(&mut self, b: u8) -> bool {
        match b {
            b'{' => {
                self.stack.push(Container::ObjectExpectKeyOrEnd);
                true
            }
            b'[' => {
                self.stack.push(Container::ArrayExpectValueOrEnd);
                true
            }
            b'"' => {
                self.lex = LexState::InString { escape: false, unicode_rem: 0 };
                true
            }
            b'-' => {
                self.lex = LexState::InNumber { has_dot: false, has_exp: false, need_digit: true };
                true
            }
            b'0'..=b'9' => {
                self.lex = LexState::InNumber { has_dot: false, has_exp: false, need_digit: false };
                true
            }
            b't' => {
                self.lex = LexState::InLiteral { target: b"true", pos: 1 };
                true
            }
            b'f' => {
                self.lex = LexState::InLiteral { target: b"false", pos: 1 };
                true
            }
            b'n' => {
                self.lex = LexState::InLiteral { target: b"null", pos: 1 };
                true
            }
            _ => false,
        }
    }

    pub fn can_advance(&self, text: &str) -> bool {
        let mut probe = self.clone();
        for b in text.bytes() {
            if !probe.step_byte(b) {
                return false;
            }
        }
        true
    }

    pub fn feed_str(&mut self, text: &str) -> bool {
        for b in text.bytes() {
            if !self.step_byte(b) {
                return false;
            }
        }
        true
    }

    pub fn mask_logits(&self, tokenizer: &Tokenizer, logits: &mut [f32]) {
        super::GrammarState::Json(self.clone()).mask_logits(tokenizer, logits);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn accepts_complex_valid_json_incrementally() {
        let mut g = JsonGrammarState::new();
        let chunks = [
            "{\n  \"name\": ",
            "\"NulKast \\\"v2\\\"\",",
            " \"scores\": [1, -2.5e+3, true, false, null],",
            " \"nested\": {\"ok\": true}",
            "}",
        ];
        for c in chunks {
            assert!(g.can_advance(c), "should accept valid chunk: {c}");
            assert!(g.feed_str(c));
        }
        assert!(g.is_complete());
        assert!(!g.can_advance("extra"));
        assert!(g.can_advance(" \n"));
    }

    #[test]
    fn rejects_invalid_json_prefixes() {
        let g = JsonGrammarState::new();
        assert!(!g.can_advance("hello"));
        assert!(!g.can_advance("{foo: 1}"));
        assert!(!g.can_advance("[1,,2]"));
        assert!(!g.can_advance("{\"a\": truX}"));
        assert!(!g.can_advance("{\"a\": \"bad\nnewline\"}"));
    }
}
