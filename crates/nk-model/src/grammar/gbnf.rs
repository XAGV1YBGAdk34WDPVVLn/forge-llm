//! Lightweight llama.cpp-compatible GBNF grammar parser & incremental byte-level stepper.
//!
//! Supports:
//! - Rule definitions: `root ::= ...`, multi-line continuations, `#` comments
//! - Alternation (`|`), sequencing, grouping `(...)`, quantifiers (`?`, `*`, `+`)
//! - String literals `"..."` with standard escapes (`\n`, `\r`, `\t`, `\"`, `\\`)
//! - Character classes `[a-z0-9_-]` and negated classes `[^"\n]`
//! - Named rule references (including recursive rules)

use std::collections::{BTreeMap, BTreeSet};

#[derive(Debug, Clone)]
enum Expr {
    Literal(Vec<u8>),
    CharClass { ranges: Vec<(u8, u8)>, negated: bool },
    RuleRef(String),
    Seq(Vec<Expr>),
    Alt(Vec<Expr>),
    Opt(Box<Expr>),
    ZeroOrMore(Box<Expr>),
    OneOrMore(Box<Expr>),
}

/// Compiled GBNF grammar.
#[derive(Debug, Clone)]
struct GbnfGrammar {
    rules: BTreeMap<String, Expr>,
}

/// Flat NFA bytecode instruction (eliminates recursion & gives compact dedupable PC states).
#[derive(Debug, Clone)]
enum Inst {
    Byte(u8),
    CharClass { ranges: Vec<(u8, u8)>, negated: bool },
    Jump(usize),
    Split(usize, usize),
    Call(usize),
    Ret,
    Accept,
}

#[derive(Debug, Clone)]
struct Program {
    insts: Vec<Inst>,
    root_pc: usize,
}

/// Incremental NFA/pushdown frontier state for GBNF constrained decoding.
#[derive(Debug, Clone)]
pub struct GbnfGrammarState {
    prog: std::sync::Arc<Program>,
    /// Active `(pc, call_stack)` threads. Bounded to prevent pathological ambiguity blowups.
    threads: Vec<(usize, Vec<usize>)>,
    accepted: bool,
}

const MAX_THREADS: usize = 256;
const MAX_STACK: usize = 32;

impl GbnfGrammarState {
    pub fn parse(src: &str) -> Result<Self, String> {
        let grammar = parse_gbnf(src)?;
        let prog = std::sync::Arc::new(compile_program(&grammar)?);
        let mut st = Self {
            prog,
            threads: Vec::new(),
            accepted: false,
        };
        st.epsilon_closure(vec![(st.prog.root_pc, Vec::new())]);
        Ok(st)
    }

    pub fn is_complete(&self) -> bool {
        self.accepted
    }

    fn epsilon_closure(&mut self, seeds: Vec<(usize, Vec<usize>)>) {
        let mut work = seeds;
        let mut visited: BTreeSet<(usize, Vec<usize>)> = BTreeSet::new();
        let mut out = Vec::new();
        let mut accepted = false;

        while let Some((pc, stack)) = work.pop() {
            if out.len() >= MAX_THREADS {
                break;
            }
            if !visited.insert((pc, stack.clone())) {
                continue;
            }
            match &self.prog.insts[pc] {
                Inst::Byte(_) | Inst::CharClass { .. } => {
                    out.push((pc, stack));
                }
                Inst::Jump(target) => {
                    work.push((*target, stack));
                }
                Inst::Split(a, b) => {
                    work.push((*b, stack.clone()));
                    work.push((*a, stack));
                }
                Inst::Call(target) => {
                    if stack.len() < MAX_STACK {
                        let mut next_stack = stack;
                        next_stack.push(pc + 1);
                        work.push((*target, next_stack));
                    }
                }
                Inst::Ret => {
                    let mut next_stack = stack;
                    if let Some(ret_pc) = next_stack.pop() {
                        work.push((ret_pc, next_stack));
                    } else {
                        accepted = true;
                    }
                }
                Inst::Accept => {
                    accepted = true;
                }
            }
        }
        self.threads = out;
        self.accepted = accepted;
    }

    pub fn step_byte(&mut self, b: u8) -> bool {
        let mut next_seeds = Vec::new();
        for (pc, stack) in &self.threads {
            let matched = match &self.prog.insts[*pc] {
                Inst::Byte(expected) => *expected == b,
                Inst::CharClass { ranges, negated } => {
                    let in_any = ranges.iter().any(|&(lo, hi)| b >= lo && b <= hi);
                    if *negated { !in_any } else { in_any }
                }
                _ => false,
            };
            if matched {
                next_seeds.push((pc + 1, stack.clone()));
            }
        }
        if next_seeds.is_empty() {
            return false;
        }
        self.epsilon_closure(next_seeds);
        true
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
}

fn compile_program(g: &GbnfGrammar) -> Result<Program, String> {
    if !g.rules.contains_key("root") {
        return Err("GBNF grammar must define a `root` rule".into());
    }
    let mut insts = Vec::new();
    let mut rule_addrs: BTreeMap<String, usize> = BTreeMap::new();
    let mut call_patches: Vec<(usize, String)> = Vec::new();

    // Reserve entry stub: Call(root), Accept
    insts.push(Inst::Call(0));
    insts.push(Inst::Accept);

    for (name, expr) in &g.rules {
        let addr = insts.len();
        rule_addrs.insert(name.clone(), addr);
        emit_expr(expr, &mut insts, &mut call_patches);
        insts.push(Inst::Ret);
    }

    let root_addr = *rule_addrs.get("root").unwrap();
    insts[0] = Inst::Call(root_addr);

    for (idx, name) in call_patches {
        let target = *rule_addrs
            .get(&name)
            .ok_or_else(|| format!("undefined GBNF rule: {name}"))?;
        insts[idx] = Inst::Call(target);
    }

    Ok(Program { insts, root_pc: 0 })
}

fn emit_expr(expr: &Expr, insts: &mut Vec<Inst>, patches: &mut Vec<(usize, String)>) {
    match expr {
        Expr::Literal(bytes) => {
            for &b in bytes {
                insts.push(Inst::Byte(b));
            }
        }
        Expr::CharClass { ranges, negated } => {
            insts.push(Inst::CharClass {
                ranges: ranges.clone(),
                negated: *negated,
            });
        }
        Expr::RuleRef(name) => {
            let idx = insts.len();
            insts.push(Inst::Call(0));
            patches.push((idx, name.clone()));
        }
        Expr::Seq(items) => {
            for it in items {
                emit_expr(it, insts, patches);
            }
        }
        Expr::Alt(alts) => {
            if alts.is_empty() {
                return;
            }
            if alts.len() == 1 {
                emit_expr(&alts[0], insts, patches);
                return;
            }
            let mut end_jumps = Vec::new();
            for (i, alt) in alts.iter().enumerate() {
                if i + 1 < alts.len() {
                    let split_idx = insts.len();
                    insts.push(Inst::Split(split_idx + 1, 0));
                    emit_expr(alt, insts, patches);
                    let jmp_idx = insts.len();
                    insts.push(Inst::Jump(0));
                    end_jumps.push(jmp_idx);
                    let next_alt = insts.len();
                    insts[split_idx] = Inst::Split(split_idx + 1, next_alt);
                } else {
                    emit_expr(alt, insts, patches);
                }
            }
            let end = insts.len();
            for j in end_jumps {
                insts[j] = Inst::Jump(end);
            }
        }
        Expr::Opt(inner) => {
            let split_idx = insts.len();
            insts.push(Inst::Split(split_idx + 1, 0));
            emit_expr(inner, insts, patches);
            let end = insts.len();
            insts[split_idx] = Inst::Split(split_idx + 1, end);
        }
        Expr::ZeroOrMore(inner) => {
            let loop_start = insts.len();
            insts.push(Inst::Split(loop_start + 1, 0));
            emit_expr(inner, insts, patches);
            insts.push(Inst::Jump(loop_start));
            let end = insts.len();
            insts[loop_start] = Inst::Split(loop_start + 1, end);
        }
        Expr::OneOrMore(inner) => {
            let start = insts.len();
            emit_expr(inner, insts, patches);
            let split_idx = insts.len();
            insts.push(Inst::Split(start, split_idx + 1));
        }
    }
}

struct Parser<'a> {
    src: &'a [u8],
    pos: usize,
}

impl<'a> Parser<'a> {
    fn new(s: &'a str) -> Self {
        Self { src: s.as_bytes(), pos: 0 }
    }

    fn peek(&self) -> Option<u8> {
        self.src.get(self.pos).copied()
    }

    fn skip_ws_and_comments(&mut self) {
        while let Some(b) = self.peek() {
            if matches!(b, b' ' | b'\t' | b'\r' | b'\n') {
                self.pos += 1;
            } else if b == b'#' {
                while let Some(c) = self.peek() {
                    self.pos += 1;
                    if c == b'\n' {
                        break;
                    }
                }
            } else {
                break;
            }
        }
    }

    fn skip_inline_ws(&mut self) {
        while let Some(b) = self.peek() {
            if matches!(b, b' ' | b'\t') {
                self.pos += 1;
            } else {
                break;
            }
        }
    }

    fn parse_ident(&mut self) -> Option<String> {
        let start = self.pos;
        while let Some(b) = self.peek() {
            if b.is_ascii_alphanumeric() || b == b'-' || b == b'_' {
                self.pos += 1;
            } else {
                break;
            }
        }
        if self.pos > start {
            Some(String::from_utf8_lossy(&self.src[start..self.pos]).to_string())
        } else {
            None
        }
    }

    fn starts_new_rule(&self) -> bool {
        let mut p = self.pos;
        while p < self.src.len() && matches!(self.src[p], b' ' | b'\t' | b'\r' | b'\n') {
            p += 1;
        }
        let start = p;
        while p < self.src.len() && (self.src[p].is_ascii_alphanumeric() || self.src[p] == b'-' || self.src[p] == b'_') {
            p += 1;
        }
        if p == start {
            return false;
        }
        while p < self.src.len() && matches!(self.src[p], b' ' | b'\t') {
            p += 1;
        }
        self.src.get(p..p + 3) == Some(b"::=")
    }

    fn parse_alt(&mut self, in_group: bool) -> Result<Expr, String> {
        let mut alts = vec![self.parse_seq(in_group)?];
        loop {
            if in_group {
                self.skip_ws_and_comments();
            } else {
                self.skip_inline_ws();
            }
            if self.peek() == Some(b'|') {
                self.pos += 1;
                if in_group {
                    self.skip_ws_and_comments();
                } else {
                    self.skip_inline_ws();
                }
                alts.push(self.parse_seq(in_group)?);
            } else {
                break;
            }
        }
        Ok(if alts.len() == 1 { alts.pop().unwrap() } else { Expr::Alt(alts) })
    }

    fn parse_seq(&mut self, in_group: bool) -> Result<Expr, String> {
        let mut items = Vec::new();
        loop {
            if in_group {
                self.skip_ws_and_comments();
            } else {
                self.skip_inline_ws();
                if matches!(self.peek(), Some(b'\n' | b'\r' | b'#')) {
                    let saved = self.pos;
                    self.skip_ws_and_comments();
                    if self.peek().is_none() || self.starts_new_rule() {
                        break;
                    }
                    if self.peek() == Some(b'|') {
                        break;
                    }
                    let _ = saved;
                }
            }
            match self.peek() {
                None | Some(b'|') | Some(b')') => break,
                _ => {
                    let mut atom = self.parse_atom()?;
                    match self.peek() {
                        Some(b'?') => {
                            self.pos += 1;
                            atom = Expr::Opt(Box::new(atom));
                        }
                        Some(b'*') => {
                            self.pos += 1;
                            atom = Expr::ZeroOrMore(Box::new(atom));
                        }
                        Some(b'+') => {
                            self.pos += 1;
                            atom = Expr::OneOrMore(Box::new(atom));
                        }
                        _ => {}
                    }
                    items.push(atom);
                }
            }
        }
        Ok(if items.len() == 1 { items.pop().unwrap() } else { Expr::Seq(items) })
    }

    fn parse_escape(&mut self) -> Result<u8, String> {
        let Some(b) = self.peek() else {
            return Err("unexpected EOF in GBNF escape".into());
        };
        self.pos += 1;
        Ok(match b {
            b'n' => b'\n',
            b'r' => b'\r',
            b't' => b'\t',
            other => other,
        })
    }

    fn parse_atom(&mut self) -> Result<Expr, String> {
        match self.peek() {
            Some(b'"') => {
                self.pos += 1;
                let mut bytes = Vec::new();
                while let Some(b) = self.peek() {
                    self.pos += 1;
                    if b == b'"' {
                        return Ok(Expr::Literal(bytes));
                    }
                    if b == b'\\' {
                        bytes.push(self.parse_escape()?);
                    } else {
                        bytes.push(b);
                    }
                }
                Err("unterminated string literal in GBNF".into())
            }
            Some(b'[') => {
                self.pos += 1;
                let negated = if self.peek() == Some(b'^') {
                    self.pos += 1;
                    true
                } else {
                    false
                };
                let mut ranges = Vec::new();
                while let Some(b) = self.peek() {
                    if b == b']' {
                        self.pos += 1;
                        return Ok(Expr::CharClass { ranges, negated });
                    }
                    self.pos += 1;
                    let lo = if b == b'\\' { self.parse_escape()? } else { b };
                    if self.peek() == Some(b'-') && self.src.get(self.pos + 1) != Some(&b']') {
                        self.pos += 1;
                        let Some(hi_raw) = self.peek() else {
                            return Err("unterminated char range in GBNF".into());
                        };
                        self.pos += 1;
                        let hi = if hi_raw == b'\\' { self.parse_escape()? } else { hi_raw };
                        ranges.push((lo, hi));
                    } else {
                        ranges.push((lo, lo));
                    }
                }
                Err("unterminated char class in GBNF".into())
            }
            Some(b'(') => {
                self.pos += 1;
                let inner = self.parse_alt(true)?;
                self.skip_ws_and_comments();
                if self.peek() != Some(b')') {
                    return Err("expected ')' in GBNF".into());
                }
                self.pos += 1;
                Ok(inner)
            }
            _ => {
                let name = self
                    .parse_ident()
                    .ok_or_else(|| format!("unexpected char at byte {} in GBNF", self.pos))?;
                Ok(Expr::RuleRef(name))
            }
        }
    }
}

fn parse_gbnf(src: &str) -> Result<GbnfGrammar, String> {
    let mut p = Parser::new(src);
    let mut rules = BTreeMap::new();
    loop {
        p.skip_ws_and_comments();
        if p.peek().is_none() {
            break;
        }
        let name = p
            .parse_ident()
            .ok_or_else(|| format!("expected rule name at byte {}", p.pos))?;
        p.skip_inline_ws();
        if p.src.get(p.pos..p.pos + 3) != Some(b"::=") {
            return Err(format!("expected `::=` after rule `{name}`"));
        }
        p.pos += 3;
        let expr = p.parse_alt(false)?;
        rules.insert(name, expr);
    }
    Ok(GbnfGrammar { rules })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gbnf_accepts_and_rejects_custom_grammar() {
        let src = r#"
            # Simple key=value list
            root ::= pair ("," pair)*
            pair ::= key "=" val
            key  ::= [a-z]+
            val  ::= [0-9]+ | "yes" | "no"
        "#;
        let mut g = GbnfGrammarState::parse(src).unwrap();
        assert!(g.feed_str("foo=123,bar=yes"));
        assert!(g.is_complete());
        assert!(g.feed_str(","));
        assert!(!g.is_complete());
        let g0 = GbnfGrammarState::parse(src).unwrap();
        assert!(!g0.can_advance("FOO=1"));
        assert!(!g0.can_advance("foo=maybe"));
        assert!(g0.can_advance("a=0,b=no"));
    }

    #[test]
    fn gbnf_handles_negated_char_class_nullable_loops_and_errors() {
        // Negated char class for quoted strings
        let mut qs = GbnfGrammarState::parse(r#"root ::= "\"" [^"\n]* "\"" "#).unwrap();
        assert!(qs.feed_str("\"hello world\""));
        assert!(qs.is_complete());
        let qs0 = GbnfGrammarState::parse(r#"root ::= "\"" [^"\n]* "\"" "#).unwrap();
        assert!(!qs0.can_advance("\"bad\nline\""));

        // Nullable star inside star must terminate cleanly without infinite epsilon loop
        let mut nl = GbnfGrammarState::parse(r#"root ::= ("a"*)*"#).unwrap();
        assert!(nl.is_complete());
        assert!(nl.feed_str("aaa"));
        assert!(nl.is_complete());

        // Malformed grammars fail cleanly with Err
        assert!(GbnfGrammarState::parse("foo ::= \"x\"").is_err());
        assert!(GbnfGrammarState::parse("root ::= missing_rule").is_err());
        assert!(GbnfGrammarState::parse("root ::= \"unterminated").is_err());
    }
}
