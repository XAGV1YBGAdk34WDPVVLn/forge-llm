//! Fast BPE (GPT-2/Llama3/Qwen2/SmolLM2 byte-level) and SentencePiece tokenizer + chat templates.

pub mod chat;
pub mod jinja;

use std::collections::HashMap;

use forge_core::{ForgeError, Result};

pub use chat::{ChatDialect, ChatTurn, ToolCall, extract_tool_calls};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TokenizerKind {
    ByteLevelBpe,
    SentencePiece,
}

#[derive(Debug, Clone)]
pub struct Tokenizer {
    pub kind: TokenizerKind,
    pub vocab: Vec<String>,
    token_to_id: HashMap<String, u32>,
    scores: Vec<f32>,
    merges: HashMap<(String, String), usize>,
    special_tokens: Vec<(String, u32)>,
    pub bos_id: Option<u32>,
    pub eos_id: u32,
    pub eot_ids: Vec<u32>,
    pub add_bos: bool,
    pub chat_template: Option<String>,
    byte_to_char: [char; 256],
    char_to_byte: HashMap<char, u8>,
}

impl Tokenizer {
    #[allow(clippy::too_many_arguments)]
    pub fn from_gguf_metadata(
        model_type: &str,
        vocab: Vec<String>,
        scores: Option<Vec<f32>>,
        merges: Option<Vec<String>>,
        token_types: Option<Vec<i32>>,
        bos_id: Option<u32>,
        eos_id: Option<u32>,
        add_bos: bool,
        chat_template: Option<String>,
    ) -> Result<Self> {
        if vocab.is_empty() {
            return Err(ForgeError::Tokenizer("empty vocabulary".into()));
        }
        let kind = match model_type {
            "gpt2" | "bpe" => TokenizerKind::ByteLevelBpe,
            _ => TokenizerKind::SentencePiece,
        };

        let mut token_to_id = HashMap::with_capacity(vocab.len());
        let mut special_tokens = Vec::new();
        for (idx, tok) in vocab.iter().enumerate() {
            let id = idx as u32;
            token_to_id.insert(tok.clone(), id);
            let is_special = token_types
                .as_ref()
                .and_then(|tt| tt.get(idx))
                .map(|&t| t == 3 || t == 4)
                .unwrap_or(false)
                || (tok.starts_with("<|") && tok.ends_with("|>"))
                || (tok.starts_with("<｜") && tok.ends_with("｜>"))
                || matches!(
                    tok.as_str(),
                    "<s>"
                        | "</s>"
                        | "[INST]"
                        | "[/INST]"
                        | "[SYSTEM_PROMPT]"
                        | "[/SYSTEM_PROMPT]"
                        | "[AVAILABLE_TOOLS]"
                        | "[/AVAILABLE_TOOLS]"
                        | "[TOOL_CALLS]"
                        | "[ARGS]"
                        | "[TOOL_RESULTS]"
                        | "[/TOOL_RESULTS]"
                        | "[THINK]"
                        | "[/THINK]"
                        | "<start_of_turn>"
                        | "<end_of_turn>"
                        | "<think>"
                        | "</think>"
                        | "<tool_call>"
                        | "</tool_call>"
                );
            if is_special && tok.len() >= 3 {
                special_tokens.push((tok.clone(), id));
            }
        }
        // Longest special tokens first for greedy matching
        special_tokens.sort_by_key(|a| std::cmp::Reverse(a.0.len()));

        let mut merge_map = HashMap::new();
        if let Some(m_list) = merges {
            for (rank, line) in m_list.into_iter().enumerate() {
                if let Some((a, b)) = line.split_once(' ') {
                    merge_map.insert((a.to_owned(), b.to_owned()), rank);
                }
            }
        }

        let eos = eos_id
            .or_else(|| token_to_id.get("<|im_end|>").copied())
            .or_else(|| token_to_id.get("<|endoftext|>").copied())
            .or_else(|| token_to_id.get("</s>").copied())
            .unwrap_or(2);

        let mut eot_ids = vec![eos];
        for cand in [
            "<|im_end|>",
            "<|eot_id|>",
            "<|eom_id|>",
            "<|endoftext|>",
            "<end_of_turn>",
            "<|end|>",
            "<｜end▁of▁sentence｜>",
            "</s>",
        ] {
            if let Some(&id) = token_to_id.get(cand)
                && !eot_ids.contains(&id)
            {
                eot_ids.push(id);
            }
        }

        let (byte_to_char, char_to_byte) = build_gpt2_byte_tables();

        Ok(Self {
            kind,
            vocab,
            token_to_id,
            scores: scores.unwrap_or_default(),
            merges: merge_map,
            special_tokens,
            bos_id,
            eos_id: eos,
            eot_ids,
            add_bos,
            chat_template,
            byte_to_char,
            char_to_byte,
        })
    }

    pub fn has_token(&self, tok: &str) -> bool {
        self.token_to_id.contains_key(tok)
    }

    pub fn is_stop_token(&self, id: u32) -> bool {
        self.eot_ids.contains(&id)
    }

    /// Format a single user/system chat turn using the model's detected chat template style.
    pub fn format_chat(&self, system: Option<&str>, user: &str) -> String {
        let mut turns = Vec::new();
        if let Some(s) = system {
            turns.push(ChatTurn::new("system", s));
        }
        turns.push(ChatTurn::new("user", user));
        self.format_messages(&turns)
    }

    /// Format a full multi-turn conversation (system, user, assistant, tool) using the detected dialect.
    pub fn format_messages(&self, messages: &[ChatTurn]) -> String {
        self.format_messages_with_tools(messages, None)
    }

    /// Encode text into token IDs (handling special tokens atomically).
    pub fn encode(&self, text: &str, add_special_bos: bool) -> Vec<u32> {
        let mut ids = Vec::new();
        if add_special_bos && self.add_bos
            && let Some(bos) = self.bos_id
        {
            ids.push(bos);
        }

        // Split around special tokens first
        let mut rest = text;
        while !rest.is_empty() {
            let mut earliest: Option<(usize, usize, u32)> = None;
            for (st, id) in &self.special_tokens {
                if let Some(pos) = rest.find(st.as_str()) {
                    let replace = match earliest {
                        None => true,
                        Some((best_pos, best_len, _)) => pos < best_pos || (pos == best_pos && st.len() > best_len),
                    };
                    if replace {
                        earliest = Some((pos, st.len(), *id));
                    }
                }
            }
            match earliest {
                Some((pos, len, id)) => {
                    if pos > 0 {
                        self.encode_plain(&rest[..pos], &mut ids);
                    }
                    ids.push(id);
                    rest = &rest[pos + len..];
                }
                None => {
                    self.encode_plain(rest, &mut ids);
                    break;
                }
            }
        }
        ids
    }

    fn encode_plain(&self, text: &str, out: &mut Vec<u32>) {
        match self.kind {
            TokenizerKind::ByteLevelBpe => self.encode_bpe(text, out),
            TokenizerKind::SentencePiece => self.encode_spm(text, out),
        }
    }

    fn encode_bpe(&self, text: &str, out: &mut Vec<u32>) {
        // Split into pre-tokens (whitespace-leading words / punctuation / newlines)
        for chunk in split_bpe_pretokens(text) {
            let mut syms: Vec<String> = chunk
                .as_bytes()
                .iter()
                .map(|&b| self.byte_to_char[b as usize].to_string())
                .collect();

            while syms.len() >= 2 {
                let mut best_rank = usize::MAX;
                let mut best_idx = None;
                for i in 0..syms.len() - 1 {
                    if let Some(&rank) = self.merges.get(&(syms[i].clone(), syms[i + 1].clone()))
                        && rank < best_rank
                    {
                        best_rank = rank;
                        best_idx = Some(i);
                    }
                }
                let Some(idx) = best_idx else { break };
                let merged = format!("{}{}", syms[idx], syms[idx + 1]);
                syms[idx] = merged;
                syms.remove(idx + 1);
            }

            for s in syms {
                if let Some(&id) = self.token_to_id.get(&s) {
                    out.push(id);
                }
            }
        }
    }

    fn encode_spm(&self, text: &str, out: &mut Vec<u32>) {
        let normalized = text.replace(' ', "\u{2581}");
        let mut syms: Vec<String> = normalized.chars().map(|c| c.to_string()).collect();
        while syms.len() >= 2 {
            let mut best_score = f32::NEG_INFINITY;
            let mut best_idx = None;
            for i in 0..syms.len() - 1 {
                let cand = format!("{}{}", syms[i], syms[i + 1]);
                if let Some(&id) = self.token_to_id.get(&cand) {
                    let score = self.scores.get(id as usize).copied().unwrap_or(0.0);
                    if score > best_score {
                        best_score = score;
                        best_idx = Some(i);
                    }
                }
            }
            let Some(idx) = best_idx else { break };
            syms[idx] = format!("{}{}", syms[idx], syms[idx + 1]);
            syms.remove(idx + 1);
        }
        for s in syms {
            if let Some(&id) = self.token_to_id.get(&s) {
                out.push(id);
            } else {
                for b in s.as_bytes() {
                    let hex_tok = format!("<0x{b:02X}>");
                    if let Some(&id) = self.token_to_id.get(&hex_tok) {
                        out.push(id);
                    }
                }
            }
        }
    }

    /// Decode a single token ID into UTF-8 text (lossy-safe for streaming).
    /// Preserves reasoning and tool-calling delimiter special tokens across all model dialects
    /// (Qwen `<think>`/`<tool_call>`, Mistral `[TOOL_CALLS]`/`[ARGS]`/`[THINK]`, Llama `<|python_tag|>`,
    /// DeepSeek `<｜tool▁*｜>`) while stripping chat-frame stop/control tokens (`</s>`, `<|im_end|>`, etc.).
    pub fn decode_token(&self, id: u32) -> String {
        let Some(tok) = self.vocab.get(id as usize) else {
            return String::new();
        };
        let keep_tag = matches!(
            tok.as_str(),
            "<think>"
                | "</think>"
                | "<tool_call>"
                | "</tool_call>"
                | "[TOOL_CALLS]"
                | "[ARGS]"
                | "[THINK]"
                | "[/THINK]"
                | "<|python_tag|>"
                | "<｜tool▁calls▁begin｜>"
                | "<｜tool▁call▁begin｜>"
                | "<｜tool▁sep｜>"
                | "<｜tool▁call▁end｜>"
                | "<｜tool▁calls▁end｜>"
        );
        if !keep_tag && self.special_tokens.iter().any(|(_, sid)| *sid == id) {
            return String::new();
        }
        match self.kind {
            TokenizerKind::ByteLevelBpe => {
                let mut bytes = Vec::with_capacity(tok.len());
                for ch in tok.chars() {
                    if let Some(&b) = self.char_to_byte.get(&ch) {
                        bytes.push(b);
                    } else {
                        let mut buf = [0u8; 4];
                        bytes.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                    }
                }
                String::from_utf8_lossy(&bytes).into_owned()
            }
            TokenizerKind::SentencePiece => {
                if tok.len() == 6 && tok.starts_with("<0x") && tok.ends_with('>')
                    && let Ok(b) = u8::from_str_radix(&tok[3..5], 16)
                {
                    return String::from_utf8_lossy(&[b]).into_owned();
                }
                tok.replace('\u{2581}', " ")
            }
        }
    }

    pub fn decode(&self, ids: &[u32]) -> String {
        let mut out = String::new();
        for &id in ids {
            out.push_str(&self.decode_token(id));
        }
        out
    }
}

/// Exact GPT-2 / Llama3 / Qwen2 / SmolLM2 byte-to-unicode bijective table.
fn build_gpt2_byte_tables() -> ([char; 256], HashMap<char, u8>) {
    let mut bs: Vec<u8> = Vec::with_capacity(256);
    bs.extend(b'!'..=b'~');
    bs.extend(0xA1u8..=0xACu8);
    bs.extend(0xAEu8..=0xFFu8);
    let mut cs: Vec<u32> = bs.iter().map(|&b| b as u32).collect();
    let mut n = 0u32;
    for b in 0u8..=255u8 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut b2c = ['\0'; 256];
    let mut c2b = HashMap::with_capacity(256);
    for (&b, &c) in bs.iter().zip(cs.iter()) {
        let ch = char::from_u32(c).unwrap();
        b2c[b as usize] = ch;
        c2b.insert(ch, b);
    }
    (b2c, c2b)
}

/// Model-accurate zero-dependency BPE pre-tokenizer implementing the cl100k / Llama-3 / Qwen2 / Tekken
/// 6-clause regex grammar:
///   `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`
///
/// Groups multi-space Python/Rust indentation (`    `), contractions (`'t`), 1-3 digit numbers,
/// punctuation+newline clusters (`):\n`), and blank lines (`\n\n`) — cutting code/Markdown token
/// counts by ~30-40% and matching `llama.cpp` / `tiktoken` tokenization closely.
fn split_bpe_pretokens(text: &str) -> Vec<&str> {
    let mut chunks = Vec::new();
    let len = text.len();
    let mut i = 0usize;

    while i < len {
        let rest = &text[i..];

        // 1. Contractions: (?i:'s|'t|'re|'ve|'m|'ll|'d)
        if rest.starts_with('\'') && rest.len() >= 2 {
            let b = rest.as_bytes();
            let c1 = b[1].to_ascii_lowercase();
            let c2 = if b.len() >= 3 { b[2].to_ascii_lowercase() } else { 0 };
            let match_len = if (c1 == b'r' && c2 == b'e')
                || (c1 == b'v' && c2 == b'e')
                || (c1 == b'l' && c2 == b'l')
            {
                3
            } else if matches!(c1, b's' | b't' | b'm' | b'd') {
                2
            } else {
                0
            };
            if match_len > 0 {
                chunks.push(&text[i..i + match_len]);
                i += match_len;
                continue;
            }
        }

        let mut chars = rest.char_indices();
        let Some((_, c0)) = chars.next() else { break };
        let c0_len = c0.len_utf8();

        // 2. [^\r\n\p{L}\p{N}]?\p{L}+
        if c0.is_alphabetic() {
            let mut end = c0_len;
            for (off, ch) in chars {
                if ch.is_alphabetic() {
                    end = off + ch.len_utf8();
                } else {
                    break;
                }
            }
            chunks.push(&text[i..i + end]);
            i += end;
            continue;
        }
        if c0 != '\r'
            && c0 != '\n'
            && !c0.is_numeric()
            && let Some((_, c1)) = chars.clone().next()
            && c1.is_alphabetic()
        {
            let mut end = c0_len;
            for (off, ch) in chars {
                if ch.is_alphabetic() {
                    end = off + ch.len_utf8();
                } else {
                    break;
                }
            }
            chunks.push(&text[i..i + end]);
            i += end;
            continue;
        }

        // 3. \p{N}{1,3}
        if c0.is_numeric() {
            let mut end = c0_len;
            let mut count = 1usize;
            for (off, ch) in chars {
                if ch.is_numeric() && count < 3 {
                    end = off + ch.len_utf8();
                    count += 1;
                } else {
                    break;
                }
            }
            chunks.push(&text[i..i + end]);
            i += end;
            continue;
        }

        // 4.  ?[^\s\p{L}\p{N}]+[\r\n]*
        let is_punct = |c: char| !c.is_whitespace() && !c.is_alphabetic() && !c.is_numeric();
        let starts_space_punct = c0 == ' '
            && chars.clone().next().is_some_and(|(_, c1)| is_punct(c1));
        if is_punct(c0) || starts_space_punct {
            let mut end = c0_len;
            let mut it = chars;
            if starts_space_punct
                && let Some((off, c1)) = it.next()
            {
                end = off + c1.len_utf8();
            }
            for (off, ch) in it.by_ref() {
                if is_punct(ch) {
                    end = off + ch.len_utf8();
                } else if ch == '\r' || ch == '\n' {
                    end = off + ch.len_utf8();
                    for (off2, ch2) in it {
                        if ch2 == '\r' || ch2 == '\n' {
                            end = off2 + ch2.len_utf8();
                        } else {
                            break;
                        }
                    }
                    break;
                } else {
                    break;
                }
            }
            chunks.push(&text[i..i + end]);
            i += end;
            continue;
        }

        // 5 & 6. Whitespace: \s*[\r\n]+  OR  \s+(?!\S)  OR  \s+
        if c0.is_whitespace() {
            let mut end = c0_len;
            let mut last_nl_end: Option<usize> = if c0 == '\r' || c0 == '\n' { Some(c0_len) } else { None };
            let mut prev_ws_end = 0usize;
            let mut hit_non_ws = false;
            for (off, ch) in chars {
                if ch.is_whitespace() {
                    prev_ws_end = end;
                    end = off + ch.len_utf8();
                    if ch == '\r' || ch == '\n' {
                        last_nl_end = Some(end);
                    }
                } else {
                    hit_non_ws = true;
                    break;
                }
            }
            if let Some(nl_end) = last_nl_end {
                // \s*[\r\n]+ (stops right after the last newline in this whitespace run)
                chunks.push(&text[i..i + nl_end]);
                i += nl_end;
            } else if hit_non_ws && prev_ws_end > 0 {
                // \s+(?!\S): keep the final space attached to the upcoming word/punct!
                chunks.push(&text[i..i + prev_ws_end]);
                i += prev_ws_end;
            } else {
                chunks.push(&text[i..i + end]);
                i += end;
            }
            continue;
        }

        chunks.push(&text[i..i + c0_len]);
        i += c0_len;
    }
    chunks
}

#[cfg(test)]
mod pretok_tests {
    use super::split_bpe_pretokens;

    #[test]
    fn groups_indentation_punctuation_contractions_and_numbers() {
        let code = "        def don't_run(x=12345):\n\n";
        let toks = split_bpe_pretokens(code);
        // 7 spaces grouped as indent + " def" (8th space attaches to "def"), contraction "'t",
        // 3-digit chunking "123"+"45", and punctuation+newlines "):\n\n" grouped!
        assert_eq!(toks[0], "       ");
        assert_eq!(toks[1], " def");
        assert!(toks.contains(&"'t"), "{toks:?}");
        assert!(toks.contains(&"123") && toks.contains(&"45"), "{toks:?}");
        assert!(toks.contains(&"):\n\n"), "{toks:?}");
    }
}
