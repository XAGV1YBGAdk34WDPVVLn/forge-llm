//! Fast BPE (GPT-2/Llama3/Qwen2/SmolLM2 byte-level) and SentencePiece tokenizer + chat templates.

use std::collections::HashMap;

use forge_core::{ForgeError, Result};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TokenizerKind {
    ByteLevelBpe,
    SentencePiece,
}

#[derive(Debug, Clone)]
pub struct ChatTurn {
    pub role: String,
    pub content: String,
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
                || tok == "<s>"
                || tok == "</s>";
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
        for cand in ["<|im_end|>", "<|eot_id|>", "<|endoftext|>", "<end_of_turn>", "</s>"] {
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

    pub fn is_stop_token(&self, id: u32) -> bool {
        self.eot_ids.contains(&id)
    }

    /// Format a single user/system chat turn using the model's detected chat template style.
    pub fn format_chat(&self, system: Option<&str>, user: &str) -> String {
        let mut turns = Vec::new();
        if let Some(s) = system {
            turns.push(ChatTurn {
                role: "system".into(),
                content: s.to_owned(),
            });
        }
        turns.push(ChatTurn {
            role: "user".into(),
            content: user.to_owned(),
        });
        self.format_messages(&turns)
    }

    /// Format a full multi-turn conversation (system, user, assistant, tool) for ChatML / Llama3 / fallback.
    pub fn format_messages(&self, messages: &[ChatTurn]) -> String {
        let tmpl = self.chat_template.as_deref().unwrap_or("");
        if tmpl.contains("<|im_start|>") || self.token_to_id.contains_key("<|im_start|>") {
            let mut out = String::new();
            for m in messages {
                let role = if m.role == "tool" { "user" } else { m.role.as_str() };
                out.push_str("<|im_start|>");
                out.push_str(role);
                out.push('\n');
                if m.role == "tool" {
                    out.push_str("<tool_response>\n");
                    out.push_str(&m.content);
                    out.push_str("\n</tool_response>");
                } else {
                    out.push_str(&m.content);
                }
                out.push_str("<|im_end|>\n");
            }
            out.push_str("<|im_start|>assistant\n");
            return out;
        }
        if tmpl.contains("<|start_header_id|>") || self.token_to_id.contains_key("<|start_header_id|>") {
            let mut out = String::new();
            for m in messages {
                out.push_str("<|start_header_id|>");
                out.push_str(&m.role);
                out.push_str("<|end_header_id|>\n\n");
                out.push_str(&m.content);
                out.push_str("<|eot_id|>");
            }
            out.push_str("<|start_header_id|>assistant<|end_header_id|>\n\n");
            return out;
        }
        if tmpl.contains("[INST]") || self.token_to_id.contains_key("[INST]") {
            let mut out = String::new();
            let mut sys_prefix = String::new();
            for m in messages {
                match m.role.as_str() {
                    "system" => {
                        if self.token_to_id.contains_key("[SYSTEM_PROMPT]") {
                            out.push_str("[SYSTEM_PROMPT]");
                            out.push_str(&m.content);
                            out.push_str("[/SYSTEM_PROMPT]");
                        } else {
                            sys_prefix.push_str(&m.content);
                            sys_prefix.push_str("\n\n");
                        }
                    }
                    "user" | "tool" => {
                        out.push_str("[INST]");
                        if !sys_prefix.is_empty() {
                            out.push_str(&sys_prefix);
                            sys_prefix.clear();
                        }
                        out.push_str(&m.content);
                        out.push_str("[/INST]");
                    }
                    "assistant" => {
                        out.push_str(&m.content);
                        out.push_str("</s>");
                    }
                    _ => {}
                }
            }
            return out;
        }
        let mut out = String::new();
        for m in messages {
            out.push_str(&m.role);
            out.push_str(": ");
            out.push_str(&m.content);
            out.push('\n');
        }
        out.push_str("assistant:");
        out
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
    /// Preserves `<think>` / `</think>` / `<tool_call>` / `</tool_call>` tags so UIs and agents can parse them.
    pub fn decode_token(&self, id: u32) -> String {
        let Some(tok) = self.vocab.get(id as usize) else {
            return String::new();
        };
        let keep_tag = matches!(tok.as_str(), "<think>" | "</think>" | "<tool_call>" | "</tool_call>");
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

/// Lightweight GPT-2 / Qwen2 style pre-tokenizer splitting words with leading space, numbers, and punctuation.
fn split_bpe_pretokens(text: &str) -> Vec<&str> {
    let mut chunks = Vec::new();
    let bytes = text.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        let start = i;
        if bytes[i] == b'\n' || bytes[i] == b'\r' {
            i += 1;
            chunks.push(&text[start..i]);
            continue;
        }
        if bytes[i] == b' ' {
            i += 1;
        }
        if i < bytes.len() && bytes[i].is_ascii_alphabetic() {
            while i < bytes.len() && bytes[i].is_ascii_alphabetic() {
                i += 1;
            }
        } else if i < bytes.len() && bytes[i].is_ascii_digit() {
            while i < bytes.len() && bytes[i].is_ascii_digit() {
                i += 1;
            }
        } else if i < bytes.len() {
            // Single UTF-8 char (punctuation or multibyte)
            let ch = text[i..].chars().next().unwrap();
            i += ch.len_utf8();
        }
        if i > start {
            chunks.push(&text[start..i]);
        }
    }
    chunks
}
