//! Universal chat template formatting and multi-dialect tool-call extraction.
//!
//! Auto-detects each GGUF model's native chat + tool dialect from `tokenizer.chat_template`
//! and vocabulary special tokens:
//! - Mistral / Devstral Tekken V7+ (`[AVAILABLE_TOOLS]`, `[TOOL_CALLS]name[ARGS]{...}`, `[TOOL_RESULTS]`)
//! - Mistral V3 (`[AVAILABLE_TOOLS]`, `[TOOL_CALLS][{"name":...,"arguments":...}]`, `[TOOL_RESULTS]`)
//! - Qwen3.5 / Qwen3-Coder (`<|im_start|>`, `<tool_call><function=NAME><parameter=K>V</parameter></function></tool_call>`)
//! - Qwen2.5 / Qwen3 / Hermes / SmolLM (`<|im_start|>`, `<tool_call>{"name":...,"arguments":{...}}</tool_call>`)
//! - Llama 3.1 / 3.2 / 3.3 / 4 (`<|start_header_id|>`, `<|python_tag|>`, `ipython` tool role)
//! - DeepSeek V3 / R1 (`<｜User｜>`, `<｜Assistant｜>`, `<｜tool▁call▁begin｜>`)
//! - Gemma 2 / 3 (`<start_of_turn>`, `<end_of_turn>`)
//! - Phi-3 / Phi-4 (`<|system|>`, `<|user|>`, `<|assistant|>`, `<|end|>`)
//! - Generic fallback

use serde_json::{Map, Value};

use crate::Tokenizer;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolCall {
    pub name: String,
    /// Canonical JSON string for function arguments (typically a JSON object `{...}`).
    pub arguments: String,
}

#[derive(Debug, Clone)]
pub struct ChatTurn {
    pub role: String,
    pub content: String,
    pub tool_calls: Vec<ToolCall>,
}

impl ChatTurn {
    pub fn new(role: impl Into<String>, content: impl Into<String>) -> Self {
        Self {
            role: role.into(),
            content: content.into(),
            tool_calls: Vec::new(),
        }
    }

    pub fn with_tool_calls(
        role: impl Into<String>,
        content: impl Into<String>,
        tool_calls: Vec<ToolCall>,
    ) -> Self {
        Self {
            role: role.into(),
            content: content.into(),
            tool_calls,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChatDialect {
    MistralTekkenV7,
    MistralV3,
    ChatMlXmlTools,
    ChatMlJsonTools,
    Llama3,
    DeepSeek,
    Gemma,
    Phi3,
    Generic,
}

impl ChatDialect {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::MistralTekkenV7 => "mistral-tekken-v7",
            Self::MistralV3 => "mistral-v3",
            Self::ChatMlXmlTools => "chatml-xml-tools",
            Self::ChatMlJsonTools => "chatml-json-tools",
            Self::Llama3 => "llama3",
            Self::DeepSeek => "deepseek",
            Self::Gemma => "gemma",
            Self::Phi3 => "phi3",
            Self::Generic => "generic",
        }
    }
}

impl Tokenizer {
    /// Detect the model's native chat and tool-calling dialect from GGUF template + vocabulary.
    pub fn detect_chat_dialect(&self) -> ChatDialect {
        let tmpl = self.chat_template.as_deref().unwrap_or("");
        if tmpl.contains("[INST]") || self.has_token("[INST]") {
            if tmpl.contains("[ARGS]") || self.has_token("[ARGS]") {
                return ChatDialect::MistralTekkenV7;
            }
            return ChatDialect::MistralV3;
        }
        if tmpl.contains("<|im_start|>") || self.has_token("<|im_start|>") {
            if tmpl.contains("<function=") && tmpl.contains("<parameter=") {
                return ChatDialect::ChatMlXmlTools;
            }
            return ChatDialect::ChatMlJsonTools;
        }
        if tmpl.contains("<|start_header_id|>") || self.has_token("<|start_header_id|>") {
            return ChatDialect::Llama3;
        }
        if tmpl.contains("<｜User｜>") || self.has_token("<｜User｜>") {
            return ChatDialect::DeepSeek;
        }
        if tmpl.contains("<start_of_turn>") || self.has_token("<start_of_turn>") {
            return ChatDialect::Gemma;
        }
        if (tmpl.contains("<|user|>") && tmpl.contains("<|end|>"))
            || (self.has_token("<|user|>") && self.has_token("<|end|>"))
        {
            return ChatDialect::Phi3;
        }
        ChatDialect::Generic
    }

    /// Format a full multi-turn conversation (with optional OpenAI tool definitions).
    ///
    /// Executes the GGUF's embedded Jinja2 `tokenizer.chat_template` first (matching `llama.cpp --jinja`),
    /// and transparently falls back to NulKast-LLM's native `ChatDialect` formatter if the GGUF lacks a
    /// Jinja template or if rendering fails.
    pub fn format_messages_with_tools(
        &self,
        messages: &[ChatTurn],
        tools: Option<&[Value]>,
    ) -> String {
        self.format_messages_with_engine(messages, tools).0
    }

    /// Same as [`Self::format_messages_with_tools`], also returning the engine used (`"jinja"` or
    /// `"dialect-fallback"`) and optional fallback reason for diagnostics/logging.
    pub fn format_messages_with_engine(
        &self,
        messages: &[ChatTurn],
        tools: Option<&[Value]>,
    ) -> (String, &'static str, Option<String>) {
        self.format_messages_with_engine_and_effort(messages, tools, None)
    }

    /// Format messages using the GGUF's Jinja template with an explicit per-request `reasoning_effort`
    /// (`"off"`, `"low"`, `"medium"`, `"high"`, `"xhigh"`), falling back to native `ChatDialect` on error.
    pub fn format_messages_with_engine_and_effort(
        &self,
        messages: &[ChatTurn],
        tools: Option<&[Value]>,
        reasoning_effort: Option<&str>,
    ) -> (String, &'static str, Option<String>) {
        let tools = tools.filter(|t| !t.is_empty());
        match self.try_render_jinja_with_effort(messages, tools, reasoning_effort) {
            Ok(rendered) if !rendered.is_empty() => return (rendered, "jinja", None),
            Ok(_) => {}
            Err(err) => {
                let prompt = self.format_messages_dialect(messages, tools);
                return (prompt, "dialect-fallback", Some(err));
            }
        }
        let prompt = self.format_messages_dialect(messages, tools);
        (prompt, "dialect-fallback", Some("empty jinja output".into()))
    }

    /// Deterministic native `ChatDialect` formatter (fallback when no Jinja template or on error).
    pub fn format_messages_dialect(
        &self,
        messages: &[ChatTurn],
        tools: Option<&[Value]>,
    ) -> String {
        let tools = tools.filter(|t| !t.is_empty());
        match self.detect_chat_dialect() {
            ChatDialect::MistralTekkenV7 => self.fmt_mistral_v7(messages, tools),
            ChatDialect::MistralV3 => self.fmt_mistral_v3(messages, tools),
            ChatDialect::ChatMlXmlTools => self.fmt_chatml(messages, tools, true),
            ChatDialect::ChatMlJsonTools => self.fmt_chatml(messages, tools, false),
            ChatDialect::Llama3 => self.fmt_llama3(messages, tools),
            ChatDialect::DeepSeek => self.fmt_deepseek(messages, tools),
            ChatDialect::Gemma => self.fmt_gemma(messages, tools),
            ChatDialect::Phi3 => self.fmt_phi3(messages, tools),
            ChatDialect::Generic => self.fmt_generic(messages, tools),
        }
    }

    /// Return the exact immutable system + tools prefix to checkpoint in NkStream's VRAM
    /// prefix cache (stays byte-for-byte identical across turns and compactions!).
    pub fn system_checkpoint_prefix(
        &self,
        messages: &[ChatTurn],
        tools: Option<&[Value]>,
    ) -> Option<String> {
        self.system_checkpoint_prefix_with_effort(messages, tools, None)
    }

    pub fn system_checkpoint_prefix_with_effort(
        &self,
        messages: &[ChatTurn],
        tools: Option<&[Value]>,
        reasoning_effort: Option<&str>,
    ) -> Option<String> {
        let tools = tools.filter(|t| !t.is_empty());
        if let Some(jinja_ckpt) = self.try_jinja_checkpoint_prefix_with_effort(messages, tools, reasoning_effort) {
            return Some(jinja_ckpt);
        }
        let first_sys = messages.first().filter(|m| m.role == "system");
        if first_sys.is_none() && tools.is_none() {
            return None;
        }
        let sys_slice: &[ChatTurn] = match first_sys {
            Some(_) => &messages[..1],
            None => &[],
        };
        match self.detect_chat_dialect() {
            ChatDialect::MistralTekkenV7 => {
                let mut out = String::new();
                if let Some(sys) = first_sys
                    && !sys.content.is_empty()
                {
                    out.push_str("[SYSTEM_PROMPT]");
                    out.push_str(&sys.content);
                    out.push_str("[/SYSTEM_PROMPT]");
                }
                if let Some(t) = tools {
                    out.push_str("[AVAILABLE_TOOLS]");
                    out.push_str(&serde_json::to_string(t).unwrap_or_else(|_| "[]".into()));
                    out.push_str("[/AVAILABLE_TOOLS]");
                }
                if out.is_empty() { None } else { Some(out) }
            }
            ChatDialect::MistralV3 => {
                let mut out = String::new();
                if let Some(sys) = first_sys
                    && !sys.content.is_empty()
                    && self.has_token("[SYSTEM_PROMPT]")
                {
                    out.push_str("[SYSTEM_PROMPT]");
                    out.push_str(&sys.content);
                    out.push_str("[/SYSTEM_PROMPT]");
                }
                if let Some(t) = tools
                    && self.has_token("[AVAILABLE_TOOLS]")
                {
                    out.push_str("[AVAILABLE_TOOLS]");
                    out.push_str(&serde_json::to_string(t).unwrap_or_else(|_| "[]".into()));
                    out.push_str("[/AVAILABLE_TOOLS]");
                }
                if out.is_empty() { None } else { Some(out) }
            }
            ChatDialect::ChatMlXmlTools | ChatDialect::ChatMlJsonTools => {
                let full = self.format_messages_dialect(sys_slice, tools);
                let trimmed = full.strip_suffix("<|im_start|>assistant\n").unwrap_or(&full);
                if trimmed.is_empty() { None } else { Some(trimmed.to_owned()) }
            }
            ChatDialect::Llama3 => {
                let full = self.format_messages_dialect(sys_slice, tools);
                let trimmed = full
                    .strip_suffix("<|start_header_id|>assistant<|end_header_id|>\n\n")
                    .unwrap_or(&full);
                if trimmed.is_empty() { None } else { Some(trimmed.to_owned()) }
            }
            ChatDialect::Phi3 => {
                let full = self.format_messages_dialect(sys_slice, tools);
                let trimmed = full.strip_suffix("<|assistant|>\n").unwrap_or(&full);
                if trimmed.is_empty() { None } else { Some(trimmed.to_owned()) }
            }
            ChatDialect::DeepSeek => {
                let full = self.format_messages_dialect(sys_slice, tools);
                let trimmed = full.strip_suffix("<｜Assistant｜>").unwrap_or(&full);
                if trimmed.is_empty() { None } else { Some(trimmed.to_owned()) }
            }
            ChatDialect::Gemma => None, // Gemma merges system into first user turn
            ChatDialect::Generic => {
                let full = self.format_messages_dialect(sys_slice, tools);
                let trimmed = full.strip_suffix("assistant:").unwrap_or(&full);
                if trimmed.is_empty() { None } else { Some(trimmed.to_owned()) }
            }
        }
    }

    fn fmt_mistral_v7(&self, messages: &[ChatTurn], tools: Option<&[Value]>) -> String {
        let mut out = String::new();
        let mut idx = 0;
        if let Some(first) = messages.first()
            && first.role == "system"
        {
            if !first.content.is_empty() {
                out.push_str("[SYSTEM_PROMPT]");
                out.push_str(&first.content);
                out.push_str("[/SYSTEM_PROMPT]");
            }
            idx = 1;
        }
        if let Some(t) = tools {
            out.push_str("[AVAILABLE_TOOLS]");
            out.push_str(&serde_json::to_string(t).unwrap_or_else(|_| "[]".into()));
            out.push_str("[/AVAILABLE_TOOLS]");
        }
        for m in &messages[idx..] {
            match m.role.as_str() {
                "system" => {
                    // Mid-conversation system note (e.g. prefix-pinned compaction checkpoint)
                    out.push_str("[INST]");
                    out.push_str(&m.content);
                    out.push_str("[/INST]");
                }
                "user" => {
                    out.push_str("[INST]");
                    out.push_str(&m.content);
                    out.push_str("[/INST]");
                }
                "assistant" => {
                    if !m.content.is_empty() {
                        out.push_str(&m.content);
                    }
                    for tc in &m.tool_calls {
                        out.push_str("[TOOL_CALLS]");
                        out.push_str(&tc.name);
                        out.push_str("[ARGS]");
                        out.push_str(if tc.arguments.trim().is_empty() { "{}" } else { &tc.arguments });
                    }
                    out.push_str("</s>");
                }
                "tool" => {
                    out.push_str("[TOOL_RESULTS]");
                    out.push_str(&m.content);
                    out.push_str("[/TOOL_RESULTS]");
                }
                _ => {}
            }
        }
        out
    }

    fn fmt_mistral_v3(&self, messages: &[ChatTurn], tools: Option<&[Value]>) -> String {
        let mut out = String::new();
        let mut sys_prefix = String::new();
        let has_sys_tok = self.has_token("[SYSTEM_PROMPT]");
        let has_avail_tok = self.has_token("[AVAILABLE_TOOLS]");
        let has_res_tok = self.has_token("[TOOL_RESULTS]");
        let has_tc_tok = self.has_token("[TOOL_CALLS]");

        let mut idx = 0;
        if let Some(first) = messages.first()
            && first.role == "system"
        {
            if has_sys_tok {
                out.push_str("[SYSTEM_PROMPT]");
                out.push_str(&first.content);
                out.push_str("[/SYSTEM_PROMPT]");
            } else if !first.content.is_empty() {
                sys_prefix.push_str(&first.content);
                sys_prefix.push_str("\n\n");
            }
            idx = 1;
        }
        if let Some(t) = tools {
            if has_avail_tok {
                out.push_str("[AVAILABLE_TOOLS]");
                out.push_str(&serde_json::to_string(t).unwrap_or_else(|_| "[]".into()));
                out.push_str("[/AVAILABLE_TOOLS]");
            } else {
                sys_prefix.push_str(&format_json_tool_prompt(t));
                sys_prefix.push_str("\n\n");
            }
        }
        for m in &messages[idx..] {
            match m.role.as_str() {
                "user" | "system" => {
                    out.push_str("[INST]");
                    if !sys_prefix.is_empty() {
                        out.push_str(&sys_prefix);
                        sys_prefix.clear();
                    }
                    out.push_str(&m.content);
                    out.push_str("[/INST]");
                }
                "assistant" => {
                    if !m.content.is_empty() {
                        out.push_str(&m.content);
                    }
                    if !m.tool_calls.is_empty() {
                        if has_tc_tok {
                            let arr: Vec<Value> = m
                                .tool_calls
                                .iter()
                                .map(|tc| {
                                    let args_v: Value = serde_json::from_str(&tc.arguments)
                                        .unwrap_or_else(|_| Value::Object(Map::new()));
                                    serde_json::json!({"name": tc.name, "arguments": args_v})
                                })
                                .collect();
                            out.push_str("[TOOL_CALLS]");
                            out.push_str(&serde_json::to_string(&arr).unwrap_or_else(|_| "[]".into()));
                        } else {
                            for tc in &m.tool_calls {
                                out.push_str(&format_json_tool_call_tag(tc));
                            }
                        }
                    }
                    out.push_str("</s>");
                }
                "tool" => {
                    if has_res_tok {
                        out.push_str("[TOOL_RESULTS]");
                        out.push_str(&m.content);
                        out.push_str("[/TOOL_RESULTS]");
                    } else {
                        out.push_str("[INST]Tool result:\n");
                        out.push_str(&m.content);
                        out.push_str("[/INST]");
                    }
                }
                _ => {}
            }
        }
        out
    }

    fn fmt_chatml(&self, messages: &[ChatTurn], tools: Option<&[Value]>, xml_tools: bool) -> String {
        let mut out = String::new();
        let first_sys = messages.first().filter(|m| m.role == "system");
        let start_idx = usize::from(first_sys.is_some());

        if first_sys.is_some() || tools.is_some() {
            out.push_str("<|im_start|>system\n");
            if let Some(t) = tools {
                if xml_tools {
                    out.push_str(&format_qwen35_xml_tool_prompt(t));
                } else {
                    out.push_str(&format_json_tool_prompt(t));
                }
                if let Some(sys) = first_sys
                    && !sys.content.trim().is_empty()
                {
                    out.push_str("\n\n");
                    out.push_str(sys.content.trim());
                }
            } else if let Some(sys) = first_sys {
                out.push_str(&sys.content);
            }
            out.push_str("<|im_end|>\n");
        }

        let rest = &messages[start_idx..];
        let mut i = 0;
        while i < rest.len() {
            let m = &rest[i];
            if m.role == "tool" {
                // Group consecutive tool responses into a single `<|im_start|>user` block
                // (matches Qwen2.5/Qwen3/Qwen3.5 native templates).
                out.push_str("<|im_start|>user");
                while i < rest.len() && rest[i].role == "tool" {
                    out.push_str("\n<tool_response>\n");
                    out.push_str(&rest[i].content);
                    out.push_str("\n</tool_response>");
                    i += 1;
                }
                out.push_str("<|im_end|>\n");
                continue;
            }
            out.push_str("<|im_start|>");
            out.push_str(&m.role);
            out.push('\n');
            out.push_str(&m.content);
            if m.role == "assistant" && !m.tool_calls.is_empty() {
                for (ti, tc) in m.tool_calls.iter().enumerate() {
                    if ti == 0 && !m.content.trim().is_empty() {
                        out.push_str("\n\n");
                    } else if ti > 0 {
                        out.push('\n');
                    }
                    if xml_tools {
                        out.push_str(&format_qwen35_xml_tool_call(tc));
                    } else {
                        out.push_str(&format_json_tool_call_tag(tc));
                    }
                }
            }
            out.push_str("<|im_end|>\n");
            i += 1;
        }
        out.push_str("<|im_start|>assistant\n");
        out
    }

    fn fmt_llama3(&self, messages: &[ChatTurn], tools: Option<&[Value]>) -> String {
        let mut out = String::new();
        let has_py_tag = self.has_token("<|python_tag|>");
        let first_sys = messages.first().filter(|m| m.role == "system");
        let start_idx = usize::from(first_sys.is_some());

        if first_sys.is_some() || tools.is_some() {
            out.push_str("<|start_header_id|>system<|end_header_id|>\n\n");
            if let Some(sys) = first_sys {
                out.push_str(&sys.content);
            }
            if let Some(t) = tools {
                if first_sys.is_some() {
                    out.push_str("\n\n");
                }
                out.push_str(&format_llama3_tool_prompt(t, has_py_tag));
            }
            out.push_str("<|eot_id|>");
        }

        for m in &messages[start_idx..] {
            let role = if m.role == "tool" { "ipython" } else { m.role.as_str() };
            out.push_str("<|start_header_id|>");
            out.push_str(role);
            out.push_str("<|end_header_id|>\n\n");
            out.push_str(&m.content);
            if m.role == "assistant" && !m.tool_calls.is_empty() {
                for tc in &m.tool_calls {
                    if !m.content.is_empty() {
                        out.push('\n');
                    }
                    if has_py_tag {
                        let args_v: Value = serde_json::from_str(&tc.arguments)
                            .unwrap_or_else(|_| Value::Object(Map::new()));
                        out.push_str("<|python_tag|>");
                        out.push_str(
                            &serde_json::json!({"name": tc.name, "parameters": args_v}).to_string(),
                        );
                    } else {
                        out.push_str(&format_json_tool_call_tag(tc));
                    }
                }
            }
            out.push_str("<|eot_id|>");
        }
        out.push_str("<|start_header_id|>assistant<|end_header_id|>\n\n");
        out
    }

    fn fmt_deepseek(&self, messages: &[ChatTurn], tools: Option<&[Value]>) -> String {
        let mut out = String::new();
        let first_sys = messages.first().filter(|m| m.role == "system");
        let start_idx = usize::from(first_sys.is_some());

        if let Some(sys) = first_sys {
            out.push_str(&sys.content);
            out.push('\n');
        }
        if let Some(t) = tools {
            out.push_str(&format_json_tool_prompt(t));
            out.push('\n');
        }
        for m in &messages[start_idx..] {
            match m.role.as_str() {
                "user" | "system" => {
                    out.push_str("<｜User｜>");
                    out.push_str(&m.content);
                }
                "tool" => {
                    out.push_str("<｜User｜><tool_response>\n");
                    out.push_str(&m.content);
                    out.push_str("\n</tool_response>");
                }
                "assistant" => {
                    out.push_str("<｜Assistant｜>");
                    out.push_str(&m.content);
                    for tc in &m.tool_calls {
                        out.push('\n');
                        out.push_str(&format_json_tool_call_tag(tc));
                    }
                    out.push_str("<｜end▁of▁sentence｜>");
                }
                _ => {}
            }
        }
        out.push_str("<｜Assistant｜>");
        out
    }

    fn fmt_gemma(&self, messages: &[ChatTurn], tools: Option<&[Value]>) -> String {
        let mut out = String::new();
        let mut sys_prefix = String::new();
        let mut idx = 0;
        if let Some(first) = messages.first()
            && first.role == "system"
        {
            sys_prefix.push_str(&first.content);
            sys_prefix.push_str("\n\n");
            idx = 1;
        }
        if let Some(t) = tools {
            sys_prefix.push_str(&format_json_tool_prompt(t));
            sys_prefix.push_str("\n\n");
        }
        for m in &messages[idx..] {
            match m.role.as_str() {
                "user" | "system" | "tool" => {
                    out.push_str("<start_of_turn>user\n");
                    if !sys_prefix.is_empty() {
                        out.push_str(&sys_prefix);
                        sys_prefix.clear();
                    }
                    if m.role == "tool" {
                        out.push_str("<tool_response>\n");
                        out.push_str(&m.content);
                        out.push_str("\n</tool_response>");
                    } else {
                        out.push_str(&m.content);
                    }
                    out.push_str("<end_of_turn>\n");
                }
                "assistant" => {
                    out.push_str("<start_of_turn>model\n");
                    out.push_str(&m.content);
                    for tc in &m.tool_calls {
                        out.push('\n');
                        out.push_str(&format_json_tool_call_tag(tc));
                    }
                    out.push_str("<end_of_turn>\n");
                }
                _ => {}
            }
        }
        out.push_str("<start_of_turn>model\n");
        out
    }

    fn fmt_phi3(&self, messages: &[ChatTurn], tools: Option<&[Value]>) -> String {
        let mut out = String::new();
        let first_sys = messages.first().filter(|m| m.role == "system");
        let start_idx = usize::from(first_sys.is_some());

        if first_sys.is_some() || tools.is_some() {
            out.push_str("<|system|>\n");
            if let Some(sys) = first_sys {
                out.push_str(&sys.content);
            }
            if let Some(t) = tools {
                if first_sys.is_some() {
                    out.push_str("\n\n");
                }
                out.push_str(&format_json_tool_prompt(t));
            }
            out.push_str("<|end|>\n");
        }
        for m in &messages[start_idx..] {
            match m.role.as_str() {
                "user" | "system" => {
                    out.push_str("<|user|>\n");
                    out.push_str(&m.content);
                    out.push_str("<|end|>\n");
                }
                "tool" => {
                    out.push_str("<|user|>\n<tool_response>\n");
                    out.push_str(&m.content);
                    out.push_str("\n</tool_response><|end|>\n");
                }
                "assistant" => {
                    out.push_str("<|assistant|>\n");
                    out.push_str(&m.content);
                    for tc in &m.tool_calls {
                        out.push('\n');
                        out.push_str(&format_json_tool_call_tag(tc));
                    }
                    out.push_str("<|end|>\n");
                }
                _ => {}
            }
        }
        out.push_str("<|assistant|>\n");
        out
    }

    fn fmt_generic(&self, messages: &[ChatTurn], tools: Option<&[Value]>) -> String {
        let mut out = String::new();
        let mut injected = false;
        for m in messages {
            out.push_str(&m.role);
            out.push_str(": ");
            out.push_str(&m.content);
            if m.role == "system"
                && !injected
                && let Some(t) = tools
            {
                out.push('\n');
                out.push_str(&format_json_tool_prompt(t));
                injected = true;
            }
            for tc in &m.tool_calls {
                out.push('\n');
                out.push_str(&format_json_tool_call_tag(tc));
            }
            out.push('\n');
        }
        if let Some(t) = tools
            && !injected
        {
            out = format!("system: {}\n{out}", format_json_tool_prompt(t));
        }
        out.push_str("assistant:");
        out
    }
}

fn format_qwen35_xml_tool_prompt(tools: &[Value]) -> String {
    let mut s = String::from("# Tools\n\nYou have access to the following functions:\n\n<tools>");
    for t in tools {
        s.push('\n');
        s.push_str(&serde_json::to_string(t).unwrap_or_default());
    }
    s.push_str(
        "\n</tools>\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n\
        <tool_call>\n\
        <function=example_function_name>\n\
        <parameter=example_parameter_1>\n\
        value_1\n\
        </parameter>\n\
        </function>\n\
        </tool_call>",
    );
    s
}

fn format_qwen35_xml_tool_call(tc: &ToolCall) -> String {
    let mut s = format!("<tool_call>\n<function={}>\n", tc.name);
    if let Ok(Value::Object(map)) = serde_json::from_str::<Value>(&tc.arguments) {
        for (k, v) in map {
            s.push_str(&format!("<parameter={k}>\n"));
            match v {
                Value::String(st) => s.push_str(&st),
                other => s.push_str(&other.to_string()),
            }
            s.push_str("\n</parameter>\n");
        }
    }
    s.push_str("</function>\n</tool_call>");
    s
}

fn format_json_tool_prompt(tools: &[Value]) -> String {
    let mut s = String::from("# Tools\n\nYou have access to the following functions:\n\n<tools>");
    for t in tools {
        s.push('\n');
        s.push_str(&serde_json::to_string(t).unwrap_or_default());
    }
    s.push_str(
        "\n</tools>\n\nFor each function call, return a JSON object with function name and arguments within <tool_call></tool_call> XML tags:\n\
        <tool_call>\n{\"name\": \"<function-name>\", \"arguments\": {<args-json-object>}}\n</tool_call>",
    );
    s
}

fn format_llama3_tool_prompt(tools: &[Value], has_py_tag: bool) -> String {
    let mut s = String::from("Environment: ipython\n\nYou have access to the following functions:\n");
    for t in tools {
        s.push_str(&serde_json::to_string(t).unwrap_or_default());
        s.push('\n');
    }
    if has_py_tag {
        s.push_str(
            "\nTo call a function, respond with <|python_tag|> followed by a JSON object:\n\
            <|python_tag|>{\"name\": \"<function-name>\", \"parameters\": {<args-json-object>}}",
        );
    } else {
        s.push_str(
            "\nTo call a function, respond with:\n\
            <tool_call>\n{\"name\": \"<function-name>\", \"arguments\": {<args-json-object>}}\n</tool_call>",
        );
    }
    s
}

fn format_json_tool_call_tag(tc: &ToolCall) -> String {
    let args_v: Value =
        serde_json::from_str(&tc.arguments).unwrap_or_else(|_| Value::Object(Map::new()));
    format!(
        "<tool_call>\n{}\n</tool_call>",
        serde_json::json!({"name": tc.name, "arguments": args_v})
    )
}

/// Extract structured tool calls from model output across ALL supported LLM dialects:
/// 1. Mistral Tekken V7: `[TOOL_CALLS]name[ARGS]{...}`
/// 2. Mistral V3: `[TOOL_CALLS][{"name":...,"arguments":...}]`
/// 3. Qwen3.5 / Qwen3-Coder XML: `<tool_call><function=name><parameter=k>v</parameter></function></tool_call>`
/// 4. ChatML / Qwen2.5 / Hermes JSON: `<tool_call>{"name":...,"arguments":{...}}</tool_call>`
/// 5. Llama 3 / 4: `<|python_tag|>{"name":...,"parameters":{...}}` or `<function=name>{...}</function>`
/// 6. DeepSeek V3 / R1: `<｜tool▁call▁begin｜>function<｜tool▁sep｜>name\n```json\n{...}\n```<｜tool▁call▁end｜>`
/// 7. Resilient fenced-JSON fallback when `allowed_tools` is provided.
///
/// Automatically ignores any text inside closed `<think>...</think>` or `[THINK]...[/THINK]`
/// blocks so private chain-of-thought never triggers phantom tool calls.
pub fn extract_tool_calls(text: &str, allowed_tools: Option<&[String]>) -> (String, Vec<ToolCall>) {
    // Split off closed reasoning prefix so tool parsing only inspects visible assistant output.
    let (prefix, visible) = split_closed_thinking_prefix(text);

    // 1 & 2. Mistral Tekken V7 & Mistral V3 (`[TOOL_CALLS]...`)
    if visible.contains("[TOOL_CALLS]") {
        let (clean, calls) = parse_mistral_tool_calls(visible);
        if !calls.is_empty() {
            return (rejoin_prefix(prefix, &clean), calls);
        }
    }

    // 3 & 4. `<tool_call>...</tool_call>` (both Qwen3.5 XML `<function=...>` and Qwen2.5 JSON)
    if visible.contains("<tool_call>") {
        let (clean, calls) = parse_xml_tag_tool_calls(visible);
        if !calls.is_empty() {
            return (rejoin_prefix(prefix, &clean), calls);
        }
    }

    // 5a. Llama 3 `<|python_tag|>{...}`
    if visible.contains("<|python_tag|>") {
        let (clean, calls) = parse_llama_python_tag(visible);
        if !calls.is_empty() {
            return (rejoin_prefix(prefix, &clean), calls);
        }
    }

    // 5b. Bare `<function=name>...</function>` (Qwen3.5 without outer `<tool_call>`, or Llama 3.2/3.3 JSON)
    if visible.contains("<function=") {
        let (clean, calls) = parse_bare_function_tags(visible);
        if !calls.is_empty() {
            return (rejoin_prefix(prefix, &clean), calls);
        }
    }

    // 6. DeepSeek V3 / R1 `<｜tool▁call▁begin｜>...`
    if visible.contains("<｜tool▁call▁begin｜>") {
        let (clean, calls) = parse_deepseek_tool_calls(visible);
        if !calls.is_empty() {
            return (rejoin_prefix(prefix, &clean), calls);
        }
    }

    // 7. Resilient fallback: fenced JSON block naming a known tool from `allowed_tools`
    if let Some(allowed) = allowed_tools
        && !allowed.is_empty()
    {
        let (clean, calls) = parse_fenced_json_tool_calls(visible, allowed);
        if !calls.is_empty() {
            return (rejoin_prefix(prefix, &clean), calls);
        }
    }

    (text.trim().to_owned(), Vec::new())
}

fn split_closed_thinking_prefix(text: &str) -> (&str, &str) {
    let mut split_at = 0usize;
    for end_tag in ["</think>", "[/THINK]"] {
        if let Some(pos) = text.rfind(end_tag) {
            let candidate = pos + end_tag.len();
            if candidate > split_at {
                split_at = candidate;
            }
        }
    }
    (&text[..split_at], &text[split_at..])
}

fn rejoin_prefix(prefix: &str, cleaned_visible: &str) -> String {
    let p = prefix.trim();
    let v = cleaned_visible.trim();
    match (p.is_empty(), v.is_empty()) {
        (true, true) => String::new(),
        (true, false) => v.to_owned(),
        (false, true) => p.to_owned(),
        (false, false) => format!("{p}\n{v}"),
    }
}

/// Find the byte length of a balanced JSON object `{...}` or array `[...]` starting at byte 0 of `s`.
fn balanced_json_len(s: &str) -> Option<usize> {
    let bytes = s.as_bytes();
    let first = *bytes.first()?;
    if first != b'{' && first != b'[' {
        return None;
    }
    let mut depth = 0i32;
    let mut in_str = false;
    let mut escaped = false;
    for (i, &b) in bytes.iter().enumerate() {
        if in_str {
            if escaped {
                escaped = false;
            } else if b == b'\\' {
                escaped = true;
            } else if b == b'"' {
                in_str = false;
            }
            continue;
        }
        match b {
            b'"' => in_str = true,
            b'{' | b'[' => depth += 1,
            b'}' | b']' => {
                depth -= 1;
                if depth == 0 {
                    return Some(i + 1);
                }
            }
            _ => {}
        }
    }
    None
}

fn json_value_to_tool_call(val: &Value) -> Option<ToolCall> {
    let name = val.get("name").and_then(Value::as_str)?.trim();
    if name.is_empty() {
        return None;
    }
    let raw_args = val.get("arguments").or_else(|| val.get("parameters"));
    let arguments = match raw_args {
        Some(Value::String(s)) => {
            if s.trim().is_empty() {
                "{}".to_owned()
            } else {
                s.trim().to_owned()
            }
        }
        Some(other) => other.to_string(),
        None => "{}".to_owned(),
    };
    Some(ToolCall {
        name: name.to_owned(),
        arguments,
    })
}

/// Parse Mistral Tekken V7 (`[TOOL_CALLS]name[ARGS]{...}`) and Mistral V3 (`[TOOL_CALLS][{...}]`).
fn parse_mistral_tool_calls(text: &str) -> (String, Vec<ToolCall>) {
    const MARKER: &str = "[TOOL_CALLS]";
    const ARGS_TOK: &str = "[ARGS]";

    let mut calls = Vec::new();
    let mut cleaned = String::new();
    let mut rest = text;

    while let Some(pos) = rest.find(MARKER) {
        cleaned.push_str(&rest[..pos]);
        let after = &rest[pos + MARKER.len()..];
        let trimmed = after.trim_start();
        let ws_len = after.len() - trimmed.len();

        // Mistral V3: JSON array `[...]` or JSON object `{...}` directly after `[TOOL_CALLS]`
        if (trimmed.starts_with('[') || trimmed.starts_with('{'))
            && let Some(jlen) = balanced_json_len(trimmed)
            && let Ok(val) = serde_json::from_str::<Value>(&trimmed[..jlen])
        {
            let mut added = false;
            match val {
                Value::Array(arr) => {
                    for item in &arr {
                        if let Some(tc) = json_value_to_tool_call(item) {
                            calls.push(tc);
                            added = true;
                        }
                    }
                }
                Value::Object(_) => {
                    if let Some(tc) = json_value_to_tool_call(&val) {
                        calls.push(tc);
                        added = true;
                    }
                }
                _ => {}
            }
            if added {
                rest = &after[ws_len + jlen..];
                continue;
            }
        }

        // Mistral Tekken V7: `[TOOL_CALLS]func_name[ARGS]{...}`
        if let Some(args_pos) = trimmed.find(ARGS_TOK) {
            let name = trimmed[..args_pos].trim();
            let after_args = &trimmed[args_pos + ARGS_TOK.len()..];
            let args_trimmed = after_args.trim_start();
            let args_ws = after_args.len() - args_trimmed.len();

            if !name.is_empty()
                && !name.contains('\n')
                && let Some(jlen) = balanced_json_len(args_trimmed)
            {
                let json_slice = &args_trimmed[..jlen];
                let arguments = if serde_json::from_str::<Value>(json_slice).is_ok() {
                    json_slice.to_owned()
                } else {
                    "{}".to_owned()
                };
                calls.push(ToolCall {
                    name: name.to_owned(),
                    arguments,
                });
                rest = &after_args[args_ws + jlen..];
                continue;
            }
        }

        // Unrecognized `[TOOL_CALLS]` occurrence — preserve verbatim and advance past marker.
        cleaned.push_str(MARKER);
        rest = after;
    }
    cleaned.push_str(rest);
    (cleaned, calls)
}

/// Parse `<tool_call>...</tool_call>` supporting BOTH Qwen3.5 XML (`<function=...>`) and JSON.
fn parse_xml_tag_tool_calls(text: &str) -> (String, Vec<ToolCall>) {
    const OPEN: &str = "<tool_call>";
    const CLOSE: &str = "</tool_call>";

    let mut calls = Vec::new();
    let mut cleaned = String::new();
    let mut rest = text;

    while let Some(start) = rest.find(OPEN) {
        cleaned.push_str(&rest[..start]);
        let after = &rest[start + OPEN.len()..];
        let (inner, next_rest) = match after.find(CLOSE) {
            Some(end) => (after[..end].trim(), &after[end + CLOSE.len()..]),
            None => (after.trim(), ""),
        };

        let mut parsed = false;
        if inner.contains("<function=") {
            let (_, fn_calls) = parse_bare_function_tags(inner);
            if !fn_calls.is_empty() {
                calls.extend(fn_calls);
                parsed = true;
            }
        }
        if !parsed {
            if let Ok(val) = serde_json::from_str::<Value>(inner)
                && let Some(tc) = json_value_to_tool_call(&val)
            {
                calls.push(tc);
                parsed = true;
            } else if let Some(brace) = inner.find('{')
                && let Some(jlen) = balanced_json_len(&inner[brace..])
                && let Ok(val) = serde_json::from_str::<Value>(&inner[brace..brace + jlen])
                && let Some(tc) = json_value_to_tool_call(&val)
            {
                calls.push(tc);
                parsed = true;
            }
        }

        if !parsed {
            cleaned.push_str(&rest[start..rest.len() - next_rest.len()]);
        }
        rest = next_rest;
    }
    cleaned.push_str(rest);
    (cleaned, calls)
}

/// Parse `<function=NAME>...</function>` in both Qwen3.5 `<parameter=K>V</parameter>` format
/// and Llama 3.2/3.3 `<function=NAME>{"k":"v"}</function>` JSON format.
fn parse_bare_function_tags(text: &str) -> (String, Vec<ToolCall>) {
    const OPEN: &str = "<function=";
    const CLOSE: &str = "</function>";

    let mut calls = Vec::new();
    let mut cleaned = String::new();
    let mut rest = text;

    while let Some(start) = rest.find(OPEN) {
        cleaned.push_str(&rest[..start]);
        let after = &rest[start + OPEN.len()..];
        let Some(gt) = after.find('>') else {
            cleaned.push_str(&rest[start..]);
            rest = "";
            break;
        };
        let name = after[..gt].trim();
        let body_start = &after[gt + 1..];
        let (body, next_rest) = match body_start.find(CLOSE) {
            Some(end) => (&body_start[..end], &body_start[end + CLOSE.len()..]),
            None => (body_start, ""),
        };

        if !name.is_empty() && !name.contains('\n') {
            if body.contains("<parameter=") {
                let mut map = Map::new();
                let mut p_rest = body;
                while let Some(ps) = p_rest.find("<parameter=") {
                    let pa = &p_rest[ps + "<parameter=".len()..];
                    let Some(pgt) = pa.find('>') else { break };
                    let pname = pa[..pgt].trim();
                    let pv_start = &pa[pgt + 1..];
                    let (raw_val, pn_rest) = match pv_start.find("</parameter>") {
                        Some(pend) => (&pv_start[..pend], &pv_start[pend + "</parameter>".len()..]),
                        None => (pv_start, ""),
                    };
                    if !pname.is_empty() {
                        // Strip at most one leading and one trailing newline (Qwen3.5 template adds `\n` around values).
                        let val_str = raw_val
                            .strip_prefix('\n')
                            .unwrap_or(raw_val);
                        let val_str = val_str
                            .strip_suffix('\n')
                            .unwrap_or(val_str);
                        map.insert(pname.to_owned(), parse_xml_param_value(val_str));
                    }
                    p_rest = pn_rest;
                }
                calls.push(ToolCall {
                    name: name.to_owned(),
                    arguments: Value::Object(map).to_string(),
                });
                rest = next_rest;
                continue;
            }
            let b_trim = body.trim();
            if b_trim.is_empty() {
                calls.push(ToolCall {
                    name: name.to_owned(),
                    arguments: "{}".to_owned(),
                });
                rest = next_rest;
                continue;
            }
            if b_trim.starts_with('{') && serde_json::from_str::<Value>(b_trim).is_ok() {
                calls.push(ToolCall {
                    name: name.to_owned(),
                    arguments: b_trim.to_owned(),
                });
                rest = next_rest;
                continue;
            }
        }

        cleaned.push_str(&rest[start..rest.len() - next_rest.len()]);
        rest = next_rest;
    }
    cleaned.push_str(rest);
    (cleaned, calls)
}

fn parse_xml_param_value(s: &str) -> Value {
    let trimmed = s.trim();
    if trimmed == "true" {
        return Value::Bool(true);
    }
    if trimmed == "false" {
        return Value::Bool(false);
    }
    if trimmed == "null" {
        return Value::Null;
    }
    if ((trimmed.starts_with('{') && trimmed.ends_with('}'))
        || (trimmed.starts_with('[') && trimmed.ends_with(']')))
        && let Ok(v) = serde_json::from_str::<Value>(trimmed)
    {
        return v;
    }
    // Preserve integers (without leading zeros like "007") as JSON numbers for tools expecting int args.
    if !trimmed.is_empty()
        && !trimmed.starts_with('0')
        && let Ok(n) = trimmed.parse::<i64>()
    {
        return Value::Number(n.into());
    }
    if trimmed == "0" {
        return Value::Number(0.into());
    }
    Value::String(s.to_owned())
}

fn parse_llama_python_tag(text: &str) -> (String, Vec<ToolCall>) {
    const TAG: &str = "<|python_tag|>";
    let mut calls = Vec::new();
    let mut cleaned = String::new();
    let mut rest = text;

    while let Some(pos) = rest.find(TAG) {
        cleaned.push_str(&rest[..pos]);
        let after = &rest[pos + TAG.len()..];
        let trimmed = after.trim_start();
        let ws = after.len() - trimmed.len();
        if let Some(jlen) = balanced_json_len(trimmed)
            && let Ok(val) = serde_json::from_str::<Value>(&trimmed[..jlen])
            && let Some(tc) = json_value_to_tool_call(&val)
        {
            calls.push(tc);
            rest = &after[ws + jlen..];
            continue;
        }
        cleaned.push_str(TAG);
        rest = after;
    }
    cleaned.push_str(rest);
    (cleaned, calls)
}

fn parse_deepseek_tool_calls(text: &str) -> (String, Vec<ToolCall>) {
    const BEGIN: &str = "<｜tool▁call▁begin｜>";
    const SEP: &str = "<｜tool▁sep｜>";
    const END: &str = "<｜tool▁call▁end｜>";

    let mut calls = Vec::new();
    let mut cleaned = String::new();
    let mut rest = text;

    while let Some(pos) = rest.find(BEGIN) {
        cleaned.push_str(&rest[..pos]);
        let after = &rest[pos + BEGIN.len()..];
        let (block, next_rest) = match after.find(END) {
            Some(end) => (&after[..end], &after[end + END.len()..]),
            None => (after, ""),
        };
        if let Some(sp) = block.find(SEP) {
            let after_sep = &block[sp + SEP.len()..];
            if let Some(nl) = after_sep.find('\n') {
                let name = after_sep[..nl].trim();
                let arg_area = &after_sep[nl + 1..];
                if let Some(brace) = arg_area.find('{')
                    && let Some(jlen) = balanced_json_len(&arg_area[brace..])
                {
                    calls.push(ToolCall {
                        name: name.to_owned(),
                        arguments: arg_area[brace..brace + jlen].to_owned(),
                    });
                    rest = next_rest;
                    continue;
                }
            }
        }
        rest = next_rest;
    }
    cleaned.push_str(rest);
    let cleaned = cleaned
        .replace("<｜tool▁calls▁begin｜>", "")
        .replace("<｜tool▁calls▁end｜>", "");
    (cleaned, calls)
}

/// Resilient fallback: detect ```json {"name": "<allowed_tool>", "arguments": {...}} ``` blocks.
fn parse_fenced_json_tool_calls(text: &str, allowed_tools: &[String]) -> (String, Vec<ToolCall>) {
    let mut calls = Vec::new();
    let mut cleaned = String::new();
    let mut rest = text;

    while let Some(pos) = rest.find("```") {
        let after_fence = &rest[pos + 3..];
        let Some(nl) = after_fence.find('\n') else { break };
        let lang = after_fence[..nl].trim();
        let body_start = &after_fence[nl + 1..];
        let Some(close) = body_start.find("```") else { break };
        let body = body_start[..close].trim();

        let mut matched = false;
        if (lang.is_empty() || lang.eq_ignore_ascii_case("json"))
            && (body.starts_with('{') || body.starts_with('['))
            && let Ok(val) = serde_json::from_str::<Value>(body)
        {
            let items: Vec<&Value> = match &val {
                Value::Array(arr) => arr.iter().collect(),
                Value::Object(_) => vec![&val],
                _ => Vec::new(),
            };
            let mut block_calls = Vec::new();
            for item in items {
                if let Some(tc) = json_value_to_tool_call(item)
                    && allowed_tools.iter().any(|a| a == &tc.name)
                    && (item.get("arguments").is_some() || item.get("parameters").is_some())
                {
                    block_calls.push(tc);
                }
            }
            if !block_calls.is_empty() {
                cleaned.push_str(&rest[..pos]);
                calls.extend(block_calls);
                rest = &body_start[close + 3..];
                matched = true;
            }
        }
        if !matched {
            let advance = pos + 3 + nl + 1 + close + 3;
            cleaned.push_str(&rest[..advance]);
            rest = &rest[advance..];
        }
    }
    cleaned.push_str(rest);
    (cleaned, calls)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_tok(vocab: &[&str], tmpl: Option<&str>) -> Tokenizer {
        let v: Vec<String> = vocab.iter().map(|s| (*s).to_owned()).collect();
        Tokenizer::from_gguf_metadata(
            "gpt2",
            v,
            None,
            None,
            None,
            Some(0),
            Some(1),
            false,
            tmpl.map(str::to_owned),
        )
        .expect("tokenizer")
    }

    #[test]
    fn detects_and_formats_mistral_tekken_v7() {
        let tok = mk_tok(
            &["<s>", "</s>", "[INST]", "[/INST]", "[SYSTEM_PROMPT]", "[/SYSTEM_PROMPT]", "[AVAILABLE_TOOLS]", "[/AVAILABLE_TOOLS]", "[TOOL_CALLS]", "[ARGS]", "[TOOL_RESULTS]", "[/TOOL_RESULTS]"],
            Some("[SYSTEM_PROMPT]...[AVAILABLE_TOOLS]...[TOOL_CALLS]name[ARGS]{}"),
        );
        assert_eq!(tok.detect_chat_dialect(), ChatDialect::MistralTekkenV7);
        let tools = vec![serde_json::json!({"type":"function","function":{"name":"list_dir","parameters":{"type":"object"}}})];
        let turns = vec![
            ChatTurn::new("system", "You are NulKast."),
            ChatTurn::new("user", "List files"),
            ChatTurn::with_tool_calls(
                "assistant",
                "Checking.",
                vec![ToolCall { name: "list_dir".into(), arguments: r#"{"path":"."}"#.into() }],
            ),
            ChatTurn::new("tool", "src/\nREADME.md"),
        ];
        let prompt = tok.format_messages_with_tools(&turns, Some(&tools));
        assert!(prompt.starts_with("[SYSTEM_PROMPT]You are NulKast.[/SYSTEM_PROMPT][AVAILABLE_TOOLS]"));
        assert!(prompt.contains("[/AVAILABLE_TOOLS][INST]List files[/INST]"));
        assert!(prompt.contains(r#"Checking.[TOOL_CALLS]list_dir[ARGS]{"path":"."}</s>"#));
        assert!(prompt.contains("[TOOL_RESULTS]src/\nREADME.md[/TOOL_RESULTS]"));

        let ckpt = tok.system_checkpoint_prefix(&turns, Some(&tools)).unwrap();
        assert!(ckpt.starts_with("[SYSTEM_PROMPT]You are NulKast.[/SYSTEM_PROMPT][AVAILABLE_TOOLS]"));
        assert!(ckpt.ends_with("[/AVAILABLE_TOOLS]"));
    }

    #[test]
    fn parses_mistral_tekken_v7_single_and_multi_tool_calls() {
        let out = r#"Let me check the workspace.[TOOL_CALLS]list_dir[ARGS]{"path":"."}[TOOL_CALLS]read_file[ARGS]{"path":"Cargo.toml","start_line":1}"#;
        let (clean, calls) = extract_tool_calls(out, None);
        assert_eq!(clean, "Let me check the workspace.");
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].name, "list_dir");
        assert_eq!(calls[0].arguments, r#"{"path":"."}"#);
        assert_eq!(calls[1].name, "read_file");
        assert_eq!(calls[1].arguments, r#"{"path":"Cargo.toml","start_line":1}"#);
    }

    #[test]
    fn parses_mistral_v3_array_tool_calls() {
        let out = r#"[TOOL_CALLS][{"name":"grep_search","arguments":{"pattern":"fn main"}}]"#;
        let (clean, calls) = extract_tool_calls(out, None);
        assert!(clean.is_empty());
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "grep_search");
        assert_eq!(calls[0].arguments, r#"{"pattern":"fn main"}"#);
    }

    #[test]
    fn detects_formats_and_parses_qwen35_xml_tools() {
        let tok = mk_tok(
            &["<s>", "<|im_end|>", "<|im_start|>"],
            Some("<|im_start|>system\n<tool_call>\n<function=ex>\n<parameter=p>\n1\n</parameter>\n</function>\n</tool_call>"),
        );
        assert_eq!(tok.detect_chat_dialect(), ChatDialect::ChatMlXmlTools);
        let out = "<think>I should ignore <tool_call><function=fake></function></tool_call></think>\nChecking now.\n<tool_call>\n<function=read_file>\n<parameter=path>\nsrc/lib.rs\n</parameter>\n<parameter=start_line>\n10\n</parameter>\n</function>\n</tool_call>";
        let (clean, calls) = extract_tool_calls(out, None);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "read_file");
        let v: Value = serde_json::from_str(&calls[0].arguments).unwrap();
        assert_eq!(v["path"], "src/lib.rs");
        assert_eq!(v["start_line"], 10);
        assert!(clean.contains("Checking now."));
        assert!(!clean.contains("<function=read_file>"));
    }

    #[test]
    fn parses_chatml_json_llama3_and_deepseek_tool_calls() {
        // Qwen2.5 JSON
        let (_, c1) = extract_tool_calls(
            r#"<tool_call>{"name":"list_dir","arguments":{"path":"src"}}</tool_call>"#,
            None,
        );
        assert_eq!(c1.len(), 1);
        assert_eq!(c1[0].name, "list_dir");

        // Llama 3 python_tag
        let (_, c2) = extract_tool_calls(
            r#"<|python_tag|>{"name":"web_fetch","parameters":{"url":"https://example.com"}}"#,
            None,
        );
        assert_eq!(c2.len(), 1);
        assert_eq!(c2[0].name, "web_fetch");

        // DeepSeek V3/R1
        let ds = "<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>function<｜tool▁sep｜>list_dir\n```json\n{\"path\":\".\"}\n```<｜tool▁call▁end｜><｜tool▁calls▁end｜>";
        let (clean, c3) = extract_tool_calls(ds, None);
        assert!(clean.is_empty());
        assert_eq!(c3.len(), 1);
        assert_eq!(c3[0].name, "list_dir");
    }

    #[test]
    fn parses_fenced_json_fallback_only_for_allowed_tools() {
        let out = "Sure:\n```json\n{\"name\":\"list_dir\",\"arguments\":{\"path\":\".\"}}\n```";
        let allowed = vec!["list_dir".to_owned()];
        let (clean, calls) = extract_tool_calls(out, Some(&allowed));
        assert_eq!(clean, "Sure:");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "list_dir");

        // Unknown tool in code block must NOT be misparsed as a tool call
        let (_, none) = extract_tool_calls(out, Some(&["read_file".to_owned()]));
        assert!(none.is_empty());
    }
}
