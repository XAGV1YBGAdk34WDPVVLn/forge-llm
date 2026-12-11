//! Embedded Jinja2 chat template renderer (`minijinja` + `minijinja-contrib::pycompat`).
//!
//! Executes the raw `tokenizer.chat_template` embedded inside GGUF files (just like
//! `llama.cpp --jinja`), supporting Hugging Face / Unsloth templates out of the box
//! (`strftime_now`, `raise_exception`, `tojson`, `namespace`, Python string/dict/list methods,
//! `enable_thinking`, `tools`, `bos_token`, `eos_token`).
//!
//! If a GGUF has no `chat_template` or its Jinja template fails to compile/render, callers
//! transparently fall back to NulKast-LLM's native `ChatDialect` formatter in `chat.rs`.

use std::time::{SystemTime, UNIX_EPOCH};

use minijinja::value::Kwargs;
use minijinja::{Environment, Error, ErrorKind, Value as JinjaValue, context};
use serde_json::{Map, Value as JsonValue};

use crate::Tokenizer;
use crate::chat::ChatTurn;

/// Pure-std UTC `strftime_now` supporting common format specifiers used in LLM chat templates
/// (`%Y`, `%m`, `%d`, `%H`, `%M`, `%S`, `%B`, `%b`, `%A`, `%a`, `%F`, `%T`, `%%`).
fn strftime_now(fmt: String) -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs() as i64;
    let days = secs.div_euclid(86_400);
    let rem = secs.rem_euclid(86_400);
    let hour = rem / 3600;
    let minute = (rem % 3600) / 60;
    let second = rem % 60;
    let (year, month, day) = civil_from_days(days);
    // 1970-01-01 was Thursday (4 with Sun=0)
    let wday = (days + 4).rem_euclid(7) as usize;

    const MONTHS_FULL: [&str; 12] = [
        "January", "February", "March", "April", "May", "June",
        "July", "August", "September", "October", "November", "December",
    ];
    const MONTHS_ABBR: [&str; 12] = [
        "Jan", "Feb", "Mar", "Apr", "May", "Jun",
        "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
    ];
    const DAYS_FULL: [&str; 7] = [
        "Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday",
    ];
    const DAYS_ABBR: [&str; 7] = ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"];

    let mut out = String::with_capacity(fmt.len() + 16);
    let mut chars = fmt.chars();
    while let Some(c) = chars.next() {
        if c == '%'
            && let Some(spec) = chars.next()
        {
            match spec {
                'Y' => out.push_str(&format!("{year:04}")),
                'm' => out.push_str(&format!("{month:02}")),
                'd' => out.push_str(&format!("{day:02}")),
                'H' => out.push_str(&format!("{hour:02}")),
                'M' => out.push_str(&format!("{minute:02}")),
                'S' => out.push_str(&format!("{second:02}")),
                'B' => out.push_str(MONTHS_FULL[(month.saturating_sub(1) as usize).min(11)]),
                'b' => out.push_str(MONTHS_ABBR[(month.saturating_sub(1) as usize).min(11)]),
                'A' => out.push_str(DAYS_FULL[wday % 7]),
                'a' => out.push_str(DAYS_ABBR[wday % 7]),
                'F' => out.push_str(&format!("{year:04}-{month:02}-{day:02}")),
                'T' => out.push_str(&format!("{hour:02}:{minute:02}:{second:02}")),
                '%' => out.push('%'),
                other => {
                    out.push('%');
                    out.push(other);
                }
            }
        } else {
            out.push(c);
        }
    }
    out
}

/// Howard Hinnant's civil-from-days algorithm (days since 1970-01-01 -> (year, month 1..=12, day 1..=31)).
fn civil_from_days(z: i64) -> (i64, u32, u32) {
    let z = z + 719_468;
    let era = z.div_euclid(146_097);
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = if m <= 2 { y + 1 } else { y };
    (y, m as u32, d as u32)
}

fn raise_exception(msg: String) -> Result<String, Error> {
    Err(Error::new(ErrorKind::InvalidOperation, msg))
}

fn tojson_filter(val: JinjaValue, kwargs: Kwargs) -> Result<String, Error> {
    let indent: Option<usize> = kwargs.get("indent").ok().flatten();
    // Accept and ignore Python/HF kwargs like `ensure_ascii` / `sort_keys`.
    let _: Option<bool> = kwargs.get("ensure_ascii").ok().flatten();
    let _: Option<bool> = kwargs.get("sort_keys").ok().flatten();
    let json_val: JsonValue = serde_json::to_value(&val)
        .map_err(|e| Error::new(ErrorKind::InvalidOperation, format!("tojson convert: {e}")))?;
    let serialized = if indent.is_some() {
        serde_json::to_string_pretty(&json_val)
    } else {
        serde_json::to_string(&json_val)
    };
    serialized.map_err(|e| Error::new(ErrorKind::InvalidOperation, format!("tojson encode: {e}")))
}

fn enable_thinking_default() -> bool {
    match std::env::var("NULKAST_ENABLE_THINKING") {
        Ok(v) => !matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "false" | "off" | "no"),
        Err(_) => true,
    }
}

fn reasoning_effort_default(enable_thinking: bool) -> Option<String> {
    if !enable_thinking {
        return None;
    }
    match std::env::var("NULKAST_REASONING_EFFORT") {
        Ok(v) => {
            let norm = v.trim().to_ascii_lowercase();
            match norm.as_str() {
                "xhigh" | "high" | "low" | "off" => Some(norm),
                _ => None,
            }
        }
        Err(_) => None,
    }
}

/// Split leading `<think>...</think>` reasoning block from visible assistant content
/// so native Jinja templates (like Qwen4's `reasoning_content`) render intra-turn
/// reasoning faithfully and drop cross-turn reasoning via `preserve_thinking=false`.
fn split_think_content(raw: &str) -> (Option<&str>, &str) {
    let trimmed = raw.trim_start();
    if let Some(after_open) = trimmed.strip_prefix("<think>")
        && let Some(close_idx) = after_open.find("</think>")
    {
        let reasoning = after_open[..close_idx].trim();
        let rest = after_open[close_idx + "</think>".len()..].trim();
        return (Some(reasoning), rest);
    }
    (None, raw)
}

/// Strip Hugging Face TRL training-only `{% generation %}` / `{% endgeneration %}` loss-mask tags
/// (used in Qwen4 and newer HF chat templates) that are no-ops at inference time.
fn strip_hf_generation_tags(tmpl_src: &str) -> String {
    if !tmpl_src.contains("generation") {
        return tmpl_src.to_owned();
    }
    let mut out = String::with_capacity(tmpl_src.len());
    let mut rest = tmpl_src;
    while let Some(start) = rest.find("{%") {
        let Some(rel_end) = rest[start..].find("%}") else {
            out.push_str(rest);
            return out;
        };
        let end = start + rel_end + 2;
        let inner = rest[start + 2..start + rel_end]
            .trim_matches(|c: char| c.is_ascii_whitespace() || c == '-' || c == '+');
        if inner == "generation" || inner == "endgeneration" {
            out.push_str(&rest[..start]);
        } else {
            out.push_str(&rest[..end]);
        }
        rest = &rest[end..];
    }
    out.push_str(rest);
    out
}

fn normalize_messages_for_jinja(messages: &[ChatTurn]) -> Vec<JsonValue> {
    let mut out: Vec<JsonValue> = Vec::with_capacity(messages.len());
    let mut call_counter = 0usize;

    for (idx, m) in messages.iter().enumerate() {
        let role = if m.role == "system" && idx > 0 {
            // Strict HF templates (Qwen3.5, Devstral) throw if a system message appears after index 0.
            "user"
        } else {
            m.role.as_str()
        };

        let mut obj = Map::new();
        obj.insert("role".into(), JsonValue::String(role.to_owned()));
        if role == "assistant" {
            let (reasoning, visible) = split_think_content(&m.content);
            obj.insert("content".into(), JsonValue::String(visible.to_owned()));
            if let Some(r) = reasoning
                && !r.is_empty()
            {
                obj.insert("reasoning_content".into(), JsonValue::String(r.to_owned()));
            }
        } else {
            obj.insert("content".into(), JsonValue::String(m.content.clone()));
        }

        if role == "assistant" && !m.tool_calls.is_empty() {
            let mut tcs = Vec::with_capacity(m.tool_calls.len());
            for tc in &m.tool_calls {
                call_counter += 1;
                // Pass `arguments` as a parsed JSON object (mapping) so BOTH Qwen3.5
                // (`arguments is mapping`) and Devstral (`arguments is not string -> tojson`) work.
                let args_val: JsonValue = serde_json::from_str(&tc.arguments)
                    .unwrap_or_else(|_| JsonValue::Object(Map::new()));
                tcs.push(serde_json::json!({
                    "id": format!("call_nk_{call_counter:04}"),
                    "type": "function",
                    "function": {
                        "name": tc.name,
                        "arguments": args_val
                    }
                }));
            }
            obj.insert("tool_calls".into(), JsonValue::Array(tcs));
        }

        out.push(JsonValue::Object(obj));
    }
    out
}

fn build_jinja_env(tmpl_src: &str) -> Result<Environment<'static>, String> {
    let cleaned = strip_hf_generation_tags(tmpl_src);
    let mut env = Environment::new();
    env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
    env.add_function("strftime_now", strftime_now);
    env.add_function("raise_exception", raise_exception);
    env.add_filter("tojson", tojson_filter);
    env.add_template_owned("chat", cleaned)
        .map_err(|e| format!("jinja compile error: {e}"))?;
    Ok(env)
}

fn looks_like_jinja_chat_template(tmpl: &str) -> bool {
    (tmpl.contains("{{") || tmpl.contains("{%")) && tmpl.contains("messages")
}

fn resolve_jinja_thinking(req_effort: Option<&str>) -> (bool, Option<String>) {
    if let Some(raw) = req_effort {
        match raw.trim().to_ascii_lowercase().as_str() {
            "off" | "none" | "0" => return (false, Some("off".to_owned())),
            "low" | "l" => return (true, Some("low".to_owned())),
            "medium" | "med" | "m" => return (true, Some("low".to_owned())),
            "high" | "h" => return (true, Some("high".to_owned())),
            "xhigh" | "xh" | "max" | "extra" => return (true, Some("xhigh".to_owned())),
            _ => {}
        }
    }
    let enable_thinking = enable_thinking_default();
    let reasoning_effort = reasoning_effort_default(enable_thinking);
    (enable_thinking, reasoning_effort)
}

impl Tokenizer {
    /// Returns true if the GGUF contains a `tokenizer.chat_template` that compiles cleanly in `minijinja`.
    pub fn has_valid_jinja_template(&self) -> bool {
        let Some(tmpl) = self.chat_template.as_deref() else {
            return false;
        };
        if !looks_like_jinja_chat_template(tmpl) {
            return false;
        }
        build_jinja_env(tmpl).is_ok()
    }

    /// Returns true if the GGUF's Jinja template natively handles `reasoning_effort` or `enable_thinking`.
    pub fn template_supports_reasoning_effort(&self) -> bool {
        self.chat_template
            .as_deref()
            .is_some_and(|t| t.contains("reasoning_effort") || t.contains("enable_thinking"))
            && self.has_valid_jinja_template()
    }

    /// Attempt to render `messages` + optional `tools` using the GGUF's embedded Jinja2 `chat_template`.
    pub fn try_render_jinja(
        &self,
        messages: &[ChatTurn],
        tools: Option<&[JsonValue]>,
    ) -> Result<String, String> {
        self.try_render_jinja_with_effort(messages, tools, None)
    }

    /// Attempt to render `messages` + optional `tools` with an explicit per-request `reasoning_effort`.
    pub fn try_render_jinja_with_effort(
        &self,
        messages: &[ChatTurn],
        tools: Option<&[JsonValue]>,
        req_effort: Option<&str>,
    ) -> Result<String, String> {
        let tmpl_src = self
            .chat_template
            .as_deref()
            .filter(|s| looks_like_jinja_chat_template(s))
            .ok_or_else(|| "no valid Jinja chat_template in GGUF".to_owned())?;

        let env = build_jinja_env(tmpl_src)?;
        let tmpl = env
            .get_template("chat")
            .map_err(|e| format!("jinja template lookup: {e}"))?;

        let norm_msgs = normalize_messages_for_jinja(messages);
        let bos_token = self
            .bos_id
            .and_then(|id| self.vocab.get(id as usize))
            .cloned()
            .unwrap_or_default();
        let eos_token = self
            .vocab
            .get(self.eos_id as usize)
            .cloned()
            .unwrap_or_default();
        let (enable_thinking, reasoning_effort) = resolve_jinja_thinking(req_effort);

        let rendered = if let Some(t_list) = tools.filter(|t| !t.is_empty()) {
            tmpl.render(context! {
                messages => norm_msgs,
                tools => t_list,
                add_generation_prompt => true,
                bos_token => bos_token,
                eos_token => eos_token,
                enable_thinking => enable_thinking,
                reasoning_effort => reasoning_effort,
                preserve_thinking => false,
            })
        } else {
            tmpl.render(context! {
                messages => norm_msgs,
                add_generation_prompt => true,
                bos_token => bos_token,
                eos_token => eos_token,
                enable_thinking => enable_thinking,
                reasoning_effort => reasoning_effort,
                preserve_thinking => false,
            })
        }
        .map_err(|e| format!("jinja render error: {e}"))?;

        // Prevent duplicate BOS tokens (`<s><s>`) when `Tokenizer::encode(..., true)` also adds BOS.
        if self.add_bos
            && !bos_token.is_empty()
            && let Some(stripped) = rendered.strip_prefix(&bos_token)
        {
            return Ok(stripped.to_owned());
        }
        Ok(rendered)
    }

    /// Template-agnostic immutable system+tools prefix discovery for NkStream VRAM prefix caching.
    ///
    /// Renders two synthetic single-turn conversations (`[sys?, user(A)]` vs `[sys?, user(B)]`)
    /// through the GGUF's Jinja template and takes their exact longest common prefix (capped before
    /// the sentinel). This guarantees byte-for-byte prefix cache hits on ANY model family's Jinja
    /// template without hardcoding dialect tags!
    pub fn try_jinja_checkpoint_prefix(
        &self,
        messages: &[ChatTurn],
        tools: Option<&[JsonValue]>,
    ) -> Option<String> {
        self.try_jinja_checkpoint_prefix_with_effort(messages, tools, None)
    }

    pub fn try_jinja_checkpoint_prefix_with_effort(
        &self,
        messages: &[ChatTurn],
        tools: Option<&[JsonValue]>,
        req_effort: Option<&str>,
    ) -> Option<String> {
        let first_sys = messages.first().filter(|m| m.role == "system");
        if first_sys.is_none() && tools.filter(|t| !t.is_empty()).is_none() {
            return None;
        }
        const SENT_A: &str = "__NK_CKPT_ALPHA_7F3A__";
        const SENT_B: &str = "__NK_CKPT_BETA_9C1E__";

        let mut turns_a = Vec::with_capacity(2);
        let mut turns_b = Vec::with_capacity(2);
        if let Some(sys) = first_sys {
            turns_a.push(sys.clone());
            turns_b.push(sys.clone());
        }
        turns_a.push(ChatTurn::new("user", SENT_A));
        turns_b.push(ChatTurn::new("user", SENT_B));

        let r_a = self.try_render_jinja_with_effort(&turns_a, tools, req_effort).ok()?;
        let r_b = self.try_render_jinja_with_effort(&turns_b, tools, req_effort).ok()?;

        let mut lcp_bytes = 0usize;
        for (ca, cb) in r_a.chars().zip(r_b.chars()) {
            if ca != cb {
                break;
            }
            lcp_bytes += ca.len_utf8();
        }
        let prefix = &r_a[..lcp_bytes];
        // Also ensure we never include any piece of the sentinel itself.
        let prefix = prefix.split("__NK_CKPT_").next().unwrap_or(prefix);
        if prefix.is_empty() {
            None
        } else {
            Some(prefix.to_owned())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chat::ToolCall;

    fn mk_tok(vocab: &[&str], tmpl: &str, add_bos: bool) -> Tokenizer {
        let v: Vec<String> = vocab.iter().map(|s| (*s).to_owned()).collect();
        Tokenizer::from_gguf_metadata(
            "gpt2",
            v,
            None,
            None,
            None,
            Some(0),
            Some(1),
            add_bos,
            Some(tmpl.to_owned()),
        )
        .expect("tokenizer")
    }

    #[test]
    fn renders_devstral_style_jinja_with_strftime_and_tools() {
        let tmpl = r#"
{%- set today = strftime_now("%Y-%m-%d") %}
{{- bos_token }}
{%- if messages[0]['role'] == 'system' %}
    {{- '[SYSTEM_PROMPT]' + messages[0]['content'] + ' Date: ' + today + '[/SYSTEM_PROMPT]' }}
    {%- set loop_messages = messages[1:] %}
{%- else %}
    {%- set loop_messages = messages %}
{%- endif %}
{%- if tools is defined and tools is not none and tools|length > 0 %}
    {{- '[AVAILABLE_TOOLS]' + (tools | tojson) + '[/AVAILABLE_TOOLS]' }}
{%- endif %}
{%- for message in loop_messages %}
    {%- if message['role'] == 'user' %}
        {{- '[INST]' + message['content'] + '[/INST]' }}
    {%- elif message['role'] == 'assistant' %}
        {{- message['content'] }}
        {%- if message['tool_calls'] is defined %}
            {%- for tc in message['tool_calls'] %}
                {{- '[TOOL_CALLS]' + tc['function']['name'] + '[ARGS]' + (tc['function']['arguments'] | tojson) }}
            {%- endfor %}
        {%- endif %}
        {{- eos_token }}
    {%- elif message['role'] == 'tool' %}
        {{- '[TOOL_RESULTS]' + message['content'] + '[/TOOL_RESULTS]' }}
    {%- endif %}
{%- endfor %}
"#;
        let tok = mk_tok(&["<s>", "</s>", "[INST]", "[/INST]", "[ARGS]"], tmpl, true);
        let tools = vec![serde_json::json!({"type":"function","function":{"name":"list_dir"}})];
        let turns = vec![
            ChatTurn::new("system", "You are NulKast."),
            ChatTurn::new("user", "List files"),
            ChatTurn::with_tool_calls(
                "assistant",
                "",
                vec![ToolCall { name: "list_dir".into(), arguments: r#"{"path":"."}"#.into() }],
            ),
            ChatTurn::new("tool", "src/\nREADME.md"),
        ];
        let prompt = tok.try_render_jinja(&turns, Some(&tools)).expect("jinja render");
        // BOS stripped because add_bos=true avoids duplicate `<s><s>`
        assert!(!prompt.starts_with("<s>"));
        assert!(prompt.starts_with("[SYSTEM_PROMPT]You are NulKast. Date: "));
        assert!(prompt.contains("[AVAILABLE_TOOLS]"));
        assert!(prompt.contains("[INST]List files[/INST]"));
        assert!(prompt.contains(r#"[TOOL_CALLS]list_dir[ARGS]{"path":"."}</s>"#));
        assert!(prompt.contains("[TOOL_RESULTS]src/\nREADME.md[/TOOL_RESULTS]"));

        // Checkpoint prefix must match the start of the full rendered prompt byte-for-byte!
        let ckpt = tok.try_jinja_checkpoint_prefix(&turns, Some(&tools)).expect("ckpt");
        assert!(prompt.starts_with(&ckpt));
        assert!(ckpt.contains("[AVAILABLE_TOOLS]"));
        assert!(!ckpt.contains("List files"));
    }

    #[test]
    fn renders_qwen35_style_jinja_with_namespace_and_xml_tools() {
        let tmpl = r#"
{%- if tools %}
{{- '<|im_start|>system\n<tools>\n' }}
{%- for tool in tools %}{{- tool | tojson + '\n' }}{%- endfor %}
{{- '</tools>\n\n' + messages[0].content|trim + '<|im_end|>\n' }}
{%- endif %}
{%- set ns = namespace(seen=0) %}
{%- for m in messages[1:] %}
    {%- if m.role == 'user' %}
        {%- set ns.seen = ns.seen + 1 %}
        {{- '<|im_start|>user\n' + m.content + '<|im_end|>\n' }}
    {%- elif m.role == 'assistant' %}
        {{- '<|im_start|>assistant\n' + m.content }}
        {%- if m.tool_calls %}
            {%- for tc in m.tool_calls %}
                {{- '<tool_call>\n<function=' + tc.function.name + '>\n' }}
                {%- for k in tc.function.arguments %}
                    {{- '<parameter=' + k + '>\n' + tc.function.arguments[k]|string + '\n</parameter>\n' }}
                {%- endfor %}
                {{- '</function>\n</tool_call>' }}
            {%- endfor %}
        {%- endif %}
        {{- '<|im_end|>\n' }}
    {%- elif m.role == 'tool' %}
        {{- '<|im_start|>user\n<tool_response>\n' + m.content + '\n</tool_response><|im_end|>\n' }}
    {%- endif %}
{%- endfor %}
{%- if add_generation_prompt %}{{- '<|im_start|>assistant\n' }}{%- endif %}
"#;
        let tok = mk_tok(&["<|endoftext|>", "<|im_end|>", "<|im_start|>"], tmpl, false);
        let tools = vec![serde_json::json!({"type":"function","function":{"name":"read_file"}})];
        let turns = vec![
            ChatTurn::new("system", "You are NulKast."),
            ChatTurn::new("user", "Read main"),
            ChatTurn::with_tool_calls(
                "assistant",
                "",
                vec![ToolCall { name: "read_file".into(), arguments: r#"{"path":"src/main.rs"}"#.into() }],
            ),
            ChatTurn::new("tool", "fn main() {}"),
        ];
        let prompt = tok.try_render_jinja(&turns, Some(&tools)).expect("qwen35 jinja");
        assert!(prompt.contains("<function=read_file>\n<parameter=path>\nsrc/main.rs\n</parameter>\n</function>"));
        assert!(prompt.ends_with("<|im_start|>assistant\n"));

        let ckpt = tok.try_jinja_checkpoint_prefix(&turns, Some(&tools)).expect("ckpt");
        assert!(prompt.starts_with(&ckpt));
        assert!(ckpt.contains("<tools>"));
    }

    #[test]
    fn renders_qwen4_native_jinja_with_generation_tags_and_tool_role() {
        let tmpl = r#"
{%- set enable_thinking = enable_thinking | default(none) -%}
{%- if enable_thinking is not none and enable_thinking is not boolean -%}
    {{- raise_exception('bad enable_thinking') -}}
{%- endif -%}
{%- set reasoning_effort = reasoning_effort | default(none) -%}
{%- set effort = reasoning_effort if reasoning_effort is not none else 'high' -%}
{{- '<|im_start|>system\nReasoning effort is set to ' + effort + '.' -}}
{%- if tools -%}
    {{- '\n\n<tools>\n' -}}
    {%- for tool in tools -%}{{- tool | tojson -}}{{- '\n' -}}{%- endfor -%}
    {{- '</tools>' -}}
{%- endif -%}
{{- '<|im_end|>\n' -}}
{%- for message in messages -%}
    {%- set role = message.get('role') -%}
    {%- if role in ('system', 'user') -%}
        {{- '<|im_start|>' + role + '\n' + message.get('content') + '<|im_end|>\n' -}}
    {%- elif role == 'assistant' -%}
        {{- '<|im_start|>assistant\n<think></think>' -}}
        {%- generation -%}
        {{- message.get('content') -}}
        {%- if message.get('tool_calls') -%}
            {%- for tc in message['tool_calls'] -%}
                {{- '<tool_call>\n<function=' ~ tc.function.get('name', '') ~ '>\n' -}}
                {%- for k, v in tc.function.get('arguments') | items -%}
                    {{- '<parameter=' ~ k ~ '>\n' ~ v ~ '\n</parameter>\n' -}}
                {%- endfor -%}
                {{- '</function>\n</tool_call>' -}}
            {%- endfor -%}
        {%- endif -%}
        {{- '<|im_end|>' -}}
        {%- endgeneration -%}
        {{- '\n' -}}
    {%- elif role == 'tool' -%}
        {{- '<|im_start|>tool\n' + message.get('content') + '\n<|im_end|>\n' -}}
    {%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}
    {{- '<|im_start|>assistant\n<think>' -}}
{%- endif -%}
"#;
        let tok = mk_tok(&["<|endoftext|>", "<|im_end|>", "<|im_start|>"], tmpl, false);
        assert!(tok.has_valid_jinja_template());
        let tools = vec![serde_json::json!({"type":"function","function":{"name":"read_file"}})];
        let turns = vec![
            ChatTurn::new("system", "You are NulKast."),
            ChatTurn::new("user", "Inspect app.py"),
            ChatTurn::with_tool_calls(
                "assistant",
                "<think>Check app.py first.</think>",
                vec![ToolCall { name: "read_file".into(), arguments: r#"{"path":"app.py"}"#.into() }],
            ),
            ChatTurn::new("tool", "1: print(1)"),
        ];
        let prompt = tok.try_render_jinja(&turns, Some(&tools)).expect("qwen4 jinja");
        assert!(prompt.contains("Reasoning effort is set to high."));
        assert!(prompt.contains("<|im_start|>tool\n1: print(1)\n<|im_end|>\n"));
        assert!(prompt.ends_with("<|im_start|>assistant\n<think>"));
        let ckpt = tok.try_jinja_checkpoint_prefix(&turns, Some(&tools)).expect("ckpt");
        assert!(prompt.starts_with(&ckpt));
    }

    #[test]
    fn renders_qwen4_per_request_reasoning_effort_levels() {
        let tmpl = r#"
{%- set enable_thinking = enable_thinking | default(none) -%}
{%- set reasoning_effort = reasoning_effort | default(none) -%}
{%- if reasoning_effort is not none and reasoning_effort not in ('xhigh', 'high', 'low', 'off') -%}
    {{- raise_exception('bad effort ' ~ reasoning_effort) -}}
{%- endif -%}
{%- if enable_thinking is not none and enable_thinking and reasoning_effort == 'off' -%}
    {{- raise_exception('conflict') -}}
{%- endif -%}
{%- set effort = 'off' if (enable_thinking is not none and not enable_thinking) else (reasoning_effort if reasoning_effort is not none else 'high') -%}
{{- '<|im_start|>system\nReasoning effort is set to ' + effort + '.<|im_end|>\n' -}}
{%- for m in messages -%}{{- '<|im_start|>' + m.role + '\n' + m.content + '<|im_end|>\n' -}}{%- endfor -%}
{{- '<|im_start|>assistant\n<think>' -}}{%- if effort == 'off' -%}{{- '</think>' -}}{%- endif -%}
"#;
        let tok = mk_tok(&["<|endoftext|>", "<|im_end|>", "<|im_start|>"], tmpl, false);
        assert!(tok.template_supports_reasoning_effort());
        let turns = vec![ChatTurn::new("user", "Hi")];

        let p_off = tok.try_render_jinja_with_effort(&turns, None, Some("off")).expect("off");
        assert!(p_off.contains("Reasoning effort is set to off."));
        assert!(p_off.ends_with("<think></think>"), "effort=off must close think tag: {p_off}");

        let p_low = tok.try_render_jinja_with_effort(&turns, None, Some("low")).expect("low");
        assert!(p_low.contains("Reasoning effort is set to low."));
        assert!(p_low.ends_with("<think>"));

        let p_med = tok.try_render_jinja_with_effort(&turns, None, Some("medium")).expect("medium");
        assert!(p_med.contains("Reasoning effort is set to low."));

        let p_xhigh = tok.try_render_jinja_with_effort(&turns, None, Some("xhigh")).expect("xhigh");
        assert!(p_xhigh.contains("Reasoning effort is set to xhigh."));
    }

    #[test]
    fn broken_jinja_falls_back_cleanly_to_dialect() {
        let tok = mk_tok(
            &["<s>", "</s>", "<|im_start|>", "<|im_end|>"],
            "{{ raise_exception('broken template') }}",
            false,
        );
        let turns = vec![
            ChatTurn::new("system", "Sys"),
            ChatTurn::new("user", "Hi"),
        ];
        assert!(tok.try_render_jinja(&turns, None).is_err());
        let fallback = tok.format_messages_with_tools(&turns, None);
        assert!(fallback.contains("<|im_start|>system\nSys<|im_end|>\n"));
        assert!(fallback.contains("<|im_start|>user\nHi<|im_end|>\n"));
    }
}
