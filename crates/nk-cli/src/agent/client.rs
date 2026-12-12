//! Async HTTP + SSE streaming client for local NulKast-LLM (`:8205`) and corporate/remote
//! OpenAI-compatible model gateways (with Bearer/custom headers, `auth_cmd` SSO token refresh,
//! internal Root CA PEM bundles, and strict-schema payload adaptation).

use std::collections::BTreeMap;
use std::path::Path;
use std::process::Command;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use reqwest::header::{HeaderMap, HeaderName, HeaderValue};
use serde::Deserialize;

use super::config::ProviderConfig;

#[derive(Debug, Clone)]
pub struct ToolCallDelta {
    pub id: String,
    pub name: String,
    pub arguments: String,
    /// Provider-specific tool-call extensions (e.g. Gemini `extra_content.google.thought_signature`,
    /// LiteLLM `provider_specific_fields.thought_signature`, or flat `thought_signature`) preserved verbatim.
    pub extra_fields: serde_json::Map<String, serde_json::Value>,
    /// Provider-specific extensions nested under `tool_calls[i].function` preserved verbatim.
    pub function_extra_fields: serde_json::Map<String, serde_json::Value>,
}

impl ToolCallDelta {
    /// Serialize back to OpenAI-compatible JSON while preserving all provider extensions
    /// (such as Gemini `extra_content.google.thought_signature` & LiteLLM `provider_specific_fields`).
    pub fn to_openai_json(&self) -> serde_json::Value {
        let mut func_obj = self.function_extra_fields.clone();
        func_obj.insert("name".to_string(), serde_json::Value::String(self.name.clone()));
        func_obj.insert(
            "arguments".to_string(),
            serde_json::Value::String(self.arguments.clone()),
        );
        let mut obj = self.extra_fields.clone();
        obj.insert("id".to_string(), serde_json::Value::String(self.id.clone()));
        obj.insert(
            "type".to_string(),
            serde_json::Value::String("function".to_string()),
        );
        obj.insert("function".to_string(), serde_json::Value::Object(func_obj));
        serde_json::Value::Object(obj)
    }
}

#[derive(Debug, Clone, Default)]
pub struct StreamPerf {
    pub prompt_tokens: usize,
    pub generated_tokens: usize,
    pub decode_tok_s: f64,
    pub ttft_ms: f64,
    pub max_seq_len: usize,
}

#[derive(Debug, Clone)]
pub struct StreamTurnResult {
    pub content: String,
    pub reasoning_content: String,
    pub tool_calls: Vec<ToolCallDelta>,
    /// Message-level provider extensions (e.g. `extra_content`, `provider_specific_fields`, `thinking_blocks`).
    pub extra_fields: serde_json::Map<String, serde_json::Value>,
    pub perf: Option<StreamPerf>,
    pub finish_reason: Option<String>,
    pub cancelled: bool,
}

#[derive(Debug, Clone)]
struct CachedAuth {
    token: Option<String>,
    extra_headers: BTreeMap<String, String>,
    expires_at: Instant,
}

#[derive(Debug, Clone)]
pub struct NkClient {
    provider: ProviderConfig,
    base_url: String,
    http: reqwest::Client,
    auth_cache: Arc<Mutex<Option<CachedAuth>>>,
}

impl NkClient {
    pub fn new(base_url: String) -> Self {
        let provider = ProviderConfig::local_nulkast(&base_url);
        Self::from_provider("local".to_string(), provider).unwrap_or_else(|_| Self {
            provider: ProviderConfig::local_nulkast(&base_url),
            base_url: base_url.trim_end_matches('/').to_string(),
            http: reqwest::Client::new(),
            auth_cache: Arc::new(Mutex::new(None)),
        })
    }

    pub fn new_with_timeout(base_url: String, timeout: Duration) -> Self {
        let mut provider = ProviderConfig::local_nulkast(&base_url);
        let secs = timeout.as_secs().max(1);
        provider.connect_timeout_secs = Some(secs);
        provider.request_timeout_secs = Some(secs);
        Self::from_provider("local".to_string(), provider).unwrap_or_else(|_| Self::new(base_url))
    }

    pub fn from_provider(_provider_name: String, provider: ProviderConfig) -> Result<Self, String> {
        let connect_secs = provider.connect_timeout_secs.unwrap_or(10).clamp(1, 300);
        let mut builder = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(connect_secs))
            .tcp_nodelay(true)
            .pool_idle_timeout(Duration::from_secs(60))
            .pool_max_idle_per_host(4);
        if let Some(req_secs) = provider.request_timeout_secs.filter(|&s| s > 0) {
            builder = builder.timeout(Duration::from_secs(req_secs));
        }

        // Load corporate/internal Root CA PEM bundle when configured (or via SSL_CERT_FILE / REQUESTS_CA_BUNDLE).
        let ca_path = provider
            .ca_cert_path
            .clone()
            .or_else(|| std::env::var("SSL_CERT_FILE").ok().filter(|s| !s.trim().is_empty()))
            .or_else(|| std::env::var("REQUESTS_CA_BUNDLE").ok().filter(|s| !s.trim().is_empty()));
        if let Some(ref pem_path) = ca_path {
            let p = Path::new(pem_path);
            if p.is_file() {
                let bytes = std::fs::read(p)
                    .map_err(|e| format!("failed to read CA bundle `{pem_path}`: {e}"))?;
                let certs = reqwest::Certificate::from_pem_bundle(&bytes)
                    .map_err(|e| format!("invalid PEM CA bundle `{pem_path}`: {e}"))?;
                for cert in certs {
                    builder = builder.add_root_certificate(cert);
                }
            } else if provider.ca_cert_path.is_some() {
                return Err(format!("configured ca_cert_path `{pem_path}` does not exist"));
            }
        }

        let http = builder
            .build()
            .map_err(|e| format!("failed to initialize HTTP client: {e}"))?;
        let base_url = provider.base_url.trim_end_matches('/').to_string();
        Ok(Self {
            provider,
            base_url,
            http,
            auth_cache: Arc::new(Mutex::new(None)),
        })
    }

    pub fn base_url(&self) -> &str {
        &self.base_url
    }

    pub fn is_local_nulkast(&self) -> bool {
        self.provider.is_local_nulkast()
    }

    fn invalidate_auth_cache(&self) {
        if let Ok(mut g) = self.auth_cache.lock() {
            *g = None;
        }
    }

    fn resolve_auth_headers(&self, force_refresh: bool) -> Result<HeaderMap, String> {
        let mut hmap = HeaderMap::new();
        for (k, v) in &self.provider.headers {
            let hn = HeaderName::from_bytes(k.trim().as_bytes())
                .map_err(|e| format!("invalid header name `{k}`: {e}"))?;
            let hv = HeaderValue::from_str(v.trim())
                .map_err(|e| format!("invalid header value for `{k}`: {e}"))?;
            hmap.insert(hn, hv);
        }

        let mut token: Option<String> = None;
        if let Some(ref cmd_str) = self.provider.auth_cmd {
            let cached = if !force_refresh {
                self.auth_cache
                    .lock()
                    .ok()
                    .and_then(|g| g.clone())
                    .filter(|c| Instant::now() < c.expires_at)
            } else {
                None
            };
            let auth = if let Some(c) = cached {
                c
            } else {
                let out = Command::new("sh")
                    .arg("-c")
                    .arg(cmd_str)
                    .output()
                    .map_err(|e| format!("failed to run auth_cmd `{cmd_str}`: {e}"))?;
                if !out.status.success() {
                    let stderr = String::from_utf8_lossy(&out.stderr);
                    return Err(format!(
                        "auth_cmd `{cmd_str}` exited with {}: {}",
                        out.status,
                        stderr.trim()
                    ));
                }
                let raw = String::from_utf8_lossy(&out.stdout).trim().to_string();
                let mut parsed_tok: Option<String> = None;
                let mut extra = BTreeMap::new();
                let mut ttl_secs: u64 = 300;
                if raw.starts_with('{')
                    && let Ok(val) = serde_json::from_str::<serde_json::Value>(&raw)
                {
                    if let Some(t) = val
                        .get("token")
                        .or_else(|| val.get("access_token"))
                        .or_else(|| val.get("api_key"))
                        .and_then(|v| v.as_str())
                        .filter(|s| !s.is_empty())
                    {
                        parsed_tok = Some(t.to_string());
                    }
                    if let Some(obj) = val.get("headers").and_then(|v| v.as_object()) {
                        for (hk, hv) in obj {
                            if let Some(vs) = hv.as_str() {
                                extra.insert(hk.clone(), vs.to_string());
                            }
                        }
                    }
                    if let Some(exp) = val.get("expires_in").and_then(|v| v.as_u64()) {
                        ttl_secs = exp.saturating_sub(30).max(10);
                    }
                } else if !raw.is_empty() {
                    parsed_tok = Some(raw);
                }
                let entry = CachedAuth {
                    token: parsed_tok,
                    extra_headers: extra,
                    expires_at: Instant::now() + Duration::from_secs(ttl_secs),
                };
                if let Ok(mut g) = self.auth_cache.lock() {
                    *g = Some(entry.clone());
                }
                entry
            };
            for (k, v) in auth.extra_headers {
                let hn = HeaderName::from_bytes(k.trim().as_bytes())
                    .map_err(|e| format!("invalid auth_cmd header `{k}`: {e}"))?;
                let hv = HeaderValue::from_str(v.trim())
                    .map_err(|e| format!("invalid auth_cmd header value for `{k}`: {e}"))?;
                hmap.insert(hn, hv);
            }
            token = auth.token;
        }

        if token.is_none()
            && let Some(ref env_var) = self.provider.api_key_env
            && let Ok(val) = std::env::var(env_var)
            && !val.trim().is_empty()
        {
            token = Some(val.trim().to_string());
        }
        if token.is_none()
            && let Some(ref raw_key) = self.provider.api_key
            && !raw_key.trim().is_empty()
        {
            token = Some(raw_key.trim().to_string());
        }

        if let Some(tok) = token {
            let hdr_name_str = self
                .provider
                .auth_header
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .unwrap_or("Authorization");
            let prefix = match self.provider.auth_prefix.as_deref() {
                Some(p) => p,
                None if hdr_name_str.eq_ignore_ascii_case("Authorization") => "Bearer ",
                None => "",
            };
            let full_val = if !prefix.is_empty() && !tok.starts_with(prefix) {
                format!("{prefix}{tok}")
            } else {
                tok
            };
            let hn = HeaderName::from_bytes(hdr_name_str.as_bytes())
                .map_err(|e| format!("invalid auth_header `{hdr_name_str}`: {e}"))?;
            let hv = HeaderValue::from_str(&full_val)
                .map_err(|e| format!("invalid auth header value: {e}"))?;
            hmap.insert(hn, hv);
        }

        Ok(hmap)
    }

    pub async fn get_json(&self, path: &str) -> Result<serde_json::Value, String> {
        let url = self.provider.endpoint_url(path, None);
        let headers = self.resolve_auth_headers(false)?;
        let mut resp = self
            .http
            .get(&url)
            .headers(headers)
            .send()
            .await
            .map_err(|e| e.to_string())?;
        if resp.status() == reqwest::StatusCode::UNAUTHORIZED && self.provider.auth_cmd.is_some() {
            self.invalidate_auth_cache();
            let headers2 = self.resolve_auth_headers(true)?;
            resp = self
                .http
                .get(&url)
                .headers(headers2)
                .send()
                .await
                .map_err(|e| e.to_string())?;
        }
        if !resp.status().is_success() {
            return Err(format!("HTTP {} on {path}", resp.status()));
        }
        resp.json().await.map_err(|e| e.to_string())
    }

    pub async fn post_json(&self, path: &str, body: &serde_json::Value) -> Result<serde_json::Value, String> {
        let url = self.provider.endpoint_url(path, None);
        let headers = self.resolve_auth_headers(false)?;
        let resp = self
            .http
            .post(&url)
            .headers(headers)
            .json(body)
            .send()
            .await
            .map_err(|e| e.to_string())?;
        if !resp.status().is_success() {
            let st = resp.status();
            let txt = resp.text().await.unwrap_or_default();
            return Err(format!("HTTP {st} on {path}: {txt}"));
        }
        resp.json().await.map_err(|e| e.to_string())
    }

    pub async fn delete_json(&self, path: &str, body: &serde_json::Value) -> Result<serde_json::Value, String> {
        let url = self.provider.endpoint_url(path, None);
        let headers = self.resolve_auth_headers(false)?;
        let resp = self
            .http
            .delete(&url)
            .headers(headers)
            .json(body)
            .send()
            .await
            .map_err(|e| e.to_string())?;
        if !resp.status().is_success() {
            return Err(format!("HTTP {} on {path}", resp.status()));
        }
        resp.json().await.map_err(|e| e.to_string())
    }

    pub async fn list_models(&self) -> Result<Vec<String>, String> {
        let url = self
            .provider
            .endpoint_url("/v1/models", self.provider.models_path.as_deref());
        let headers = self.resolve_auth_headers(false)?;
        let resp_res = self.http.get(&url).headers(headers).send().await;
        let resp = match resp_res {
            Ok(mut r) => {
                if r.status() == reqwest::StatusCode::UNAUTHORIZED && self.provider.auth_cmd.is_some() {
                    self.invalidate_auth_cache();
                    let headers2 = self.resolve_auth_headers(true)?;
                    r = self
                        .http
                        .get(&url)
                        .headers(headers2)
                        .send()
                        .await
                        .map_err(|e| e.to_string())?;
                }
                r
            }
            Err(e) => {
                if !self.provider.models.is_empty() {
                    return Ok(self.provider.models.clone());
                }
                return Err(e.to_string());
            }
        };

        if !resp.status().is_success() {
            if !self.provider.models.is_empty() {
                return Ok(self.provider.models.clone());
            }
            return Err(format!("HTTP {} listing models at {url}", resp.status()));
        }

        let val: serde_json::Value = resp.json().await.map_err(|e| e.to_string())?;
        let mut names = extract_model_ids(&val);
        if names.is_empty() && !self.provider.models.is_empty() {
            names = self.provider.models.clone();
        }
        Ok(names)
    }

    /// Stream an OpenAI `/v1/chat/completions` turn with SSE status, reasoning, content, and tool_calls.
    #[allow(clippy::too_many_arguments)]
    pub async fn stream_chat<FStatus, FTick, FText>(
        &self,
        model: &str,
        messages: &[serde_json::Value],
        tools: Option<&[serde_json::Value]>,
        temperature: Option<f32>,
        max_tokens: usize,
        reasoning_effort: Option<&str>,
        cancel: &Arc<AtomicBool>,
        mut on_status: FStatus,
        mut on_tick: FTick,
        mut on_text: FText,
    ) -> Result<StreamTurnResult, String>
    where
        FStatus: FnMut(&str),
        FTick: FnMut(),
        FText: FnMut(&str),
    {
        let sanitized = sanitize_messages_for_request(messages);
        let mut payload = serde_json::json!({
            "model": model,
            "messages": sanitized.as_ref(),
            "stream": true
        });
        if self.provider.should_send_temperature()
            && let Some(temp) = temperature
        {
            payload["temperature"] = serde_json::json!(temp);
        }
        if self.provider.should_use_max_completion_tokens() {
            payload["max_completion_tokens"] = serde_json::json!(max_tokens);
        } else {
            payload["max_tokens"] = serde_json::json!(max_tokens);
        }
        if self.provider.should_include_usage() {
            payload["stream_options"] = serde_json::json!({"include_usage": true});
        }
        if let Some(t) = tools
            && !t.is_empty()
        {
            payload["tools"] = serde_json::Value::Array(t.to_vec());
        }
        if self.provider.should_send_reasoning_effort()
            && let Some(eff) = reasoning_effort
            && !eff.is_empty()
        {
            payload["reasoning_effort"] = serde_json::Value::String(eff.to_string());
        }

        let url = self
            .provider
            .endpoint_url("/v1/chat/completions", self.provider.chat_path.as_deref());
        let headers = self.resolve_auth_headers(false)?;
        let stream_started = Instant::now();
        let send_fut = self.http.post(&url).headers(headers).json(&payload).send();
        tokio::pin!(send_fut);
        let mut resp = loop {
            if cancel.load(Ordering::Relaxed) {
                return Ok(StreamTurnResult {
                    content: String::new(),
                    reasoning_content: String::new(),
                    tool_calls: Vec::new(),
                    extra_fields: serde_json::Map::new(),
                    perf: None,
                    finish_reason: None,
                    cancelled: true,
                });
            }
            tokio::select! {
                res = &mut send_fut => {
                    break res.map_err(|e| format!("failed to connect to {}: {e}", self.base_url))?;
                }
                _ = tokio::time::sleep(Duration::from_millis(120)) => {
                    on_tick();
                }
            }
        };
        if resp.status() == reqwest::StatusCode::UNAUTHORIZED && self.provider.auth_cmd.is_some() {
            self.invalidate_auth_cache();
            let headers2 = self.resolve_auth_headers(true)?;
            resp = self
                .http
                .post(&url)
                .headers(headers2)
                .json(&payload)
                .send()
                .await
                .map_err(|e| format!("failed to connect to {}: {e}", self.base_url))?;
        }
        if !resp.status().is_success() {
            let st = resp.status();
            let txt = resp.text().await.unwrap_or_default();
            return Err(format!("server error {st}: {txt}"));
        }

        let mut raw_tail: Vec<u8> = Vec::with_capacity(8);
        let mut buf = String::with_capacity(4096);
        let mut batch_text = String::with_capacity(512);
        let mut content = String::new();
        let mut reasoning_content = String::new();
        let mut tc_map: Vec<ToolCallDelta> = Vec::new();
        let mut msg_extra: serde_json::Map<String, serde_json::Value> = serde_json::Map::new();
        let mut perf: Option<StreamPerf> = None;
        let mut finish_reason: Option<String> = None;
        let mut cancelled = false;
        let mut saw_done = false;
        let mut first_token_at: Option<Instant> = None;

        'outer: loop {
            if cancel.load(Ordering::Relaxed) {
                cancelled = true;
                break;
            }
            // Pin `resp.chunk()` across 120ms tick/cancel checks so the underlying HTTP body future
            // is NEVER dropped/recreated mid-prefill.
            let chunk_fut = resp.chunk();
            tokio::pin!(chunk_fut);
            let next_chunk = loop {
                if cancel.load(Ordering::Relaxed) {
                    cancelled = true;
                    break 'outer;
                }
                tokio::select! {
                    res = &mut chunk_fut => break res.map_err(|e| e.to_string())?,
                    _ = tokio::time::sleep(Duration::from_millis(120)) => {
                        on_tick();
                    }
                }
            };
            let Some(chunk) = next_chunk else {
                // Flush any leftover UTF-8 bytes and trailing non-newline SSE line on EOF.
                if !raw_tail.is_empty() {
                    buf.push_str(&String::from_utf8_lossy(&raw_tail));
                    raw_tail.clear();
                }
                if !buf.trim().is_empty() {
                    buf.push('\n');
                } else {
                    break;
                }
                // Process final buffered line(s), then exit loop.
                let mut consumed = 0usize;
                batch_text.clear();
                while let Some(rel) = buf[consumed..].find('\n') {
                    let line = buf[consumed..consumed + rel].trim();
                    consumed += rel + 1;
                    let Some(data) = line.strip_prefix("data:") else {
                        continue;
                    };
                    let data = data.trim();
                    if data == "[DONE]" {
                        saw_done = true;
                        continue;
                    }
                    if let Ok(evt) = serde_json::from_str::<serde_json::Value>(data) {
                        if let Some(err) = evt.get("error") {
                            return Err(format!("server error: {err}"));
                        }
                        if let Some(choice0) = evt
                            .get("choices")
                            .and_then(|c| c.as_array())
                            .and_then(|a| a.first())
                        {
                            apply_choice_delta(
                                choice0,
                                &mut content,
                                &mut reasoning_content,
                                &mut batch_text,
                                &mut tc_map,
                                &mut msg_extra,
                                &mut finish_reason,
                            );
                        }
                    }
                }
                if !batch_text.is_empty() {
                    on_text(&batch_text);
                }
                break;
            };
            // UTF-8-safe chunk decode: carry incomplete trailing multibyte sequences (1-3 bytes)
            // across TCP packet boundaries so Unicode never corrupts into U+FFFD!
            let bytes_slice: &[u8] = if raw_tail.is_empty() {
                &chunk
            } else {
                raw_tail.extend_from_slice(&chunk);
                &raw_tail
            };
            match std::str::from_utf8(bytes_slice) {
                Ok(s) => {
                    buf.push_str(s);
                    raw_tail.clear();
                }
                Err(e) => {
                    let valid = e.valid_up_to();
                    if valid > 0 {
                        buf.push_str(&String::from_utf8_lossy(&bytes_slice[..valid]));
                    }
                    if e.error_len().is_none() {
                        // Incomplete UTF-8 sequence at end of TCP packet: carry into next chunk.
                        let rem = bytes_slice[valid..].to_vec();
                        raw_tail = rem;
                    } else {
                        // Truly invalid byte sequence: lossy-decode the rest.
                        buf.push_str(&String::from_utf8_lossy(&bytes_slice[valid..]));
                        raw_tail.clear();
                    }
                }
            }
            let mut consumed = 0usize;
            batch_text.clear();
            while let Some(rel) = buf[consumed..].find('\n') {
                let line = buf[consumed..consumed + rel].trim();
                consumed += rel + 1;
                let Some(data) = line.strip_prefix("data:") else {
                    continue;
                };
                let data = data.trim();
                if data.is_empty() {
                    continue;
                }
                if data == "[DONE]" {
                    saw_done = true;
                    continue;
                }
                let Ok(evt) = serde_json::from_str::<serde_json::Value>(data) else {
                    continue;
                };
                if let Some(err) = evt.get("error") {
                    if !batch_text.is_empty() {
                        on_text(&batch_text);
                    }
                    return Err(format!("server error: {err}"));
                }
                if let Some(st) = evt.get("nk_status") {
                    if !batch_text.is_empty() {
                        on_text(&batch_text);
                        batch_text.clear();
                    }
                    let phase = st.get("phase").and_then(|v| v.as_str()).unwrap_or("");
                    match phase {
                        "loading" => on_status("Loading model into GPU..."),
                        "queued" => on_status("Queued behind active request..."),
                        "prefill" => {
                            let done = st.get("done").and_then(|v| v.as_u64()).unwrap_or(0);
                            let total = st.get("total").and_then(|v| v.as_u64()).unwrap_or(0);
                            let tok_s = st.get("tok_s").and_then(|v| v.as_f64()).unwrap_or(0.0);
                            let msg = if total > 0 && done >= total {
                                if tok_s > 0.5 {
                                    format!("Thinking / generating... (prompt {total} tok · {tok_s:.0} tok/s)")
                                } else {
                                    format!("Thinking / generating... (prompt {total} tok)")
                                }
                            } else if done == 0 && total > 0 {
                                format!("Reading prompt (0/{total} tok)...")
                            } else if let Some(pct) = (done * 100).checked_div(total) {
                                if tok_s > 0.5 {
                                    format!("Reading prompt {done}/{total} tok ({pct}% · {tok_s:.0} tok/s)")
                                } else {
                                    format!("Reading prompt {done}/{total} tok ({pct}%)")
                                }
                            } else {
                                format!("Reading prompt ({done} tok)...")
                            };
                            on_status(&msg);
                        }
                        "tool_call" => {
                            let toks = st.get("tokens").and_then(|v| v.as_u64()).unwrap_or(0);
                            if let Some(t) = st.get("tool").and_then(|v| v.as_str()).filter(|s| !s.is_empty()) {
                                let msg = format!("tool-call:{t} ({toks} tok)");
                                on_status(&msg);
                            } else {
                                let msg = format!("tool-call ({toks} tok)");
                                on_status(&msg);
                            }
                        }
                        _ => {}
                    }
                }
                if let Some(u) = evt.get("usage") {
                    let entry = perf.get_or_insert_with(StreamPerf::default);
                    if let Some(pt) = u.get("prompt_tokens").and_then(|v| v.as_u64()) {
                        entry.prompt_tokens = pt as usize;
                    }
                    if let Some(ct) = u.get("completion_tokens").and_then(|v| v.as_u64()) {
                        entry.generated_tokens = ct as usize;
                    }
                }
                if let Some(p) = evt.get("nk_perf") {
                    let entry = perf.get_or_insert_with(StreamPerf::default);
                    if let Some(pt) = p.get("prompt_tokens").and_then(|v| v.as_u64()) {
                        entry.prompt_tokens = pt as usize;
                    }
                    if let Some(gt) = p.get("generated_tokens").and_then(|v| v.as_u64()) {
                        entry.generated_tokens = gt as usize;
                    }
                    if let Some(tps) = p.get("decode_tok_s").and_then(|v| v.as_f64()) {
                        entry.decode_tok_s = tps;
                    }
                    if let Some(ms) = p.get("max_seq_len").and_then(|v| v.as_u64()) {
                        entry.max_seq_len = ms as usize;
                    }
                }
                if let Some(choice0) = evt
                    .get("choices")
                    .and_then(|c| c.as_array())
                    .and_then(|a| a.first())
                {
                    apply_choice_delta(
                        choice0,
                        &mut content,
                        &mut reasoning_content,
                        &mut batch_text,
                        &mut tc_map,
                        &mut msg_extra,
                        &mut finish_reason,
                    );
                }
            }
            if consumed > 0 {
                buf.drain(..consumed);
                if buf.is_empty() && buf.capacity() > 65_536 {
                    buf.shrink_to(4096);
                }
            }
            if (!batch_text.is_empty() || !tc_map.is_empty()) && first_token_at.is_none() {
                first_token_at = Some(Instant::now());
            }
            if !batch_text.is_empty() {
                on_text(&batch_text);
                if batch_text.capacity() > 65_536 {
                    batch_text.clear();
                    batch_text.shrink_to(512);
                }
            }
        }

        // Record TTFT & wall-clock decode tok/s for remote/Google Cloud gateways that return `usage` without `nk_perf`.
        if let Some(ref mut p) = perf {
            if let Some(ft) = first_token_at {
                p.ttft_ms = ft.duration_since(stream_started).as_secs_f64() * 1000.0;
            }
            if p.decode_tok_s <= 0.0 && p.generated_tokens > 0 {
                let elapsed = first_token_at
                    .unwrap_or(stream_started)
                    .elapsed()
                    .as_secs_f64()
                    .max(0.05);
                p.decode_tok_s = p.generated_tokens as f64 / elapsed;
            }
        }

        let tool_calls: Vec<ToolCallDelta> = tc_map.into_iter().filter(|t| !t.name.is_empty()).collect();
        if !cancelled && !saw_done && tool_calls.is_empty() && perf.is_none() && finish_reason.is_none() {
            let stage = if content.is_empty() {
                "before responding"
            } else {
                "unexpectedly mid-response"
            };
            let hint = if self.is_local_nulkast() {
                "run `docker logs --tail 30 nulkast-llm-ui` — possible GPU OOM, CUDA fault, or container restart"
            } else {
                "check corporate gateway availability, token expiry, or model access permissions"
            };
            return Err(format!("server closed SSE stream {stage} ({hint})"));
        }

        Ok(StreamTurnResult {
            content,
            reasoning_content,
            tool_calls,
            extra_fields: msg_extra,
            perf,
            finish_reason,
            cancelled,
        })
    }
}

/// Deep-merge non-null provider extension fields from `src` into `dst`, skipping standard keys.
fn merge_extra_object(
    dst: &mut serde_json::Map<String, serde_json::Value>,
    src: &serde_json::Map<String, serde_json::Value>,
    skip_keys: &[&str],
) {
    for (k, v) in src {
        if v.is_null() || skip_keys.contains(&k.as_str()) {
            continue;
        }
        if let serde_json::Value::Object(src_inner) = v
            && let Some(serde_json::Value::Object(dst_inner)) = dst.get_mut(k)
        {
            merge_extra_object(dst_inner, src_inner, &[]);
        } else {
            dst.insert(k.clone(), v.clone());
        }
    }
}

fn apply_choice_delta(
    choice0: &serde_json::Value,
    content: &mut String,
    reasoning_content: &mut String,
    batch_text: &mut String,
    tc_map: &mut Vec<ToolCallDelta>,
    msg_extra: &mut serde_json::Map<String, serde_json::Value>,
    finish_reason: &mut Option<String>,
) {
    if let Some(fr) = choice0.get("finish_reason").and_then(|v| v.as_str())
        && !fr.is_empty()
    {
        *finish_reason = Some(fr.to_string());
    }
    let Some(delta) = choice0.get("delta").or_else(|| choice0.get("message")) else {
        return;
    };
    if let Some(rc) = delta.get("reasoning_content").and_then(|v| v.as_str())
        && !rc.is_empty()
    {
        reasoning_content.push_str(rc);
        batch_text.push_str(rc);
    }
    if let Some(c) = delta.get("content").and_then(|v| v.as_str())
        && !c.is_empty()
    {
        content.push_str(c);
        batch_text.push_str(c);
    }
    if let Some(delta_obj) = delta.as_object() {
        merge_extra_object(
            msg_extra,
            delta_obj,
            &["role", "content", "reasoning_content", "tool_calls", "refusal"],
        );
    }
    if let Some(tcs) = delta.get("tool_calls").and_then(|v| v.as_array()) {
        for tc in tcs {
            let idx = if let Some(explicit) = tc.get("index").and_then(|v| v.as_u64()) {
                explicit as usize
            } else if let Some(new_id) = tc.get("id").and_then(|v| v.as_str()).filter(|s| !s.is_empty()) {
                if let Some(pos) = tc_map.iter().position(|existing| existing.id == new_id) {
                    pos
                } else {
                    tc_map.len()
                }
            } else {
                tc_map.len().saturating_sub(1)
            };
            while tc_map.len() <= idx {
                tc_map.push(ToolCallDelta {
                    id: format!("call_{}", tc_map.len()),
                    name: String::new(),
                    arguments: String::new(),
                    extra_fields: serde_json::Map::new(),
                    function_extra_fields: serde_json::Map::new(),
                });
            }
            if let Some(id) = tc.get("id").and_then(|v| v.as_str())
                && !id.is_empty()
            {
                tc_map[idx].id = id.to_string();
            }
            if let Some(tc_obj) = tc.as_object() {
                merge_extra_object(
                    &mut tc_map[idx].extra_fields,
                    tc_obj,
                    &["index", "id", "type", "function"],
                );
            }
            if let Some(f) = tc.get("function") {
                if let Some(n) = f.get("name").and_then(|v| v.as_str()) {
                    tc_map[idx].name.push_str(n);
                }
                if let Some(a) = f.get("arguments").and_then(|v| v.as_str()) {
                    tc_map[idx].arguments.push_str(a);
                }
                if let Some(f_obj) = f.as_object() {
                    merge_extra_object(
                        &mut tc_map[idx].function_extra_fields,
                        f_obj,
                        &["name", "arguments"],
                    );
                }
            }
        }
    }
}

/// Extract model IDs from OpenAI (`{"data":[{"id":...}]}`), Ollama (`{"models":[{"name":...}]}`),
/// or raw array (`[{"id":...}]`) gateway responses.
fn extract_model_ids(val: &serde_json::Value) -> Vec<String> {
    let mut names = Vec::new();
    let push_entry = |m: &serde_json::Value, out: &mut Vec<String>| {
        if let Some(id) = m
            .get("id")
            .or_else(|| m.get("name"))
            .or_else(|| m.get("model"))
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty())
        {
            if !out.iter().any(|x| x == id) {
                out.push(id.to_string());
            }
        } else if let Some(s) = m.as_str().filter(|s| !s.is_empty())
            && !out.iter().any(|x| x == s)
        {
            out.push(s.to_string());
        }
    };
    if let Some(arr) = val.get("data").and_then(|d| d.as_array()) {
        for m in arr {
            push_entry(m, &mut names);
        }
    } else if let Some(arr) = val.get("models").and_then(|d| d.as_array()) {
        for m in arr {
            push_entry(m, &mut names);
        }
    } else if let Some(arr) = val.as_array() {
        for m in arr {
            push_entry(m, &mut names);
        }
    }
    names
}

/// Fast-path zero-copy check + full sanitizer for outgoing `messages` right before `POST /chat/completions`.
/// Guarantees strict Gemini / Vertex AI / OpenAI / Anthropic wire invariants:
/// - NEVER ends with a model (`assistant`) turn (`400 INVALID_ARGUMENT: requests ending with a model turn are not supported`)
/// - NEVER contains orphaned `tool` messages without a preceding `assistant(tool_calls)`
/// - NEVER contains dangling `assistant(tool_calls)` with missing `tool_call_id` responses (synthesizes missing
///   responses if partially recorded, or strips dangling `tool_calls` if 0 responses were recorded)
/// - NEVER contains empty non-tool `assistant` turns
///
/// When `messages` is already valid (the 99.99% common case), returns `Cow::Borrowed(messages)` with ZERO clones!
fn has_non_empty_content(msg: &serde_json::Value) -> bool {
    match msg.get("content") {
        Some(serde_json::Value::String(s)) => !s.trim().is_empty(),
        Some(serde_json::Value::Array(a)) => !a.is_empty(),
        _ => false,
    }
}

fn messages_need_sanitizing(messages: &[serde_json::Value]) -> bool {
    let mut idx = 0usize;
    while idx < messages.len() {
        let role = messages[idx].get("role").and_then(|v| v.as_str()).unwrap_or("");
        match role {
            "tool" => return true, // Orphaned tool outside an assistant(tool_calls) group
            "assistant" => {
                let tcs = messages[idx].get("tool_calls").and_then(|v| v.as_array());
                if let Some(arr) = tcs
                    && !arr.is_empty()
                {
                    let mut end = idx + 1;
                    while end < messages.len()
                        && messages[end].get("role").and_then(|v| v.as_str()) == Some("tool")
                    {
                        end += 1;
                    }
                    let tool_slice = &messages[idx + 1..end];
                    if tool_slice.len() != arr.len() {
                        return true;
                    }
                    for tc in arr {
                        let Some(tc_id) = tc.get("id").and_then(|v| v.as_str()) else {
                            return true;
                        };
                        if !tool_slice
                            .iter()
                            .any(|tm| tm.get("tool_call_id").and_then(|v| v.as_str()) == Some(tc_id))
                        {
                            return true;
                        }
                    }
                    idx = end;
                    continue;
                }
                if !has_non_empty_content(&messages[idx]) {
                    return true;
                }
                idx += 1;
            }
            _ => idx += 1,
        }
    }
    messages
        .last()
        .and_then(|m| m.get("role"))
        .and_then(|v| v.as_str())
        == Some("assistant")
}

fn sanitize_messages_for_request<'a>(
    messages: &'a [serde_json::Value],
) -> std::borrow::Cow<'a, [serde_json::Value]> {
    if !messages_need_sanitizing(messages) {
        return std::borrow::Cow::Borrowed(messages);
    }

    let mut out: Vec<serde_json::Value> = Vec::with_capacity(messages.len() + 2);
    let mut idx = 0usize;
    while idx < messages.len() {
        let msg = &messages[idx];
        let role = msg.get("role").and_then(|v| v.as_str()).unwrap_or("");
        match role {
            "tool" => {
                // Orphaned tool message with no owning assistant(tool_calls): skip.
                idx += 1;
            }
            "assistant" => {
                let tcs = msg.get("tool_calls").and_then(|v| v.as_array());
                if let Some(arr) = tcs
                    && !arr.is_empty()
                {
                    let mut end = idx + 1;
                    while end < messages.len()
                        && messages[end].get("role").and_then(|v| v.as_str()) == Some("tool")
                    {
                        end += 1;
                    }
                    let tool_slice = &messages[idx + 1..end];
                    if tool_slice.is_empty() {
                        // Dangling assistant(tool_calls) with 0 responses (e.g. crashed session):
                        // strip `tool_calls` and keep only non-empty text if present.
                        let mut cleaned = msg.clone();
                        if let Some(obj) = cleaned.as_object_mut() {
                            obj.remove("tool_calls");
                        }
                        if has_non_empty_content(&cleaned) {
                            out.push(cleaned);
                        }
                    } else {
                        // Emit assistant(tool_calls) + exact 1-to-1 tool responses in declared order,
                        // synthesizing placeholders for any missing tool_call_id from a partial crash.
                        out.push(msg.clone());
                        for tc in arr {
                            let tc_id = tc.get("id").and_then(|v| v.as_str()).unwrap_or("");
                            let tc_name = tc
                                .pointer("/function/name")
                                .and_then(|v| v.as_str())
                                .unwrap_or("tool");
                            if let Some(found) = tool_slice
                                .iter()
                                .find(|tm| tm.get("tool_call_id").and_then(|v| v.as_str()) == Some(tc_id))
                            {
                                out.push(found.clone());
                            } else {
                                out.push(serde_json::json!({
                                    "role": "tool",
                                    "tool_call_id": tc_id,
                                    "name": tc_name,
                                    "content": "[interrupted: tool result unavailable]"
                                }));
                            }
                        }
                    }
                    idx = end;
                } else {
                    if has_non_empty_content(msg) {
                        out.push(msg.clone());
                    }
                    idx += 1;
                }
            }
            _ => {
                out.push(msg.clone());
                idx += 1;
            }
        }
    }

    // Strict Gemini/Vertex invariant: requests MUST NOT end with a model (`assistant`) turn!
    if out
        .last()
        .and_then(|m| m.get("role"))
        .and_then(|v| v.as_str())
        == Some("assistant")
    {
        out.push(serde_json::json!({
            "role": "user",
            "content": "Continue."
        }));
    }
    std::borrow::Cow::Owned(out)
}

#[allow(dead_code)]
#[derive(Debug, Deserialize)]
pub struct HealthResp {
    pub status: String,
    pub backend: String,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preserves_gemini_thought_signature_and_litellm_provider_fields_across_sse_chunks() {
        let mut content = String::new();
        let mut reasoning = String::new();
        let mut batch = String::new();
        let mut tcs: Vec<ToolCallDelta> = Vec::new();
        let mut msg_extra = serde_json::Map::new();
        let mut finish = None;

        // Chunk 1: Gemini/Vertex OpenAI-compat tool call with extra_content.google.thought_signature + LiteLLM provider_specific_fields
        let c1 = serde_json::json!({
            "delta": {
                "role": "assistant",
                "provider_specific_fields": {"thought_signature": "msg-sig-1"},
                "tool_calls": [{
                    "index": 0,
                    "id": "call_gem_1",
                    "type": "function",
                    "extra_content": {"google": {"thought_signature": "sig-gemini-neon-999"}},
                    "provider_specific_fields": {"thought_signature": "sig-gemini-neon-999"},
                    "function": {"name": "list_dir", "arguments": "{\"path\":"}
                }]
            }
        });
        // Chunk 2: Arguments continuation with null extra_content (must NOT clobber chunk 1's signature!)
        let c2 = serde_json::json!({
            "delta": {
                "tool_calls": [{
                    "index": 0,
                    "extra_content": null,
                    "function": {"arguments": "\".\"}"}
                }]
            },
            "finish_reason": "tool_calls"
        });
        apply_choice_delta(&c1, &mut content, &mut reasoning, &mut batch, &mut tcs, &mut msg_extra, &mut finish);
        apply_choice_delta(&c2, &mut content, &mut reasoning, &mut batch, &mut tcs, &mut msg_extra, &mut finish);

        assert_eq!(tcs.len(), 1);
        assert_eq!(tcs[0].id, "call_gem_1");
        assert_eq!(tcs[0].name, "list_dir");
        assert_eq!(tcs[0].arguments, r#"{"path":"."}"#);

        let replayed = tcs[0].to_openai_json();
        assert_eq!(
            replayed.pointer("/extra_content/google/thought_signature").and_then(|v| v.as_str()),
            Some("sig-gemini-neon-999")
        );
        assert_eq!(
            replayed.pointer("/provider_specific_fields/thought_signature").and_then(|v| v.as_str()),
            Some("sig-gemini-neon-999")
        );
        assert_eq!(
            msg_extra.get("provider_specific_fields").and_then(|v| v.get("thought_signature")).and_then(|v| v.as_str()),
            Some("msg-sig-1")
        );
        assert_eq!(finish.as_deref(), Some("tool_calls"));
    }

    #[test]
    fn sanitize_messages_prevents_trailing_model_turn_and_dangling_tools() {
        // 1. Valid history with Gemini thought_signature + tool response passes through ZERO-COPY (Cow::Borrowed).
        let valid = vec![
            serde_json::json!({"role": "system", "content": "sys"}),
            serde_json::json!({"role": "user", "content": "hi"}),
            serde_json::json!({
                "role": "assistant",
                "content": "",
                "tool_calls": [{
                    "id": "c1",
                    "type": "function",
                    "extra_content": {"google": {"thought_signature": "sig-1"}},
                    "function": {"name": "list_dir", "arguments": "{}"}
                }]
            }),
            serde_json::json!({"role": "tool", "tool_call_id": "c1", "name": "list_dir", "content": "a.rs"}),
        ];
        let s_valid = sanitize_messages_for_request(&valid);
        assert!(matches!(s_valid, std::borrow::Cow::Borrowed(_)), "valid history must take zero-copy fast path");
        assert_eq!(s_valid.as_ref(), valid.as_slice());

        // 2. History ending with a model (`assistant`) turn gets a trailing `user` turn so Gemini never 400s.
        let trailing_model = vec![
            serde_json::json!({"role": "system", "content": "sys"}),
            serde_json::json!({"role": "user", "content": "summary"}),
            serde_json::json!({"role": "assistant", "content": "Understood."}),
        ];
        let fixed = sanitize_messages_for_request(&trailing_model);
        assert_eq!(fixed.last().and_then(|m| m.get("role")).and_then(|v| v.as_str()), Some("user"));

        // 3. Partial tool burst (only 1 of 2 tool_call_ids recorded) synthesizes the missing tool response 1-to-1.
        let partial = vec![
            serde_json::json!({"role": "system", "content": "sys"}),
            serde_json::json!({"role": "user", "content": "read 2"}),
            serde_json::json!({
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": "{}"}},
                    {"id": "c2", "type": "function", "function": {"name": "list_dir", "arguments": "{}"}}
                ]
            }),
            serde_json::json!({"role": "tool", "tool_call_id": "c1", "name": "read_file", "content": "ok"}),
        ];
        let reconciled = sanitize_messages_for_request(&partial);
        assert_eq!(reconciled.len(), 5);
        assert_eq!(reconciled[3]["tool_call_id"], "c1");
        assert_eq!(reconciled[4]["tool_call_id"], "c2");
        assert_eq!(reconciled[4]["role"], "tool");

        // 4. Orphaned leading `tool` + dangling `assistant(tool_calls)` + empty assistant at end are cleaned safely.
        let broken = vec![
            serde_json::json!({"role": "system", "content": "sys"}),
            serde_json::json!({"role": "tool", "tool_call_id": "orphan", "content": "junk"}),
            serde_json::json!({"role": "user", "content": "inspect"}),
            serde_json::json!({"role": "assistant", "content": "   "}),
            serde_json::json!({
                "role": "assistant",
                "content": "",
                "tool_calls": [{"id": "c_dangling", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}]
            }),
        ];
        let cleaned = sanitize_messages_for_request(&broken);
        assert_eq!(cleaned.len(), 2);
        assert_eq!(cleaned[0]["role"], "system");
        assert_eq!(cleaned[1]["role"], "user");
    }
}
