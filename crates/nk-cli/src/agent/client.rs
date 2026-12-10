//! Async HTTP + SSE streaming client for the local NulKast-LLM server (`:8205`).

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

use serde::Deserialize;

#[derive(Debug, Clone)]
pub struct ToolCallDelta {
    pub id: String,
    pub name: String,
    pub arguments: String,
}

#[derive(Debug, Clone, Default)]
pub struct StreamPerf {
    pub prompt_tokens: usize,
    pub generated_tokens: usize,
    pub decode_tok_s: f64,
    pub max_seq_len: usize,
}

#[derive(Debug, Clone)]
pub struct StreamTurnResult {
    pub content: String,
    pub tool_calls: Vec<ToolCallDelta>,
    pub perf: Option<StreamPerf>,
    pub finish_reason: Option<String>,
    pub cancelled: bool,
}

#[derive(Debug, Clone)]
pub struct NkClient {
    base_url: String,
    http: reqwest::Client,
}

impl NkClient {
    pub fn new(base_url: String) -> Self {
        let http = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(5))
            .tcp_nodelay(true)
            .pool_idle_timeout(Duration::from_secs(60))
            .pool_max_idle_per_host(4)
            .build()
            .unwrap_or_else(|_| reqwest::Client::new());
        Self {
            base_url: base_url.trim_end_matches('/').to_string(),
            http,
        }
    }

    pub async fn get_json(&self, path: &str) -> Result<serde_json::Value, String> {
        let url = format!("{}{path}", self.base_url);
        let resp = self.http.get(&url).send().await.map_err(|e| e.to_string())?;
        if !resp.status().is_success() {
            return Err(format!("HTTP {} on {path}", resp.status()));
        }
        resp.json().await.map_err(|e| e.to_string())
    }

    pub async fn post_json(&self, path: &str, body: &serde_json::Value) -> Result<serde_json::Value, String> {
        let url = format!("{}{path}", self.base_url);
        let resp = self
            .http
            .post(&url)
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
        let url = format!("{}{path}", self.base_url);
        let resp = self
            .http
            .delete(&url)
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
        let val = self.get_json("/v1/models").await?;
        let mut names = Vec::new();
        if let Some(arr) = val.get("data").and_then(|d| d.as_array()) {
            for m in arr {
                if let Some(id) = m.get("id").and_then(|v| v.as_str()) {
                    names.push(id.to_string());
                }
            }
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
        temperature: f32,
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
        let mut payload = serde_json::json!({
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": true
        });
        if let Some(t) = tools
            && !t.is_empty()
        {
            payload["tools"] = serde_json::Value::Array(t.to_vec());
        }
        if let Some(eff) = reasoning_effort
            && !eff.is_empty()
        {
            payload["reasoning_effort"] = serde_json::Value::String(eff.to_string());
        }

        let url = format!("{}/v1/chat/completions", self.base_url);
        let send_fut = self.http.post(&url).json(&payload).send();
        tokio::pin!(send_fut);
        let mut resp = loop {
            if cancel.load(Ordering::Relaxed) {
                return Ok(StreamTurnResult {
                    content: String::new(),
                    tool_calls: Vec::new(),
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
        if !resp.status().is_success() {
            let st = resp.status();
            let txt = resp.text().await.unwrap_or_default();
            return Err(format!("server error {st}: {txt}"));
        }

        let mut raw_tail: Vec<u8> = Vec::with_capacity(8);
        let mut buf = String::with_capacity(4096);
        let mut batch_text = String::with_capacity(512);
        let mut content = String::new();
        let mut tc_map: Vec<ToolCallDelta> = Vec::new();
        let mut perf: Option<StreamPerf> = None;
        let mut finish_reason: Option<String> = None;
        let mut cancelled = false;
        let mut saw_done = false;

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
                        if let Some(c) = evt
                            .pointer("/choices/0/delta/content")
                            .and_then(|v| v.as_str())
                            .filter(|s| !s.is_empty())
                        {
                            content.push_str(c);
                            batch_text.push_str(c);
                        }
                        if let Some(fr) = evt
                            .pointer("/choices/0/finish_reason")
                            .and_then(|v| v.as_str())
                            .filter(|s| !s.is_empty())
                        {
                            finish_reason = Some(fr.to_string());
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
                    if let Some(fr) = choice0.get("finish_reason").and_then(|v| v.as_str())
                        && !fr.is_empty()
                    {
                        finish_reason = Some(fr.to_string());
                    }
                    if let Some(delta) = choice0.get("delta") {
                        if let Some(rc) = delta.get("reasoning_content").and_then(|v| v.as_str())
                            && !rc.is_empty()
                        {
                            batch_text.push_str(rc);
                        }
                        if let Some(c) = delta.get("content").and_then(|v| v.as_str())
                            && !c.is_empty()
                        {
                            content.push_str(c);
                            batch_text.push_str(c);
                        }
                        if let Some(tcs) = delta.get("tool_calls").and_then(|v| v.as_array()) {
                            for tc in tcs {
                                let idx = tc.get("index").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
                                while tc_map.len() <= idx {
                                    tc_map.push(ToolCallDelta {
                                        id: format!("call_{}", tc_map.len()),
                                        name: String::new(),
                                        arguments: String::new(),
                                    });
                                }
                                if let Some(id) = tc.get("id").and_then(|v| v.as_str())
                                    && !id.is_empty()
                                {
                                    tc_map[idx].id = id.to_string();
                                }
                                if let Some(f) = tc.get("function") {
                                    if let Some(n) = f.get("name").and_then(|v| v.as_str()) {
                                        tc_map[idx].name.push_str(n);
                                    }
                                    if let Some(a) = f.get("arguments").and_then(|v| v.as_str()) {
                                        tc_map[idx].arguments.push_str(a);
                                    }
                                }
                            }
                        }
                    }
                }
            }
            if consumed > 0 {
                buf.drain(..consumed);
                if buf.is_empty() && buf.capacity() > 65_536 {
                    buf.shrink_to(4096);
                }
            }
            if !batch_text.is_empty() {
                on_text(&batch_text);
                if batch_text.capacity() > 65_536 {
                    batch_text.clear();
                    batch_text.shrink_to(512);
                }
            }
        }

        let tool_calls: Vec<ToolCallDelta> = tc_map.into_iter().filter(|t| !t.name.is_empty()).collect();
        if !cancelled && !saw_done && tool_calls.is_empty() && perf.is_none() && finish_reason.is_none() {
            let stage = if content.is_empty() {
                "before responding"
            } else {
                "unexpectedly mid-response"
            };
            return Err(format!(
                "server closed SSE stream {stage} (run `docker logs --tail 30 nulkast-llm-ui` — possible GPU OOM, CUDA fault, or container restart)"
            ));
        }

        Ok(StreamTurnResult {
            content,
            tool_calls,
            perf,
            finish_reason,
            cancelled,
        })
    }
}

#[allow(dead_code)]
#[derive(Debug, Deserialize)]
pub struct HealthResp {
    pub status: String,
    pub backend: String,
}
