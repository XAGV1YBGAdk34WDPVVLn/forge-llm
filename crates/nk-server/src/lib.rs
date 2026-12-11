//! Axum async server on :8205 implementing OpenAI /v1/* (with SSE streaming & tool_calls),
//! Ollama /api/*, concurrent Pull Jobs, Discovery Catalog, and local zero-CDN Web UI.

pub mod scheduler;

use std::convert::Infallible;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use axum::extract::{Query, State};
use axum::http::StatusCode;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{Html, IntoResponse, Json};
use axum::routing::{delete, get, post};
use axum::Router;
use nk_backend::ComputeBackend;
use nk_hub::ModelHub;
use nk_model::{ChatTurn, ModelSessionCache, SamplerConfig, ToolCall, TransformerModel};
use futures_core::Stream;
use serde::{Deserialize, Serialize};
use tokio::sync::mpsc;

#[derive(Debug, Clone, Serialize)]
pub struct PullJob {
    pub id: u64,
    pub model: String,
    pub status: String, // "downloading" | "completed" | "failed"
    pub phase: String,
    pub downloaded_bytes: u64,
    pub total_bytes: Option<u64>,
    pub percent: Option<f64>,
    pub speed_mb_s: f64,
    pub error: Option<String>,
    pub started_at: u64,
    pub finished_at: Option<u64>,
}

#[derive(Debug, Clone, Serialize)]
pub struct LastPerf {
    pub model: String,
    pub prompt_tokens: usize,
    pub cached_prompt_tokens: usize,
    pub generated_tokens: usize,
    pub prefill_ms: f64,
    pub decode_ms: f64,
    pub prefill_tok_s: f64,
    pub decode_tok_s: f64,
    pub timestamp: u64,
}

#[derive(Debug)]
pub struct LoadedModel {
    pub name: String,
    pub model: Arc<TransformerModel>,
    pub cache: Arc<Mutex<ModelSessionCache>>,
    pub vision: Option<Arc<nk_model::vision::VisionProjector>>,
}

#[derive(Debug)]
pub struct AppState {
    pub hub: ModelHub,
    pub backend: Arc<dyn ComputeBackend>,
    pub web_dir: PathBuf,
    pub loaded: Mutex<Option<LoadedModel>>,
    /// Serializes model loading/unloading so concurrent requests never double-allocate VRAM.
    pub load_lock: Mutex<()>,
    pub jobs: Mutex<Vec<PullJob>>,
    pub next_job_id: AtomicU64,
    pub last_perf: Mutex<Option<LastPerf>>,
    /// Runtime context window override (`None` = auto-recommended per model & VRAM).
    pub max_ctx_override: Mutex<Option<usize>>,
    /// Fair FIFO request scheduler with cooperative cancellation & live telemetry.
    pub scheduler: Arc<scheduler::RequestScheduler>,
}

#[derive(Debug, Deserialize)]
struct ChatMessage {
    role: String,
    #[serde(default)]
    content: serde_json::Value,
    #[serde(default)]
    tool_calls: Option<Vec<serde_json::Value>>,
}

impl ChatMessage {
    fn text_content(&self) -> String {
        match &self.content {
            serde_json::Value::String(s) => s.clone(),
            serde_json::Value::Array(parts) => {
                let mut out = Vec::new();
                for p in parts {
                    if let Some(t) = p.get("text").and_then(|t| t.as_str()) {
                        out.push(t.to_string());
                    } else if p.get("type").and_then(|t| t.as_str()) == Some("image_url") {
                        let url = p
                            .get("image_url")
                            .and_then(|iu| iu.get("url").and_then(|u| u.as_str()).or_else(|| iu.as_str()))
                            .unwrap_or("");
                        if let Ok(info) = nk_model::vision::inspect_image_url(url) {
                            let dim_s = match (info.width, info.height) {
                                (Some(w), Some(h)) => format!(" {w}x{h}"),
                                _ => String::new(),
                            };
                            out.push(format!(
                                "[image attached: {}{} ({} bytes)]",
                                info.mime, dim_s, info.byte_len
                            ));
                        }
                    }
                }
                out.join("\n")
            }
            serde_json::Value::Null => String::new(),
            other => other.to_string(),
        }
    }

    fn parsed_tool_calls(&self) -> Vec<ToolCall> {
        let Some(tcs) = &self.tool_calls else {
            return Vec::new();
        };
        let mut out = Vec::with_capacity(tcs.len());
        for tc in tcs {
            let f = tc.get("function").unwrap_or(tc);
            let Some(name) = f.get("name").and_then(|v| v.as_str()) else {
                continue;
            };
            let arguments = match f.get("arguments").or_else(|| f.get("parameters")) {
                Some(serde_json::Value::String(s)) => {
                    if s.trim().is_empty() {
                        "{}".to_owned()
                    } else {
                        s.clone()
                    }
                }
                Some(other) => other.to_string(),
                None => "{}".to_owned(),
            };
            out.push(ToolCall {
                name: name.to_owned(),
                arguments,
            });
        }
        out
    }
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum StopSeq {
    One(String),
    Many(Vec<String>),
}

impl StopSeq {
    fn into_vec(self) -> Vec<String> {
        match self {
            Self::One(s) => vec![s],
            Self::Many(v) => v,
        }
    }
}

#[derive(Debug, Deserialize)]
struct OpenAiChatReq {
    model: String,
    messages: Vec<ChatMessage>,
    #[serde(default)]
    tools: Option<Vec<serde_json::Value>>,
    #[serde(default)]
    stream: bool,
    #[serde(default, alias = "max_completion_tokens")]
    max_tokens: Option<usize>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default)]
    top_k: Option<usize>,
    #[serde(default)]
    min_p: Option<f32>,
    #[serde(default)]
    seed: Option<u64>,
    #[serde(default)]
    stop: Option<StopSeq>,
    #[serde(default)]
    response_format: Option<serde_json::Value>,
    #[serde(default)]
    grammar: Option<String>,
    #[serde(default)]
    reasoning_effort: Option<String>,
}

#[derive(Debug, Deserialize)]
struct OllamaGenerateReq {
    model: String,
    prompt: String,
    #[serde(default)]
    options: Option<OllamaOptions>,
}

#[derive(Debug, Deserialize)]
struct OllamaChatReq {
    model: String,
    messages: Vec<ChatMessage>,
    #[serde(default)]
    options: Option<OllamaOptions>,
}

#[derive(Debug, Deserialize)]
struct OllamaOptions {
    #[serde(default)]
    num_predict: Option<usize>,
    #[serde(default)]
    temperature: Option<f32>,
}

#[derive(Debug, Deserialize)]
struct PullReq {
    name: String,
}

#[derive(Debug, Default, Deserialize)]
struct ScanReq {
    #[serde(default)]
    paths: Vec<String>,
    #[serde(default)]
    register: Option<bool>,
}

#[derive(Debug, Deserialize)]
struct DiscoverQuery {
    source: Option<String>,
    category: Option<String>,
}

#[derive(Debug, Deserialize)]
struct BenchReq {
    model: String,
    #[serde(default)]
    gen_tokens: Option<usize>,
}

#[derive(Debug, Serialize)]
struct HealthResp {
    status: &'static str,
    backend: String,
    simd_isa: &'static str,
}

struct MpscSseStream {
    rx: mpsc::Receiver<Result<Event, Infallible>>,
}

impl Stream for MpscSseStream {
    type Item = Result<Event, Infallible>;
    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        self.rx.poll_recv(cx)
    }
}

fn peek_streaming_tool_name(full_out: &str) -> Option<&str> {
    // Check Qwen XML `<function=tool_name>` first, then JSON `"name": "tool_name"`.
    if let Some(idx) = full_out.rfind("<function=") {
        let rest = &full_out[idx + "<function=".len()..];
        let end = rest.find(['>', ' ', '\n', '\r'])?;
        let name = rest[..end].trim();
        if !name.is_empty() && name.len() <= 64 {
            return Some(name);
        }
    }
    if let Some(idx) = full_out.rfind("\"name\"") {
        let rest = full_out[idx + 6..].trim_start();
        let rest = rest.strip_prefix(':')?.trim_start();
        let rest = rest.strip_prefix('"')?;
        let end = rest.find('"')?;
        let name = rest[..end].trim();
        if !name.is_empty() && name.len() <= 64 {
            return Some(name);
        }
    }
    None
}

fn unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
}

/// Detect fatal, unrecoverable CUDA context faults (e.g. 700 ILLEGAL_ADDRESS, 719 LAUNCH_FAILED,
/// 702 LAUNCH_TIMEOUT). Once triggered, every subsequent CUDA call in this process fails until
/// restart, so we schedule a brief delayed exit allowing Docker `--restart unless-stopped` to
/// self-heal a fresh CUDA context in <1s after the HTTP error response flushes to the client.
fn is_fatal_cuda_context_fault(err: &str) -> bool {
    err.contains("code 700")
        || err.contains("code 702")
        || err.contains("code 719")
        || err.contains("ILLEGAL_ADDRESS")
}

fn maybe_self_heal_cuda_fault(err: &str) {
    if is_fatal_cuda_context_fault(err) {
        tracing::error!(
            "Fatal CUDA context fault detected ({err}); exiting in 200ms so Docker restarts with a fresh GPU context."
        );
        std::thread::spawn(|| {
            std::thread::sleep(std::time::Duration::from_millis(200));
            std::process::exit(1);
        });
    }
}

fn get_or_load_model(
    state: &Arc<AppState>,
    model_name: &str,
) -> Result<(Arc<TransformerModel>, Arc<Mutex<ModelSessionCache>>), String> {
    // Fast path: already loaded (microsecond lock, never blocks `/api/diagnostics`).
    {
        let guard = state.loaded.lock().map_err(|e| e.to_string())?;
        if let Some(ref loaded) = *guard
            && loaded.name == model_name
        {
            return Ok((Arc::clone(&loaded.model), Arc::clone(&loaded.cache)));
        }
    }
    // Slow path: serialize model swaps with `load_lock` so two concurrent requests never
    // load two copies of a 14 GiB model into VRAM at the same time (which causes WDDM thrash!).
    let _load_guard = state.load_lock.lock().map_err(|e| e.to_string())?;
    {
        let mut guard = state.loaded.lock().map_err(|e| e.to_string())?;
        if let Some(ref loaded) = *guard
            && loaded.name == model_name
        {
            return Ok((Arc::clone(&loaded.model), Arc::clone(&loaded.cache)));
        }
        // Drop any previously loaded model BEFORE loading the new one so 100% of its VRAM
        // (weights, KV cache, ping-pong slots) is freed before `cuMemGetInfo_v2` budgets the new model!
        *guard = None;
    }
    let path = state.hub.resolve(model_name).map_err(|e| e.to_string())?;
    let ctx_override = state.max_ctx_override.lock().ok().and_then(|g| *g);
    let model = Arc::new(
        TransformerModel::load_path_with_ctx(&path, Arc::clone(&state.backend), ctx_override)
            .map_err(|e| e.to_string())?,
    );
    let cache = Arc::new(Mutex::new(ModelSessionCache::new(&model)));
    let vision = nk_model::vision::VisionProjector::discover_for_model(&path)
        .and_then(|vp| nk_model::vision::VisionProjector::load_path(&vp).ok())
        .map(Arc::new);
    let mut guard = state.loaded.lock().map_err(|e| e.to_string())?;
    *guard = Some(LoadedModel {
        name: model_name.to_owned(),
        model: Arc::clone(&model),
        cache: Arc::clone(&cache),
        vision,
    });
    Ok((model, cache))
}

fn build_turns(messages: &[ChatMessage]) -> Vec<ChatTurn> {
    let mut turns: Vec<ChatTurn> = Vec::with_capacity(messages.len());
    for m in messages {
        let raw_content = m.text_content();
        let tool_calls = m.parsed_tool_calls();
        // If structured `tool_calls` are present on an assistant turn, strip any raw tool markup
        // echoed inside `content` so turns never duplicate tool calls and translate cleanly across models.
        let content = if !tool_calls.is_empty() {
            nk_model::extract_tool_calls(&raw_content, None).0
        } else {
            raw_content
        };
        turns.push(ChatTurn {
            role: m.role.clone(),
            content,
            tool_calls,
        });
    }
    turns
}

fn tool_names_from_defs(tools: Option<&[serde_json::Value]>) -> Vec<String> {
    let Some(t_list) = tools else {
        return Vec::new();
    };
    t_list
        .iter()
        .filter_map(|t| {
            t.get("function")
                .unwrap_or(t)
                .get("name")
                .and_then(|v| v.as_str())
                .map(str::to_owned)
        })
        .collect()
}

/// Extract tool calls from model output across all supported LLM dialects (Mistral Tekken V7,
/// Mistral V3, Qwen3.5 XML, Qwen2.5/ChatML JSON, Llama 3, DeepSeek, and fenced JSON fallback)
/// into an OpenAI-compatible `tool_calls` JSON array.
fn extract_openai_tool_calls(
    text: &str,
    allowed_tools: &[String],
) -> (String, Vec<serde_json::Value>) {
    let allowed = if allowed_tools.is_empty() {
        None
    } else {
        Some(allowed_tools)
    };
    let (cleaned, parsed) = nk_model::extract_tool_calls(text, allowed);
    let calls = parsed
        .into_iter()
        .enumerate()
        .map(|(idx, tc)| {
            serde_json::json!({
                "index": idx,
                "id": format!("call_nk_{}", idx + 1),
                "type": "function",
                "function": {
                    "name": tc.name,
                    "arguments": tc.arguments
                }
            })
        })
        .collect();
    (cleaned, calls)
}

async fn index_ui(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    let p = state.web_dir.join("index.html");
    match std::fs::read_to_string(&p) {
        Ok(html) => Html(html).into_response(),
        Err(_) => Html("<h1>NulKast-LLM</h1><p>OpenAI (/v1/*) &amp; Ollama (/api/*) server active.</p>").into_response(),
    }
}

async fn unload_model(State(state): State<Arc<AppState>>) -> Json<serde_json::Value> {
    let _load_guard = state.load_lock.lock().ok();
    let prev = state
        .loaded
        .lock()
        .ok()
        .and_then(|mut guard| guard.take().map(|m| m.name));
    Json(serde_json::json!({ "status": "ok", "unloaded": prev }))
}

async fn health(State(state): State<Arc<AppState>>) -> Json<HealthResp> {
    let info = state.backend.info();
    Json(HealthResp {
        status: "ok",
        backend: info.device,
        simd_isa: info.simd_isa,
    })
}

async fn diagnostics(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    let info = state.backend.info();
    let installed_count = state.hub.list().map(|v| v.len()).unwrap_or(0);
    let (loaded_info, prefix_cache_info, nkstream_info) = state
        .loaded
        .lock()
        .ok()
        .map(|g| {
            if let Some(ref loaded) = *g {
                let m = &loaded.model;
                let li = serde_json::json!({
                    "name": loaded.name,
                    "arch": m.config.arch_name,
                    "chat_dialect": m.tokenizer.detect_chat_dialect().as_str(),
                    "template_engine": if m.tokenizer.has_valid_jinja_template() { "jinja" } else { "dialect-fallback" },
                    "layers": m.config.n_layers,
                    "dim": m.config.dim,
                    "heads": m.config.n_heads,
                    "kv_heads": m.config.n_kv_heads,
                    "vocab": m.config.vocab_size,
                    "max_seq": m.config.max_seq_len,
                    "native_max_seq": m.config.native_max_seq_len,
                    "recommended_max_seq": m.config.recommended_max_seq_len,
                    "kv_kb_per_tok": (m.config.kv_bytes_per_token() as f64) / 1024.0
                });
                // Non-blocking `try_lock` so `/api/diagnostics` always returns in <1ms even during active generation!
                let pc = match loaded.cache.try_lock() {
                    Ok(c) => Some(serde_json::json!({
                        "cached_tokens": c.cached_tokens.len(),
                        "cache_hits": c.cache_hits,
                        "tokens_reused": c.tokens_reused,
                        "has_ssm": c.has_ssm(),
                        "kv_compactions": c.kv_compactions,
                        "kv_tokens_evicted": c.kv_tokens_evicted,
                        "busy": false
                    })),
                    Err(_) => Some(serde_json::json!({
                        "busy": true
                    })),
                };
                let fs = m.gpu_tier_stats().map(|s| {
                    serde_json::json!({
                        "kv_format": s.kv_format,
                        "vram_total_mb": s.vram_total_mb,
                        "vram_free_mb": s.vram_free_mb,
                        "tier0_layers": s.tier0_layers,
                        "tier1_streamed_layers": s.tier1_streamed_layers,
                        "kv_budget_mb": s.kv_budget_mb,
                        "weights_vram_mb": s.weights_vram_mb
                    })
                });
                (Some(li), pc, fs)
            } else {
                (None, None, None)
            }
        })
        .unwrap_or((None, None, None));
    let vram_live = state
        .backend
        .as_gpu()
        .and_then(|g| g.vram_info().ok())
        .map(|(free, total)| {
            serde_json::json!({
                "free_mb": free / (1024 * 1024),
                "total_mb": total / (1024 * 1024)
            })
        });
    let host_ram_mb = read_host_ram_mb();
    let active_jobs = state
        .jobs
        .lock()
        .map(|g| g.iter().filter(|j| j.status == "downloading").count())
        .unwrap_or(0);
    let last_perf = state.last_perf.lock().ok().and_then(|g| g.clone());
    let nvidia_dev = std::path::Path::new("/dev/nvidia0").exists()
        || std::path::Path::new("/dev/dxg").exists();
    let dri_render = std::path::Path::new("/dev/dri/renderD128").exists();
    let gpu_hint = if nvidia_dev || dri_render {
        "GPU device detected inside container"
    } else {
        "CPU mode active (no GPU passed into container). For NVIDIA GPU: run ./setup.sh --cuda"
    };

    (
        StatusCode::OK,
        Json(serde_json::json!({
            "status": "ok",
            "backend": {
                "name": info.name,
                "device": info.device,
                "simd_isa": info.simd_isa,
                "threads": info.threads
            },
            "hardware": {
                "host_ram_mb": host_ram_mb,
                "vram": vram_live
            },
            "gpu_readiness": {
                "nvidia_device": nvidia_dev,
                "dri_render_device": dri_render,
                "hint": gpu_hint
            },
            "nkstream": nkstream_info,
            "prefix_cache": prefix_cache_info,
            "installed_models": installed_count,
            "active_jobs": active_jobs,
            "loaded_model": loaded_info,
            "ctx_mode": if state.max_ctx_override.lock().ok().and_then(|g| *g).is_some() { "manual" } else { "auto" },
            "max_ctx_override": state.max_ctx_override.lock().ok().and_then(|g| *g),
            "scheduler": state.scheduler.snapshot(),
            "last_perf": last_perf
        })),
    )
}

fn read_host_ram_mb() -> usize {
    let Ok(txt) = std::fs::read_to_string("/proc/meminfo") else {
        return 0;
    };
    for line in txt.lines() {
        if let Some(rest) = line.strip_prefix("MemTotal:") {
            let kb: usize = rest
                .split_whitespace()
                .next()
                .and_then(|s| s.parse().ok())
                .unwrap_or(0);
            return kb / 1024;
        }
    }
    0
}

async fn hardware_advisor(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    let info = state.backend.info();
    let host_ram_mb = read_host_ram_mb();
    let (vram_free_mb, vram_total_mb) = state
        .backend
        .as_gpu()
        .and_then(|g| g.vram_info().ok())
        .map(|(f, t)| (f / (1024 * 1024), t / (1024 * 1024)))
        .unwrap_or((0, 0));

    let (tier_label, recommended_ctx, picks) = if vram_total_mb >= 20_000 {
        (
            "High-VRAM GPU (24GB+)",
            32_768usize,
            vec![
                serde_json::json!({"role": "Best MoE Coder (Qwen4 35B-A3B UD-Q4_K_M)", "pull": "hf:unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf", "size_gb": 35.2, "tier": "Hybrid GPU+CPU MoE"}),
                serde_json::json!({"role": "Best Agentic Coder (24B)", "pull": "hf:unsloth/Devstral-Small-2-24B-Instruct-2512-GGUF:Devstral-Small-2-24B-Instruct-2512-Q4_K_M.gguf", "size_gb": 13.4, "tier": "Tier-0 VRAM"}),
                serde_json::json!({"role": "Best Coding + Reasoning (14B Q8)", "pull": "ollama:qwen3:14b", "size_gb": 8.6, "tier": "Tier-0 VRAM"}),
                serde_json::json!({"role": "Fast Daily Driver (9B Q8)", "pull": "hf:unsloth/Qwen3.5-9B-GGUF:Qwen3.5-9B-Q8_0.gguf", "size_gb": 8.9, "tier": "Tier-0 VRAM"}),
            ],
        )
    } else if vram_total_mb >= 14_000 {
        (
            "Performance GPU (16GB VRAM + NkStream Hadamard-Q8_0)",
            16_384usize,
            vec![
                serde_json::json!({"role": "Best MoE Coder (Qwen4 35B-A3B UD-Q4_K_M)", "pull": "hf:unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf", "size_gb": 35.2, "tier": "Hybrid GPU+CPU MoE"}),
                serde_json::json!({"role": "Best Agentic Coder (24B)", "pull": "hf:unsloth/Devstral-Small-2-24B-Instruct-2512-GGUF:Devstral-Small-2-24B-Instruct-2512-Q4_K_M.gguf", "size_gb": 13.4, "tier": "Tier-0 + Ping-Pong Auto"}),
                serde_json::json!({"role": "Best 2026 All-Rounder (9B Q6_K)", "pull": "hf:unsloth/Qwen3.5-9B-GGUF:Qwen3.5-9B-Q6_K.gguf", "size_gb": 7.0, "tier": "Tier-0 VRAM (100%)"}),
                serde_json::json!({"role": "Best Pure Coder (14B)", "pull": "ollama:qwen2.5-coder:14b", "size_gb": 8.4, "tier": "Tier-0 VRAM (100%)"}),
                serde_json::json!({"role": "Fastest Daily Driver (7B)", "pull": "ollama:qwen2.5-coder:7b", "size_gb": 4.4, "tier": "Tier-0 VRAM (100%)"}),
            ],
        )
    } else if vram_total_mb >= 10_500 {
        (
            "Workstation GPU (12GB VRAM + NkStream Hadamard-Q8_0)",
            16_384usize,
            vec![
                serde_json::json!({"role": "Best MoE Coder (Qwen4 35B-A3B UD-Q4_K_M)", "pull": "hf:unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf", "size_gb": 35.2, "tier": "Hybrid GPU+CPU MoE"}),
                serde_json::json!({"role": "Best 2026 All-Rounder (9B Q6_K)", "pull": "hf:unsloth/Qwen3.5-9B-GGUF:Qwen3.5-9B-Q6_K.gguf", "size_gb": 7.0, "tier": "Tier-0 VRAM (100%)"}),
                serde_json::json!({"role": "Best Pure Coder (14B Q4)", "pull": "ollama:qwen2.5-coder:14b", "size_gb": 8.4, "tier": "Tier-0 VRAM (100%)"}),
                serde_json::json!({"role": "Fastest Daily Driver (9B Q4)", "pull": "hf:unsloth/Qwen3.5-9B-GGUF:Qwen3.5-9B-Q4_K_M.gguf", "size_gb": 5.3, "tier": "Tier-0 VRAM (100%)"}),
            ],
        )
    } else if vram_total_mb >= 7_000 {
        (
            "Mid-Range GPU (8GB VRAM + NkStream)",
            16_384usize,
            vec![
                serde_json::json!({"role": "Best 2026 All-Rounder (9B Q4)", "pull": "hf:unsloth/Qwen3.5-9B-GGUF:Qwen3.5-9B-Q4_K_M.gguf", "size_gb": 5.3, "tier": "Tier-0 VRAM"}),
                serde_json::json!({"role": "Best Pure Coder (7B)", "pull": "ollama:qwen2.5-coder:7b", "size_gb": 4.4, "tier": "Tier-0 VRAM"}),
                serde_json::json!({"role": "Fast Compact Coder (4B)", "pull": "hf:codestrate/Qwen3.5-4B-Opus-Distill-QuickThink-GGUF", "size_gb": 2.6, "tier": "Tier-0 VRAM"}),
            ],
        )
    } else if vram_total_mb >= 3_800 {
        (
            "Compact GPU (4–6GB VRAM + NkStream)",
            8_192usize,
            vec![
                serde_json::json!({"role": "Best Compact Coder (4B)", "pull": "hf:codestrate/Qwen3.5-4B-Opus-Distill-QuickThink-GGUF", "size_gb": 2.6, "tier": "Tier-0 VRAM"}),
                serde_json::json!({"role": "Fast Pure Coder (3B)", "pull": "ollama:qwen2.5-coder:3b", "size_gb": 1.9, "tier": "Tier-0 VRAM"}),
            ],
        )
    } else {
        (
            "CPU SIMD (Batched GEMM + Prefix Cache)",
            8_192usize,
            vec![
                serde_json::json!({"role": "Best Fast Coder (3B)", "pull": "ollama:qwen2.5-coder:3b", "size_gb": 1.9, "tier": "CPU AVX2"}),
                serde_json::json!({"role": "Compact Reasoning (4B)", "pull": "hf:codestrate/Qwen3.5-4B-Opus-Distill-QuickThink-GGUF", "size_gb": 2.6, "tier": "CPU AVX2"}),
                serde_json::json!({"role": "Ultra-Fast Tiny (1.5B)", "pull": "ollama:qwen2.5-coder:1.5b", "size_gb": 1.0, "tier": "CPU AVX2"}),
            ],
        )
    };

    (
        StatusCode::OK,
        Json(serde_json::json!({
            "profile": tier_label,
            "backend": info.device,
            "simd_isa": info.simd_isa,
            "vram_total_mb": vram_total_mb,
            "vram_free_mb": vram_free_mb,
            "host_ram_mb": host_ram_mb,
            "kv_format": if vram_total_mb > 0 { "Hadamard-Q8_0 (4x smaller)" } else { "F32" },
            "recommended_max_ctx": recommended_ctx,
            "recommendations": picks
        })),
    )
}

async fn bench_model(State(state): State<Arc<AppState>>, Json(req): Json<BenchReq>) -> impl IntoResponse {
    let model_name = req.model.clone();
    let gen_tokens = req.gen_tokens.unwrap_or(24).clamp(4, 128);
    let state_clone = Arc::clone(&state);

    let res = tokio::task::spawn_blocking(move || {
        let t_load = Instant::now();
        let (model, _cache) = get_or_load_model(&state_clone, &model_name)?;
        let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;
        let prompt = model
            .tokenizer
            .format_chat(None, "Count from 1 to 20 separated by spaces.");
        let cfg = SamplerConfig {
            temperature: 0.0,
            ..Default::default()
        };
        let stats = model
            .generate(&prompt, gen_tokens, cfg, |_| {})
            .map_err(|e| e.to_string())?;
        let file_bytes = state_clone
            .hub
            .resolve(&model_name)
            .ok()
            .and_then(|p| std::fs::metadata(p).ok())
            .map(|m| m.len())
            .unwrap_or(0);
        let eff_bw_gbs = (file_bytes as f64 / 1e9) * stats.decode_tok_s();
        Ok::<_, String>(serde_json::json!({
            "model": model_name,
            "arch": model.config.arch_name,
            "load_ms": (load_ms * 10.0).round() / 10.0,
            "prompt_tokens": stats.prompt_tokens,
            "generated_tokens": stats.generated_tokens,
            "prefill_ms": (stats.prefill_ms * 10.0).round() / 10.0,
            "decode_ms": (stats.decode_ms * 10.0).round() / 10.0,
            "prefill_tok_s": (stats.prefill_tok_s() * 10.0).round() / 10.0,
            "decode_tok_s": (stats.decode_tok_s() * 10.0).round() / 10.0,
            "eff_bw_gbs": (eff_bw_gbs * 10.0).round() / 10.0
        }))
    })
    .await;

    match res {
        Ok(Ok(val)) => (StatusCode::OK, Json(val)).into_response(),
        Ok(Err(e)) => {
            maybe_self_heal_cuda_fault(&e);
            (StatusCode::BAD_REQUEST, Json(serde_json::json!({"error": e}))).into_response()
        }
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, Json(serde_json::json!({"error": e.to_string()}))).into_response(),
    }
}

async fn openai_models(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    match state.hub.list() {
        Ok(models) => {
            let data: Vec<_> = models
                .into_iter()
                .map(|m| {
                    serde_json::json!({
                        "id": m.name,
                        "object": "model",
                        "created": unix_secs(),
                        "owned_by": m.source
                    })
                })
                .collect();
            (StatusCode::OK, Json(serde_json::json!({"object": "list", "data": data}))).into_response()
        }
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, Json(serde_json::json!({"error": e.to_string()}))).into_response(),
    }
}

fn classify_vram_fit(state: &AppState, model_size_bytes: u64) -> (&'static str, &'static str, u64) {
    let Some((_, total_vram)) = state.backend.as_gpu().and_then(|g| g.vram_info().ok()) else {
        return ("cpu", "CPU", 0);
    };
    // Account for WSL2/WDDM reserve (2560 MiB) or native Linux reserve (640 MiB) + ~1.5 GiB KV/scratch headroom
    let reserve_mb: u64 = if std::path::Path::new("/dev/dxg").exists() { 2560 } else { 640 };
    let overhead_bytes = (reserve_mb + 1600) * 1024 * 1024;
    let usable_vram = (total_vram as u64).saturating_sub(overhead_bytes);
    if model_size_bytes <= usable_vram {
        ("full_gpu", "100% GPU", usable_vram)
    } else {
        ("hybrid", "Hybrid (GPU+RAM — slower)", usable_vram)
    }
}

async fn ollama_tags(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    match state.hub.list() {
        Ok(models) => {
            let data: Vec<_> = models
                .into_iter()
                .map(|m| {
                    let (vram_fit, vram_fit_label, usable_vram_bytes) =
                        classify_vram_fit(&state, m.size_bytes);
                    serde_json::json!({
                        "name": m.name,
                        "model": m.name,
                        "source": m.source,
                        "external": m.is_external(),
                        "size": m.size_bytes,
                        "digest": m.sha256,
                        "vram_fit": vram_fit,
                        "vram_fit_label": vram_fit_label,
                        "usable_vram_bytes": usable_vram_bytes
                    })
                })
                .collect();
            (StatusCode::OK, Json(serde_json::json!({"models": data}))).into_response()
        }
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, Json(serde_json::json!({"error": e.to_string()}))).into_response(),
    }
}

async fn ollama_show(State(state): State<Arc<AppState>>, Json(req): Json<PullReq>) -> impl IntoResponse {
    match get_or_load_model(&state, &req.name) {
        Ok((m, _cache)) => (
            StatusCode::OK,
            Json(serde_json::json!({
                "modelfile": "",
                "parameters": "",
                "template": m.tokenizer.chat_template.clone().unwrap_or_default(),
                "details": {
                    "family": m.config.arch_name,
                    "parameter_size": format!("{}L-{}d", m.config.n_layers, m.config.dim)
                }
            })),
        )
            .into_response(),
        Err(e) => (StatusCode::NOT_FOUND, Json(serde_json::json!({"error": e}))).into_response(),
    }
}

async fn ollama_pull(State(state): State<Arc<AppState>>, Json(req): Json<PullReq>) -> impl IntoResponse {
    match state.hub.pull(&req.name).await {
        Ok(rec) => (StatusCode::OK, Json(serde_json::json!({"status": "success", "model": rec}))).into_response(),
        Err(e) => (StatusCode::BAD_GATEWAY, Json(serde_json::json!({"error": e.to_string()}))).into_response(),
    }
}

async fn ollama_delete(State(state): State<Arc<AppState>>, Json(req): Json<PullReq>) -> impl IntoResponse {
    // Unload from VRAM / mmap BEFORE deleting the blob on disk so GPU memory is freed immediately!
    let mut unloaded = false;
    if let Ok(mut guard) = state.loaded.lock()
        && guard.as_ref().is_some_and(|l| l.name == req.name)
    {
        *guard = None;
        unloaded = true;
    }
    match state.hub.remove(&req.name) {
        Ok(freed) => (
            StatusCode::OK,
            Json(serde_json::json!({
                "status": "deleted",
                "model": req.name,
                "freed_bytes": freed,
                "unloaded_vram": unloaded
            })),
        )
            .into_response(),
        Err(e) => (StatusCode::NOT_FOUND, Json(serde_json::json!({"error": e.to_string()}))).into_response(),
    }
}

async fn discover_list(State(state): State<Arc<AppState>>, Query(q): Query<DiscoverQuery>) -> impl IntoResponse {
    let mut items = match state.hub.list_discover(q.source.as_deref(), q.category.as_deref()) {
        Ok(v) => v,
        Err(e) => return (StatusCode::INTERNAL_SERVER_ERROR, Json(serde_json::json!({"error": e.to_string()}))).into_response(),
    };
    if items.is_empty() && q.source.is_none() && q.category.is_none() {
        let _ = state.hub.sync_discover_catalog().await;
        items = state.hub.list_discover(None, None).unwrap_or_default();
    }
    (StatusCode::OK, Json(serde_json::json!({"count": items.len(), "models": items}))).into_response()
}

async fn discover_sync(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    match state.hub.sync_discover_catalog().await {
        Ok(synced) => {
            let items = state.hub.list_discover(None, None).unwrap_or_default();
            (StatusCode::OK, Json(serde_json::json!({"status": "synced", "synced": synced, "count": items.len(), "models": items}))).into_response()
        }
        Err(e) => (StatusCode::BAD_GATEWAY, Json(serde_json::json!({"error": e.to_string()}))).into_response(),
    }
}

async fn scan_external_get(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    let hub = state.hub.clone();
    match tokio::task::spawn_blocking(move || hub.scan_external(&[], false)).await {
        Ok(Ok(report)) => (StatusCode::OK, Json(report)).into_response(),
        Ok(Err(e)) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({"error": e.to_string()})),
        )
            .into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({"error": format!("scan task failed: {e}")})),
        )
            .into_response(),
    }
}

async fn scan_external_post(
    State(state): State<Arc<AppState>>,
    body: Option<Json<ScanReq>>,
) -> impl IntoResponse {
    let req = body.map(|Json(r)| r).unwrap_or_default();
    let register = req.register.unwrap_or(true);
    let extra_paths: Vec<PathBuf> = req.paths.into_iter().map(PathBuf::from).collect();
    let hub = state.hub.clone();
    match tokio::task::spawn_blocking(move || hub.scan_external(&extra_paths, register)).await {
        Ok(Ok(report)) => (StatusCode::OK, Json(report)).into_response(),
        Ok(Err(e)) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({"error": e.to_string()})),
        )
            .into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({"error": format!("scan task failed: {e}")})),
        )
            .into_response(),
    }
}

async fn jobs_list(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    let mut jobs = state.jobs.lock().map(|g| g.clone()).unwrap_or_default();
    jobs.sort_by(|a, b| {
        let a_active = a.status == "downloading";
        let b_active = b.status == "downloading";
        b_active.cmp(&a_active).then_with(|| b.id.cmp(&a.id))
    });
    let active = jobs.iter().filter(|j| j.status == "downloading").count();
    (StatusCode::OK, Json(serde_json::json!({"active": active, "jobs": jobs}))).into_response()
}

async fn jobs_clear(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    if let Ok(mut guard) = state.jobs.lock() {
        guard.retain(|j| j.status == "downloading");
    }
    (StatusCode::OK, Json(serde_json::json!({"status": "cleared"}))).into_response()
}

async fn jobs_pull(State(state): State<Arc<AppState>>, Json(req): Json<PullReq>) -> impl IntoResponse {
    let model_name = req.name.trim().to_owned();
    if model_name.is_empty() {
        return (StatusCode::BAD_REQUEST, Json(serde_json::json!({"error": "empty model name"}))).into_response();
    }

    {
        if let Ok(guard) = state.jobs.lock()
            && let Some(existing) = guard.iter().find(|j| j.model == model_name && j.status == "downloading")
        {
            return (StatusCode::ACCEPTED, Json(serde_json::json!({"status": "already_running", "job": existing}))).into_response();
        }
    }

    let job_id = state.next_job_id.fetch_add(1, Ordering::Relaxed);
    let job = PullJob {
        id: job_id,
        model: model_name.clone(),
        status: "downloading".into(),
        phase: "Starting".into(),
        downloaded_bytes: 0,
        total_bytes: None,
        percent: None,
        speed_mb_s: 0.0,
        error: None,
        started_at: unix_secs(),
        finished_at: None,
    };
    if let Ok(mut guard) = state.jobs.lock() {
        guard.push(job.clone());
    }

    let state_bg = Arc::clone(&state);
    tokio::spawn(async move {
        let t0 = Instant::now();
        let hub = state_bg.hub.clone();
        let state_cb = Arc::clone(&state_bg);
        let res = hub
            .pull_with_progress(&model_name, move |p| {
                let elapsed = t0.elapsed().as_secs_f64().max(0.05);
                let speed = (p.downloaded_bytes as f64 / (1024.0 * 1024.0)) / elapsed;
                let pct = p.total_bytes.filter(|&t| t > 0).map(|t| {
                    ((p.downloaded_bytes as f64 / t as f64) * 100.0).min(100.0)
                });
                if let Ok(mut guard) = state_cb.jobs.lock()
                    && let Some(j) = guard.iter_mut().find(|j| j.id == job_id)
                {
                    j.phase = p.phase;
                    j.downloaded_bytes = p.downloaded_bytes;
                    j.total_bytes = p.total_bytes;
                    j.percent = pct;
                    j.speed_mb_s = (speed * 10.0).round() / 10.0;
                }
            })
            .await;

        if let Ok(mut guard) = state_bg.jobs.lock()
            && let Some(j) = guard.iter_mut().find(|j| j.id == job_id)
        {
            j.finished_at = Some(unix_secs());
            match res {
                Ok(rec) => {
                    j.status = "completed".into();
                    j.phase = "Complete".into();
                    j.downloaded_bytes = rec.size_bytes;
                    j.total_bytes = Some(rec.size_bytes);
                    j.percent = Some(100.0);
                }
                Err(e) => {
                    j.status = "failed".into();
                    j.phase = "Failed".into();
                    j.error = Some(e.to_string());
                }
            }
        }
    });

    (StatusCode::ACCEPTED, Json(serde_json::json!({"status": "started", "job": job}))).into_response()
}

async fn openai_chat(State(state): State<Arc<AppState>>, Json(req): Json<OpenAiChatReq>) -> impl IntoResponse {
    let model_name = req.model.clone();
    let max_tokens = req.max_tokens.unwrap_or(512);
    let temp = req.temperature.unwrap_or(0.6);
    let req_top_p = req.top_p;
    let req_top_k = req.top_k;
    let req_min_p = req.min_p;
    let seed = req.seed.unwrap_or(42);
    let stop = req.stop.map(StopSeq::into_vec).unwrap_or_default();
    let grammar_constraint: Option<nk_model::grammar::GrammarConstraint> = if let Some(ref g) = req.grammar {
        if g.trim().is_empty() {
            None
        } else {
            Some(nk_model::grammar::GrammarConstraint::Gbnf(g.clone()))
        }
    } else if let Some(ref rf) = req.response_format {
        match rf.get("type").and_then(|t| t.as_str()) {
            Some("json_schema") => {
                if let Some(schema) = rf
                    .get("json_schema")
                    .and_then(|js| js.get("schema"))
                    .or_else(|| rf.get("schema"))
                {
                    Some(nk_model::grammar::GrammarConstraint::JsonSchema(schema.clone()))
                } else {
                    Some(nk_model::grammar::GrammarConstraint::Json)
                }
            }
            Some("json_object") => Some(nk_model::grammar::GrammarConstraint::Json),
            _ => None,
        }
    } else {
        None
    };
    let json_mode = grammar_constraint.is_some();
    let has_tools = req.tools.as_ref().is_some_and(|t| !t.is_empty());
    let tools_owned = req.tools.clone();
    let allowed_tools = tool_names_from_defs(req.tools.as_deref());
    let turns_base = build_turns(&req.messages);
    let eff_owned: String = req
        .reasoning_effort
        .clone()
        .unwrap_or_else(|| if json_mode { "medium".into() } else { "xhigh".into() });
    let eff_hint_for_non_native = |eff_s: &str| -> Option<&'static str> {
        match eff_s.trim().to_ascii_lowercase().as_str() {
            "off" | "none" => Some("Answer directly without internal <think> reasoning."),
            "low" => Some("Keep internal reasoning very brief (1-3 short sentences)."),
            "medium" | "med" => None,
            "high" => Some("Think carefully through edge cases and verify details before answering."),
            "xhigh" | "max" | "default" | "auto" => Some("Think thoroughly step-by-step and verify edge cases before answering."),
            _ => None,
        }
    };
    let created = unix_secs();

    if req.stream {
        let (tx, rx) = mpsc::channel::<Result<Event, Infallible>>(64);
        let state_clone = Arc::clone(&state);
        let mut turns = turns_base;
        tokio::task::spawn_blocking(move || {
            let already_loaded = state_clone
                .loaded
                .lock()
                .ok()
                .and_then(|g| g.as_ref().map(|lm| lm.name == model_name))
                .unwrap_or(false);
            if !already_loaded {
                let load_evt = serde_json::json!({
                    "id": "chatcmpl-nk",
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model_name,
                    "choices": [{
                        "index": 0,
                        "delta": {"role": "assistant", "content": ""},
                        "finish_reason": null
                    }],
                    "nk_status": {"phase": "loading", "model": model_name}
                });
                let _ = tx.blocking_send(Ok(Event::default().data(load_evt.to_string())));
            }

            let (model, cache_arc) = match get_or_load_model(&state_clone, &model_name) {
                Ok(pair) => pair,
                Err(e) => {
                    tracing::error!("openai_chat load error for {model_name}: {e}");
                    maybe_self_heal_cuda_fault(&e);
                    let err_json = serde_json::json!({"error": {"message": e, "type": "server_error"}}).to_string();
                    let _ = tx.blocking_send(Ok(Event::default().data(err_json)));
                    return;
                }
            };
            // Only append a system-prompt reasoning hint if the model's Jinja template does NOT
            // natively handle `reasoning_effort` (prevents double-prompting Qwen4 into endless <think>!).
            if !model.tokenizer.template_supports_reasoning_effort()
                && let Some(h) = eff_hint_for_non_native(&eff_owned)
            {
                if let Some(sys) = turns.iter_mut().find(|t| t.role == "system") {
                    sys.content.push_str("\n\n");
                    sys.content.push_str(h);
                } else {
                    turns.insert(
                        0,
                        ChatTurn {
                            role: "system".into(),
                            content: h.into(),
                            tool_calls: Vec::new(),
                        },
                    );
                }
            }
            let (prompt, tpl_engine, tpl_err) = model
                .tokenizer
                .format_messages_with_engine_and_effort(&turns, tools_owned.as_deref(), Some(&eff_owned));
            if let Some(ref e) = tpl_err {
                tracing::debug!("chat template fallback ({tpl_engine}) for {model_name}: {e}");
            }
            let checkpoint = model
                .tokenizer
                .system_checkpoint_prefix_with_effort(&turns, tools_owned.as_deref(), Some(&eff_owned))
                .filter(|ckpt| prompt.starts_with(ckpt));
            let is_qwen4 = matches!(model.config.arch, nk_model::ModelArch::Qwen4Exp);
            let top_p = req_top_p.unwrap_or(if is_qwen4 { 0.95 } else { 0.9 });
            let top_k = req_top_k.unwrap_or(if is_qwen4 { 20 } else { 40 });
            let min_p = req_min_p.unwrap_or(if is_qwen4 { 0.0 } else { 0.05 });
            let cancel = Arc::new(AtomicBool::new(false));
            let cfg = SamplerConfig {
                temperature: temp,
                top_k,
                top_p,
                min_p,
                seed,
                stop,
                cancel: Some(Arc::clone(&cancel)),
                json_mode,
                grammar: grammar_constraint.clone(),
                ..Default::default()
            };
            let prefilled_think = prompt.trim_end().ends_with("<think>");
            let mut full_out = if prefilled_think {
                "<think>".to_owned()
            } else {
                String::new()
            };
            let mut suppress_tool_markup = false;
            let mut suppressed_buf = String::new();
            let mut tool_markup_tokens: usize = 0;
            let mut in_think = prefilled_think;
            let mut emitted_prefilled_think = !prefilled_think;
            let tx_pf = tx.clone();
            let cancel_pf = Arc::clone(&cancel);
            let cancel_tok = Arc::clone(&cancel);
            let model_name_pf = model_name.clone();
            if state_clone.scheduler.is_busy() {
                let q_evt = serde_json::json!({
                    "id": "chatcmpl-nk",
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model_name,
                    "choices": [{
                        "index": 0,
                        "delta": {},
                        "finish_reason": null
                    }],
                    "nk_status": {"phase": "queued", "model": model_name}
                });
                if tx.blocking_send(Ok(Event::default().data(q_evt.to_string()))).is_err() {
                    cancel.store(true, Ordering::Relaxed);
                    return;
                }
            }
            let Some(_ticket) = state_clone.scheduler.acquire(&cancel) else {
                return;
            };
            if tx.is_closed() {
                cancel.store(true, Ordering::Relaxed);
                return;
            }
            let cache_lock = cache_arc.lock();
            let gen_res = match cache_lock {
                Ok(mut cache) => model.generate_with_cache(
                    &prompt,
                    checkpoint.as_deref(),
                    max_tokens,
                    cfg,
                    &mut cache,
                    |done, total, tok_s| {
                        if tx_pf.is_closed() {
                            cancel_pf.store(true, Ordering::Relaxed);
                            return;
                        }
                        let pf_evt = serde_json::json!({
                            "id": "chatcmpl-nk",
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model_name_pf,
                            "choices": [{
                                "index": 0,
                                "delta": {},
                                "finish_reason": null
                            }],
                            "nk_status": {
                                "phase": "prefill",
                                "done": done,
                                "total": total,
                                "tok_s": (tok_s * 10.0).round() / 10.0
                            }
                        });
                        if tx_pf.blocking_send(Ok(Event::default().data(pf_evt.to_string()))).is_err() {
                            cancel_pf.store(true, Ordering::Relaxed);
                        }
                    },
                    |piece| {
                        if tx.is_closed() {
                            cancel_tok.store(true, Ordering::Relaxed);
                            return;
                        }
                        if !emitted_prefilled_think {
                            emitted_prefilled_think = true;
                            if !piece.starts_with("<think>") {
                                let open_chunk = serde_json::json!({
                                    "id": "chatcmpl-nk",
                                    "object": "chat.completion.chunk",
                                    "created": created,
                                    "model": model_name,
                                    "choices": [{
                                        "index": 0,
                                        "delta": {"content": "<think>"},
                                        "finish_reason": null
                                    }]
                                });
                                let _ = tx.blocking_send(Ok(Event::default().data(open_chunk.to_string())));
                            } else {
                                full_out.clear();
                            }
                        }
                        full_out.push_str(piece);
                        // Split-safe `<think>` / `</think>` state check across token boundaries.
                        let scan_from = full_out.len().saturating_sub(piece.len() + 16);
                        let mut scan_start = scan_from;
                        while scan_start > 0 && !full_out.is_char_boundary(scan_start) {
                            scan_start -= 1;
                        }
                        let tail = &full_out[scan_start..];
                        let last_open = ["<think>", "[THINK]"]
                            .iter()
                            .filter_map(|t| tail.rfind(t).map(|i| i + t.len()))
                            .max();
                        let last_close = ["</think>", "[/THINK]"]
                            .iter()
                            .filter_map(|t| tail.rfind(t).map(|i| i + t.len()))
                            .max();
                        match (last_open, last_close) {
                            (Some(o), Some(c)) => in_think = o > c,
                            (Some(_), None) => in_think = true,
                            (None, Some(_)) => in_think = false,
                            (None, None) => {}
                        }
                        let mut emit: &str = piece;
                        let mut pending_tool_status: Option<usize> = None;
                        if has_tools && !in_think {
                            if suppress_tool_markup {
                                suppressed_buf.push_str(piece);
                                emit = "";
                                tool_markup_tokens += 1;
                                if tool_markup_tokens == 1 || tool_markup_tokens.is_multiple_of(8) {
                                    pending_tool_status = Some(tool_markup_tokens);
                                }
                            } else {
                                for marker in [
                                    "[TOOL_CALLS]",
                                    "<tool_call>",
                                    "<|python_tag|>",
                                    "<｜tool▁calls▁begin｜>",
                                    "<｜tool▁call▁begin｜>",
                                ] {
                                    if let Some(pos) = piece.find(marker) {
                                        suppress_tool_markup = true;
                                        suppressed_buf.push_str(&piece[pos..]);
                                        tool_markup_tokens = 1;
                                        emit = &piece[..pos];
                                        pending_tool_status = Some(1);
                                        break;
                                    }
                                }
                            }
                        }
                        // Always flush visible text BEFORE emitting `nk_status: tool_call`
                        // so clients finish rendering the sentence immediately!
                        if !emit.is_empty() {
                            let chunk = serde_json::json!({
                                "id": "chatcmpl-nk",
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": model_name,
                                "choices": [{
                                    "index": 0,
                                    "delta": {"content": emit},
                                    "finish_reason": null
                                }]
                            });
                            if tx.blocking_send(Ok(Event::default().data(chunk.to_string()))).is_err() {
                                cancel_tok.store(true, Ordering::Relaxed);
                            }
                        }
                        if let Some(tc_toks) = pending_tool_status {
                            let tool_name = peek_streaming_tool_name(&full_out);
                            let st_evt = serde_json::json!({
                                "id": "chatcmpl-nk",
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": model_name,
                                "choices": [{"index": 0, "delta": {}, "finish_reason": null}],
                                "nk_status": {
                                    "phase": "tool_call",
                                    "tokens": tc_toks,
                                    "tool": tool_name
                                }
                            });
                            let _ = tx.blocking_send(Ok(Event::default().data(st_evt.to_string())));
                        }
                    },
                ),
                Err(_) => Err(nk_core::NkError::Backend("session cache lock poisoned".into())),
            };

            match gen_res {
                Ok(stats) => {
                    tracing::info!(
                        "openai_chat stream model={} prompt={} cached={} gen={} prefill={:.1}tok/s decode={:.1}tok/s",
                        model_name,
                        stats.prompt_tokens,
                        stats.cached_prompt_tokens,
                        stats.generated_tokens,
                        stats.prefill_tok_s(),
                        stats.decode_tok_s()
                    );
                    if let Ok(mut lp) = state_clone.last_perf.lock() {
                        *lp = Some(LastPerf {
                            model: model_name.clone(),
                            prompt_tokens: stats.prompt_tokens,
                            cached_prompt_tokens: stats.cached_prompt_tokens,
                            generated_tokens: stats.generated_tokens,
                            prefill_ms: stats.prefill_ms,
                            decode_ms: stats.decode_ms,
                            prefill_tok_s: stats.prefill_tok_s(),
                            decode_tok_s: stats.decode_tok_s(),
                            timestamp: unix_secs(),
                        });
                    }
                    let (_clean, tool_calls) = if has_tools {
                        extract_openai_tool_calls(&full_out, &allowed_tools)
                    } else {
                        (full_out, Vec::new())
                    };
                    if !tool_calls.is_empty() {
                        let tc_chunk = serde_json::json!({
                            "id": "chatcmpl-nk",
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model_name,
                            "choices": [{
                                "index": 0,
                                "delta": {"tool_calls": tool_calls},
                                "finish_reason": null
                            }]
                        });
                        let _ = tx.blocking_send(Ok(Event::default().data(tc_chunk.to_string())));
                        let tc_done = serde_json::json!({
                            "id": "chatcmpl-nk",
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model_name,
                            "choices": [{
                                "index": 0,
                                "delta": {},
                                "finish_reason": "tool_calls"
                            }],
                            "usage": {
                                "prompt_tokens": stats.prompt_tokens,
                                "completion_tokens": stats.generated_tokens,
                                "total_tokens": stats.prompt_tokens + stats.generated_tokens
                            },
                            "nk_perf": {
                                "cached_prompt_tokens": stats.cached_prompt_tokens,
                                "kv_compactions": stats.kv_compactions,
                                "kv_tokens_evicted": stats.kv_tokens_evicted,
                                "prefill_tok_s": stats.prefill_tok_s(),
                                "decode_tok_s": stats.decode_tok_s(),
                                "max_seq_len": model.config.max_seq_len
                            }
                        });
                        let _ = tx.blocking_send(Ok(Event::default().data(tc_done.to_string())));
                    } else {
                        // CRITICAL: If we suppressed raw tool markup during streaming but `extract_openai_tool_calls`
                        // found no valid tool call (e.g. malformed/truncated JSON or prose mentioning `<tool_call>`),
                        // flush the suppressed text now so the client NEVER sees a silent empty stop!
                        if !suppressed_buf.is_empty() {
                            let flush_chunk = serde_json::json!({
                                "id": "chatcmpl-nk",
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": model_name,
                                "choices": [{
                                    "index": 0,
                                    "delta": {"content": suppressed_buf},
                                    "finish_reason": null
                                }]
                            });
                            let _ = tx.blocking_send(Ok(Event::default().data(flush_chunk.to_string())));
                        }
                        let finish_reason = if stats.generated_tokens >= max_tokens
                            || stats.prompt_tokens + stats.generated_tokens >= model.config.max_seq_len
                        {
                            "length"
                        } else {
                            "stop"
                        };
                        let done_chunk = serde_json::json!({
                            "id": "chatcmpl-nk",
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model_name,
                            "choices": [{
                                "index": 0,
                                "delta": {},
                                "finish_reason": finish_reason
                            }],
                            "usage": {
                                "prompt_tokens": stats.prompt_tokens,
                                "completion_tokens": stats.generated_tokens,
                                "total_tokens": stats.prompt_tokens + stats.generated_tokens
                            },
                            "nk_perf": {
                                "cached_prompt_tokens": stats.cached_prompt_tokens,
                                "kv_compactions": stats.kv_compactions,
                                "kv_tokens_evicted": stats.kv_tokens_evicted,
                                "prefill_tok_s": stats.prefill_tok_s(),
                                "decode_tok_s": stats.decode_tok_s(),
                                "max_seq_len": model.config.max_seq_len
                            }
                        });
                        let _ = tx.blocking_send(Ok(Event::default().data(done_chunk.to_string())));
                    }
                }
                Err(e) => {
                    tracing::error!("openai_chat generation error for {model_name}: {e}");
                    maybe_self_heal_cuda_fault(&e.to_string());
                    let err_chunk = serde_json::json!({
                        "error": {"message": e.to_string(), "type": "invalid_request_error"}
                    });
                    let _ = tx.blocking_send(Ok(Event::default().data(err_chunk.to_string())));
                }
            }
            let _ = tx.blocking_send(Ok(Event::default().data("[DONE]")));
        });

        return Sse::new(MpscSseStream { rx })
            .keep_alive(KeepAlive::default())
            .into_response();
    }

    let state_clone = Arc::clone(&state);
    let mut turns = turns_base;
    let res = tokio::task::spawn_blocking(move || {
        let (model, cache_arc) = get_or_load_model(&state_clone, &model_name)?;
        if !model.tokenizer.template_supports_reasoning_effort()
            && let Some(h) = eff_hint_for_non_native(&eff_owned)
        {
            if let Some(sys) = turns.iter_mut().find(|t| t.role == "system") {
                sys.content.push_str("\n\n");
                sys.content.push_str(h);
            } else {
                turns.insert(
                    0,
                    ChatTurn {
                        role: "system".into(),
                        content: h.into(),
                        tool_calls: Vec::new(),
                    },
                );
            }
        }
        let (prompt, tpl_engine, tpl_err) = model
            .tokenizer
            .format_messages_with_engine_and_effort(&turns, tools_owned.as_deref(), Some(&eff_owned));
        if let Some(ref e) = tpl_err {
            tracing::debug!("chat template fallback ({tpl_engine}) for {model_name}: {e}");
        }
        let checkpoint = model
            .tokenizer
            .system_checkpoint_prefix_with_effort(&turns, tools_owned.as_deref(), Some(&eff_owned))
            .filter(|ckpt| prompt.starts_with(ckpt));
        let is_qwen4 = matches!(model.config.arch, nk_model::ModelArch::Qwen4Exp);
        let top_p = req_top_p.unwrap_or(if is_qwen4 { 0.95 } else { 0.9 });
        let top_k = req_top_k.unwrap_or(if is_qwen4 { 20 } else { 40 });
        let min_p = req_min_p.unwrap_or(if is_qwen4 { 0.0 } else { 0.05 });
        let cfg = SamplerConfig {
            temperature: temp,
            top_k,
            top_p,
            min_p,
            seed,
            stop,
            json_mode,
            grammar: grammar_constraint,
            ..Default::default()
        };
        let prefilled_think = prompt.trim_end().ends_with("<think>");
        let cancel_sync = AtomicBool::new(false);
        let Some(_ticket) = state_clone.scheduler.acquire(&cancel_sync) else {
            return Err("request cancelled while queued".into());
        };
        let mut cache = cache_arc.lock().map_err(|e| e.to_string())?;
        let stats = model
            .generate_with_cache(&prompt, checkpoint.as_deref(), max_tokens, cfg, &mut cache, |_, _, _| {}, |_| {})
            .map_err(|e| e.to_string())?;
        let max_seq_len = model.config.max_seq_len;
        Ok::<_, String>((stats, prefilled_think, max_seq_len))
    })
    .await;

    match res {
        Ok(Ok((stats, prefilled_think, max_seq_len))) => {
            let full_text = if prefilled_think && !stats.text.starts_with("<think>") {
                format!("<think>{}", stats.text)
            } else {
                stats.text.clone()
            };
            let (content, tool_calls) = if has_tools {
                extract_openai_tool_calls(&full_text, &allowed_tools)
            } else {
                (full_text, Vec::new())
            };
            let finish_reason = if !tool_calls.is_empty() {
                "tool_calls"
            } else if stats.generated_tokens >= max_tokens
                || stats.prompt_tokens + stats.generated_tokens >= max_seq_len
            {
                "length"
            } else {
                "stop"
            };
            let mut msg = serde_json::json!({
                "role": "assistant",
                "content": content
            });
            if !tool_calls.is_empty() {
                msg["tool_calls"] = serde_json::Value::Array(tool_calls);
            }
            (
                StatusCode::OK,
                Json(serde_json::json!({
                    "id": "chatcmpl-nk",
                    "object": "chat.completion",
                    "created": created,
                    "model": req.model,
                    "choices": [{
                        "index": 0,
                        "message": msg,
                        "finish_reason": finish_reason
                    }],
                    "usage": {
                        "prompt_tokens": stats.prompt_tokens,
                        "completion_tokens": stats.generated_tokens,
                        "total_tokens": stats.prompt_tokens + stats.generated_tokens
                    },
                    "nk_perf": {
                        "cached_prompt_tokens": stats.cached_prompt_tokens,
                        "kv_compactions": stats.kv_compactions,
                        "kv_tokens_evicted": stats.kv_tokens_evicted,
                        "prefill_tok_s": stats.prefill_tok_s(),
                        "decode_tok_s": stats.decode_tok_s()
                    }
                })),
            )
                .into_response()
        }
        Ok(Err(e)) => {
            maybe_self_heal_cuda_fault(&e);
            (StatusCode::BAD_REQUEST, Json(serde_json::json!({"error": {"message": e}}))).into_response()
        }
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, Json(serde_json::json!({"error": {"message": e.to_string()}}))).into_response(),
    }
}

async fn ollama_chat(State(state): State<Arc<AppState>>, Json(req): Json<OllamaChatReq>) -> impl IntoResponse {
    let model_name = req.model.clone();
    let max_tokens = req.options.as_ref().and_then(|o| o.num_predict).unwrap_or(512);
    let temp = req.options.as_ref().and_then(|o| o.temperature).unwrap_or(0.7);
    let turns = build_turns(&req.messages);

    let state_clone = Arc::clone(&state);
    let res = tokio::task::spawn_blocking(move || {
        let (model, cache_arc) = get_or_load_model(&state_clone, &model_name)?;
        let prompt = model.tokenizer.format_messages(&turns);
        let checkpoint = model.tokenizer.system_checkpoint_prefix(&turns, None);
        let cfg = SamplerConfig {
            temperature: temp,
            ..Default::default()
        };
        let mut cache = cache_arc.lock().map_err(|e| e.to_string())?;
        model
            .generate_with_cache(&prompt, checkpoint.as_deref(), max_tokens, cfg, &mut cache, |_, _, _| {}, |_| {})
            .map_err(|e| e.to_string())
    })
    .await;

    match res {
        Ok(Ok(stats)) => (
            StatusCode::OK,
            Json(serde_json::json!({
                "model": req.model,
                "message": {"role": "assistant", "content": stats.text},
                "done": true,
                "eval_count": stats.generated_tokens,
                "prompt_eval_count": stats.prompt_tokens,
                "decode_tok_s": stats.decode_tok_s()
            })),
        )
            .into_response(),
        Ok(Err(e)) => {
            maybe_self_heal_cuda_fault(&e);
            (StatusCode::BAD_REQUEST, Json(serde_json::json!({"error": e}))).into_response()
        }
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, Json(serde_json::json!({"error": e.to_string()}))).into_response(),
    }
}

async fn ollama_generate(State(state): State<Arc<AppState>>, Json(req): Json<OllamaGenerateReq>) -> impl IntoResponse {
    let model_name = req.model.clone();
    let prompt = req.prompt.clone();
    let max_tokens = req.options.as_ref().and_then(|o| o.num_predict).unwrap_or(512);
    let temp = req.options.as_ref().and_then(|o| o.temperature).unwrap_or(0.7);

    let state_clone = Arc::clone(&state);
    let res = tokio::task::spawn_blocking(move || {
        let (model, cache_arc) = get_or_load_model(&state_clone, &model_name)?;
        let cfg = SamplerConfig {
            temperature: temp,
            ..Default::default()
        };
        let mut cache = cache_arc.lock().map_err(|e| e.to_string())?;
        model
            .generate_with_cache(&prompt, None, max_tokens, cfg, &mut cache, |_, _, _| {}, |_| {})
            .map_err(|e| e.to_string())
    })
    .await;

    match res {
        Ok(Ok(stats)) => (
            StatusCode::OK,
            Json(serde_json::json!({
                "model": req.model,
                "response": stats.text,
                "done": true,
                "eval_count": stats.generated_tokens,
                "prompt_eval_count": stats.prompt_tokens,
                "decode_tok_s": stats.decode_tok_s()
            })),
        )
            .into_response(),
        Ok(Err(e)) => {
            maybe_self_heal_cuda_fault(&e);
            (StatusCode::BAD_REQUEST, Json(serde_json::json!({"error": e}))).into_response()
        }
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, Json(serde_json::json!({"error": e.to_string()}))).into_response(),
    }
}

#[derive(Debug, Deserialize)]
struct CtxConfigQuery {
    #[serde(default)]
    model: Option<String>,
}

#[derive(Debug, Deserialize)]
struct CtxConfigUpdate {
    /// `None` (JSON `null`) resets to `"auto"`; `Some(n)` sets an explicit token cap (`>= 512`).
    max_ctx: Option<usize>,
    #[serde(default)]
    model: Option<String>,
}

fn compute_ctx_info(state: &AppState, model_hint: Option<&str>) -> serde_json::Value {
    let ctx_override = state.max_ctx_override.lock().ok().and_then(|g| *g);
    let ctx_mode = if ctx_override.is_some() { "manual" } else { "auto" };

    // 1. Check currently loaded model first
    if let Ok(guard) = state.loaded.lock()
        && let Some(ref loaded) = *guard
        && model_hint.is_none_or(|h| h == loaded.name)
    {
        let c = &loaded.model.config;
        return serde_json::json!({
            "ctx_mode": ctx_mode,
            "max_ctx_override": ctx_override,
            "model": loaded.name,
            "active_max_seq": c.max_seq_len,
            "native_max_seq": c.native_max_seq_len,
            "recommended_max_seq": c.recommended_max_seq_len,
            "kv_kb_per_tok": (c.kv_bytes_per_token() as f64) / 1024.0,
            "loaded": true,
        });
    }

    // 2. Peek GGUF metadata (zero weight load, <1ms) if a model name was requested
    if let Some(name) = model_hint
        && let Ok(path) = state.hub.resolve(name)
        && let Ok(peek) = nk_model::peek_context_info(&path, state.backend.as_ref(), ctx_override)
    {
        return serde_json::json!({
            "ctx_mode": ctx_mode,
            "max_ctx_override": ctx_override,
            "model": name,
            "active_max_seq": peek.active_max_seq,
            "native_max_seq": peek.native_max_seq,
            "recommended_max_seq": peek.recommended_max_seq,
            "kv_kb_per_tok": (peek.kv_bytes_per_tok as f64) / 1024.0,
            "loaded": false,
        });
    }

    serde_json::json!({
        "ctx_mode": ctx_mode,
        "max_ctx_override": ctx_override,
        "loaded": false,
    })
}

async fn get_ctx_config(
    State(state): State<Arc<AppState>>,
    axum::extract::Query(q): axum::extract::Query<CtxConfigQuery>,
) -> Json<serde_json::Value> {
    Json(compute_ctx_info(&state, q.model.as_deref()))
}

async fn set_ctx_config(
    State(state): State<Arc<AppState>>,
    Json(req): Json<CtxConfigUpdate>,
) -> impl IntoResponse {
    if let Some(n) = req.max_ctx
        && n < 512
    {
        return (
            StatusCode::BAD_REQUEST,
            Json(serde_json::json!({"error": "max_ctx must be >= 512 (or null for auto)"})),
        )
            .into_response();
    }
    let prev = {
        let mut guard = match state.max_ctx_override.lock() {
            Ok(g) => g,
            Err(e) => {
                return (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    Json(serde_json::json!({"error": e.to_string()})),
                )
                    .into_response();
            }
        };
        let p = *guard;
        *guard = req.max_ctx;
        p
    };
    let mut unloaded = false;
    if prev != req.max_ctx {
        // Unload cached model so next request reloads with the updated context window.
        if let Ok(_lg) = state.load_lock.lock()
            && let Ok(mut g) = state.loaded.lock()
            && g.is_some()
        {
            *g = None;
            unloaded = true;
        }
    }
    let mut info = compute_ctx_info(&state, req.model.as_deref());
    if let Some(obj) = info.as_object_mut() {
        obj.insert("unloaded".into(), serde_json::json!(unloaded));
    }
    (StatusCode::OK, Json(info)).into_response()
}

async fn get_cache_stats(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    let sched = state.scheduler.snapshot();
    let guard = state.loaded.lock().unwrap();
    if let Some(ref lm) = *guard {
        let has_vision = lm.vision.is_some();
        if let Ok(c) = lm.cache.try_lock() {
            return Json(serde_json::json!({
                "loaded": true,
                "busy": false,
                "model": lm.name,
                "has_vision": has_vision,
                "cache_hits": c.cache_hits,
                "prefix_pool_hits": c.prefix_pool_hits,
                "prefix_slots": c.prefix_slot_count(),
                "tokens_reused": c.tokens_reused,
                "kv_compactions": c.kv_compactions,
                "kv_tokens_evicted": c.kv_tokens_evicted,
                "cached_tokens": c.cached_tokens.len(),
                "max_seq_len": lm.model.config.max_seq_len,
                "scheduler": sched,
            }));
        }
        return Json(serde_json::json!({
            "loaded": true,
            "busy": true,
            "model": lm.name,
            "has_vision": has_vision,
            "max_seq_len": lm.model.config.max_seq_len,
            "scheduler": sched,
        }));
    }
    Json(serde_json::json!({
        "loaded": false,
        "busy": false,
        "model": serde_json::Value::Null,
        "has_vision": false,
        "cache_hits": 0,
        "prefix_pool_hits": 0,
        "prefix_slots": 0,
        "tokens_reused": 0,
        "kv_compactions": 0,
        "kv_tokens_evicted": 0,
        "cached_tokens": 0,
        "max_seq_len": 0,
        "scheduler": sched,
    }))
}

pub async fn serve(
    addr: SocketAddr,
    hub: ModelHub,
    backend: Arc<dyn ComputeBackend>,
    web_dir: PathBuf,
) -> std::io::Result<()> {
    let initial_ctx_override = std::env::var("NULKAST_MAX_CTX")
        .ok()
        .filter(|v| !v.eq_ignore_ascii_case("auto"))
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|&n| n >= 512);
    let state = Arc::new(AppState {
        hub,
        backend,
        web_dir,
        loaded: Mutex::new(None),
        load_lock: Mutex::new(()),
        jobs: Mutex::new(Vec::new()),
        next_job_id: AtomicU64::new(1),
        last_perf: Mutex::new(None),
        max_ctx_override: Mutex::new(initial_ctx_override),
        scheduler: scheduler::RequestScheduler::new(1),
    });

    let app = Router::new()
        .route("/", get(index_ui))
        .route("/api/health", get(health))
        .route("/api/diagnostics", get(diagnostics))
        .route("/api/cache/stats", get(get_cache_stats))
        .route("/api/config/ctx", get(get_ctx_config).post(set_ctx_config))
        .route("/api/hardware", get(hardware_advisor))
        .route("/api/bench", post(bench_model))
        .route("/api/unload", post(unload_model))
        .route("/v1/models", get(openai_models))
        .route("/v1/chat/completions", post(openai_chat))
        .route("/api/tags", get(ollama_tags))
        .route("/api/show", post(ollama_show))
        .route("/api/pull", post(ollama_pull))
        .route("/api/delete", delete(ollama_delete))
        .route("/api/chat", post(ollama_chat))
        .route("/api/generate", post(ollama_generate))
        .route("/api/discover", get(discover_list))
        .route("/api/discover/sync", post(discover_sync))
        .route("/api/scan", get(scan_external_get).post(scan_external_post))
        .route("/api/jobs", get(jobs_list))
        .route("/api/jobs/pull", post(jobs_pull))
        .route("/api/jobs/clear", delete(jobs_clear))
        .with_state(state);

    let listener = tokio::net::TcpListener::bind(addr).await?;
    tracing::info!("NulKast-LLM server listening on http://{addr}");
    axum::serve(listener, app).await
}
