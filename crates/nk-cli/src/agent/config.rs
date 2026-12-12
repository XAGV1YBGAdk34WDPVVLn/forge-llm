//! Persistent `~/.nk/config.json` settings & context-window parsing helpers.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

fn default_provider_kind() -> String {
    "openai-compat".to_string()
}

/// Configuration for a local NulKast-LLM server or remote/corporate OpenAI-compatible gateway
/// (LiteLLM, Kong AI Gateway, Azure OpenAI/APIM, Portkey, internal proxies, etc.).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ProviderConfig {
    /// `"nulkast"` (local :8205 engine) or `"openai-compat"` (corporate/remote OpenAI-compatible gateway).
    #[serde(default = "default_provider_kind", alias = "type")]
    pub kind: String,
    /// Optional friendly category label for `/list` and `nk list` (e.g. `"Acme Corp AI"`, `"AWS Bedrock"`).
    /// Auto-detected from name & URL (`AWS Gateway`, `Azure OpenAI`, `Corporate Gateway`, etc.) if omitted.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
    /// Base URL, e.g. `"https://llm-gw.corp.internal/v1"` or `"http://127.0.0.1:8205"`.
    pub base_url: String,
    /// Optional environment variable holding the API key / Bearer token (recommended over raw key).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub api_key_env: Option<String>,
    /// Optional direct API key (supported for quick setup; `api_key_env` or `auth_cmd` preferred).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub api_key: Option<String>,
    /// Optional shell command printing either a raw token OR JSON
    /// `{"token": "...", "headers": {...}, "expires_in": 900}` (for short-lived SSO / OIDC / Azure / Vault tokens).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub auth_cmd: Option<String>,
    /// Auth header name (default `"Authorization"` with `"Bearer "` prefix; e.g. `"api-key"` for Azure).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub auth_header: Option<String>,
    /// Auth header prefix (default `"Bearer "` when `auth_header` is `"Authorization"`, `""` otherwise).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub auth_prefix: Option<String>,
    /// Extra static HTTP headers sent on every request (e.g. `x-corp-tenant`, `x-app-id`).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub headers: BTreeMap<String, String>,
    /// Optional query parameters appended to every request (e.g. `api-version=2024-10-21`).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub query_params: BTreeMap<String, String>,
    /// Optional custom chat completions path override.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chat_path: Option<String>,
    /// Optional custom models listing path override.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub models_path: Option<String>,
    /// Optional PEM CA bundle path for corporate TLS inspection / internal Root CAs.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ca_cert_path: Option<String>,
    /// Discovered or manually configured model IDs (fallback if gateway blocks `/v1/models`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub models: Vec<String>,
    /// Optional default model when switching to this provider.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub default_model: Option<String>,
    /// Context window tokens for remote gateways without `/api/diagnostics` (default: 128_000).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub context_window: Option<usize>,
    /// Whether to include `reasoning_effort` in chat payloads (defaults to `true` for nulkast, `false` for remote).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub send_reasoning_effort: Option<bool>,
    /// Whether to include `stream_options: {"include_usage": true}` (defaults to `true` for remote).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub include_usage: Option<bool>,
    /// Send `max_completion_tokens` instead of `max_tokens` (required by newer OpenAI/Azure o-series gateways).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub use_max_completion_tokens: Option<bool>,
    /// Optional default sampling temperature (`0.0..=2.0`) for this provider.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f32>,
    /// Whether to include `temperature` in chat payloads (defaults to `true`; set `false` for o-series/strict reasoning gateways).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub send_temperature: Option<bool>,
    /// Optional HTTP connect timeout in seconds for this provider (default: 10s).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub connect_timeout_secs: Option<u64>,
    /// Optional total HTTP request timeout in seconds for this provider (unset = streaming unlimited).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub request_timeout_secs: Option<u64>,
}

impl Default for ProviderConfig {
    fn default() -> Self {
        Self::local_nulkast("http://127.0.0.1:8205")
    }
}

impl ProviderConfig {
    pub fn local_nulkast(base_url: &str) -> Self {
        Self {
            kind: "nulkast".to_string(),
            label: None,
            base_url: base_url.trim_end_matches('/').to_string(),
            api_key_env: None,
            api_key: None,
            auth_cmd: None,
            auth_header: None,
            auth_prefix: None,
            headers: BTreeMap::new(),
            query_params: BTreeMap::new(),
            chat_path: None,
            models_path: None,
            ca_cert_path: None,
            models: Vec::new(),
            default_model: None,
            context_window: None,
            send_reasoning_effort: Some(true),
            include_usage: Some(false),
            use_max_completion_tokens: Some(false),
            temperature: None,
            send_temperature: Some(true),
            connect_timeout_secs: None,
            request_timeout_secs: None,
        }
    }

    pub fn is_local_nulkast(&self) -> bool {
        let k = self.kind.trim().to_ascii_lowercase();
        k == "nulkast" || k == "local"
    }

    /// Friendly category heading for categorized `/list` and `nk list` output.
    pub fn category_label(&self, name: &str) -> String {
        if let Some(ref custom) = self.label
            && !custom.trim().is_empty()
        {
            return custom.trim().to_string();
        }
        if self.is_local_nulkast() {
            return "Local (NulKast-LLM)".to_string();
        }
        let hay = format!(
            "{} {}",
            name.to_ascii_lowercase(),
            self.base_url.to_ascii_lowercase()
        );
        if hay.contains("aiplatform.googleapis.com")
            || hay.contains("vertex")
            || hay.contains("google-cloud")
            || hay.contains("gcloud")
            || name.eq_ignore_ascii_case("gcp")
        {
            format!("Google Cloud (Vertex AI · {name})")
        } else if hay.contains("generativelanguage.googleapis.com")
            || hay.contains("aistudio")
            || hay.contains("gemini")
            || hay.contains("googleapis.com")
        {
            format!("Google Cloud (Gemini API · {name})")
        } else if hay.contains("amazonaws.com") || hay.contains("bedrock") || hay.contains("aws") {
            format!("AWS Gateway ({name})")
        } else if hay.contains("openai.azure.com") || hay.contains("azure") || hay.contains("apim")
        {
            format!("Azure OpenAI ({name})")
        } else if hay.contains("anthropic.com") {
            format!("Anthropic ({name})")
        } else if hay.contains("openai.com") {
            format!("OpenAI ({name})")
        } else if hay.contains("openrouter") {
            format!("OpenRouter ({name})")
        } else {
            format!("Corporate Gateway ({name})")
        }
    }

    pub fn should_send_reasoning_effort(&self) -> bool {
        self.send_reasoning_effort
            .unwrap_or_else(|| self.is_local_nulkast())
    }

    pub fn should_include_usage(&self) -> bool {
        self.include_usage
            .unwrap_or_else(|| !self.is_local_nulkast())
    }

    pub fn should_use_max_completion_tokens(&self) -> bool {
        self.use_max_completion_tokens.unwrap_or(false)
    }

    pub fn should_send_temperature(&self) -> bool {
        self.send_temperature.unwrap_or(true)
    }

    /// Build full endpoint URL without double-appending `/v1`, plus any configured `query_params`.
    pub fn endpoint_url(&self, default_v1_path: &str, override_path: Option<&str>) -> String {
        let base = self.base_url.trim_end_matches('/');
        let path = if let Some(ov) = override_path.filter(|s| !s.trim().is_empty()) {
            let trimmed = ov.trim();
            if trimmed.starts_with("http://") || trimmed.starts_with("https://") {
                return append_query_params(trimmed.to_string(), &self.query_params);
            }
            if trimmed.starts_with('/') {
                trimmed.to_string()
            } else {
                format!("/{trimmed}")
            }
        } else if (base.ends_with("/v1")
            || base.ends_with("/v1beta")
            || base.ends_with("/v1beta1")
            || base.ends_with("/v1alpha")
            || base.ends_with("/openai")
            || base.ends_with("/openapi"))
            && let Some(stripped) = default_v1_path.strip_prefix("/v1")
        {
            stripped.to_string()
        } else {
            default_v1_path.to_string()
        };
        append_query_params(format!("{base}{path}"), &self.query_params)
    }

    pub fn auth_summary(&self) -> String {
        let mut parts = Vec::new();
        if let Some(ref cmd) = self.auth_cmd {
            let bin = cmd
                .split_whitespace()
                .next()
                .unwrap_or("cmd")
                .rsplit('/')
                .next()
                .unwrap_or("cmd");
            let safe_bin: String = bin.chars().take(20).collect();
            parts.push(format!("cmd:`{safe_bin}`"));
        }
        if let Some(ref env_k) = self.api_key_env {
            let present = std::env::var(env_k).ok().is_some_and(|v| !v.is_empty());
            parts.push(format!(
                "env:${env_k}({})",
                if present { "set" } else { "unset" }
            ));
        }
        if self.api_key.as_deref().is_some_and(|s| !s.is_empty()) {
            parts.push("static-key".to_string());
        }
        if !self.headers.is_empty() {
            parts.push(format!("+{} hdr(s)", self.headers.len()));
        }
        if self.ca_cert_path.is_some() {
            parts.push("custom-CA".to_string());
        }
        if parts.is_empty() {
            "none".to_string()
        } else {
            parts.join(", ")
        }
    }
}

/// Mask sensitive URL query parameters (`key=`, `api_key=`, `token=`, `secret=`, etc.) before printing.
pub fn redact_url_secrets(url: &str) -> String {
    let Some((base, query)) = url.split_once('?') else {
        return url.to_string();
    };
    let masked: Vec<String> = query
        .split('&')
        .map(|pair| {
            if let Some((k, _v)) = pair.split_once('=') {
                let kl = k.trim().to_ascii_lowercase();
                if matches!(
                    kl.as_str(),
                    "key"
                        | "api_key"
                        | "apikey"
                        | "token"
                        | "access_token"
                        | "secret"
                        | "password"
                        | "sig"
                ) {
                    return format!("{k}=***");
                }
            }
            pair.to_string()
        })
        .collect();
    format!("{base}?{}", masked.join("&"))
}

fn append_query_params(mut url: String, params: &BTreeMap<String, String>) -> String {
    if params.is_empty() {
        return url;
    }
    let mut sep = if url.contains('?') { '&' } else { '?' };
    for (k, v) in params {
        url.push(sep);
        url.push_str(k);
        url.push('=');
        url.push_str(v);
        sep = '&';
    }
    url
}

fn deserialize_ctx_compat<'de, D>(deserializer: D) -> Result<Option<String>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let val: Option<serde_json::Value> = Option::deserialize(deserializer)?;
    Ok(match val {
        None | Some(serde_json::Value::Null) => None,
        Some(serde_json::Value::String(s)) => Some(s),
        Some(serde_json::Value::Number(n)) => Some(n.to_string()),
        Some(other) => Some(other.to_string()),
    })
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct AgentConfig {
    #[serde(default)]
    pub default_model: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub default_provider: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub default_mode: Option<String>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub providers: BTreeMap<String, ProviderConfig>,
    /// Optional privacy guardrail (typically set in per-repo `.nk/config.json`) restricting which
    /// provider names may be used in this workspace (e.g. `["corp"]` or `["local"]`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub allowed_providers: Vec<String>,
    #[serde(default)]
    pub verbose: Option<bool>,
    #[serde(default, deserialize_with = "deserialize_ctx_compat")]
    pub ctx: Option<String>,
    #[serde(default, alias = "effort")]
    pub reasoning_effort: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub auto_compact_pct: Option<u8>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub connect_timeout_secs: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub request_timeout_secs: Option<u64>,
    #[serde(default)]
    pub max_steps: Option<usize>,
}

impl AgentConfig {
    /// Check workspace `allowed_providers` privacy policy (empty = all providers allowed).
    pub fn check_provider_allowed(&self, provider_name: &str) -> Result<(), String> {
        if self.allowed_providers.is_empty() {
            return Ok(());
        }
        if self
            .allowed_providers
            .iter()
            .any(|p| p.trim().eq_ignore_ascii_case(provider_name.trim()))
        {
            return Ok(());
        }
        Err(format!(
            "provider `{provider_name}` is blocked by workspace `allowed_providers` policy (allowed: {})",
            self.allowed_providers.join(", ")
        ))
    }

    /// Merge a workspace `.nk/config.json` override on top of global `~/.nk/config.json`.
    pub fn merge_override(&mut self, ovr: AgentConfig) {
        if ovr.default_model.is_some() {
            self.default_model = ovr.default_model;
        }
        if ovr.default_provider.is_some() {
            self.default_provider = ovr.default_provider;
        }
        if ovr.default_mode.is_some() {
            self.default_mode = ovr.default_mode;
        }
        for (k, v) in ovr.providers {
            self.providers.insert(k, v);
        }
        if !ovr.allowed_providers.is_empty() {
            self.allowed_providers = ovr.allowed_providers;
        }
        if ovr.verbose.is_some() {
            self.verbose = ovr.verbose;
        }
        if ovr.ctx.is_some() {
            self.ctx = ovr.ctx;
        }
        if ovr.reasoning_effort.is_some() {
            self.reasoning_effort = ovr.reasoning_effort;
        }
        if ovr.temperature.is_some() {
            self.temperature = ovr.temperature;
        }
        if ovr.max_tokens.is_some() {
            self.max_tokens = ovr.max_tokens;
        }
        if ovr.auto_compact_pct.is_some() {
            self.auto_compact_pct = ovr.auto_compact_pct;
        }
        if ovr.connect_timeout_secs.is_some() {
            self.connect_timeout_secs = ovr.connect_timeout_secs;
        }
        if ovr.request_timeout_secs.is_some() {
            self.request_timeout_secs = ovr.request_timeout_secs;
        }
        if ovr.max_steps.is_some() {
            self.max_steps = ovr.max_steps;
        }
    }

    /// Resolve active `(provider_name, ProviderConfig)` honoring explicit `--provider`,
    /// explicit `--url` (or `NULKAST_URL`), saved `default_provider`, workspace `allowed_providers`,
    /// and default local `:8205`.
    pub fn resolve_provider(
        &self,
        requested: Option<&str>,
        cli_url: &str,
        url_override: bool,
    ) -> Result<(String, ProviderConfig), String> {
        let (name, mut pcfg) = if let Some(req) = requested.map(str::trim).filter(|s| !s.is_empty())
        {
            if let Some(p) = self.providers.get(req) {
                (req.to_string(), p.clone())
            } else if req.eq_ignore_ascii_case("local") || req.eq_ignore_ascii_case("nulkast") {
                ("local".to_string(), ProviderConfig::local_nulkast(cli_url))
            } else {
                let known: Vec<&str> = self.providers.keys().map(String::as_str).collect();
                return Err(format!(
                    "provider `{req}` not found in ~/.nk/config.json (configured: {})",
                    if known.is_empty() {
                        "local only".to_string()
                    } else {
                        format!("local, {}", known.join(", "))
                    }
                ));
            }
        } else if url_override {
            ("local".to_string(), ProviderConfig::local_nulkast(cli_url))
        } else if let Some(def_name) = self
            .default_provider
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            if let Some(p) = self.providers.get(def_name) {
                (def_name.to_string(), p.clone())
            } else {
                ("local".to_string(), ProviderConfig::local_nulkast(cli_url))
            }
        } else {
            ("local".to_string(), ProviderConfig::local_nulkast(cli_url))
        };

        self.check_provider_allowed(&name)?;
        if pcfg.connect_timeout_secs.is_none() {
            pcfg.connect_timeout_secs = self.connect_timeout_secs;
        }
        if pcfg.request_timeout_secs.is_none() {
            pcfg.request_timeout_secs = self.request_timeout_secs;
        }
        Ok((name, pcfg))
    }

    /// Split `provider/model` when `provider` is a configured provider name (or `"local"`).
    /// Never misclassifies Hugging Face specs (`hf:org/repo:...`) or local paths.
    pub fn split_provider_model<'a>(&self, raw: &'a str) -> Option<(&'a str, &'a str)> {
        let (prov, rest) = raw.split_once('/')?;
        if prov.is_empty() || rest.is_empty() || prov.contains(':') {
            return None;
        }
        if prov == "local" || self.providers.contains_key(prov) {
            Some((prov, rest))
        } else {
            None
        }
    }
}

pub const DEFAULT_MAX_STEPS: usize = 100;
pub const DEFAULT_TEMPERATURE: f32 = 0.4;
pub const DEFAULT_AUTO_COMPACT_PCT: u8 = 80;

/// Load global `~/.nk/config.json` merged with optional workspace `<workspace>/.nk/config.json`.
pub fn load_merged_config(workspace: &Path) -> (AgentConfig, Option<PathBuf>) {
    let mut cfg = load_config();
    let ws_path = workspace.join(".nk").join("config.json");
    let global_canon = std::fs::canonicalize(config_path()).ok();
    let ws_canon = std::fs::canonicalize(&ws_path).ok();
    if ws_path.is_file()
        && (global_canon.is_none() || ws_canon != global_canon)
        && let Ok(text) = fs::read_to_string(&ws_path)
        && let Ok(ws_cfg) = serde_json::from_str::<AgentConfig>(&text)
    {
        cfg.merge_override(ws_cfg);
        return (cfg, Some(ws_path));
    }
    (cfg, None)
}

/// Format token counts compactly (`1048576` -> `"1M"`, `16384` -> `"16k"`, `512` -> `"512"`).
pub fn format_ctx_short(tokens: usize) -> String {
    if tokens >= 1_048_576 && tokens.is_multiple_of(1_048_576) {
        format!("{}M", tokens / 1_048_576)
    } else if tokens >= 1_000_000 {
        format!("{:.1}M", tokens as f64 / 1_048_576.0)
    } else if tokens >= 1024 && tokens.is_multiple_of(1024) {
        format!("{}k", tokens / 1024)
    } else if tokens >= 1024 {
        format!("{:.1}k", tokens as f64 / 1024.0)
    } else {
        tokens.to_string()
    }
}

/// Parse sampling temperature (`0.0`..=`2.0`, or `"default"` / `"reset"` / `"auto"` -> `Ok(None)`).
pub fn parse_temperature(raw: &str) -> Result<Option<f32>, String> {
    let s = raw.trim().to_ascii_lowercase();
    if s.is_empty() || matches!(s.as_str(), "default" | "reset" | "auto") {
        return Ok(None);
    }
    let val: f32 = s
        .parse()
        .map_err(|_| format!("invalid temperature `{raw}` (expected 0.0..=2.0 or `default`)"))?;
    if !val.is_finite() || !(0.0..=2.0).contains(&val) {
        return Err(format!(
            "temperature `{val}` out of range (expected 0.0..=2.0)"
        ));
    }
    Ok(Some(val))
}

/// Normalize reasoning effort level (`off` | `low` | `medium` | `high` | `xhigh`; default `xhigh`).
pub fn normalize_effort(raw: &str) -> Result<String, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "off" | "none" | "0" => Ok("off".into()),
        "low" | "l" => Ok("low".into()),
        "medium" | "med" | "m" => Ok("medium".into()),
        "high" | "h" => Ok("high".into()),
        "xhigh" | "xh" | "max" | "extra" | "default" | "auto" => Ok("xhigh".into()),
        other => Err(format!(
            "invalid effort `{other}` (use: off, low, medium, high, xhigh)"
        )),
    }
}

pub fn effort_max_tokens(effort: &str) -> usize {
    match effort {
        "off" | "low" => 2048,
        "medium" => 4096,
        "high" => 8192,
        _ => 16384,
    }
}

pub fn nk_home_dir() -> PathBuf {
    if let Ok(h) = std::env::var("HOME") {
        return PathBuf::from(h).join(".nk");
    }
    PathBuf::from(".nk")
}

pub fn config_path() -> PathBuf {
    nk_home_dir().join("config.json")
}

pub fn load_config() -> AgentConfig {
    let p = config_path();
    let Ok(text) = fs::read_to_string(&p) else {
        return AgentConfig::default();
    };
    serde_json::from_str(&text).unwrap_or_default()
}

pub fn save_config(cfg: &AgentConfig) -> std::io::Result<()> {
    let p = config_path();
    if let Some(parent) = p.parent() {
        fs::create_dir_all(parent)?;
    }
    let tmp = p.with_extension("json.tmp");
    let body = serde_json::to_string_pretty(cfg).unwrap_or_else(|_| "{}".into());
    fs::write(&tmp, body)?;
    fs::rename(&tmp, &p)?;
    Ok(())
}

/// Parse `"auto"`, `"32k"`, `"16384"`, `"1m"`, etc. into `Ok(None)` (auto) or `Ok(Some(tokens))`.
pub fn parse_ctx_value(raw: &str) -> Result<Option<usize>, String> {
    let s = raw.trim().to_ascii_lowercase();
    if s.is_empty() || s == "auto" || s == "default" || s == "reset" {
        return Ok(None);
    }
    let tokens = if let Some(num) = s.strip_suffix('m') {
        let n: f64 = num
            .parse()
            .map_err(|_| format!("invalid context size: {raw}"))?;
        (n * 1_048_576.0).round() as usize
    } else if let Some(num) = s.strip_suffix('k') {
        let n: f64 = num
            .parse()
            .map_err(|_| format!("invalid context size: {raw}"))?;
        (n * 1024.0).round() as usize
    } else {
        s.parse::<usize>()
            .map_err(|_| format!("invalid context size: {raw}"))?
    };
    if tokens < 512 {
        return Err(format!("context size {tokens} is below minimum 512"));
    }
    Ok(Some(tokens))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_and_formats_ctx_values() {
        assert_eq!(parse_ctx_value("auto").unwrap(), None);
        assert_eq!(parse_ctx_value("32k").unwrap(), Some(32768));
        assert_eq!(parse_ctx_value("16384").unwrap(), Some(16384));
        assert!(parse_ctx_value("256").is_err());
        assert_eq!(format_ctx_short(32768), "32k");
        assert_eq!(format_ctx_short(16384), "16k");
        assert_eq!(format_ctx_short(512), "512");

        // Legacy Python config.json stored `ctx` as an integer (e.g. 65536)
        let legacy: AgentConfig =
            serde_json::from_str(r#"{"ctx": 65536, "default_model": "qwen4-35b-a3b:q4_k_m"}"#)
                .unwrap();
        assert_eq!(
            legacy.default_model.as_deref(),
            Some("qwen4-35b-a3b:q4_k_m")
        );
        assert_eq!(legacy.ctx.as_deref(), Some("65536"));
        assert!(legacy.providers.is_empty());
    }

    #[test]
    fn provider_endpoint_urls_and_resolution_work() {
        let mut qp = BTreeMap::new();
        qp.insert("api-version".to_string(), "2024-10-21".to_string());
        let corp = ProviderConfig {
            kind: "openai-compat".into(),
            base_url: "https://gw.corp.internal/v1/".into(),
            api_key_env: Some("CORP_TOKEN".into()),
            query_params: qp,
            models: vec!["gpt-4.1".into(), "claude-sonnet-4".into()],
            ..ProviderConfig::local_nulkast("https://gw.corp.internal/v1")
        };
        assert!(!corp.is_local_nulkast());
        assert_eq!(
            corp.endpoint_url("/v1/chat/completions", None),
            "https://gw.corp.internal/v1/chat/completions?api-version=2024-10-21"
        );
        assert_eq!(
            corp.endpoint_url("/v1/models", None),
            "https://gw.corp.internal/v1/models?api-version=2024-10-21"
        );

        let no_v1 = ProviderConfig {
            kind: "openai-compat".into(),
            base_url: "https://litellm.corp.internal".into(),
            ..ProviderConfig::local_nulkast("https://litellm.corp.internal")
        };
        assert_eq!(
            no_v1.endpoint_url("/v1/chat/completions", None),
            "https://litellm.corp.internal/v1/chat/completions"
        );

        let mut cfg = AgentConfig::default();
        cfg.providers.insert("corp".into(), corp);
        cfg.default_provider = Some("corp".into());
        let (pname, pcfg) = cfg
            .resolve_provider(None, "http://127.0.0.1:8205", false)
            .unwrap();
        assert_eq!(pname, "corp");
        assert!(!pcfg.is_local_nulkast());

        // Explicit --url overrides default_provider to preserve scripts & mock tests
        let (pname2, pcfg2) = cfg
            .resolve_provider(None, "http://127.0.0.1:9999", true)
            .unwrap();
        assert_eq!(pname2, "local");
        assert!(pcfg2.is_local_nulkast());

        assert_eq!(
            cfg.split_provider_model("corp/gpt-4.1"),
            Some(("corp", "gpt-4.1"))
        );
        assert_eq!(
            cfg.split_provider_model("hf:unsloth/Qwen4-35B-A3B-GGUF:file.gguf"),
            None
        );

        assert_eq!(parse_temperature("0").unwrap(), Some(0.0));
        assert_eq!(parse_temperature("0.6").unwrap(), Some(0.6));
        assert_eq!(parse_temperature("2.0").unwrap(), Some(2.0));
        assert_eq!(parse_temperature("default").unwrap(), None);
        assert!(parse_temperature("-0.1").is_err());
        assert!(parse_temperature("2.5").is_err());
        assert!(parse_temperature("hot").is_err());

        assert_eq!(
            ProviderConfig::local_nulkast("http://127.0.0.1:8205").category_label("local"),
            "Local (NulKast-LLM)"
        );
        let aws = ProviderConfig {
            kind: "openai-compat".into(),
            base_url: "https://bedrock-gateway.us-east-1.amazonaws.com/v1".into(),
            ..ProviderConfig::local_nulkast("https://bedrock-gateway.us-east-1.amazonaws.com/v1")
        };
        assert_eq!(aws.category_label("prod"), "AWS Gateway (prod)");
        let corp_gw = ProviderConfig {
            kind: "openai-compat".into(),
            base_url: "https://llm.internal.acme.com/v1".into(),
            ..ProviderConfig::local_nulkast("https://llm.internal.acme.com/v1")
        };
        assert_eq!(corp_gw.category_label("corp"), "Corporate Gateway (corp)");

        let gcp_vertex = ProviderConfig {
            kind: "openai-compat".into(),
            base_url: "https://aiplatform.googleapis.com/v1/projects/my-proj/locations/global/endpoints/openapi".into(),
            ..ProviderConfig::local_nulkast("https://aiplatform.googleapis.com/v1/projects/my-proj/locations/global/endpoints/openapi")
        };
        assert_eq!(
            gcp_vertex.category_label("gcp"),
            "Google Cloud (Vertex AI · gcp)"
        );
        assert_eq!(
            gcp_vertex.endpoint_url("/v1/chat/completions", None),
            "https://aiplatform.googleapis.com/v1/projects/my-proj/locations/global/endpoints/openapi/chat/completions"
        );

        let gemini_api = ProviderConfig {
            kind: "openai-compat".into(),
            base_url: "https://generativelanguage.googleapis.com/v1beta/openai".into(),
            ..ProviderConfig::local_nulkast(
                "https://generativelanguage.googleapis.com/v1beta/openai",
            )
        };
        assert_eq!(
            gemini_api.category_label("gemini"),
            "Google Cloud (Gemini API · gemini)"
        );
        assert_eq!(
            gemini_api.endpoint_url("/v1/chat/completions", None),
            "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
        );
        assert_eq!(
            gemini_api.endpoint_url("/v1/models", None),
            "https://generativelanguage.googleapis.com/v1beta/openai/models"
        );

        // Workspace config merge + allowed_providers privacy lock
        let mut base = AgentConfig::default();
        base.providers.insert("corp".into(), corp_gw);
        base.providers.insert("gemini".into(), gemini_api);
        base.default_provider = Some("gemini".into());
        let ws = AgentConfig {
            default_provider: Some("corp".into()),
            allowed_providers: vec!["corp".into()],
            temperature: Some(0.15),
            auto_compact_pct: Some(75),
            ..AgentConfig::default()
        };
        base.merge_override(ws);
        assert_eq!(base.default_provider.as_deref(), Some("corp"));
        assert_eq!(base.temperature, Some(0.15));
        assert_eq!(base.auto_compact_pct, Some(75));
        assert!(base.check_provider_allowed("corp").is_ok());
        assert!(base.check_provider_allowed("gemini").is_err());
        assert!(
            base.resolve_provider(Some("gemini"), "http://127.0.0.1:8205", false)
                .is_err()
        );
        assert_eq!(format_ctx_short(1_048_576), "1M");
        assert_eq!(parse_ctx_value("1m").unwrap(), Some(1_048_576));
    }
}
