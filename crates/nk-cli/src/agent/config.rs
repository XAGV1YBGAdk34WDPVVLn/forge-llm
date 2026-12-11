//! Persistent `~/.nk/config.json` settings & context-window parsing helpers.

use std::fs;
use std::path::PathBuf;

use serde::{Deserialize, Serialize};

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
    #[serde(default)]
    pub verbose: Option<bool>,
    #[serde(default, deserialize_with = "deserialize_ctx_compat")]
    pub ctx: Option<String>,
    #[serde(default, alias = "effort")]
    pub reasoning_effort: Option<String>,
    #[serde(default)]
    pub max_steps: Option<usize>,
}

pub const DEFAULT_MAX_STEPS: usize = 100;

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

/// Parse `"auto"`, `"32k"`, `"16384"`, etc. into `Ok(None)` (auto) or `Ok(Some(tokens))`.
pub fn parse_ctx_value(raw: &str) -> Result<Option<usize>, String> {
    let s = raw.trim().to_ascii_lowercase();
    if s.is_empty() || s == "auto" || s == "default" || s == "reset" {
        return Ok(None);
    }
    let tokens = if let Some(num) = s.strip_suffix('k') {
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

/// Format token counts compactly (`16384` -> `"16k"`, `32768` -> `"32k"`, `24576` -> `"24k"`).
pub fn format_ctx_short(tokens: usize) -> String {
    if tokens >= 1024 && tokens.is_multiple_of(1024) {
        format!("{}k", tokens / 1024)
    } else if tokens >= 1024 {
        format!("{:.1}k", tokens as f64 / 1024.0)
    } else {
        tokens.to_string()
    }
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
        let legacy: AgentConfig = serde_json::from_str(
            r#"{"ctx": 65536, "default_model": "qwen4-35b-a3b:q4_k_m"}"#,
        )
        .unwrap();
        assert_eq!(legacy.default_model.as_deref(), Some("qwen4-35b-a3b:q4_k_m"));
        assert_eq!(legacy.ctx.as_deref(), Some("65536"));
    }
}
