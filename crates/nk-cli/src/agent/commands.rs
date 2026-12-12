//! Host-mode HTTP subcommands (`nk diag`, `nk recommend`, `nk doctor`, `nk status`,
//! `nk pull`, `nk list`, `nk rm`, `nk opencode-config`) talking directly to `:8205`.

use std::collections::BTreeMap;
use std::io::{self, Write};
use std::path::PathBuf;
use std::time::Duration;

use clap::{Args, Subcommand};
use nk_hub::{ModelHub, ScanReport};

use super::client::NkClient;
use super::config::{self, ProviderConfig, format_ctx_short, parse_ctx_value, parse_temperature};
use super::theme::{self, BOLD, CYAN, GRAY, GREEN, WHITE, YELLOW};

pub async fn cmd_status(url: &str) -> Result<(), String> {
    let client = NkClient::new(url.to_string());
    match client.get_json("/api/health").await {
        Ok(h) => {
            let backend = h
                .get("backend")
                .and_then(|v| v.as_str())
                .unwrap_or("unknown");
            let isa = h.get("simd_isa").and_then(|v| v.as_str()).unwrap_or("");
            println!(
                "{} NulKast-LLM server LIVE at {} ({} · {})",
                theme::paint(GREEN, "●"),
                theme::paint(CYAN, url),
                backend,
                isa
            );
            Ok(())
        }
        Err(e) => Err(format!("NulKast-LLM server not reachable at {url}: {e}")),
    }
}

pub async fn cmd_diag(url: &str) -> Result<(), String> {
    let client = NkClient::new(url.to_string());
    let d = client.get_json("/api/diagnostics").await?;
    let backend = d
        .pointer("/backend/name")
        .and_then(|v| v.as_str())
        .unwrap_or("unknown");
    let device = d
        .pointer("/backend/device")
        .and_then(|v| v.as_str())
        .unwrap_or("");
    let isa = d
        .pointer("/backend/simd_isa")
        .and_then(|v| v.as_str())
        .unwrap_or("");
    let ctx_mode = d.get("ctx_mode").and_then(|v| v.as_str()).unwrap_or("auto");
    let installed = d
        .get("installed_models")
        .and_then(|v| v.as_u64())
        .unwrap_or(0);
    println!(
        "{}",
        theme::paint(&format!("{BOLD}{CYAN}"), "NulKast-LLM Diagnostics")
    );
    let hw_line = if device.is_empty() {
        format!("{backend} ({isa})")
    } else {
        format!("{device} · {isa}")
    };
    println!("  Backend   : {}", theme::paint(GREEN, &hw_line));
    println!(
        "  Ctx Mode  : {} · Installed models: {}",
        theme::paint(CYAN, ctx_mode),
        theme::paint(WHITE, &installed.to_string())
    );
    if let Some(lm) = d.get("loaded_model").filter(|v| !v.is_null()) {
        let name = lm.get("name").and_then(|v| v.as_str()).unwrap_or("?");
        let max_seq = lm
            .get("max_seq")
            .or_else(|| lm.get("max_seq_len"))
            .and_then(|v| v.as_u64())
            .unwrap_or(0);
        let ctx_s = if max_seq > 0 {
            format_ctx_short(max_seq as usize)
        } else {
            "?".into()
        };
        println!(
            "  Loaded    : {} (ctx {})",
            theme::paint(YELLOW, name),
            theme::paint(CYAN, &ctx_s)
        );
    }
    if let Some(nk) = d.get("nkstream").filter(|v| !v.is_null()) {
        let t0 = nk.get("tier0_layers").and_then(|v| v.as_u64()).unwrap_or(0);
        let t1 = nk
            .get("tier1_streamed_layers")
            .and_then(|v| v.as_u64())
            .unwrap_or(0);
        let used = nk
            .get("weights_vram_mb")
            .and_then(|v| v.as_u64())
            .unwrap_or(0);
        let tot = nk
            .get("vram_total_mb")
            .and_then(|v| v.as_u64())
            .unwrap_or(0);
        let placement = if t1 > 0 {
            format!("GPU+RAM ({t0} GPU / {t1} CPU)")
        } else {
            format!("GPU ({t0} layers)")
        };
        println!(
            "  Offload   : {} · VRAM {used}/{tot} MiB",
            theme::paint(GREEN, &placement)
        );
    }
    if let Some(sc) = d.get("scheduler") {
        let active = sc
            .get("active_requests")
            .and_then(|v| v.as_u64())
            .unwrap_or(0);
        let queued = sc
            .get("queued_requests")
            .and_then(|v| v.as_u64())
            .unwrap_or(0);
        let done = sc
            .get("total_completed")
            .and_then(|v| v.as_u64())
            .unwrap_or(0);
        println!(
            "  Scheduler : {}",
            theme::paint(
                GRAY,
                &format!("active={active} queued={queued} completed={done}")
            )
        );
    }
    Ok(())
}

pub async fn cmd_recommend(url: &str) -> Result<(), String> {
    let client = NkClient::new(url.to_string());
    let hw = client.get_json("/api/hardware").await?;
    let tier = hw
        .get("profile")
        .or_else(|| hw.get("tier"))
        .and_then(|v| v.as_str())
        .unwrap_or("Auto");
    let rec_ctx = hw
        .get("recommended_max_ctx")
        .and_then(|v| v.as_u64())
        .unwrap_or(16384);
    println!(
        "{} {} (recommended ctx: {})",
        theme::paint(&format!("{BOLD}{CYAN}"), "Hardware Advisor:"),
        theme::paint(GREEN, tier),
        format_ctx_short(rec_ctx as usize)
    );
    if let Some(picks) = hw
        .get("recommendations")
        .or_else(|| hw.get("picks"))
        .and_then(|v| v.as_array())
    {
        for (i, p) in picks.iter().enumerate() {
            let role = p.get("role").and_then(|v| v.as_str()).unwrap_or("");
            let pull = p.get("pull").and_then(|v| v.as_str()).unwrap_or("");
            let gb = p.get("size_gb").and_then(|v| v.as_f64()).unwrap_or(0.0);
            let t = p.get("tier").and_then(|v| v.as_str()).unwrap_or("");
            println!(
                "  [{}] {} ({:.1} GB · {})\n      {}",
                i + 1,
                theme::paint(BOLD, role),
                gb,
                theme::paint(YELLOW, t),
                theme::paint(GRAY, &format!("nk pull {pull}"))
            );
        }
    }
    Ok(())
}

#[derive(Debug, Clone)]
pub struct CatalogEntry {
    pub provider: String,
    pub category: String,
    pub base_url: String,
    pub model: String,
    pub size_bytes: Option<u64>,
    pub external: bool,
}

/// Collect ALL available models across local NulKast-LLM (`:8205`) AND every configured
/// corporate / AWS / Azure / remote provider in `~/.nk/config.json`, grouped cleanly by provider.
pub async fn collect_all_models(cfg: &config::AgentConfig, local_url: &str) -> Vec<CatalogEntry> {
    let mut entries = Vec::new();

    // 1. Local NulKast-LLM server (:8205) — fast 2s timeout so offline work laptops stay instant!
    let allow_local = cfg.check_provider_allowed("local").is_ok();
    let local_client = NkClient::new_with_timeout(local_url.to_string(), Duration::from_secs(2));
    let local_cat = "Local (NulKast-LLM)".to_string();
    let local_fut = async move {
        let mut local_entries = Vec::new();
        if !allow_local {
            return local_entries;
        }
        let mut got_local = false;
        if let Ok(tags) = local_client.get_json("/api/tags").await
            && let Some(models) = tags.get("models").and_then(|v| v.as_array())
        {
            got_local = true;
            for m in models {
                let Some(name) = m
                    .get("name")
                    .or_else(|| m.get("model"))
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.is_empty())
                else {
                    continue;
                };
                local_entries.push(CatalogEntry {
                    provider: "local".to_string(),
                    category: local_cat.clone(),
                    base_url: local_url.to_string(),
                    model: name.to_string(),
                    size_bytes: m.get("size").and_then(|v| v.as_u64()),
                    external: m.get("external").and_then(|v| v.as_bool()).unwrap_or(false),
                });
            }
        }
        if !got_local && let Ok(list) = local_client.list_models().await {
            for name in list {
                local_entries.push(CatalogEntry {
                    provider: "local".to_string(),
                    category: local_cat.clone(),
                    base_url: local_url.to_string(),
                    model: name,
                    size_bytes: None,
                    external: false,
                });
            }
        }
        local_entries
    };

    // 2. Fetch uncached remote providers IN PARALLEL alongside the local probe.
    let mut remote_tasks = Vec::new();
    for (pname, pcfg) in &cfg.providers {
        if cfg.check_provider_allowed(pname).is_err() {
            continue;
        }
        let pname_c = pname.clone();
        let mut pcfg_c = pcfg.clone();
        let cat = pcfg_c.category_label(&pname_c);
        let url_c = pcfg_c.base_url.clone();
        if pcfg_c.models.is_empty() {
            if pcfg_c.request_timeout_secs.is_none() {
                pcfg_c.request_timeout_secs = Some(5);
            }
            remote_tasks.push(tokio::spawn(async move {
                let models = if let Ok(c) = NkClient::from_provider(pname_c.clone(), pcfg_c) {
                    c.list_models().await.unwrap_or_default()
                } else {
                    Vec::new()
                };
                (pname_c, cat, url_c, models)
            }));
        } else {
            let cached = pcfg_c.models.clone();
            remote_tasks.push(tokio::spawn(async move { (pname_c, cat, url_c, cached) }));
        }
    }

    let local_entries = local_fut.await;
    entries.extend(local_entries);

    for handle in remote_tasks {
        if let Ok((pname, cat, url_c, models)) = handle.await {
            for m in models {
                entries.push(CatalogEntry {
                    provider: pname.clone(),
                    category: cat.clone(),
                    base_url: url_c.clone(),
                    model: m,
                    size_bytes: None,
                    external: false,
                });
            }
        }
    }

    entries
}

/// Print unified, continuously-numbered `[1]..[N]` models grouped by provider category.
pub fn print_categorized_models(
    entries: &[CatalogEntry],
    active_provider: Option<&str>,
    active_model: Option<&str>,
) {
    if entries.is_empty() {
        println!(
            "{}",
            theme::warn_msg(
                "No models found. Run `nk pull <spec>`, `nk scan`, or `nk provider add <name> --url ... --discover`."
            )
        );
        return;
    }

    let mut last_provider: Option<&str> = None;
    for (i, e) in entries.iter().enumerate() {
        if last_provider != Some(e.provider.as_str()) {
            if last_provider.is_some() {
                println!();
            }
            println!(
                "{} {}",
                theme::paint(&format!("{BOLD}{CYAN}"), &e.category),
                theme::paint(
                    GRAY,
                    &format!("· {}", config::redact_url_secrets(&e.base_url))
                )
            );
            last_provider = Some(e.provider.as_str());
        }
        let is_active =
            active_provider == Some(e.provider.as_str()) && active_model == Some(e.model.as_str());
        let mark = if is_active {
            theme::paint(GREEN, "*")
        } else {
            " ".to_string()
        };
        let display_name = if e.provider == "local" {
            e.model.clone()
        } else {
            format!("{}/{}", e.provider, e.model)
        };
        let suffix = match (e.size_bytes, e.external) {
            (Some(sz), true) => format!(
                "  {:>6.2} GB {}",
                sz as f64 / (1024.0 * 1024.0 * 1024.0),
                theme::paint(CYAN, "[linked]")
            ),
            (Some(sz), false) => format!("  {:>6.2} GB", sz as f64 / (1024.0 * 1024.0 * 1024.0)),
            (None, _) => String::new(),
        };
        println!("  {mark} [{:>2}] {display_name}{suffix}", i + 1);
    }
}

pub async fn cmd_list_remote(url: &str) -> Result<(), String> {
    let ws = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    let (cfg, _) = config::load_merged_config(&ws);
    let entries = collect_all_models(&cfg, url).await;
    if entries.is_empty() && cfg.providers.is_empty() {
        // Preserve clear error when :8205 is unreachable and no remote providers are configured.
        let client = NkClient::new(url.to_string());
        let _ = client.get_json("/api/tags").await?;
    }
    let def_prov = cfg.default_provider.as_deref().or(Some("local"));
    let def_model = if def_prov == Some("local") {
        cfg.default_model.as_deref()
    } else {
        def_prov
            .and_then(|p| cfg.providers.get(p))
            .and_then(|pc| pc.default_model.as_deref())
    };
    print_categorized_models(&entries, def_prov, def_model);
    Ok(())
}

pub fn print_scan_report(title: &str, report: &ScanReport) {
    println!("{}", theme::paint(&format!("{BOLD}{CYAN}"), title));
    let existing_roots: Vec<_> = report.searched_roots.iter().filter(|r| r.exists).collect();
    if existing_roots.is_empty() {
        println!(
            "  {}",
            theme::paint(
                GRAY,
                &format!(
                    "No existing external cache dirs found (checked {} locations)",
                    report.searched_roots.len()
                )
            )
        );
    } else {
        println!(
            "  Scanned {} active cache location(s):",
            existing_roots.len()
        );
        for r in &existing_roots {
            println!(
                "    {} [{}] {}",
                theme::paint(GREEN, "•"),
                theme::paint(CYAN, &r.source),
                r.path
            );
        }
    }

    if report.found.is_empty() {
        println!(
            "  {}",
            theme::paint(GRAY, "No GGUF models discovered in these locations.")
        );
    } else {
        println!();
        println!("  {:<44} {:<14} {:>9}  STATUS", "MODEL", "SOURCE", "SIZE");
        for m in &report.found {
            let gb = m.size_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
            let shards = if m.shard_count > 1 {
                format!(" ({} shards)", m.shard_count)
            } else {
                String::new()
            };
            let status_colored = match m.status.as_str() {
                "registered" => theme::paint(GREEN, "linked (new)"),
                "already_registered" => theme::paint(GRAY, "already linked"),
                _ => theme::paint(YELLOW, "found (host/dry-run)"),
            };
            println!(
                "  {:<44} {:<14} {:>6.2} GB  {}{shards}",
                m.name, m.source_kind, gb, status_colored
            );
            println!("      {}", theme::paint(GRAY, &m.path));
        }
        println!();
        println!(
            "  Summary: {} total · {} newly linked · {} already in catalog",
            report.found.len(),
            theme::paint(GREEN, &report.newly_registered.to_string()),
            report.already_registered
        );
    }
    for w in &report.warnings {
        println!("  {} {}", theme::paint(YELLOW, "⚠"), w);
    }
}

pub async fn cmd_scan_remote(
    url: &str,
    extra_paths: &[PathBuf],
    dry_run: bool,
) -> Result<(), String> {
    let client = NkClient::new(url.to_string());
    let path_strings: Vec<String> = extra_paths
        .iter()
        .map(|p| p.to_string_lossy().into_owned())
        .collect();
    let val = if dry_run && path_strings.is_empty() {
        client.get_json("/api/scan").await?
    } else {
        client
            .post_json(
                "/api/scan",
                &serde_json::json!({
                    "paths": path_strings,
                    "register": !dry_run
                }),
            )
            .await?
    };
    let server_report: ScanReport =
        serde_json::from_value(val).map_err(|e| format!("invalid /api/scan response: {e}"))?;
    print_scan_report("Server Cache Scan (:8205)", &server_report);

    // Also scan the host filesystem locally so llama.cpp / Ollama / HF / LM Studio caches on
    // the host are located even if they haven't been mounted into the Docker container yet.
    let host_report = ModelHub::scan_paths_readonly(extra_paths);
    let host_only_models: Vec<_> = host_report
        .found
        .iter()
        .filter(|m| {
            !server_report
                .found
                .iter()
                .any(|sm| sm.path == m.path || (sm.name == m.name && sm.size_bytes == m.size_bytes))
        })
        .cloned()
        .collect();

    if !host_only_models.is_empty() {
        let mut filtered_host = host_report.clone();
        filtered_host.found = host_only_models;
        println!();
        print_scan_report(
            "Host-Only Caches (not yet mounted into Docker)",
            &filtered_host,
        );
        let unmounted_dirs: Vec<String> = filtered_host
            .searched_roots
            .iter()
            .filter(|r| r.exists)
            .filter(|r| {
                filtered_host
                    .found
                    .iter()
                    .any(|m| m.path.starts_with(&r.path))
            })
            .map(|r| r.path.clone())
            .collect();
        if !unmounted_dirs.is_empty() {
            println!();
            println!(
                "  {} To use these host-only models in NulKast-LLM without copying, re-run:",
                theme::paint(CYAN, "Tip:")
            );
            println!(
                "    {}",
                theme::paint(
                    WHITE,
                    &format!(
                        "NULKAST_EXTERNAL_DIRS=\"{}\" ./setup.sh",
                        unmounted_dirs.join(":")
                    )
                )
            );
        }
    } else if host_report.found.is_empty() {
        println!();
        println!(
            "  {} Checked {} standard host locations (llama.cpp, HF, Ollama, LM Studio, Windows AppData) — none exist on host yet.",
            theme::paint(GRAY, "Host scan:"),
            host_report.searched_roots.len()
        );
    } else {
        println!();
        println!(
            "  {} All {} host cache model(s) are mounted and visible to :8205.",
            theme::paint(GREEN, "Host sync:"),
            host_report.found.len()
        );
    }

    println!();
    println!(
        "  {} To share NulKast-LLM's models TO llama.cpp (zero-copy read-only mount):",
        theme::paint(CYAN, "Share -> llama.cpp:")
    );
    println!(
        "    {}",
        theme::paint(
            GRAY,
            "docker run --rm -v nulkast-llm_nk-models:/models:ro <llama.cpp-image> ..."
        )
    );
    Ok(())
}

pub async fn cmd_pull_remote(url: &str, spec: &str) -> Result<(), String> {
    let client = NkClient::new(url.to_string());
    let started = client
        .post_json("/api/jobs/pull", &serde_json::json!({"name": spec}))
        .await?;
    let job_id = started
        .pointer("/job/id")
        .and_then(|v| v.as_u64())
        .unwrap_or(0);
    println!(
        "{}",
        theme::ok_msg(&format!("Pulling {spec} (job #{job_id})..."))
    );
    loop {
        tokio::time::sleep(Duration::from_millis(500)).await;
        let jobs = client.get_json("/api/jobs").await?;
        let Some(arr) = jobs.get("jobs").and_then(|v| v.as_array()) else {
            break;
        };
        let Some(j) = arr
            .iter()
            .find(|x| x.get("id").and_then(|v| v.as_u64()) == Some(job_id))
        else {
            break;
        };
        let status = j.get("status").and_then(|v| v.as_str()).unwrap_or("");
        let phase = j.get("phase").and_then(|v| v.as_str()).unwrap_or("");
        let dl_mb = j
            .get("downloaded_bytes")
            .and_then(|v| v.as_u64())
            .unwrap_or(0) as f64
            / (1024.0 * 1024.0);
        let speed = j.get("speed_mb_s").and_then(|v| v.as_f64()).unwrap_or(0.0);
        if let Some(pct) = j.get("percent").and_then(|v| v.as_f64()) {
            let tot_mb = j.get("total_bytes").and_then(|v| v.as_u64()).unwrap_or(0) as f64
                / (1024.0 * 1024.0);
            eprint!(
                "\r\x1b[2K  {pct:5.1}% ({dl_mb:7.1}/{tot_mb:7.1} MiB) {speed:5.1} MiB/s · {phase}"
            );
        } else {
            eprint!("\r\x1b[2K  {dl_mb:7.1} MiB ({speed:5.1} MiB/s) · {phase}");
        }
        let _ = io::stderr().flush();
        if status == "completed" {
            eprintln!();
            println!("{}", theme::ok_msg(&format!("Downloaded {spec}")));
            return Ok(());
        }
        if status == "failed" {
            eprintln!();
            let err = j
                .get("error")
                .and_then(|v| v.as_str())
                .unwrap_or("pull failed");
            return Err(err.to_string());
        }
    }
    Ok(())
}

pub async fn cmd_rm_remote(url: &str, name: &str) -> Result<(), String> {
    let client = NkClient::new(url.to_string());
    let _ = client
        .delete_json("/api/delete", &serde_json::json!({"name": name}))
        .await?;
    println!("{}", theme::ok_msg(&format!("Removed {name}")));
    Ok(())
}

pub async fn cmd_doctor(url: &str) -> Result<(), String> {
    cmd_status(url).await?;
    println!();
    cmd_diag(url).await?;
    println!();
    cmd_list_remote(url).await?;
    Ok(())
}

pub fn cmd_opencode_config(url: &str) {
    let base = format!("{}/v1", url.trim_end_matches('/'));
    let doc = serde_json::json!({
        "$schema": "https://opencode.ai/config.json",
        "provider": {
            "nulkast": {
                "npm": "@ai-sdk/openai-compatible",
                "name": "NulKast-LLM (Local)",
                "options": { "baseURL": base, "apiKey": "nk-local" },
                "models": {
                    "qwen4-35b-a3b:q4_k_m": { "name": "Qwen4 35B-A3B" }
                }
            }
        }
    });
    println!("{}", serde_json::to_string_pretty(&doc).unwrap_or_default());
}

#[derive(Args, Debug, Clone)]
pub struct ProviderAddArgs {
    /// Short provider name (e.g. `corp`, `azure`, `litellm`)
    pub name: String,
    /// Gateway base URL (e.g. `https://llm-gw.corp.internal/v1`)
    #[arg(long)]
    pub url: String,
    /// Provider kind: `openai-compat` (default) or `nulkast`
    #[arg(long = "type", default_value = "openai-compat")]
    pub kind: String,
    /// Optional friendly category label for `/list` & `nk list` (e.g. `AWS Bedrock`, `Acme Corp Gateway`)
    #[arg(long)]
    pub label: Option<String>,
    /// Env var holding API key / Bearer token (recommended over --api-key)
    #[arg(long)]
    pub api_key_env: Option<String>,
    /// Static API key (prefer --api-key-env or --auth-cmd for corporate secrets)
    #[arg(long)]
    pub api_key: Option<String>,
    /// Shell command printing a token or JSON `{"token":"...","headers":{...},"expires_in":900}`
    #[arg(long)]
    pub auth_cmd: Option<String>,
    /// Custom auth header name (default `Authorization`, e.g. `api-key` for Azure)
    #[arg(long)]
    pub auth_header: Option<String>,
    /// Custom auth header prefix (default `Bearer ` for Authorization, empty otherwise)
    #[arg(long)]
    pub auth_prefix: Option<String>,
    /// Extra static HTTP header(s) as `Key=Value` (repeatable)
    #[arg(short = 'H', long = "header")]
    pub headers: Vec<String>,
    /// Extra URL query param(s) as `key=value` (repeatable, e.g. `api-version=2024-10-21`)
    #[arg(short = 'Q', long = "query")]
    pub query_params: Vec<String>,
    /// Custom chat completions path override
    #[arg(long)]
    pub chat_path: Option<String>,
    /// Custom models listing path override
    #[arg(long)]
    pub models_path: Option<String>,
    /// Path to corporate/internal Root CA PEM bundle
    #[arg(long)]
    pub ca_cert: Option<String>,
    /// Context window for this gateway (e.g. `128k`, `200k`)
    #[arg(long)]
    pub ctx: Option<String>,
    /// Default model ID for this provider
    #[arg(long)]
    pub default_model: Option<String>,
    /// Explicit model ID(s) to seed into config (repeatable)
    #[arg(long = "model")]
    pub models: Vec<String>,
    /// Send `max_completion_tokens` instead of `max_tokens`
    #[arg(long, default_value_t = false)]
    pub use_max_completion_tokens: bool,
    /// Send `reasoning_effort` in chat payloads (off by default for strict gateways)
    #[arg(long, default_value_t = false)]
    pub send_reasoning_effort: bool,
    /// Optional default sampling temperature (`0.0`..=`2.0`) for this provider
    #[arg(long = "temp", alias = "temperature")]
    pub temp: Option<String>,
    /// Omit `temperature` from chat payloads (required by OpenAI/Azure o-series & strict reasoning gateways)
    #[arg(long, default_value_t = false)]
    pub no_temperature: bool,
    /// Optional HTTP request timeout in seconds for this provider
    #[arg(long)]
    pub timeout_secs: Option<u64>,
    /// Set this provider as the default in ~/.nk/config.json
    #[arg(long, default_value_t = false)]
    pub set_default: bool,
    /// Query `/v1/models` immediately after adding and save discovered models
    #[arg(long, default_value_t = false)]
    pub discover: bool,
}

#[derive(Args, Debug, Clone)]
pub struct ProviderAddGoogleArgs {
    /// Provider name in ~/.nk/config.json (default: `gcp` when --project is set, `gemini` otherwise)
    #[arg(default_value = "")]
    pub name: String,
    /// Google Cloud Project ID for Vertex AI (omit for Google AI Studio / personal Gemini API)
    #[arg(long, env = "GOOGLE_CLOUD_PROJECT")]
    pub project: Option<String>,
    /// Vertex AI location (default: `global`; e.g. `us-central1`, `europe-west4`)
    #[arg(long, default_value = "global")]
    pub location: String,
    /// Use `gcloud auth application-default print-access-token` instead of `gcloud auth print-access-token`
    #[arg(long, default_value_t = false)]
    pub adc: bool,
    /// Env var holding personal Gemini API key (default: `GEMINI_API_KEY` when --project is omitted)
    #[arg(long)]
    pub api_key_env: Option<String>,
    /// Optional direct Gemini API key (prefer --api-key-env GEMINI_API_KEY)
    #[arg(long)]
    pub api_key: Option<String>,
    /// Optional custom auth command override (defaults to `gcloud auth print-access-token` for Vertex AI)
    #[arg(long)]
    pub auth_cmd: Option<String>,
    /// Optional friendly category label for `/list` & `nk list`
    #[arg(long)]
    pub label: Option<String>,
    /// Optional base URL override (auto-computed for Vertex AI or Gemini API when omitted)
    #[arg(long)]
    pub base_url: Option<String>,
    /// Explicit Gemini model ID(s) to seed into config (repeatable)
    #[arg(long = "model")]
    pub models: Vec<String>,
    /// Default model ID for this Google provider
    #[arg(long)]
    pub default_model: Option<String>,
    /// Context window override (default: `1048576` / 1M)
    #[arg(long)]
    pub ctx: Option<String>,
    /// Set this Google Cloud provider as the default in ~/.nk/config.json
    #[arg(long, default_value_t = false)]
    pub set_default: bool,
    /// Query `/models` right after adding and save discovered Gemini models
    #[arg(long, default_value_t = false)]
    pub discover: bool,
}

#[derive(Subcommand, Debug, Clone)]
pub enum ProviderSubcommand {
    /// List configured local and corporate/remote gateway providers
    List,
    /// Add or update a named OpenAI-compatible gateway provider in ~/.nk/config.json
    Add(Box<ProviderAddArgs>),
    /// Quick-setup Google Cloud Vertex AI (`--project`) or personal Gemini API (`GEMINI_API_KEY`)
    #[command(name = "add-google")]
    AddGoogle(Box<ProviderAddGoogleArgs>),
    /// Query a provider's `/v1/models` endpoint and save discovered models into ~/.nk/config.json
    Discover {
        /// Provider name (e.g. `corp`)
        name: String,
    },
    /// Set the default provider in ~/.nk/config.json (`local` or any configured provider)
    Use {
        /// Provider name (use `local` to switch back to local :8205)
        name: String,
    },
    /// Remove a configured provider from ~/.nk/config.json
    Rm {
        /// Provider name to remove
        name: String,
    },
}

fn parse_kv_pairs(raw: &[String], flag_name: &str) -> Result<BTreeMap<String, String>, String> {
    let mut map = BTreeMap::new();
    for item in raw {
        let Some((k, v)) = item.split_once('=').or_else(|| item.split_once(':')) else {
            return Err(format!(
                "invalid {flag_name} `{item}` (expected `Key=Value`)"
            ));
        };
        let key = k.trim();
        let val = v.trim();
        if key.is_empty() {
            return Err(format!("empty key in {flag_name} `{item}`"));
        }
        map.insert(key.to_string(), val.to_string());
    }
    Ok(map)
}

pub async fn cmd_provider(action: ProviderSubcommand, local_url: &str) -> Result<(), String> {
    match action {
        ProviderSubcommand::List => {
            let cfg = config::load_config();
            let active = cfg.default_provider.as_deref().unwrap_or("local");
            println!(
                "{}",
                theme::paint(
                    &format!("{BOLD}{CYAN}"),
                    "Configured Providers (~/.nk/config.json)"
                )
            );
            let local_mark = if active == "local" || active == "nulkast" {
                "*"
            } else {
                " "
            };
            println!(
                "  {local_mark} {:<16} {:<14} {:<42} auth=none",
                theme::paint(GREEN, "local"),
                "nulkast",
                local_url
            );
            for (name, p) in &cfg.providers {
                let mark = if active == name { "*" } else { " " };
                let models_note = if p.models.is_empty() {
                    String::new()
                } else {
                    format!(" ({} models)", p.models.len())
                };
                println!(
                    "  {mark} {:<16} {:<14} {:<42} auth={}{models_note}",
                    theme::paint(CYAN, name),
                    p.kind,
                    config::redact_url_secrets(&p.base_url),
                    p.auth_summary()
                );
            }
            if cfg.providers.is_empty() {
                println!(
                    "\n  {}",
                    theme::paint(
                        GRAY,
                        "Add a corporate gateway with: nk provider add corp --url https://gw.corp/v1 --api-key-env CORP_TOKEN --discover"
                    )
                );
            }
            Ok(())
        }
        ProviderSubcommand::Add(boxed) => {
            let ProviderAddArgs {
                name,
                url,
                kind,
                label,
                api_key_env,
                api_key,
                auth_cmd,
                auth_header,
                auth_prefix,
                headers,
                query_params,
                chat_path,
                models_path,
                ca_cert,
                ctx,
                default_model,
                models,
                use_max_completion_tokens,
                send_reasoning_effort,
                temp,
                no_temperature,
                timeout_secs,
                set_default,
                discover,
            } = *boxed;
            let clean_name = name.trim();
            if clean_name.is_empty() || clean_name.contains('/') || clean_name.contains(':') {
                return Err(format!(
                    "invalid provider name `{name}` (avoid `/` and `:`)"
                ));
            }
            if clean_name.eq_ignore_ascii_case("local") {
                return Err("`local` is reserved for the local NulKast-LLM :8205 server".into());
            }
            let hdr_map = parse_kv_pairs(&headers, "--header")?;
            let q_map = parse_kv_pairs(&query_params, "--query")?;
            let ctx_tokens = match ctx.as_deref() {
                Some(raw) => parse_ctx_value(raw)?,
                None => None,
            };
            let prov_temp = match temp.as_deref() {
                Some(raw) => parse_temperature(raw)?,
                None => None,
            };
            let pcfg = ProviderConfig {
                kind: kind.trim().to_string(),
                label,
                base_url: url.trim().trim_end_matches('/').to_string(),
                api_key_env,
                api_key,
                auth_cmd,
                auth_header,
                auth_prefix,
                headers: hdr_map,
                query_params: q_map,
                chat_path,
                models_path,
                ca_cert_path: ca_cert,
                models,
                default_model,
                context_window: ctx_tokens,
                send_reasoning_effort: if send_reasoning_effort {
                    Some(true)
                } else {
                    None
                },
                include_usage: None,
                use_max_completion_tokens: if use_max_completion_tokens {
                    Some(true)
                } else {
                    None
                },
                temperature: prov_temp,
                send_temperature: if no_temperature { Some(false) } else { None },
                connect_timeout_secs: None,
                request_timeout_secs: timeout_secs,
            };
            let mut cfg = config::load_config();
            cfg.providers.insert(clean_name.to_string(), pcfg);
            if set_default {
                cfg.default_provider = Some(clean_name.to_string());
            }
            config::save_config(&cfg)
                .map_err(|e| format!("failed to save ~/.nk/config.json: {e}"))?;
            println!(
                "{}",
                theme::ok_msg(&format!(
                    "Saved provider `{clean_name}` -> {} ({})",
                    url.trim(),
                    if set_default { "default" } else { "configured" }
                ))
            );
            if discover {
                cmd_provider_discover(clean_name).await?;
            }
            Ok(())
        }
        ProviderSubcommand::AddGoogle(boxed) => {
            let ProviderAddGoogleArgs {
                name,
                project,
                location,
                adc,
                api_key_env,
                api_key,
                auth_cmd,
                label,
                base_url,
                mut models,
                default_model,
                ctx,
                set_default,
                discover,
            } = *boxed;

            let is_vertex = project
                .as_deref()
                .map(str::trim)
                .is_some_and(|s| !s.is_empty());
            let clean_name = if !name.trim().is_empty() {
                name.trim().to_string()
            } else if is_vertex {
                "gcp".to_string()
            } else {
                "gemini".to_string()
            };
            if clean_name.contains('/')
                || clean_name.contains(':')
                || clean_name.eq_ignore_ascii_case("local")
            {
                return Err(format!("invalid provider name `{clean_name}`"));
            }

            let resolved_url = if let Some(u) = base_url.filter(|s| !s.trim().is_empty()) {
                u.trim().trim_end_matches('/').to_string()
            } else if let Some(ref proj) =
                project.as_deref().map(str::trim).filter(|s| !s.is_empty())
            {
                let loc = location.trim();
                let host = if loc.eq_ignore_ascii_case("global") {
                    "aiplatform.googleapis.com".to_string()
                } else {
                    format!("{loc}-aiplatform.googleapis.com")
                };
                format!("https://{host}/v1/projects/{proj}/locations/{loc}/endpoints/openapi")
            } else {
                "https://generativelanguage.googleapis.com/v1beta/openai".to_string()
            };

            let resolved_auth_cmd = if is_vertex {
                Some(auth_cmd.unwrap_or_else(|| {
                    if adc {
                        "gcloud auth application-default print-access-token".to_string()
                    } else {
                        "gcloud auth print-access-token".to_string()
                    }
                }))
            } else {
                auth_cmd
            };
            let resolved_api_key_env =
                if !is_vertex && resolved_auth_cmd.is_none() && api_key.is_none() {
                    Some(api_key_env.unwrap_or_else(|| "GEMINI_API_KEY".to_string()))
                } else {
                    api_key_env
                };

            if models.is_empty() && !discover {
                if is_vertex {
                    models = vec![
                        "google/gemini-2.5-pro".to_string(),
                        "google/gemini-2.5-flash".to_string(),
                    ];
                } else {
                    models = vec!["gemini-2.5-pro".to_string(), "gemini-2.5-flash".to_string()];
                }
            }
            let resolved_default_model = default_model.or_else(|| models.first().cloned());
            let ctx_tokens = match ctx.as_deref() {
                Some(raw) => parse_ctx_value(raw)?.unwrap_or(1_048_576),
                None => 1_048_576,
            };
            let resolved_label = label.or_else(|| {
                Some(if is_vertex {
                    format!("Google Cloud (Vertex AI · {clean_name})")
                } else {
                    format!("Google Cloud (Gemini API · {clean_name})")
                })
            });

            let pcfg = ProviderConfig {
                kind: "openai-compat".to_string(),
                label: resolved_label,
                base_url: resolved_url.clone(),
                api_key_env: resolved_api_key_env.clone(),
                api_key,
                auth_cmd: resolved_auth_cmd.clone(),
                auth_header: None,
                auth_prefix: None,
                headers: BTreeMap::new(),
                query_params: BTreeMap::new(),
                chat_path: None,
                models_path: None,
                ca_cert_path: None,
                models,
                default_model: resolved_default_model,
                context_window: Some(ctx_tokens),
                send_reasoning_effort: Some(false),
                include_usage: Some(true),
                use_max_completion_tokens: Some(false),
                temperature: None,
                send_temperature: Some(true),
                connect_timeout_secs: None,
                request_timeout_secs: None,
            };

            let mut cfg = config::load_config();
            cfg.providers.insert(clean_name.clone(), pcfg);
            if set_default {
                cfg.default_provider = Some(clean_name.clone());
            }
            config::save_config(&cfg)
                .map_err(|e| format!("failed to save ~/.nk/config.json: {e}"))?;
            println!(
                "{}",
                theme::ok_msg(&format!(
                    "Saved Google Cloud provider `{clean_name}` ({}) -> {resolved_url}",
                    if is_vertex { "Vertex AI" } else { "Gemini API" }
                ))
            );
            if is_vertex {
                let has_gcloud = std::process::Command::new("sh")
                    .arg("-c")
                    .arg("command -v gcloud >/dev/null 2>&1")
                    .status()
                    .is_ok_and(|s| s.success());
                if !has_gcloud
                    && resolved_auth_cmd
                        .as_deref()
                        .is_some_and(|c| c.contains("gcloud"))
                {
                    println!(
                        "  {} `gcloud` CLI not found in PATH. Authenticate via `gcloud auth login` (or `gcloud auth application-default login` with `--adc`), or use personal Gemini API with `--api-key-env GEMINI_API_KEY`.",
                        theme::paint(YELLOW, "Auth note:")
                    );
                }
            } else if let Some(ref env_var) = resolved_api_key_env
                && std::env::var(env_var)
                    .ok()
                    .is_none_or(|v| v.trim().is_empty())
            {
                println!(
                    "  {} Set `export {env_var}=<your-google-ai-studio-key>` in your shell before running `nk`.",
                    theme::paint(YELLOW, "Auth note:")
                );
            }
            if discover {
                cmd_provider_discover(&clean_name).await?;
            }
            Ok(())
        }
        ProviderSubcommand::Discover { name } => cmd_provider_discover(&name).await.map(|_| ()),
        ProviderSubcommand::Use { name } => {
            let clean = name.trim();
            let mut cfg = config::load_config();
            if clean.eq_ignore_ascii_case("local") || clean.eq_ignore_ascii_case("nulkast") {
                cfg.default_provider = Some("local".to_string());
                config::save_config(&cfg).map_err(|e| format!("failed to save config: {e}"))?;
                println!(
                    "{}",
                    theme::ok_msg("Default provider set to `local` (:8205).")
                );
                return Ok(());
            }
            if !cfg.providers.contains_key(clean) {
                return Err(format!(
                    "provider `{clean}` not found (run `nk provider list`)"
                ));
            }
            cfg.default_provider = Some(clean.to_string());
            config::save_config(&cfg).map_err(|e| format!("failed to save config: {e}"))?;
            println!(
                "{}",
                theme::ok_msg(&format!("Default provider set to `{clean}`."))
            );
            Ok(())
        }
        ProviderSubcommand::Rm { name } => {
            let clean = name.trim();
            let mut cfg = config::load_config();
            if cfg.providers.remove(clean).is_none() {
                return Err(format!("provider `{clean}` not found in ~/.nk/config.json"));
            }
            if cfg.default_provider.as_deref() == Some(clean) {
                cfg.default_provider = Some("local".to_string());
            }
            config::save_config(&cfg).map_err(|e| format!("failed to save config: {e}"))?;
            println!("{}", theme::ok_msg(&format!("Removed provider `{clean}`.")));
            Ok(())
        }
    }
}

pub async fn cmd_provider_discover(name: &str) -> Result<Vec<String>, String> {
    let clean = name.trim();
    let mut cfg = config::load_config();
    let pcfg = cfg
        .providers
        .get(clean)
        .cloned()
        .ok_or_else(|| format!("provider `{clean}` not found in ~/.nk/config.json"))?;
    let client = NkClient::from_provider(clean.to_string(), pcfg.clone())?;
    let models = client.list_models().await?;
    if models.is_empty() {
        println!(
            "{}",
            theme::warn_msg(&format!(
                "Provider `{clean}` responded, but returned 0 models. Add models manually in ~/.nk/config.json."
            ))
        );
        return Ok(models);
    }
    if let Some(entry) = cfg.providers.get_mut(clean) {
        entry.models = models.clone();
        if entry.default_model.is_none() {
            entry.default_model = models.first().cloned();
        }
    }
    config::save_config(&cfg).map_err(|e| format!("failed to save ~/.nk/config.json: {e}"))?;
    println!(
        "{}",
        theme::ok_msg(&format!(
            "Discovered {} model(s) from `{clean}` and saved to ~/.nk/config.json:",
            models.len()
        ))
    );
    for (i, m) in models.iter().enumerate() {
        println!("  [{}] {m}", i + 1);
    }
    Ok(models)
}

#[derive(Subcommand, Debug, Clone)]
pub enum ConfigSubcommand {
    /// Display merged global + workspace configuration (API keys redacted)
    Show,
    /// Print global and active workspace config file paths
    Path,
    /// Set a global configuration key in ~/.nk/config.json (`temp`, `effort`, `ctx`, `max_tokens`, `max_steps`, `auto_compact_pct`, `default_mode`, `default_provider`, `default_model`, `connect_timeout_secs`, `request_timeout_secs`, `verbose`)
    Set { key: String, value: String },
}

pub fn print_effective_config(workspace: &std::path::Path) {
    let (cfg, ws_path) = config::load_merged_config(workspace);
    println!(
        "{}",
        theme::paint(
            &format!("{BOLD}{CYAN}"),
            "NulKast-LLM Effective Configuration"
        )
    );
    println!("  Global    : {}", config::config_path().display());
    if let Some(ref wp) = ws_path {
        println!(
            "  Workspace : {} (override active)",
            theme::paint(GREEN, &wp.display().to_string())
        );
    }
    println!(
        "  Provider  : {}",
        cfg.default_provider.as_deref().unwrap_or("local")
    );
    println!(
        "  Model     : {}",
        cfg.default_model.as_deref().unwrap_or("(auto)")
    );
    println!(
        "  Mode      : {}",
        cfg.default_mode.as_deref().unwrap_or("agent")
    );
    println!(
        "  Temp      : {:.2}",
        cfg.temperature.unwrap_or(config::DEFAULT_TEMPERATURE)
    );
    println!(
        "  Effort    : {}",
        cfg.reasoning_effort.as_deref().unwrap_or("xhigh")
    );
    println!("  Ctx       : {}", cfg.ctx.as_deref().unwrap_or("auto"));
    println!(
        "  MaxTokens : {}",
        cfg.max_tokens
            .map(|n| n.to_string())
            .unwrap_or_else(|| "auto (by effort)".into())
    );
    println!(
        "  MaxSteps  : {}",
        cfg.max_steps.unwrap_or(config::DEFAULT_MAX_STEPS)
    );
    println!(
        "  CompactAt : {}%",
        cfg.auto_compact_pct
            .unwrap_or(config::DEFAULT_AUTO_COMPACT_PCT)
    );
    println!(
        "  Timeouts  : connect={}s · request={}",
        cfg.connect_timeout_secs.unwrap_or(10),
        cfg.request_timeout_secs
            .map(|s| format!("{s}s"))
            .unwrap_or_else(|| "unlimited".into())
    );
    if !cfg.allowed_providers.is_empty() {
        println!(
            "  Policy    : {} [{}]",
            theme::paint(YELLOW, "allowed_providers"),
            cfg.allowed_providers.join(", ")
        );
    }
    if !cfg.providers.is_empty() {
        println!("  Providers : {}", cfg.providers.len());
        for (name, p) in &cfg.providers {
            println!(
                "    • {} [{}] -> {} (auth={}, models={})",
                theme::paint(CYAN, name),
                p.category_label(name),
                config::redact_url_secrets(&p.base_url),
                p.auth_summary(),
                p.models.len()
            );
        }
    }
}

pub fn cmd_config(action: Option<ConfigSubcommand>) -> Result<(), String> {
    let ws = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    match action.unwrap_or(ConfigSubcommand::Show) {
        ConfigSubcommand::Show => {
            print_effective_config(&ws);
            Ok(())
        }
        ConfigSubcommand::Path => {
            println!("global: {}", config::config_path().display());
            let ws_cfg = ws.join(".nk").join("config.json");
            if ws_cfg.is_file() {
                println!("workspace: {}", ws_cfg.display());
            }
            Ok(())
        }
        ConfigSubcommand::Set { key, value } => {
            let mut cfg = config::load_config();
            let k = key.trim().to_ascii_lowercase();
            let v = value.trim();
            match k.as_str() {
                "temp" | "temperature" => {
                    cfg.temperature = parse_temperature(v)?;
                }
                "effort" | "reasoning_effort" => {
                    cfg.reasoning_effort = Some(config::normalize_effort(v)?);
                }
                "ctx" | "context" => {
                    let parsed = parse_ctx_value(v)?;
                    cfg.ctx = parsed.map(|_| v.to_string());
                }
                "max_tokens" | "max-tokens" | "tokens" => {
                    if matches!(
                        v.to_ascii_lowercase().as_str(),
                        "auto" | "default" | "reset"
                    ) {
                        cfg.max_tokens = None;
                    } else {
                        let n: usize = v.parse().map_err(|_| {
                            format!("invalid max_tokens `{v}` (expected integer >= 128 or `auto`)")
                        })?;
                        if n < 128 {
                            return Err("max_tokens must be >= 128".into());
                        }
                        cfg.max_tokens = Some(n);
                    }
                }
                "max_steps" | "max-steps" | "steps" => {
                    if v.eq_ignore_ascii_case("unlimited") || v == "0" {
                        cfg.max_steps = Some(0);
                    } else {
                        let n: usize = v.parse().map_err(|_| {
                            format!("invalid max_steps `{v}` (expected integer or `unlimited`)")
                        })?;
                        cfg.max_steps = Some(n);
                    }
                }
                "auto_compact_pct" | "compact_pct" => {
                    let n: u8 = v.parse().map_err(|_| {
                        format!("invalid auto_compact_pct `{v}` (expected 50..=95)")
                    })?;
                    if !(50..=95).contains(&n) {
                        return Err("auto_compact_pct must be between 50 and 95".into());
                    }
                    cfg.auto_compact_pct = Some(n);
                }
                "default_mode" | "mode" => {
                    let m = v.to_ascii_lowercase();
                    if !matches!(m.as_str(), "agent" | "plan" | "ask") {
                        return Err("default_mode must be `agent`, `plan`, or `ask`".into());
                    }
                    cfg.default_mode = Some(m);
                }
                "default_provider" | "provider" => {
                    if !v.eq_ignore_ascii_case("local") && !cfg.providers.contains_key(v) {
                        return Err(format!(
                            "provider `{v}` is not configured in ~/.nk/config.json"
                        ));
                    }
                    cfg.default_provider = Some(v.to_string());
                }
                "default_model" | "model" => {
                    cfg.default_model = Some(v.to_string());
                }
                "connect_timeout_secs" => {
                    let n: u64 = v
                        .parse()
                        .map_err(|_| format!("invalid connect_timeout_secs `{v}`"))?;
                    cfg.connect_timeout_secs = if n == 0 { None } else { Some(n) };
                }
                "request_timeout_secs" => {
                    let n: u64 = v
                        .parse()
                        .map_err(|_| format!("invalid request_timeout_secs `{v}`"))?;
                    cfg.request_timeout_secs = if n == 0 { None } else { Some(n) };
                }
                "verbose" => {
                    cfg.verbose = Some(matches!(
                        v.to_ascii_lowercase().as_str(),
                        "1" | "true" | "on" | "yes"
                    ));
                }
                other => {
                    return Err(format!(
                        "unknown config key `{other}` (use: temp, effort, ctx, max_tokens, max_steps, auto_compact_pct, default_mode, default_provider, default_model, connect_timeout_secs, request_timeout_secs, verbose)"
                    ));
                }
            }
            config::save_config(&cfg)
                .map_err(|e| format!("failed to save ~/.nk/config.json: {e}"))?;
            println!("{}", theme::ok_msg(&format!("Set {k} = {v}")));
            Ok(())
        }
    }
}
