//! Host-mode HTTP subcommands (`nk diag`, `nk recommend`, `nk doctor`, `nk status`,
//! `nk pull`, `nk list`, `nk rm`, `nk opencode-config`) talking directly to `:8205`.

use std::io::{self, Write};
use std::path::PathBuf;
use std::time::Duration;

use nk_hub::{ModelHub, ScanReport};

use super::client::NkClient;
use super::config::format_ctx_short;
use super::theme::{self, BOLD, CYAN, GRAY, GREEN, WHITE, YELLOW};

pub async fn cmd_status(url: &str) -> Result<(), String> {
    let client = NkClient::new(url.to_string());
    match client.get_json("/api/health").await {
        Ok(h) => {
            let backend = h.get("backend").and_then(|v| v.as_str()).unwrap_or("unknown");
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
    let backend = d.pointer("/backend/name").and_then(|v| v.as_str()).unwrap_or("unknown");
    let device = d.pointer("/backend/device").and_then(|v| v.as_str()).unwrap_or("");
    let isa = d.pointer("/backend/simd_isa").and_then(|v| v.as_str()).unwrap_or("");
    let ctx_mode = d.get("ctx_mode").and_then(|v| v.as_str()).unwrap_or("auto");
    let installed = d.get("installed_models").and_then(|v| v.as_u64()).unwrap_or(0);
    println!("{}", theme::paint(&format!("{BOLD}{CYAN}"), "NulKast-LLM Diagnostics"));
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
        let t1 = nk.get("tier1_streamed_layers").and_then(|v| v.as_u64()).unwrap_or(0);
        let used = nk.get("weights_vram_mb").and_then(|v| v.as_u64()).unwrap_or(0);
        let tot = nk.get("vram_total_mb").and_then(|v| v.as_u64()).unwrap_or(0);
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
        let active = sc.get("active_requests").and_then(|v| v.as_u64()).unwrap_or(0);
        let queued = sc.get("queued_requests").and_then(|v| v.as_u64()).unwrap_or(0);
        let done = sc.get("total_completed").and_then(|v| v.as_u64()).unwrap_or(0);
        println!(
            "  Scheduler : {}",
            theme::paint(GRAY, &format!("active={active} queued={queued} completed={done}"))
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
    let rec_ctx = hw.get("recommended_max_ctx").and_then(|v| v.as_u64()).unwrap_or(16384);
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

pub async fn cmd_list_remote(url: &str) -> Result<(), String> {
    let client = NkClient::new(url.to_string());
    let tags = client.get_json("/api/tags").await?;
    let models = tags
        .get("models")
        .and_then(|v| v.as_array())
        .cloned()
        .unwrap_or_default();
    if models.is_empty() {
        println!("{}", theme::warn_msg("No models installed yet. Run `nk pull <spec>` or `nk recommend`."));
        return Ok(());
    }
    println!("{:<4} {:<68} {:>9}", "#", "MODEL", "SIZE");
    for (i, m) in models.iter().enumerate() {
        let name = m.get("name").and_then(|v| v.as_str()).unwrap_or("?");
        let sz = m.get("size").and_then(|v| v.as_u64()).unwrap_or(0) as f64 / (1024.0 * 1024.0 * 1024.0);
        let ext_tag = if m.get("external").and_then(|v| v.as_bool()).unwrap_or(false) {
            " [linked]"
        } else {
            ""
        };
        println!("{:<4} {:<68} {:>6.2} GB{ext_tag}", i + 1, name, sz);
    }
    Ok(())
}

pub fn print_scan_report(title: &str, report: &ScanReport) {
    println!("{}", theme::paint(&format!("{BOLD}{CYAN}"), title));
    let existing_roots: Vec<_> = report.searched_roots.iter().filter(|r| r.exists).collect();
    if existing_roots.is_empty() {
        println!(
            "  {}",
            theme::paint(GRAY, &format!("No existing external cache dirs found (checked {} locations)", report.searched_roots.len()))
        );
    } else {
        println!("  Scanned {} active cache location(s):", existing_roots.len());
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
        println!("  {}", theme::paint(GRAY, "No GGUF models discovered in these locations."));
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

pub async fn cmd_scan_remote(url: &str, extra_paths: &[PathBuf], dry_run: bool) -> Result<(), String> {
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
            !server_report.found.iter().any(|sm| {
                sm.path == m.path || (sm.name == m.name && sm.size_bytes == m.size_bytes)
            })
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
        theme::paint(GRAY, "docker run --rm -v nulkast-llm_nk-models:/models:ro <llama.cpp-image> ...")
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
    println!("{}", theme::ok_msg(&format!("Pulling {spec} (job #{job_id})...")));
    loop {
        tokio::time::sleep(Duration::from_millis(500)).await;
        let jobs = client.get_json("/api/jobs").await?;
        let Some(arr) = jobs.get("jobs").and_then(|v| v.as_array()) else {
            break;
        };
        let Some(j) = arr.iter().find(|x| x.get("id").and_then(|v| v.as_u64()) == Some(job_id)) else {
            break;
        };
        let status = j.get("status").and_then(|v| v.as_str()).unwrap_or("");
        let phase = j.get("phase").and_then(|v| v.as_str()).unwrap_or("");
        let dl_mb = j.get("downloaded_bytes").and_then(|v| v.as_u64()).unwrap_or(0) as f64 / (1024.0 * 1024.0);
        let speed = j.get("speed_mb_s").and_then(|v| v.as_f64()).unwrap_or(0.0);
        if let Some(pct) = j.get("percent").and_then(|v| v.as_f64()) {
            let tot_mb = j.get("total_bytes").and_then(|v| v.as_u64()).unwrap_or(0) as f64 / (1024.0 * 1024.0);
            eprint!("\r\x1b[2K  {pct:5.1}% ({dl_mb:7.1}/{tot_mb:7.1} MiB) {speed:5.1} MiB/s · {phase}");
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
            let err = j.get("error").and_then(|v| v.as_str()).unwrap_or("pull failed");
            return Err(err.to_string());
        }
    }
    Ok(())
}

pub async fn cmd_rm_remote(url: &str, name: &str) -> Result<(), String> {
    let client = NkClient::new(url.to_string());
    let _ = client.delete_json("/api/delete", &serde_json::json!({"name": name})).await?;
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
