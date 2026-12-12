//! Interactive native Rust coding-agent REPL loop & slash commands.

use std::io::{self, Write};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use super::AgentArgs;
use super::checkpoints::TurnCheckpointer;
use super::client::NkClient;
use super::config::{self, format_ctx_short, parse_ctx_value};
use super::dock::DockTerminal;
use super::mcp::McpManager;
use super::session::{self, SessionStore};
use super::theme::{
    self, BOLD, BORDER_GRAY, CYAN, GRAY, GREEN, MAGENTA, StreamColorizer, WHITE, YELLOW,
};
use super::tools::{self, ActiveCommandHandle};
use super::typeahead::TypeaheadQueue;
use super::workspace::{self, ProjectRules};

const DEFAULT_SYSTEM_PROMPT: &str = "You are NulKast, a concise, accurate local coding assistant. \
Use the available workspace tools to inspect files before editing them. Make clean, minimal changes.";

fn short_model(name: &str) -> String {
    let mut tail = name.rsplit('/').next().unwrap_or(name);
    if let Some(after_colon) = tail.rsplit(':').next()
        && after_colon.ends_with(".gguf")
    {
        tail = after_colon.trim_end_matches(".gguf");
    } else {
        tail = tail.strip_prefix("ollama:").unwrap_or(tail);
    }
    if tail.chars().count() > 24 {
        let head: String = tail.chars().take(23).collect();
        format!("{head}…")
    } else {
        tail.to_string()
    }
}

fn resolve_model_arg(arg: &str, installed: &[String]) -> String {
    if let Ok(idx) = arg.trim().parse::<usize>()
        && idx >= 1
        && idx <= installed.len()
    {
        return installed[idx - 1].clone();
    }
    arg.trim().to_string()
}

fn base64_encode(bytes: &[u8]) -> String {
    const TABLE: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = *chunk.get(1).unwrap_or(&0) as u32;
        let b2 = *chunk.get(2).unwrap_or(&0) as u32;
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(TABLE[((n >> 18) & 63) as usize] as char);
        out.push(TABLE[((n >> 12) & 63) as usize] as char);
        out.push(if chunk.len() > 1 {
            TABLE[((n >> 6) & 63) as usize] as char
        } else {
            '='
        });
        out.push(if chunk.len() > 2 {
            TABLE[(n & 63) as usize] as char
        } else {
            '='
        });
    }
    out
}

fn update_global_config(f: impl FnOnce(&mut config::AgentConfig)) {
    let mut global = config::load_config();
    f(&mut global);
    let _ = config::save_config(&global);
}

fn is_parallel_readonly_tool(name: &str, mcp: &McpManager) -> bool {
    !mcp.has_tool(name) && matches!(name, "read_file" | "list_dir" | "grep_search" | "repo_map")
}

/// Non-blockingly drain piped `stdin` ONLY when `stdin` is not a TTY and already has readable bytes
/// (e.g. `git diff | nk -p "review this"` or `nk -p "explain" < file.rs`). Never blocks on idle pipes
/// and ignores 0-byte `/dev/null` EOF so automated harnesses behave identically.
fn read_piped_stdin_nonblocking() -> Option<String> {
    #[cfg(unix)]
    {
        #[repr(C)]
        struct PollFd {
            fd: i32,
            events: i16,
            revents: i16,
        }
        const POLLIN: i16 = 0x0001;
        unsafe extern "C" {
            fn isatty(fd: i32) -> i32;
            fn poll(fds: *mut PollFd, nfds: u64, timeout: i32) -> i32;
            fn read(fd: i32, buf: *mut std::ffi::c_void, count: usize) -> isize;
        }
        // SAFETY: `isatty(0)` checks whether stdin fd 0 is a terminal.
        if unsafe { isatty(0) } == 1 {
            return None;
        }
        let mut pfd = PollFd {
            fd: 0,
            events: POLLIN,
            revents: 0,
        };
        // SAFETY: `poll` inspects 1 stack-allocated `PollFd` for fd 0 with a 10ms timeout.
        let rc = unsafe { poll(&mut pfd as *mut PollFd, 1, 10) };
        if rc <= 0 || (pfd.revents & POLLIN) == 0 {
            return None;
        }
        const MAX_STDIN_BYTES: usize = 64 * 1024;
        let mut captured = Vec::new();
        let mut chunk = [0u8; 4096];
        while captured.len() < MAX_STDIN_BYTES {
            pfd.revents = 0;
            // SAFETY: 2ms poll between chunks drains active producer pipes without hanging on open idle fds.
            let ready = unsafe { poll(&mut pfd as *mut PollFd, 1, 2) };
            if ready <= 0 || (pfd.revents & POLLIN) == 0 {
                break;
            }
            let want = (MAX_STDIN_BYTES - captured.len()).min(chunk.len());
            // SAFETY: `read(0, ...)` writes at most `want <= chunk.len()` bytes into `chunk`.
            let n = unsafe { read(0, chunk.as_mut_ptr().cast::<std::ffi::c_void>(), want) };
            if n <= 0 {
                break;
            }
            captured.extend_from_slice(&chunk[..n as usize]);
        }
        if captured.is_empty() {
            return None;
        }
        let s = String::from_utf8_lossy(&captured).trim().to_string();
        (!s.is_empty()).then_some(s)
    }
    #[cfg(not(unix))]
    {
        None
    }
}

pub async fn run_repl(args: AgentArgs) -> Result<(), String> {
    let workspace = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    let (mut cfg, ws_cfg_path) = config::load_merged_config(&workspace);

    // Support `-m provider/model` shorthand (e.g. `nk -m corp/gpt-4.1`) AND unified numeric `-m <N>`
    // matching the exact `[1]..[N]` numbering from `nk list` / `/list`!
    let mut requested_provider = args.provider.clone();
    let mut requested_model = args.model.clone();
    if requested_provider.is_none()
        && let Some(ref raw_m) = args.model
    {
        if let Some((prov, bare_m)) = cfg.split_provider_model(raw_m) {
            requested_provider = Some(prov.to_string());
            requested_model = Some(bare_m.to_string());
        } else if let Ok(idx) = raw_m.trim().parse::<usize>()
            && idx >= 1
        {
            let all = super::commands::collect_all_models(&cfg, &args.url).await;
            if let Some(entry) = all.get(idx - 1) {
                requested_provider = Some(entry.provider.clone());
                requested_model = Some(entry.model.clone());
            }
        }
    }
    let url_override = args.url != "http://127.0.0.1:8205" || std::env::var("NULKAST_URL").is_ok();
    let (mut active_provider, mut provider_cfg) =
        cfg.resolve_provider(requested_provider.as_deref(), &args.url, url_override)?;
    let mut client = NkClient::from_provider(active_provider.clone(), provider_cfg.clone())?;

    // Fetch models (and live diagnostics ONLY for local NulKast-LLM servers) in parallel.
    // Zero-RTT remote startup: when targeting a remote provider and we already know the model ID
    // (or have cached `models` in config), skip the startup `GET /v1/models` round-trip!
    let (installed, mut diag) = if client.is_local_nulkast() {
        let (models_res, diag_res) =
            tokio::join!(client.list_models(), client.get_json("/api/diagnostics"));
        (models_res.unwrap_or_default(), diag_res.ok())
    } else {
        let req_is_numeric = requested_model
            .as_deref()
            .and_then(|m| m.trim().parse::<usize>().ok())
            .is_some();
        let need_remote_list = req_is_numeric
            || (requested_model.is_none()
                && provider_cfg.default_model.is_none()
                && provider_cfg.models.is_empty());
        let models = if need_remote_list {
            client.list_models().await.unwrap_or_default()
        } else {
            provider_cfg.models.clone()
        };
        (models, None)
    };
    let mut model = requested_model
        .map(|m| resolve_model_arg(&m, &installed))
        .or_else(|| {
            if client.is_local_nulkast() {
                cfg.default_model.clone()
            } else {
                provider_cfg.default_model.clone()
            }
        })
        .or_else(|| installed.first().cloned())
        .unwrap_or_else(|| "qwen4-35b-a3b:q4_k_m".to_string());

    // Apply CLI --ctx or saved ctx ONLY for local NulKast-LLM servers (remote gateways don't have /api/config/ctx).
    if client.is_local_nulkast()
        && let Some(ref ctx_str) = args.ctx.clone().or_else(|| cfg.ctx.clone())
        && let Ok(parsed) = parse_ctx_value(ctx_str)
    {
        let srv_override = diag
            .as_ref()
            .and_then(|d| d.get("max_ctx_override"))
            .and_then(|v| v.as_u64())
            .map(|n| n as usize);
        let srv_loaded_max = diag
            .as_ref()
            .and_then(|d| d.pointer("/loaded_model/max_seq").and_then(|v| v.as_u64()))
            .map(|n| n as usize);
        let need_post = args.ctx.is_some()
            || (parsed.is_some() && parsed != srv_override && parsed != srv_loaded_max);
        if need_post
            && client
                .post_json("/api/config/ctx", &serde_json::json!({"max_ctx": parsed}))
                .await
                .is_ok()
        {
            diag = client.get_json("/api/diagnostics").await.ok();
        }
    }

    let mut mode = args
        .mode
        .clone()
        .or_else(|| cfg.default_mode.clone())
        .map(|m| m.to_ascii_lowercase())
        .filter(|m| matches!(m.as_str(), "agent" | "plan" | "ask"))
        .unwrap_or_else(|| "agent".to_string());
    let mut effort = args
        .effort
        .as_deref()
        .or(cfg.reasoning_effort.as_deref())
        .and_then(|e| config::normalize_effort(e).ok())
        .unwrap_or_else(|| "xhigh".to_string());
    let mut max_steps: usize = args
        .max_steps
        .or(cfg.max_steps)
        .unwrap_or(config::DEFAULT_MAX_STEPS);
    let mut max_tokens_override: Option<usize> = args.max_tokens.or(cfg.max_tokens);
    let auto_compact_pct: u8 = cfg
        .auto_compact_pct
        .unwrap_or(config::DEFAULT_AUTO_COMPACT_PCT)
        .clamp(50, 95);
    let mut temperature: f32 = match args.temp.as_deref() {
        Some(raw) => config::parse_temperature(raw)?.unwrap_or(config::DEFAULT_TEMPERATURE),
        None => provider_cfg
            .temperature
            .or(cfg.temperature)
            .unwrap_or(config::DEFAULT_TEMPERATURE),
    };
    let mut auto_yes = args.yes;
    let verbose = Arc::new(AtomicBool::new(
        args.verbose || cfg.verbose.unwrap_or(false),
    ));
    let custom_system = args.system.clone();
    let mut project_rules: ProjectRules = if custom_system.is_none() {
        workspace::load_project_rules(&workspace)
    } else {
        ProjectRules::default()
    };
    let system_prompt = custom_system
        .clone()
        .unwrap_or_else(|| workspace::compose_system_prompt(DEFAULT_SYSTEM_PROMPT, &project_rules));

    let store = SessionStore::open_default().ok();
    let mut messages: Vec<serde_json::Value> = vec![serde_json::json!({
        "role": "system",
        "content": system_prompt
    })];
    let mut session_id = String::new();
    let mut resume_banner: Option<Result<String, String>> = None;

    if let Some(ref st) = store {
        if let Some(ref rid) = args.resume {
            if let Ok(loaded) = st.load_messages(rid)
                && !loaded.is_empty()
            {
                messages = loaded;
                session_id = rid.clone();
                resume_banner = Some(Ok(rid.clone()));
            } else {
                resume_banner = Some(Err(format!(
                    "Session `{rid}` not found — starting a new session."
                )));
            }
        } else if args.continue_last {
            if let Some(last) = st.latest_session_id(Some(&workspace), None)
                && let Ok(loaded) = st.load_messages(&last)
                && !loaded.is_empty()
            {
                messages = loaded;
                session_id = last.clone();
                resume_banner = Some(Ok(last));
            } else {
                resume_banner = Some(Err(
                    "No previous session found — starting a new session.".into()
                ));
            }
        }
    }

    let mut ckpt = TurnCheckpointer::new(workspace.clone());
    let mut mcp = McpManager::load_for_workspace(&workspace);
    let mut pending_images: Vec<String> = Vec::new();
    let mut pending_shell_context: Vec<String> = Vec::new();
    let mut dock = DockTerminal::new(short_model(&model), mode.clone(), effort.clone());
    dock.set_workspace(workspace.clone());
    let typeahead = TypeaheadQueue::new();
    let active_cmd = ActiveCommandHandle::new();

    let mut known_max_ctx: usize = if client.is_local_nulkast() {
        diag.as_ref()
            .and_then(|d| {
                d.pointer("/loaded_model/max_seq")
                    .or_else(|| d.pointer("/loaded_model/max_seq_len"))
                    .or_else(|| d.pointer("/max_ctx_override"))
                    .and_then(|v| v.as_u64())
            })
            .map(|n| n as usize)
            .filter(|&n| n >= 1024)
            .unwrap_or(16384)
    } else {
        args.ctx
            .as_deref()
            .and_then(|s| parse_ctx_value(s).ok().flatten())
            .or(provider_cfg.context_window)
            .unwrap_or(128_000)
    };
    let mut last_prompt_tokens: Option<usize> = None;

    let build_tools = |m: &str, mcp_mgr: &McpManager| -> (Vec<serde_json::Value>, usize) {
        let defs = match m {
            "agent" => {
                let mut d = tools::builtin_tool_schemas();
                d.extend_from_slice(mcp_mgr.tool_schemas());
                d
            }
            "plan" => tools::readonly_tool_schemas(),
            _ => return (Vec::new(), 0),
        };
        let chars: usize = defs.iter().map(|t| t.to_string().len()).sum();
        (defs, (chars / 3).max(250))
    };
    let (mut tool_defs, mut tool_schema_tokens) = build_tools(&mode, &mcp);

    // Single-shot `-p` execution (supports piped stdin: `git diff | nk -p "review this"`)
    if let Some(raw_prompt) = args.prompt.clone() {
        let prompt = if let Some(piped) = read_piped_stdin_nonblocking() {
            format!("{raw_prompt}\n\n<stdin>\n{piped}\n</stdin>")
        } else {
            raw_prompt
        };
        run_agent_turn(
            &client,
            &model,
            &mode,
            &tool_defs,
            tool_schema_tokens,
            &mut auto_yes,
            &verbose,
            &workspace,
            &store,
            &mut session_id,
            &mut messages,
            &mut ckpt,
            &mut mcp,
            &mut dock,
            &typeahead,
            &active_cmd,
            &effort,
            temperature,
            max_tokens_override,
            auto_compact_pct,
            max_steps,
            &prompt,
            &mut pending_images,
            &mut pending_shell_context,
            &mut known_max_ctx,
            &mut last_prompt_tokens,
        )
        .await?;
        return Ok(());
    }

    // Build crisp hardware/offload + context badge for the startup header card
    let backend_raw = diag
        .as_ref()
        .and_then(|d| d.pointer("/backend/name").and_then(|v| v.as_str()))
        .unwrap_or("offline");
    let tier0 = diag
        .as_ref()
        .and_then(|d| d.pointer("/nkstream/tier0_layers").and_then(|v| v.as_u64()));
    let tier1 = diag.as_ref().and_then(|d| {
        d.pointer("/nkstream/tier1_streamed_layers")
            .and_then(|v| v.as_u64())
    });
    let hw_badge = if !client.is_local_nulkast() {
        format!("GATEWAY:{active_provider}")
    } else {
        match (backend_raw, tier0, tier1) {
            ("offline", _, _) => "offline".to_string(),
            (b, Some(t0), Some(t1)) if t1 > 0 => {
                format!("{} GPU+RAM ({t0}/{t1})", b.to_ascii_uppercase())
            }
            (b, Some(_), Some(0)) => format!("{} GPU", b.to_ascii_uppercase()),
            (b, _, _) => b.to_ascii_uppercase(),
        }
    };
    let ctx_mode = if client.is_local_nulkast() {
        diag.as_ref()
            .and_then(|d| d.get("ctx_mode").and_then(|v| v.as_str()))
            .unwrap_or("auto")
    } else {
        "gateway"
    };
    let loaded_ctx = if client.is_local_nulkast() {
        diag.as_ref().and_then(|d| {
            d.pointer("/loaded_model/max_seq")
                .or_else(|| d.pointer("/loaded_model/max_seq_len"))
                .or_else(|| d.pointer("/max_ctx_override"))
                .and_then(|v| v.as_u64())
        })
    } else {
        Some(known_max_ctx as u64)
    };
    let ctx_label = match loaded_ctx {
        Some(n) if ctx_mode == "auto" => format!("{} (auto)", format_ctx_short(n as usize)),
        Some(n) => format_ctx_short(n as usize),
        None => ctx_mode.to_string(),
    };

    // Update status bar ctx% immediately if we resumed an existing session on launch.
    if messages.len() > 1 && known_max_ctx > 0 {
        let est = session::estimate_messages_tokens_with_tools(&messages, tool_schema_tokens);
        dock.set_ctx_pct((est as f32 / known_max_ctx as f32) * 100.0);
    }

    // Activate the pinned DECSTBM bottom dock (top border + always-visible input box + bottom border + status bar)
    dock.start(typeahead.clone(), Arc::clone(&verbose));

    let bar = theme::paint(CYAN, "┃");
    let sep = theme::paint(BORDER_GRAY, " · ");
    println!(
        "{bar} {}  {}{sep}{}{sep}ctx {}{sep}effort {}{sep}{}",
        theme::paint(&format!("{BOLD}{CYAN}"), "NulKast-LLM"),
        theme::paint(&format!("{BOLD}{GREEN}"), &short_model(&model)),
        theme::paint(YELLOW, &hw_badge),
        theme::paint(CYAN, &ctx_label),
        theme::paint(MAGENTA, &effort),
        theme::paint(WHITE, &mode),
    );
    if let Some(ref wsp) = ws_cfg_path {
        println!(
            "{bar} {}",
            theme::paint(GRAY, &format!("repo policy: {}", wsp.display()))
        );
    }
    if !project_rules.files.is_empty() {
        println!(
            "{bar} {}",
            theme::paint(
                GRAY,
                &format!(
                    "rules: {} (~{} tok)",
                    project_rules.files.join(", "),
                    project_rules.est_tokens
                )
            )
        );
    }
    println!(
        "{bar} {}\n",
        theme::paint(
            GRAY,
            "/help · @file · !cmd / !!cmd · Tab complete · Shift-Tab mode · Alt-M steer · ^O verbose · Esc stop"
        )
    );
    if let Some(res) = resume_banner {
        match res {
            Ok(tid) => print_resume_summary(&tid, &messages, tool_schema_tokens),
            Err(msg) => println!("{}\n", theme::warn_msg(&msg)),
        }
    }

    loop {
        let input = if let Some(queued) = typeahead.pop_queued() {
            println!("\n{} {queued}", theme::paint(CYAN, "» [queued]"));
            queued
        } else {
            let draft = typeahead.take_draft();
            let Some(line) = dock
                .read_prompt(&verbose, &draft)
                .map_err(|e| e.to_string())?
            else {
                break;
            };
            line
        };
        // Sync live Shift-Tab mode cycle from DockTerminal before processing prompt or command!
        let dock_mode = dock.current_mode();
        if dock_mode != mode {
            mode = dock_mode;
            let (defs, toks) = build_tools(&mode, &mcp);
            tool_defs = defs;
            tool_schema_tokens = toks;
        }
        let trimmed = input.trim();
        if trimmed.is_empty() {
            continue;
        }

        // `pi.dev`-style shell shorthands:
        // - `!!<cmd>` : run locally right in the terminal (zero tokens added to LLM context!)
        // - `!<cmd>`  : run locally, display output, AND attach output to next prompt's context!
        if let Some(local_only_cmd) = trimmed.strip_prefix("!!") {
            let sh_cmd = local_only_cmd.trim();
            if sh_cmd.is_empty() {
                println!(
                    "{}",
                    theme::warn_msg(
                        "Usage: !!<shell command> (runs locally without adding to LLM context)"
                    )
                );
            } else {
                run_interactive_shell_escape(
                    &workspace,
                    sh_cmd,
                    &active_cmd,
                    &dock,
                    &verbose,
                    &typeahead,
                    None,
                );
            }
            continue;
        }
        if let Some(ctx_cmd) = trimmed.strip_prefix('!') {
            let sh_cmd = ctx_cmd.trim();
            if sh_cmd.is_empty() {
                println!(
                    "{}",
                    theme::warn_msg(
                        "Usage: !<shell command> (runs locally and attaches output to next prompt)"
                    )
                );
            } else {
                run_interactive_shell_escape(
                    &workspace,
                    sh_cmd,
                    &active_cmd,
                    &dock,
                    &verbose,
                    &typeahead,
                    Some(&mut pending_shell_context),
                );
            }
            continue;
        }

        let mut pending_plan_prompt: Option<String> = None;
        if trimmed.starts_with('/') {
            let mut parts = trimmed.splitn(2, char::is_whitespace);
            let cmd = parts.next().unwrap_or("");
            let arg = parts.next().unwrap_or("").trim();
            match cmd {
                "/exit" | "/quit" | "/q" => break,
                "/help" | "/?" => print_help(),
                "/clear" | "/new" => {
                    messages.truncate(1);
                    session_id.clear();
                    last_prompt_tokens = None;
                    pending_images.clear();
                    pending_shell_context.clear();
                    ckpt.clear();
                    dock.set_ctx_pct(0.0);
                    dock.refresh_force();
                    println!("{}", theme::ok_msg("Cleared conversation context."));
                }
                "/mode" => {
                    mode = if matches!(arg, "ask" | "agent" | "plan") {
                        arg.to_string()
                    } else if mode == "agent" {
                        "ask".to_string()
                    } else {
                        "agent".to_string()
                    };
                    let (defs, toks) = build_tools(&mode, &mcp);
                    tool_defs = defs;
                    tool_schema_tokens = toks;
                    dock.set_meta(short_model(&model), mode.clone());
                    println!("{}", theme::ok_msg(&format!("Mode -> {mode}")));
                }
                "/plan" | "/planning" => {
                    mode = "plan".to_string();
                    let (defs, toks) = build_tools(&mode, &mcp);
                    tool_defs = defs;
                    tool_schema_tokens = toks;
                    dock.set_meta(short_model(&model), mode.clone());
                    if arg.is_empty() {
                        println!(
                            "{}",
                            theme::ok_msg(
                                "Mode -> plan (read-only research & architecture planning; Shift-Tab or `/mode agent` to build)"
                            )
                        );
                    } else {
                        println!("{}", theme::ok_msg("Mode -> plan"));
                        pending_plan_prompt = Some(arg.to_string());
                    }
                }
                "/effort" | "/think" => {
                    if arg.is_empty() {
                        println!(
                            "Reasoning effort: {} (max_tokens={}) — options: off | low | medium | high | xhigh",
                            theme::paint(MAGENTA, &effort),
                            config::effort_max_tokens(&effort)
                        );
                    } else {
                        match config::normalize_effort(arg) {
                            Ok(norm) => {
                                effort = norm;
                                cfg.reasoning_effort = Some(effort.clone());
                                let eff_c = effort.clone();
                                update_global_config(|g| g.reasoning_effort = Some(eff_c));
                                dock.set_effort(effort.clone());
                                println!(
                                    "{}",
                                    theme::ok_msg(&format!(
                                        "Reasoning effort -> {} (max_tokens={})",
                                        effort,
                                        config::effort_max_tokens(&effort)
                                    ))
                                );
                            }
                            Err(e) => println!("{}", theme::err_msg(&e)),
                        }
                    }
                }
                "/verbose" => {
                    let next = match arg.to_ascii_lowercase().as_str() {
                        "on" | "1" | "true" => true,
                        "off" | "0" | "false" => false,
                        _ => !verbose.load(Ordering::Relaxed),
                    };
                    verbose.store(next, Ordering::Relaxed);
                    cfg.verbose = Some(next);
                    update_global_config(|g| g.verbose = Some(next));
                    dock.refresh_force();
                    println!(
                        "{}",
                        theme::ok_msg(&format!(
                            "Output mode -> {}",
                            if next { "verbose" } else { "compact" }
                        ))
                    );
                }
                "/yes" | "/yolo" => {
                    auto_yes = match arg.to_ascii_lowercase().as_str() {
                        "on" | "1" | "true" => true,
                        "off" | "0" | "false" => false,
                        _ => !auto_yes,
                    };
                    println!(
                        "{}",
                        theme::ok_msg(&format!(
                            "Auto-approve tools -> {}",
                            if auto_yes { "ON" } else { "OFF" }
                        ))
                    );
                }
                "/system" => {
                    if arg.is_empty() {
                        let cur_sys = messages
                            .first()
                            .and_then(|m| m.get("content"))
                            .and_then(|v| v.as_str())
                            .unwrap_or("");
                        let preview: String = cur_sys.chars().take(240).collect();
                        println!(
                            "  {} {}{}",
                            theme::paint(&format!("{BOLD}{CYAN}"), "System Prompt:"),
                            preview.replace('\n', " "),
                            if cur_sys.chars().count() > 240 {
                                "…"
                            } else {
                                ""
                            }
                        );
                    } else if matches!(
                        arg.to_ascii_lowercase().as_str(),
                        "clear" | "reset" | "default" | "off" | "none"
                    ) {
                        let restored =
                            workspace::compose_system_prompt(DEFAULT_SYSTEM_PROMPT, &project_rules);
                        if let Some(first) = messages.first_mut()
                            && first.get("role").and_then(|v| v.as_str()) == Some("system")
                        {
                            first["content"] = serde_json::Value::String(restored);
                        }
                        println!(
                            "{}",
                            theme::ok_msg("System prompt reset to default (+ workspace rules).")
                        );
                    } else {
                        if let Some(first) = messages.first_mut()
                            && first.get("role").and_then(|v| v.as_str()) == Some("system")
                        {
                            first["content"] = serde_json::Value::String(arg.to_string());
                        }
                        println!("{}", theme::ok_msg("Updated session system prompt."));
                    }
                }
                "/opencode" => {
                    super::commands::cmd_opencode_config(client.base_url());
                }
                "/max-steps" | "/steps" => {
                    if arg.is_empty() {
                        let lbl = if max_steps == 0 {
                            "unlimited".to_string()
                        } else {
                            max_steps.to_string()
                        };
                        println!(
                            "Agent step limit: {} — set with `/max-steps <N>` or `/max-steps unlimited`",
                            theme::paint(CYAN, &lbl)
                        );
                    } else {
                        let parsed = if matches!(
                            arg.to_ascii_lowercase().as_str(),
                            "0" | "unlimited" | "inf" | "none"
                        ) {
                            Ok(0usize)
                        } else {
                            arg.parse::<usize>()
                                .map_err(|_| format!("invalid step limit `{arg}` (use a positive number or `unlimited`)"))
                        };
                        match parsed {
                            Ok(n) => {
                                max_steps = n;
                                cfg.max_steps = Some(n);
                                update_global_config(|g| g.max_steps = Some(n));
                                let lbl = if n == 0 {
                                    "unlimited".to_string()
                                } else {
                                    n.to_string()
                                };
                                println!(
                                    "{}",
                                    theme::ok_msg(&format!("Agent step limit -> {lbl}"))
                                );
                            }
                            Err(e) => println!("{}", theme::err_msg(&e)),
                        }
                    }
                }
                "/list" => {
                    cfg = config::load_merged_config(&workspace).0;
                    let entries = super::commands::collect_all_models(&cfg, &args.url).await;
                    super::commands::print_categorized_models(
                        &entries,
                        Some(&active_provider),
                        Some(&model),
                    );
                }
                "/provider" => {
                    cfg = config::load_merged_config(&workspace).0;
                    if arg.is_empty() {
                        println!(
                            "Active provider: {} ({})",
                            theme::paint(GREEN, &active_provider),
                            config::redact_url_secrets(client.base_url())
                        );
                        println!(
                            "  {} local (nulkast · {})",
                            if active_provider == "local" { "*" } else { " " },
                            args.url
                        );
                        for (pname, p) in &cfg.providers {
                            let mark = if active_provider == *pname { "*" } else { " " };
                            println!(
                                "  {mark} {pname} ({} · {} · auth={})",
                                p.kind,
                                config::redact_url_secrets(&p.base_url),
                                p.auth_summary()
                            );
                        }
                    } else if arg.eq_ignore_ascii_case("discover") {
                        if active_provider == "local" {
                            match client.list_models().await {
                                Ok(list) => {
                                    println!(
                                        "{}",
                                        theme::ok_msg(&format!(
                                            "Local server has {} model(s).",
                                            list.len()
                                        ))
                                    );
                                }
                                Err(e) => println!("{}", theme::err_msg(&e)),
                            }
                        } else if let Err(e) =
                            super::commands::cmd_provider_discover(&active_provider).await
                        {
                            println!("{}", theme::err_msg(&e));
                        } else {
                            cfg = config::load_merged_config(&workspace).0;
                            if let Some(updated) = cfg.providers.get(&active_provider) {
                                provider_cfg = updated.clone();
                                if let Ok(c) = NkClient::from_provider(
                                    active_provider.clone(),
                                    provider_cfg.clone(),
                                ) {
                                    client = c;
                                }
                            }
                        }
                    } else {
                        match cfg.resolve_provider(Some(arg), &args.url, false) {
                            Ok((new_name, new_cfg)) => {
                                match NkClient::from_provider(new_name.clone(), new_cfg.clone()) {
                                    Ok(new_client) => {
                                        active_provider = new_name.clone();
                                        provider_cfg = new_cfg.clone();
                                        client = new_client;
                                        cfg.default_provider = Some(active_provider.clone());
                                        let ap_c = active_provider.clone();
                                        update_global_config(|g| g.default_provider = Some(ap_c));
                                        let next_model = if let Some(m) = provider_cfg
                                            .default_model
                                            .clone()
                                            .or_else(|| provider_cfg.models.first().cloned())
                                        {
                                            Some(m)
                                        } else {
                                            client
                                                .list_models()
                                                .await
                                                .unwrap_or_default()
                                                .into_iter()
                                                .next()
                                        };
                                        if let Some(m) = next_model {
                                            model = m;
                                        }
                                        if !client.is_local_nulkast() {
                                            known_max_ctx =
                                                provider_cfg.context_window.unwrap_or(128_000);
                                        }
                                        if let Some(t) = provider_cfg.temperature {
                                            temperature = t;
                                        }
                                        dock.set_meta(short_model(&model), mode.clone());
                                        println!(
                                            "{}",
                                            theme::ok_msg(&format!(
                                                "Switched provider -> {active_provider} ({}) · model={model}",
                                                client.base_url()
                                            ))
                                        );
                                    }
                                    Err(e) => println!("{}", theme::err_msg(&e)),
                                }
                            }
                            Err(e) => println!("{}", theme::err_msg(&e)),
                        }
                    }
                }
                "/model" => {
                    if arg.is_empty() {
                        println!(
                            "Current model: {} (provider: {})",
                            theme::paint(GREEN, &model),
                            theme::paint(CYAN, &active_provider)
                        );
                    } else {
                        cfg = config::load_merged_config(&workspace).0;
                        let mut target_arg = arg.to_string();
                        let mut switched_ok = true;
                        if let Ok(idx) = arg.trim().parse::<usize>()
                            && idx >= 1
                        {
                            let all = super::commands::collect_all_models(&cfg, &args.url).await;
                            if let Some(entry) = all.get(idx - 1) {
                                if entry.provider != active_provider {
                                    match cfg.resolve_provider(
                                        Some(&entry.provider),
                                        &args.url,
                                        false,
                                    ) {
                                        Ok((new_name, new_cfg)) => {
                                            match NkClient::from_provider(
                                                new_name.clone(),
                                                new_cfg.clone(),
                                            ) {
                                                Ok(new_client) => {
                                                    active_provider = new_name;
                                                    provider_cfg = new_cfg;
                                                    client = new_client;
                                                    cfg.default_provider =
                                                        Some(active_provider.clone());
                                                    if !client.is_local_nulkast() {
                                                        known_max_ctx = provider_cfg
                                                            .context_window
                                                            .unwrap_or(128_000);
                                                    }
                                                    if let Some(t) = provider_cfg.temperature {
                                                        temperature = t;
                                                    }
                                                }
                                                Err(e) => {
                                                    println!("{}", theme::err_msg(&e));
                                                    switched_ok = false;
                                                }
                                            }
                                        }
                                        Err(e) => {
                                            println!("{}", theme::err_msg(&e));
                                            switched_ok = false;
                                        }
                                    }
                                }
                                target_arg = entry.model.clone();
                            }
                        } else if let Some((prov, bare)) = cfg.split_provider_model(arg) {
                            match cfg.resolve_provider(Some(prov), &args.url, false) {
                                Ok((new_name, new_cfg)) => {
                                    match NkClient::from_provider(new_name.clone(), new_cfg.clone())
                                    {
                                        Ok(new_client) => {
                                            active_provider = new_name;
                                            provider_cfg = new_cfg;
                                            client = new_client;
                                            cfg.default_provider = Some(active_provider.clone());
                                            if !client.is_local_nulkast() {
                                                known_max_ctx =
                                                    provider_cfg.context_window.unwrap_or(128_000);
                                            }
                                            if let Some(t) = provider_cfg.temperature {
                                                temperature = t;
                                            }
                                            target_arg = bare.to_string();
                                        }
                                        Err(e) => {
                                            println!("{}", theme::err_msg(&e));
                                            switched_ok = false;
                                        }
                                    }
                                }
                                Err(e) => {
                                    println!("{}", theme::err_msg(&e));
                                    switched_ok = false;
                                }
                            }
                        }
                        if switched_ok {
                            // Zero-RTT: only query `/v1/models` if target is still numeric.
                            model = if target_arg.trim().parse::<usize>().is_ok() {
                                let list = client.list_models().await.unwrap_or_default();
                                resolve_model_arg(&target_arg, &list)
                            } else {
                                target_arg.trim().to_string()
                            };
                            let ap_c = active_provider.clone();
                            let m_c = model.clone();
                            let is_loc = client.is_local_nulkast();
                            if is_loc {
                                cfg.default_model = Some(model.clone());
                            } else if let Some(entry) = cfg.providers.get_mut(&active_provider) {
                                entry.default_model = Some(model.clone());
                            }
                            update_global_config(|g| {
                                g.default_provider = Some(ap_c.clone());
                                if is_loc {
                                    g.default_model = Some(m_c);
                                } else if let Some(entry) = g.providers.get_mut(&ap_c) {
                                    entry.default_model = Some(m_c);
                                }
                            });
                            dock.set_meta(short_model(&model), mode.clone());
                            println!(
                                "{}",
                                theme::ok_msg(&format!(
                                    "Switched & saved default model -> {model} (provider: {active_provider})"
                                ))
                            );
                        }
                    }
                }
                "/ctx" => {
                    if !client.is_local_nulkast() {
                        if arg.is_empty() {
                            println!(
                                "  {} gateway ({}) · active {}",
                                theme::paint(&format!("{BOLD}{CYAN}"), "Context:"),
                                active_provider,
                                theme::paint(CYAN, &format_ctx_short(known_max_ctx))
                            );
                        } else {
                            match parse_ctx_value(arg) {
                                Ok(Some(n)) => {
                                    known_max_ctx = n;
                                    provider_cfg.context_window = Some(n);
                                    if let Some(entry) = cfg.providers.get_mut(&active_provider) {
                                        entry.context_window = Some(n);
                                    }
                                    let ap_c = active_provider.clone();
                                    update_global_config(|g| {
                                        if let Some(entry) = g.providers.get_mut(&ap_c) {
                                            entry.context_window = Some(n);
                                        }
                                    });
                                    println!(
                                        "{}",
                                        theme::ok_msg(&format!(
                                            "Gateway context window -> {}",
                                            format_ctx_short(n)
                                        ))
                                    );
                                }
                                Ok(None) => {
                                    known_max_ctx = 128_000;
                                    println!(
                                        "{}",
                                        theme::ok_msg("Gateway context window -> 128k (default)")
                                    );
                                }
                                Err(e) => println!("{}", theme::err_msg(&e)),
                            }
                        }
                    } else if arg.is_empty() {
                        match client.get_json("/api/config/ctx").await {
                            Ok(v) => {
                                let cmode =
                                    v.get("ctx_mode").and_then(|x| x.as_str()).unwrap_or("auto");
                                let ovr = v
                                    .get("max_ctx_override")
                                    .and_then(|x| x.as_u64())
                                    .map(|n| format_ctx_short(n as usize))
                                    .unwrap_or_else(|| "auto".into());
                                let rec = v
                                    .get("recommended_max_ctx")
                                    .and_then(|x| x.as_u64())
                                    .map(|n| format_ctx_short(n as usize))
                                    .unwrap_or_else(|| "—".into());
                                println!(
                                    "  {} {} · override {} · recommended {} · active {}",
                                    theme::paint(&format!("{BOLD}{CYAN}"), "Context:"),
                                    theme::paint(WHITE, cmode),
                                    theme::paint(YELLOW, &ovr),
                                    theme::paint(GREEN, &rec),
                                    theme::paint(CYAN, &format_ctx_short(known_max_ctx))
                                );
                            }
                            Err(e) => println!("{}", theme::err_msg(&e)),
                        }
                    } else {
                        match parse_ctx_value(arg) {
                            Ok(parsed) => {
                                match client
                                    .post_json(
                                        "/api/config/ctx",
                                        &serde_json::json!({"max_ctx": parsed}),
                                    )
                                    .await
                                {
                                    Ok(resp_v) => {
                                        if let Some(n) = parsed {
                                            known_max_ctx = n;
                                        } else if let Some(rec) = resp_v
                                            .get("recommended_max_ctx")
                                            .and_then(|x| x.as_u64())
                                            .map(|n| n as usize)
                                            .filter(|&n| n >= 1024)
                                        {
                                            known_max_ctx = rec;
                                        }
                                        cfg.ctx = Some(arg.to_string());
                                        let ctx_c = arg.to_string();
                                        update_global_config(|g| g.ctx = Some(ctx_c));
                                        println!(
                                            "{}",
                                            theme::ok_msg(&format!("Context limit -> {arg}"))
                                        );
                                    }
                                    Err(e) => println!("{}", theme::err_msg(&e)),
                                }
                            }
                            Err(e) => println!("{}", theme::err_msg(&e)),
                        }
                    }
                }
                "/pull" => {
                    if !client.is_local_nulkast() {
                        println!(
                            "{}",
                            theme::warn_msg(
                                "`/pull` only downloads models onto a local NulKast-LLM server (:8205)."
                            )
                        );
                    } else if arg.is_empty() {
                        println!(
                            "{}",
                            theme::warn_msg("Usage: /pull <ollama:name|hf:org/repo:file.gguf>")
                        );
                    } else {
                        match client
                            .post_json("/api/pull", &serde_json::json!({"name": arg}))
                            .await
                        {
                            Ok(v) => println!("{}", theme::ok_msg(&format!("Pull queued: {v}"))),
                            Err(e) => println!("{}", theme::err_msg(&e)),
                        }
                    }
                }
                "/rm" => {
                    if !client.is_local_nulkast() {
                        println!(
                            "{}",
                            theme::warn_msg(
                                "`/rm` only removes models from a local NulKast-LLM server (:8205)."
                            )
                        );
                    } else if arg.is_empty() {
                        println!("{}", theme::warn_msg("Usage: /rm <#|model>"));
                    } else {
                        let list = client.list_models().await.unwrap_or_default();
                        let target = resolve_model_arg(arg, &list);
                        match client
                            .delete_json("/api/delete", &serde_json::json!({"name": target}))
                            .await
                        {
                            Ok(_) => println!("{}", theme::ok_msg(&format!("Removed {target}"))),
                            Err(e) => println!("{}", theme::err_msg(&e)),
                        }
                    }
                }
                "/doctor" => {
                    if let Err(e) = super::commands::cmd_doctor(&args.url).await {
                        println!("{}", theme::err_msg(&e));
                    }
                }
                "/recommend" => {
                    if let Err(e) = super::commands::cmd_recommend(&args.url).await {
                        println!("{}", theme::err_msg(&e));
                    }
                }
                "/diff" => match ckpt.diff() {
                    Ok(d) if d.trim().is_empty() => {
                        println!("{}", theme::ok_msg("No uncommitted changes."))
                    }
                    Ok(d) => print!("{}", theme::colorize_diff(&d)),
                    Err(e) => println!("{}", theme::err_msg(&e)),
                },
                "/undo" => match ckpt.undo() {
                    Ok(msg) => println!("{}", theme::ok_msg(&msg)),
                    Err(e) => println!("{}", theme::err_msg(&e)),
                },
                "/redo" => match ckpt.redo() {
                    Ok((msg, restored_msgs)) => {
                        if !restored_msgs.is_empty() {
                            messages.extend(restored_msgs);
                            last_prompt_tokens = None;
                            if known_max_ctx > 0 {
                                let est = session::estimate_messages_tokens_with_tools(
                                    &messages,
                                    tool_schema_tokens,
                                );
                                dock.set_ctx_pct((est as f32 / known_max_ctx as f32) * 100.0);
                            }
                        }
                        println!("{}", theme::ok_msg(&msg));
                    }
                    Err(e) => println!("{}", theme::err_msg(&e)),
                },
                "/rewind" => {
                    let turns_to_rewind: usize = if arg.is_empty() {
                        1
                    } else {
                        arg.parse::<usize>().unwrap_or(1).max(1)
                    };
                    let mut rewound_turns = 0usize;
                    let mut file_notes = Vec::new();
                    for _ in 0..turns_to_rewind {
                        // Find start of last user message (preserving messages[0] system prompt)
                        let Some(u_idx) = messages
                            .iter()
                            .enumerate()
                            .skip(1)
                            .rev()
                            .find(|(_, m)| m.get("role").and_then(|v| v.as_str()) == Some("user"))
                            .map(|(i, _)| i)
                        else {
                            break;
                        };
                        let popped: Vec<serde_json::Value> = messages.drain(u_idx..).collect();
                        rewound_turns += 1;
                        // Also revert file checkpoint if that turn mutated files
                        if let Ok((fmsg, Some(boundary))) = ckpt.undo_with_msg_boundary() {
                            if boundary >= u_idx {
                                ckpt.attach_rewound_messages(popped);
                                file_notes.push(fmsg);
                            } else {
                                // Checkpoint belonged to an older turn; redo it immediately so we don't over-revert files!
                                let _ = ckpt.redo();
                            }
                        }
                    }
                    if rewound_turns == 0 {
                        println!("{}", theme::warn_msg("Nothing to rewind."));
                    } else {
                        last_prompt_tokens = None;
                        if known_max_ctx > 0 {
                            let est = session::estimate_messages_tokens_with_tools(
                                &messages,
                                tool_schema_tokens,
                            );
                            dock.set_ctx_pct((est as f32 / known_max_ctx as f32) * 100.0);
                            dock.refresh_force();
                        }
                        let extra = if file_notes.is_empty() {
                            String::new()
                        } else {
                            format!(" · {}", file_notes.join("; "))
                        };
                        println!(
                            "{}",
                            theme::ok_msg(&format!("Rewound {rewound_turns} turn(s){extra}"))
                        );
                    }
                }
                "/context" => {
                    print_context_dashboard(
                        &messages,
                        tool_schema_tokens,
                        last_prompt_tokens,
                        known_max_ctx,
                        auto_compact_pct,
                        &project_rules,
                        &pending_shell_context,
                        &pending_images,
                    );
                }
                "/map" => {
                    let sub = (!arg.is_empty()).then_some(arg);
                    match workspace::build_repo_map(&workspace, sub, 8000) {
                        Ok(m) => println!("{m}"),
                        Err(e) => println!("{}", theme::err_msg(&e)),
                    }
                }
                "/rules" => {
                    if arg.eq_ignore_ascii_case("reload") && custom_system.is_none() {
                        project_rules = workspace::load_project_rules(&workspace);
                        let updated_sys =
                            workspace::compose_system_prompt(DEFAULT_SYSTEM_PROMPT, &project_rules);
                        if let Some(first) = messages.first_mut()
                            && first.get("role").and_then(|v| v.as_str()) == Some("system")
                        {
                            first["content"] = serde_json::Value::String(updated_sys);
                        }
                        println!(
                            "{}",
                            theme::ok_msg(&format!(
                                "Reloaded project rules: {}",
                                if project_rules.files.is_empty() {
                                    "none found".to_string()
                                } else {
                                    format!(
                                        "{} (~{} tok)",
                                        project_rules.files.join(", "),
                                        project_rules.est_tokens
                                    )
                                }
                            ))
                        );
                    } else if custom_system.is_some() {
                        println!("  Custom `--system` override active (workspace rules bypassed).");
                    } else if project_rules.files.is_empty() {
                        println!(
                            "  No workspace rules found (checked `AGENTS.md`, `CLAUDE.md`, `.nk/instructions.md`). Run `/init` to create `AGENTS.md`."
                        );
                    } else {
                        println!(
                            "{}",
                            theme::paint(&format!("{BOLD}{CYAN}"), "Active Project Rules")
                        );
                        for f in &project_rules.files {
                            println!("  • {}", theme::paint(GREEN, f));
                        }
                        println!(
                            "  Pinned budget: ~{} tok  {}",
                            project_rules.est_tokens,
                            theme::paint(GRAY, "(`/rules reload` to refresh)")
                        );
                    }
                }
                "/init" => {
                    let agents_md = workspace.join("AGENTS.md");
                    if agents_md.exists() && !arg.eq_ignore_ascii_case("force") {
                        println!(
                            "{}",
                            theme::warn_msg(
                                "`AGENTS.md` already exists in this workspace. Run `/init force` to regenerate it."
                            )
                        );
                    } else {
                        let scaffold = workspace::generate_agents_md_scaffold(&workspace);
                        match std::fs::write(&agents_md, &scaffold) {
                            Ok(()) => {
                                if custom_system.is_none() {
                                    project_rules = workspace::load_project_rules(&workspace);
                                    let updated_sys = workspace::compose_system_prompt(
                                        DEFAULT_SYSTEM_PROMPT,
                                        &project_rules,
                                    );
                                    if let Some(first) = messages.first_mut()
                                        && first.get("role").and_then(|v| v.as_str())
                                            == Some("system")
                                    {
                                        first["content"] = serde_json::Value::String(updated_sys);
                                    }
                                }
                                println!(
                                    "{}",
                                    theme::ok_msg(&format!(
                                        "Generated `{}` ({} bytes) and pinned into active project rules.",
                                        agents_md.display(),
                                        scaffold.len()
                                    ))
                                );
                            }
                            Err(e) => println!(
                                "{}",
                                theme::err_msg(&format!("Failed to write AGENTS.md: {e}"))
                            ),
                        }
                    }
                }
                "/export" | "/share" => {
                    let dest_arg = (!arg.is_empty()).then_some(arg);
                    match workspace::export_session(
                        &workspace,
                        dest_arg,
                        &session_id,
                        &model,
                        &active_provider,
                        &messages,
                    ) {
                        Ok(out_path) => println!(
                            "{}",
                            theme::ok_msg(&format!(
                                "Exported session transcript -> {}",
                                out_path.display()
                            ))
                        ),
                        Err(e) => println!("{}", theme::err_msg(&e)),
                    }
                }
                "/shake" => {
                    let n = session::shake_messages(&mut messages, 4);
                    last_prompt_tokens = None;
                    if known_max_ctx > 0 {
                        let est = session::estimate_messages_tokens_with_tools(
                            &messages,
                            tool_schema_tokens,
                        );
                        dock.set_ctx_pct((est as f32 / known_max_ctx as f32) * 100.0);
                        dock.refresh_force();
                    }
                    println!(
                        "{}",
                        theme::ok_msg(&format!("Shook {n} bulky tool output(s)."))
                    );
                }
                "/compact" => {
                    let n = session::compact_messages(&mut messages, 4);
                    last_prompt_tokens = None;
                    if known_max_ctx > 0 {
                        let est = session::estimate_messages_tokens_with_tools(
                            &messages,
                            tool_schema_tokens,
                        );
                        dock.set_ctx_pct((est as f32 / known_max_ctx as f32) * 100.0);
                        dock.refresh_force();
                    }
                    println!(
                        "{}",
                        theme::ok_msg(&format!("Compacted {n} earlier message(s)."))
                    );
                }
                "/sessions" => {
                    if let Some(ref st) = store
                        && let Ok(list) = st.list_sessions(12)
                    {
                        for s in list {
                            println!(
                                "  {} · {} ({} msgs) · {}",
                                theme::paint(CYAN, &s.id),
                                s.model,
                                s.msg_count,
                                s.cwd
                            );
                        }
                    }
                }
                "/continue" | "/resume" | "/switch" => {
                    if let Some(ref st) = store {
                        let target = if arg.is_empty() {
                            st.latest_session_id(Some(&workspace), Some(&session_id))
                        } else {
                            Some(arg.to_string())
                        };
                        if let Some(tid) = target
                            && let Ok(loaded) = st.load_messages(&tid)
                            && !loaded.is_empty()
                        {
                            messages = loaded;
                            session_id = tid.clone();
                            last_prompt_tokens = None;
                            if known_max_ctx > 0 {
                                let est = session::estimate_messages_tokens_with_tools(
                                    &messages,
                                    tool_schema_tokens,
                                );
                                dock.set_ctx_pct((est as f32 / known_max_ctx as f32) * 100.0);
                                dock.refresh_force();
                            }
                            print_resume_summary(&tid, &messages, tool_schema_tokens);
                        } else {
                            println!(
                                "{}",
                                theme::warn_msg("No previous session found to resume.")
                            );
                        }
                    }
                }
                "/history" => {
                    if arg.is_empty() {
                        println!("{}", theme::warn_msg("Usage: /history <fts5 query>"));
                    } else if let Some(ref st) = store {
                        match st.search_history(&session_id, arg, 8) {
                            Ok(hits) if hits.is_empty() => {
                                println!("{}", theme::warn_msg("No matches."))
                            }
                            Ok(hits) => {
                                for h in hits {
                                    println!(
                                        "  #{} [{}] {}",
                                        h.id,
                                        h.role,
                                        h.snippet.replace('\n', " ")
                                    );
                                }
                            }
                            Err(e) => println!("{}", theme::err_msg(&e)),
                        }
                    }
                }
                "/turn" => {
                    if let Ok(id) = arg.parse::<i64>()
                        && let Some(ref st) = store
                        && let Ok(Some((role, content))) = st.read_turn(id)
                    {
                        println!("[#{id} {role}]\n{content}");
                    } else {
                        println!("{}", theme::warn_msg("Usage: /turn <id>"));
                    }
                }
                "/btw" => {
                    if arg.is_empty() {
                        println!("{}", theme::warn_msg("Usage: /btw <side question>"));
                    } else {
                        let mut side = vec![
                            serde_json::json!({"role": "system", "content": "Answer concisely in 2-5 lines."}),
                            serde_json::json!({"role": "user", "content": arg}),
                        ];
                        let cancel = Arc::new(AtomicBool::new(false));
                        let mut col = StreamColorizer::new();
                        let v_now = verbose.load(Ordering::Relaxed);
                        let mut printed_btw = false;
                        match client
                            .stream_chat(
                                &model,
                                &side,
                                None,
                                Some(0.5),
                                512,
                                Some("low"),
                                &cancel,
                                |_| {},
                                || {},
                                |t| {
                                    let r = col.push(t, v_now);
                                    if !r.is_empty() {
                                        printed_btw = true;
                                        print!("{r}");
                                        let _ = io::stdout().flush();
                                    }
                                },
                            )
                            .await
                        {
                            Ok(res) => {
                                let tail = col.flush(v_now);
                                if !tail.is_empty() {
                                    print!("{tail}");
                                    let _ = io::stdout().flush();
                                }
                                if !printed_btw {
                                    let clean = session::strip_think_blocks(&res.content);
                                    if !clean.is_empty() {
                                        print!("{clean}");
                                    }
                                }
                                println!();
                            }
                            Err(e) => println!("{}", theme::err_msg(&e)),
                        }
                        side.clear();
                    }
                }
                "/parallel" => {
                    if arg.is_empty() {
                        println!(
                            "{}",
                            theme::warn_msg("Usage: /parallel task1 ; task2 ; task3")
                        );
                    } else {
                        let tasks: Vec<String> = arg
                            .split(';')
                            .map(|s| s.trim().to_string())
                            .filter(|s| !s.is_empty())
                            .collect();
                        println!(
                            "{}",
                            theme::ok_msg(&format!(
                                "Dispatching {} parallel subagent(s)...",
                                tasks.len()
                            ))
                        );
                        let mut handles = Vec::new();
                        for (i, task) in tasks.into_iter().enumerate() {
                            let c = client.clone();
                            let m = model.clone();
                            handles.push(tokio::spawn(async move {
                                let msgs = vec![
                                    serde_json::json!({"role": "system", "content": "Concise subagent worker. Return only the key result."}),
                                    serde_json::json!({"role": "user", "content": task.clone()}),
                                ];
                                let cancel = Arc::new(AtomicBool::new(false));
                                let res = c.stream_chat(&m, &msgs, None, Some(0.4), 512, Some("low"), &cancel, |_| {}, || {}, |_| {}).await;
                                (i + 1, task, res.map(|r| r.content))
                            }));
                        }
                        let show_think = verbose.load(Ordering::Relaxed);
                        for h in handles {
                            if let Ok((idx, task, res)) = h.await {
                                match res {
                                    Ok(txt) => {
                                        let display = if show_think {
                                            txt.trim().to_string()
                                        } else {
                                            session::strip_think_blocks(&txt)
                                        };
                                        println!(
                                            "\n{} {}\n{}",
                                            theme::paint(CYAN, &format!("[subagent #{idx}]")),
                                            task,
                                            display
                                        );
                                    }
                                    Err(e) => println!(
                                        "{}",
                                        theme::err_msg(&format!("[subagent #{idx}] {e}"))
                                    ),
                                }
                            }
                        }
                    }
                }
                "/mcp" => {
                    if arg == "reload" {
                        mcp = McpManager::load_for_workspace(&workspace);
                        let (defs, toks) = build_tools(&mode, &mcp);
                        tool_defs = defs;
                        tool_schema_tokens = toks;
                    }
                    println!(
                        "MCP servers: {:?} ({} tools)",
                        mcp.server_names(),
                        mcp.tool_schemas().len()
                    );
                }
                "/image" => {
                    if arg.is_empty() {
                        println!("{}", theme::warn_msg("Usage: /image <path/to/img.png>"));
                    } else {
                        match std::fs::read(arg) {
                            Ok(bytes) => {
                                let mime = if arg.ends_with(".jpg") || arg.ends_with(".jpeg") {
                                    "image/jpeg"
                                } else if arg.ends_with(".bmp") {
                                    "image/bmp"
                                } else {
                                    "image/png"
                                };
                                let uri = format!("data:{mime};base64,{}", base64_encode(&bytes));
                                pending_images.push(uri);
                                println!(
                                    "{}",
                                    theme::ok_msg(&format!(
                                        "Attached image {arg} ({} bytes) for next prompt.",
                                        bytes.len()
                                    ))
                                );
                            }
                            Err(e) => println!("{}", theme::err_msg(&e.to_string())),
                        }
                    }
                }
                "/temp" | "/temperature" => {
                    if arg.is_empty() {
                        let suppressed = if !provider_cfg.should_send_temperature() {
                            " (omitted by provider `send_temperature: false`)"
                        } else {
                            ""
                        };
                        println!(
                            "  {} {:.2}{suppressed}  {}",
                            theme::paint(&format!("{BOLD}{CYAN}"), "Temperature:"),
                            temperature,
                            theme::paint(
                                GRAY,
                                "(0.0=greedy · 0.2=coding · 0.6=thinking · `/temp default`)"
                            )
                        );
                    } else {
                        match config::parse_temperature(arg) {
                            Ok(Some(v)) => {
                                temperature = v;
                                let is_loc = client.is_local_nulkast();
                                let ap_c = active_provider.clone();
                                if is_loc {
                                    cfg.temperature = Some(v);
                                } else {
                                    provider_cfg.temperature = Some(v);
                                    if let Some(entry) = cfg.providers.get_mut(&active_provider) {
                                        entry.temperature = Some(v);
                                    }
                                }
                                update_global_config(|g| {
                                    if is_loc {
                                        g.temperature = Some(v);
                                    } else if let Some(entry) = g.providers.get_mut(&ap_c) {
                                        entry.temperature = Some(v);
                                    }
                                });
                                println!("{}", theme::ok_msg(&format!("Temperature -> {v:.2}")));
                            }
                            Ok(None) => {
                                temperature = config::DEFAULT_TEMPERATURE;
                                let is_loc = client.is_local_nulkast();
                                let ap_c = active_provider.clone();
                                if is_loc {
                                    cfg.temperature = None;
                                } else {
                                    provider_cfg.temperature = None;
                                    if let Some(entry) = cfg.providers.get_mut(&active_provider) {
                                        entry.temperature = None;
                                    }
                                }
                                update_global_config(|g| {
                                    if is_loc {
                                        g.temperature = None;
                                    } else if let Some(entry) = g.providers.get_mut(&ap_c) {
                                        entry.temperature = None;
                                    }
                                });
                                println!(
                                    "{}",
                                    theme::ok_msg(&format!(
                                        "Temperature reset to default ({:.2})",
                                        config::DEFAULT_TEMPERATURE
                                    ))
                                );
                            }
                            Err(e) => println!("{}", theme::err_msg(&e)),
                        }
                    }
                }
                "/tokens" | "/max-tokens" => {
                    if arg.is_empty() {
                        let desc = match max_tokens_override {
                            Some(n) => format!("{n} (explicit override)"),
                            None => format!(
                                "auto ({} for effort `{effort}`)",
                                config::effort_max_tokens(&effort)
                            ),
                        };
                        println!(
                            "  {} {}  {}",
                            theme::paint(&format!("{BOLD}{CYAN}"), "Max Tokens:"),
                            theme::paint(YELLOW, &desc),
                            theme::paint(GRAY, "(`/tokens <64..262144>` or `/tokens auto`)")
                        );
                    } else if matches!(
                        arg.to_ascii_lowercase().as_str(),
                        "auto" | "default" | "off" | "none"
                    ) {
                        max_tokens_override = None;
                        cfg.max_tokens = None;
                        update_global_config(|g| g.max_tokens = None);
                        println!(
                            "{}",
                            theme::ok_msg(&format!(
                                "Max tokens -> auto ({} for effort `{effort}`)",
                                config::effort_max_tokens(&effort)
                            ))
                        );
                    } else if let Ok(n) = arg.parse::<usize>()
                        && (64..=262_144).contains(&n)
                    {
                        max_tokens_override = Some(n);
                        cfg.max_tokens = Some(n);
                        update_global_config(|g| g.max_tokens = Some(n));
                        println!("{}", theme::ok_msg(&format!("Max tokens -> {n}")));
                    } else {
                        println!(
                            "{}",
                            theme::err_msg(&format!(
                                "Invalid max_tokens `{arg}` (expected 64..=262144 or `auto`)."
                            ))
                        );
                    }
                }
                "/config" | "/settings" => {
                    super::commands::print_effective_config(&workspace);
                    println!(
                        "  {} model={} · provider={} · mode={} · effort={} · temp={:.2} · max_tokens={} · ctx={} · compact={}%",
                        theme::paint(GRAY, "Live session:"),
                        model,
                        active_provider,
                        mode,
                        effort,
                        temperature,
                        max_tokens_override
                            .map(|n| n.to_string())
                            .unwrap_or_else(|| format!(
                                "auto({})",
                                config::effort_max_tokens(&effort)
                            )),
                        format_ctx_short(known_max_ctx),
                        auto_compact_pct,
                    );
                }
                "/diag" => {
                    if client.is_local_nulkast() {
                        if let Err(e) = super::commands::cmd_diag(client.base_url()).await {
                            println!("{}", theme::err_msg(&e));
                        }
                    } else {
                        println!(
                            "{}",
                            theme::paint(&format!("{BOLD}{CYAN}"), "Remote Gateway Provider")
                        );
                        println!("  Provider : {}", theme::paint(GREEN, &active_provider));
                        println!(
                            "  URL      : {}",
                            config::redact_url_secrets(client.base_url())
                        );
                        println!("  Model    : {}", theme::paint(YELLOW, &model));
                        println!("  Context  : {}", format_ctx_short(known_max_ctx));
                        println!("  Auth     : {}", provider_cfg.auth_summary());
                    }
                }
                "/bench" => {
                    if !client.is_local_nulkast() {
                        println!(
                            "{}",
                            theme::warn_msg(
                                "`/bench` runs against a local NulKast-LLM server (:8205)."
                            )
                        );
                    } else {
                        let target = if arg.is_empty() { model.as_str() } else { arg };
                        match client
                            .post_json("/api/bench", &serde_json::json!({"model": target}))
                            .await
                        {
                            Ok(v) => {
                                println!("{}", serde_json::to_string_pretty(&v).unwrap_or_default())
                            }
                            Err(e) => println!("{}", theme::err_msg(&e)),
                        }
                    }
                }
                _ => println!(
                    "{}",
                    theme::warn_msg(&format!("Unknown command `{cmd}`. Type /help."))
                ),
            }
            if pending_plan_prompt.is_none() {
                continue;
            }
        }

        let effective_user_prompt = pending_plan_prompt.as_deref().unwrap_or(trimmed);
        if let Err(e) = run_agent_turn(
            &client,
            &model,
            &mode,
            &tool_defs,
            tool_schema_tokens,
            &mut auto_yes,
            &verbose,
            &workspace,
            &store,
            &mut session_id,
            &mut messages,
            &mut ckpt,
            &mut mcp,
            &mut dock,
            &typeahead,
            &active_cmd,
            &effort,
            temperature,
            max_tokens_override,
            auto_compact_pct,
            max_steps,
            effective_user_prompt,
            &mut pending_images,
            &mut pending_shell_context,
            &mut known_max_ctx,
            &mut last_prompt_tokens,
        )
        .await
        {
            println!("{}", theme::err_msg(&e));
        }
        // Strip cross-turn `<think>...</think>` reasoning traces from completed user turns so `xhigh`
        // reasoning doesn't bloat Turn 2+ or trigger repeated full re-prefills!
        session::strip_completed_turn_thinking(&mut messages);
        dock.set_idle();
    }
    dock.stop();
    Ok(())
}

/// Return true if `rendered` contains at least one visible non-whitespace character
/// (ignoring ANSI CSI escape sequences like `\x1b[97m` or `\x1b[0m`).
fn has_visible_non_ws(rendered: &str) -> bool {
    let mut in_esc = false;
    for ch in rendered.chars() {
        if in_esc {
            if ('@'..='~').contains(&ch) {
                in_esc = false;
            }
            continue;
        }
        if ch == '\x1b' {
            in_esc = true;
            continue;
        }
        if !ch.is_whitespace() {
            return true;
        }
    }
    false
}

#[allow(clippy::too_many_arguments)]
async fn run_agent_turn(
    client: &NkClient,
    model: &str,
    mode: &str,
    tool_defs: &[serde_json::Value],
    tool_schema_tokens: usize,
    auto_yes: &mut bool,
    verbose: &Arc<AtomicBool>,
    workspace: &std::path::Path,
    store: &Option<SessionStore>,
    session_id: &mut String,
    messages: &mut Vec<serde_json::Value>,
    ckpt: &mut TurnCheckpointer,
    mcp: &mut McpManager,
    dock: &mut DockTerminal,
    typeahead: &TypeaheadQueue,
    active_cmd: &ActiveCommandHandle,
    effort: &str,
    temperature: f32,
    max_tokens_override: Option<usize>,
    auto_compact_pct: u8,
    max_steps: usize,
    user_text: &str,
    pending_images: &mut Vec<String>,
    pending_shell_context: &mut Vec<String>,
    known_max_ctx: &mut usize,
    last_prompt_tokens: &mut Option<usize>,
) -> Result<(), String> {
    ckpt.begin_turn_with_messages(messages.len());

    // Lazily create a SQLite session on the first real user turn so opening/exiting `nk`
    // without chatting never pollutes `sessions.db` or breaks `nk -c` / `/continue`!
    if session_id.is_empty()
        && let Some(st) = store
        && let Ok(new_id) = st.create_session(model, workspace)
    {
        *session_id = new_id;
        if let Some(sys_msg) = messages.first() {
            let _ = st.append_message(session_id, sys_msg);
        }
    }

    // Expand inline `@file[:start-end]` mentions + attach any `!cmd` shell context + plan-mode prefix.
    let (mut final_user_text, attached_files) = workspace::expand_at_mentions(workspace, user_text);
    for att in &attached_files {
        println!(
            "  {} {}",
            theme::paint(CYAN, "📎"),
            theme::paint(GRAY, &format!("attached {att}"))
        );
    }
    if !pending_shell_context.is_empty() {
        let joined_sh = std::mem::take(pending_shell_context).join("\n\n");
        final_user_text = format!("{joined_sh}\n\n{final_user_text}");
    }
    if mode == "plan" {
        final_user_text = format!(
            "[PLAN MODE — inspect relevant files using read-only tools first, then produce a concrete step-by-step implementation plan with exact file paths & symbols. Do not modify files.]\n\n{final_user_text}"
        );
    }

    let user_msg = if pending_images.is_empty() {
        serde_json::json!({"role": "user", "content": final_user_text})
    } else {
        let mut parts = vec![serde_json::json!({"type": "text", "text": final_user_text})];
        for uri in pending_images.drain(..) {
            parts.push(serde_json::json!({"type": "image_url", "image_url": {"url": uri}}));
        }
        serde_json::json!({"role": "user", "content": parts})
    };
    messages.push(user_msg.clone());
    if let Some(st) = store
        && !session_id.is_empty()
    {
        let _ = st.append_message(session_id, &user_msg);
    }

    let active_detail = Arc::new(Mutex::new(String::new()));
    let mut empty_retry_used = false;
    let mut step_effort_override: Option<&'static str> = None;
    let mut finished_normally = false;
    let mut total_tool_calls: usize = 0;
    let mut last_tool_sig = String::new();
    let mut same_tool_streak: usize = 0;
    let step_cap = if max_steps == 0 {
        usize::MAX
    } else {
        max_steps
    };

    'steps: for _step in 0..step_cap {
        if let Some(note) = session::auto_enforce_budget_pct(
            messages,
            *known_max_ctx,
            *last_prompt_tokens,
            tool_schema_tokens,
            auto_compact_pct,
        ) {
            println!("{}", theme::warn_msg(&note));
            *last_prompt_tokens = None;
        }
        let cancel = Arc::new(AtomicBool::new(false));
        if let Ok(mut d) = active_detail.lock() {
            d.clear();
        }
        let hotkey_guard = dock.spawn_stream_hotkey_guard(
            Arc::clone(&cancel),
            Arc::clone(verbose),
            typeahead.clone(),
            active_cmd.clone(),
            Arc::clone(&active_detail),
        );
        let mut colorizer = StreamColorizer::new();
        let printed_any = std::cell::Cell::new(false);
        let printed_non_ws = std::cell::Cell::new(false);
        let ended_with_newline = std::cell::Cell::new(true);
        let status_on_line = std::cell::Cell::new(false);
        let streaming_started = std::cell::Cell::new(false);
        let loading_started: std::cell::Cell<Option<std::time::Instant>> =
            std::cell::Cell::new(None);
        let last_think_status =
            std::cell::Cell::new(std::time::Instant::now() - std::time::Duration::from_secs(1));
        let v_flag = Arc::clone(verbose);
        let is_tty = dock.is_tty();
        let dock_active = dock.is_dock_active();
        let ta_ref = typeahead.clone();
        let model_label = short_model(model);

        // Immediately show live status the instant the user hits Enter (before first SSE chunk arrives).
        dock.set_status(&format!("Sending to {model_label}..."));
        dock.render_status_line(v_flag.load(Ordering::Relaxed), &ta_ref, true);
        if is_tty && !dock_active {
            status_on_line.set(true);
        }

        let active_effort = step_effort_override.take().unwrap_or(effort);
        let est_prompt = session::estimate_messages_tokens_with_tools(messages, tool_schema_tokens);
        let max_toks = if let Some(explicit) = max_tokens_override {
            let room = (*known_max_ctx).saturating_sub(est_prompt).max(64);
            explicit.clamp(64, room)
        } else {
            let eff_max = config::effort_max_tokens(active_effort);
            (*known_max_ctx)
                .saturating_sub(est_prompt)
                .clamp(512, eff_max)
        };
        let dock_cell = std::cell::RefCell::new(&mut *dock);
        // Coalesced ~20ms (50 FPS) stdout buffer: eliminates per-chunk PTY syscall jitter during
        // 150-600 tok/s streams while flushing immediately on first visible token, newline, >=1 KiB,
        // or 20ms elapsed.
        let pending_out = std::cell::RefCell::new(String::with_capacity(2048));
        let last_flush = std::cell::Cell::new(std::time::Instant::now());
        let flush_pending = |force: bool| {
            let mut buf = pending_out.borrow_mut();
            if buf.is_empty() {
                return;
            }
            if force
                || !printed_any.get()
                || buf.len() >= 1024
                || buf.contains('\n')
                || last_flush.get().elapsed() >= std::time::Duration::from_millis(20)
            {
                // Single atomic stdout lock+write+flush: eliminates LineWriter per-'\n' syscall
                // storm AND prevents tick_thread from interleaving `\x1b7..\x1b8` mid-chunk!
                let mut out = io::stdout().lock();
                if !printed_any.get() {
                    let _ = write!(
                        out,
                        "{} {}",
                        theme::paint(&format!("{BOLD}{GREEN}"), "nk ›"),
                        WHITE
                    );
                    printed_any.set(true);
                }
                let _ = out.write_all(buf.as_bytes());
                let _ = out.flush();
                ended_with_newline.set(buf.ends_with('\n'));
                buf.clear();
                last_flush.set(std::time::Instant::now());
            }
        };
        let res = client
            .stream_chat(
                model,
                messages,
                if tool_defs.is_empty() {
                    None
                } else {
                    Some(tool_defs)
                },
                Some(temperature),
                max_toks,
                Some(active_effort),
                &cancel,
                |st| {
                    flush_pending(true);
                    // Never clobber an unfinished line of assistant text when a non-dock status phase begins!
                    if !dock_active
                        && printed_any.get()
                        && !ended_with_newline.get()
                        && !status_on_line.get()
                    {
                        println!();
                        ended_with_newline.set(true);
                    }
                    if st.starts_with("Loading") {
                        if loading_started.get().is_none() {
                            loading_started.set(Some(std::time::Instant::now()));
                            if !is_tty {
                                println!("Loading {model_label} into GPU...");
                            }
                        }
                    } else if let Some(t0) = loading_started.take() {
                        if status_on_line.get() {
                            DockTerminal::clear_status_line_if_tty(is_tty);
                            status_on_line.set(false);
                        }
                        println!(
                            "{}",
                            theme::ok_msg(&format!(
                                "Loaded {model_label} into GPU ({:.1}s)",
                                t0.elapsed().as_secs_f64()
                            ))
                        );
                    }
                    let is_phase_change = st.starts_with("Loading")
                        || st.starts_with("Queued")
                        || st.starts_with("Sending")
                        || st.starts_with("Reading prompt")
                        || st.starts_with("Thinking / generating")
                        || st.ends_with("(1 tok)");
                    let mut d = dock_cell.borrow_mut();
                    d.set_status(st);
                    d.render_status_line(v_flag.load(Ordering::Relaxed), &ta_ref, is_phase_change);
                    if is_tty && !dock_active {
                        status_on_line.set(true);
                    }
                },
                || {
                    flush_pending(true);
                    // Only tick inline non-dock status here; when `dock_active`, `DockTerminal`'s
                    // dedicated 180ms `tick_thread` owns spinner/timer updates with ZERO lock contention!
                    if status_on_line.get() && !dock_active {
                        dock_cell.borrow_mut().render_status_line(
                            v_flag.load(Ordering::Relaxed),
                            &ta_ref,
                            false,
                        );
                    }
                },
                |chunk| {
                    if let Some(t0) = loading_started.take() {
                        if status_on_line.get() {
                            DockTerminal::clear_status_line_if_tty(is_tty);
                            status_on_line.set(false);
                        }
                        println!(
                            "{}",
                            theme::ok_msg(&format!(
                                "Loaded {model_label} into GPU ({:.1}s)",
                                t0.elapsed().as_secs_f64()
                            ))
                        );
                    }
                    let v_now = v_flag.load(Ordering::Relaxed);
                    let rendered = colorizer.push(chunk, v_now);
                    let chunk_has_non_ws = !rendered.is_empty() && has_visible_non_ws(&rendered);
                    // Suppress leading whitespace-only chunks (like `\n\n` emitted right after `</think>`)
                    // until the first real non-whitespace visible character arrives — prevents ghost `nk › `
                    // lines AND ensures empty-response auto-recovery fires reliably!
                    if !rendered.is_empty() && (printed_non_ws.get() || chunk_has_non_ws) {
                        if chunk_has_non_ws {
                            printed_non_ws.set(true);
                        }
                        if status_on_line.get() {
                            DockTerminal::clear_status_line_if_tty(is_tty);
                            status_on_line.set(false);
                        }
                        if dock_active && !streaming_started.get() {
                            streaming_started.set(true);
                            let mut d = dock_cell.borrow_mut();
                            d.set_status("Generating response...");
                            d.render_status_line(v_now, &ta_ref, true);
                        }
                        pending_out.borrow_mut().push_str(&rendered);
                        flush_pending(false);
                    } else if !v_now
                        && colorizer.is_in_think()
                        && is_tty
                        && last_think_status.get().elapsed()
                            >= std::time::Duration::from_millis(250)
                    {
                        flush_pending(true);
                        last_think_status.set(std::time::Instant::now());
                        if !dock_active
                            && printed_any.get()
                            && !ended_with_newline.get()
                            && !status_on_line.get()
                        {
                            println!();
                            ended_with_newline.set(true);
                        }
                        let mut d = dock_cell.borrow_mut();
                        d.set_status(&format!(
                            "thinking (~{} tok)...",
                            colorizer.think_est_tokens()
                        ));
                        d.render_status_line(false, &ta_ref, false);
                        if !dock_active {
                            status_on_line.set(true);
                        }
                    }
                },
            )
            .await;

        flush_pending(true);
        if let Some((stop_flag, handle)) = hotkey_guard {
            stop_flag.store(true, Ordering::Relaxed);
            let _ = handle.join();
        }
        // CRITICAL: Only erase the current line if a non-dock status bar is actually sitting on it!
        // Never run `\r\x1b[2K` on top of streamed assistant text!
        if status_on_line.get() {
            if !dock.is_dock_active() {
                dock.clear_status_line();
            }
            status_on_line.set(false);
        }

        let tail = colorizer.flush(verbose.load(Ordering::Relaxed));
        if !tail.is_empty() {
            let tail_has_non_ws = has_visible_non_ws(&tail);
            if tail_has_non_ws {
                printed_non_ws.set(true);
            }
            if !printed_any.get() && tail_has_non_ws {
                print!("{} ", theme::paint(&format!("{BOLD}{GREEN}"), "nk ›"));
                printed_any.set(true);
            }
            if printed_any.get() {
                print!("{tail}");
                let _ = io::stdout().flush();
                ended_with_newline.set(tail.ends_with('\n'));
            }
        }
        if printed_any.get() && !ended_with_newline.get() {
            println!();
        }

        let turn = res?;
        if let Some(p) = &turn.perf {
            if p.prompt_tokens > 0 {
                *last_prompt_tokens = Some(p.prompt_tokens + p.generated_tokens);
            }
            if p.max_seq_len >= 512 {
                *known_max_ctx = p.max_seq_len;
            }
            if let Some(used) = *last_prompt_tokens
                && *known_max_ctx > 0
            {
                dock.set_ctx_pct((used as f32 / *known_max_ctx as f32) * 100.0);
            }
            let display_ctx = if p.max_seq_len >= 512 {
                p.max_seq_len
            } else {
                *known_max_ctx
            };
            println!(
                "{}",
                theme::perf_footer(
                    p.generated_tokens,
                    p.decode_tok_s,
                    p.prompt_tokens,
                    display_ctx,
                    p.ttft_ms
                )
            );
        }
        if turn.cancelled {
            typeahead.clear_all();
            println!("{}", theme::warn_msg("Generation cancelled (Esc)."));
            finished_normally = true;
            break;
        }

        if turn.tool_calls.is_empty() {
            let trimmed_raw = turn.content.trim();
            let unclosed_think = (trimmed_raw.starts_with("<think>")
                && !trimmed_raw.contains("</think>"))
                || (trimmed_raw.starts_with("[THINK]") && !trimmed_raw.contains("[/THINK]"));
            let hit_length = turn.finish_reason.as_deref() == Some("length");
            let visible_clean = session::strip_think_blocks(&turn.content);
            let gen_toks = turn.perf.as_ref().map_or(0, |p| p.generated_tokens);
            let fin_label = turn.finish_reason.as_deref().unwrap_or("stop");
            let missing_answer = !printed_non_ws.get()
                || (unclosed_think && hit_length)
                || (!unclosed_think && visible_clean.trim().is_empty());

            // Case 1: Model finished speaking (`finish_reason=stop`) but omitted `</think>`, so
            // compact mode hid its answer. Recover and render the text cleanly immediately!
            if !printed_non_ws.get() && unclosed_think && !hit_length {
                let recovered = trimmed_raw
                    .strip_prefix("<think>")
                    .or_else(|| trimmed_raw.strip_prefix("[THINK]"))
                    .unwrap_or(trimmed_raw)
                    .trim();
                if !recovered.is_empty() {
                    let mut rec_col = StreamColorizer::new();
                    let body = rec_col.push(recovered, false);
                    let tail = rec_col.flush(false);
                    println!(
                        "{} {body}{tail}",
                        theme::paint(&format!("{BOLD}{GREEN}"), "nk ›")
                    );
                    let asst = serde_json::json!({"role": "assistant", "content": recovered});
                    messages.push(asst.clone());
                    if let Some(st) = store
                        && !session_id.is_empty()
                    {
                        let _ = st.append_message(session_id, &asst);
                    }
                    let steers = typeahead.pop_steer_all();
                    if !steers.is_empty() {
                        let joined = steers.join("\n");
                        println!("\n{} {joined}", theme::paint(MAGENTA, "↳ [steering]"));
                        let steer_msg = serde_json::json!({
                            "role": "user",
                            "content": format!("[Live user guidance while working]: {joined}")
                        });
                        messages.push(steer_msg.clone());
                        if let Some(st) = store
                            && !session_id.is_empty()
                        {
                            let _ = st.append_message(session_id, &steer_msg);
                        }
                        continue;
                    }
                    finished_normally = true;
                    break;
                }
            }

            // Case 2: No visible non-whitespace answer was printed (e.g. `<think>` exhausted
            // `max_tokens`/`max_seq`, emitted `<think>...</think>\n\n` then stopped, or immediate EOS).
            // Auto-retry ONCE with `effort=off` (which emits `<think></think>` so the model answers
            // directly) instead of silently dropping back to the prompt!
            if missing_answer && (hit_length || visible_clean.trim().is_empty() || unclosed_think) {
                if !empty_retry_used {
                    empty_retry_used = true;
                    step_effort_override = Some("off");
                    if unclosed_think && hit_length {
                        println!(
                            "{}",
                            theme::warn_msg(&format!(
                                "Reasoning hit token limit ({gen_toks} tok) before answering — retrying directly (effort=off)..."
                            ))
                        );
                    } else {
                        println!(
                            "{}",
                            theme::warn_msg(&format!(
                                "Model stopped without visible output ({gen_toks} tok, finish={fin_label}) — retrying directly (effort=off)..."
                            ))
                        );
                    }
                    continue;
                }
                println!(
                    "{}",
                    theme::warn_msg(&format!(
                        "Model returned no visible output ({gen_toks} tok, finish={fin_label}). Try /effort low, /ctx 32k, or /clear."
                    ))
                );
                finished_normally = true;
                break;
            }

            let mut asst_obj = turn.extra_fields.clone();
            asst_obj.insert(
                "role".to_string(),
                serde_json::Value::String("assistant".to_string()),
            );
            asst_obj.insert(
                "content".to_string(),
                serde_json::Value::String(turn.content.clone()),
            );
            if !turn.reasoning_content.is_empty() && !client.is_local_nulkast() {
                asst_obj.insert(
                    "reasoning_content".to_string(),
                    serde_json::Value::String(turn.reasoning_content.clone()),
                );
            }
            let asst = serde_json::Value::Object(asst_obj);
            messages.push(asst.clone());
            if let Some(st) = store
                && !session_id.is_empty()
            {
                let _ = st.append_message(session_id, &asst);
            }
            let steers = typeahead.pop_steer_all();
            if !steers.is_empty() {
                let joined = steers.join("\n");
                println!("\n{} {joined}", theme::paint(MAGENTA, "↳ [steering]"));
                let steer_msg = serde_json::json!({
                    "role": "user",
                    "content": format!("[Live user guidance while working]: {joined}")
                });
                messages.push(steer_msg.clone());
                if let Some(st) = store
                    && !session_id.is_empty()
                {
                    let _ = st.append_message(session_id, &steer_msg);
                }
                continue;
            }
            finished_normally = true;
            break;
        }

        // Record assistant message with tool_calls (preserving Gemini `extra_content.google.thought_signature`,
        // LiteLLM `provider_specific_fields`, and any other gateway extensions verbatim!)
        let tc_json: Vec<serde_json::Value> = turn
            .tool_calls
            .iter()
            .map(|tc| tc.to_openai_json())
            .collect();
        let mut asst_obj = turn.extra_fields.clone();
        asst_obj.insert(
            "role".to_string(),
            serde_json::Value::String("assistant".to_string()),
        );
        asst_obj.insert(
            "content".to_string(),
            serde_json::Value::String(turn.content.clone()),
        );
        if !turn.reasoning_content.is_empty() && !client.is_local_nulkast() {
            asst_obj.insert(
                "reasoning_content".to_string(),
                serde_json::Value::String(turn.reasoning_content.clone()),
            );
        }
        asst_obj.insert("tool_calls".to_string(), serde_json::Value::Array(tc_json));
        let asst = serde_json::Value::Object(asst_obj);
        messages.push(asst.clone());
        if let Some(st) = store
            && !session_id.is_empty()
        {
            let _ = st.append_message(session_id, &asst);
        }

        // Execute each requested tool (reuse one hotkey guard across consecutive non-prompting tools
        // so a 5-tool burst avoids 5 OS thread spawns + 10 raw-mode `tcsetattr` transitions, AND run
        // consecutive built-in read-only tools concurrently via `spawn_blocking`!)
        let tool_cancel = Arc::new(AtomicBool::new(false));
        let mut tool_guard: Option<(Arc<AtomicBool>, std::thread::JoinHandle<()>)> = None;
        let mut cancelled_tools = false;
        let mut tc_idx = 0usize;
        while tc_idx < turn.tool_calls.len() {
            if is_parallel_readonly_tool(&turn.tool_calls[tc_idx].name, mcp) {
                let mut run_end = tc_idx + 1;
                while run_end < turn.tool_calls.len()
                    && is_parallel_readonly_tool(&turn.tool_calls[run_end].name, mcp)
                {
                    run_end += 1;
                }
                if run_end - tc_idx >= 2 {
                    let burst = &turn.tool_calls[tc_idx..run_end];
                    let n = burst.len();
                    let names_csv = burst
                        .iter()
                        .map(|t| t.name.as_str())
                        .collect::<Vec<_>>()
                        .join(", ");
                    if let Ok(mut d) = active_detail.lock() {
                        *d = format!("parallel read ({n} tools): {names_csv}");
                    }
                    dock.set_status(&format!("parallel read ({n} tools)..."));
                    dock.render_status_line(verbose.load(Ordering::Relaxed), typeahead, true);
                    if tool_guard.is_none() {
                        tool_guard = dock.spawn_stream_hotkey_guard(
                            Arc::clone(&tool_cancel),
                            Arc::clone(verbose),
                            typeahead.clone(),
                            active_cmd.clone(),
                            Arc::clone(&active_detail),
                        );
                    }

                    let mut handles = Vec::with_capacity(n);
                    for tc in burst {
                        let ws_owned = workspace.to_path_buf();
                        let name_owned = tc.name.clone();
                        let parsed_args: serde_json::Value = serde_json::from_str(&tc.arguments)
                            .unwrap_or_else(|_| serde_json::json!({}));
                        handles.push(tokio::task::spawn_blocking(move || {
                            tools::execute_tool(&ws_owned, &name_owned, &parsed_args, None)
                        }));
                    }

                    let mut results = Vec::with_capacity(n);
                    for h in handles {
                        let r = match h.await {
                            Ok(res) => res,
                            Err(e) => Err(format!("parallel tool task panicked: {e}")),
                        };
                        results.push(r);
                    }
                    if !dock.is_dock_active() {
                        dock.clear_status_line();
                    }

                    if tool_cancel.load(Ordering::Relaxed) {
                        if let Some((stop_flag, handle)) = tool_guard.take() {
                            stop_flag.store(true, Ordering::Relaxed);
                            let _ = handle.join();
                        }
                        let mut cancel_batch = Vec::with_capacity(turn.tool_calls.len() - tc_idx);
                        for rem_tc in &turn.tool_calls[tc_idx..] {
                            let cancel_msg = serde_json::json!({
                                "role": "tool",
                                "tool_call_id": rem_tc.id,
                                "name": rem_tc.name,
                                "content": "Tool execution cancelled by user (Esc)."
                            });
                            messages.push(cancel_msg.clone());
                            cancel_batch.push(cancel_msg);
                        }
                        if let Some(st) = store
                            && !session_id.is_empty()
                        {
                            let _ = st.append_messages_batch(session_id, &cancel_batch);
                        }
                        typeahead.clear_all();
                        println!("{}", theme::warn_msg("Tool cancelled (Esc)."));
                        cancelled_tools = true;
                        break;
                    }

                    let mut burst_msgs = Vec::with_capacity(n);
                    for (tc, exec_res) in burst.iter().zip(results) {
                        let (summary, mut output) = match exec_res {
                            Ok((s, o)) => (s, o),
                            Err(e) => (format!("error: {e}"), format!("ERROR: {e}")),
                        };
                        total_tool_calls += 1;
                        let sig = format!("{}:{}", tc.name, tc.arguments.trim());
                        if sig == last_tool_sig {
                            same_tool_streak += 1;
                            if same_tool_streak >= 3 {
                                output.push_str(&format!(
                                    "\n[System note: you have called `{}` with identical arguments {} times in a row. Stop repeating this call and either try a different approach or summarize your findings for the user.]",
                                    tc.name, same_tool_streak
                                ));
                            }
                        } else {
                            last_tool_sig = sig;
                            same_tool_streak = 1;
                        }
                        if verbose.load(Ordering::Relaxed) {
                            println!("{}", theme::tool_header(&tc.name, &summary));
                            print!("{}", theme::tool_output_block(&output, 700));
                        } else {
                            println!("{}", theme::tool_compact(&tc.name, &summary));
                        }
                        let tool_msg = serde_json::json!({
                            "role": "tool",
                            "tool_call_id": tc.id,
                            "name": tc.name,
                            "content": output
                        });
                        messages.push(tool_msg.clone());
                        burst_msgs.push(tool_msg);
                    }
                    if let Some(st) = store
                        && !session_id.is_empty()
                    {
                        let _ = st.append_messages_batch(session_id, &burst_msgs);
                    }
                    tc_idx = run_end;
                    continue;
                }
            }
            let tc = &turn.tool_calls[tc_idx];
            let parsed_args: serde_json::Value =
                serde_json::from_str(&tc.arguments).unwrap_or_else(|_| serde_json::json!({}));
            let is_write = matches!(tc.name.as_str(), "edit_file" | "write_file" | "run_command");
            if is_write && mode == "plan" {
                let blocked = serde_json::json!({
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "name": tc.name,
                    "content": "ERROR: Mutating tools (`edit_file`, `write_file`, `run_command`) are disabled in `plan` mode. Use read-only tools and present your implementation plan to the user."
                });
                messages.push(blocked.clone());
                if let Some(st) = store
                    && !session_id.is_empty()
                {
                    let _ = st.append_message(session_id, &blocked);
                }
                tc_idx += 1;
                continue;
            }
            if is_write && !*auto_yes {
                if let Some((stop_flag, handle)) = tool_guard.take() {
                    stop_flag.store(true, Ordering::Relaxed);
                    let _ = handle.join();
                }
                dock.set_awaiting_approval(&tc.name);
                println!("{}", theme::tool_header(&tc.name, &tc.arguments));
                if let Some(diff_preview) =
                    tools::preview_tool_diff(workspace, &tc.name, &parsed_args)
                {
                    print!("{}", theme::colorize_diff(&diff_preview));
                }
                print!("  Approve tool `{}`? [y/N/a] ", tc.name);
                let _ = io::stdout().flush();
                let mut ans = String::new();
                let _ = io::stdin().read_line(&mut ans);
                let choice = ans.trim().to_ascii_lowercase();
                if matches!(choice.as_str(), "a" | "always" | "all") {
                    *auto_yes = true;
                    println!(
                        "{}",
                        theme::ok_msg(
                            "Auto-approve enabled for the rest of this session (`/yes` to toggle)."
                        )
                    );
                } else if !matches!(choice.as_str(), "y" | "yes") {
                    let denied = serde_json::json!({
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "name": tc.name,
                        "content": "User declined tool execution."
                    });
                    messages.push(denied.clone());
                    if let Some(st) = store
                        && !session_id.is_empty()
                    {
                        let _ = st.append_message(session_id, &denied);
                    }
                    tc_idx += 1;
                    continue;
                }
            }
            if tc.name == "run_command" {
                ckpt.ensure_snapshot_before_write();
            } else if matches!(tc.name.as_str(), "edit_file" | "write_file")
                && let Some(rel) = parsed_args.get("path").and_then(|v| v.as_str())
                && let Ok(abs) = tools::resolve_sandboxed(workspace, rel)
            {
                ckpt.record_before_file_write(&abs);
            }

            let (tool_status, full_detail) = match tc.name.as_str() {
                "run_command" => {
                    let cmd = parsed_args
                        .get("command")
                        .and_then(|v| v.as_str())
                        .unwrap_or("");
                    let short: String = cmd.chars().take(48).collect();
                    (format!("cmd: {short}"), format!("run_command: {cmd}"))
                }
                "read_file" | "edit_file" | "write_file" | "list_dir" | "repo_map" => {
                    let p = parsed_args
                        .get("path")
                        .and_then(|v| v.as_str())
                        .unwrap_or(".");
                    (format!("{}: {p}", tc.name), format!("{}({p})", tc.name))
                }
                "grep_search" | "search_history" => {
                    let q = parsed_args
                        .get("query")
                        .and_then(|v| v.as_str())
                        .unwrap_or("");
                    (format!("{}: {q}", tc.name), format!("{}({q})", tc.name))
                }
                "read_turn" => {
                    let id = parsed_args
                        .get("turn_id")
                        .and_then(|v| v.as_i64())
                        .unwrap_or(0);
                    (format!("read_turn: #{id}"), format!("read_turn(#{id})"))
                }
                other => (
                    format!("tool: {other}"),
                    format!("{other}({})", tc.arguments),
                ),
            };
            if let Ok(mut d) = active_detail.lock() {
                *d = full_detail;
            }
            dock.set_status(&tool_status);
            dock.render_status_line(verbose.load(Ordering::Relaxed), typeahead, true);

            if tool_guard.is_none() {
                tool_guard = dock.spawn_stream_hotkey_guard(
                    Arc::clone(&tool_cancel),
                    Arc::clone(verbose),
                    typeahead.clone(),
                    active_cmd.clone(),
                    Arc::clone(&active_detail),
                );
            }
            let exec_res = if tc.name == "search_history" {
                let q = parsed_args
                    .get("query")
                    .and_then(|v| v.as_str())
                    .unwrap_or("");
                if let Some(st) = store
                    && !session_id.is_empty()
                {
                    st.search_history(session_id, q, 10).map(|hits| {
                        let summary = format!("'{q}' ({} turn(s))", hits.len());
                        if hits.is_empty() {
                            (
                                summary,
                                "No matching turns in SQLite session history.".to_string(),
                            )
                        } else {
                            let body = hits
                                .into_iter()
                                .map(|h| {
                                    format!(
                                        "#{} [{}] {}",
                                        h.id,
                                        h.role,
                                        h.snippet.replace('\n', " ")
                                    )
                                })
                                .collect::<Vec<_>>()
                                .join("\n");
                            (summary, body)
                        }
                    })
                } else {
                    Ok(("0 turn(s)".into(), "No active SQLite session store.".into()))
                }
            } else if tc.name == "read_turn" {
                let id = parsed_args
                    .get("turn_id")
                    .and_then(|v| v.as_i64())
                    .ok_or_else(|| "missing integer `turn_id`".to_string());
                match id {
                    Ok(tid) => {
                        if let Some(st) = store {
                            match st.read_turn_clean(tid) {
                                Ok(Some((role, content))) => {
                                    let capped: String = if content.chars().count() > 8000 {
                                        let h: String = content.chars().take(8000).collect();
                                        format!("{h}\n...[turn #{tid} capped at 8000 chars]")
                                    } else {
                                        content
                                    };
                                    Ok((
                                        format!("turn #{tid} ({role})"),
                                        format!("[turn #{tid} role={role}]\n{capped}"),
                                    ))
                                }
                                Ok(None) => Err(format!("turn #{tid} not found")),
                                Err(e) => Err(e),
                            }
                        } else {
                            Err("SQLite session store unavailable".into())
                        }
                    }
                    Err(e) => Err(e),
                }
            } else if mcp.has_tool(&tc.name) {
                mcp.call_tool(&tc.name, &parsed_args)
                    .map(|out| ("mcp ok".to_string(), out))
            } else {
                tools::execute_tool(workspace, &tc.name, &parsed_args, Some(active_cmd))
            };
            if !dock.is_dock_active() {
                dock.clear_status_line();
            }

            if tool_cancel.load(Ordering::Relaxed) {
                if let Some((stop_flag, handle)) = tool_guard.take() {
                    stop_flag.store(true, Ordering::Relaxed);
                    let _ = handle.join();
                }
                // Record cancellation tool outputs for remaining tool_calls so conversation history
                // stays structurally valid (every assistant tool_call has a matching tool response!).
                for rem_tc in &turn.tool_calls[tc_idx..] {
                    let cancel_msg = serde_json::json!({
                        "role": "tool",
                        "tool_call_id": rem_tc.id,
                        "name": rem_tc.name,
                        "content": "Tool execution cancelled by user (Esc)."
                    });
                    messages.push(cancel_msg.clone());
                    if let Some(st) = store
                        && !session_id.is_empty()
                    {
                        let _ = st.append_message(session_id, &cancel_msg);
                    }
                }
                typeahead.clear_all();
                println!("{}", theme::warn_msg("Tool cancelled (Esc)."));
                cancelled_tools = true;
                break;
            }

            let (summary, mut output) = match exec_res {
                Ok((s, o)) => {
                    if matches!(tc.name.as_str(), "edit_file" | "write_file")
                        && let Some(p) = parsed_args.get("path").and_then(|v| v.as_str())
                    {
                        session::supersede_file_reads(messages, p);
                    }
                    (s, o)
                }
                Err(e) => (format!("error: {e}"), format!("ERROR: {e}")),
            };
            total_tool_calls += 1;
            // Doom-loop guard: detect 3 consecutive identical tool calls and nudge the model to change strategy.
            let sig = format!("{}:{}", tc.name, tc.arguments.trim());
            if sig == last_tool_sig {
                same_tool_streak += 1;
                if same_tool_streak >= 3 {
                    output.push_str(&format!(
                        "\n[System note: you have called `{}` with identical arguments {} times in a row. Stop repeating this call and either try a different approach or summarize your findings for the user.]",
                        tc.name, same_tool_streak
                    ));
                }
            } else {
                last_tool_sig = sig;
                same_tool_streak = 1;
            }
            if verbose.load(Ordering::Relaxed) {
                println!("{}", theme::tool_header(&tc.name, &summary));
                print!("{}", theme::tool_output_block(&output, 700));
            } else {
                println!("{}", theme::tool_compact(&tc.name, &summary));
            }

            let tool_msg = serde_json::json!({
                "role": "tool",
                "tool_call_id": tc.id,
                "name": tc.name,
                "content": output
            });
            messages.push(tool_msg.clone());
            if let Some(st) = store
                && !session_id.is_empty()
            {
                let _ = st.append_message(session_id, &tool_msg);
            }
            tc_idx += 1;
        }
        if let Some((stop_flag, handle)) = tool_guard.take() {
            stop_flag.store(true, Ordering::Relaxed);
            let _ = handle.join();
        }
        if cancelled_tools {
            finished_normally = true;
            break 'steps;
        }

        // Inject any Alt-M live steering messages right after the tool step so the model works them in!
        let steers = typeahead.pop_steer_all();
        if !steers.is_empty() {
            let joined = steers.join("\n");
            println!("\n{} {joined}", theme::paint(MAGENTA, "↳ [steering]"));
            let steer_msg = serde_json::json!({
                "role": "user",
                "content": format!("[Live user guidance while working]: {joined}")
            });
            messages.push(steer_msg.clone());
            if let Some(st) = store
                && !session_id.is_empty()
            {
                let _ = st.append_message(session_id, &steer_msg);
            }
        }
    }
    if !finished_normally {
        println!(
            "{}",
            theme::warn_msg(&format!(
                "Reached {max_steps}-step agent turn limit ({total_tool_calls} tool calls) — send `continue` to keep going, or adjust with `/max-steps <N|unlimited>`."
            ))
        );
    }
    Ok(())
}

fn print_resume_summary(
    session_id: &str,
    messages: &[serde_json::Value],
    tool_schema_tokens: usize,
) {
    let turns = messages
        .iter()
        .filter(|m| m.get("role").and_then(|v| v.as_str()) != Some("system"))
        .count();
    let est_toks = session::estimate_messages_tokens_with_tools(messages, tool_schema_tokens);
    println!(
        "{}",
        theme::ok_msg(&format!(
            "Resumed session {session_id} ({turns} msgs · ~{est_toks} tok)"
        ))
    );
    let last_user = messages
        .iter()
        .rev()
        .find(|m| m.get("role").and_then(|v| v.as_str()) == Some("user"))
        .and_then(|m| m.get("content").and_then(|v| v.as_str()));
    let last_asst = messages
        .iter()
        .rev()
        .find(|m| m.get("role").and_then(|v| v.as_str()) == Some("assistant"))
        .and_then(|m| m.get("content").and_then(|v| v.as_str()))
        .map(session::strip_think_blocks);
    let clip = |s: &str| -> String {
        let one_line: String = s.split_whitespace().collect::<Vec<_>>().join(" ");
        if one_line.chars().count() > 88 {
            let head: String = one_line.chars().take(87).collect();
            format!("{head}…")
        } else {
            one_line
        }
    };
    if let Some(u) = last_user.filter(|s| !s.trim().is_empty()) {
        println!(
            "  {} {}",
            theme::paint(BORDER_GRAY, "last ›"),
            theme::paint(GRAY, &clip(u))
        );
    }
    if let Some(a) = last_asst.as_deref().filter(|s| !s.trim().is_empty()) {
        println!(
            "  {} {}",
            theme::paint(BORDER_GRAY, "  nk ›"),
            theme::paint(GRAY, &clip(a))
        );
    }
}

/// Run a `pi.dev`-style interactive shell escape (`!!cmd` local-only, or `!cmd` attached to next prompt).
fn run_interactive_shell_escape(
    workspace: &std::path::Path,
    sh_cmd: &str,
    active_cmd: &ActiveCommandHandle,
    dock: &DockTerminal,
    verbose: &Arc<AtomicBool>,
    typeahead: &TypeaheadQueue,
    attach_ctx: Option<&mut Vec<String>>,
) {
    let cancel = Arc::new(AtomicBool::new(false));
    let detail = Arc::new(Mutex::new(format!("shell: {sh_cmd}")));
    let guard = dock.spawn_stream_hotkey_guard(
        Arc::clone(&cancel),
        Arc::clone(verbose),
        typeahead.clone(),
        active_cmd.clone(),
        detail,
    );
    let res = tools::execute_tool(
        workspace,
        "run_command",
        &serde_json::json!({"command": sh_cmd}),
        Some(active_cmd),
    );
    if let Some((stop, handle)) = guard {
        stop.store(true, Ordering::Relaxed);
        let _ = handle.join();
    }
    if cancel.load(Ordering::Relaxed) {
        println!("{}", theme::warn_msg("Shell command cancelled (Esc)."));
        return;
    }
    match res {
        Ok((summary, full_out)) => {
            let body = full_out
                .split_once('\n')
                .map(|(_, rest)| rest)
                .unwrap_or("")
                .trim_end();
            println!(
                "{} {} {}",
                theme::paint(MAGENTA, "$"),
                theme::paint(WHITE, sh_cmd),
                theme::paint(GRAY, &format!("({summary})"))
            );
            if !body.is_empty() {
                print!("{}", theme::tool_output_block(body, 4000));
            }
            if let Some(pending) = attach_ctx {
                let block = format!(
                    "<shell_output command={:?} status={:?}>\n{}\n</shell_output>",
                    sh_cmd, summary, body
                );
                let est_tok = (block.len() / 3).max(1);
                pending.push(block);
                println!(
                    "{}",
                    theme::ok_msg(&format!(
                        "Attached `!{sh_cmd}` output (~{est_tok} tok) to next prompt (`/clear` to drop)."
                    ))
                );
            }
        }
        Err(e) => println!("{}", theme::err_msg(&e)),
    }
}

#[allow(clippy::too_many_arguments)]
fn print_context_dashboard(
    messages: &[serde_json::Value],
    tool_schema_tokens: usize,
    last_prompt_tokens: Option<usize>,
    max_ctx: usize,
    auto_compact_pct: u8,
    project_rules: &ProjectRules,
    pending_shell: &[String],
    pending_images: &[String],
) {
    let b = session::compute_context_breakdown(messages, tool_schema_tokens);
    let effective_used = last_prompt_tokens
        .unwrap_or(b.total_tokens)
        .max(b.total_tokens);
    let pct = if max_ctx > 0 {
        ((effective_used as f64 / max_ctx as f64) * 100.0).min(100.0)
    } else {
        0.0
    };
    let bar_width = 28usize;
    let filled = ((pct / 100.0) * bar_width as f64).round() as usize;
    let bar_col = if pct >= auto_compact_pct as f64 {
        theme::RED
    } else if pct >= 60.0 {
        YELLOW
    } else {
        GREEN
    };
    let bar_str = format!(
        "{}{}",
        theme::paint(bar_col, &"█".repeat(filled.min(bar_width))),
        theme::paint(BORDER_GRAY, &"░".repeat(bar_width.saturating_sub(filled)))
    );

    println!(
        "{}  [{}] {:.1}% ({} / {})",
        theme::paint(&format!("{BOLD}{CYAN}"), "Context Budget"),
        bar_str,
        pct,
        effective_used,
        format_ctx_short(max_ctx)
    );
    let rules_note = if project_rules.files.is_empty() {
        "none".to_string()
    } else {
        format!(
            "{} (~{} tok)",
            project_rules.files.join(", "),
            project_rules.est_tokens
        )
    };
    println!(
        "  System + Rules : ~{:>6} tok  (rules: {})",
        b.system_tokens,
        theme::paint(CYAN, &rules_note)
    );
    println!("  Tool Schemas   : ~{:>6} tok", b.tool_schema_tokens);
    println!(
        "  User Prompts   : ~{:>6} tok  ({} msg(s))",
        b.user_tokens, b.user_msgs
    );
    println!(
        "  Assistant      : ~{:>6} tok  ({} msg(s))",
        b.assistant_tokens, b.assistant_msgs
    );
    println!(
        "  Tool Outputs   : ~{:>6} tok  ({} msg(s), {} shaken/superseded)",
        b.tool_output_tokens, b.tool_msgs, b.shaken_or_superseded
    );
    let threshold_tok = (max_ctx * auto_compact_pct as usize) / 100;
    println!(
        "  Auto-Compact   : {}% (~{} tok) · `/shake` or `/compact` manually anytime",
        auto_compact_pct,
        format_ctx_short(threshold_tok)
    );
    if !pending_shell.is_empty() || !pending_images.is_empty() {
        println!(
            "  Staged Next    : {} `!cmd` output(s) · {} image(s)",
            pending_shell.len(),
            pending_images.len()
        );
    }
}

fn print_help() {
    let hdr = |title: &str| theme::paint(&format!("{BOLD}{CYAN}"), title);
    let row = |cmd: &str, desc: &str| {
        format!(
            "  {}  {}",
            theme::paint(YELLOW, &format!("{cmd:<26}")),
            theme::paint(WHITE, desc)
        )
    };
    println!(
        "\n{}\n{}\n{}\n{}\n{}\n{}\n{}\n{}\n{}\n{}\n\n{}\n{}\n{}\n{}\n{}\n{}\n{}\n{}\n{}\n\n{}\n{}\n{}\n{}\n{}\n{}\n{}\n{}\n{}\n{}\n{}\n\n{}\n{}\n{}\n{}\n",
        hdr("Models & Engine"),
        row("/model [#|name|prov/m]", "Switch & save default model"),
        row(
            "/provider [name|discover]",
            "List, switch, or discover gateway providers"
        ),
        row("/list", "List categorized models across all providers"),
        row("/pull <spec>", "Pull Ollama or Hugging Face GGUF"),
        row("/rm <# | name>", "Delete an installed local model"),
        row("/ctx [auto|16k|128k|1M]", "Show or set context window"),
        row(
            "/effort [off..xhigh]",
            "Set reasoning effort (alias: /think)"
        ),
        row(
            "/temp [0.0..2.0|default]",
            "Show or set sampling temperature"
        ),
        row("/tokens [N | auto]", "Show or cap max generation tokens"),
        hdr("Context & Sessions"),
        row("/context", "Visual context window & token breakdown"),
        row(
            "/shake | /compact",
            "Mask old tools | structured summary compaction"
        ),
        row("/sessions", "List recent SQLite sessions"),
        row(
            "/continue | /resume",
            "Resume latest or named session (alias: /switch)"
        ),
        row("/history <query>", "FTS5 + substring recall (/turn <id>)"),
        row(
            "/export [path.html|.md]",
            "Export session transcript (alias: /share)"
        ),
        row("/btw <question>", "Side tangent without polluting context"),
        row("/clear | /new", "Reset current conversation context"),
        hdr("Workflow & Controls"),
        row(
            "/mode [agent|plan|ask]",
            "Switch mode (or Shift-Tab live in prompt)"
        ),
        row("/plan [task]", "Read-only research & step-by-step planning"),
        row("/map [path]", "Structural workspace symbol & file map"),
        row(
            "/rules [reload] | /init",
            "Inspect/reload AGENTS.md rules | scaffold AGENTS.md"
        ),
        row(
            "/diff | /undo | /redo",
            "Inspect diff, surgical undo, or redo turn edits"
        ),
        row(
            "/rewind [N]",
            "Roll back last N turn(s) in chat & workspace"
        ),
        row(
            "/config",
            "Inspect effective global + repo config (redacted)"
        ),
        row("/parallel a ; b", "Dispatch parallel subagent workers"),
        row(
            "/mcp [reload] | /image",
            "Reload MCP servers | attach image"
        ),
        row(
            "/verbose | /yes | /steps",
            "Verbose (^O) | auto-approve | step limit"
        ),
        hdr("Developer Shorthands & Keys"),
        row(
            "@path/file.rs[:10-40]",
            "Inline file/range/dir attach (Tab autocompletes)"
        ),
        row(
            "!<cmd>  |  !!<cmd>",
            "Run shell & attach to prompt | local-only shell"
        ),
        row(
            "Ctrl-G | Ctrl-W | Alt-M",
            "Edit in $EDITOR | delete word | live mid-turn steer"
        ),
    );
}
