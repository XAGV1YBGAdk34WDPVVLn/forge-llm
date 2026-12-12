//! Unified NulKast-LLM CLI binary (`nk`).

mod agent;
mod chat;

use std::io::Write;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;

use clap::{Parser, Subcommand};
use nk_backend::ComputeBackend;
use nk_backend_cpu::CpuBackend;
use nk_gguf::GgufFile;
use nk_hub::ModelHub;
use nk_model::{SamplerConfig, TransformerModel};

#[derive(Parser, Debug)]
#[command(name = "nk", version, about = "NulKast-LLM — From-scratch modular Rust LLM runtime & model hub")]
struct Cli {
    /// Directory for content-addressed model blobs and SQLite WAL catalog
    #[arg(long, env = "NULKAST_DATA_DIR", default_value = "/data/models")]
    data_dir: PathBuf,

    /// Compute backend: auto | cuda | vulkan | cpu
    #[arg(long, env = "NULKAST_BACKEND", default_value = "auto")]
    backend: String,

    #[command(flatten)]
    agent: agent::AgentArgs,

    #[command(subcommand)]
    command: Option<Commands>,
}

fn select_backend(requested: &str) -> Arc<dyn ComputeBackend> {
    let req = requested.trim().to_ascii_lowercase();
    match req.as_str() {
        "cpu" => Arc::new(CpuBackend::new()),
        "cuda" => match nk_backend_cuda::CudaBackend::try_new() {
            Ok(be) => {
                let info = be.info();
                tracing::info!("Selected CUDA backend: {} ({})", info.device, info.simd_isa);
                Arc::new(be)
            }
            Err(e) => {
                tracing::warn!("CUDA requested but unavailable ({e}); falling back to CPU SIMD");
                Arc::new(CpuBackend::new())
            }
        },
        "vulkan" => match nk_backend_vulkan::VulkanBackend::try_new_with_options(true) {
            Ok(be) => {
                let info = be.info();
                tracing::info!("Selected Vulkan backend: {} ({})", info.device, info.simd_isa);
                Arc::new(be)
            }
            Err(e) => {
                tracing::warn!("Vulkan requested but unavailable ({e}); falling back to CPU SIMD");
                Arc::new(CpuBackend::new())
            }
        },
        _ => {
            // "auto": try CUDA first, then hardware Vulkan GPU (skips software llvmpipe), then CPU SIMD.
            if let Ok(be) = nk_backend_cuda::CudaBackend::try_new() {
                let info = be.info();
                tracing::info!("Auto-selected CUDA backend: {} ({})", info.device, info.simd_isa);
                return Arc::new(be);
            }
            if let Ok(be) = nk_backend_vulkan::VulkanBackend::try_new() {
                let info = be.info();
                tracing::info!("Auto-selected Vulkan backend: {} ({})", info.device, info.simd_isa);
                return Arc::new(be);
            }
            Arc::new(CpuBackend::new())
        }
    }
}

#[derive(Subcommand, Debug)]
enum Commands {
    /// Pull a model from Ollama (`ollama:smollm2:135m`) or Hugging Face (`hf:org/repo[:file.gguf]`)
    Pull { model: String },
    /// List downloaded models in the local catalog
    List,
    /// Locate & zero-copy link GGUF models from llama.cpp, Ollama, Hugging Face, LM Studio, or custom paths
    Scan {
        /// Extra directory path(s) to scan for GGUF models
        #[arg(short = 'p', long = "path")]
        paths: Vec<PathBuf>,
        /// Only report discovered models without registering them into catalog.db
        #[arg(long, default_value_t = false)]
        dry_run: bool,
    },
    /// Remove a model and delete its blob if unreferenced
    Rm { model: String },
    /// Inspect a GGUF file's metadata, architecture, and tensors
    Info { model: String },
    /// Run local inference on a downloaded model or GGUF path
    Run {
        model: String,
        #[arg(short, long)]
        prompt: String,
        #[arg(long)]
        system: Option<String>,
        #[arg(short = 'n', long, default_value_t = 64)]
        max_tokens: usize,
        #[arg(short, long, default_value_t = 0.0)]
        temperature: f32,
        #[arg(long, default_value_t = false)]
        raw: bool,
        /// Optional smaller draft model (matching vocabulary) for lossless speculative decoding
        #[arg(long)]
        draft: Option<String>,
        /// Number of candidate tokens proposed by the draft model per verification step
        #[arg(long, default_value_t = 4)]
        draft_tokens: usize,
    },
    /// Benchmark prompt prefill (`pp`) and token generation (`tg`) apples-to-apples with llama-bench
    Bench {
        model: String,
        /// Comma-separated prompt lengths (e.g. `512,2048`)
        #[arg(short = 'p', long, default_value = "512,2048")]
        prompt_lens: String,
        /// Number of decode tokens to benchmark (`tg`)
        #[arg(short = 'n', long, default_value_t = 128)]
        gen_tokens: usize,
        /// Repetitions per benchmark (after 1 warmup pass)
        #[arg(short = 'r', long, default_value_t = 3)]
        reps: usize,
    },
    /// Start an interactive native Rust chat REPL (zero Python dependency, instant startup)
    Chat {
        model: String,
        #[arg(long)]
        system: Option<String>,
        #[arg(short = 'n', long, default_value_t = 512)]
        max_tokens: usize,
        #[arg(short, long, default_value_t = 0.2)]
        temperature: f32,
    },
    /// Start the OpenAI + Ollama-compatible HTTP server & local Web UI
    Serve {
        #[arg(long, env = "NULKAST_HOST", default_value = "0.0.0.0")]
        host: String,
        #[arg(long, env = "NULKAST_PORT", default_value_t = 8205)]
        port: u16,
        #[arg(long, env = "NULKAST_WEB_DIR", default_value = "web")]
        web_dir: PathBuf,
    },
    /// Show live server diagnostics (backend, VRAM, ctx mode, scheduler)
    Diag,
    /// Show hardware-sized model recommendations from the live server
    Recommend,
    /// Full health, diagnostics, and installed-model doctor check
    Doctor,
    /// Check whether the local NulKast-LLM server is live
    Status,
    /// Print ready-to-paste OpenCode provider JSON
    #[command(name = "opencode-config")]
    OpencodeConfig,
    /// Manage corporate/remote OpenAI-compatible model gateway providers in ~/.nk/config.json
    Provider {
        #[command(subcommand)]
        action: agent::commands::ProviderSubcommand,
    },
    /// Inspect or update ~/.nk/config.json (and workspace .nk/config.json) settings
    Config {
        #[command(subcommand)]
        action: Option<agent::commands::ConfigSubcommand>,
    },
}

fn main() {
    tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::from_default_env())
        .init();

    let cli = Cli::parse();
    // Use full multi-thread Tokio ONLY for `nk serve`; keep interactive CLI lean (2 worker threads,
    // ~12x fewer OS threads & ~10x smaller VSZ so `nk` never competes with `nk serve` P-cores!).
    let is_server = matches!(cli.command, Some(Commands::Serve { .. }));
    let mut rt_builder = tokio::runtime::Builder::new_multi_thread();
    rt_builder.enable_all();
    if !is_server {
        rt_builder.worker_threads(2);
    }
    let rt = rt_builder.build().expect("tokio runtime init");
    rt.block_on(async_main(cli));
}

async fn async_main(cli: Cli) {
    let Some(command) = cli.command else {
        if let Err(e) = agent::run_agent(cli.agent).await {
            eprintln!("nk error: {e}");
            std::process::exit(1);
        }
        return;
    };

    // Fast host-mode HTTP subcommands (never open /data/models or initialize CUDA on host).
    let url = cli.agent.url.as_str();
    match &command {
        Commands::Diag => {
            if let Err(e) = agent::commands::cmd_diag(url).await {
                eprintln!("nk diag error: {e}");
                std::process::exit(1);
            }
            return;
        }
        Commands::Recommend => {
            if let Err(e) = agent::commands::cmd_recommend(url).await {
                eprintln!("nk recommend error: {e}");
                std::process::exit(1);
            }
            return;
        }
        Commands::Doctor => {
            if let Err(e) = agent::commands::cmd_doctor(url).await {
                eprintln!("nk doctor error: {e}");
                std::process::exit(1);
            }
            return;
        }
        Commands::Status => {
            if let Err(e) = agent::commands::cmd_status(url).await {
                eprintln!("nk status error: {e}");
                std::process::exit(1);
            }
            return;
        }
        Commands::OpencodeConfig => {
            agent::commands::cmd_opencode_config(url);
            return;
        }
        Commands::Provider { action } => {
            if let Err(e) = agent::commands::cmd_provider(action.clone(), url).await {
                eprintln!("nk provider error: {e}");
                std::process::exit(1);
            }
            return;
        }
        Commands::Config { action } => {
            if let Err(e) = agent::commands::cmd_config(action.clone()) {
                eprintln!("nk config error: {e}");
                std::process::exit(1);
            }
            return;
        }
        Commands::List if !cli.data_dir.exists() => {
            if let Err(e) = agent::commands::cmd_list_remote(url).await {
                eprintln!("nk list error: {e}");
                std::process::exit(1);
            }
            return;
        }
        Commands::Scan { paths, dry_run } if !cli.data_dir.exists() => {
            if let Err(e) = agent::commands::cmd_scan_remote(url, paths, *dry_run).await {
                eprintln!("nk scan error: {e}");
                std::process::exit(1);
            }
            return;
        }
        Commands::Pull { model } if !cli.data_dir.exists() => {
            if let Err(e) = agent::commands::cmd_pull_remote(url, model).await {
                eprintln!("nk pull error: {e}");
                std::process::exit(1);
            }
            return;
        }
        Commands::Rm { model } if !cli.data_dir.exists() => {
            if let Err(e) = agent::commands::cmd_rm_remote(url, model).await {
                eprintln!("nk rm error: {e}");
                std::process::exit(1);
            }
            return;
        }
        _ => {}
    }

    let hub = ModelHub::open(&cli.data_dir).expect("failed to open model hub");
    let backend: Arc<dyn ComputeBackend> = select_backend(&cli.backend);

    match command {
        Commands::Diag
        | Commands::Recommend
        | Commands::Doctor
        | Commands::Status
        | Commands::OpencodeConfig
        | Commands::Provider { .. }
        | Commands::Config { .. } => unreachable!(),
        Commands::Pull { model } => {
            println!("Pulling {model} ...");
            let t0 = std::time::Instant::now();
            match hub
                .pull_with_progress(&model, |p| {
                    let dl_mb = p.downloaded_bytes as f64 / (1024.0 * 1024.0);
                    let elapsed = t0.elapsed().as_secs_f64().max(0.05);
                    let speed = dl_mb / elapsed;
                    if let Some(tot) = p.total_bytes.filter(|&t| t > 0) {
                        let tot_mb = tot as f64 / (1024.0 * 1024.0);
                        let pct = ((p.downloaded_bytes as f64 / tot as f64) * 100.0).min(100.0);
                        let filled = ((pct / 100.0) * 24.0).round() as usize;
                        let bar = format!(
                            "{}{}",
                            "=".repeat(filled.min(24)),
                            " ".repeat(24usize.saturating_sub(filled))
                        );
                        eprint!(
                            "\r  [{bar}] {pct:5.1}% ({dl_mb:6.1}/{tot_mb:6.1} MiB) {speed:5.1} MiB/s  {:<20}",
                            p.phase
                        );
                    } else {
                        eprint!("\r  {:<28} ({dl_mb:6.1} MiB) {speed:5.1} MiB/s", p.phase);
                    }
                    let _ = std::io::stderr().flush();
                })
                .await
            {
                Ok(rec) => {
                    eprintln!();
                    println!(
                        "OK: {} ({:.2} MiB, sha256={}) -> {}",
                        rec.name,
                        rec.size_bytes as f64 / (1024.0 * 1024.0),
                        &rec.sha256[..12],
                        rec.blob_path
                    );
                }
                Err(e) => {
                    eprintln!("\nPull failed: {e}");
                    std::process::exit(1);
                }
            }
        }
        Commands::List => {
            let models = hub.list().expect("list models");
            if models.is_empty() {
                println!("No models installed. Try: nk pull ollama:smollm2:135m or nk scan");
            } else {
                println!("{:<36} {:>10} {:<14} SOURCE", "NAME", "SIZE(MiB)", "SHA256");
                for m in models {
                    println!(
                        "{:<36} {:>10.2} {:<14} {}",
                        m.name,
                        m.size_bytes as f64 / (1024.0 * 1024.0),
                        &m.sha256[..12.min(m.sha256.len())],
                        m.source
                    );
                }
            }
        }
        Commands::Scan { paths, dry_run } => match hub.scan_external(&paths, !dry_run) {
            Ok(report) => {
                agent::commands::print_scan_report("External Model Cache Scan", &report);
            }
            Err(e) => {
                eprintln!("Scan failed: {e}");
                std::process::exit(1);
            }
        },
        Commands::Rm { model } => match hub.remove(&model) {
            Ok(freed) => println!(
                "Removed {model} (freed {:.2} MiB)",
                freed as f64 / (1024.0 * 1024.0)
            ),
            Err(e) => {
                eprintln!("Remove failed: {e}");
                std::process::exit(1);
            }
        },
        Commands::Info { model } => {
            let path = hub.resolve(&model).expect("resolve model");
            let gguf = GgufFile::open(&path).expect("open gguf");
            let cfg = nk_model::ModelConfig::from_gguf(&gguf).expect("parse model config");
            let be_info = backend.info();
            println!(
                "Model: {} | arch={} | layers={} | dim={} | heads={}/{} | vocab={} | tied={} | tensors={}",
                cfg.name,
                cfg.arch_name,
                cfg.n_layers,
                cfg.dim,
                cfg.n_heads,
                cfg.n_kv_heads,
                cfg.vocab_size,
                cfg.tie_embeddings,
                gguf.tensors.len()
            );
            println!("Backend: {} ({})", be_info.device, be_info.simd_isa);
        }
        Commands::Run {
            model,
            prompt,
            system,
            max_tokens,
            temperature,
            raw,
            draft,
            draft_tokens,
        } => {
            let path = hub.resolve(&model).expect("resolve model");
            let gguf = GgufFile::open(&path).expect("open gguf");
            let loaded = TransformerModel::load(gguf, Arc::clone(&backend)).expect("load model");
            let be_info = backend.info();
            eprintln!(
                "[NulKast-LLM] {} | arch={} | backend={} ({})",
                loaded.config.name, loaded.config.arch_name, be_info.device, be_info.simd_isa
            );
            let full_prompt = if raw {
                prompt
            } else {
                loaded.tokenizer.format_chat(system.as_deref(), &prompt)
            };
            let cfg = SamplerConfig {
                temperature,
                ..Default::default()
            };
            if let Some(draft_ref) = draft {
                let draft_path = hub.resolve(&draft_ref).expect("resolve draft model");
                let draft_gguf = GgufFile::open(&draft_path).expect("open draft gguf");
                let draft_model =
                    TransformerModel::load(draft_gguf, Arc::clone(&backend)).expect("load draft model");
                eprintln!(
                    "[Speculative] draft={} | gamma={}",
                    draft_model.config.name, draft_tokens
                );
                let mut target_cache = nk_model::ModelSessionCache::new(&loaded);
                let mut draft_cache = nk_model::ModelSessionCache::new(&draft_model);
                let spec = nk_model::generate_speculative(
                    &loaded,
                    &mut target_cache,
                    &draft_model,
                    &mut draft_cache,
                    &full_prompt,
                    max_tokens,
                    draft_tokens,
                    cfg,
                    |piece| {
                        print!("{piece}");
                        let _ = std::io::stdout().flush();
                    },
                )
                .expect("speculative generation failed");
                println!();
                eprintln!(
                    "[Perf] prompt={} tok ({:.1} tok/s) | gen={} tok ({:.1} tok/s) | spec={}/{} ({:.0}% acc, {} rounds)",
                    spec.stats.prompt_tokens,
                    spec.stats.prefill_tok_s(),
                    spec.stats.generated_tokens,
                    spec.stats.decode_tok_s(),
                    spec.draft_accepted,
                    spec.draft_proposed,
                    spec.acceptance_rate() * 100.0,
                    spec.rounds,
                );
            } else {
                let stats = loaded
                    .generate(&full_prompt, max_tokens, cfg, |piece| {
                        print!("{piece}");
                        let _ = std::io::stdout().flush();
                    })
                    .expect("generation failed");
                println!();
                eprintln!(
                    "[Perf] prompt={} tok ({:.1} tok/s) | gen={} tok ({:.1} tok/s)",
                    stats.prompt_tokens,
                    stats.prefill_tok_s(),
                    stats.generated_tokens,
                    stats.decode_tok_s()
                );
            }
        }
        Commands::Bench {
            model,
            prompt_lens,
            gen_tokens,
            reps,
        } => {
            let path = hub.resolve(&model).expect("resolve model");
            let gguf = GgufFile::open(&path).expect("open gguf");
            let loaded = TransformerModel::load(gguf, Arc::clone(&backend)).expect("load model");
            let be_info = backend.info();
            eprintln!(
                "[NkBench] {} | arch={} | backend={}",
                loaded.config.name, loaded.config.arch_name, be_info.device
            );
            let mut cache = nk_model::ModelSessionCache::new(&loaded);
            let greedy = SamplerConfig {
                temperature: 0.0,
                repeat_penalty: 1.0,
                ..Default::default()
            };
            // Warmup pass (populates OS page cache for Tier-1 host weights + JIT caches, matching llama-bench)
            let warm_prompt = "hello ".repeat(64);
            let _ = loaded
                .generate_with_cache(&warm_prompt, None, 4, greedy.clone(), &mut cache, |_, _, _| {}, |_| {})
                .expect("warmup failed");

            let summarize = |vals: &[f64]| -> (f64, f64) {
                let mean = vals.iter().sum::<f64>() / (vals.len().max(1) as f64);
                let var = vals.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (vals.len().max(1) as f64);
                (mean, var.sqrt())
            };

            let pp_list: Vec<usize> = prompt_lens
                .split(',')
                .filter_map(|s| s.trim().parse::<usize>().ok())
                .filter(|&n| n > 0)
                .collect();

            for &pp in &pp_list {
                let prompt = "hello ".repeat(pp.saturating_sub(1).max(1));
                let mut scores = Vec::with_capacity(reps);
                for _ in 0..reps {
                    cache.clear();
                    let st = loaded
                        .generate_with_cache(&prompt, None, 1, greedy.clone(), &mut cache, |_, _, _| {}, |_| {})
                        .expect("pp bench failed");
                    scores.push(st.prefill_tok_s());
                }
                let (mean, std) = summarize(&scores);
                println!("| {:<28} | {:>10} | {:>10.2} ± {:<6.2} t/s |", loaded.config.name, format!("pp{pp}"), mean, std);
            }
            if gen_tokens > 0 {
                let prompt = "hello ";
                let mut scores = Vec::with_capacity(reps);
                for _ in 0..reps {
                    cache.clear();
                    let st = loaded
                        .generate_with_cache(prompt, None, gen_tokens, greedy.clone(), &mut cache, |_, _, _| {}, |_| {})
                        .expect("tg bench failed");
                    scores.push(st.decode_tok_s());
                }
                let (mean, std) = summarize(&scores);
                println!("| {:<28} | {:>10} | {:>10.2} ± {:<6.2} t/s |", loaded.config.name, format!("tg{gen_tokens}"), mean, std);
            }
        }
        Commands::Chat {
            model,
            system,
            max_tokens,
            temperature,
        } => {
            if let Err(e) = chat::run_native_chat(
                &hub,
                Arc::clone(&backend),
                &model,
                system,
                max_tokens,
                temperature,
            ) {
                eprintln!("Native chat failed: {e}");
                std::process::exit(1);
            }
        }
        Commands::Serve { host, port, web_dir } => {
            let addr: SocketAddr = format!("{host}:{port}").parse().expect("valid socket addr");
            nk_server::serve(addr, hub, backend, web_dir)
                .await
                .expect("server error");
        }
    }
}
