//! Native Rust interactive chat REPL (`nk chat`) with zero Python dependency,
//! instant startup, streaming output, and automatic multi-turn KV prefix reuse.

use std::io::{self, BufRead, Write};
use std::sync::Arc;

use nk_backend::ComputeBackend;
use nk_gguf::GgufFile;
use nk_hub::ModelHub;
use nk_model::{ChatTurn, ModelSessionCache, SamplerConfig, TransformerModel};

#[allow(clippy::too_many_arguments)]
pub fn run_native_chat(
    hub: &ModelHub,
    backend: Arc<dyn ComputeBackend>,
    model_ref: &str,
    system_prompt: Option<String>,
    mut max_tokens: usize,
    mut temperature: f32,
) -> Result<(), String> {
    let path = hub.resolve(model_ref).map_err(|e| format!("resolve model: {e}"))?;
    let gguf = GgufFile::open(&path).map_err(|e| format!("open gguf: {e}"))?;
    let model = TransformerModel::load(gguf, Arc::clone(&backend))
        .map_err(|e| format!("load model: {e}"))?;
    let mut cache = ModelSessionCache::new(&model);
    let be_info = backend.info();

    let mut system = system_prompt.unwrap_or_else(|| {
        "You are NulKast, a concise, helpful local AI assistant.".to_string()
    });
    let mut history: Vec<ChatTurn> = Vec::new();

    println!(
        "\x1b[1mNulKast-LLM Native Chat\x1b[0m | model=\x1b[36m{}\x1b[0m | ctx={} | backend={} ({})",
        model.config.name, model.config.max_seq_len, be_info.device, be_info.simd_isa
    );
    println!("\x1b[38;5;250mCommands: /clear /stats /temp <f> /tokens <n> /system <text> /help /quit\x1b[0m");

    let stdin = io::stdin();
    let mut reader = stdin.lock();
    let mut line = String::new();

    loop {
        print!("\n\x1b[1;32mnk ›\x1b[0m ");
        let _ = io::stdout().flush();
        line.clear();
        let n = reader.read_line(&mut line).map_err(|e| e.to_string())?;
        if n == 0 {
            break;
        }
        let input = line.trim();
        if input.is_empty() {
            continue;
        }
        if input.starts_with('/') {
            let (cmd, rest) = input.split_once(' ').unwrap_or((input, ""));
            let rest = rest.trim();
            match cmd {
                "/quit" | "/exit" | "/q" => break,
                "/help" | "/?" => {
                    println!("  /clear          Clear conversation history & KV cache");
                    println!("  /stats          Show KV prefix cache hits & reused tokens");
                    println!("  /temp <f>       Set sampling temperature (current: {temperature})");
                    println!("  /tokens <n>     Set max tokens per turn (current: {max_tokens})");
                    println!("  /system <text>  Update system prompt");
                    println!("  /quit           Exit native chat");
                }
                "/clear" => {
                    history.clear();
                    cache.clear();
                    println!("\x1b[38;5;250mCleared conversation and KV cache.\x1b[0m");
                }
                "/stats" => {
                    println!(
                        "Cache hits: {} | pool hits: {} | slots: {} | reused tok: {} | cached: {}/{}",
                        cache.cache_hits,
                        cache.prefix_pool_hits,
                        cache.prefix_slot_count(),
                        cache.tokens_reused,
                        cache.cached_tokens.len(),
                        model.config.max_seq_len,
                    );
                }
                "/temp" => {
                    if let Ok(v) = rest.parse::<f32>() {
                        temperature = v.clamp(0.0, 2.0);
                        println!("temperature = {temperature}");
                    } else {
                        println!("Current temperature: {temperature}");
                    }
                }
                "/tokens" => {
                    if let Ok(v) = rest.parse::<usize>()
                        && v >= 16
                    {
                        max_tokens = v;
                        println!("max_tokens = {max_tokens}");
                    } else {
                        println!("Current max_tokens: {max_tokens}");
                    }
                }
                "/system" => {
                    if !rest.is_empty() {
                        system = rest.to_string();
                        history.clear();
                        cache.clear();
                        println!("Updated system prompt and reset session.");
                    } else {
                        println!("System prompt: {system}");
                    }
                }
                other => println!("Unknown command: {other} (type /help)"),
            }
            continue;
        }

        history.push(ChatTurn {
            role: "user".into(),
            content: input.to_string(),
            tool_calls: Vec::new(),
        });

        let mut turns = Vec::with_capacity(history.len() + 1);
        turns.push(ChatTurn {
            role: "system".into(),
            content: system.clone(),
            tool_calls: Vec::new(),
        });
        turns.extend(history.iter().cloned());

        let prompt = model.tokenizer.format_messages(&turns);
        let sys_prefix = model.tokenizer.format_messages(&turns[..1]);
        let cfg = SamplerConfig {
            temperature,
            ..Default::default()
        };

        let stats = model
            .generate_with_cache(
                &prompt,
                Some(&sys_prefix),
                max_tokens,
                cfg,
                &mut cache,
                |_, _, _| {},
                |piece| {
                    print!("{piece}");
                    let _ = io::stdout().flush();
                },
            )
            .map_err(|e| format!("generation error: {e}"))?;

        println!(
            "\n\x1b[38;5;250m[prefill: {:.1} tok/s (cached: {}) | decode: {:.1} tok/s | {} tok]\x1b[0m",
            stats.prefill_tok_s(),
            stats.cached_prompt_tokens,
            stats.decode_tok_s(),
            stats.generated_tokens,
        );

        history.push(ChatTurn {
            role: "assistant".into(),
            content: stats.text,
            tool_calls: Vec::new(),
        });
    }
    Ok(())
}
