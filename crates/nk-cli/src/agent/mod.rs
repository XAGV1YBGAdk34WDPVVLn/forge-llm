//! Native Rust coding-agent CLI (`nk`) — modular replacement for `tools/nk_cli/*`.

pub mod checkpoints;
pub mod client;
pub mod commands;
pub mod config;
pub mod dock;
pub mod mcp;
pub mod repl;
pub mod session;
pub mod theme;
pub mod tools;
pub mod typeahead;
pub mod workspace;

use clap::Args;

/// Top-level coding-agent options used when `nk` is invoked directly (without a subcommand).
#[derive(Args, Debug, Clone)]
pub struct AgentArgs {
    /// Local NulKast-LLM server URL
    #[arg(long, env = "NULKAST_URL", default_value = "http://127.0.0.1:8205")]
    pub url: String,

    /// Named model provider from ~/.nk/config.json (e.g. `local`, `corp`, `azure`)
    #[arg(long, env = "NULKAST_PROVIDER")]
    pub provider: Option<String>,

    /// Model name (defaults to saved ~/.nk/config.json default_model or first installed model)
    #[arg(short = 'm', long)]
    pub model: Option<String>,

    /// Agent mode: `agent` (full tools), `plan` (read-only research & planning), or `ask` (chat only)
    #[arg(long)]
    pub mode: Option<String>,

    /// Override context limit (e.g. `auto`, `16k`, `32k`, `64k`)
    #[arg(long)]
    pub ctx: Option<String>,

    /// Auto-approve write/command tools without prompting
    #[arg(short = 'y', long, default_value_t = false)]
    pub yes: bool,

    /// Verbose output (show full reasoning & tool outputs; toggle live with Ctrl-O)
    #[arg(short = 'v', long, default_value_t = false)]
    pub verbose: bool,

    /// Continue the most recent session for this directory
    #[arg(short = 'c', long = "continue", default_value_t = false)]
    pub continue_last: bool,

    /// Resume a specific session ID
    #[arg(short = 'r', long)]
    pub resume: Option<String>,

    /// Single-shot non-interactive prompt
    #[arg(short = 'p', long)]
    pub prompt: Option<String>,

    /// Reasoning effort: `off` | `low` | `medium` | `high` | `xhigh` (default: `xhigh`)
    #[arg(long)]
    pub effort: Option<String>,

    /// Sampling temperature (`0.0`..=`2.0`, or `default`; default: `0.4`)
    #[arg(long = "temp", alias = "temperature")]
    pub temp: Option<String>,

    /// Explicit max generation tokens cap (overrides effort default; e.g. `2048`, `8192`)
    #[arg(long = "max-tokens")]
    pub max_tokens: Option<usize>,

    /// Max agent tool-call steps per turn (default: 100; 0 = unlimited)
    #[arg(long)]
    pub max_steps: Option<usize>,

    /// Custom system prompt override
    #[arg(long)]
    pub system: Option<String>,
}

pub async fn run_agent(args: AgentArgs) -> Result<(), String> {
    repl::run_repl(args).await
}
