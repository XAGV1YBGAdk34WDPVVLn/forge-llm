# NulKast-LLM

[![NulKast-LLM CI](https://github.com/XAGV1YBGAdk34WDPVVLn/nulkast-llm/actions/workflows/ci.yml/badge.svg)](https://github.com/XAGV1YBGAdk34WDPVVLn/nulkast-llm/actions/workflows/ci.yml)

> **⚠️ VIBE-CODED EXPERIMENTAL PROJECT — USE AT YOUR OWN RISK ⚠️**
>
> **NulKast-LLM is an experimental, AI-assisted ("vibe-coded") project.**
> It is provided **AS IS**, under the permissive **[MIT License](LICENSE)**, with **zero warranty or guarantee** of correctness, security, stability, or fitness for any purpose.
> Do **not** expose it to untrusted networks or rely on it for production or safety-critical workloads without auditing every line yourself. **Use entirely at your own risk.**

---

A **from-scratch, modular Rust local LLM inference engine, model hub, OpenAI/Ollama-compatible API server, zero-CDN Web UI, and interactive coding agent CLI** — built to run completely inside Docker with zero host Rust or CUDA SDK toolchains required.

## Highlights

- **From-Scratch Rust Engine (12 Acyclic Crates):**
  - **Zero-copy `mmap` GGUF v2/v3 parser** with strict bounds & alignment checks (`nk-gguf`).
  - **GGML quantized math** (`F32`, `F16`, `BF16`, `Q4_0`, `Q4_1`, `Q5_0`, `Q8_0`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`) and 64-byte-aligned zero-allocation `ScratchArena` (`nk-core`).
  - **NkStream GPU-Resident CUDA Backend (`nk-backend-cuda`):**
    - Dynamically loads `libcuda.so.1` at runtime (zero link-time CUDA SDK bloat) with embedded `compute_80` PTX + automatic PTX version fallback (compatible from Ampere RTX 30xx / RTX A3000+ through Ada, Hopper, and Blackwell `sm_120+`).
    - **CUDA Graphs + Tensor Core Prefill + `dp4a` Decode:** CUDA Graph decode capture, WMMA FP16 Tensor Core prefill GEMM (including zero-spill native `Q5_0` decode & FP16-TC prefill for non-256-multiple dims), FlashAttention-2 Tensor Core, `cp.async` Split-K GEMM, `dp4a` `Q4_K`/`Q6_K`/`Q8_0` decode, mixed-quant `IQ4_XS`/`Q5_K`/`Q6_K` MoE, and Split-K FlashDecoding for long contexts.
    - **Hadamard-Rotated `Q8_0` KV Cache + Tiled FlashAttention:** Orthogonal Walsh-Hadamard rotation spreads activation outliers before `int8` KV quantization (**4× smaller KV VRAM** vs F32, **2× smaller** than FP16, faster long-context reads).
    - **Engine-Level Streaming KV Compaction (Attention-Sink + SnapKV Heavy-Hitter):** Automatically compacts full-attention KV caches in VRAM (`kv_score_attn_q8` + `kv_compact_gather_q8`) whenever prompts or long generations exceed `max_seq` (preserving attention sinks, top-K heavy hitters, and the recent sliding window while keeping Qwen3.5's O(1) DeltaNet SSM states intact — zero overhead during normal decoding).
    - **Auto VRAM Budget + Dual-Stream Async Ping-Pong Layer Streaming:** Automatically queries `cuMemGetInfo_v2`, pins Tier-0 layers in VRAM, and streams any overflow layers from pinned host RAM (`cuMemAllocHost_v2`) over a non-blocking `copy_stream` into a 2-slot VRAM ping-pong ring overlapped with `compute_stream` (zero manual `-ngl` guesswork).
  - **Portable Vulkan 1.2 SPIR-V GPU Backend (`nk-backend-vulkan`):**
    - Zero extra Cargo dependencies — dynamically loads `libvulkan.so.1` via `dlopen`, queries exact hardware `subgroupSize` (`vkGetPhysicalDeviceProperties2`), and embeds 31 validated SPIR-V 1.2 compute shaders (`F32`, `F16`, `BF16`, `Q4_0`, `Q5_0`, `Q8_0`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, zero-barrier subgroup FlashAttention `attn_gqa_q8`, `kv_append_q8`, `kv_compact`, `rmsnorm`, `qk_norm`, `rope`, `deltanet_step`, `argmax`, plus full `Qwen4-35B-A3B` Hyper-Connections, PLE/Engram, Sparse `Q4_K` MoE, and QSA sparse attention).
    - Vectorized `8×4` register-blocked `shared vec4` tiled GEMM (`BM=64 × BN=32 × BK=32`) for prefill, barrier-free `gpu_matvec_dual_raw`, 64 MiB chunked zero-copy Hybrid Tier-0/Tier-1 streaming, persistently-mapped zero-submit `decode_staging`, and subgroup-size-agnostic decode GEMV (`subgroupSize = 8/16/32/64`). Verified token-for-token parity across `SmolLM2-135M`, `Qwen2.5-0.5B`, `Qwen3.5-9B` (Full & Hybrid), `Devstral-Small-2-24B` (Full & Hybrid), and `Qwen4-35B-A3B` (Hybrid GPU+CPU MoE), beating `llama.cpp` Vulkan on prefill (`+52%` to `+150%`) and decode (`+4%` to `+12%`).
    - Automatic backend selection (`auto`) chooses `CUDA → hardware Vulkan GPU → CPU` (skipping software `llvmpipe` unless explicitly forced with `--backend vulkan` or `NULKAST_VULKAN_ALLOW_SW=1`).
  - **Supported Architectures (`nk-model`):** Llama 2/3, Mistral / **Mistral 3 (`Devstral-Small-2-24B`)**, Qwen2/2.5, Qwen3 (QK-Norm), **Qwen3.5 (`qwen35` Hybrid Gated DeltaNet SSM + Gated Attention)**, **Qwen4 / Qwen3.5-35B-A3B Hybrid GPU + AVX-VNNI MoE** (with Split-K sparse QSA CUDA graphs & `turn_checkpoint` KV reuse), Gemma, and Phi-3.
  - **BPE & SentencePiece Tokenizer (`nk-tokenizer`):** Native `minijinja` Jinja2 GGUF `chat_template` renderer with ChatML, Llama 3, and fallback dialects, plus preserved `<think>` and `<tool_call>` tags.
- **Universal Model Hub & External Cache Scanner (`nk-hub`):**
  - Pull models directly from **Ollama OCI Registry** (`ollama:smollm2:135m`) or **Hugging Face Hub** (`hf:org/repo[:file.gguf]`, incl. multi-shard GGUFs) with resumable downloads, concurrent pull jobs, live Model Explorer sync, SHA-256 content-addressed blobs, and a SQLite WAL catalog.
  - **Zero-Copy External Cache Scanner (`nk scan` / `POST /api/scan`):** Automatically locates and links existing GGUF models downloaded by **`llama.cpp`** (`$LLAMA_CACHE`, `~/.cache/llama.cpp`, Windows `%LOCALAPPDATA%\llama.cpp`), **Hugging Face Hub**, **Ollama**, **LM Studio**, and custom `$NULKAST_EXTERNAL_DIRS` — mounted read-only (`:ro`) by `./setup.sh` with strict unlink safety (`nk rm` / `DELETE /api/delete` unregisters only and **never deletes external cache files**).
- **Drop-In Server & Zero-CDN Web UI (`nk-server`, port `8205`):**
  - **OpenAI API** (`/v1/models`, `/v1/chat/completions` with SSE `stream: true` + `tools`/`tool_calls` + live prefill progress).
  - **Ollama API** (`/api/tags`, `/api/show`, `/api/pull`, `/api/delete`, `/api/chat`, `/api/generate`).
  - **Local Web UI** (`http://localhost:8205`): 100% local Vanilla ES modules — Model Explorer, Concurrent Pull Jobs, Chat Playground, Engine & Arena, and Installed Model Manager (with 1-click **Scan Local / llama.cpp Caches** & safe **Unlink**).
- **Interactive Local Coding Agent CLI (`nk`):**
  - Pure native Rust CLI architecture (`crates/nk-cli/src/agent/`: `config`, `dock`, `client`, `commands`, `tools`, `session`, `checkpoints`, `repl`) with persistent default model (`~/.nk/config.json`), lazy-loaded `SKILL.md` skills (`~/.nk/skills/`, `.nk/skills/`), and isolated subagents (`research`, `worker`, and custom `.nk/agents/*.md`) that return compact summaries to keep main context lean.
  - Sandboxed workspace tools (`list_dir`, `read_file`, `write_file`, `edit_file` with diffs & `/undo`, `grep_search`, `run_command` with `[y/n/always]` approval or `-y`/`--yolo` auto-approve + automatic Python `jq` fallback when host `jq` is missing, `web_fetch` with `json_path` & HTML stripping, `create_document`, `load_skill`, `spawn_agent`) plus lossless recall tools (`search_history`, `read_turn`).
  - Interactive UX: instant `Esc` / `Ctrl-C` turn cancellation (returns cleanly to prompt), proper readline line-wrapping + multi-line input (`\` continuation and `"""..."""` blocks), VRAM-fit badges (`[100% GPU]`, `[Hybrid GPU+RAM]`, `[CPU]`), and one-command `nk doctor` GPU/bottleneck diagnostics.
  - Two-tier lossless-feel compaction: dynamic server context-window sync, **Prefix-Pinned** layout (never invalidates VRAM system+tools prefix cache), live `WorkingSet` file-read deduplication, salience-aware `/shake`, structured 7-section `/compact [--llm]` (with automatic Error→Fix & Constraint capture), Aider-style `/map`, `/btw` side tangents, and SQLite WAL + **FTS5** session recall (`/history`, `/turn`, `/sessions`, `/resume`, `/export`).
  - Works seamlessly as a local backend for **OpenCode**, **Aider**, **Cline**, and any OpenAI-compatible client.

---

## Prerequisites

- **Docker** + **Docker Compose v2** (`docker compose version`)
- **Python 3.10+** (stdlib only — zero pip packages required for CLI/tools)
- *(Optional, for NVIDIA GPU acceleration)* Host NVIDIA driver (`nvidia-smi` working); `./setup.sh --cuda` can install and configure `nvidia-container-toolkit` automatically on Ubuntu/Debian/WSL2.

---

## One-Command Setup & Updating

### Quick Install (1-Line Remote Installer)
```bash
curl -fsSL https://raw.githubusercontent.com/XAGV1YBGAdk34WDPVVLn/nulkast-llm/main/scripts/install.sh | bash
```

### Standard Setup (`./setup.sh`)
```bash
git clone https://github.com/XAGV1YBGAdk34WDPVVLn/nulkast-llm.git
cd nulkast-llm

# Preview detected hardware (CPU SIMD, NVIDIA CUDA, Vulkan /dev/dri) with zero changes
./setup.sh --check

# 1-shot full setup: detect GPU/CPU, build in Docker, start :8205, install `nk`, AND auto-download best coding LLM
./setup.sh --auto-model -y

# 1-shot setup with a specific model (Ollama or Hugging Face GGUF)
./setup.sh --model hf:Qwen/Qwen2.5-Coder-3B-Instruct-GGUF -y

# Standard auto-detect setup without pulling a model (pick later via `nk recommend` / `nk pull`)
./setup.sh
```

### Updating an Existing Installation
```bash
cd nulkast-llm
git pull
./setup.sh -y
```
*(Rebuilds the release binary inside Docker, restarts `nulkast-llm-ui` on `:8205`, updates `~/.local/bin/nk`, and preserves all downloaded models in the `nulkast-llm_nk-models` Docker volume.)*

### All `./setup.sh` Options

| Flag / Env | Description |
|---|---|
| `--auto` *(default)* | Auto-detect best backend in order: `CUDA → Vulkan → CPU` |
| `--cuda` | Force NVIDIA CUDA passthrough (offers to install `nvidia-container-toolkit` on Ubuntu/Debian/WSL2) |
| `--vulkan` | Force Vulkan GPU passthrough (`/dev/dri`) |
| `--cpu` | Force CPU-only SIMD mode (AVX2+FMA+F16C+VNNI / ARM64 NEON) |
| `--check` | Dry-run hardware & Docker readiness report (makes no changes) |
| `-y`, `--yes` | Non-interactive auto-confirm (adds `~/.local/bin` to shell RC, installs `nvidia-container-toolkit` if needed, restarts container) |
| `--auto-model`, `--pull`, `--install-model` | Auto-pick and download the #1 recommended coding LLM for your VRAM/RAM (skips if already installed) |
| `--model <spec>` / `--model=<spec>` | Download a specific Ollama (`ollama:smollm2:135m`) or Hugging Face (`hf:org/repo[:file.gguf]`) model |
| `NULKAST_PORT=8205` | Override the HTTP server / Web UI port (default: `8205`) |
| `-h`, `--help` | Print setup usage summary |

| Hardware Scenario | Recommended Command |
|---|---|
| **1-Shot Full Setup** (recommended) | `./setup.sh --auto-model -y` |
| **1-Shot + Specific Model** | `./setup.sh --model <spec> -y` |
| **NVIDIA GPU** (RTX 30/40/50 / A3000+ / Blackwell) | `./setup.sh --cuda --auto-model -y` |
| **AMD / Intel / DRI GPU** | `./setup.sh --vulkan --auto-model -y` |
| **CPU-Only** (x86_64 AVX2/VNNI or ARM64 NEON) | `./setup.sh --cpu --auto-model -y` |
| **Upgrade / Rebuild after `git pull`** | `./setup.sh -y` |

When setup completes:
- **Web UI:** `http://localhost:8205` (Model Explorer, Chat, **Engine & Arena** tab)
- **CLI:** `nk` (installed to `~/.local/bin/nk`; prefers the native Rust binary when runnable on host)

---

## CLI Commands (`nk`)

You can browse and 1-click pull models in the Web UI (**Model Explorer** tab at `http://localhost:8205`), or use the `nk` CLI directly from any terminal:

```bash
# Launch interactive coding & chat agent REPL (auto-prefers saved default or 100%-GPU model)
nk

# Continue the most recent session for this workspace (`-c` / `--continue`)
nk -c

# Pick from recent workspace sessions interactively (defaults to latest), or resume by # / ID
nk -r
nk -r 1

# Launch REPL with auto-approve enabled for shell & web tool calls (`-y` / `--yes` / `--yolo`)
nk -y
nk -y -c

# Launch REPL with verbose reasoning/diffs (`-v` / `--verbose`) or compact summary mode (`--compact`)
nk -v
nk --compact

# Launch REPL directly with a specific installed model, context window, temperature, or max-tokens cap
nk -m <#|model_name>
nk -y -m 1 --ctx 32k --temp 0.2 --max-tokens 4096
nk -p "Summarize src/main.rs"   # Single-shot non-interactive prompt

# Inspect or update persistent CLI configuration (`~/.nk/config.json` + optional repo `.nk/config.json`)
nk config                       # Show merged effective config (API keys redacted)
nk config path                  # Print global and active workspace config paths
nk config set temp 0.2          # Set temperature, effort, ctx, max_tokens, auto_compact_pct, default_mode, timeouts

# Direct local inference with optional lossless speculative decoding (native Rust binary)
nk run <model> -p "Write quicksort in Rust" --draft <draft_model> --draft-tokens 4
nk chat <model>                 # Direct in-process Rust chat REPL (no server needed)

# One-command full diagnostics: backend/VRAM tiering, installed models, live under-load
# GPU power/clock/temperature/throttle telemetry, benchmark, and bottleneck report
nk doctor [model|#]

# Pull a tiny fast test model from Ollama or a GGUF from Hugging Face (auto-picks Q4_K_M)
nk pull ollama:smollm2:135m
nk pull hf:Qwen/Qwen2.5-Coder-3B-Instruct-GGUF

# List installed models, scan external llama.cpp/HF/Ollama/LM Studio caches, inspect GGUF metadata, or remove/unlink
nk list
nk scan                     # Auto-locate & zero-copy link external GGUF caches (llama.cpp, HF, Ollama, LM Studio)
nk scan --dry-run           # Preview discovered models without modifying catalog.db
nk scan --path /custom/dir  # Scan an additional custom GGUF directory
nk info <model>
nk rm <#|model_name>        # Unloads VRAM; deletes managed blobs, safely unlinks external caches without deleting files

# Manage corporate / remote OpenAI-compatible model gateways (`~/.nk/config.json`)
nk provider list
nk provider add corp --url https://llm-gw.corp.internal/v1 \
  --api-key-env CORP_LLM_TOKEN \
  -H x-corp-tenant=eng \
  --ca-cert /etc/ssl/certs/corp-root-ca.pem \
  --ctx 128k --discover
nk provider discover corp   # Re-query /v1/models and save discovered models into ~/.nk/config.json
nk provider use corp        # Set default provider (`nk provider use local` switches back to :8205)
nk --provider corp -m gpt-4.1
nk -m corp/claude-sonnet-4  # Shorthand: auto-selects provider `corp` + model `claude-sonnet-4`

# Server & hardware utilities
nk diag                     # Active backend, NkStream VRAM tiering, and prefix cache stats
nk recommend                # Model recommendations sized for your GPU VRAM (4–24GB+) & RAM
nk bench [model] [tokens]   # Prefill/decode tok/s and effective memory bandwidth benchmark
nk serve | nk stop | nk status   # Start, stop, or check the Dockerized :8205 server & Web UI
nk opencode-config          # Print ready-to-paste OpenCode provider JSON
```

---

## Interactive `nk` REPL Commands & Controls

Run `nk` in any project directory to start an interactive coding/chat session:

### Slash Commands & Developer Shorthands

| Command / Shorthand | Description |
|---|---|
| `@path/to/file[:10-50]` | Inline-attach a workspace file, line range, or directory listing right in your prompt (`<Tab>` autocompletes paths) |
| `!<cmd>` / `!!<cmd>` | `!<cmd>` runs a local shell command and attaches its output to your next prompt; `!!<cmd>` runs locally with zero LLM token cost |
| `/mode [agent \| plan \| ask]` | Switch between full coding agent (`agent`), read-only research & planning (`plan`), and chat (`ask`) — or cycle live with **`Shift-Tab`** |
| `/plan [task]` | Enter read-only `plan` mode (or immediately research & plan `<task>` without modifying files) |
| `/context` | Visual context window progress bar & token breakdown (System/Rules, Tool Schemas, User, Assistant, Tool Outputs, Auto-Compact %) |
| `/map [path]` | Generate and print an Aider-style compact structural repository symbol map (Rust, Python, TS/JS, Go, C/C++/CUDA) |
| `/rules [reload]`, `/init [force]` | Auto-loads workspace `AGENTS.md` / `CLAUDE.md` / `.nk/instructions.md`; `/init` scaffolds a tailored `AGENTS.md` |
| `/diff`, `/undo`, `/redo`, `/rewind [N]` | Colored diff, surgical per-turn undo (protects pre-existing uncommitted user work!), redo, or rewind last `N` chat+file turns |
| `/export [path.html \| .md \| .json]` | Export session transcript to standalone zero-CDN dark-theme HTML, Markdown, or JSON (alias: `/share`) |
| `/model <name \| # \| prov/m>` | Switch active model (or `provider/model`) and save it as the persistent default in `~/.nk/config.json` |
| `/provider [name \| discover]` | List configured gateways, live-switch provider (`local`, `corp`, `gemini`, `gcp`, ...), or auto-discover `/v1/models` |
| `/list`, `/pull <spec>`, `/rm <#|name>` | List categorized models across all providers, pull Ollama/HF GGUFs, or delete local models |
| `/shake`, `/compact` | Tier-1 error-preserving observation masking (`/shake`) & Tier-2 structured handoff compaction (`/compact`) |
| `/ctx [auto\|16k\|128k\|1M]` | Inspect or set runtime context window (`:8205` or gateway override, saved in `~/.nk/config.json`) |
| `/parallel <t1 ; t2 ; ...>` | Run multiple isolated subagent workers in parallel and print their results |
| `/mcp [reload]` | List or reload stdio JSON-RPC 2.0 MCP servers from `~/.nk/mcp.json` and workspace `.nk/mcp.json` |
| `/image <path>` | Attach an image (`PNG`/`JPEG`/`BMP`) to your next multimodal prompt |
| `/history <query>`, `/turn <id>` | Punctuation-safe SQLite FTS5 + substring recall over verbatim turns (also exposed to the agent as `search_history` / `read_turn`) |
| `/btw <question>` | Ask an isolated side-question without polluting main conversation history |
| `/sessions`, `/continue`, `/resume [id]` | List, continue last, or resume a persisted SQLite WAL session (`~/.nk/sessions.db`; alias `/switch`) |
| `/clear`, `/new` | Reset current conversation context and staged attachments |
| `/temp [0.0..2.0 \| default]` | Show, set, or reset sampling temperature (`0.0`=greedy, `0.2`=coding, `0.6`=thinking; default `0.4`, saved per provider) |
| `/tokens [N \| auto]` | Show, cap, or reset max generation tokens per turn (CLI flag: `--max-tokens <N>`) |
| `/config` (`/settings`) | Print merged global `~/.nk/config.json` + repo `.nk/config.json` settings (API keys & URL query tokens redacted) |
| `/max-steps [N \| unlimited]` | Set max agent tool steps per turn (default `100`; alias `/steps`) |
| `/system [prompt \| clear]` | Inspect, override, or reset the session system prompt |
| `/yes`, `/yolo` | Toggle auto-approve for mutating tool calls mid-session (or press `a` at any `[y/N/a]` diff-preview prompt) |
| `/verbose [on\|off]` | Toggle verbose `<think>` reasoning & tool output blocks vs. compact 1-line tool activity (`Ctrl-O`) |
| `/doctor`, `/diag`, `/recommend`, `/bench` | Full health check, server diagnostics, hardware-sized model advisor, or speed benchmark |
| `/opencode` | Print ready-to-paste `opencode.json` config for OpenCode |
| `/help` (`/?`), `/exit` (`/quit`, `/q`) | Show help or exit the REPL |

### Keyboard Controls, Autocomplete & Unix Piping

- **`<Tab>` Contextual Autocomplete:** Press **`Tab`** after `/...` or `@...` to autocomplete slash commands and fuzzy workspace file paths (press `Tab` repeatedly to cycle matches shown on the top dock border).
- **`Shift-Tab` Live Mode Cycle:** Press **`Shift-Tab`** right inside the prompt box (even mid-draft!) to cycle `agent` ⇄ `plan` ⇄ `ask` without losing typed text or invalidating KV prefix cache.
- **External Editor Handoff (`Ctrl-G`):** Press **`Ctrl-G`** to edit complex multi-line prompts in `$VISUAL` / `$EDITOR` and load them back into the docked input box.
- **Emacs / Readline Word Editing:** **`Ctrl-W`** / **`Alt-Backspace`** deletes previous word or path segment (including in live typeahead while busy), **`Ctrl-K`** kills to end of line, **`Alt-B`/`Alt-F`** (or `Ctrl-Left`/`Ctrl-Right`) jumps by word, and **`Ctrl-L`** redraws the screen.
- **Type-ahead queue (`Enter` while busy) & `↑` Recall:** Type your next prompt while the model or tools are running and press `Enter` to queue (`queued (N)`); press **Up Arrow** to recall a queued prompt back into the editor.
- **Live mid-turn steering (`Alt-M`):** Press **`Alt-M`** while streaming or running a tool call to inject guidance directly after the current step without aborting work.
- **Toggle verbose & expand active tool (`Ctrl-O`):** Switch compact/verbose live; while a tool is running, prints its full command/arguments.
- **Cancel (`Esc` or `Ctrl-C`):** Immediately stops streaming or kills the active shell process group (`SIGKILL`).
- **Piped `stdin` in `-p` mode:** Pipe diffs or logs straight into single-shot prompts, e.g. `git diff | nk -p "Review this diff for bugs"`.

---

## Corporate & Remote Model Gateways (`nk provider`)

`nk` can talk directly to any OpenAI-compatible corporate LLM gateway (LiteLLM, Kong AI Gateway, Azure OpenAI/APIM, Portkey, internal proxies) — even on locked-down work laptops without a local GPU or Docker — while keeping all local workspace tools, `/compact`, `/diff`, `/undo`, MCP, skills, and SQLite FTS5 session recall.

### 1. Standard Bearer Token + Internal Corporate CA
```bash
export CORP_LLM_TOKEN="your-token"

nk provider add corp \
  --url https://llm-gw.corp.internal/v1 \
  --api-key-env CORP_LLM_TOKEN \
  -H x-corp-tenant=eng \
  --ca-cert /etc/ssl/certs/corp-root-ca.pem \
  --ctx 128k \
  --discover
```
- `--discover` queries `/v1/models` and saves the discovered models directly into `~/.nk/config.json`.
- If the gateway blocks `/v1/models`, seed models manually with `--model gpt-4.1 --model claude-sonnet-4 --default-model claude-sonnet-4`.

### 2. Short-Lived SSO / OIDC / Vault Tokens (`--auth-cmd`)
```bash
nk provider add corp \
  --url https://llm-gw.corp.internal/v1 \
  --auth-cmd 'corp-sso print-token' \
  --discover
```
- `auth_cmd` may print either a raw token string OR JSON (`{"token":"...","headers":{"x-user":"alice"},"expires_in":900}`). Tokens are cached until `expires_in` and automatically refreshed once on `401 Unauthorized`.

### 3. Google Cloud (Personal Gemini API or Vertex AI)
**Personal Gemini API (Google AI Studio key — fastest setup):**
```bash
export GEMINI_API_KEY="your-google-ai-studio-key"
nk provider add-google gemini --discover
```
**Google Cloud Vertex AI (`gcloud` OAuth — auto-refreshes short-lived tokens):**
```bash
gcloud auth login
nk provider add-google gcp --project my-gcp-project --location global \
  --model google/gemini-2.5-pro --model google/gemini-2.5-flash
```
*(Add `--adc` to use `gcloud auth application-default print-access-token`. Both show up under dedicated **`Google Cloud (Gemini API · ...)`** / **`Google Cloud (Vertex AI · ...)`** categories in `nk list` and `/list`, preserve Gemini `thought_signature` across multi-turn tool calls, and display live wall-clock `tok/s` in the terminal footer.)*

### 4. Azure OpenAI / APIM Gateway
```bash
nk provider add azure \
  --url https://my-org.openai.azure.com/openai/deployments/gpt-4o \
  --api-key-env AZURE_OPENAI_API_KEY \
  --auth-header api-key \
  -Q api-version=2024-10-21 \
  --chat-path /chat/completions \
  --use-max-completion-tokens \
  --no-temperature \
  --model gpt-4o \
  --default-model gpt-4o
```

### 5. Direct `~/.nk/config.json` & Per-Repo `.nk/config.json` Policy
You (or an AI agent discovering your gateway) can configure `~/.nk/config.json` via `nk config set <key> <value>` or edit it directly, and optionally place a per-repository `.nk/config.json` inside any workspace to enforce repo-specific defaults or lock allowed providers (`allowed_providers` prevents accidentally sending work code to personal cloud accounts):

```json
{
  "default_provider": "local",
  "default_mode": "agent",
  "allowed_providers": ["corp", "local"],
  "max_tokens": 4096,
  "auto_compact_pct": 80,
  "connect_timeout_secs": 10,
  "request_timeout_secs": 300,
  "providers": {
    "corp": {
      "kind": "openai-compat",
      "label": "Acme Corporate Gateway",
      "base_url": "https://llm-gw.corp.internal/v1",
      "api_key_env": "CORP_LLM_TOKEN",
      "auth_cmd": null,
      "auth_header": null,
      "headers": {
        "x-corp-tenant": "eng"
      },
      "query_params": {},
      "ca_cert_path": "/etc/ssl/certs/corp-root-ca.pem",
      "context_window": 128000,
      "default_model": "claude-sonnet-4",
      "models": ["claude-sonnet-4", "gpt-4.1", "gemini-2.5-pro"],
      "send_reasoning_effort": false,
      "use_max_completion_tokens": false,
      "temperature": 0.2,
      "send_temperature": true,
      "request_timeout_secs": 180
    }
  }
}
```
*(All optional fields may be omitted. `nk` also automatically honors `SSL_CERT_FILE`, `REQUESTS_CA_BUNDLE`, `HTTPS_PROXY`, and `NO_PROXY`, uses zero-RTT remote startup when models are cached, batches fast streams at 50 FPS to avoid PTY jitter, executes consecutive read-only workspace tools (`read_file`/`list_dir`/`grep_search`) in parallel, and displays live `tok/s`, `ctx` (`1M`/`128k`/`16k`), and `ttft` in the footer.)*

### 6. Listing & Switching Between Local GPU & Corporate Gateways
`nk list` and `/list` display all local and configured gateway models together in a single continuously-numbered list (`[1]..[N]`), automatically grouped by category (`Local (NulKast-LLM)`, `AWS Gateway (...)`, `Azure OpenAI (...)`, `Corporate Gateway (...)`, or a custom `--label` / `"label"`):
```bash
nk list                             # Categorized [1..N] list across Local + AWS/Azure/Corporate gateways
nk provider list                    # Show configured providers & model counts
nk provider discover corp           # Re-query /v1/models and update config.json
nk provider use corp                # Set default provider (`nk provider use local` switches back)
nk -m 9                             # Launch directly by unified # from `nk list`
nk --provider corp                  # Launch nk against `corp`
nk -m corp/claude-sonnet-4          # Shorthand: auto-selects provider `corp` + model
```
Inside an interactive `nk` session, run `/list` to see all categories and switch to any local or corporate model directly with `/model <# | provider/model>` (or `/provider corp`, `/provider local`, `/provider discover`).

---

## Using NulKast-LLM with OpenCode, Cline, or `curl`

### OpenCode Integration
Run `nk opencode-config` to generate a ready-to-paste `opencode.json` pointing at `http://localhost:8205/v1`:

```json
{
  "$schema": "https://opencode.ai/config.json",
  "provider": {
    "nulkast": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "NulKast-LLM (Local)",
      "options": {
        "baseURL": "http://localhost:8205/v1",
        "apiKey": "nk-local"
      },
      "models": {
        "ollama:smollm2:135m": { "name": "ollama:smollm2:135m" }
      }
    }
  }
}
```

### OpenAI-Compatible API (`curl`)
```bash
curl http://localhost:8205/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "ollama:smollm2:135m",
    "messages": [{"role": "user", "content": "Explain Rust ownership in one sentence."}],
    "max_tokens": 128,
    "stream": true
  }'
```

### Ollama-Compatible API (`curl`)
```bash
curl http://localhost:8205/api/chat \
  -H "Content-Type: application/json" \
  -d '{
    "model": "ollama:smollm2:135m",
    "messages": [{"role": "user", "content": "Hello!"}]
  }'
```

---

## HTTP API Reference (`:8205`)

| Endpoint | Method | Purpose |
|---|---|---|
| `/` | `GET` | Local zero-CDN Web UI |
| `/api/health` | `GET` | Lightweight health & active backend check |
| `/api/diagnostics` | `GET` | Backend info, NkStream Tier-0/Tier-1 VRAM stats, loaded model, prefix cache hits, FIFO scheduler stats, last perf |
| `/api/cache/stats` | `GET` | Live 8-slot prefix-tree KV cache pool, vision status, and concurrent FIFO `RequestScheduler` telemetry |
| `/api/config/ctx` | `GET` / `POST` | Inspect or update runtime context window (`{"max_ctx": null}` for `auto`, or integer `>= 512`) |
| `/api/unload` | `POST` | Unload the resident model and free GPU VRAM immediately |
| `/api/hardware` | `GET` | Hardware advisor: live VRAM/RAM profile & recommended coding models |
| `/api/bench` | `POST` | Run prefill/decode speed & bandwidth benchmark |
| `/v1/models` | `GET` | OpenAI-compatible installed model list |
| `/v1/chat/completions` | `POST` | OpenAI chat completions (SSE streaming, `tools`/`tool_calls`, `response_format` `json_object`/`json_schema`, GBNF `grammar`, `image_url`, `nk_status`, `nk_perf`) |
| `/api/tags`, `/api/show`, `/api/pull`, `/api/delete`, `/api/chat`, `/api/generate` | Various | Ollama-compatible endpoints |
| `/api/discover`, `/api/discover/sync` | `GET` / `POST` | Model Explorer catalog & live HF/Ollama sync |
| `/api/scan` | `GET` / `POST` | Scan external GGUF caches (`llama.cpp`, HF, Ollama, LM Studio, custom paths); `GET` dry-run, `POST` zero-copy link |
| `/api/jobs`, `/api/jobs/pull`, `/api/jobs/clear` | `GET` / `POST` / `DELETE` | Concurrent background model pull manager |

---

## Configuration & Environment Variables

| Variable | Default | Description |
|---|---|---|
| `NULKAST_BACKEND` | `auto` | Backend selection: `auto` (CUDA → hardware Vulkan → CPU), `cuda`, `vulkan`, or `cpu` |
| `NULKAST_MAX_CTX` | `auto` | Runtime context window (`auto` = safe hardware/VRAM recommendation per model, or explicit token cap e.g. `16384`, `32768`) |
| `NULKAST_MMPROJ` | *(auto-discover)* | Optional path to a CLIP/SigLIP `mmproj*.gguf` vision projector (auto-discovered next to the model if omitted) |
| `NULKAST_URL` | `http://127.0.0.1:8205` | Server URL used by the `nk` CLI |
| `NULKAST_PROVIDER` | *(saved default or `local`)* | Active named provider from `~/.nk/config.json` (e.g. `local`, `corp`, `azure`) |
| `SSL_CERT_FILE` / `REQUESTS_CA_BUNDLE` | *(system)* | Optional PEM CA bundle automatically trusted by `nk` for corporate TLS inspection / internal PKI |
| `NULKAST_KV_COMPACT_KEEP_PCT` | `75` | Target KV slots retained (%) during engine-level SnapKV/Attention-Sink compaction (`50`–`90`) |
| `NULKAST_KV_SINKS` | `16` | Number of initial attention-sink tokens always preserved during KV compaction |
| `NULKAST_GPU_LAYERS` | *(auto)* | Optional override for Tier-0 static VRAM layers (overflow layers automatically stream via Tier-1 Async Ping-Pong) |
| `NULKAST_VRAM_RESERVE_MB` | `640` (Linux) / `2048` (WSL2) | Safety VRAM headroom reserved during auto-tiering (auto-protects WSL2 against WDDM shared-RAM paging) |
| `NULKAST_THREADS` | `min(cores, 8)` | CPU Rayon thread pool size (capped to avoid hybrid P/E-core tail latency) |
| `NULKAST_PORT` | `8205` | HTTP server port |
| `NULKAST_HOST` | `0.0.0.0` | HTTP bind address |
| `NULKAST_DATA_DIR` | `/data/models` | Content-addressed model blobs + SQLite WAL catalog path |
| `LLAMA_CACHE` | *(auto: `~/.cache/llama.cpp`)* | External `llama.cpp` cache path auto-mounted read-only by `./setup.sh` and scanned by `nk scan` |
| `NULKAST_EXTERNAL_DIRS` | *(auto-detected)* | Colon-separated extra host/container GGUF directories mounted `:ro` into `/data/external` and scanned by `nk scan` |
| `HF_TOKEN` | *(unset)* | Optional Hugging Face token for gated/private GGUF repositories |

---

## Architecture (12-Crate Acyclic Workspace)

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the full dependency graph and memory layout.

| Crate | Purpose |
|---|---|
| `nk-core` | Tensor views, GGML quant block math, 64B-aligned `ScratchArena` |
| `nk-gguf` | Zero-copy `mmap` GGUF v2/v3 parser & bounds validator |
| `nk-safetensors` | Safetensors crate scaffold for future converter/quantizer |
| `nk-tokenizer` | Byte-level BPE & SentencePiece tokenizer + chat templates |
| `nk-backend` | `ComputeBackend` & optional `GpuBackend` hardware abstraction traits |
| `nk-backend-cpu` | AVX2+FMA+F16C SIMD kernels + 4-wide batched GEMM + Rayon pool |
| `nk-backend-cuda` | Runtime `libcuda.so.1` driver loader + PTX kernels + VRAM weight cache |
| `nk-backend-vulkan` | Zero-bloat dynamic `libvulkan.so.1` + 31 embedded SPIR-V 1.2 compute shaders (`GpuBackend`, incl. `qwen4exp`) |
| `nk-model` | Transformer + Qwen3.5 Hybrid DeltaNet SSM runtime, GPU-resident loop, prefix cache, O(N) Sampler |
| `nk-hub` | Ollama OCI + Hugging Face async downloader, external GGUF cache scanner (`llama.cpp`/HF/Ollama/LM Studio), & SQLite WAL catalog |
| `nk-server` | Axum HTTP/SSE server (`:8205`) serving OpenAI, Ollama, Discovery, Scan, Jobs, and Web UI |
| `nk-cli` | Unified native Rust `nk` binary (`pull`, `list`, `scan`, `rm`, `info`, `run`, `serve`, interactive coding agent REPL) |

---

## Testing & Regression Harness (GitHub CI + Local Hardware)

NulKast-LLM splits automated verification cleanly between **GitHub Actions CI** (runs on every push & PR with zero GPU cost) and a **Local Hardware-Only Regression Suite** (runs CUDA `sm_120`, `nvcc`/`ptxas`, and large real-model throughput floors that GitHub runners cannot execute).

### Tier 1: GitHub Actions CI ([`.github/workflows/ci.yml`](.github/workflows/ci.yml))
Runs automatically in 4 parallel jobs on `ubuntu-latest`:
1. **Arch DAG, QA, Setup & CUDA PTX Guard** — `tools/nk_dev.py qa` (crate DAG, forbidden deps, `SAFETY:` comments, zero-CDN), `bash -n setup.sh`, deterministic fixture generation, and `tools/verify_ptx_and_shaders.py --ptx-only` (verifies `.target sm_80` + 100% symbol match across `nk_kernels.cu`, `nk_kernels.ptx`, and Rust `get_fn()` hooks).
2. **Workspace Clippy & 12-Crate Unit/Parity Tests** — `cargo clippy --workspace --all-targets -- -D warnings` + `cargo test --workspace`.
3. **Ephemeral Server, Scanner & Exhaustive CLI/PTY Matrix** — `python3 tools/test_harness.py --ci`: spawns an ephemeral CPU `nk serve`, verifies external `llama.cpp` scan/link, idempotency, real non-stream + SSE inference, safe unlink (external `.gguf` preserved), and Layer 6 (8/8 subcommands, 12/12 flags, 30/30 slash commands, 6/6 workspace tools, approval prompts, hotkeys, and `POLLHUP` anti-zombie exit).
4. **Vulkan SPIR-V 1.2 Shaders & Software Vulkan Parity** — compiles & `spirv-val` validates all 31 `.comp` + `.spv` shaders and runs `NULKAST_VULKAN_ALLOW_SW=1 cargo test -p nk-backend-vulkan` on Mesa `llvmpipe`.

### Tier 2: Local Development & GPU Regression Suite (Docker-First)
All local Rust builds, linters, and GPU regression checks run via `Makefile`:

```bash
make summary          # Compact workspace crate & LOC overview
make qa               # Pre-flight architecture DAG, SAFETY comment, zero-CDN & fixture gate
make test             # Rust unit + SIMD/batched-prefill parity tests inside Docker
make clippy           # Strict Clippy check (`-D warnings`)
make test-ci          # Run the exact GitHub CI PTX/shader + ephemeral E2E + CLI/PTY harness locally
make test-local       # Local hardware-only GPU suite (~37s): nvcc/ptxas 0-spill (sm_86+sm_120),
                      #   live RTX 5080 CUDA parity, live :8205 E2E/PTY, fast GPU throughput guard
make test-local-full  # Same + Qwen3.5-9B & Qwen4-35B-A3B Unsloth UD-Q4_K_M throughput regression floors
make test-all         # Full 6-layer local test harness (`tools/test_harness.py`)
make perf-report      # View SQLite WAL benchmark ledger history (`fixtures/perf_ledger.db`)
```

### Recompiling CUDA Kernels (`nk_kernels.cu` → `nk_kernels.ptx`)
`crates/nk-backend-cuda/kernels/nk_kernels.ptx` is pre-compiled for `compute_80` (forward-compatible with Ampere/Ada/Hopper/Blackwell `sm_120+`). If you modify `nk_kernels.cu`, regenerate the PTX with CUDA 12.8+:

```bash
docker run --rm -v "$PWD:/workspace" nvidia/cuda:12.8.1-devel-ubuntu24.04 \
  nvcc --ptx -O3 -arch=compute_80 --use_fast_math \
  /workspace/crates/nk-backend-cuda/kernels/nk_kernels.cu \
  -o /workspace/crates/nk-backend-cuda/kernels/nk_kernels.ptx
```

---

## License

Released under the **[MIT License](LICENSE)**.
Again: this is an experimental, vibe-coded project — **use entirely at your own risk**.
