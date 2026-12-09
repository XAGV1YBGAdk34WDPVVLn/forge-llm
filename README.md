# NulKast-LLM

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
  - **GGML quantized math** (`F32`, `F16`, `BF16`, `Q4_0`, `Q4_1`, `Q5_0`, `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`) and 64-byte-aligned zero-allocation `ScratchArena` (`nk-core`).
  - **NkStream GPU-Resident CUDA Backend (`nk-backend-cuda`):**
    - Dynamically loads `libcuda.so.1` at runtime (zero link-time CUDA SDK bloat) with embedded forward-compatible PTX (`sm_80`–`sm_120+`).
    - **Hadamard-Rotated `Q8_0` KV Cache + Tiled FlashAttention:** Orthogonal Walsh-Hadamard rotation spreads activation outliers before `int8` KV quantization (**4× smaller KV VRAM** vs F32, **2× smaller** than FP16, faster long-context reads).
    - **Engine-Level Streaming KV Compaction (Attention-Sink + SnapKV Heavy-Hitter):** Automatically compacts full-attention KV caches in VRAM (`kv_score_attn_q8` + `kv_compact_gather_q8`) whenever prompts or long generations exceed `max_seq` (preserving attention sinks, top-K heavy hitters, and the recent sliding window while keeping Qwen3.5's O(1) DeltaNet SSM states intact — zero overhead during normal decoding).
    - **Auto VRAM Budget + Dual-Stream Async Ping-Pong Layer Streaming:** Automatically queries `cuMemGetInfo_v2`, pins Tier-0 layers in VRAM, and streams any overflow layers from pinned host RAM (`cuMemAllocHost_v2`) over a non-blocking `copy_stream` into a 2-slot VRAM ping-pong ring overlapped with `compute_stream` (zero manual `-ngl` guesswork).
  - **Supported Architectures (`nk-model`):** Llama 2/3, Mistral / **Mistral 3 (`Devstral-Small-2-24B`)**, Qwen2/2.5, Qwen3 (QK-Norm), **Qwen3.5 (`qwen35` Hybrid Gated DeltaNet SSM + Gated Attention)**, Gemma, and Phi-3.
  - **BPE & SentencePiece Tokenizer (`nk-tokenizer`):** ChatML, Llama 3, and fallback templates with preserved `<think>` and `<tool_call>` tags.
- **Universal Model Hub (`nk-hub`):**
  - Pull models directly from **Ollama OCI Registry** (`ollama:smollm2:135m`) or **Hugging Face Hub** (`hf:org/repo[:file.gguf]`) with resumable downloads, concurrent pull jobs, live Model Explorer sync, SHA-256 content-addressed blobs, and a SQLite WAL catalog.
- **Drop-In Server & Zero-CDN Web UI (`nk-server`, port `8205`):**
  - **OpenAI API** (`/v1/models`, `/v1/chat/completions` with SSE `stream: true` + `tools`/`tool_calls` + live prefill progress).
  - **Ollama API** (`/api/tags`, `/api/show`, `/api/pull`, `/api/delete`, `/api/chat`, `/api/generate`).
  - **Local Web UI** (`http://localhost:8205`): 100% local Vanilla ES modules — Model Explorer, Concurrent Pull Jobs, Chat Playground, and Installed Model Manager.
- **Interactive Local Coding Agent CLI (`nk`):**
  - Sandboxed workspace tools (`list_dir`, `read_file`, `write_file`, `edit_file` with diffs & `/undo`, `grep_search`, `run_command` with `[y/n/always]` approval + automatic Python `jq` fallback when host `jq` is missing, `web_fetch` with `json_path` & HTML stripping, `create_document`) plus lossless recall tools (`search_history`, `read_turn`).
  - Two-tier lossless-feel compaction: dynamic server context-window sync, **Prefix-Pinned** layout (never invalidates VRAM system+tools prefix cache), live `WorkingSet` file-read deduplication, salience-aware `/shake`, structured 7-section `/compact [--llm]` (with automatic Error→Fix & Constraint capture), Aider-style `/map`, `/btw` side tangents, and SQLite WAL + **FTS5** session recall (`/history`, `/turn`, `/sessions`, `/resume`, `/export`).
  - Works seamlessly as a local backend for **OpenCode**, **Aider**, **Cline**, and any OpenAI-compatible client.

---

## Prerequisites

- **Docker** + **Docker Compose v2** (`docker compose version`)
- **Python 3.10+** (stdlib only — zero pip packages required for CLI/tools)
- *(Optional, for NVIDIA GPU acceleration)* Host NVIDIA driver (`nvidia-smi` working); `./setup.sh --cuda` can install and configure `nvidia-container-toolkit` automatically on Ubuntu/Debian/WSL2.

---

## One-Command Setup

```bash
git clone https://github.com/XAGV1YBGAdk34WDPVVLn/nulkast-llm.git
cd nulkast-llm

# Optional: preview detected hardware (CPU SIMD, NVIDIA CUDA, Vulkan /dev/dri) with zero changes
./setup.sh --check

# 1-shot full setup: detect GPU/CPU, build in Docker, start :8205, install `nk`, AND auto-download best coding LLM
./setup.sh --auto-model -y

# Or set up without auto-downloading a model (pick manually later via `nk recommend` / `nk pull`)
./setup.sh
```

| Hardware | Mode | Command | Notes |
|---|---|---|---|
| **1-Shot Full Setup** (recommended) | Auto + Model | `./setup.sh --auto-model -y` | Auto-detects GPU/CPU, configures PATH, and downloads the #1 recommended coding LLM for your VRAM/RAM (skips if already installed) |
| **Auto-detect** (no model pull) | Auto | `./setup.sh` (or `make setup`) | Picks CUDA → Vulkan → CPU gracefully |
| **NVIDIA GPU** (RTX 30/40/50 / Blackwell) | CUDA | `./setup.sh --cuda --auto-model -y` | Auto-installs `nvidia-container-toolkit` on Ubuntu/Debian/WSL2 |
| **AMD / Intel / DRI** | Vulkan | `./setup.sh --vulkan --auto-model` | Passes `/dev/dri` into Docker |
| **Any x86_64 / ARM64 CPU** | CPU SIMD | `./setup.sh --cpu --auto-model` | Automatic AVX2+FMA+F16C, batched GEMM prefill, automatic prefix caching |

When setup completes:
- **Web UI:** `http://localhost:8205`
- **CLI:** `nk` (installed to `~/.local/bin/nk`)

---

## Pulling & Running Models

You can browse and 1-click pull models in the Web UI (**Model Explorer** tab at `http://localhost:8205`), or from the terminal:

```bash
# Pull a tiny fast test model from Ollama
nk pull ollama:smollm2:135m

# Or pull a GGUF model from Hugging Face (auto-selects Q4_K_M if no filename specified)
nk pull hf:Qwen/Qwen2.5-Coder-3B-Instruct-GGUF

# List installed models or remove a model (unloads VRAM & frees disk immediately)
nk list
nk rm <#|model_name>

# Check active hardware backend, NkStream VRAM tiering, and prefix cache hit stats
nk diag

# Get personalized model recommendations sized for your exact GPU VRAM & host RAM
nk recommend

# Benchmark prefill/decode tok/s and effective memory bandwidth
nk bench

# Launch interactive coding & chat CLI
nk
```

---

## Interactive `nk` CLI Commands

Run `nk` in any project directory to start an interactive coding/chat session:

| Command | Description |
|---|---|
| `/mode code \| ask` | Switch between tool-using coding agent (`code`) and pure chat (`ask`) |
| `/model <name \| #>` | Switch active model |
| `/list`, `/pull <name>`, `/rm <#|name>` | List, pull, or delete installed models (immediately unloads VRAM) |
| `/map [depth]` | Generate and inject an Aider-style repository symbol map |
| `/shake` | Tier 1 salience-aware observation masking (zero LLM cost, leaves `turn_id` pointers) |
| `/compact [--llm]` | Tier 2 prefix-pinned 7-section handoff compaction (preserves full FTS5 history in SQLite) |
| `/ctx` | Show live context budget, WorkingSet dedup savings, and SQLite FTS5 index stats |
| `/history <query>`, `/turn <id>` | Search or read exact verbatim turns from lossless SQLite FTS5 session history |
| `/btw <question>` | Isolated side-question without polluting main conversation history |
| `/undo` | Revert the most recent file edit made by the agent |
| `/sessions`, `/resume <id>`, `/export <path>` | Manage persistent SQLite WAL sessions (`~/.nk_sessions.db`) |
| `/diag`, `/bench` | Live server diagnostics & speed benchmark |
| `/opencode-config` | Print ready-to-paste OpenCode provider JSON |
| `/clear`, `/help`, `/quit` | Reset conversation, show help, or exit |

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
| `/api/diagnostics` | `GET` | Backend info, NkStream Tier-0/Tier-1 VRAM stats, loaded model, prefix cache hits, last perf |
| `/api/hardware` | `GET` | Hardware advisor: live VRAM/RAM profile & recommended coding models |
| `/api/bench` | `POST` | Run prefill/decode speed & bandwidth benchmark |
| `/v1/models` | `GET` | OpenAI-compatible installed model list |
| `/v1/chat/completions` | `POST` | OpenAI chat completions (streaming SSE, `tools`/`tool_calls`, `nk_status`, `nk_perf`) |
| `/api/tags`, `/api/show`, `/api/pull`, `/api/delete`, `/api/chat`, `/api/generate` | Various | Ollama-compatible endpoints |
| `/api/discover`, `/api/discover/sync` | `GET` / `POST` | Model Explorer catalog & live HF/Ollama sync |
| `/api/jobs`, `/api/jobs/pull`, `/api/jobs/clear` | `GET` / `POST` / `DELETE` | Concurrent background model pull manager |

---

## Configuration & Environment Variables

| Variable | Default | Description |
|---|---|---|
| `NULKAST_BACKEND` | `auto` | Backend selection: `auto` (CUDA → CPU), `cuda`, `vulkan`, or `cpu` |
| `NULKAST_MAX_CTX` | `16384` | Maximum context window cap (bounded by model's native context) |
| `NULKAST_KV_COMPACT_KEEP_PCT` | `75` | Target KV slots retained (%) during engine-level SnapKV/Attention-Sink compaction (`50`–`90`) |
| `NULKAST_KV_SINKS` | `16` | Number of initial attention-sink tokens always preserved during KV compaction |
| `NULKAST_GPU_LAYERS` | *(auto)* | Optional override for Tier-0 static VRAM layers (overflow layers automatically stream via Tier-1 Async Ping-Pong) |
| `NULKAST_VRAM_RESERVE_MB` | `640` (Linux) / `2048` (WSL2) | Safety VRAM headroom reserved during auto-tiering (auto-protects WSL2 against WDDM shared-RAM paging) |
| `NULKAST_THREADS` | `min(cores, 8)` | CPU Rayon thread pool size (capped to avoid hybrid P/E-core tail latency) |
| `NULKAST_PORT` | `8205` | HTTP server port |
| `NULKAST_HOST` | `0.0.0.0` | HTTP bind address |
| `NULKAST_DATA_DIR` | `/data/models` | Content-addressed model blobs + SQLite WAL catalog path |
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
| `nk-backend-vulkan` | Vulkan `/dev/dri` hardware probe & SPIR-V compute scaffold |
| `nk-model` | Transformer + Qwen3.5 Hybrid DeltaNet SSM runtime, GPU-resident loop, prefix cache, O(N) Sampler |
| `nk-hub` | Ollama OCI + Hugging Face async downloader & SQLite WAL catalog |
| `nk-server` | Axum HTTP/SSE server (`:8205`) serving OpenAI, Ollama, Discovery, Jobs, and Web UI |
| `nk-cli` | Unified `nk` Rust binary (`pull`, `list`, `rm`, `info`, `run`, `serve`) |

---

## Testing & Development (Docker-First)

All Rust builds, tests, and linters run inside Docker via `Makefile`:

```bash
make summary      # Compact workspace crate & LOC overview
make qa           # Pre-flight architecture DAG, SAFETY comment, zero-CDN & fixture gate
make test         # Rust unit + SIMD/batched-prefill/GPU parity tests inside Docker
make clippy       # Strict Clippy check (`-D warnings`)
make test-all     # Full 5-layer test & live benchmark harness (`tools/test_harness.py`)
make perf-report  # View benchmark ledger history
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
