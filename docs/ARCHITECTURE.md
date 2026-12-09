# NulKast-LLM Architecture Specification

## 1. Design Philosophy
NulKast-LLM is a **from-scratch, production-grade Rust inference engine and model hub** designed for:
- **Maximum Hardware Utilization**: Memory-bandwidth-saturated quantized decode (`tok/s` approaching theoretical VRAM/DDR5 bandwidth ceiling), zero-allocation decode loop, and fused transformer ops.
- **Strict Modularity**: 12 focused crates with an enforced acyclic dependency graph (`tools/nk_dev.py verify-arch`).
- **Universal Model Compatibility**: Native GGUF v2/v3, Ollama OCI Registry (`registry.ollama.ai`), Hugging Face Hub (direct GGUF + Safetensors-to-GGUF converter/quantizer).
- **Drop-In API Compatibility**: OpenAI (`/v1/*`) and Ollama (`/api/*`) streaming HTTP/SSE endpoints + local zero-CDN Web UI on port `8205`.

---

## 2. Target Hardware Profiles
| Component | Target | Key Optimization Leverage |
| :--- | :--- | :--- |
| **CPU (Zero-Config Default)** | x86_64 (`AVX2`, `FMA`, `F16C`) & ARM64 scalar fallback | Runtime ISA dispatch, cache-blocked 4-wide batched GEMM prefill, dedicated P-core-sized Rayon pool (`NULKAST_THREADS`) |
| **GPU (NVIDIA CUDA)** | Ampere / Ada / Hopper / Blackwell (`sm_80` – `sm_120+`) | Runtime `libcuda.so.1` driver loader + embedded forward-compatible PTX, 100% GPU-resident VRAM forward pass, WMMA FP16 Tensor Core prefill GEMM (`128`-token tiles), YaRN RoPE + Mistral-3 dynamic Q scaling, coalesced column-major DeltaNet SSM |
| **GPU (Portable / Vulkan)** | Cross-vendor via `/dev/dri` (`libvulkan.so.1`) | Full GPU-resident Vulkan 1.2 SPIR-V backend (`nk-backend-vulkan`, 30 compute shaders, `F32`/`F16`/`BF16`/`Q4_0`–`Q6_K`, Hybrid Tier-0/Tier-1, `qwen4exp` MoE/HC/PLE/QSA) |
| **Runtime** | Docker + Docker Compose v2 | Zero host Rust/CUDA toolchain installation; models stored in persistent Docker volume `/data/models` |

---

## 3. Crate Dependency Graph (Strictly Acyclic)

```mermaid
flowchart TD
    CORE[nk-core]
    GGUF[nk-gguf] --> CORE
    ST[nk-safetensors] --> CORE
    ST --> GGUF
    TOK[nk-tokenizer] --> CORE
    BE[nk-backend] --> CORE
    CPU[nk-backend-cpu] --> BE
    CPU --> CORE
    CUDA[nk-backend-cuda] --> BE
    CUDA --> CORE
    VK[nk-backend-vulkan] --> BE
    VK --> CORE
    MODEL[nk-model] --> CORE
    MODEL --> GGUF
    MODEL --> TOK
    MODEL --> BE
    HUB[nk-hub] --> CORE
    HUB --> GGUF
    SRV[nk-server] --> CORE
    SRV --> MODEL
    SRV --> HUB
    SRV --> BE
    CLI[nk-cli] --> CORE
    CLI --> GGUF
    CLI --> ST
    CLI --> TOK
    CLI --> BE
    CLI --> CPU
    CLI --> MODEL
    CLI --> HUB
    CLI --> SRV
```

### Crate Responsibilities
| Crate | Responsibility | Key Types / Traits |
| :--- | :--- | :--- |
| `nk-core` | Fundamental tensor metadata, GGML quantized block layouts (`Q3_K`, `Q4_0`, `Q4_1`, `Q5_0`, `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`, `F16`, `BF16`, `F32`), aligned `ScratchArena`, error types | `DType`, `Shape`, `TensorView`, `BlockQ4_0`, `BlockQ4K`, `ScratchArena` |
| `nk-gguf` | Zero-copy `mmap` GGUF v2/v3 parser, writer, metadata schema extractor, strict bounds/alignment validator | `GgufFile`, `GgufHeader`, `TensorInfo`, `GgufWriter` |
| `nk-safetensors` | Zero-copy Safetensors parser + HF `config.json`/`tokenizer.json` to GGUF converter & block quantizer | `SafetensorsFile`, `ConvertConfig`, `Quantizer` |
| `nk-tokenizer` | Fast BPE (Tiktoken/GPT-2/Llama3/Qwen2) & Unigram/SentencePiece tokenizer + embedded `minijinja` Jinja2 GGUF `chat_template` renderer (`pycompat`, `strftime_now`, template-agnostic LCP prefix caching) with automatic fallback to `ChatDialect` & multi-dialect tool-call parser | `Tokenizer`, `ChatDialect`, `ChatTurn`, `ToolCall`, `extract_tool_calls` |
| `nk-backend` | Hardware abstraction layer: `ComputeBackend` trait + optional `GpuBackend` GPU-resident extension trait | `ComputeBackend`, `GpuBackend`, `DeviceBuf`, `RopeParams` |
| `nk-backend-cpu` | Runtime-dispatched SIMD kernels (`AVX2+FMA+F16C`, scalar fallback) + 4-wide batched GEMM prefill + Rayon work-stealing | `CpuBackend` |
| `nk-backend-cuda` | Zero-bloat `libcuda.so.1` driver loader + embedded `compute_80` PTX with automatic PTX version fallback (`sm_80`–`sm_120+`), CUDA Graphs, WMMA FP16 Tensor Core prefill + FlashAttention-2, `cp.async` Split-K GEMM, `dp4a` `Q4_K`/`Q6_K` decode, Split-K FlashDecoding, Hadamard-`Q8_0` KV cache, SnapKV KV compaction, dual-stream Ping-Pong DMA, and coalesced DeltaNet SSM kernels | `CudaBackend`, `CudaProbe` |
| `nk-backend-vulkan` | Zero-bloat dynamic `libvulkan.so.1` runtime, 30 embedded SPIR-V 1.2 compute shaders (incl. `qwen4exp`), full `GpuBackend` | `VulkanBackend`, `VulkanProbe` |
| `nk-model` | Modular Transformer, Hybrid SSM, and MoE runtime (Llama 2/3, Mistral 3 / Devstral, Qwen2/2.5, Qwen3, Qwen3.5 Gated DeltaNet, Qwen4/Qwen3.5-35B-A3B hybrid GPU+AVX-VNNI MoE in `qwen4_runtime.rs`, Gemma, Phi-3), NkStream GPU runtime (`gpu_runtime.rs`), owned VRAM weights, `turn_checkpoint` prefix KV reuse, Attention-Sink + SnapKV KV compaction, O(N) Top-K/Top-P Sampler | `ModelConfig`, `TransformerModel`, `ModelSessionCache`, `Sampler` |
| `nk-hub` | Async resumable model puller: Ollama OCI Registry (`registry.ollama.ai`) + Hugging Face Hub API + SQLite WAL catalog + SHA256 content-addressed blob store + model deletion | `ModelHub`, `PullProgress`, `ModelRecord` |
| `nk-server` | Axum HTTP/SSE server on `:8205`: OpenAI `/v1/*`, Ollama `/api/*`, `/api/diagnostics`, `/api/hardware`, `/api/bench`, `/api/discover`, `/api/jobs`, `/api/delete` (with instant VRAM unload), zero-CDN Web UI | `ServerConfig`, `AppState` |
| `nk-cli` | Unified `nk` Rust binary (`pull`, `run`, `serve`, `list`, `rm`, `info`, `bench`) wrapped by `tools/nk_shell.py` (`nk` interactive REPL with `-y`/`--yolo`, `-m`/`--model`, `Esc`/`Ctrl-C` cancellation, multi-line input, `nk doctor`, `nk diag`, `nk recommend`, `nk opencode-config`) | `Cli`, subcommands |

---

## 4. Performance, Memory & Compaction Architecture
1. **Zero-Copy Weights**: GGUF tensor data sections are 32-byte aligned (or custom `general.alignment`) and mapped directly via `mmap`.
2. **Zero-Allocation CPU Decode Loop**: `ScratchArena` pre-allocates a single 64-byte-aligned slab for `q`, `k`, `v`, `attn_out`, `ffn_gate`, `ffn_up`, `ffn_down`, and `logits`, resetting in `O(1)` per token.
3. **Quantized Compute Fusion**: Weights stay quantized in VRAM/RAM and dequantize on-the-fly in SIMD/warp registers inside the dot-product inner loop (including 128-byte coalesced `Q4_K` with `float4` loads and 4-token-per-warp batched prefill GEMM).
4. **NkStream Hadamard-Rotated `Q8_0` KV Cache + Tiled FlashAttention**: Orthogonal Walsh-Hadamard butterfly (`hadamard_shared`) spreads outlier channels before `int8` KV quantization (**4× smaller KV VRAM** than F32, zero per-token inverse transform inside the attention tile loop).
5. **Auto VRAM Budgeting + Dual-Stream Async Ping-Pong Streaming**: Automatically queries `cuMemGetInfo_v2`, pins Tier-0 layers as owned `DeviceBuf` handles on `GpuModelWeights` (deterministic `Drop`, zero leaks on model switch or `DELETE /api/delete`), and packs overflow Tier-1 layers into page-locked host RAM (`cuMemAllocHost_v2`) streamed asynchronously over a non-blocking `copy_stream` into a 2-slot VRAM staging ring overlapped with `compute_stream`.
6. **Engine-Level Streaming KV Compaction (Attention-Sink + SnapKV Heavy-Hitter)**: When prompts or long decodes exceed physical `max_seq`, `kv_score_attn_q8` scores the final 32-token observation window (0% overhead during normal decode), applies SnapKV 1D neighborhood max-pooling (`radius=2`), and compacts attention layers via vectorized `kv_compact_gather_q8` in VRAM — keeping attention sinks (`NULKAST_KV_SINKS`), top-K heavy hitters, and the recent sliding window while leaving Qwen3.5’s O(1) DeltaNet SSM layers untouched.
7. **Agent-Layer Two-Tier Lossless-Feel Compaction (`tools/nk_context.py`)**: Dynamic server `max_seq` sync, **Prefix-Pinned** prompt assembly (`messages[0]` stays immutable so VRAM system+tools checkpoints hit 100% after `/compact`), live `WorkingSet` file-read deduplication, salience-aware `/shake`, multi-round structured 7-section `/compact` (persisted JSON state + automatic Error→Fix & Constraint capture), and lossless **SQLite WAL + FTS5** drill-down (`search_history`, `read_turn`, `/history`, `/turn`, `/ctx`).

---

## 5. Model Hub & Storage Layout
All models are stored in a content-addressed layout (mounted on native Linux FS / Docker volume at `/data/models`):
```
/data/models/
├── catalog.db              # SQLite WAL: models, tags, sources (ollama/hf/local), quant, sha256, perf stats
├── blobs/
│   └── sha256-<hex>        # Content-addressed GGUF / mmproj / template blobs (deduplicated across tags)
└── manifests/
    ├── ollama/<ns>/<name>/<tag>.json
    └── hf/<org>/<repo>/<file>.json
```

---

## 6. Verification & Token-Minimization Foundation (`tools/`)
- `tools/nk_dev.py`: Single-command architectural validator, workspace summarizer, and pre-flight QA gate.
- `tools/gguf_fixture_gen.py`: Generates deterministic tiny GGUF v3 binary fixtures (with known weights and golden math outputs) for millisecond unit and cross-backend parity tests.
- `tools/perf_harness.py`: Records `prefill tok/s`, `decode tok/s`, `TTFT`, `VRAM MB`, and `effective GB/s` in SQLite WAL and flags regressions `>3%`.
