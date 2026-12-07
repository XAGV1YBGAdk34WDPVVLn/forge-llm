# ForgeLLM Architecture Specification

## 1. Design Philosophy
ForgeLLM is a **from-scratch, production-grade Rust inference engine and model hub** designed for:
- **Maximum Hardware Utilization**: Memory-bandwidth-saturated quantized decode (`tok/s` approaching theoretical VRAM/DDR5 bandwidth ceiling), zero-allocation decode loop, and fused transformer ops.
- **Strict Modularity**: 12 focused crates with an enforced acyclic dependency graph (`tools/forge_dev.py verify-arch`).
- **Universal Model Compatibility**: Native GGUF v2/v3, Ollama OCI Registry (`registry.ollama.ai`), Hugging Face Hub (direct GGUF + Safetensors-to-GGUF converter/quantizer).
- **Drop-In API Compatibility**: OpenAI (`/v1/*`) and Ollama (`/api/*`) streaming HTTP/SSE endpoints + local zero-CDN Web UI on port `8205`.

---

## 2. Target Hardware Profiles
| Component | Target | Key Optimization Leverage |
| :--- | :--- | :--- |
| **CPU (Zero-Config Default)** | x86_64 (`AVX2`, `FMA`, `F16C`) & ARM64 scalar fallback | Runtime ISA dispatch, cache-blocked 4-wide batched GEMM prefill, dedicated P-core-sized Rayon pool (`FORGE_THREADS`) |
| **GPU (NVIDIA CUDA)** | Ampere / Ada / Hopper / Blackwell (`sm_80` – `sm_120+`) | Runtime `libcuda.so.1` driver loader + embedded forward-compatible PTX, 100% GPU-resident VRAM forward pass, 4-token-per-warp quantized GEMM, coalesced column-major DeltaNet SSM |
| **GPU (Portable / Vulkan)** | Cross-vendor via `/dev/dri/renderD128` | Hardware probing & scaffolded SPIR-V compute crate (`forge-backend-vulkan`) |
| **Runtime** | Docker + Docker Compose v2 | Zero host Rust/CUDA toolchain installation; models stored in persistent Docker volume `/data/models` |

---

## 3. Crate Dependency Graph (Strictly Acyclic)

```mermaid
flowchart TD
    CORE[forge-core]
    GGUF[forge-gguf] --> CORE
    ST[forge-safetensors] --> CORE
    ST --> GGUF
    TOK[forge-tokenizer] --> CORE
    BE[forge-backend] --> CORE
    CPU[forge-backend-cpu] --> BE
    CPU --> CORE
    CUDA[forge-backend-cuda] --> BE
    CUDA --> CORE
    VK[forge-backend-vulkan] --> BE
    VK --> CORE
    MODEL[forge-model] --> CORE
    MODEL --> GGUF
    MODEL --> TOK
    MODEL --> BE
    HUB[forge-hub] --> CORE
    HUB --> GGUF
    SRV[forge-server] --> CORE
    SRV --> MODEL
    SRV --> HUB
    SRV --> BE
    CLI[forge-cli] --> CORE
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
| `forge-core` | Fundamental tensor metadata, GGML quantized block layouts (`Q4_0`, `Q8_0`, `Q4_K`, `Q6_K`, `F16`, `BF16`, `F32`), aligned `ScratchArena`, error types | `DType`, `Shape`, `TensorView`, `BlockQ4_0`, `BlockQ4K`, `ScratchArena` |
| `forge-gguf` | Zero-copy `mmap` GGUF v2/v3 parser, writer, metadata schema extractor, strict bounds/alignment validator | `GgufFile`, `GgufHeader`, `TensorInfo`, `GgufWriter` |
| `forge-safetensors` | Zero-copy Safetensors parser + HF `config.json`/`tokenizer.json` to GGUF converter & block quantizer | `SafetensorsFile`, `ConvertConfig`, `Quantizer` |
| `forge-tokenizer` | Fast BPE (Tiktoken/GPT-2/Llama3/Qwen2) & Unigram/SentencePiece tokenizer + chat templates | `Tokenizer`, `ChatTemplate`, `SpecialTokens` |
| `forge-backend` | Hardware abstraction layer: `ComputeBackend` trait + optional `GpuBackend` GPU-resident extension trait | `ComputeBackend`, `GpuBackend`, `DeviceBuf`, `RopeParams` |
| `forge-backend-cpu` | Runtime-dispatched SIMD kernels (`AVX2+FMA+F16C`, scalar fallback) + 4-wide batched GEMM prefill + Rayon work-stealing | `CpuBackend` |
| `forge-backend-cuda` | Zero-bloat `libcuda.so.1` driver loader + embedded PTX (`sm_80`–`sm_120+`) + GDDR7 VRAM weight cache + full GPU-resident Attention & DeltaNet SSM kernels | `CudaBackend`, `CudaProbe` |
| `forge-backend-vulkan` | Cross-vendor Vulkan `/dev/dri` hardware probe & SPIR-V backend crate | `VulkanProbe` |
| `forge-model` | Modular Transformer & Hybrid SSM runtime (Llama 2/3, Qwen2/2.5, Qwen3, Qwen3.5 Gated DeltaNet, Mistral, Gemma, Phi-3), GPU-resident runtime (`gpu_runtime.rs`), automatic KV+SSM prefix caching, O(N) Top-K/Top-P Sampler | `ModelConfig`, `TransformerModel`, `ModelSessionCache`, `Sampler` |
| `forge-hub` | Async resumable model puller: Ollama OCI Registry (`registry.ollama.ai`) + Hugging Face Hub API + SQLite WAL catalog + SHA256 content-addressed blob store | `ModelHub`, `OllamaRegistryClient`, `HfHubClient` |
| `forge-server` | Axum HTTP/SSE/WS server on `:8205`: OpenAI `/v1/*`, Ollama `/api/*`, telemetry `/api/telemetry`, embedded zero-CDN Web UI | `ServerConfig`, `AppState` |
| `forge-cli` | Unified `forge` CLI binary: `pull`, `run`, `serve`, `list`, `rm`, `info`, `convert`, `quantize`, `bench` | `Cli`, subcommands |

---

## 4. Performance & Memory Architecture
1. **Zero-Copy Weights**: GGUF tensor data sections are 32-byte aligned (or custom `general.alignment`) and mapped directly via `mmap` with `MADV_SEQUENTIAL` during load / `MADV_WILLNEED` for active layers.
2. **Zero-Allocation Decode Loop**: `ScratchArena` pre-allocates a single 64-byte-aligned slab for `q`, `k`, `v`, `attn_out`, `ffn_gate`, `ffn_up`, `ffn_down`, and `logits`. Every token step resets the arena pointer in `O(1)`.
3. **Quantized Compute Fusion**: Never dequantize an entire weight matrix to `F32` in RAM/VRAM. Dequantize on-the-fly in registers (SIMD registers on CPU, warp registers on CUDA/Vulkan) inside the dot-product inner loop (`vec_dot_q4_k_q8_k`, `vec_dot_q4_0_q8_0`).
4. **Paged KV Cache**: Block-based KV cache (`page_size = 16` tokens) supporting `F16` and `Q8_0` quantized KV cache to double context length on 16GB VRAM.
5. **Hybrid Layer Offloading**: Clean split between GPU layers (`n_gpu_layers`) and CPU layers via `DeviceBuffer` staging with pinned host memory (`cuMemHostAlloc`) for zero-stall transfers.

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
- `tools/forge_dev.py`: Single-command architectural validator, workspace summarizer, and pre-flight QA gate.
- `tools/gguf_fixture_gen.py`: Generates deterministic tiny GGUF v3 binary fixtures (with known weights and golden math outputs) for millisecond unit and cross-backend parity tests.
- `tools/perf_harness.py`: Records `prefill tok/s`, `decode tok/s`, `TTFT`, `VRAM MB`, and `effective GB/s` in SQLite WAL and flags regressions `>3%`.
