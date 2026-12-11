//! Hardware abstraction layer: ComputeBackend trait and backend capabilities.

use nk_core::{Result, TensorView};

#[derive(Debug, Clone)]
pub struct BackendInfo {
    pub name: &'static str,
    pub device: String,
    pub simd_isa: &'static str,
    pub threads: usize,
}

#[derive(Debug, Clone, Copy)]
pub struct RopeParams {
    pub n_heads: usize,
    pub head_dim: usize,
    pub rot_dim: usize,
    pub pos: usize,
    pub freq_base: f32,
    pub neox: bool,
    /// YaRN context extension factor (`> 1.0` enables YaRN NTK-by-parts scaling; `1.0` = standard RoPE).
    pub yarn_factor: f32,
    /// Original pretraining context length for YaRN and Mistral-3 / Llama-4 dynamic Q scaling (e.g. `8192`).
    pub yarn_orig_ctx: usize,
    /// YaRN high-frequency boundary (`beta_fast`, default `32.0`).
    pub yarn_beta_fast: f32,
    /// YaRN low-frequency boundary (`beta_slow`, default `1.0`).
    pub yarn_beta_slow: f32,
    /// Mistral-3 / Llama-4 dynamic Q attention temperature scale (`0.0` = disabled; `0.1` for Devstral-2, Q only).
    pub attn_temp_scale: f32,
}

/// Opaque device buffer handle (CUDA `CUdeviceptr` or Vulkan buffer ID) for zero-PCIe GPU-resident execution.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct DeviceBuf(pub u64);

impl DeviceBuf {
    pub const NULL: Self = Self(0);

    #[inline]
    pub fn offset_f32(self, float_offset: usize) -> Self {
        Self(self.0 + (float_offset * std::mem::size_of::<f32>()) as u64)
    }

    #[inline]
    pub fn offset_bytes(self, byte_offset: usize) -> Self {
        Self(self.0 + byte_offset as u64)
    }
}

/// Opaque page-locked (pinned) host memory handle for peak-bandwidth async PCIe DMA streaming.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PinnedBuf(pub usize);

impl PinnedBuf {
    pub const NULL: Self = Self(0);
}

/// Opaque instantiated GPU execution graph handle (`CUgraphExec`) for 1-call single-token decode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct GpuGraph(pub u64);

#[derive(Debug, Clone, Copy)]
pub struct GpuAttnParams {
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub start_pos: usize,
    pub batch: usize,
}

#[derive(Debug, Clone, Copy)]
pub struct GpuDeltaNetParams {
    pub qkv_dim: usize,
    pub qkv_stride: usize,
    pub z_stride: usize,
    pub ba_stride: usize,
    pub conv_k: usize,
    pub n_k_heads: usize,
    pub n_v_heads: usize,
    pub d_state: usize,
    pub batch: usize,
    pub eps: f32,
    pub skip_out_f32: bool,
    /// When `true` (Qwen4Exp), uses `sigmoid(z)` output gate instead of `silu(z)` (Qwen3.5).
    pub sigmoid_gate: bool,
}

/// Optional GPU-resident execution extension implemented by CUDA (and future Vulkan) backends.
/// Supports:
/// - Auto VRAM budgeting (`vram_info`)
/// - Hadamard-Rotated `Q8_0` KV Cache + Tiled FlashAttention (`gpu_attn_gqa_q8`)
/// - Dual-stream async ping-pong layer streaming over PCIe (`copy_stream` overlapped with `compute_stream`)
pub trait GpuBackend: Send + Sync {
    /// Returns whether this GPU backend supports `dtype` in `gpu_matvec_raw`.
    fn supports_dtype(&self, dt: nk_core::DType) -> bool {
        matches!(
            dt,
            nk_core::DType::F32
                | nk_core::DType::F16
                | nk_core::DType::Q8_0
                | nk_core::DType::Q4_0
                | nk_core::DType::Q5_0
                | nk_core::DType::Q3K
                | nk_core::DType::Q4K
                | nk_core::DType::Q5K
                | nk_core::DType::Q6K
        )
    }

    /// Returns `(free_vram_bytes, total_vram_bytes)`.
    fn vram_info(&self) -> Result<(usize, usize)>;

    fn alloc_f32(&self, len: usize) -> Result<DeviceBuf>;
    fn alloc_bytes(&self, bytes: usize) -> Result<DeviceBuf>;
    fn free_buf(&self, buf: DeviceBuf) -> Result<()>;
    fn zero_f32(&self, buf: DeviceBuf, len: usize) -> Result<()>;
    fn zero_bytes(&self, buf: DeviceBuf, bytes: usize) -> Result<()>;
    fn upload_f32(&self, dst: DeviceBuf, src: &[f32]) -> Result<()>;
    /// Async-upload single-token decode activation (`batch == 1`) via a dedicated pinned staging buffer.
    /// Safe ONLY when the stream synchronizes before the next decode token (e.g. `gpu_argmax_read` / `download_f32`).
    fn upload_decode_x_async(&self, dst: DeviceBuf, src: &[f32]) -> Result<()> {
        self.upload_f32(dst, src)
    }
    fn upload_bytes(&self, dst: DeviceBuf, src: &[u8]) -> Result<()>;
    /// High-throughput pipelined pinned-staging upload for large host->VRAM weight transfers (`> 1 MiB`).
    fn upload_bytes_fast(&self, dst: DeviceBuf, src: &[u8]) -> Result<()> {
        self.upload_bytes(dst, src)
    }
    fn download_f32(&self, src: DeviceBuf, dst: &mut [f32]) -> Result<()>;
    fn download_bytes(&self, _src: DeviceBuf, _dst: &mut [u8]) -> Result<()> {
        Err(nk_core::NkError::Backend("download_bytes not supported".into()))
    }
    fn copy_d2d_f32(
        &self,
        dst: DeviceBuf,
        dst_off: usize,
        src: DeviceBuf,
        src_off: usize,
        len: usize,
    ) -> Result<()>;
    fn copy_d2d_bytes(
        &self,
        dst: DeviceBuf,
        dst_off: usize,
        src: DeviceBuf,
        src_off: usize,
        bytes: usize,
    ) -> Result<()>;

    /// Allocate page-locked host RAM and copy `src` into it for max PCIe Gen 4/5 DMA bandwidth.
    fn alloc_pinned_from(&self, src: &[u8]) -> Result<PinnedBuf>;
    fn free_pinned(&self, buf: PinnedBuf) -> Result<()>;

    /// Dual-stream ping-pong DMA helpers (`slot` in `0..2`):
    /// - `stream_prefetch_slot`: async HtoD on `copy_stream` after waiting for `compute_done[slot]`
    /// - `stream_wait_slot`: `compute_stream` waits on `copy_done[slot]` (pure GPU sync, zero CPU stall)
    /// - `stream_release_slot`: `compute_stream` records `compute_done[slot]`
    fn stream_prefetch_slot(
        &self,
        slot: usize,
        dst_slot: DeviceBuf,
        src_pinned: PinnedBuf,
        bytes: usize,
    ) -> Result<()>;
    fn stream_wait_slot(&self, slot: usize) -> Result<()>;
    fn stream_release_slot(&self, slot: usize) -> Result<()>;

    /// Upload a quantized weight tensor to an owned Tier-0 VRAM buffer (caller frees via `free_buf`).
    fn alloc_weight(&self, weight: &TensorView<'_>) -> Result<DeviceBuf>;

    /// Async GPU-resident matvec using an explicit VRAM weight buffer (Tier-0 owned or Tier-1 ping-pong).
    #[allow(clippy::too_many_arguments)]
    fn gpu_matvec_raw(
        &self,
        d_weight: DeviceBuf,
        dtype: nk_core::DType,
        rows: usize,
        cols: usize,
        x: DeviceBuf,
        out: DeviceBuf,
        batch: usize,
    ) -> Result<()>;

    fn gpu_rmsnorm(
        &self,
        x: DeviceBuf,
        weight: DeviceBuf,
        out: DeviceBuf,
        rows: usize,
        dim: usize,
        eps: f32,
    ) -> Result<()>;

    fn gpu_qk_norm(
        &self,
        x: DeviceBuf,
        weight: DeviceBuf,
        total_heads: usize,
        head_dim: usize,
        eps: f32,
    ) -> Result<()>;

    fn gpu_add_inplace(&self, a: DeviceBuf, b: DeviceBuf, len: usize) -> Result<()>;
    fn gpu_add_bias(&self, x: DeviceBuf, bias: DeviceBuf, rows: usize, dim: usize) -> Result<()>;
    fn gpu_silu_mul(&self, gate: DeviceBuf, up: DeviceBuf, len: usize) -> Result<()>;
    fn gpu_gelu_mul(&self, gate: DeviceBuf, up: DeviceBuf, len: usize) -> Result<()>;

    fn gpu_split_gated_q(
        &self,
        q_raw: DeviceBuf,
        q_out: DeviceBuf,
        q_gate: DeviceBuf,
        batch: usize,
        n_heads: usize,
        head_dim: usize,
    ) -> Result<()>;

    fn gpu_rope(&self, vec: DeviceBuf, batch: usize, params: RopeParams) -> Result<()>;

    /// Hadamard-Rotated `Q8_0` KV Cache Append + Tiled FlashAttention (+ optional sigmoid gate).
    #[allow(clippy::too_many_arguments)]
    fn gpu_attn_gqa_q8(
        &self,
        q: DeviceBuf,
        k_in: DeviceBuf,
        v_in: DeviceBuf,
        k_cache_q8: DeviceBuf,
        k_scale: DeviceBuf,
        v_cache_q8: DeviceBuf,
        v_scale: DeviceBuf,
        q_gate: Option<DeviceBuf>,
        out: DeviceBuf,
        params: GpuAttnParams,
    ) -> Result<()>;

    /// SnapKV observation-window attention importance accumulation into `imp_out[0..seq_len]`.
    /// Only invoked in the short window right before KV eviction (0% overhead during normal decode).
    #[allow(clippy::too_many_arguments)]
    fn gpu_kv_score_q8(
        &self,
        q: DeviceBuf,
        k_cache_q8: DeviceBuf,
        k_scale: DeviceBuf,
        imp_out: DeviceBuf,
        params: GpuAttnParams,
    ) -> Result<()>;

    /// Race-free GPU gather compaction for Hadamard-Q8_0 KV layers using `keep_idx: [new_len] i32`.
    #[allow(clippy::too_many_arguments)]
    fn gpu_kv_compact_gather_q8(
        &self,
        k_src: DeviceBuf,
        ks_src: DeviceBuf,
        v_src: DeviceBuf,
        vs_src: DeviceBuf,
        k_dst: DeviceBuf,
        ks_dst: DeviceBuf,
        v_dst: DeviceBuf,
        vs_dst: DeviceBuf,
        keep_idx: DeviceBuf,
        new_len: usize,
        n_kv_heads: usize,
        head_dim: usize,
    ) -> Result<()>;

    #[allow(clippy::too_many_arguments)]
    fn gpu_deltanet_step(
        &self,
        qkv: DeviceBuf,
        z_gate: DeviceBuf,
        beta: DeviceBuf,
        alpha: DeviceBuf,
        conv1d_w: DeviceBuf,
        ssm_a: DeviceBuf,
        dt_bias: DeviceBuf,
        ssm_norm: DeviceBuf,
        conv_hist: DeviceBuf,
        conv_scratch: DeviceBuf,
        state: DeviceBuf,
        out: DeviceBuf,
        params: GpuDeltaNetParams,
    ) -> Result<()>;

    /// Returns true if the GPU backend supports CUDA Graph capture & replay for 1-call decode.
    fn supports_cuda_graphs(&self) -> bool {
        false
    }
    /// Pre-allocate scratch buffers (`d_x_q8`, `d_splitk`, `d_pos`) before starting graph capture.
    fn graph_prepare_scratch(&self, _max_cols: usize, _n_heads: usize, _head_dim: usize) -> Result<()> {
        Ok(())
    }
    /// Async-upload `[kv_pos: i32, rope_pos: i32]` into device-resident position buffer before graph replay.
    fn graph_set_dev_pos(&self, _kv_pos: usize, _rope_pos: usize) -> Result<()> {
        Err(nk_core::NkError::Backend("CUDA graphs not supported".into()))
    }
    /// Begin capturing kernels on `compute_stream` into a CUDA graph (reading positions from `d_pos`).
    fn graph_begin_capture(&self) -> Result<()> {
        Err(nk_core::NkError::Backend("CUDA graphs not supported".into()))
    }
    /// Finish capturing and instantiate an executable `GpuGraph`.
    fn graph_end_capture(&self) -> Result<GpuGraph> {
        Err(nk_core::NkError::Backend("CUDA graphs not supported".into()))
    }
    /// Launch a previously captured `GpuGraph` in a single driver call.
    fn graph_launch(&self, _graph: GpuGraph) -> Result<()> {
        Err(nk_core::NkError::Backend("CUDA graphs not supported".into()))
    }
    /// Destroy a captured `GpuGraph`.
    fn graph_destroy(&self, _graph: GpuGraph) -> Result<()> {
        Ok(())
    }

    /// Fused `x += resid` (if Some) + `RMSNorm(x, weight)` + `BlockQ8_1` quantize for `batch == 1`.
    /// When `write_f32` is `false`, skips writing `out_f32` to VRAM while still caching `BlockQ8_1` under `out_f32`!
    /// Returns `Ok(true)` if executed (populating backend's Q8_1 cache for `out_f32`).
    #[allow(clippy::too_many_arguments)]
    fn gpu_add_rmsnorm_q8_1(
        &self,
        _x: DeviceBuf,
        _resid: Option<DeviceBuf>,
        _weight: DeviceBuf,
        _out_f32: DeviceBuf,
        _dim: usize,
        _eps: f32,
        _write_f32: bool,
    ) -> Result<bool> {
        Ok(false)
    }

    /// Fused `x += resid` (if Some) + `RMSNorm(x, weight)` + `BlockQ8_K` quantize for MMQ prefill (`batch >= 4`).
    /// When `write_f32` is `false`, skips writing `out_f32` to VRAM while still caching `BlockQ8_K` under `(out_f32, batch, dim)`!
    /// Returns `Ok(true)` if executed.
    #[allow(clippy::too_many_arguments)]
    fn gpu_add_rmsnorm_q8_k(
        &self,
        _x: DeviceBuf,
        _resid: Option<DeviceBuf>,
        _weight: DeviceBuf,
        _out_f32: DeviceBuf,
        _batch: usize,
        _dim: usize,
        _eps: f32,
        _write_f32: bool,
    ) -> Result<bool> {
        Ok(false)
    }

    /// Fused `SiLU(gate) * up -> BlockQ8_1` quantize for `batch == 1` (skips writing `gate` to VRAM!).
    /// Returns `Ok(true)` if executed (populating backend's Q8_1 cache keyed to `gate`).
    fn gpu_silu_mul_q8_1(&self, _gate: DeviceBuf, _up: DeviceBuf, _len: usize) -> Result<bool> {
        Ok(false)
    }

    /// Fused `SiLU(gate) * up -> BlockQ8_K` quantize for MMQ prefill (`batch >= 4`, skips writing/reading `gate`!).
    /// Returns `Ok(true)` if executed (populating backend's Q8_K cache keyed to `(gate, batch, hidden_dim)`).
    fn gpu_silu_mul_q8_k(
        &self,
        _gate: DeviceBuf,
        _up: DeviceBuf,
        _batch: usize,
        _hidden_dim: usize,
    ) -> Result<bool> {
        Ok(false)
    }

    /// Fused Q + K RoPE in a single kernel launch. Returns `Ok(true)` if executed.
    fn gpu_rope_qk(
        &self,
        _q: DeviceBuf,
        _k: DeviceBuf,
        _batch: usize,
        _n_q_heads: usize,
        _n_kv_heads: usize,
        _q_params: RopeParams,
    ) -> Result<bool> {
        Ok(false)
    }

    /// Record 2-stage deterministic GPU argmax over `logits[0..len]` on `compute_stream` (graph-safe).
    fn gpu_argmax_record(&self, _logits: DeviceBuf, _len: usize) -> Result<bool> {
        Ok(false)
    }

    /// Fused dual matrix-vector multiply sharing `x` for paired projections
    /// (`w_gate+w_up`, `attn_qkv+attn_gate`, `wk+wv`, `ssm_beta+ssm_alpha`).
    #[allow(clippy::too_many_arguments)]
    fn gpu_matvec_dual_raw(
        &self,
        d_w1: DeviceBuf,
        d_w2: DeviceBuf,
        dtype: nk_core::DType,
        rows1: usize,
        rows2: usize,
        cols: usize,
        x: DeviceBuf,
        out1: DeviceBuf,
        out2: DeviceBuf,
        batch: usize,
    ) -> Result<()> {
        self.gpu_matvec_raw(d_w1, dtype, rows1, cols, x, out1, batch)?;
        self.gpu_matvec_raw(d_w2, dtype, rows2, cols, x, out2, batch)
    }

    /// Synchronize compute stream (used only when diagnostic stage profiling is enabled).
    fn sync_compute(&self) -> Result<()> {
        Ok(())
    }

    /// Read the single `u32` token ID written by `gpu_argmax_record` (4-byte DtoH + sync).
    fn gpu_argmax_read(&self) -> Result<u32> {
        Err(nk_core::NkError::Backend("GPU argmax not supported".into()))
    }

    // ------------------------------------------------------------------------
    // Qwen4Exp (Hyper-Connections, PLE Engram, Sparse Q4_K MoE, QSA Indexer)
    // ------------------------------------------------------------------------

    /// Grouped RMSNorm over `hc` parallel residual streams: `x/out` `[batch, hc, dim]`, `w` `[hc, dim]`.
    #[allow(clippy::too_many_arguments)]
    fn gpu_hc_grouped_rmsnorm(
        &self,
        _x: DeviceBuf,
        _w: DeviceBuf,
        _out: DeviceBuf,
        _batch: usize,
        _hc: usize,
        _dim: usize,
        _eps: f32,
    ) -> Result<()> {
        Err(nk_core::NkError::Backend("gpu_hc_grouped_rmsnorm not supported".into()))
    }

    /// Scale by `1/hc`, split `lo_inject [batch, hc_lr (+ hc)]` into `lo = silu(lo_part * 1/hc)` and optional `inject = inj_part * 1/hc`.
    #[allow(clippy::too_many_arguments)]
    fn gpu_hc_scale_silu_split(
        &self,
        _lo_inject: DeviceBuf,
        _lo_out: DeviceBuf,
        _inject_out: Option<DeviceBuf>,
        _batch: usize,
        _hc_lr: usize,
        _hc: usize,
    ) -> Result<()> {
        Err(nk_core::NkError::Backend("gpu_hc_scale_silu_split not supported".into()))
    }

    /// Fused HC pre-mix: `out[t, d] = (1/hc) * sum_c xn[t, c, d] * sigmoid(gate[t, c, d])`.
    #[allow(clippy::too_many_arguments)]
    fn gpu_hc_pre_gated(
        &self,
        _xn: DeviceBuf,
        _gate: DeviceBuf,
        _out: DeviceBuf,
        _batch: usize,
        _hc: usize,
        _dim: usize,
    ) -> Result<()> {
        Err(nk_core::NkError::Backend("gpu_hc_pre_gated not supported".into()))
    }

    /// Fused decode (`batch == 1`) BF16 `hc_up` projection + `hc_pre_gated` collapse (eliminates `d_gate_hc` traffic!).
    #[allow(clippy::too_many_arguments)]
    fn gpu_hc_up_pre_gated_bf16_m1(
        &self,
        _w_up_bf16: DeviceBuf,
        _lo: DeviceBuf,
        _xn: DeviceBuf,
        _out: DeviceBuf,
        _hc: usize,
        _dim: usize,
        _hc_lr: usize,
    ) -> Result<bool> {
        Ok(false)
    }

    /// Fused HC post-combine: `res_hc[t, c, d] += block_out[t, d] * (2 * sigmoid(inject[t, c]))`.
    #[allow(clippy::too_many_arguments)]
    fn gpu_hc_post_combine(
        &self,
        _res_hc: DeviceBuf,
        _block_out: DeviceBuf,
        _inject: DeviceBuf,
        _batch: usize,
        _hc: usize,
        _dim: usize,
    ) -> Result<()> {
        Err(nk_core::NkError::Backend("gpu_hc_post_combine not supported".into()))
    }

    /// Fused PLE key/query grouped RMSNorm + signed-sqrt gate + broadcast value + grouped `ple_norm_conv`.
    #[allow(clippy::too_many_arguments)]
    fn gpu_ple_gate_value_norm(
        &self,
        _key: DeviceBuf,
        _res_hc: DeviceBuf,
        _value: DeviceBuf,
        _norm_key: DeviceBuf,
        _norm_query: DeviceBuf,
        _norm_conv: DeviceBuf,
        _gated_out: DeviceBuf,
        _conv_in: DeviceBuf,
        _batch: usize,
        _hc: usize,
        _dim: usize,
        _eps: f32,
    ) -> Result<()> {
        Err(nk_core::NkError::Backend("gpu_ple_gate_value_norm not supported".into()))
    }

    /// Fused PLE dilated causal depthwise BF16 conv1d + SiLU + `res_hc += gated + conv_out` + history update.
    #[allow(clippy::too_many_arguments)]
    fn gpu_ple_dilated_conv_silu_add(
        &self,
        _conv_in: DeviceBuf,
        _gated: DeviceBuf,
        _conv_w_bf16: DeviceBuf,
        _hist: DeviceBuf,
        _res_hc: DeviceBuf,
        _batch: usize,
        _hc_dim: usize,
        _kern: usize,
        _dil: usize,
    ) -> Result<()> {
        Err(nk_core::NkError::Backend("gpu_ple_dilated_conv_silu_add not supported".into()))
    }

    /// MoE router: softmax over `n_exp` logits -> deterministic top-`k` -> renormalize to 1.0 (* `weights_scale`).
    #[allow(clippy::too_many_arguments)]
    fn gpu_moe_router_topk_softmax(
        &self,
        _logits: DeviceBuf,
        _top_idx: DeviceBuf,
        _top_w: DeviceBuf,
        _batch: usize,
        _n_exp: usize,
        _k: usize,
        _weights_scale: f32,
    ) -> Result<()> {
        Err(nk_core::NkError::Backend("gpu_moe_router_topk_softmax not supported".into()))
    }

    /// Returns `true` if this GPU backend supports native Tier-0 VRAM MoE FFN for `(gate_dt, up_dt, down_dt)`.
    fn supports_moe_dtypes(&self, gate_dt: nk_core::DType, up_dt: nk_core::DType, down_dt: nk_core::DType) -> bool {
        gate_dt == nk_core::DType::Q4K && up_dt == nk_core::DType::Q4K && down_dt == nk_core::DType::Q4K
    }

    /// GPU-resident Sparse Mixed-Quant MoE FFN (`gate + up -> silu*mul -> down -> weighted sum`).
    #[allow(clippy::too_many_arguments)]
    fn gpu_moe_ffn(
        &self,
        gate_dt: nk_core::DType,
        up_dt: nk_core::DType,
        down_dt: nk_core::DType,
        w_gate: DeviceBuf,
        w_up: DeviceBuf,
        w_down: DeviceBuf,
        x: DeviceBuf,
        top_idx: DeviceBuf,
        top_w: DeviceBuf,
        out: DeviceBuf,
        batch: usize,
        n_exp: usize,
        k: usize,
        exp_ff: usize,
        dim: usize,
    ) -> Result<()> {
        if gate_dt == nk_core::DType::Q4K && up_dt == nk_core::DType::Q4K && down_dt == nk_core::DType::Q4K {
            return self.gpu_moe_q4_k_ffn(w_gate, w_up, w_down, x, top_idx, top_w, out, batch, n_exp, k, exp_ff, dim);
        }
        Err(nk_core::NkError::Backend(format!(
            "gpu_moe_ffn not supported for ({gate_dt:?}, {up_dt:?}, {down_dt:?})"
        )))
    }

    /// GPU-resident Sparse Q4_K MoE FFN (`gate + up -> silu*mul -> down -> weighted sum`).
    #[allow(clippy::too_many_arguments)]
    fn gpu_moe_q4_k_ffn(
        &self,
        _w_gate: DeviceBuf,
        _w_up: DeviceBuf,
        _w_down: DeviceBuf,
        _x: DeviceBuf,
        _top_idx: DeviceBuf,
        _top_w: DeviceBuf,
        _out: DeviceBuf,
        _batch: usize,
        _n_exp: usize,
        _k: usize,
        _exp_ff: usize,
        _dim: usize,
    ) -> Result<()> {
        Err(nk_core::NkError::Backend("gpu_moe_q4_k_ffn not supported".into()))
    }

    /// Shared expert scalar sigmoid gate + add: `moe_out[t, d] += sigmoid(dot(gate_w, x_in[t])) * shexp_out[t, d]`.
    #[allow(clippy::too_many_arguments)]
    fn gpu_shared_expert_gate_add(
        &self,
        _x_in: DeviceBuf,
        _gate_w: DeviceBuf,
        _shexp_out: DeviceBuf,
        _moe_out: DeviceBuf,
        _batch: usize,
        _dim: usize,
    ) -> Result<()> {
        Err(nk_core::NkError::Backend("gpu_shared_expert_gate_add not supported".into()))
    }

    /// Append raw QSA indexer keys `[batch, idx_dim]` and update pooled+normed+RoPE'd keys for completed blocks.
    #[allow(clippy::too_many_arguments)]
    fn gpu_qsa_kpool_append(
        &self,
        _k_raw: DeviceBuf,
        _idx_k_raw_cache: DeviceBuf,
        _idx_k_pooled_cache: DeviceBuf,
        _k_norm: DeviceBuf,
        _start_pos: usize,
        _batch: usize,
        _idx_dim: usize,
        _kpool: usize,
        _rot_dim: usize,
        _freq_base: f32,
        _eps: f32,
    ) -> Result<()> {
        Err(nk_core::NkError::Backend("gpu_qsa_kpool_append not supported".into()))
    }

    /// Sparse QSA attention (`seq_len > top_k`): select top-`top_k/kpool` blocks + tail and run Hadamard-Q8_0 GQA!
    #[allow(clippy::too_many_arguments)]
    fn gpu_qsa_select_and_attn(
        &self,
        _q: DeviceBuf,
        _k_in: DeviceBuf,
        _v_in: DeviceBuf,
        _k_cache_q8: DeviceBuf,
        _k_scale: DeviceBuf,
        _v_cache_q8: DeviceBuf,
        _v_scale: DeviceBuf,
        _q_gate: Option<DeviceBuf>,
        _q_idx: DeviceBuf,
        _idx_k_pooled_cache: DeviceBuf,
        _out: DeviceBuf,
        _params: GpuAttnParams,
        _idx_n_heads: usize,
        _idx_dim: usize,
        _kpool: usize,
        _top_k: usize,
    ) -> Result<()> {
        Err(nk_core::NkError::Backend("gpu_qsa_select_and_attn not supported".into()))
    }
}

/// Core compute backend trait implemented by CPU SIMD, CUDA (sm_120), and Vulkan SPIR-V backends.
pub trait ComputeBackend: Send + Sync + std::fmt::Debug {
    fn info(&self) -> BackendInfo;

    /// Optional GPU-resident execution interface (returns `Some` on CUDA/Vulkan backends).
    fn as_gpu(&self) -> Option<&dyn GpuBackend> {
        None
    }

    /// Matrix-vector multiply: `out[r] = dot(weight.row(r), x)` for `r in 0..weight.rows()`.
    fn matvec(&self, weight: &TensorView<'_>, x: &[f32], out: &mut [f32]) -> Result<()>;

    /// Batched matrix-vector multiply (GEMM) for prompt prefill:
    /// `x` has layout `[batch, cols]` and `out` has layout `[batch, rows]`.
    /// Default falls back to per-token `matvec`; CPU/GPU backends override with cache-blocked GEMM.
    fn matvec_batch(
        &self,
        weight: &TensorView<'_>,
        x: &[f32],
        out: &mut [f32],
        batch: usize,
    ) -> Result<()> {
        let rows = weight.rows();
        let cols = weight.cols();
        for t in 0..batch {
            self.matvec(
                weight,
                &x[t * cols..(t + 1) * cols],
                &mut out[t * rows..(t + 1) * rows],
            )?;
        }
        Ok(())
    }

    /// Fused dual matrix-vector multiply sharing the same input vector `x` in a single parallel dispatch.
    fn matvec_dual(
        &self,
        w1: &TensorView<'_>,
        w2: &TensorView<'_>,
        x: &[f32],
        out1: &mut [f32],
        out2: &mut [f32],
    ) -> Result<()> {
        self.matvec(w1, x, out1)?;
        self.matvec(w2, x, out2)
    }

    /// RMSNorm: `out[i] = (x[i] / sqrt(mean(x^2) + eps)) * weight[i]`.
    fn rmsnorm(&self, x: &[f32], weight: &[f32], eps: f32, out: &mut [f32]);

    /// Rotary Position Embedding applied in-place to `n_heads` heads of size `head_dim`.
    /// When `neox == false`, pairs are interleaved `(2i, 2i+1)` (Llama);
    /// when `neox == true`, pairs are split-half `(i, i + head_dim/2)` (Qwen2 / GPT-NeoX).
    fn rope(&self, vec: &mut [f32], params: RopeParams);

    /// Fused SiLU(gate) * up in-place into `gate`.
    fn silu_mul(&self, gate: &mut [f32], up: &[f32]);

    /// Fused GELU(tanh approx)(gate) * up in-place into `gate`.
    fn gelu_mul(&self, gate: &mut [f32], up: &[f32]);

    /// Numerically stable in-place softmax.
    fn softmax(&self, x: &mut [f32]);

    /// Embedding table lookup (dequantizes row `token_id` into `out`).
    fn embed_lookup(&self, embd: &TensorView<'_>, token_id: usize, out: &mut [f32]) -> Result<()>;
}
