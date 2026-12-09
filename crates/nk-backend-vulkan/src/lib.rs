//! Cross-vendor Vulkan/SPIR-V compute shader backend for Intel, AMD, NVIDIA, and Lavapipe GPUs.
//!
//! Architecture:
//! - Zero link-time SDK dependencies: dynamically loads `libvulkan.so.1` (`vk_ffi.rs`).
//! - Embedded pre-compiled SPIR-V 1.2 compute shaders (`shaders/spv/*.spv`).
//! - Virtual-address `DeviceBuf` table (`vk_mem.rs`) supporting arbitrary `.offset_f32`/`.offset_bytes`.
//! - Single-submit batched command buffer recorder (`vk_pipelines.rs`) — records an entire
//!   multi-layer forward pass into ONE `vkQueueSubmit` with zero per-op driver stalls.

#![deny(unsafe_op_in_unsafe_fn)]

mod vk_ffi;
mod vk_mem;
mod vk_pipelines;

use std::fmt;
use std::path::Path;
use std::sync::Mutex;

use nk_backend::{
    BackendInfo, ComputeBackend, DeviceBuf, GpuAttnParams, GpuBackend, GpuDeltaNetParams,
    PinnedBuf, RopeParams,
};
use nk_core::{DType, NkError, Result, TensorView, quant};

use crate::vk_mem::{VkContext, VkMemTable};
use crate::vk_pipelines::VkComputeEngine;

pub const CRATE_NAME: &str = "nk-backend-vulkan";

// Embedded validated SPIR-V shaders (compiled via `shaders/compile_shaders.sh` in Docker)
const SPV_RMSNORM: &[u8] = include_bytes!("../shaders/spv/rmsnorm.spv");
const SPV_QK_NORM: &[u8] = include_bytes!("../shaders/spv/qk_norm.spv");
const SPV_ELEMWISE: &[u8] = include_bytes!("../shaders/spv/elemwise.spv");
const SPV_ROPE: &[u8] = include_bytes!("../shaders/spv/rope.spv");
const SPV_ARGMAX: &[u8] = include_bytes!("../shaders/spv/argmax.spv");
const SPV_GEMV_F32: &[u8] = include_bytes!("../shaders/spv/gemv_f32.spv");
const SPV_GEMV_F16: &[u8] = include_bytes!("../shaders/spv/gemv_f16.spv");
const SPV_GEMV_BF16: &[u8] = include_bytes!("../shaders/spv/gemv_bf16.spv");
const SPV_GEMM_F16_TILED: &[u8] = include_bytes!("../shaders/spv/gemm_f16_tiled.spv");
const SPV_GEMV_Q4_0: &[u8] = include_bytes!("../shaders/spv/gemv_q4_0.spv");
const SPV_GEMM_Q4_0_TILED: &[u8] = include_bytes!("../shaders/spv/gemm_q4_0_tiled.spv");
const SPV_GEMV_Q5_0: &[u8] = include_bytes!("../shaders/spv/gemv_q5_0.spv");
const SPV_GEMM_Q5_0_TILED: &[u8] = include_bytes!("../shaders/spv/gemm_q5_0_tiled.spv");
const SPV_GEMV_Q8_0: &[u8] = include_bytes!("../shaders/spv/gemv_q8_0.spv");
const SPV_GEMM_Q8_0_TILED: &[u8] = include_bytes!("../shaders/spv/gemm_q8_0_tiled.spv");
const SPV_GEMV_Q4_K: &[u8] = include_bytes!("../shaders/spv/gemv_q4_k.spv");
const SPV_GEMM_Q4_K_TILED: &[u8] = include_bytes!("../shaders/spv/gemm_q4_k_tiled.spv");
const SPV_GEMV_Q6_K: &[u8] = include_bytes!("../shaders/spv/gemv_q6_k.spv");
const SPV_GEMM_Q6_K_TILED: &[u8] = include_bytes!("../shaders/spv/gemm_q6_k_tiled.spv");
const SPV_GEMV_Q5_K: &[u8] = include_bytes!("../shaders/spv/gemv_q5_k.spv");
const SPV_GEMV_Q3_K: &[u8] = include_bytes!("../shaders/spv/gemv_q3_k.spv");
const SPV_GEMM_Q3_K_TILED: &[u8] = include_bytes!("../shaders/spv/gemm_q3_k_tiled.spv");
const SPV_KV_APPEND_Q8: &[u8] = include_bytes!("../shaders/spv/kv_append_q8.spv");
const SPV_ATTN_GQA_Q8: &[u8] = include_bytes!("../shaders/spv/attn_gqa_q8.spv");
const SPV_KV_COMPACT: &[u8] = include_bytes!("../shaders/spv/kv_compact.spv");
const SPV_DELTANET: &[u8] = include_bytes!("../shaders/spv/deltanet_step.spv");
const SPV_QWEN4_HC: &[u8] = include_bytes!("../shaders/spv/qwen4_hc.spv");
const SPV_QWEN4_PLE: &[u8] = include_bytes!("../shaders/spv/qwen4_ple.spv");
const SPV_QWEN4_MOE_ROUTER: &[u8] = include_bytes!("../shaders/spv/qwen4_moe_router.spv");
const SPV_QWEN4_MOE_Q4K: &[u8] = include_bytes!("../shaders/spv/qwen4_moe_q4k.spv");
const SPV_QWEN4_QSA: &[u8] = include_bytes!("../shaders/spv/qwen4_qsa.spv");

#[derive(Debug, Clone)]
pub struct VulkanProbe {
    pub dri_render_present: bool,
    pub loader_present: bool,
    pub ready_for_kernels: bool,
    pub detail: String,
}

/// Probe whether a DRM/DRI render node (`/dev/dri/renderD128`) and Vulkan loader (`libvulkan.so.1`)
/// are visible inside the current runtime/container.
pub fn probe() -> VulkanProbe {
    let dri_render_present = Path::new("/dev/dri/renderD128").exists();
    let loader_present = [
        "/usr/lib/x86_64-linux-gnu/libvulkan.so.1",
        "/usr/lib/aarch64-linux-gnu/libvulkan.so.1",
        "/usr/lib/libvulkan.so.1",
    ]
    .iter()
    .any(|p| Path::new(p).exists());

    let detail = if let Ok(ctx) = VkContext::new(true) {
        format!(
            "Vulkan ready: {} ({}, {} MiB)",
            ctx.device_name,
            if ctx.is_software { "software" } else { "hardware GPU" },
            ctx.total_vram_bytes / (1024 * 1024)
        )
    } else if dri_render_present && loader_present {
        "Vulkan loader + /dev/dri/renderD128 detected".to_owned()
    } else if loader_present {
        "libvulkan.so.1 present, but /dev/dri/renderD128 not passed into container".to_owned()
    } else {
        "No Vulkan device or loader detected".to_owned()
    };

    VulkanProbe {
        dri_render_present,
        loader_present,
        ready_for_kernels: loader_present,
        detail,
    }
}

// ---------------------------------------------------------------------------
// Push-constant structs (exact `std430` / C layout matching GLSL shaders)
// ---------------------------------------------------------------------------

#[repr(C)]
#[derive(Clone, Copy)]
struct PcRmsNorm {
    x_off: u32,
    w_off: u32,
    out_off: u32,
    r_off: u32,
    rows: u32,
    dim: u32,
    eps: f32,
    has_resid: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct PcQkNorm {
    x_off: u32,
    w_off: u32,
    total_heads: u32,
    head_dim: u32,
    eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct PcElemwise {
    a_off: u32,
    b_off: u32,
    c_off: u32,
    n: u32,
    dim: u32,
    op: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct PcRope {
    v_off: u32,
    batch: u32,
    n_heads: u32,
    head_dim: u32,
    rot_dim: u32,
    start_pos: u32,
    freq_base: f32,
    neox: u32,
    yarn_factor: f32,
    yarn_orig_ctx: u32,
    yarn_beta_fast: f32,
    yarn_beta_slow: f32,
    attn_temp_scale: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct PcArgmax {
    logits_off: u32,
    len: u32,
    stage: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct PcGemv {
    w_off: u32,
    x_off: u32,
    out_off: u32,
    rows: u32,
    cols: u32,
    batch: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct PcKvAppend {
    k_in_off: u32,
    v_in_off: u32,
    k_q8_u32_off: u32,
    k_s_off: u32,
    v_q8_u32_off: u32,
    v_s_off: u32,
    n_kv_heads: u32,
    head_dim: u32,
    start_pos: u32,
    batch: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct PcAttnGqa {
    q_off: u32,
    k_q8_u32_off: u32,
    k_s_off: u32,
    v_q8_u32_off: u32,
    v_s_off: u32,
    gate_off: u32,
    out_off: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    start_pos: u32,
    batch: u32,
    has_gate: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct PcKvCompact {
    new_len: u32,
    n_kv_heads: u32,
    head_dim: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct PcDeltaNet {
    qkv_off: u32,
    z_off: u32,
    beta_off: u32,
    alpha_off: u32,
    out_off: u32,
    qkv_dim: u32,
    qkv_stride: u32,
    z_stride: u32,
    ba_stride: u32,
    conv_k: u32,
    n_k_heads: u32,
    n_v_heads: u32,
    d_state: u32,
    batch: u32,
    eps: f32,
    sigmoid_gate: u32,
    stage: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct PcQwen4Hc {
    off0: u32,
    off1: u32,
    off2: u32,
    hc: u32,
    dim: u32,
    hc_lr: u32,
    has_inject: u32,
    fparam: f32,
    stage: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct PcQwen4Ple {
    off0: u32,
    off1: u32,
    off2: u32,
    off3: u32,
    off4: u32,
    off5: u32,
    off6: u32,
    off7: u32,
    hc: u32,
    dim: u32,
    p0: u32,
    p1: u32,
    p2: u32,
    eps: f32,
    stage: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct PcQwen4MoeRouter {
    off0: u32,
    off1: u32,
    off2: u32,
    off3: u32,
    p0: u32,
    p1: u32,
    scale: f32,
    stage: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct PcQwen4MoeQ4k {
    w1_u32_off: u32,
    w2_u32_off: u32,
    x_off: u32,
    idx_off: u32,
    wgt_off: u32,
    out_off: u32,
    exp_ff: u32,
    dim: u32,
    k: u32,
    batch: u32,
    stage: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct PcQwen4Qsa {
    off0: u32,
    off1: u32,
    off2: u32,
    off3: u32,
    off4: u32,
    off5: u32,
    off6: u32,
    off7: u32,
    p0: u32,
    p1: u32,
    p2: u32,
    p3: u32,
    p4: u32,
    p5: u32,
    p6: u32,
    p7: u32,
    f0: f32,
    f1: f32,
    stage: u32,
}

// ---------------------------------------------------------------------------
// VulkanBackend
// ---------------------------------------------------------------------------

struct VulkanState {
    mem: VkMemTable,
    eng: VkComputeEngine,
    dummy_buf: DeviceBuf,
    argmax_vals: DeviceBuf,
    argmax_idxs: DeviceBuf,
    moe_inter: Option<(DeviceBuf, usize)>,
    qsa_scores: Option<(DeviceBuf, usize)>,
    qsa_sel: Option<(DeviceBuf, usize)>,
    decode_staging_dirty: bool,
}

pub struct VulkanBackend {
    ctx: VkContext,
    state: Mutex<VulkanState>,
}

impl fmt::Debug for VulkanBackend {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("VulkanBackend")
            .field("device", &self.ctx.device_name)
            .field("is_software", &self.ctx.is_software)
            .finish()
    }
}

impl VulkanBackend {
    /// Attempt to initialize a hardware Vulkan GPU backend (or software `llvmpipe` if
    /// `NULKAST_VULKAN_ALLOW_SW=1` is set).
    pub fn try_new() -> Result<Self> {
        let allow_sw = std::env::var("NULKAST_VULKAN_ALLOW_SW")
            .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            .unwrap_or(false);
        Self::try_new_with_options(allow_sw)
    }

    /// Initialize Vulkan with explicit control over whether software devices (`llvmpipe`) are allowed.
    pub fn try_new_with_options(allow_software: bool) -> Result<Self> {
        let ctx = VkContext::new(allow_software)?;
        let mut mem = VkMemTable::new();
        let dummy_buf = mem.alloc_device(&ctx, 256)?;
        let (dummy_vk, _, _) = mem.resolve(dummy_buf)?;
        let argmax_vals = mem.alloc_device(&ctx, 256 * 4)?;
        let argmax_idxs = mem.alloc_device(&ctx, 256 * 4)?;

        let mut eng = VkComputeEngine::new(&ctx, dummy_vk)?;
        eng.register_pipeline(&ctx, "rmsnorm", SPV_RMSNORM, 4, std::mem::size_of::<PcRmsNorm>() as u32)?;
        eng.register_pipeline(&ctx, "qk_norm", SPV_QK_NORM, 2, std::mem::size_of::<PcQkNorm>() as u32)?;
        eng.register_pipeline(&ctx, "elemwise", SPV_ELEMWISE, 3, std::mem::size_of::<PcElemwise>() as u32)?;
        eng.register_pipeline(&ctx, "rope", SPV_ROPE, 1, std::mem::size_of::<PcRope>() as u32)?;
        eng.register_pipeline(&ctx, "argmax", SPV_ARGMAX, 3, std::mem::size_of::<PcArgmax>() as u32)?;
        eng.register_pipeline(&ctx, "gemv_f32", SPV_GEMV_F32, 3, std::mem::size_of::<PcGemv>() as u32)?;
        eng.register_pipeline(&ctx, "gemv_f16", SPV_GEMV_F16, 3, std::mem::size_of::<PcGemv>() as u32)?;
        eng.register_pipeline(&ctx, "gemv_bf16", SPV_GEMV_BF16, 3, std::mem::size_of::<PcGemv>() as u32)?;
        eng.register_pipeline(&ctx, "gemm_f16_tiled", SPV_GEMM_F16_TILED, 3, std::mem::size_of::<PcGemv>() as u32)?;
        eng.register_pipeline(&ctx, "gemv_q4_0", SPV_GEMV_Q4_0, 3, std::mem::size_of::<PcGemv>() as u32)?;
        eng.register_pipeline(&ctx, "gemm_q4_0_tiled", SPV_GEMM_Q4_0_TILED, 3, std::mem::size_of::<PcGemv>() as u32)?;
        eng.register_pipeline(&ctx, "gemv_q5_0", SPV_GEMV_Q5_0, 3, std::mem::size_of::<PcGemv>() as u32)?;
        eng.register_pipeline(&ctx, "gemm_q5_0_tiled", SPV_GEMM_Q5_0_TILED, 3, std::mem::size_of::<PcGemv>() as u32)?;
        eng.register_pipeline(&ctx, "gemv_q8_0", SPV_GEMV_Q8_0, 3, std::mem::size_of::<PcGemv>() as u32)?;
        eng.register_pipeline(&ctx, "gemm_q8_0_tiled", SPV_GEMM_Q8_0_TILED, 3, std::mem::size_of::<PcGemv>() as u32)?;
        eng.register_pipeline(&ctx, "gemv_q4_k", SPV_GEMV_Q4_K, 3, std::mem::size_of::<PcGemv>() as u32)?;
        eng.register_pipeline(&ctx, "gemm_q4_k_tiled", SPV_GEMM_Q4_K_TILED, 3, std::mem::size_of::<PcGemv>() as u32)?;
        eng.register_pipeline(&ctx, "gemv_q6_k", SPV_GEMV_Q6_K, 3, std::mem::size_of::<PcGemv>() as u32)?;
        eng.register_pipeline(&ctx, "gemm_q6_k_tiled", SPV_GEMM_Q6_K_TILED, 3, std::mem::size_of::<PcGemv>() as u32)?;
        eng.register_pipeline(&ctx, "gemv_q5_k", SPV_GEMV_Q5_K, 3, std::mem::size_of::<PcGemv>() as u32)?;
        eng.register_pipeline(&ctx, "gemv_q3_k", SPV_GEMV_Q3_K, 3, std::mem::size_of::<PcGemv>() as u32)?;
        eng.register_pipeline(&ctx, "gemm_q3_k_tiled", SPV_GEMM_Q3_K_TILED, 3, std::mem::size_of::<PcGemv>() as u32)?;
        eng.register_pipeline(&ctx, "kv_append_q8", SPV_KV_APPEND_Q8, 6, std::mem::size_of::<PcKvAppend>() as u32)?;
        eng.register_pipeline(&ctx, "attn_gqa_q8", SPV_ATTN_GQA_Q8, 7, std::mem::size_of::<PcAttnGqa>() as u32)?;
        eng.register_pipeline(&ctx, "kv_compact", SPV_KV_COMPACT, 9, std::mem::size_of::<PcKvCompact>() as u32)?;
        eng.register_pipeline(&ctx, "deltanet_step", SPV_DELTANET, 11, std::mem::size_of::<PcDeltaNet>() as u32)?;
        eng.register_pipeline(&ctx, "qwen4_hc", SPV_QWEN4_HC, 3, std::mem::size_of::<PcQwen4Hc>() as u32)?;
        eng.register_pipeline(&ctx, "qwen4_ple", SPV_QWEN4_PLE, 8, std::mem::size_of::<PcQwen4Ple>() as u32)?;
        eng.register_pipeline(&ctx, "qwen4_moe_router", SPV_QWEN4_MOE_ROUTER, 4, std::mem::size_of::<PcQwen4MoeRouter>() as u32)?;
        eng.register_pipeline(&ctx, "qwen4_moe_q4k", SPV_QWEN4_MOE_Q4K, 6, std::mem::size_of::<PcQwen4MoeQ4k>() as u32)?;
        eng.register_pipeline(&ctx, "qwen4_qsa", SPV_QWEN4_QSA, 8, std::mem::size_of::<PcQwen4Qsa>() as u32)?;

        Ok(Self {
            ctx,
            state: Mutex::new(VulkanState {
                mem,
                eng,
                dummy_buf,
                argmax_vals,
                argmax_idxs,
                moe_inter: None,
                qsa_scores: None,
                qsa_sel: None,
                decode_staging_dirty: false,
            }),
        })
    }

    pub fn is_software(&self) -> bool {
        self.ctx.is_software
    }

    fn lock_state(&self) -> Result<std::sync::MutexGuard<'_, VulkanState>> {
        self.state
            .lock()
            .map_err(|_| NkError::Backend("Vulkan state mutex poisoned".into()))
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch_matvec_locked(
        &self,
        st: &mut VulkanState,
        d_weight: DeviceBuf,
        dtype: DType,
        rows: usize,
        cols: usize,
        x: DeviceBuf,
        out: DeviceBuf,
        batch: usize,
        emit_barrier: bool,
    ) -> Result<()> {
        if rows == 0 || cols == 0 || batch == 0 {
            return Ok(());
        }
        let pipe = match dtype {
            DType::F32 => "gemv_f32",
            DType::F16 => "gemv_f16",
            DType::BF16 => "gemv_bf16",
            DType::Q4_0 => "gemv_q4_0",
            DType::Q5_0 => "gemv_q5_0",
            DType::Q8_0 => "gemv_q8_0",
            DType::Q4K => "gemv_q4_k",
            DType::Q6K => "gemv_q6_k",
            DType::Q5K => "gemv_q5_k",
            DType::Q3K => "gemv_q3_k",
            other => {
                return Err(NkError::UnsupportedDType(format!(
                    "Vulkan gpu_matvec_raw unsupported dtype {other:?}"
                )));
            }
        };
        let (w_vk, w_off_b, _) = st.mem.resolve(d_weight)?;
        let (x_vk, x_off_b, _) = st.mem.resolve(x)?;
        let (o_vk, o_off_b, _) = st.mem.resolve(out)?;

        let pc = PcGemv {
            w_off: if dtype == DType::F32 {
                (w_off_b / 4) as u32
            } else {
                w_off_b as u32
            },
            x_off: (x_off_b / 4) as u32,
            out_off: (o_off_b / 4) as u32,
            rows: rows as u32,
            cols: cols as u32,
            batch: batch as u32,
        };
        // Fast path: 64x32 (F16/Q5_0/Q4_K/Q6_K) & 32x32 (Q4_0/Q8_0) shared-memory tiled GEMMs for prompt prefill (`batch >= 8`).
        if batch >= 8 {
            let gx32 = rows.div_ceil(32) as u32;
            let gx64 = rows.div_ceil(64) as u32;
            let gy = batch.div_ceil(32) as u32;
            if dtype == DType::F16 && (w_off_b & 3) == 0 && (cols & 1) == 0 {
                return st.eng.dispatch_ex(&self.ctx, "gemm_f16_tiled", &[w_vk, x_vk, o_vk], &pc, gx64, gy, 1, emit_barrier);
            }
            if dtype == DType::Q4_0 && (cols & 31) == 0 {
                return st.eng.dispatch_ex(&self.ctx, "gemm_q4_0_tiled", &[w_vk, x_vk, o_vk], &pc, gx32, gy, 1, emit_barrier);
            }
            if dtype == DType::Q5_0 && (cols & 31) == 0 {
                return st.eng.dispatch_ex(&self.ctx, "gemm_q5_0_tiled", &[w_vk, x_vk, o_vk], &pc, gx64, gy, 1, emit_barrier);
            }
            if dtype == DType::Q8_0 && (cols & 31) == 0 {
                return st.eng.dispatch_ex(&self.ctx, "gemm_q8_0_tiled", &[w_vk, x_vk, o_vk], &pc, gx32, gy, 1, emit_barrier);
            }
            if dtype == DType::Q4K && (w_off_b & 3) == 0 && (cols & 255) == 0 {
                return st.eng.dispatch_ex(&self.ctx, "gemm_q4_k_tiled", &[w_vk, x_vk, o_vk], &pc, gx64, gy, 1, emit_barrier);
            }
            if dtype == DType::Q6K && (cols & 255) == 0 {
                return st.eng.dispatch_ex(&self.ctx, "gemm_q6_k_tiled", &[w_vk, x_vk, o_vk], &pc, gx64, gy, 1, emit_barrier);
            }
            if dtype == DType::Q3K && (cols & 255) == 0 {
                return st.eng.dispatch_ex(&self.ctx, "gemm_q3_k_tiled", &[w_vk, x_vk, o_vk], &pc, gx64, gy, 1, emit_barrier);
            }
        }

        // Exact subgroup-matched workgroup count: `local_size_x = 128` -> `rows_per_wg = 128 / subgroup_size`.
        let rows_per_wg = (128 / self.ctx.subgroup_size.max(4)).max(1);
        let gx = rows.div_ceil(rows_per_wg) as u32;
        let gy = batch.div_ceil(4) as u32;
        st.eng.dispatch_ex(&self.ctx, pipe, &[w_vk, x_vk, o_vk], &pc, gx, gy, 1, emit_barrier)
    }
}

impl Drop for VulkanBackend {
    fn drop(&mut self) {
        if let Ok(mut st) = self.state.lock() {
            let dummy = st.dummy_buf;
            let av = st.argmax_vals;
            let ai = st.argmax_idxs;
            let mi = st.moe_inter.take().map(|(b, _)| b);
            let qs = st.qsa_scores.take().map(|(b, _)| b);
            let ql = st.qsa_sel.take().map(|(b, _)| b);
            st.eng.destroy_all(&self.ctx);
            st.mem.free_device(&self.ctx, dummy);
            st.mem.free_device(&self.ctx, av);
            st.mem.free_device(&self.ctx, ai);
            if let Some(b) = mi { st.mem.free_device(&self.ctx, b); }
            if let Some(b) = qs { st.mem.free_device(&self.ctx, b); }
            if let Some(b) = ql { st.mem.free_device(&self.ctx, b); }
            st.mem.destroy_all(&self.ctx);
        }
    }
}

// ---------------------------------------------------------------------------
// GpuBackend implementation
// ---------------------------------------------------------------------------

impl GpuBackend for VulkanBackend {
    fn supports_dtype(&self, dt: DType) -> bool {
        matches!(
            dt,
            DType::F32
                | DType::F16
                | DType::BF16
                | DType::Q4_0
                | DType::Q5_0
                | DType::Q8_0
                | DType::Q3K
                | DType::Q4K
                | DType::Q5K
                | DType::Q6K
        )
    }

    fn vram_info(&self) -> Result<(usize, usize)> {
        let st = self.lock_state()?;
        let total = self.ctx.total_vram_bytes;
        let used = st.mem.allocated_bytes();
        let free = total.saturating_sub(used);
        Ok((free, total))
    }

    fn alloc_f32(&self, len: usize) -> Result<DeviceBuf> {
        self.alloc_bytes(len.saturating_mul(4))
    }

    fn alloc_bytes(&self, bytes: usize) -> Result<DeviceBuf> {
        let mut st = self.lock_state()?;
        st.mem.alloc_device(&self.ctx, bytes)
    }

    fn free_buf(&self, buf: DeviceBuf) -> Result<()> {
        let mut st = self.lock_state()?;
        st.eng.flush(&self.ctx)?;
        st.mem.free_device(&self.ctx, buf);
        Ok(())
    }

    fn zero_f32(&self, buf: DeviceBuf, len: usize) -> Result<()> {
        self.zero_bytes(buf, len.saturating_mul(4))
    }

    fn zero_bytes(&self, buf: DeviceBuf, bytes: usize) -> Result<()> {
        if bytes == 0 {
            return Ok(());
        }
        let mut st = self.lock_state()?;
        let (vk_buf, off, _) = st.mem.resolve(buf)?;
        st.eng.cmd_fill_zero(&self.ctx, vk_buf, off, bytes)
    }

    fn upload_f32(&self, dst: DeviceBuf, src: &[f32]) -> Result<()> {
        if src.is_empty() {
            return Ok(());
        }
        // SAFETY: `f32` has no padding and is valid to view as a contiguous byte slice.
        let bytes = unsafe {
            std::slice::from_raw_parts(src.as_ptr() as *const u8, std::mem::size_of_val(src))
        };
        self.upload_bytes(dst, bytes)
    }

    fn upload_decode_x_async(&self, dst: DeviceBuf, src: &[f32]) -> Result<()> {
        if src.is_empty() {
            return Ok(());
        }
        // SAFETY: `f32` has no padding and is valid to view as a contiguous byte slice.
        let bytes = unsafe {
            std::slice::from_raw_parts(src.as_ptr() as *const u8, std::mem::size_of_val(src))
        };
        let mut st = self.lock_state()?;
        // If `decode_staging` is already referenced by an un-flushed command in the open cmd_buf,
        // flush first so we never overwrite in-flight staging data (e.g. Qwen4 Tier-1 MoE uploads).
        if st.decode_staging_dirty {
            st.eng.flush(&self.ctx)?;
            st.decode_staging_dirty = false;
        }
        let (dst_vk, dst_off, dst_rem) = st.mem.resolve(dst)?;
        if bytes.len() > dst_rem {
            return Err(NkError::Bounds(format!(
                "Vulkan upload_decode_x_async overflow: {} > {dst_rem}",
                bytes.len()
            )));
        }
        let ds = st.mem.ensure_decode_staging(&self.ctx, bytes.len())?;
        let ds_vk = ds.buffer;
        let ptr = ds
            .host_ptr
            .ok_or_else(|| NkError::Backend("Vulkan decode_staging not mapped".into()))?;
        // SAFETY: Any prior use of `decode_staging` was flushed above, and `ds` is host-coherent.
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), ptr, bytes.len()) };
        st.decode_staging_dirty = true;
        // Record copy directly into the open command buffer with ZERO extra `vkQueueSubmit`!
        st.eng.cmd_copy_buffer(&self.ctx, ds_vk, 0, dst_vk, dst_off, bytes.len())
    }

    fn upload_bytes(&self, dst: DeviceBuf, src: &[u8]) -> Result<()> {
        if src.is_empty() {
            return Ok(());
        }
        let mut st = self.lock_state()?;
        // Flush pending GPU work that may reference the staging buffer before overwriting it.
        st.eng.flush(&self.ctx)?;
        let (dst_vk, dst_off, dst_rem) = st.mem.resolve(dst)?;
        if src.len() > dst_rem {
            return Err(NkError::Bounds(format!(
                "Vulkan upload_bytes overflow: {} > {dst_rem}",
                src.len()
            )));
        }
        // Cap staging buffer at 64 MiB via chunked copies to avoid multi-GB staging bloat on large models.
        const MAX_CHUNK: usize = 64 * 1024 * 1024;
        let mut off = 0usize;
        while off < src.len() {
            let chunk = (src.len() - off).min(MAX_CHUNK);
            let staging = st.mem.ensure_staging(&self.ctx, chunk)?;
            let st_vk = staging.buffer;
            let ptr = staging
                .host_ptr
                .ok_or_else(|| NkError::Backend("Vulkan staging buffer not mapped".into()))?;
            // SAFETY: `staging` has size `>= chunk` and is host-visible + coherent.
            unsafe { std::ptr::copy_nonoverlapping(src.as_ptr().add(off), ptr, chunk) };
            st.eng.cmd_copy_buffer(&self.ctx, st_vk, 0, dst_vk, dst_off + off, chunk)?;
            st.eng.flush(&self.ctx)?;
            off += chunk;
        }
        Ok(())
    }

    fn download_f32(&self, src: DeviceBuf, dst: &mut [f32]) -> Result<()> {
        if dst.is_empty() {
            return Ok(());
        }
        // SAFETY: `f32` mutable slice has no padding and is valid to write raw bytes into.
        let bytes = unsafe {
            std::slice::from_raw_parts_mut(dst.as_mut_ptr() as *mut u8, std::mem::size_of_val(dst))
        };
        self.download_bytes(src, bytes)
    }

    fn download_bytes(&self, src: DeviceBuf, dst: &mut [u8]) -> Result<()> {
        if dst.is_empty() {
            return Ok(());
        }
        let mut st = self.lock_state()?;
        let (src_vk, src_off, src_rem) = st.mem.resolve(src)?;
        if dst.len() > src_rem {
            return Err(NkError::Bounds(format!(
                "Vulkan download_bytes overflow: {} > {src_rem}",
                dst.len()
            )));
        }
        let staging = st.mem.ensure_staging(&self.ctx, dst.len())?;
        let st_vk = staging.buffer;
        let ptr = staging
            .host_ptr
            .ok_or_else(|| NkError::Backend("Vulkan staging buffer not mapped".into()))?;
        st.eng.cmd_copy_buffer(&self.ctx, src_vk, src_off, st_vk, 0, dst.len())?;
        st.eng.flush(&self.ctx)?;
        // SAFETY: GPU copy finished via `flush()` and staging memory is host-coherent.
        unsafe { std::ptr::copy_nonoverlapping(ptr, dst.as_mut_ptr(), dst.len()) };
        Ok(())
    }

    fn copy_d2d_f32(
        &self,
        dst: DeviceBuf,
        dst_off: usize,
        src: DeviceBuf,
        src_off: usize,
        len: usize,
    ) -> Result<()> {
        self.copy_d2d_bytes(dst, dst_off * 4, src, src_off * 4, len * 4)
    }

    fn copy_d2d_bytes(
        &self,
        dst: DeviceBuf,
        dst_off: usize,
        src: DeviceBuf,
        src_off: usize,
        bytes: usize,
    ) -> Result<()> {
        if bytes == 0 {
            return Ok(());
        }
        let mut st = self.lock_state()?;
        let (src_vk, sb_off, _) = st.mem.resolve(src)?;
        let (dst_vk, db_off, _) = st.mem.resolve(dst)?;
        st.eng.cmd_copy_buffer(&self.ctx, src_vk, sb_off + src_off, dst_vk, db_off + dst_off, bytes)
    }

    fn alloc_pinned_from(&self, src: &[u8]) -> Result<PinnedBuf> {
        let mut st = self.lock_state()?;
        Ok(st.mem.alloc_pinned(src))
    }

    fn free_pinned(&self, buf: PinnedBuf) -> Result<()> {
        let mut st = self.lock_state()?;
        st.mem.free_pinned(buf);
        Ok(())
    }

    fn stream_prefetch_slot(
        &self,
        _slot: usize,
        dst_slot: DeviceBuf,
        src_pinned: PinnedBuf,
        bytes: usize,
    ) -> Result<()> {
        if bytes == 0 {
            return Ok(());
        }
        let mut st = self.lock_state()?;
        st.eng.flush(&self.ctx)?;
        let (dst_vk, dst_off, dst_rem) = st.mem.resolve(dst_slot)?;
        if bytes > dst_rem {
            return Err(NkError::Bounds(format!(
                "Vulkan stream_prefetch_slot overflow: {bytes} > {dst_rem}"
            )));
        }
        // Zero-temporary-Vec chunked transfer directly from pinned buffer -> 64 MiB staging -> device.
        const MAX_CHUNK: usize = 64 * 1024 * 1024;
        let mut off = 0usize;
        while off < bytes {
            let chunk = (bytes - off).min(MAX_CHUNK);
            let (st_vk, st_ptr) = {
                let staging = st.mem.ensure_staging(&self.ctx, chunk)?;
                let ptr = staging
                    .host_ptr
                    .ok_or_else(|| NkError::Backend("Vulkan staging buffer not mapped".into()))?;
                (staging.buffer, ptr)
            };
            let src_slice = st
                .mem
                .get_pinned(src_pinned)
                .ok_or_else(|| NkError::Backend("Invalid Vulkan PinnedBuf".into()))?;
            if off + chunk > src_slice.len() {
                return Err(NkError::Bounds(format!(
                    "Vulkan PinnedBuf read overflow: {} > {}",
                    off + chunk,
                    src_slice.len()
                )));
            }
            // SAFETY: `st_ptr` is mapped host-coherent staging of size `>= chunk`, disjoint from `src_slice`.
            unsafe { std::ptr::copy_nonoverlapping(src_slice.as_ptr().add(off), st_ptr, chunk) };
            st.eng.cmd_copy_buffer(&self.ctx, st_vk, 0, dst_vk, dst_off + off, chunk)?;
            st.eng.flush(&self.ctx)?;
            off += chunk;
        }
        Ok(())
    }

    fn stream_wait_slot(&self, _slot: usize) -> Result<()> {
        Ok(())
    }

    fn stream_release_slot(&self, _slot: usize) -> Result<()> {
        Ok(())
    }

    fn alloc_weight(&self, weight: &TensorView<'_>) -> Result<DeviceBuf> {
        let buf = self.alloc_bytes(weight.data.len())?;
        self.upload_bytes(buf, weight.data)?;
        Ok(buf)
    }

    fn gpu_matvec_raw(
        &self,
        d_weight: DeviceBuf,
        dtype: DType,
        rows: usize,
        cols: usize,
        x: DeviceBuf,
        out: DeviceBuf,
        batch: usize,
    ) -> Result<()> {
        let mut st = self.lock_state()?;
        self.dispatch_matvec_locked(&mut st, d_weight, dtype, rows, cols, x, out, batch, true)
    }

    fn gpu_matvec_dual_raw(
        &self,
        d_w1: DeviceBuf,
        d_w2: DeviceBuf,
        dtype: DType,
        rows1: usize,
        rows2: usize,
        cols: usize,
        x: DeviceBuf,
        out1: DeviceBuf,
        out2: DeviceBuf,
        batch: usize,
    ) -> Result<()> {
        // Both projections read `x` and write disjoint `out1`/`out2`: skip the barrier between them!
        let mut st = self.lock_state()?;
        self.dispatch_matvec_locked(&mut st, d_w1, dtype, rows1, cols, x, out1, batch, false)?;
        self.dispatch_matvec_locked(&mut st, d_w2, dtype, rows2, cols, x, out2, batch, true)
    }

    fn gpu_rmsnorm(
        &self,
        x: DeviceBuf,
        weight: DeviceBuf,
        out: DeviceBuf,
        rows: usize,
        dim: usize,
        eps: f32,
    ) -> Result<()> {
        if rows == 0 || dim == 0 {
            return Ok(());
        }
        let mut st = self.lock_state()?;
        let (x_vk, x_off, _) = st.mem.resolve(x)?;
        let (w_vk, w_off, _) = st.mem.resolve(weight)?;
        let (o_vk, o_off, _) = st.mem.resolve(out)?;
        let pc = PcRmsNorm {
            x_off: (x_off / 4) as u32,
            w_off: (w_off / 4) as u32,
            out_off: (o_off / 4) as u32,
            r_off: 0,
            rows: rows as u32,
            dim: dim as u32,
            eps,
            has_resid: 0,
        };
        st.eng.dispatch(&self.ctx, "rmsnorm", &[x_vk, w_vk, o_vk, 0], &pc, rows as u32, 1, 1)
    }

    fn gpu_qk_norm(
        &self,
        x: DeviceBuf,
        weight: DeviceBuf,
        total_heads: usize,
        head_dim: usize,
        eps: f32,
    ) -> Result<()> {
        if total_heads == 0 || head_dim == 0 {
            return Ok(());
        }
        let mut st = self.lock_state()?;
        let (x_vk, x_off, _) = st.mem.resolve(x)?;
        let (w_vk, w_off, _) = st.mem.resolve(weight)?;
        let pc = PcQkNorm {
            x_off: (x_off / 4) as u32,
            w_off: (w_off / 4) as u32,
            total_heads: total_heads as u32,
            head_dim: head_dim as u32,
            eps,
        };
        st.eng.dispatch(&self.ctx, "qk_norm", &[x_vk, w_vk], &pc, total_heads as u32, 1, 1)
    }

    fn gpu_add_inplace(&self, a: DeviceBuf, b: DeviceBuf, len: usize) -> Result<()> {
        if len == 0 {
            return Ok(());
        }
        let mut st = self.lock_state()?;
        let (a_vk, a_off, _) = st.mem.resolve(a)?;
        let (b_vk, b_off, _) = st.mem.resolve(b)?;
        let pc = PcElemwise {
            a_off: (a_off / 4) as u32,
            b_off: (b_off / 4) as u32,
            c_off: 0,
            n: len as u32,
            dim: 0,
            op: 0,
        };
        st.eng.dispatch(&self.ctx, "elemwise", &[a_vk, b_vk, 0], &pc, len.div_ceil(256) as u32, 1, 1)
    }

    fn gpu_add_bias(&self, x: DeviceBuf, bias: DeviceBuf, rows: usize, dim: usize) -> Result<()> {
        let len = rows * dim;
        if len == 0 {
            return Ok(());
        }
        let mut st = self.lock_state()?;
        let (x_vk, x_off, _) = st.mem.resolve(x)?;
        let (b_vk, b_off, _) = st.mem.resolve(bias)?;
        let pc = PcElemwise {
            a_off: (x_off / 4) as u32,
            b_off: (b_off / 4) as u32,
            c_off: 0,
            n: len as u32,
            dim: dim as u32,
            op: 1,
        };
        st.eng.dispatch(&self.ctx, "elemwise", &[x_vk, b_vk, 0], &pc, len.div_ceil(256) as u32, 1, 1)
    }

    fn gpu_silu_mul(&self, gate: DeviceBuf, up: DeviceBuf, len: usize) -> Result<()> {
        if len == 0 {
            return Ok(());
        }
        let mut st = self.lock_state()?;
        let (g_vk, g_off, _) = st.mem.resolve(gate)?;
        let (u_vk, u_off, _) = st.mem.resolve(up)?;
        let pc = PcElemwise {
            a_off: (g_off / 4) as u32,
            b_off: (u_off / 4) as u32,
            c_off: 0,
            n: len as u32,
            dim: 0,
            op: 2,
        };
        st.eng.dispatch(&self.ctx, "elemwise", &[g_vk, u_vk, 0], &pc, len.div_ceil(256) as u32, 1, 1)
    }

    fn gpu_gelu_mul(&self, gate: DeviceBuf, up: DeviceBuf, len: usize) -> Result<()> {
        if len == 0 {
            return Ok(());
        }
        let mut st = self.lock_state()?;
        let (g_vk, g_off, _) = st.mem.resolve(gate)?;
        let (u_vk, u_off, _) = st.mem.resolve(up)?;
        let pc = PcElemwise {
            a_off: (g_off / 4) as u32,
            b_off: (u_off / 4) as u32,
            c_off: 0,
            n: len as u32,
            dim: 0,
            op: 3,
        };
        st.eng.dispatch(&self.ctx, "elemwise", &[g_vk, u_vk, 0], &pc, len.div_ceil(256) as u32, 1, 1)
    }

    fn gpu_split_gated_q(
        &self,
        q_raw: DeviceBuf,
        q_out: DeviceBuf,
        q_gate: DeviceBuf,
        batch: usize,
        n_heads: usize,
        head_dim: usize,
    ) -> Result<()> {
        let n = batch * n_heads * head_dim;
        if n == 0 {
            return Ok(());
        }
        let mut st = self.lock_state()?;
        let (raw_vk, raw_off, _) = st.mem.resolve(q_raw)?;
        let (out_vk, out_off, _) = st.mem.resolve(q_out)?;
        let (gate_vk, gate_off, _) = st.mem.resolve(q_gate)?;
        let pc = PcElemwise {
            a_off: (out_off / 4) as u32,
            b_off: (raw_off / 4) as u32,
            c_off: (gate_off / 4) as u32,
            n: n as u32,
            dim: head_dim as u32,
            op: 4,
        };
        st.eng.dispatch(&self.ctx, "elemwise", &[out_vk, raw_vk, gate_vk], &pc, n.div_ceil(256) as u32, 1, 1)
    }

    fn gpu_rope(&self, vec: DeviceBuf, batch: usize, params: RopeParams) -> Result<()> {
        let total_pairs = batch * params.n_heads * (params.rot_dim / 2);
        if total_pairs == 0 {
            return Ok(());
        }
        let mut st = self.lock_state()?;
        let (v_vk, v_off, _) = st.mem.resolve(vec)?;
        let pc = PcRope {
            v_off: (v_off / 4) as u32,
            batch: batch as u32,
            n_heads: params.n_heads as u32,
            head_dim: params.head_dim as u32,
            rot_dim: params.rot_dim as u32,
            start_pos: params.pos as u32,
            freq_base: params.freq_base,
            neox: u32::from(params.neox),
            yarn_factor: params.yarn_factor,
            yarn_orig_ctx: params.yarn_orig_ctx as u32,
            yarn_beta_fast: params.yarn_beta_fast,
            yarn_beta_slow: params.yarn_beta_slow,
            attn_temp_scale: params.attn_temp_scale,
        };
        st.eng.dispatch(&self.ctx, "rope", &[v_vk], &pc, total_pairs.div_ceil(128) as u32, 1, 1)
    }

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
    ) -> Result<()> {
        if params.batch == 0 || params.n_heads == 0 {
            return Ok(());
        }
        let mut st = self.lock_state()?;
        let (q_vk, q_off, _) = st.mem.resolve(q)?;
        let (ki_vk, ki_off, _) = st.mem.resolve(k_in)?;
        let (vi_vk, vi_off, _) = st.mem.resolve(v_in)?;
        let (kq_vk, kq_off, _) = st.mem.resolve(k_cache_q8)?;
        let (ks_vk, ks_off, _) = st.mem.resolve(k_scale)?;
        let (vq_vk, vq_off, _) = st.mem.resolve(v_cache_q8)?;
        let (vs_vk, vs_off, _) = st.mem.resolve(v_scale)?;
        let (o_vk, o_off, _) = st.mem.resolve(out)?;
        let (gate_vk, gate_off, has_gate) = match q_gate {
            Some(g) => {
                let (vk, off, _) = st.mem.resolve(g)?;
                (vk, (off / 4) as u32, 1u32)
            }
            None => (0, 0, 0u32),
        };

        // Pass 1: Quantize & append K, V into Q8_0 KV cache
        let pc_app = PcKvAppend {
            k_in_off: (ki_off / 4) as u32,
            v_in_off: (vi_off / 4) as u32,
            k_q8_u32_off: (kq_off / 4) as u32,
            k_s_off: (ks_off / 4) as u32,
            v_q8_u32_off: (vq_off / 4) as u32,
            v_s_off: (vs_off / 4) as u32,
            n_kv_heads: params.n_kv_heads as u32,
            head_dim: params.head_dim as u32,
            start_pos: params.start_pos as u32,
            batch: params.batch as u32,
        };
        st.eng.dispatch(
            &self.ctx,
            "kv_append_q8",
            &[ki_vk, vi_vk, kq_vk, ks_vk, vq_vk, vs_vk],
            &pc_app,
            params.n_kv_heads as u32,
            params.batch as u32,
            1,
        )?;

        // Pass 2: Causal GQA FlashAttention
        let pc_attn = PcAttnGqa {
            q_off: (q_off / 4) as u32,
            k_q8_u32_off: (kq_off / 4) as u32,
            k_s_off: (ks_off / 4) as u32,
            v_q8_u32_off: (vq_off / 4) as u32,
            v_s_off: (vs_off / 4) as u32,
            gate_off,
            out_off: (o_off / 4) as u32,
            n_heads: params.n_heads as u32,
            n_kv_heads: params.n_kv_heads as u32,
            head_dim: params.head_dim as u32,
            start_pos: params.start_pos as u32,
            batch: params.batch as u32,
            has_gate,
        };
        let total_jobs = params.n_heads * params.batch;
        let jobs_per_wg = (128 / self.ctx.subgroup_size.max(4)).max(1);
        st.eng.dispatch(
            &self.ctx,
            "attn_gqa_q8",
            &[q_vk, kq_vk, ks_vk, vq_vk, vs_vk, gate_vk, o_vk],
            &pc_attn,
            total_jobs.div_ceil(jobs_per_wg) as u32,
            1,
            1,
        )
    }

    fn gpu_kv_score_q8(
        &self,
        _q: DeviceBuf,
        _k_cache_q8: DeviceBuf,
        _k_scale: DeviceBuf,
        _imp_out: DeviceBuf,
        _params: GpuAttnParams,
    ) -> Result<()> {
        // Optional SnapKV importance scoring — no-op fallback keeps attention sinks + recent window intact.
        Ok(())
    }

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
    ) -> Result<()> {
        if new_len == 0 || n_kv_heads == 0 {
            return Ok(());
        }
        let mut st = self.lock_state()?;
        let (ks, _, _) = st.mem.resolve(k_src)?;
        let (kss, _, _) = st.mem.resolve(ks_src)?;
        let (vs, _, _) = st.mem.resolve(v_src)?;
        let (vss, _, _) = st.mem.resolve(vs_src)?;
        let (kd, _, _) = st.mem.resolve(k_dst)?;
        let (ksd, _, _) = st.mem.resolve(ks_dst)?;
        let (vd, _, _) = st.mem.resolve(v_dst)?;
        let (vsd, _, _) = st.mem.resolve(vs_dst)?;
        let (ki, _, _) = st.mem.resolve(keep_idx)?;
        let pc = PcKvCompact {
            new_len: new_len as u32,
            n_kv_heads: n_kv_heads as u32,
            head_dim: head_dim as u32,
        };
        st.eng.dispatch(
            &self.ctx,
            "kv_compact",
            &[ks, kss, vs, vss, kd, ksd, vd, vsd, ki],
            &pc,
            new_len as u32,
            n_kv_heads as u32,
            1,
        )
    }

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
        _conv_scratch: DeviceBuf,
        state: DeviceBuf,
        out: DeviceBuf,
        params: GpuDeltaNetParams,
    ) -> Result<()> {
        if params.batch == 0 {
            return Ok(());
        }
        let mut st = self.lock_state()?;
        let (qkv_vk, qkv_off_b, _) = st.mem.resolve(qkv)?;
        let (z_vk, z_off_b, _) = st.mem.resolve(z_gate)?;
        let (beta_vk, beta_off_b, _) = st.mem.resolve(beta)?;
        let (alpha_vk, alpha_off_b, _) = st.mem.resolve(alpha)?;
        let (out_vk, out_off_b, _) = st.mem.resolve(out)?;
        let bufs = [
            qkv_vk,
            z_vk,
            beta_vk,
            alpha_vk,
            st.mem.resolve(conv1d_w)?.0,
            st.mem.resolve(ssm_a)?.0,
            st.mem.resolve(dt_bias)?.0,
            st.mem.resolve(ssm_norm)?.0,
            st.mem.resolve(conv_hist)?.0,
            st.mem.resolve(state)?.0,
            out_vk,
        ];
        let mut pc = PcDeltaNet {
            qkv_off: (qkv_off_b / 4) as u32,
            z_off: (z_off_b / 4) as u32,
            beta_off: (beta_off_b / 4) as u32,
            alpha_off: (alpha_off_b / 4) as u32,
            out_off: (out_off_b / 4) as u32,
            qkv_dim: params.qkv_dim as u32,
            qkv_stride: params.qkv_stride as u32,
            z_stride: params.z_stride as u32,
            ba_stride: params.ba_stride as u32,
            conv_k: params.conv_k as u32,
            n_k_heads: params.n_k_heads as u32,
            n_v_heads: params.n_v_heads as u32,
            d_state: params.d_state as u32,
            batch: params.batch as u32,
            eps: params.eps,
            sigmoid_gate: u32::from(params.sigmoid_gate),
            stage: 0,
        };
        st.eng.dispatch(&self.ctx, "deltanet_step", &bufs, &pc, params.qkv_dim.div_ceil(128) as u32, 1, 1)?;
        pc.stage = 1;
        st.eng.dispatch(&self.ctx, "deltanet_step", &bufs, &pc, params.n_v_heads as u32, 1, 1)
    }

    fn gpu_argmax_record(&self, logits: DeviceBuf, len: usize) -> Result<bool> {
        if len == 0 {
            return Ok(false);
        }
        let mut st = self.lock_state()?;
        let (l_vk, l_off, _) = st.mem.resolve(logits)?;
        let (v_vk, _, _) = st.mem.resolve(st.argmax_vals)?;
        let (i_vk, _, _) = st.mem.resolve(st.argmax_idxs)?;
        let blocks = len.div_ceil(256).min(256) as u32;
        let pc1 = PcArgmax {
            logits_off: (l_off / 4) as u32,
            len: len as u32,
            stage: 0,
        };
        st.eng.dispatch(&self.ctx, "argmax", &[l_vk, v_vk, i_vk], &pc1, blocks, 1, 1)?;
        let pc2 = PcArgmax {
            logits_off: 0,
            len: blocks,
            stage: 1,
        };
        st.eng.dispatch(&self.ctx, "argmax", &[l_vk, v_vk, i_vk], &pc2, 1, 1, 1)?;
        Ok(true)
    }

    fn gpu_argmax_read(&self) -> Result<u32> {
        let buf = {
            let st = self.lock_state()?;
            st.argmax_idxs
        };
        let mut raw = [0u8; 4];
        self.download_bytes(buf, &mut raw)?;
        Ok(u32::from_le_bytes(raw))
    }

    fn gpu_hc_grouped_rmsnorm(
        &self,
        x: DeviceBuf,
        w: DeviceBuf,
        out: DeviceBuf,
        batch: usize,
        hc: usize,
        dim: usize,
        eps: f32,
    ) -> Result<()> {
        if batch == 0 || hc == 0 || dim == 0 {
            return Ok(());
        }
        let mut st = self.lock_state()?;
        let (x_vk, x_off, _) = st.mem.resolve(x)?;
        let (w_vk, w_off, _) = st.mem.resolve(w)?;
        let (o_vk, o_off, _) = st.mem.resolve(out)?;
        let pc = PcQwen4Hc {
            off0: (x_off / 4) as u32,
            off1: (w_off / 4) as u32,
            off2: (o_off / 4) as u32,
            hc: hc as u32,
            dim: dim as u32,
            hc_lr: 0,
            has_inject: 0,
            fparam: eps,
            stage: 0,
        };
        st.eng.dispatch(&self.ctx, "qwen4_hc", &[x_vk, w_vk, o_vk], &pc, hc as u32, batch as u32, 1)
    }

    fn gpu_hc_scale_silu_split(
        &self,
        lo_inject: DeviceBuf,
        lo_out: DeviceBuf,
        inject_out: Option<DeviceBuf>,
        batch: usize,
        hc_lr: usize,
        hc: usize,
    ) -> Result<()> {
        if batch == 0 || hc == 0 {
            return Ok(());
        }
        let inv_hc = 1.0f32 / hc as f32;
        let mut st = self.lock_state()?;
        let (li_vk, li_off, _) = st.mem.resolve(lo_inject)?;
        let (lo_vk, lo_off, _) = st.mem.resolve(lo_out)?;
        let (inj_vk, inj_off, has_inj) = if let Some(ib) = inject_out {
            let (vk, off, _) = st.mem.resolve(ib)?;
            (vk, (off / 4) as u32, 1u32)
        } else {
            (st.mem.resolve(st.dummy_buf)?.0, 0, 0u32)
        };
        let total_cols = if has_inj != 0 { hc_lr + hc } else { hc_lr };
        let pc = PcQwen4Hc {
            off0: (li_off / 4) as u32,
            off1: (lo_off / 4) as u32,
            off2: inj_off,
            hc: hc as u32,
            dim: 0,
            hc_lr: hc_lr as u32,
            has_inject: has_inj,
            fparam: inv_hc,
            stage: 1,
        };
        st.eng.dispatch(
            &self.ctx,
            "qwen4_hc",
            &[li_vk, lo_vk, inj_vk],
            &pc,
            total_cols.div_ceil(256) as u32,
            batch as u32,
            1,
        )
    }

    fn gpu_hc_pre_gated(
        &self,
        xn: DeviceBuf,
        gate: DeviceBuf,
        out: DeviceBuf,
        batch: usize,
        hc: usize,
        dim: usize,
    ) -> Result<()> {
        if batch == 0 || hc == 0 || dim == 0 {
            return Ok(());
        }
        let inv_hc = 1.0f32 / hc as f32;
        let mut st = self.lock_state()?;
        let (xn_vk, xn_off, _) = st.mem.resolve(xn)?;
        let (g_vk, g_off, _) = st.mem.resolve(gate)?;
        let (o_vk, o_off, _) = st.mem.resolve(out)?;
        let pc = PcQwen4Hc {
            off0: (xn_off / 4) as u32,
            off1: (g_off / 4) as u32,
            off2: (o_off / 4) as u32,
            hc: hc as u32,
            dim: dim as u32,
            hc_lr: 0,
            has_inject: 0,
            fparam: inv_hc,
            stage: 2,
        };
        st.eng.dispatch(
            &self.ctx,
            "qwen4_hc",
            &[xn_vk, g_vk, o_vk],
            &pc,
            dim.div_ceil(256) as u32,
            batch as u32,
            1,
        )
    }

    fn gpu_hc_post_combine(
        &self,
        res_hc: DeviceBuf,
        block_out: DeviceBuf,
        inject: DeviceBuf,
        batch: usize,
        hc: usize,
        dim: usize,
    ) -> Result<()> {
        if batch == 0 || hc == 0 || dim == 0 {
            return Ok(());
        }
        let mut st = self.lock_state()?;
        let (r_vk, r_off, _) = st.mem.resolve(res_hc)?;
        let (b_vk, b_off, _) = st.mem.resolve(block_out)?;
        let (i_vk, i_off, _) = st.mem.resolve(inject)?;
        let pc = PcQwen4Hc {
            off0: (r_off / 4) as u32,
            off1: (b_off / 4) as u32,
            off2: (i_off / 4) as u32,
            hc: hc as u32,
            dim: dim as u32,
            hc_lr: 0,
            has_inject: 0,
            fparam: 0.0,
            stage: 3,
        };
        st.eng.dispatch(
            &self.ctx,
            "qwen4_hc",
            &[r_vk, b_vk, i_vk],
            &pc,
            (hc * dim).div_ceil(256) as u32,
            batch as u32,
            1,
        )
    }

    fn gpu_ple_gate_value_norm(
        &self,
        key: DeviceBuf,
        res_hc: DeviceBuf,
        value: DeviceBuf,
        norm_key: DeviceBuf,
        norm_query: DeviceBuf,
        norm_conv: DeviceBuf,
        gated_out: DeviceBuf,
        conv_in: DeviceBuf,
        batch: usize,
        hc: usize,
        dim: usize,
        eps: f32,
    ) -> Result<()> {
        if batch == 0 || hc == 0 || dim == 0 {
            return Ok(());
        }
        let mut st = self.lock_state()?;
        let (k_vk, k_off, _) = st.mem.resolve(key)?;
        let (r_vk, r_off, _) = st.mem.resolve(res_hc)?;
        let (v_vk, v_off, _) = st.mem.resolve(value)?;
        let (nk_vk, nk_off, _) = st.mem.resolve(norm_key)?;
        let (nq_vk, nq_off, _) = st.mem.resolve(norm_query)?;
        let (nc_vk, nc_off, _) = st.mem.resolve(norm_conv)?;
        let (g_vk, g_off, _) = st.mem.resolve(gated_out)?;
        let (c_vk, c_off, _) = st.mem.resolve(conv_in)?;
        let pc = PcQwen4Ple {
            off0: (k_off / 4) as u32,
            off1: (r_off / 4) as u32,
            off2: (v_off / 4) as u32,
            off3: (nk_off / 4) as u32,
            off4: (nq_off / 4) as u32,
            off5: (nc_off / 4) as u32,
            off6: (g_off / 4) as u32,
            off7: (c_off / 4) as u32,
            hc: hc as u32,
            dim: dim as u32,
            p0: 0,
            p1: 0,
            p2: 0,
            eps,
            stage: 0,
        };
        st.eng.dispatch(
            &self.ctx,
            "qwen4_ple",
            &[k_vk, r_vk, v_vk, nk_vk, nq_vk, nc_vk, g_vk, c_vk],
            &pc,
            hc as u32,
            batch as u32,
            1,
        )
    }

    fn gpu_ple_dilated_conv_silu_add(
        &self,
        conv_in: DeviceBuf,
        gated: DeviceBuf,
        conv_w_bf16: DeviceBuf,
        hist: DeviceBuf,
        res_hc: DeviceBuf,
        batch: usize,
        hc_dim: usize,
        kern: usize,
        dil: usize,
    ) -> Result<()> {
        if batch == 0 || hc_dim == 0 {
            return Ok(());
        }
        let mut st = self.lock_state()?;
        let (ci_vk, ci_off, _) = st.mem.resolve(conv_in)?;
        let (g_vk, g_off, _) = st.mem.resolve(gated)?;
        let (cw_vk, cw_off_b, _) = st.mem.resolve(conv_w_bf16)?;
        let (h_vk, h_off, _) = st.mem.resolve(hist)?;
        let (r_vk, r_off, _) = st.mem.resolve(res_hc)?;
        let (d_vk, _, _) = st.mem.resolve(st.dummy_buf)?;
        let pc = PcQwen4Ple {
            off0: (ci_off / 4) as u32,
            off1: (g_off / 4) as u32,
            off2: cw_off_b as u32,
            off3: (h_off / 4) as u32,
            off4: (r_off / 4) as u32,
            off5: 0,
            off6: 0,
            off7: 0,
            hc: 0,
            dim: hc_dim as u32,
            p0: batch as u32,
            p1: kern as u32,
            p2: dil as u32,
            eps: 0.0,
            stage: 1,
        };
        st.eng.dispatch(
            &self.ctx,
            "qwen4_ple",
            &[ci_vk, g_vk, cw_vk, h_vk, r_vk, d_vk, d_vk, d_vk],
            &pc,
            hc_dim.div_ceil(256) as u32,
            1,
            1,
        )
    }

    fn gpu_moe_router_topk_softmax(
        &self,
        logits: DeviceBuf,
        top_idx: DeviceBuf,
        top_w: DeviceBuf,
        batch: usize,
        n_exp: usize,
        k: usize,
        weights_scale: f32,
    ) -> Result<()> {
        if batch == 0 || n_exp == 0 || k == 0 {
            return Ok(());
        }
        let mut st = self.lock_state()?;
        let (l_vk, l_off, _) = st.mem.resolve(logits)?;
        let (i_vk, i_off, _) = st.mem.resolve(top_idx)?;
        let (w_vk, w_off, _) = st.mem.resolve(top_w)?;
        let (d_vk, _, _) = st.mem.resolve(st.dummy_buf)?;
        let pc = PcQwen4MoeRouter {
            off0: (l_off / 4) as u32,
            off1: (i_off / 4) as u32,
            off2: (w_off / 4) as u32,
            off3: 0,
            p0: n_exp as u32,
            p1: k as u32,
            scale: weights_scale,
            stage: 0,
        };
        st.eng.dispatch(&self.ctx, "qwen4_moe_router", &[l_vk, i_vk, w_vk, d_vk], &pc, batch as u32, 1, 1)
    }

    fn gpu_moe_q4_k_ffn(
        &self,
        w_gate: DeviceBuf,
        w_up: DeviceBuf,
        w_down: DeviceBuf,
        x: DeviceBuf,
        top_idx: DeviceBuf,
        top_w: DeviceBuf,
        out: DeviceBuf,
        batch: usize,
        _n_exp: usize,
        k: usize,
        exp_ff: usize,
        dim: usize,
    ) -> Result<()> {
        if batch == 0 || k == 0 || exp_ff == 0 || dim == 0 {
            return Ok(());
        }
        let mut st = self.lock_state()?;
        let need_bytes = batch * k * exp_ff * 4;
        let inter_buf = match st.moe_inter {
            Some((buf, cap)) if cap >= need_bytes => buf,
            prev => {
                st.eng.flush(&self.ctx)?;
                if let Some((old, _)) = prev {
                    st.mem.free_device(&self.ctx, old);
                }
                let b = st.mem.alloc_device(&self.ctx, need_bytes.max(4096))?;
                st.moe_inter = Some((b, need_bytes.max(4096)));
                b
            }
        };
        let (wg_vk, wg_off_b, _) = st.mem.resolve(w_gate)?;
        let (wu_vk, wu_off_b, _) = st.mem.resolve(w_up)?;
        let (wd_vk, wd_off_b, _) = st.mem.resolve(w_down)?;
        let (x_vk, x_off, _) = st.mem.resolve(x)?;
        let (idx_vk, idx_off, _) = st.mem.resolve(top_idx)?;
        let (wgt_vk, wgt_off, _) = st.mem.resolve(top_w)?;
        let (inter_vk, inter_off, _) = st.mem.resolve(inter_buf)?;
        let (out_vk, out_off, _) = st.mem.resolve(out)?;

        let rows_per_wg = (128 / self.ctx.subgroup_size.max(4)).max(1);
        let pc0 = PcQwen4MoeQ4k {
            w1_u32_off: (wg_off_b / 4) as u32,
            w2_u32_off: (wu_off_b / 4) as u32,
            x_off: (x_off / 4) as u32,
            idx_off: (idx_off / 4) as u32,
            wgt_off: (wgt_off / 4) as u32,
            out_off: (inter_off / 4) as u32,
            exp_ff: exp_ff as u32,
            dim: dim as u32,
            k: k as u32,
            batch: batch as u32,
            stage: 0,
        };
        st.eng.dispatch(
            &self.ctx,
            "qwen4_moe_q4k",
            &[wg_vk, wu_vk, x_vk, idx_vk, wgt_vk, inter_vk],
            &pc0,
            exp_ff.div_ceil(rows_per_wg) as u32,
            (batch * k) as u32,
            1,
        )?;

        let pc1 = PcQwen4MoeQ4k {
            w1_u32_off: (wd_off_b / 4) as u32,
            w2_u32_off: 0,
            x_off: (inter_off / 4) as u32,
            idx_off: (idx_off / 4) as u32,
            wgt_off: (wgt_off / 4) as u32,
            out_off: (out_off / 4) as u32,
            exp_ff: exp_ff as u32,
            dim: dim as u32,
            k: k as u32,
            batch: batch as u32,
            stage: 1,
        };
        st.eng.dispatch(
            &self.ctx,
            "qwen4_moe_q4k",
            &[wd_vk, wu_vk, inter_vk, idx_vk, wgt_vk, out_vk],
            &pc1,
            dim.div_ceil(rows_per_wg) as u32,
            batch as u32,
            1,
        )
    }

    fn gpu_shared_expert_gate_add(
        &self,
        x_in: DeviceBuf,
        gate_w: DeviceBuf,
        shexp_out: DeviceBuf,
        moe_out: DeviceBuf,
        batch: usize,
        dim: usize,
    ) -> Result<()> {
        if batch == 0 || dim == 0 {
            return Ok(());
        }
        let mut st = self.lock_state()?;
        let (x_vk, x_off, _) = st.mem.resolve(x_in)?;
        let (gw_vk, gw_off, _) = st.mem.resolve(gate_w)?;
        let (s_vk, s_off, _) = st.mem.resolve(shexp_out)?;
        let (m_vk, m_off, _) = st.mem.resolve(moe_out)?;
        let pc = PcQwen4MoeRouter {
            off0: (x_off / 4) as u32,
            off1: (gw_off / 4) as u32,
            off2: (s_off / 4) as u32,
            off3: (m_off / 4) as u32,
            p0: dim as u32,
            p1: 0,
            scale: 0.0,
            stage: 1,
        };
        st.eng.dispatch(&self.ctx, "qwen4_moe_router", &[x_vk, gw_vk, s_vk, m_vk], &pc, batch as u32, 1, 1)
    }

    fn gpu_qsa_kpool_append(
        &self,
        k_raw: DeviceBuf,
        idx_k_raw_cache: DeviceBuf,
        idx_k_pooled_cache: DeviceBuf,
        k_norm: DeviceBuf,
        start_pos: usize,
        batch: usize,
        idx_dim: usize,
        kpool: usize,
        rot_dim: usize,
        freq_base: f32,
        eps: f32,
    ) -> Result<()> {
        if batch == 0 || idx_dim == 0 {
            return Ok(());
        }
        let mut st = self.lock_state()?;
        let (kr_vk, kr_off, _) = st.mem.resolve(k_raw)?;
        let (krc_vk, krc_off, _) = st.mem.resolve(idx_k_raw_cache)?;
        let (kpc_vk, kpc_off, _) = st.mem.resolve(idx_k_pooled_cache)?;
        let (kn_vk, kn_off, _) = st.mem.resolve(k_norm)?;
        let (d_vk, _, _) = st.mem.resolve(st.dummy_buf)?;

        let pc0 = PcQwen4Qsa {
            off0: (kr_off / 4) as u32,
            off1: (krc_off / 4) as u32,
            off2: 0, off3: 0, off4: 0, off5: 0, off6: 0, off7: 0,
            p0: idx_dim as u32,
            p1: start_pos as u32,
            p2: kpool as u32,
            p3: rot_dim as u32,
            p4: 0, p5: 0, p6: 0, p7: 0,
            f0: freq_base,
            f1: eps,
            stage: 0,
        };
        st.eng.dispatch(
            &self.ctx,
            "qwen4_qsa",
            &[kr_vk, krc_vk, kn_vk, d_vk, d_vk, d_vk, d_vk, d_vk],
            &pc0,
            batch as u32,
            1,
            1,
        )?;

        let first_pool = start_pos / kpool;
        let end_pool = (start_pos + batch) / kpool;
        if end_pool > first_pool {
            let n_new = end_pool - first_pool;
            let pc1 = PcQwen4Qsa {
                off0: (krc_off / 4) as u32,
                off1: (kpc_off / 4) as u32,
                off2: (kn_off / 4) as u32,
                off3: 0, off4: 0, off5: 0, off6: 0, off7: 0,
                p0: idx_dim as u32,
                p1: first_pool as u32,
                p2: kpool as u32,
                p3: rot_dim as u32,
                p4: 0, p5: 0, p6: 0, p7: 0,
                f0: freq_base,
                f1: eps,
                stage: 1,
            };
            st.eng.dispatch(
                &self.ctx,
                "qwen4_qsa",
                &[krc_vk, kpc_vk, kn_vk, d_vk, d_vk, d_vk, d_vk, d_vk],
                &pc1,
                n_new as u32,
                1,
                1,
            )?;
        }
        Ok(())
    }

    fn gpu_qsa_select_and_attn(
        &self,
        q: DeviceBuf,
        k_in: DeviceBuf,
        v_in: DeviceBuf,
        k_cache_q8: DeviceBuf,
        k_scale: DeviceBuf,
        v_cache_q8: DeviceBuf,
        v_scale: DeviceBuf,
        q_gate: Option<DeviceBuf>,
        q_idx: DeviceBuf,
        idx_k_pooled_cache: DeviceBuf,
        out: DeviceBuf,
        params: GpuAttnParams,
        idx_n_heads: usize,
        idx_dim: usize,
        kpool: usize,
        top_k: usize,
    ) -> Result<()> {
        if params.batch == 0 {
            return Ok(());
        }
        // Dense regime: all visible tokens fit in `top_k` -> use standard GQA FlashAttention directly!
        if params.start_pos + params.batch <= top_k {
            return self.gpu_attn_gqa_q8(
                q, k_in, v_in, k_cache_q8, k_scale, v_cache_q8, v_scale, q_gate, out, params,
            );
        }

        let mut st = self.lock_state()?;
        // Step 1: Append K/V to Q8_0 cache
        let (ki_vk, ki_off, _) = st.mem.resolve(k_in)?;
        let (vi_vk, vi_off, _) = st.mem.resolve(v_in)?;
        let (kq_vk, kq_off, _) = st.mem.resolve(k_cache_q8)?;
        let (ks_vk, ks_off, _) = st.mem.resolve(k_scale)?;
        let (vq_vk, vq_off, _) = st.mem.resolve(v_cache_q8)?;
        let (vs_vk, vs_off, _) = st.mem.resolve(v_scale)?;
        let pc_app = PcKvAppend {
            k_in_off: (ki_off / 4) as u32,
            v_in_off: (vi_off / 4) as u32,
            k_q8_u32_off: (kq_off / 4) as u32,
            k_s_off: (ks_off / 4) as u32,
            v_q8_u32_off: (vq_off / 4) as u32,
            v_s_off: (vs_off / 4) as u32,
            n_kv_heads: params.n_kv_heads as u32,
            head_dim: params.head_dim as u32,
            start_pos: params.start_pos as u32,
            batch: params.batch as u32,
        };
        st.eng.dispatch(
            &self.ctx,
            "kv_append_q8",
            &[ki_vk, vi_vk, kq_vk, ks_vk, vq_vk, vs_vk],
            &pc_app,
            params.n_kv_heads as u32,
            params.batch as u32,
            1,
        )?;

        // Step 2: Score pooled blocks & select top_blocks
        let max_top_blocks = (top_k / kpool).max(1);
        let max_pools = ((params.start_pos + params.batch) / kpool).max(1);
        let need_scores = params.batch * max_pools * 4;
        let scores_buf = match st.qsa_scores {
            Some((b, cap)) if cap >= need_scores => b,
            prev => {
                st.eng.flush(&self.ctx)?;
                if let Some((old, _)) = prev { st.mem.free_device(&self.ctx, old); }
                let b = st.mem.alloc_device(&self.ctx, need_scores.max(4096))?;
                st.qsa_scores = Some((b, need_scores.max(4096)));
                b
            }
        };
        let need_sel = params.batch * max_top_blocks * 4;
        let sel_buf = match st.qsa_sel {
            Some((b, cap)) if cap >= need_sel => b,
            prev => {
                st.eng.flush(&self.ctx)?;
                if let Some((old, _)) = prev { st.mem.free_device(&self.ctx, old); }
                let b = st.mem.alloc_device(&self.ctx, need_sel.max(4096))?;
                st.qsa_sel = Some((b, need_sel.max(4096)));
                b
            }
        };
        let (qi_vk, qi_off, _) = st.mem.resolve(q_idx)?;
        let (kpc_vk, kpc_off, _) = st.mem.resolve(idx_k_pooled_cache)?;
        let (sc_vk, sc_off, _) = st.mem.resolve(scores_buf)?;
        let (sel_vk, sel_off, _) = st.mem.resolve(sel_buf)?;
        let (d_vk, _, _) = st.mem.resolve(st.dummy_buf)?;

        let pc2 = PcQwen4Qsa {
            off0: (qi_off / 4) as u32,
            off1: (kpc_off / 4) as u32,
            off2: (sc_off / 4) as u32,
            off3: (sel_off / 4) as u32,
            off4: 0, off5: 0, off6: 0, off7: 0,
            p0: idx_dim as u32,
            p1: params.start_pos as u32,
            p2: kpool as u32,
            p3: idx_n_heads as u32,
            p4: max_top_blocks as u32,
            p5: max_pools as u32,
            p6: params.batch as u32,
            p7: 0,
            f0: 0.0, f1: 0.0,
            stage: 2,
        };
        st.eng.dispatch(
            &self.ctx,
            "qwen4_qsa",
            &[qi_vk, kpc_vk, sc_vk, sel_vk, d_vk, d_vk, d_vk, d_vk],
            &pc2,
            params.batch as u32,
            1,
            1,
        )?;

        // Step 3: Sparse Q8_0 GQA FlashAttention over selected blocks + tail
        let (q_vk, q_off, _) = st.mem.resolve(q)?;
        let (o_vk, o_off, _) = st.mem.resolve(out)?;
        let (gate_vk, gate_off, has_gate) = if let Some(gb) = q_gate {
            let (vk, off, _) = st.mem.resolve(gb)?;
            (vk, (off / 4) as u32, 1u32)
        } else {
            (d_vk, 0, 0u32)
        };
        let pc3 = PcQwen4Qsa {
            off0: (q_off / 4) as u32,
            off1: (kq_off / 4) as u32,
            off2: (ks_off / 4) as u32,
            off3: (vq_off / 4) as u32,
            off4: (vs_off / 4) as u32,
            off5: (sel_off / 4) as u32,
            off6: gate_off,
            off7: (o_off / 4) as u32,
            p0: params.n_heads as u32,
            p1: params.start_pos as u32,
            p2: kpool as u32,
            p3: params.n_kv_heads as u32,
            p4: max_top_blocks as u32,
            p5: params.head_dim as u32,
            p6: params.batch as u32,
            p7: has_gate,
            f0: 0.0, f1: 0.0,
            stage: 3,
        };
        let total_jobs = params.n_heads * params.batch;
        let jobs_per_wg = (128 / self.ctx.subgroup_size.max(4)).max(1);
        st.eng.dispatch(
            &self.ctx,
            "qwen4_qsa",
            &[q_vk, kq_vk, ks_vk, vq_vk, vs_vk, sel_vk, gate_vk, o_vk],
            &pc3,
            total_jobs.div_ceil(jobs_per_wg) as u32,
            1,
            1,
        )
    }

    fn sync_compute(&self) -> Result<()> {
        let mut st = self.lock_state()?;
        st.eng.flush(&self.ctx)?;
        st.decode_staging_dirty = false;
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// ComputeBackend implementation (CPU-side fallback + `as_gpu() -> Some(self)`)
// ---------------------------------------------------------------------------

impl ComputeBackend for VulkanBackend {
    fn info(&self) -> BackendInfo {
        BackendInfo {
            name: "vulkan",
            device: self.ctx.device_name.clone(),
            simd_isa: if self.ctx.is_software {
                "Vulkan 1.2 SPIR-V (Lavapipe SW)"
            } else {
                "Vulkan 1.2 SPIR-V Compute"
            },
            threads: 1,
        }
    }

    fn as_gpu(&self) -> Option<&dyn GpuBackend> {
        Some(self)
    }

    fn matvec(&self, weight: &TensorView<'_>, x: &[f32], out: &mut [f32]) -> Result<()> {
        let rows = weight.rows();
        let cols = weight.cols();
        let row_bytes = weight.dtype.byte_size(cols)?;
        for (r, dst) in out.iter_mut().enumerate().take(rows) {
            let row_raw = &weight.data[r * row_bytes..(r + 1) * row_bytes];
            *dst = quant::vec_dot_scalar(weight.dtype, row_raw, x)?;
        }
        Ok(())
    }

    fn rmsnorm(&self, x: &[f32], weight: &[f32], eps: f32, out: &mut [f32]) {
        let ss: f32 = x.iter().map(|v| v * v).sum();
        let scale = 1.0 / ((ss / x.len() as f32) + eps).sqrt();
        for ((o, &xv), &wv) in out.iter_mut().zip(x.iter()).zip(weight.iter()) {
            *o = xv * scale * wv;
        }
    }

    fn rope(&self, vec: &mut [f32], params: RopeParams) {
        let half = params.rot_dim / 2;
        for h in 0..params.n_heads {
            let base = h * params.head_dim;
            for i in 0..half {
                let freq = params.freq_base.powf(-((2 * i) as f32) / params.rot_dim as f32);
                let angle = params.pos as f32 * freq;
                let (s, c) = angle.sin_cos();
                let (i0, i1) = if params.neox {
                    (base + i, base + i + half)
                } else {
                    (base + 2 * i, base + 2 * i + 1)
                };
                let v0 = vec[i0];
                let v1 = vec[i1];
                vec[i0] = v0 * c - v1 * s;
                vec[i1] = v0 * s + v1 * c;
            }
        }
    }

    fn silu_mul(&self, gate: &mut [f32], up: &[f32]) {
        for (g, &u) in gate.iter_mut().zip(up.iter()) {
            *g = (*g / (1.0 + (-*g).exp())) * u;
        }
    }

    fn gelu_mul(&self, gate: &mut [f32], up: &[f32]) {
        for (g, &u) in gate.iter_mut().zip(up.iter()) {
            let inner = 0.797_884_6_f32 * (*g + 0.044715 * (*g) * (*g) * (*g));
            *g = 0.5 * (*g) * (1.0 + inner.tanh()) * u;
        }
    }

    fn softmax(&self, x: &mut [f32]) {
        let max_v = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut sum = 0.0f32;
        for v in x.iter_mut() {
            *v = (*v - max_v).exp();
            sum += *v;
        }
        let inv = 1.0 / sum;
        for v in x.iter_mut() {
            *v *= inv;
        }
    }

    fn embed_lookup(&self, embd: &TensorView<'_>, token_id: usize, out: &mut [f32]) -> Result<()> {
        let cols = embd.cols();
        let row_bytes = embd.dtype.byte_size(cols)?;
        let raw = &embd.data[token_id * row_bytes..(token_id + 1) * row_bytes];
        quant::dequantize_row(embd.dtype, raw, out)
    }
}

// ---------------------------------------------------------------------------
// Numerical Parity Tests (runs on hardware Vulkan or Lavapipe inside Docker!)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn test_backend() -> Option<VulkanBackend> {
        VulkanBackend::try_new_with_options(true).ok()
    }

    fn assert_close(a: &[f32], b: &[f32], tol: f32, label: &str) {
        assert_eq!(a.len(), b.len(), "{label}: length mismatch");
        let mut max_err = 0.0f32;
        for (i, (&x, &y)) in a.iter().zip(b.iter()).enumerate() {
            let denom = x.abs().max(y.abs()).max(1.0);
            let err = (x - y).abs() / denom;
            if err > max_err {
                max_err = err;
            }
            assert!(
                err <= tol,
                "{label}[{i}]: vulkan={x} vs ref={y} (rel_err={err} > tol={tol})"
            );
        }
        eprintln!("[vulkan-parity] {label}: PASS (max_rel_err={max_err:.2e})");
    }

    #[test]
    fn vulkan_rmsnorm_and_elemwise_parity() {
        let Some(vk) = test_backend() else {
            eprintln!("Skipping Vulkan test: no Vulkan loader in environment");
            return;
        };
        let rows = 3;
        let dim = 256;
        let x: Vec<f32> = (0..rows * dim).map(|i| ((i as f32 * 0.13).sin()) * 2.0).collect();
        let w: Vec<f32> = (0..dim).map(|i| 0.5 + (i as f32 * 0.07).cos() * 0.3).collect();

        let dx = vk.alloc_f32(x.len()).unwrap();
        let dw = vk.alloc_f32(w.len()).unwrap();
        let dout = vk.alloc_f32(x.len()).unwrap();
        vk.upload_f32(dx, &x).unwrap();
        vk.upload_f32(dw, &w).unwrap();
        vk.gpu_rmsnorm(dx, dw, dout, rows, dim, 1e-5).unwrap();
        let mut got = vec![0.0f32; x.len()];
        vk.download_f32(dout, &mut got).unwrap();

        let mut expected = vec![0.0f32; x.len()];
        for r in 0..rows {
            vk.rmsnorm(&x[r * dim..(r + 1) * dim], &w, 1e-5, &mut expected[r * dim..(r + 1) * dim]);
        }
        assert_close(&got, &expected, 1e-4, "rmsnorm");

        // silu_mul
        let mut gate_ref = x.clone();
        let up: Vec<f32> = (0..x.len()).map(|i| (i as f32 * 0.05).cos()).collect();
        vk.silu_mul(&mut gate_ref, &up);
        let dup = vk.alloc_f32(up.len()).unwrap();
        vk.upload_f32(dup, &up).unwrap();
        vk.gpu_silu_mul(dx, dup, x.len()).unwrap();
        vk.download_f32(dx, &mut got).unwrap();
        assert_close(&got, &gate_ref, 1e-4, "silu_mul");

        // argmax
        let mut logits = vec![-1.0f32; 512];
        logits[317] = 9.75;
        let dl = vk.alloc_f32(logits.len()).unwrap();
        vk.upload_f32(dl, &logits).unwrap();
        assert!(vk.gpu_argmax_record(dl, logits.len()).unwrap());
        assert_eq!(vk.gpu_argmax_read().unwrap(), 317);
    }

    #[test]
    fn vulkan_quantized_gemv_and_batch_parity() {
        let Some(vk) = test_backend() else {
            return;
        };
        let rows = 36;
        let cols = 256;
        let batch = 9; // Exercises BOTH tiled GEMM (batch >= 8) and multi-block rows!
        let x: Vec<f32> = (0..batch * cols).map(|i| ((i as f32 * 0.17).sin()) * 0.5).collect();
        let dx = vk.alloc_f32(x.len()).unwrap();
        let dout = vk.alloc_f32(batch * rows).unwrap();
        vk.upload_f32(dx, &x).unwrap();

        // Test F32, F16, Q4_0, Q8_0, Q4K, Q6K, Q5K, Q3K with deterministic synthetic bytes
        for dtype in [
            DType::F32,
            DType::F16,
            DType::Q4_0,
            DType::Q5_0,
            DType::Q8_0,
            DType::Q4K,
            DType::Q6K,
            DType::Q5K,
            DType::Q3K,
        ] {
            let row_bytes = dtype.byte_size(cols).unwrap();
            let mut raw = vec![0u8; rows * row_bytes];
            for r in 0..rows {
                let slice = &mut raw[r * row_bytes..(r + 1) * row_bytes];
                match dtype {
                    DType::F32 => {
                        for c in 0..cols {
                            let v = ((r * 31 + c) as f32 * 0.03).sin();
                            slice[c * 4..(c + 1) * 4].copy_from_slice(&v.to_le_bytes());
                        }
                    }
                    DType::F16 => {
                        // 0x3C00 = 1.0, 0xBC00 = -1.0, 0x3800 = 0.5
                        let vals: [u16; 3] = [0x3C00, 0xBC00, 0x3800];
                        for c in 0..cols {
                            let h = vals[(r + c) % 3];
                            slice[c * 2..(c + 1) * 2].copy_from_slice(&h.to_le_bytes());
                        }
                    }
                    _ => {
                        // Deterministic non-NaN quantized blocks: set f16 scale bytes to 0x3400 (0.25)
                        for (i, b) in slice.iter_mut().enumerate() {
                            *b = ((r * 37 + i * 13 + 7) & 0xFF) as u8;
                        }
                        match dtype {
                            DType::Q4_0 => {
                                for blk in slice.chunks_exact_mut(18) {
                                    blk[0..2].copy_from_slice(&0x3400u16.to_le_bytes());
                                }
                            }
                            DType::Q5_0 => {
                                for blk in slice.chunks_exact_mut(22) {
                                    blk[0..2].copy_from_slice(&0x3400u16.to_le_bytes());
                                }
                            }
                            DType::Q8_0 => {
                                for blk in slice.chunks_exact_mut(34) {
                                    blk[0..2].copy_from_slice(&0x3400u16.to_le_bytes());
                                }
                            }
                            DType::Q4K | DType::Q5K => {
                                slice[0..2].copy_from_slice(&0x3400u16.to_le_bytes());
                                slice[2..4].copy_from_slice(&0x3000u16.to_le_bytes());
                            }
                            DType::Q6K => {
                                slice[208..210].copy_from_slice(&0x3400u16.to_le_bytes());
                            }
                            DType::Q3K => {
                                slice[108..110].copy_from_slice(&0x3400u16.to_le_bytes());
                            }
                            _ => {}
                        }
                    }
                }
            }

            let dw = vk.alloc_bytes(raw.len()).unwrap();
            vk.upload_bytes(dw, &raw).unwrap();
            vk.gpu_matvec_raw(dw, dtype, rows, cols, dx, dout, batch).unwrap();
            let mut got = vec![0.0f32; batch * rows];
            vk.download_f32(dout, &mut got).unwrap();

            let mut expected = vec![0.0f32; batch * rows];
            for t in 0..batch {
                let xt = &x[t * cols..(t + 1) * cols];
                for r in 0..rows {
                    expected[t * rows + r] =
                        quant::vec_dot_scalar(dtype, &raw[r * row_bytes..(r + 1) * row_bytes], xt)
                            .unwrap();
                }
            }
            let tol = if dtype == DType::Q5K { 2e-4 } else { 1e-4 };
            assert_close(&got, &expected, tol, &format!("gemv_{dtype:?}_b{batch}"));
            vk.free_buf(dw).unwrap();
        }
    }

    #[test]
    fn vulkan_attn_gqa_q8_parity() {
        let Some(vk) = test_backend() else {
            return;
        };
        let n_heads = 4;
        let n_kv_heads = 2;
        let head_dim = 64;
        let max_seq = 16;
        let batch = 3;

        let q: Vec<f32> = (0..batch * n_heads * head_dim).map(|i| (i as f32 * 0.11).sin()).collect();
        let k: Vec<f32> = (0..batch * n_kv_heads * head_dim).map(|i| (i as f32 * 0.13).cos()).collect();
        let v: Vec<f32> = (0..batch * n_kv_heads * head_dim).map(|i| (i as f32 * 0.07).sin()).collect();

        let dq = vk.alloc_f32(q.len()).unwrap();
        let dk = vk.alloc_f32(k.len()).unwrap();
        let dv = vk.alloc_f32(v.len()).unwrap();
        let dkq = vk.alloc_bytes(max_seq * n_kv_heads * head_dim).unwrap();
        let dks = vk.alloc_f32(max_seq * n_kv_heads).unwrap();
        let dvq = vk.alloc_bytes(max_seq * n_kv_heads * head_dim).unwrap();
        let dvs = vk.alloc_f32(max_seq * n_kv_heads).unwrap();
        let dout = vk.alloc_f32(q.len()).unwrap();

        vk.upload_f32(dq, &q).unwrap();
        vk.upload_f32(dk, &k).unwrap();
        vk.upload_f32(dv, &v).unwrap();

        vk.gpu_attn_gqa_q8(
            dq, dk, dv, dkq, dks, dvq, dvs, None, dout,
            GpuAttnParams { n_heads, n_kv_heads, head_dim, start_pos: 0, batch },
        ).unwrap();

        let mut got = vec![0.0f32; q.len()];
        vk.download_f32(dout, &mut got).unwrap();

        // CPU F32 reference causal GQA attention
        let mut expected = vec![0.0f32; q.len()];
        let inv_sqrt = 1.0 / (head_dim as f32).sqrt();
        for t in 0..batch {
            for h in 0..n_heads {
                let kvh = (h * n_kv_heads) / n_heads;
                let qb = (t * n_heads + h) * head_dim;
                let mut scores = vec![0.0f32; t + 1];
                for (p, sc) in scores.iter_mut().enumerate().take(t + 1) {
                    let kb = (p * n_kv_heads + kvh) * head_dim;
                    let dot: f32 = (0..head_dim).map(|d| q[qb + d] * k[kb + d]).sum();
                    *sc = dot * inv_sqrt;
                }
                vk.softmax(&mut scores);
                for d in 0..head_dim {
                    let mut acc = 0.0f32;
                    for (p, &sc) in scores.iter().enumerate().take(t + 1) {
                        let vb = (p * n_kv_heads + kvh) * head_dim;
                        acc += sc * v[vb + d];
                    }
                    expected[qb + d] = acc;
                }
            }
        }
        // Q8_0 KV quantization introduces ~1/127 (~0.01) tolerance
        assert_close(&got, &expected, 2e-2, "attn_gqa_q8");
    }

    #[test]
    fn vulkan_qwen4exp_ops_parity() {
        let vk = match VulkanBackend::try_new_with_options(true) {
            Ok(v) => v,
            Err(_) => return,
        };
        let batch = 3usize;
        let hc = 4usize;
        let dim = 64usize;
        let hc_lr = 16usize;
        let eps = 1e-6f32;
        let sigmoid = |x: f32| 1.0f32 / (1.0f32 + (-x).exp());
        let silu = |x: f32| x * sigmoid(x);

        // 1. gemv_bf16
        let rows = 32usize;
        let cols = 64usize;
        let w_f32: Vec<f32> = (0..rows * cols).map(|i| (i as f32 * 0.13).sin() * 0.5).collect();
        let w_bf16: Vec<u8> = w_f32
            .iter()
            .flat_map(|&f| ((f.to_bits() >> 16) as u16).to_le_bytes())
            .collect();
        let x_bf: Vec<f32> = (0..batch * cols).map(|i| (i as f32 * 0.07).cos()).collect();
        let dw = vk.alloc_bytes(w_bf16.len()).unwrap();
        let dx = vk.alloc_f32(x_bf.len()).unwrap();
        let do_bf = vk.alloc_f32(batch * rows).unwrap();
        vk.upload_bytes(dw, &w_bf16).unwrap();
        vk.upload_f32(dx, &x_bf).unwrap();
        vk.gpu_matvec_raw(dw, DType::BF16, rows, cols, dx, do_bf, batch).unwrap();
        let mut got_bf = vec![0.0f32; batch * rows];
        vk.download_f32(do_bf, &mut got_bf).unwrap();
        let mut exp_bf = vec![0.0f32; batch * rows];
        for t in 0..batch {
            for r in 0..rows {
                let mut s = 0.0f32;
                for c in 0..cols {
                    let wq = f32::from_bits(w_f32[r * cols + c].to_bits() & 0xFFFF0000);
                    s += wq * x_bf[t * cols + c];
                }
                exp_bf[t * rows + r] = s;
            }
        }
        assert_close(&got_bf, &exp_bf, 1e-4, "gemv_BF16");

        // 2. hc_grouped_rmsnorm + hc_scale_silu_split + hc_pre_gated + hc_post_combine
        let x_hc: Vec<f32> = (0..batch * hc * dim).map(|i| (i as f32 * 0.11).sin()).collect();
        let w_hc: Vec<f32> = (0..hc * dim).map(|i| 0.8 + 0.2 * (i as f32 * 0.05).cos()).collect();
        let dx_hc = vk.alloc_f32(x_hc.len()).unwrap();
        let dw_hc = vk.alloc_f32(w_hc.len()).unwrap();
        let dxn = vk.alloc_f32(x_hc.len()).unwrap();
        vk.upload_f32(dx_hc, &x_hc).unwrap();
        vk.upload_f32(dw_hc, &w_hc).unwrap();
        vk.gpu_hc_grouped_rmsnorm(dx_hc, dw_hc, dxn, batch, hc, dim, eps).unwrap();
        let mut got_xn = vec![0.0f32; x_hc.len()];
        vk.download_f32(dxn, &mut got_xn).unwrap();
        let mut exp_xn = vec![0.0f32; x_hc.len()];
        for t in 0..batch {
            for c in 0..hc {
                let base = (t * hc + c) * dim;
                let ss: f32 = (0..dim).map(|i| x_hc[base + i] * x_hc[base + i]).sum();
                let inv = (ss / dim as f32 + eps).sqrt().recip();
                for i in 0..dim {
                    exp_xn[base + i] = x_hc[base + i] * inv * w_hc[c * dim + i];
                }
            }
        }
        assert_close(&got_xn, &exp_xn, 1e-4, "hc_grouped_rmsnorm");

        let lo_inj: Vec<f32> = (0..batch * (hc_lr + hc)).map(|i| (i as f32 * 0.19).sin()).collect();
        let dli = vk.alloc_f32(lo_inj.len()).unwrap();
        let dlo = vk.alloc_f32(batch * hc_lr).unwrap();
        let dinj = vk.alloc_f32(batch * hc).unwrap();
        vk.upload_f32(dli, &lo_inj).unwrap();
        vk.gpu_hc_scale_silu_split(dli, dlo, Some(dinj), batch, hc_lr, hc).unwrap();
        let mut got_lo = vec![0.0f32; batch * hc_lr];
        let mut got_inj = vec![0.0f32; batch * hc];
        vk.download_f32(dlo, &mut got_lo).unwrap();
        vk.download_f32(dinj, &mut got_inj).unwrap();
        let inv_hc = 1.0f32 / hc as f32;
        let mut exp_lo = vec![0.0f32; batch * hc_lr];
        let mut exp_inj = vec![0.0f32; batch * hc];
        for t in 0..batch {
            for i in 0..hc_lr { exp_lo[t * hc_lr + i] = silu(lo_inj[t * (hc_lr + hc) + i] * inv_hc); }
            for i in 0..hc { exp_inj[t * hc + i] = lo_inj[t * (hc_lr + hc) + hc_lr + i] * inv_hc; }
        }
        assert_close(&got_lo, &exp_lo, 1e-4, "hc_scale_silu_split_lo");
        assert_close(&got_inj, &exp_inj, 1e-4, "hc_scale_silu_split_inj");

        // 3. moe_router_topk_softmax + shared_expert_gate_add
        let n_exp = 32usize;
        let k_top = 4usize;
        let logits: Vec<f32> = (0..batch * n_exp).map(|i| (i as f32 * 0.37).sin() * 2.0).collect();
        let dlog = vk.alloc_f32(logits.len()).unwrap();
        let dtidx = vk.alloc_bytes(batch * k_top * 4).unwrap();
        let dtw = vk.alloc_f32(batch * k_top).unwrap();
        vk.upload_f32(dlog, &logits).unwrap();
        vk.gpu_moe_router_topk_softmax(dlog, dtidx, dtw, batch, n_exp, k_top, 1.0).unwrap();
        let mut got_idx_b = vec![0u8; batch * k_top * 4];
        let mut got_w = vec![0.0f32; batch * k_top];
        vk.download_bytes(dtidx, &mut got_idx_b).unwrap();
        vk.download_f32(dtw, &mut got_w).unwrap();
        let got_idx: Vec<i32> = got_idx_b.chunks_exact(4).map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        for t in 0..batch {
            let row = &logits[t * n_exp..(t + 1) * n_exp];
            let mx = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let ex: Vec<f32> = row.iter().map(|&v| (v - mx).exp()).collect();
            let sm: f32 = ex.iter().sum();
            let mut pairs: Vec<(usize, f32)> = ex.iter().enumerate().map(|(i, &v)| (i, v / sm)).collect();
            pairs.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            let sk: f32 = pairs[..k_top].iter().map(|p| p.1).sum();
            for s in 0..k_top {
                assert_eq!(got_idx[t * k_top + s] as usize, pairs[s].0, "router top_idx mismatch");
                let ew = pairs[s].1 / sk;
                assert!((got_w[t * k_top + s] - ew).abs() < 1e-4, "router top_w mismatch");
            }
        }
        eprintln!("[vulkan-parity] moe_router_topk_softmax: PASS");

        let x_in: Vec<f32> = (0..batch * dim).map(|i| (i as f32 * 0.09).sin()).collect();
        let gw: Vec<f32> = (0..dim).map(|i| (i as f32 * 0.17).cos()).collect();
        let shexp: Vec<f32> = (0..batch * dim).map(|i| (i as f32 * 0.23).sin()).collect();
        let mut moe_out: Vec<f32> = (0..batch * dim).map(|i| (i as f32 * 0.03).cos()).collect();
        let dx_in = vk.alloc_f32(x_in.len()).unwrap();
        let dgw = vk.alloc_f32(gw.len()).unwrap();
        let dsh = vk.alloc_f32(shexp.len()).unwrap();
        let dmo = vk.alloc_f32(moe_out.len()).unwrap();
        vk.upload_f32(dx_in, &x_in).unwrap();
        vk.upload_f32(dgw, &gw).unwrap();
        vk.upload_f32(dsh, &shexp).unwrap();
        vk.upload_f32(dmo, &moe_out).unwrap();
        vk.gpu_shared_expert_gate_add(dx_in, dgw, dsh, dmo, batch, dim).unwrap();
        let mut got_mo = vec![0.0f32; moe_out.len()];
        vk.download_f32(dmo, &mut got_mo).unwrap();
        for t in 0..batch {
            let dot: f32 = (0..dim).map(|i| x_in[t * dim + i] * gw[i]).sum();
            let g = sigmoid(dot);
            for i in 0..dim {
                moe_out[t * dim + i] += g * shexp[t * dim + i];
            }
        }
        assert_close(&got_mo, &moe_out, 1e-4, "shared_expert_gate_add");

        // 4. hc_pre_gated + hc_post_combine
        let gate_hc: Vec<f32> = (0..batch * hc * dim).map(|i| (i as f32 * 0.21).cos()).collect();
        let dg_hc = vk.alloc_f32(gate_hc.len()).unwrap();
        let dout_hc = vk.alloc_f32(batch * dim).unwrap();
        vk.upload_f32(dg_hc, &gate_hc).unwrap();
        vk.gpu_hc_pre_gated(dxn, dg_hc, dout_hc, batch, hc, dim).unwrap();
        let mut got_pre = vec![0.0f32; batch * dim];
        vk.download_f32(dout_hc, &mut got_pre).unwrap();
        let mut exp_pre = vec![0.0f32; batch * dim];
        for t in 0..batch {
            for d in 0..dim {
                let mut acc = 0.0f32;
                for c in 0..hc {
                    let idx = (t * hc + c) * dim + d;
                    acc += exp_xn[idx] * sigmoid(gate_hc[idx]);
                }
                exp_pre[t * dim + d] = acc / hc as f32;
            }
        }
        assert_close(&got_pre, &exp_pre, 1e-4, "hc_pre_gated");

        let mut res_hc = x_hc.clone();
        vk.gpu_hc_post_combine(dx_hc, dout_hc, dinj, batch, hc, dim).unwrap();
        let mut got_post = vec![0.0f32; res_hc.len()];
        vk.download_f32(dx_hc, &mut got_post).unwrap();
        for t in 0..batch {
            for c in 0..hc {
                let w = 2.0 * sigmoid(exp_inj[t * hc + c]);
                for d in 0..dim {
                    res_hc[(t * hc + c) * dim + d] += exp_pre[t * dim + d] * w;
                }
            }
        }
        assert_close(&got_post, &res_hc, 1e-4, "hc_post_combine");

        // 5. ple_gate_value_norm + ple_dilated_conv_silu_add
        let ple_k: Vec<f32> = (0..batch * hc * dim).map(|i| (i as f32 * 0.17).sin()).collect();
        let ple_v: Vec<f32> = (0..batch * dim).map(|i| (i as f32 * 0.29).cos()).collect();
        let dpk = vk.alloc_f32(ple_k.len()).unwrap();
        let dpv = vk.alloc_f32(ple_v.len()).unwrap();
        let dpg = vk.alloc_f32(ple_k.len()).unwrap();
        let dpci = vk.alloc_f32(ple_k.len()).unwrap();
        vk.upload_f32(dpk, &ple_k).unwrap();
        vk.upload_f32(dpv, &ple_v).unwrap();
        vk.gpu_ple_gate_value_norm(dpk, dx_hc, dpv, dw_hc, dw_hc, dw_hc, dpg, dpci, batch, hc, dim, eps).unwrap();
        let mut got_pg = vec![0.0f32; ple_k.len()];
        let mut got_pci = vec![0.0f32; ple_k.len()];
        vk.download_f32(dpg, &mut got_pg).unwrap();
        vk.download_f32(dpci, &mut got_pci).unwrap();
        let mut exp_pg = vec![0.0f32; ple_k.len()];
        let mut exp_pci = vec![0.0f32; ple_k.len()];
        for t in 0..batch {
            for c in 0..hc {
                let base = (t * hc + c) * dim;
                let ssk: f32 = (0..dim).map(|i| ple_k[base + i].powi(2)).sum();
                let ssq: f32 = (0..dim).map(|i| res_hc[base + i].powi(2)).sum();
                let ik = (ssk / dim as f32 + eps).sqrt().recip();
                let iq = (ssq / dim as f32 + eps).sqrt().recip();
                let dot: f32 = (0..dim).map(|i| (ple_k[base + i] * ik * w_hc[c * dim + i]) * (res_hc[base + i] * iq * w_hc[c * dim + i])).sum();
                let s = dot / (dim as f32).sqrt();
                let gate = sigmoid(s.signum() * s.abs().max(1e-6).sqrt());
                let mut ssg = 0.0f32;
                for i in 0..dim {
                    let gv = ple_v[t * dim + i] * gate;
                    exp_pg[base + i] = gv;
                    ssg += gv * gv;
                }
                let ig = (ssg / dim as f32 + eps).sqrt().recip();
                for i in 0..dim {
                    exp_pci[base + i] = exp_pg[base + i] * ig * w_hc[c * dim + i];
                }
            }
        }
        assert_close(&got_pg, &exp_pg, 1e-4, "ple_gate_value_norm_gated");
        assert_close(&got_pci, &exp_pci, 1e-4, "ple_gate_value_norm_convin");

        // 6. ple_dilated_conv_silu_add
        let hc_dim = hc * dim;
        let kern = 4usize;
        let dil = 3usize;
        let hist_len = (kern - 1) * dil;
        let conv_w_f32: Vec<f32> = (0..hc_dim * kern).map(|i| (i as f32 * 0.23).sin() * 0.4).collect();
        let conv_w_bf16: Vec<u8> = conv_w_f32
            .iter()
            .flat_map(|&f| ((f.to_bits() >> 16) as u16).to_le_bytes())
            .collect();
        let mut hist: Vec<f32> = (0..hist_len * hc_dim).map(|i| (i as f32 * 0.05).cos() * 0.2).collect();
        let dcw = vk.alloc_bytes(conv_w_bf16.len()).unwrap();
        let dhist = vk.alloc_f32(hist.len()).unwrap();
        vk.upload_bytes(dcw, &conv_w_bf16).unwrap();
        vk.upload_f32(dhist, &hist).unwrap();
        vk.gpu_ple_dilated_conv_silu_add(dpci, dpg, dcw, dhist, dx_hc, batch, hc_dim, kern, dil).unwrap();
        let mut got_res = vec![0.0f32; res_hc.len()];
        let mut got_hist = vec![0.0f32; hist.len()];
        vk.download_f32(dx_hc, &mut got_res).unwrap();
        vk.download_f32(dhist, &mut got_hist).unwrap();
        let old_hist = hist.clone();
        for c in 0..hc_dim {
            for t in 0..batch {
                let mut acc = 0.0f32;
                for k in 0..kern {
                    let wq = f32::from_bits(conv_w_f32[c * kern + k].to_bits() & 0xFFFF0000);
                    let src_t = t as isize - ((kern - 1 - k) * dil) as isize;
                    let xv = if src_t >= 0 {
                        exp_pci[src_t as usize * hc_dim + c]
                    } else {
                        old_hist[(hist_len as isize + src_t) as usize * hc_dim + c]
                    };
                    acc += xv * wq;
                }
                let off = t * hc_dim + c;
                res_hc[off] += exp_pg[off] + silu(acc);
            }
            for h in 0..hist_len {
                let src_t = batch as isize - hist_len as isize + h as isize;
                hist[h * hc_dim + c] = if src_t >= 0 {
                    exp_pci[src_t as usize * hc_dim + c]
                } else {
                    old_hist[(hist_len as isize + src_t) as usize * hc_dim + c]
                };
            }
        }
        assert_close(&got_res, &res_hc, 1e-4, "ple_dilated_conv_silu_add_res");
        assert_close(&got_hist, &hist, 1e-4, "ple_dilated_conv_silu_add_hist");
    }
}
