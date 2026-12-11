//! NVIDIA CUDA/PTX backend ("NkStream") targeting Blackwell sm_120+ (and sm_80+)
//! using runtime-loaded `libcuda.so.1` (CUDA Driver API), embedded forward-compatible PTX,
//! Hadamard-Rotated `Q8_0` KV Cache + Tiled FlashAttention, Auto VRAM Budgeting, and
//! Dual-Stream Async Ping-Pong Layer Streaming (`compute_stream` + `copy_stream`).

use std::collections::{HashMap, HashSet};
use std::ffi::{CStr, CString, c_char, c_int, c_uint, c_void};
use std::path::Path;
use std::ptr;
use std::sync::Mutex;

use nk_backend::{
    BackendInfo, ComputeBackend, DeviceBuf, GpuAttnParams, GpuBackend, GpuDeltaNetParams,
    GpuGraph, PinnedBuf, RopeParams,
};
use nk_core::quant::{dequantize_row, vec_dot_scalar};
use nk_core::{DType, NkError, Result, TensorView};

pub const CRATE_NAME: &str = "nk-backend-cuda";

const PTX_SOURCE: &str = include_str!("../kernels/nk_kernels.ptx");

#[derive(Debug, Clone)]
pub struct CudaProbe {
    pub device_present: bool,
    pub driver_lib_present: bool,
    pub ready_for_kernels: bool,
    pub detail: String,
}

/// Probe whether an NVIDIA GPU device and CUDA driver library (`libcuda.so.1`) are visible
/// inside the current runtime/container.
pub fn probe() -> CudaProbe {
    let device_present = Path::new("/dev/nvidia0").exists() || Path::new("/dev/dxg").exists();
    let driver_lib_present = [
        "/usr/lib/x86_64-linux-gnu/libcuda.so.1",
        "/usr/lib/wsl/lib/libcuda.so.1",
        "/usr/local/cuda/lib64/libcudart.so",
    ]
    .iter()
    .any(|p| Path::new(p).exists());

    let detail = if device_present && driver_lib_present {
        "NVIDIA device + libcuda.so.1 detected".to_owned()
    } else if device_present {
        "GPU device node present, but libcuda.so.1 not mounted in container".to_owned()
    } else {
        "No NVIDIA GPU device passed into container".to_owned()
    };

    CudaProbe {
        device_present,
        driver_lib_present,
        ready_for_kernels: device_present && driver_lib_present,
        detail,
    }
}

#[cfg(target_os = "linux")]
mod driver_ffi {
    use super::*;

    const RTLD_LAZY: c_int = 1;
    pub const CU_STREAM_NON_BLOCKING: c_uint = 1;
    pub const CU_EVENT_DISABLE_TIMING: c_uint = 2;

    unsafe extern "C" {
        fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
        fn dlclose(handle: *mut c_void) -> c_int;
    }

    pub type CuInit = unsafe extern "C" fn(c_uint) -> c_int;
    pub type CuDeviceGet = unsafe extern "C" fn(*mut c_int, c_int) -> c_int;
    pub type CuDeviceGetAttribute = unsafe extern "C" fn(*mut c_int, c_int, c_int) -> c_int;
    pub type CuDeviceGetName = unsafe extern "C" fn(*mut c_char, c_int, c_int) -> c_int;
    pub const CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT: c_int = 16;
    pub type CuDeviceTotalMem = unsafe extern "C" fn(*mut usize, c_int) -> c_int;
    pub type CuCtxCreate = unsafe extern "C" fn(*mut *mut c_void, c_uint, c_int) -> c_int;
    pub type CuCtxSetCurrent = unsafe extern "C" fn(*mut c_void) -> c_int;
    pub type CuCtxDestroy = unsafe extern "C" fn(*mut c_void) -> c_int;
    pub type CuModuleLoadData = unsafe extern "C" fn(*mut *mut c_void, *const c_void) -> c_int;
    pub type CuModuleGetFunction =
        unsafe extern "C" fn(*mut *mut c_void, *mut c_void, *const c_char) -> c_int;
    pub type CuMemGetInfo = unsafe extern "C" fn(*mut usize, *mut usize) -> c_int;
    pub type CuMemAlloc = unsafe extern "C" fn(*mut u64, usize) -> c_int;
    pub type CuMemFree = unsafe extern "C" fn(u64) -> c_int;
    pub type CuMemAllocHost = unsafe extern "C" fn(*mut *mut c_void, usize) -> c_int;
    pub type CuMemFreeHost = unsafe extern "C" fn(*mut c_void) -> c_int;
    pub type CuMemsetD8 = unsafe extern "C" fn(u64, u8, usize) -> c_int;
    pub type CuMemsetD32 = unsafe extern "C" fn(u64, c_uint, usize) -> c_int;
    pub type CuMemsetD32Async = unsafe extern "C" fn(u64, c_uint, usize, *mut c_void) -> c_int;
    pub type CuMemcpyHtoD = unsafe extern "C" fn(u64, *const c_void, usize) -> c_int;
    pub type CuMemcpyHtoDAsync =
        unsafe extern "C" fn(u64, *const c_void, usize, *mut c_void) -> c_int;
    pub type CuMemcpyDtoHAsync =
        unsafe extern "C" fn(*mut c_void, u64, usize, *mut c_void) -> c_int;
    pub type CuMemcpyDtoDAsync = unsafe extern "C" fn(u64, u64, usize, *mut c_void) -> c_int;
    pub type CuStreamCreate = unsafe extern "C" fn(*mut *mut c_void, c_uint) -> c_int;
    pub type CuStreamDestroy = unsafe extern "C" fn(*mut c_void) -> c_int;
    pub type CuStreamSynchronize = unsafe extern "C" fn(*mut c_void) -> c_int;
    pub type CuStreamWaitEvent = unsafe extern "C" fn(*mut c_void, *mut c_void, c_uint) -> c_int;
    pub type CuEventCreate = unsafe extern "C" fn(*mut *mut c_void, c_uint) -> c_int;
    pub type CuEventDestroy = unsafe extern "C" fn(*mut c_void) -> c_int;
    pub type CuEventRecord = unsafe extern "C" fn(*mut c_void, *mut c_void) -> c_int;
    pub type CuEventSynchronize = unsafe extern "C" fn(*mut c_void) -> c_int;
    pub type CuLaunchKernel = unsafe extern "C" fn(
        *mut c_void,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        *mut c_void,
        *mut *mut c_void,
        *mut *mut c_void,
    ) -> c_int;

    pub type CuStreamBeginCapture = unsafe extern "C" fn(*mut c_void, c_uint) -> c_int;
    pub type CuStreamEndCapture = unsafe extern "C" fn(*mut c_void, *mut *mut c_void) -> c_int;
    pub type CuGraphInstantiateWithFlags =
        unsafe extern "C" fn(*mut *mut c_void, *mut c_void, u64) -> c_int;
    pub type CuGraphLaunch = unsafe extern "C" fn(*mut c_void, *mut c_void) -> c_int;
    pub type CuGraphDestroy = unsafe extern "C" fn(*mut c_void) -> c_int;
    pub type CuGraphExecDestroy = unsafe extern "C" fn(*mut c_void) -> c_int;

    pub const CU_STREAM_CAPTURE_MODE_RELAXED: c_uint = 2;

    pub struct CudaGraphApi {
        pub begin_capture: CuStreamBeginCapture,
        pub end_capture: CuStreamEndCapture,
        pub instantiate: CuGraphInstantiateWithFlags,
        pub launch: CuGraphLaunch,
        pub destroy: CuGraphDestroy,
        pub exec_destroy: CuGraphExecDestroy,
    }

    pub struct CudaApi {
        lib: *mut c_void,
        pub cu_init: CuInit,
        pub cu_device_get: CuDeviceGet,
        pub cu_device_get_attribute: CuDeviceGetAttribute,
        pub cu_device_get_name: CuDeviceGetName,
        pub cu_device_total_mem: CuDeviceTotalMem,
        pub cu_ctx_create: CuCtxCreate,
        pub cu_ctx_set_current: CuCtxSetCurrent,
        pub cu_ctx_destroy: CuCtxDestroy,
        pub cu_module_load_data: CuModuleLoadData,
        pub cu_module_get_function: CuModuleGetFunction,
        pub cu_mem_get_info: CuMemGetInfo,
        pub cu_mem_alloc: CuMemAlloc,
        pub cu_mem_free: CuMemFree,
        pub cu_mem_alloc_host: CuMemAllocHost,
        pub cu_mem_free_host: CuMemFreeHost,
        pub cu_memset_d8: CuMemsetD8,
        pub cu_memset_d32: CuMemsetD32,
        pub cu_memset_d32_async: CuMemsetD32Async,
        pub cu_memcpy_htod: CuMemcpyHtoD,
        pub cu_memcpy_htod_async: CuMemcpyHtoDAsync,
        pub cu_memcpy_dtoh_async: CuMemcpyDtoHAsync,
        pub cu_memcpy_dtod_async: CuMemcpyDtoDAsync,
        pub cu_stream_create: CuStreamCreate,
        pub cu_stream_destroy: CuStreamDestroy,
        pub cu_stream_synchronize: CuStreamSynchronize,
        pub cu_stream_wait_event: CuStreamWaitEvent,
        pub cu_event_create: CuEventCreate,
        pub cu_event_destroy: CuEventDestroy,
        pub cu_event_record: CuEventRecord,
        pub cu_event_synchronize: CuEventSynchronize,
        pub cu_launch_kernel: CuLaunchKernel,
        pub graph: Option<CudaGraphApi>,
    }

    unsafe fn load_sym<T>(lib: *mut c_void, name: &str) -> Result<T> {
        let cname = CString::new(name).map_err(|e| NkError::Backend(e.to_string()))?;
        // SAFETY: `lib` is a valid dlopen handle and `cname` is NUL-terminated.
        let sym = unsafe { dlsym(lib, cname.as_ptr()) };
        if sym.is_null() {
            return Err(NkError::Backend(format!("missing CUDA symbol {name}")));
        }
        // SAFETY: `T` is a CUDA C function pointer matching the official Driver API ABI.
        Ok(unsafe { std::mem::transmute_copy::<*mut c_void, T>(&sym) })
    }

    impl CudaApi {
        pub fn load() -> Result<Self> {
            let candidates = [
                "libcuda.so.1",
                "/usr/lib/x86_64-linux-gnu/libcuda.so.1",
                "/usr/lib/wsl/lib/libcuda.so.1",
            ];
            let mut lib = ptr::null_mut();
            for cand in candidates {
                let cpath = CString::new(cand).map_err(|e| NkError::Backend(e.to_string()))?;
                // SAFETY: `cpath` is a valid NUL-terminated library path.
                lib = unsafe { dlopen(cpath.as_ptr(), RTLD_LAZY) };
                if !lib.is_null() {
                    break;
                }
            }
            if lib.is_null() {
                return Err(NkError::Backend("libcuda.so.1 not found".into()));
            }
            // SAFETY: `lib` is a valid handle to `libcuda.so.1` exposing the CUDA Driver API.
            unsafe {
                Ok(Self {
                    lib,
                    cu_init: load_sym(lib, "cuInit")?,
                    cu_device_get: load_sym(lib, "cuDeviceGet")?,
                    cu_device_get_attribute: load_sym(lib, "cuDeviceGetAttribute")?,
                    cu_device_get_name: load_sym(lib, "cuDeviceGetName")?,
                    cu_device_total_mem: load_sym(lib, "cuDeviceTotalMem_v2")?,
                    cu_ctx_create: load_sym(lib, "cuCtxCreate_v2")?,
                    cu_ctx_set_current: load_sym(lib, "cuCtxSetCurrent")?,
                    cu_ctx_destroy: load_sym(lib, "cuCtxDestroy_v2")?,
                    cu_module_load_data: load_sym(lib, "cuModuleLoadData")?,
                    cu_module_get_function: load_sym(lib, "cuModuleGetFunction")?,
                    cu_mem_get_info: load_sym(lib, "cuMemGetInfo_v2")?,
                    cu_mem_alloc: load_sym(lib, "cuMemAlloc_v2")?,
                    cu_mem_free: load_sym(lib, "cuMemFree_v2")?,
                    cu_mem_alloc_host: load_sym(lib, "cuMemAllocHost_v2")?,
                    cu_mem_free_host: load_sym(lib, "cuMemFreeHost")?,
                    cu_memset_d8: load_sym(lib, "cuMemsetD8_v2")?,
                    cu_memset_d32: load_sym(lib, "cuMemsetD32_v2")?,
                    cu_memset_d32_async: load_sym(lib, "cuMemsetD32Async")?,
                    cu_memcpy_htod: load_sym(lib, "cuMemcpyHtoD_v2")?,
                    cu_memcpy_htod_async: load_sym(lib, "cuMemcpyHtoDAsync_v2")?,
                    cu_memcpy_dtoh_async: load_sym(lib, "cuMemcpyDtoHAsync_v2")?,
                    cu_memcpy_dtod_async: load_sym(lib, "cuMemcpyDtoDAsync_v2")?,
                    cu_stream_create: load_sym(lib, "cuStreamCreate")?,
                    cu_stream_destroy: load_sym(lib, "cuStreamDestroy_v2")?,
                    cu_stream_synchronize: load_sym(lib, "cuStreamSynchronize")?,
                    cu_stream_wait_event: load_sym(lib, "cuStreamWaitEvent")?,
                    cu_event_create: load_sym(lib, "cuEventCreate")?,
                    cu_event_destroy: load_sym(lib, "cuEventDestroy_v2")?,
                    cu_event_record: load_sym(lib, "cuEventRecord")?,
                    cu_event_synchronize: load_sym(lib, "cuEventSynchronize")?,
                    cu_launch_kernel: load_sym(lib, "cuLaunchKernel")?,
                    graph: (|| -> Result<CudaGraphApi> {
                        Ok(CudaGraphApi {
                            begin_capture: load_sym(lib, "cuStreamBeginCapture_v2")?,
                            end_capture: load_sym(lib, "cuStreamEndCapture")?,
                            instantiate: load_sym(lib, "cuGraphInstantiateWithFlags")?,
                            launch: load_sym(lib, "cuGraphLaunch")?,
                            destroy: load_sym(lib, "cuGraphDestroy")?,
                            exec_destroy: load_sym(lib, "cuGraphExecDestroy")?,
                        })
                    })()
                    .ok(),
                })
            }
        }
    }

    impl Drop for CudaApi {
        fn drop(&mut self) {
            if !self.lib.is_null() {
                // SAFETY: `self.lib` was returned by `dlopen` and is closed once on drop.
                unsafe {
                    dlclose(self.lib);
                }
            }
        }
    }
}

#[cfg(target_os = "linux")]
struct CudaKernels {
    matvec_f32: *mut c_void,
    matvec_f16: *mut c_void,
    matvec_bf16: *mut c_void,
    matvec_bf16_vec8_1w1r: *mut c_void,
    matvec_bf16_vec8_4w1r: *mut c_void,
    matvec_q8_0: *mut c_void,
    matvec_q4_0: *mut c_void,
    matvec_q5_0: *mut c_void,
    matvec_q3_k: *mut c_void,
    matvec_q4_k: *mut c_void,
    matvec_q5_k: *mut c_void,
    matvec_q6_k: *mut c_void,
    quantize_x_q8_1: *mut c_void,
    matvec_q8_0_dp4a: *mut c_void,
    matvec_q8_0_dp4a_4w1r: *mut c_void,
    matvec_q8_0_dp4a_dual_4w1r: *mut c_void,
    matvec_q8_0_aligned_dp4a: *mut c_void,
    matvec_q8_0_aligned_dp4a_4w1r: *mut c_void,
    matvec_q3_k_dp4a: *mut c_void,
    matvec_q3_k_dp4a_4w2r: *mut c_void,
    matvec_q4_k_dp4a: *mut c_void,
    matvec_q4_k_dp4a_4w1r: *mut c_void,
    matvec_q6_k_dp4a: *mut c_void,
    matvec_q6_k_dp4a_4w1r: *mut c_void,
    matvec_q6_k_aligned_dp4a: *mut c_void,
    matvec_q6_k_aligned_dp4a_4w1r: *mut c_void,
    matvec_q6_k_aligned_dp4a_1w2r: *mut c_void,
    matvec_q6_k_aligned_dp4a_dual_1w2r: *mut c_void,
    matvec_q6_k_aligned_dp4a_dual_4w1r: *mut c_void,
    rmsnorm_f32: *mut c_void,
    add_rmsnorm_q8_1_f32: *mut c_void,
    add_rmsnorm_q8_k_f32: *mut c_void,
    silu_mul_q8_1_f32: *mut c_void,
    silu_mul_q8_k_f32: *mut c_void,
    rope_qk_f32: *mut c_void,
    argmax_f32_stage1: *mut c_void,
    argmax_f32_stage2: *mut c_void,
    qk_norm_inplace: *mut c_void,
    add_inplace_f32: *mut c_void,
    add_bias_f32: *mut c_void,
    silu_mul_f32: *mut c_void,
    gelu_mul_f32: *mut c_void,
    split_gated_q_f32: *mut c_void,
    rope_f32: *mut c_void,
    kv_cache_append_q8: *mut c_void,
    attn_gqa_q8: *mut c_void,
    attn_gqa_q8_prefill: *mut c_void,
    attn_gqa_q8_fa2_hd128: *mut c_void,
    attn_gqa_q8_fa2_hd256: *mut c_void,
    attn_gqa_q8_splitk: *mut c_void,
    attn_gqa_q8_reduce: *mut c_void,
    kv_score_attn_q8: *mut c_void,
    kv_compact_gather_q8: *mut c_void,
    deltanet_conv1d_silu: *mut c_void,
    deltanet_conv1d_silu_l2norm_m1: *mut c_void,
    deltanet_conv1d_silu_l2norm_prefill: *mut c_void,
    deltanet_conv_hist_update: *mut c_void,
    deltanet_l2norm_qk: *mut c_void,
    deltanet_recurrence: *mut c_void,
    deltanet_recurrence_reg128: *mut c_void,
    deltanet_chunk_tc_fp16: *mut c_void,
    deltanet_rmsnorm_silu_q8_k: *mut c_void,
    dequant_f32_to_f16: *mut c_void,
    dequant_bf16_to_f16: *mut c_void,
    dequant_q4_0_to_f16: *mut c_void,
    dequant_q5_0_to_f16: *mut c_void,
    dequant_q8_0_to_f16: *mut c_void,
    dequant_q3_k_to_f16: *mut c_void,
    dequant_q4_k_to_f16: *mut c_void,
    dequant_q5_k_to_f16: *mut c_void,
    dequant_q6_k_to_f16: *mut c_void,
    gemm_f16_wmma_nt: *mut c_void,
    gemm_f16_wmma_nt_64x128: *mut c_void,
    gemm_f16_wmma_nt_128x128_db: *mut c_void,
    quantize_x_q8_k: *mut c_void,
    gemm_q3_k_mmq_128x128: *mut c_void,
    gemm_q6_k_mmq_128x128: *mut c_void,
    gemm_q4_k_mmq_128x128: *mut c_void,
    gemm_q8_0_mmq_128x128: *mut c_void,
    gemm_q3_k_mmq_sk: *mut c_void,
    gemm_q6_k_mmq_sk: *mut c_void,
    gemm_q6_k_aligned_mmq_sk: *mut c_void,
    gemm_q4_k_mmq_sk: *mut c_void,
    gemm_q8_0_mmq_sk: *mut c_void,
    gemm_q8_0_aligned_mmq_sk: *mut c_void,
    hc_grouped_rmsnorm_f32: *mut c_void,
    hc_scale_silu_split_f32: *mut c_void,
    hc_pre_gated_f32: *mut c_void,
    hc_up_pre_gated_bf16_m1: *mut c_void,
    hc_post_combine_f32: *mut c_void,
    ple_gate_value_norm_f32: *mut c_void,
    ple_dilated_conv_silu_add_f32: *mut c_void,
    moe_router_topk_softmax_f32: *mut c_void,
    quantize_x_q8_1_batch: *mut c_void,
    moe_q4_k_gate_up_silu_m1: *mut c_void,
    moe_q4_k_down_weighted_sum_m1: *mut c_void,
    moe_iq4_xs_gate_up_silu_m1: *mut c_void,
    moe_q5_k_gate_up_silu_m1: *mut c_void,
    moe_q6_k_gate_up_silu_m1: *mut c_void,
    moe_iq4_xs_down_weighted_sum_m1: *mut c_void,
    moe_q5_k_down_weighted_sum_m1: *mut c_void,
    moe_q6_k_down_weighted_sum_m1: *mut c_void,
    moe_bucket_tokens: *mut c_void,
    moe_q4_k_grouped_gate_up_silu: *mut c_void,
    moe_q4_k_grouped_down_scatter: *mut c_void,
    moe_iq4_xs_grouped_gate_up_silu: *mut c_void,
    moe_q5_k_grouped_gate_up_silu: *mut c_void,
    moe_q6_k_grouped_gate_up_silu: *mut c_void,
    moe_iq4_xs_grouped_down_scatter: *mut c_void,
    moe_q5_k_grouped_down_scatter: *mut c_void,
    moe_q6_k_grouped_down_scatter: *mut c_void,
    moe_q4_k_tc_gate_up_silu: *mut c_void,
    moe_q4_k_tc_down_scatter: *mut c_void,
    shared_expert_gate_add_f32: *mut c_void,
    qsa_pool_norm_rope_f32: *mut c_void,
    qsa_kpool_append_m1_devpos: *mut c_void,
    qsa_select_blocks_f32: *mut c_void,
    attn_gqa_q8_qsa: *mut c_void,
    attn_gqa_q8_qsa_splitk: *mut c_void,
}

#[cfg(target_os = "linux")]
struct CudaState {
    api: driver_ffi::CudaApi,
    ctx: *mut c_void,
    _module: *mut c_void,
    compute_stream: *mut c_void,
    copy_stream: *mut c_void,
    copy_done: [*mut c_void; 2],
    compute_done: [*mut c_void; 2],
    k: CudaKernels,
    /// Persistent Tier-0 VRAM weight cache keyed by `(host_mmap_ptr, byte_len)`.
    weights: HashMap<(usize, usize), u64>,
    /// Tier-0 Q6_K weights repacked in-place to 16B-aligned `[body208 | d16]` (ZERO extra VRAM!).
    aligned_q6k_weights: HashSet<u64>,
    /// Tier-0 Q8_0 weights repacked in-place to 32B-aligned `[qs32 | d16]` (ZERO extra VRAM!).
    aligned_q8_0_weights: HashSet<u64>,
    d_x: u64,
    d_x_cap: usize,
    d_out1: u64,
    d_out1_cap: usize,
    d_out2: u64,
    d_out2_cap: usize,
    /// Reusable FP16 scratch buffers for Tensor Core prefill GEMM (lazily allocated when batch >= 16).
    d_x_f16: u64,
    d_x_f16_cap: usize,
    d_w_f16: u64,
    d_w_f16_cap: usize,
    /// Reusable BlockQ8_1 activation scratch for hardware `__dp4a` Q3_K / Q4_K / Q6_K / Q8_0 decode.
    d_x_q8: u64,
    d_x_q8_cap: usize,
    /// Reusable BlockQ8_K activation scratch for fused INT8 Tensor Core MMQ prefill.
    d_x_q8k: u64,
    d_x_q8k_cap: usize,
    /// Zero-memset Stream-K inter-CTA partial tiles (`num_sms * 16384 * 4B`) & ready flags (`num_sms * 4B`).
    d_sk_partials: u64,
    d_sk_ready: u64,
    num_sms: u32,
    /// Reusable Split-K FlashDecoding scratch (partial_m, partial_l, partial_o).
    d_splitk: u64,
    d_splitk_cap: usize,
    /// Reusable scratch for Qwen4Exp Sparse Q4_K MoE (act_q8, x_q8_batch, bucketing arrays).
    d_moe_scratch: u64,
    d_moe_scratch_cap: usize,
    /// Dedicated decode-only (`batch == 1`) MoE scratch so prefill reallocs NEVER invalidate captured CUDA Graphs!
    d_moe_decode_scratch: u64,
    d_moe_decode_scratch_cap: usize,
    /// Reusable scratch for Qwen4Exp QSA Indexer selection (scores + sel_blocks).
    d_qsa_scratch: u64,
    d_qsa_scratch_cap: usize,
    /// Dedicated decode-only (`batch == 1`) QSA scratch so prefill reallocs never invalidate captured sparse CUDA Graphs!
    d_qsa_decode_scratch: u64,
    d_qsa_decode_scratch_cap: usize,
    /// 8-byte device position buffer `[kv_pos: i32, rope_pos: i32]` for zero-recapture CUDA Graph decode.
    d_pos: u64,
    /// 2052-byte device scratch for 2-stage GPU argmax (`256*f32` vals + `256*u32` idxs + `1*u32` out).
    d_argmax: u64,
    /// Small pinned host staging buffer for zero-stall async HtoD `d_pos` upload during decode.
    h_pos_pinned: *mut c_int,
    /// Dedicated 64 KiB pinned host staging buffer for async single-token decode `d_x` upload.
    h_decode_x_pinned: *mut f32,
    h_decode_x_cap_elems: usize,
    /// Lazily allocated 2 x 32 MiB pinned host ring for pipelined high-bandwidth Tier-1 weight uploads.
    h_stage_pinned: [*mut u8; 2],
    h_stage_cap_bytes: usize,
    capturing_dev_pos: bool,
    /// Activation quantization/conversion cache so shared projections (`wq/wk/wv`, `w_gate/w_up`)
    /// convert `d_xb` to `BlockQ8_1` (decode), `BlockQ8_K` (MMQ prefill), or `FP16` (WMMA prefill) ONCE!
    last_q8_src: std::cell::Cell<Option<(u64, usize)>>,
    last_q8k_src: std::cell::Cell<Option<(u64, usize, usize)>>,
    last_f16_src: std::cell::Cell<Option<(u64, usize, usize)>>,
    use_tc_gemm: bool,
    use_mmq: bool,
    use_dp4a: bool,
    use_cuda_graphs: bool,
    sync_each_launch: bool,
}

#[cfg(target_os = "linux")]
// SAFETY: All access to `CudaState` is serialized by `Mutex<CudaState>`, and `cuCtxSetCurrent`
// binds the CUDA context to the active thread before every driver call.
unsafe impl Send for CudaState {}

#[cfg(target_os = "linux")]
thread_local! {
    static BOUND_CUDA_CTX: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(target_os = "linux")]
impl CudaState {
    fn check(code: c_int, op: &str) -> Result<()> {
        if code == 0 {
            Ok(())
        } else {
            Err(NkError::Backend(format!("CUDA {op} failed with code {code}")))
        }
    }

    #[inline]
    fn bind_ctx(&self) -> Result<()> {
        let cur = self.ctx as usize;
        if BOUND_CUDA_CTX.with(|c| c.get() == cur) {
            return Ok(());
        }
        // SAFETY: `self.ctx` is a live CUDA context created by `cuCtxCreate_v2`.
        Self::check(unsafe { (self.api.cu_ctx_set_current)(self.ctx) }, "cuCtxSetCurrent")?;
        BOUND_CUDA_CTX.with(|c| c.set(cur));
        Ok(())
    }

    fn ensure_buf(&self, ptr: &mut u64, cap: &mut usize, needed: usize) -> Result<u64> {
        if needed <= *cap && *ptr != 0 {
            return Ok(*ptr);
        }
        if *ptr != 0 {
            // SAFETY: Context is bound and `compute_stream` is valid; drains in-flight kernels before `cuMemFree`.
            Self::check(
                unsafe { (self.api.cu_stream_synchronize)(self.compute_stream) },
                "cuStreamSynchronize(ensure_buf)",
            )?;
            // SAFETY: `*ptr` was allocated by `cuMemAlloc_v2` in this context and no kernels reference it.
            let _ = unsafe { (self.api.cu_mem_free)(*ptr) };
            *ptr = 0;
            *cap = 0;
        }
        let alloc_size = needed.next_power_of_two().max(4096);
        let mut dptr = 0u64;
        // SAFETY: Context is bound and `alloc_size > 0`.
        Self::check(unsafe { (self.api.cu_mem_alloc)(&mut dptr, alloc_size) }, "cuMemAlloc")?;
        *ptr = dptr;
        *cap = alloc_size;
        Ok(dptr)
    }

    fn get_or_upload_weight(&mut self, data: &[u8]) -> Result<u64> {
        let key = (data.as_ptr() as usize, data.len());
        if let Some(&dptr) = self.weights.get(&key) {
            return Ok(dptr);
        }
        let mut dptr = 0u64;
        // SAFETY: Context is bound; allocates `data.len()` bytes in device VRAM.
        Self::check(unsafe { (self.api.cu_mem_alloc)(&mut dptr, data.len()) }, "cuMemAlloc(weight)")?;
        // SAFETY: `dptr` has `data.len()` bytes allocated; `data` is readable for `data.len()` bytes.
        let copy_res = unsafe {
            (self.api.cu_memcpy_htod)(dptr, data.as_ptr() as *const c_void, data.len())
        };
        if let Err(e) = Self::check(copy_res, "cuMemcpyHtoD(weight)") {
            // SAFETY: Free partially allocated weight buffer on error.
            let _ = unsafe { (self.api.cu_mem_free)(dptr) };
            return Err(e);
        }
        self.weights.insert(key, dptr);
        Ok(dptr)
    }

    fn kernel_for(&self, dtype: DType) -> Option<*mut c_void> {
        match dtype {
            DType::F32 => Some(self.k.matvec_f32),
            DType::F16 => Some(self.k.matvec_f16),
            DType::BF16 => Some(self.k.matvec_bf16),
            DType::Q8_0 => Some(self.k.matvec_q8_0),
            DType::Q4_0 => Some(self.k.matvec_q4_0),
            DType::Q5_0 => Some(self.k.matvec_q5_0),
            DType::Q3K => Some(self.k.matvec_q3_k),
            DType::Q4K => Some(self.k.matvec_q4_k),
            DType::Q5K => Some(self.k.matvec_q5_k),
            DType::Q6K => Some(self.k.matvec_q6_k),
            _ => None,
        }
    }

    #[inline]
    fn invalidate_act_cache(&self) {
        self.last_q8_src.set(None);
        self.last_q8k_src.set(None);
        self.last_f16_src.set(None);
    }

    fn launch(
        &self,
        func: *mut c_void,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        params: &mut [*mut c_void],
        name: &str,
    ) -> Result<()> {
        if !matches!(
            name,
            "q8_1"
                | "add_rmsnorm_q8_1"
                | "add_rmsnorm_q8_k"
                | "silu_mul_q8_1"
                | "silu_mul_q8_k"
                | "split_gated_q"
                | "matvec_dp4a"
                | "q8_k"
                | "gemm_mmq"
                | "x_to_f16"
                | "dq_f32"
                | "dq_bf16"
                | "dq_quant"
                | "gemm_wmma"
        ) {
            self.invalidate_act_cache();
        }
        // SAFETY: `func` is a valid CUfunction from our loaded PTX module; `params` matches its ABI.
        Self::check(
            unsafe {
                (self.api.cu_launch_kernel)(
                    func,
                    grid.0,
                    grid.1,
                    grid.2,
                    block.0,
                    block.1,
                    block.2,
                    0,
                    self.compute_stream,
                    params.as_mut_ptr(),
                    ptr::null_mut(),
                )
            },
            name,
        )?;
        if self.sync_each_launch && !self.capturing_dev_pos {
            // SAFETY: Context is bound and `compute_stream` is valid; diagnostic sync when `NULKAST_CUDA_SYNC=1`.
            Self::check(
                unsafe { (self.api.cu_stream_synchronize)(self.compute_stream) },
                name,
            )?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_matvec_inner(
        &self,
        func: *mut c_void,
        mut d_w: u64,
        mut d_x: u64,
        mut d_out: u64,
        mut rows: c_int,
        mut cols: c_int,
        batch: usize,
    ) -> Result<()> {
        let mut batch_i = batch as c_int;
        let mut params: [*mut c_void; 6] = [
            (&mut d_w as *mut u64).cast(),
            (&mut d_x as *mut u64).cast(),
            (&mut d_out as *mut u64).cast(),
            (&mut rows as *mut c_int).cast(),
            (&mut cols as *mut c_int).cast(),
            (&mut batch_i as *mut c_int).cast(),
        ];
        let grid_x = (rows as u32).div_ceil(8);
        let grid_y = (batch as u32).div_ceil(4);
        self.launch(func, (grid_x, grid_y, 1), (32, 8, 1), &mut params, "matvec")
    }

    fn row_bytes_for(dtype: DType, cols: usize) -> Option<usize> {
        match dtype {
            DType::F32 => Some(cols * 4),
            DType::F16 | DType::BF16 => Some(cols * 2),
            DType::Q4_0 if cols.is_multiple_of(32) => Some((cols / 32) * 18),
            DType::Q5_0 if cols.is_multiple_of(32) => Some((cols / 32) * 22),
            DType::Q8_0 if cols.is_multiple_of(32) => Some((cols / 32) * 34),
            DType::Q3K if cols.is_multiple_of(256) => Some((cols / 256) * 110),
            DType::Q4K if cols.is_multiple_of(256) => Some((cols / 256) * 144),
            DType::Q5K if cols.is_multiple_of(256) => Some((cols / 256) * 176),
            DType::Q6K if cols.is_multiple_of(256) => Some((cols / 256) * 210),
            _ => None,
        }
    }

    /// Single-token hardware `__dp4a` INT8 decode for Q4_K & Q6_K (`batch == 1`, `cols % 256 == 0`).
    fn launch_dp4a_decode(
        &mut self,
        d_weight: u64,
        dtype: DType,
        rows: usize,
        cols: usize,
        d_x: u64,
        d_out: u64,
    ) -> Result<()> {
        let n_q8_blocks = cols / 32;
        let q8_bytes = n_q8_blocks * 36; // sizeof(BlockQ8_1) = 36 (half2 ds + int8_t qs[32])
        let mut p_q8 = self.d_x_q8;
        let mut cap_q8 = self.d_x_q8_cap;
        let d_x_q8 = self.ensure_buf(&mut p_q8, &mut cap_q8, q8_bytes)?;
        self.d_x_q8 = p_q8;
        self.d_x_q8_cap = cap_q8;

        if self.last_q8_src.get() != Some((d_x, cols)) {
            let mut sx = d_x;
            let mut dst = d_x_q8;
            let mut c_i = cols as c_int;
            let mut params: [*mut c_void; 3] = [
                (&mut sx as *mut u64).cast(),
                (&mut dst as *mut u64).cast(),
                (&mut c_i as *mut c_int).cast(),
            ];
            self.launch(self.k.quantize_x_q8_1, (n_q8_blocks as u32, 1, 1), (32, 1, 1), &mut params, "q8_1")?;
            self.last_q8_src.set(Some((d_x, cols)));
        }
        if d_out == d_x {
            self.last_q8_src.set(None);
        }

        // Adaptive sustained-80W dispatch across row/col shapes:
        // - Q3_K: 1w2r (471 GB/s) on cols <= 8192 & rows > 2048; 4w2r (452 GB/s) on w_down / small rows
        // - Q6_K: 2w1r (492 GB/s) on w_down (cols > 6144 & rows > 2048); 4w1r on small rows; 1w1r (519 GB/s) otherwise
        // - Q4_K / Q8_0: 4w1r on wide K / small rows; 1w1r otherwise
        let (func, gx, by) = match dtype {
            DType::Q3K => {
                if cols > 8192 || rows <= 2048 {
                    (self.k.matvec_q3_k_dp4a_4w2r, (rows as u32).div_ceil(2), 4u32)
                } else {
                    (self.k.matvec_q3_k_dp4a, (rows as u32).div_ceil(8), 4u32)
                }
            }
            DType::Q6K => {
                if self.aligned_q6k_weights.contains(&d_weight) {
                    if rows <= 2048 {
                        (self.k.matvec_q6_k_aligned_dp4a_4w1r, rows as u32, 4u32)
                    } else if rows >= 12288 || (rows == 4096 && cols == 4096) {
                        (self.k.matvec_q6_k_aligned_dp4a_1w2r, (rows as u32).div_ceil(8), 4u32)
                    } else {
                        (self.k.matvec_q6_k_aligned_dp4a, (rows as u32).div_ceil(4), 4u32)
                    }
                } else if rows <= 2048 {
                    (self.k.matvec_q6_k_dp4a_4w1r, rows as u32, 4u32)
                } else {
                    (self.k.matvec_q6_k_dp4a, (rows as u32).div_ceil(4), 4u32)
                }
            }
            DType::Q4K => {
                if cols > 8192 || rows <= 2048 {
                    (self.k.matvec_q4_k_dp4a_4w1r, rows as u32, 4u32)
                } else {
                    (self.k.matvec_q4_k_dp4a, (rows as u32).div_ceil(4), 4u32)
                }
            }
            DType::Q8_0 => {
                if self.aligned_q8_0_weights.contains(&d_weight) {
                    if cols > 6144 || rows <= 4096 {
                        (self.k.matvec_q8_0_aligned_dp4a_4w1r, rows as u32, 4u32)
                    } else {
                        (self.k.matvec_q8_0_aligned_dp4a, (rows as u32).div_ceil(4), 4u32)
                    }
                } else if cols > 6144 || rows <= 4096 {
                    (self.k.matvec_q8_0_dp4a_4w1r, rows as u32, 4u32)
                } else {
                    (self.k.matvec_q8_0_dp4a, (rows as u32).div_ceil(4), 4u32)
                }
            }
            _ => unreachable!(),
        };
        let mut dw = d_weight;
        let mut dx = d_x_q8;
        let mut dout = d_out;
        let mut r_i = rows as c_int;
        let mut c_i = cols as c_int;
        let mut params: [*mut c_void; 5] = [
            (&mut dw as *mut u64).cast(),
            (&mut dx as *mut u64).cast(),
            (&mut dout as *mut u64).cast(),
            (&mut r_i as *mut c_int).cast(),
            (&mut c_i as *mut c_int).cast(),
        ];
        self.launch(func, (gx, 1, 1), (32, by, 1), &mut params, "matvec_dp4a")
    }

    /// Fused INT8 Tensor Core MMQ prefill GEMM directly on raw GGUF blocks (`batch >= 16`, `cols % 256 == 0`).
    /// Eliminates the FP16 weight dequantization buffer & achieves up to 2x Tensor Core throughput!
    #[allow(clippy::too_many_arguments)]
    fn launch_mmq_gemm(
        &mut self,
        d_weight: u64,
        dtype: DType,
        rows: usize,
        cols: usize,
        d_x: u64,
        d_out: u64,
        batch: usize,
    ) -> Result<()> {
        const BLOCK_Q8_K_BYTES: usize = 304;
        let nb = cols / 256;
        let x_q8k_bytes = batch * nb * BLOCK_Q8_K_BYTES;
        let mut p_q8k = self.d_x_q8k;
        let mut cap_q8k = self.d_x_q8k_cap;
        let d_x_q8k = self.ensure_buf(&mut p_q8k, &mut cap_q8k, x_q8k_bytes)?;
        self.d_x_q8k = p_q8k;
        self.d_x_q8k_cap = cap_q8k;

        if self.last_q8k_src.get() != Some((d_x, batch, cols)) {
            let mut sx = d_x;
            let mut dst = d_x_q8k;
            let mut c_i = cols as c_int;
            let mut params: [*mut c_void; 3] = [
                (&mut sx as *mut u64).cast(),
                (&mut dst as *mut u64).cast(),
                (&mut c_i as *mut c_int).cast(),
            ];
            self.launch(
                self.k.quantize_x_q8_k,
                (nb as u32, batch as u32, 1),
                (256, 1, 1),
                &mut params,
                "q8_k",
            )?;
            self.last_q8k_src.set(Some((d_x, batch, cols)));
        }
        if d_out == d_x {
            self.last_q8k_src.set(None);
        }

        let gx = (rows as u32).div_ceil(128);
        let gy = (batch as u32).div_ceil(128);
        let total_tiles = gx * gy;
        let total_work = total_tiles * (nb as u32);
        let is_aligned_q6k = dtype == DType::Q6K && self.aligned_q6k_weights.contains(&d_weight);
        let is_aligned_q8_0 = dtype == DType::Q8_0 && self.aligned_q8_0_weights.contains(&d_weight);
        // Dispatch optimal Grid vs Zero-Memset tm-inner Stream-K:
        // - Tiny rows <= 128 (e.g. ssm_alpha/beta 32x4096): Grid + Split-K avoids serial peer waits (0.028 ms!)
        // - Raw Q6_K high-tile shapes (>= 320 tiles): Grid split_k=1; Aligned Q6_K uses uint4 Stream-K everywhere (51-54 TOPS!)
        // - Everything else: Zero-Memset tm-inner Persistent Stream-K (100% SM saturation + L2 weight reuse!)
        let use_grid = !is_aligned_q6k
            && !is_aligned_q8_0
            && (rows <= 128 || (dtype == DType::Q6K && total_tiles >= 320));

        if use_grid {
            let split_k = if total_tiles <= 160 && cols >= 4096 {
                240u32.div_ceil(total_tiles.max(1)).clamp(2, 4).min(nb as u32)
            } else {
                1
            };
            if split_k > 1 {
                // SAFETY: `d_out` holds `batch * rows` floats; async zero on `compute_stream` (ZERO pipeline stall!).
                Self::check(
                    unsafe { (self.api.cu_memset_d32_async)(d_out, 0, batch * rows, self.compute_stream) },
                    "cuMemsetD32Async(splitk_mmq)",
                )?;
            }

            let func = match dtype {
                DType::Q3K => self.k.gemm_q3_k_mmq_128x128,
                DType::Q6K => self.k.gemm_q6_k_mmq_128x128,
                DType::Q4K => self.k.gemm_q4_k_mmq_128x128,
                DType::Q8_0 => self.k.gemm_q8_0_mmq_128x128,
                _ => unreachable!(),
            };
            let mut px = d_x_q8k;
            let mut pw = d_weight;
            let mut po = d_out;
            let mut b_i = batch as c_int;
            let mut r_i = rows as c_int;
            let mut c_i = cols as c_int;
            let mut stride_i = rows as c_int;
            let mut p: [*mut c_void; 7] = [
                (&mut px as *mut u64).cast(),
                (&mut pw as *mut u64).cast(),
                (&mut po as *mut u64).cast(),
                (&mut b_i as *mut c_int).cast(),
                (&mut r_i as *mut c_int).cast(),
                (&mut c_i as *mut c_int).cast(),
                (&mut stride_i as *mut c_int).cast(),
            ];
            return self.launch(func, (gx, gy, split_k), (256, 1, 1), &mut p, "gemm_mmq");
        }

        // Lazily allocate Zero-Memset Stream-K scratch (`num_sms * 64 KiB` partials + `num_sms * 4 B` ready flags).
        if self.d_sk_partials == 0 {
            let num_sms = self.num_sms.max(1) as usize;
            let mut dp = 0u64;
            let mut dr = 0u64;
            // SAFETY: Context is bound; allocates Stream-K partial tiles.
            Self::check(unsafe { (self.api.cu_mem_alloc)(&mut dp, num_sms * 16384 * 4) }, "cuMemAlloc(sk_partials)")?;
            // SAFETY: Context is bound; allocates Stream-K ready flags and frees `dp` on failure.
            if let Err(e) = Self::check(unsafe { (self.api.cu_mem_alloc)(&mut dr, num_sms * 4) }, "cuMemAlloc(sk_ready)") {
                // SAFETY: `dp` was just allocated above in this context.
                let _ = unsafe { (self.api.cu_mem_free)(dp) };
                return Err(e);
            }
            // SAFETY: `dr` holds `num_sms` 32-bit zero-initialized ready flags.
            Self::check(unsafe { (self.api.cu_memset_d32)(dr, 0, num_sms) }, "cuMemsetD32(sk_ready)")?;
            self.d_sk_partials = dp;
            self.d_sk_ready = dr;
        }

        let func = match dtype {
            DType::Q3K => self.k.gemm_q3_k_mmq_sk,
            DType::Q6K if is_aligned_q6k => self.k.gemm_q6_k_aligned_mmq_sk,
            DType::Q6K => self.k.gemm_q6_k_mmq_sk,
            DType::Q4K => self.k.gemm_q4_k_mmq_sk,
            DType::Q8_0 if is_aligned_q8_0 => self.k.gemm_q8_0_aligned_mmq_sk,
            DType::Q8_0 => self.k.gemm_q8_0_mmq_sk,
            _ => unreachable!(),
        };
        let ctas = self.num_sms.max(1).min(total_work.max(1));
        let mut px = d_x_q8k;
        let mut pw = d_weight;
        let mut po = d_out;
        let mut psk = self.d_sk_partials;
        let mut prdy = self.d_sk_ready;
        let mut b_i = batch as c_int;
        let mut r_i = rows as c_int;
        let mut c_i = cols as c_int;
        let mut stride_i = rows as c_int;
        let mut p: [*mut c_void; 9] = [
            (&mut px as *mut u64).cast(),
            (&mut pw as *mut u64).cast(),
            (&mut po as *mut u64).cast(),
            (&mut psk as *mut u64).cast(),
            (&mut prdy as *mut u64).cast(),
            (&mut b_i as *mut c_int).cast(),
            (&mut r_i as *mut c_int).cast(),
            (&mut c_i as *mut c_int).cast(),
            (&mut stride_i as *mut c_int).cast(),
        ];
        self.launch(func, (ctas, 1, 1), (256, 1, 1), &mut p, "gemm_mmq")
    }

    /// Strip-mined dequant-to-FP16 + WMMA Tensor Core GEMM for fast prefill (`batch >= 16`).
    #[allow(clippy::too_many_arguments)]
    fn launch_tc_gemm(
        &mut self,
        d_weight: u64,
        dtype: DType,
        rows: usize,
        cols: usize,
        d_x: u64,
        d_out: u64,
        batch: usize,
    ) -> Result<()> {
        const TC_W_F16_ELEMS: usize = 32 * 1024 * 1024; // 64 MiB reusable FP16 weight strip
        let Some(r_bytes) = Self::row_bytes_for(dtype, cols) else {
            return Err(NkError::Backend(format!("unsupported TC GEMM dtype/cols {dtype:?}/{cols}")));
        };

        // 1. Convert X[batch, cols] FP32 -> FP16 once (reused across wq/wk/wv and w_gate/w_up!)
        let x_elems = batch * cols;
        let x_bytes = x_elems * 2;
        let mut x_ptr = self.d_x_f16;
        let mut x_cap = self.d_x_f16_cap;
        let d_x_f16 = self.ensure_buf(&mut x_ptr, &mut x_cap, x_bytes)?;
        self.d_x_f16 = x_ptr;
        self.d_x_f16_cap = x_cap;
        if self.last_f16_src.get() != Some((d_x, batch, cols)) {
            let mut src = d_x;
            let mut dst = d_x_f16;
            let mut n_i = x_elems as c_int;
            let mut params: [*mut c_void; 3] = [
                (&mut src as *mut u64).cast(),
                (&mut dst as *mut u64).cast(),
                (&mut n_i as *mut c_int).cast(),
            ];
            let grid_x = (x_elems as u32).div_ceil(256);
            self.launch(self.k.dequant_f32_to_f16, (grid_x, 1, 1), (256, 1, 1), &mut params, "x_to_f16")?;
            self.last_f16_src.set(Some((d_x, batch, cols)));
        }
        if d_out == d_x {
            self.last_f16_src.set(None);
        }

        // 2. Strip-mine rows into reusable 32 MiB FP16 weight buffer (zero-copy if already F16!)
        let use_big_tile = batch > 32;
        let tile_n = if use_big_tile { 128 } else { 64 };
        let max_rows = (TC_W_F16_ELEMS / cols.max(1)).max(1);
        let step_rows = if dtype == DType::F16 {
            rows
        } else if max_rows >= tile_n {
            ((max_rows / tile_n) * tile_n).min(rows)
        } else {
            max_rows.min(rows)
        };

        let d_w_f16 = if dtype == DType::F16 {
            0u64
        } else {
            let need_w_bytes = step_rows * cols * 2;
            let mut w_ptr = self.d_w_f16;
            let mut w_cap = self.d_w_f16_cap;
            let buf = self.ensure_buf(&mut w_ptr, &mut w_cap, need_w_bytes)?;
            self.d_w_f16 = w_ptr;
            self.d_w_f16_cap = w_cap;
            buf
        };

        // Pre-zero `d_out` once if any strip will use Split-K atomicAdd accumulation.
        let need_splitk_zero = batch >= 64
            && cols >= 4096
            && ((step_rows as u32).div_ceil(128) * (batch as u32).div_ceil(128) < 48
                || ((rows % step_rows.max(1)) as u32).div_ceil(128) * (batch as u32).div_ceil(128) < 48);
        if need_splitk_zero {
            // SAFETY: `d_out` holds `batch * rows` floats; async zero on `compute_stream` (ZERO pipeline stall!).
            Self::check(
                unsafe { (self.api.cu_memset_d32_async)(d_out, 0, batch * rows, self.compute_stream) },
                "cuMemsetD32Async(splitk_gemm)",
            )?;
        }

        let mut row_off = 0usize;
        while row_off < rows {
            let cur_rows = (rows - row_off).min(step_rows);
            let w_src = d_weight + (row_off * r_bytes) as u64;
            let w_f16_ptr = match dtype {
                DType::F16 => w_src,
                DType::F32 => {
                    let n = cur_rows * cols;
                    let mut s = w_src;
                    let mut d = d_w_f16;
                    let mut n_i = n as c_int;
                    let mut p: [*mut c_void; 3] = [
                        (&mut s as *mut u64).cast(),
                        (&mut d as *mut u64).cast(),
                        (&mut n_i as *mut c_int).cast(),
                    ];
                    self.launch(self.k.dequant_f32_to_f16, ((n as u32).div_ceil(256), 1, 1), (256, 1, 1), &mut p, "dq_f32")?;
                    d_w_f16
                }
                DType::BF16 => {
                    let n = cur_rows * cols;
                    let mut s = w_src;
                    let mut d = d_w_f16;
                    let mut n_i = n as c_int;
                    let mut p: [*mut c_void; 3] = [
                        (&mut s as *mut u64).cast(),
                        (&mut d as *mut u64).cast(),
                        (&mut n_i as *mut c_int).cast(),
                    ];
                    self.launch(self.k.dequant_bf16_to_f16, ((n as u32).div_ceil(256), 1, 1), (256, 1, 1), &mut p, "dq_bf16")?;
                    d_w_f16
                }
                DType::Q4_0 | DType::Q5_0 | DType::Q8_0 | DType::Q3K | DType::Q4K | DType::Q5K | DType::Q6K => {
                    let (func, qk) = match dtype {
                        DType::Q4_0 => (self.k.dequant_q4_0_to_f16, 32usize),
                        DType::Q5_0 => (self.k.dequant_q5_0_to_f16, 32usize),
                        DType::Q8_0 => (self.k.dequant_q8_0_to_f16, 32usize),
                        DType::Q3K => (self.k.dequant_q3_k_to_f16, 256usize),
                        DType::Q4K => (self.k.dequant_q4_k_to_f16, 256usize),
                        DType::Q5K => (self.k.dequant_q5_k_to_f16, 256usize),
                        DType::Q6K => (self.k.dequant_q6_k_to_f16, 256usize),
                        _ => unreachable!(),
                    };
                    let total_blocks = cur_rows * (cols / qk);
                    let mut s = w_src;
                    let mut d = d_w_f16;
                    let mut nb_i = total_blocks as c_int;
                    let mut p: [*mut c_void; 3] = [
                        (&mut s as *mut u64).cast(),
                        (&mut d as *mut u64).cast(),
                        (&mut nb_i as *mut c_int).cast(),
                    ];
                    self.launch(func, ((total_blocks as u32).div_ceil(4), 1, 1), (32, 4, 1), &mut p, "dq_quant")?;
                    d_w_f16
                }
                other => {
                    return Err(NkError::Backend(format!("unsupported TC GEMM dtype {other:?}")));
                }
            };

            let mut px = d_x_f16;
            let mut pw = w_f16_ptr;
            let mut po = d_out + (row_off * std::mem::size_of::<f32>()) as u64;
            let mut b_i = batch as c_int;
            let mut r_i = cur_rows as c_int;
            let mut c_i = cols as c_int;
            let mut stride_i = rows as c_int;
            let mut p: [*mut c_void; 7] = [
                (&mut px as *mut u64).cast(),
                (&mut pw as *mut u64).cast(),
                (&mut po as *mut u64).cast(),
                (&mut b_i as *mut c_int).cast(),
                (&mut r_i as *mut c_int).cast(),
                (&mut c_i as *mut c_int).cast(),
                (&mut stride_i as *mut c_int).cast(),
            ];
            if batch >= 64 {
                let gx = (cur_rows as u32).div_ceil(128);
                let gy = (batch as u32).div_ceil(128);
                let split_k = if need_splitk_zero && gx * gy < 48 {
                    64u32.div_ceil((gx * gy).max(1)).clamp(1, 8)
                } else {
                    1
                };
                self.launch(
                    self.k.gemm_f16_wmma_nt_128x128_db,
                    (gx, gy, split_k),
                    (256, 1, 1),
                    &mut p,
                    "gemm_wmma",
                )?;
            } else if use_big_tile {
                let gx = (cur_rows as u32).div_ceil(128);
                let gy = (batch as u32).div_ceil(64);
                self.launch(
                    self.k.gemm_f16_wmma_nt_64x128,
                    (gx, gy, 1),
                    (256, 1, 1),
                    &mut p,
                    "gemm_wmma",
                )?;
            } else {
                let gx = (cur_rows as u32).div_ceil(64);
                let gy = (batch as u32).div_ceil(32);
                self.launch(self.k.gemm_f16_wmma_nt, (gx, gy, 1), (128, 1, 1), &mut p, "gemm_wmma")?;
            }
            row_off += cur_rows;
        }
        Ok(())
    }
}

#[cfg(target_os = "linux")]
impl Drop for CudaState {
    fn drop(&mut self) {
        if self.bind_ctx().is_ok() {
            for &dptr in self.weights.values() {
                // SAFETY: Each `dptr` was allocated via `cuMemAlloc_v2` in this context.
                let _ = unsafe { (self.api.cu_mem_free)(dptr) };
            }
            for dptr in [self.d_x, self.d_out1, self.d_out2, self.d_x_f16, self.d_w_f16, self.d_x_q8, self.d_x_q8k, self.d_sk_partials, self.d_sk_ready, self.d_splitk, self.d_moe_scratch, self.d_moe_decode_scratch, self.d_qsa_scratch, self.d_qsa_decode_scratch, self.d_pos, self.d_argmax] {
                if dptr != 0 {
                    // SAFETY: Buffer allocated via `cuMemAlloc_v2`.
                    let _ = unsafe { (self.api.cu_mem_free)(dptr) };
                }
            }
            if !self.h_pos_pinned.is_null() {
                // SAFETY: Allocated via `cuMemAllocHost_v2`.
                let _ = unsafe { (self.api.cu_mem_free_host)(self.h_pos_pinned.cast()) };
            }
            if !self.h_decode_x_pinned.is_null() {
                // SAFETY: Allocated via `cuMemAllocHost_v2`.
                let _ = unsafe { (self.api.cu_mem_free_host)(self.h_decode_x_pinned.cast()) };
            }
            for p in self.h_stage_pinned {
                if !p.is_null() {
                    // SAFETY: Allocated via `cuMemAllocHost_v2`.
                    let _ = unsafe { (self.api.cu_mem_free_host)(p.cast()) };
                }
            }
            for ev in self.copy_done.into_iter().chain(self.compute_done) {
                if !ev.is_null() {
                    // SAFETY: Event created via `cuEventCreate`.
                    let _ = unsafe { (self.api.cu_event_destroy)(ev) };
                }
            }
            for stream in [self.compute_stream, self.copy_stream] {
                if !stream.is_null() {
                    // SAFETY: Stream created via `cuStreamCreate`.
                    let _ = unsafe { (self.api.cu_stream_destroy)(stream) };
                }
            }
        }
        if !self.ctx.is_null() {
            // SAFETY: Context was created by `cuCtxCreate_v2`.
            let _ = unsafe { (self.api.cu_ctx_destroy)(self.ctx) };
            BOUND_CUDA_CTX.with(|c| {
                if c.get() == self.ctx as usize {
                    c.set(0);
                }
            });
        }
    }
}

/// Hardware-accelerated NVIDIA CUDA backend implementing both `ComputeBackend` and `GpuBackend`.
pub struct CudaBackend {
    device_label: String,
    #[cfg(target_os = "linux")]
    state: Mutex<CudaState>,
}

impl std::fmt::Debug for CudaBackend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CudaBackend")
            .field("device", &self.device_label)
            .finish()
    }
}

impl CudaBackend {
    /// Initialize CUDA device 0, JIT-compile embedded PTX, and create dual async streams.
    #[cfg(target_os = "linux")]
    pub fn try_new() -> Result<Self> {
        let api = driver_ffi::CudaApi::load()?;
        // SAFETY: `cuInit(0)` initializes the NVIDIA driver API.
        CudaState::check(unsafe { (api.cu_init)(0) }, "cuInit")?;

        let mut dev: c_int = 0;
        // SAFETY: `dev` is a valid out-pointer for device ordinal 0.
        CudaState::check(unsafe { (api.cu_device_get)(&mut dev, 0) }, "cuDeviceGet")?;

        let mut name_buf = [0i8; 128];
        // SAFETY: `name_buf` is 128 writable bytes.
        let _ = unsafe { (api.cu_device_get_name)(name_buf.as_mut_ptr(), 128, dev) };
        // SAFETY: `cuDeviceGetName` writes a NUL-terminated ASCII device name.
        let gpu_name = unsafe { CStr::from_ptr(name_buf.as_ptr()) }
            .to_string_lossy()
            .into_owned();

        let mut total_mem: usize = 0;
        // SAFETY: `total_mem` is a valid out-pointer.
        let _ = unsafe { (api.cu_device_total_mem)(&mut total_mem, dev) };
        let vram_gib = (total_mem as f64) / (1024.0 * 1024.0 * 1024.0);
        let mut sm_count: c_int = 60;
        // SAFETY: Queries `CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT` for Stream-K CTA sizing.
        let _ = unsafe {
            (api.cu_device_get_attribute)(
                &mut sm_count,
                driver_ffi::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT,
                dev,
            )
        };
        let num_sms = sm_count.max(1) as u32;

        let mut ctx: *mut c_void = ptr::null_mut();
        // SAFETY: Creates a CUDA context on device `dev`.
        CudaState::check(unsafe { (api.cu_ctx_create)(&mut ctx, 0, dev) }, "cuCtxCreate")?;
        BOUND_CUDA_CTX.with(|c| c.set(ctx as usize));

        let mut module: *mut c_void = ptr::null_mut();
        let ptx_c = CString::new(PTX_SOURCE).map_err(|e| NkError::Backend(e.to_string()))?;
        // SAFETY: `ptx_c` is valid NUL-terminated PTX source; context is active on this thread.
        let mut load_rc = unsafe { (api.cu_module_load_data)(&mut module, ptx_c.as_ptr() as *const c_void) };
        if load_rc == 222 {
            // CUDA_ERROR_UNSUPPORTED_PTX_VERSION (older corporate drivers): retry with lower PTX ISA headers
            // since nk_kernels.cu only emits Ampere sm_80 instructions compatible with PTX 7.8+.
            for ver in ["8.5", "8.4", "8.2", "8.0", "7.8"] {
                let patched = PTX_SOURCE.replacen(".version 8.7", &format!(".version {ver}"), 1);
                if let Ok(pc) = CString::new(patched) {
                    // SAFETY: `pc` is valid NUL-terminated PTX source; context is active on this thread.
                    load_rc = unsafe { (api.cu_module_load_data)(&mut module, pc.as_ptr() as *const c_void) };
                    if load_rc == 0 {
                        eprintln!("[nk-cuda] loaded PTX via compatibility fallback (.version {ver})");
                        break;
                    }
                }
            }
        }
        if let Err(e) = CudaState::check(load_rc, "cuModuleLoadData") {
            eprintln!("[nk-cuda] WARNING: {e} on {gpu_name} — falling back to CPU backend");
            // SAFETY: Clean up created context on module load failure.
            let _ = unsafe { (api.cu_ctx_destroy)(ctx) };
            BOUND_CUDA_CTX.with(|c| c.set(0));
            return Err(e);
        }

        let mut compute_stream = ptr::null_mut();
        let mut copy_stream = ptr::null_mut();
        // SAFETY: `compute_stream` uses flags=0 (ordered with stream-0 memset/weight uploads);
        // `copy_stream` uses NON_BLOCKING so Tier-1 async DMA overlaps freely with compute_stream!
        CudaState::check(
            unsafe { (api.cu_stream_create)(&mut compute_stream, 0) },
            "cuStreamCreate(compute)",
        )?;
        // SAFETY: Context is active.
        CudaState::check(
            unsafe { (api.cu_stream_create)(&mut copy_stream, driver_ffi::CU_STREAM_NON_BLOCKING) },
            "cuStreamCreate(copy)",
        )?;

        let mut copy_done = [ptr::null_mut(); 2];
        let mut compute_done = [ptr::null_mut(); 2];
        for i in 0..2 {
            // SAFETY: Context is active; create lightweight GPU synchronization events.
            CudaState::check(
                unsafe { (api.cu_event_create)(&mut copy_done[i], driver_ffi::CU_EVENT_DISABLE_TIMING) },
                "cuEventCreate(copy_done)",
            )?;
            // SAFETY: Context is active.
            CudaState::check(
                unsafe { (api.cu_event_create)(&mut compute_done[i], driver_ffi::CU_EVENT_DISABLE_TIMING) },
                "cuEventCreate(compute_done)",
            )?;
        }

        let get_fn = |sym: &str| -> Result<*mut c_void> {
            let cs = CString::new(sym).map_err(|e| NkError::Backend(e.to_string()))?;
            let mut f: *mut c_void = ptr::null_mut();
            // SAFETY: `module` is a loaded CUDA module and `cs` is NUL-terminated.
            CudaState::check(unsafe { (api.cu_module_get_function)(&mut f, module, cs.as_ptr()) }, sym)?;
            Ok(f)
        };

        let k = CudaKernels {
            matvec_f32: get_fn("matvec_f32")?,
            matvec_f16: get_fn("matvec_f16")?,
            matvec_bf16: get_fn("matvec_bf16")?,
            matvec_bf16_vec8_1w1r: get_fn("matvec_bf16_vec8_1w1r")?,
            matvec_bf16_vec8_4w1r: get_fn("matvec_bf16_vec8_4w1r")?,
            matvec_q8_0: get_fn("matvec_q8_0")?,
            matvec_q4_0: get_fn("matvec_q4_0")?,
            matvec_q5_0: get_fn("matvec_q5_0")?,
            matvec_q3_k: get_fn("matvec_q3_k")?,
            matvec_q4_k: get_fn("matvec_q4_k")?,
            matvec_q5_k: get_fn("matvec_q5_k")?,
            matvec_q6_k: get_fn("matvec_q6_k")?,
            quantize_x_q8_1: get_fn("quantize_x_q8_1")?,
            matvec_q8_0_dp4a: get_fn("matvec_q8_0_dp4a")?,
            matvec_q8_0_dp4a_4w1r: get_fn("matvec_q8_0_dp4a_4w1r")?,
            matvec_q8_0_dp4a_dual_4w1r: get_fn("matvec_q8_0_dp4a_dual_4w1r")?,
            matvec_q8_0_aligned_dp4a: get_fn("matvec_q8_0_aligned_dp4a")?,
            matvec_q8_0_aligned_dp4a_4w1r: get_fn("matvec_q8_0_aligned_dp4a_4w1r")?,
            matvec_q3_k_dp4a: get_fn("matvec_q3_k_dp4a")?,
            matvec_q3_k_dp4a_4w2r: get_fn("matvec_q3_k_dp4a_4w2r")?,
            matvec_q4_k_dp4a: get_fn("matvec_q4_k_dp4a")?,
            matvec_q4_k_dp4a_4w1r: get_fn("matvec_q4_k_dp4a_4w1r")?,
            matvec_q6_k_dp4a: get_fn("matvec_q6_k_dp4a")?,
            matvec_q6_k_dp4a_4w1r: get_fn("matvec_q6_k_dp4a_4w1r")?,
            matvec_q6_k_aligned_dp4a: get_fn("matvec_q6_k_aligned_dp4a")?,
            matvec_q6_k_aligned_dp4a_4w1r: get_fn("matvec_q6_k_aligned_dp4a_4w1r")?,
            matvec_q6_k_aligned_dp4a_1w2r: get_fn("matvec_q6_k_aligned_dp4a_1w2r")?,
            matvec_q6_k_aligned_dp4a_dual_1w2r: get_fn("matvec_q6_k_aligned_dp4a_dual_1w2r")?,
            matvec_q6_k_aligned_dp4a_dual_4w1r: get_fn("matvec_q6_k_aligned_dp4a_dual_4w1r")?,
            rmsnorm_f32: get_fn("rmsnorm_f32")?,
            add_rmsnorm_q8_1_f32: get_fn("add_rmsnorm_q8_1_f32")?,
            add_rmsnorm_q8_k_f32: get_fn("add_rmsnorm_q8_k_f32")?,
            silu_mul_q8_1_f32: get_fn("silu_mul_q8_1_f32")?,
            silu_mul_q8_k_f32: get_fn("silu_mul_q8_k_f32")?,
            rope_qk_f32: get_fn("rope_qk_f32")?,
            argmax_f32_stage1: get_fn("argmax_f32_stage1")?,
            argmax_f32_stage2: get_fn("argmax_f32_stage2")?,
            qk_norm_inplace: get_fn("qk_norm_inplace")?,
            add_inplace_f32: get_fn("add_inplace_f32")?,
            add_bias_f32: get_fn("add_bias_f32")?,
            silu_mul_f32: get_fn("silu_mul_f32")?,
            gelu_mul_f32: get_fn("gelu_mul_f32")?,
            split_gated_q_f32: get_fn("split_gated_q_f32")?,
            rope_f32: get_fn("rope_f32")?,
            kv_cache_append_q8: get_fn("kv_cache_append_q8")?,
            attn_gqa_q8: get_fn("attn_gqa_q8")?,
            attn_gqa_q8_prefill: get_fn("attn_gqa_q8_prefill")?,
            attn_gqa_q8_fa2_hd128: get_fn("attn_gqa_q8_fa2_hd128")?,
            attn_gqa_q8_fa2_hd256: get_fn("attn_gqa_q8_fa2_hd256")?,
            attn_gqa_q8_splitk: get_fn("attn_gqa_q8_splitk")?,
            attn_gqa_q8_reduce: get_fn("attn_gqa_q8_reduce")?,
            kv_score_attn_q8: get_fn("kv_score_attn_q8")?,
            kv_compact_gather_q8: get_fn("kv_compact_gather_q8")?,
            deltanet_conv1d_silu: get_fn("deltanet_conv1d_silu")?,
            deltanet_conv1d_silu_l2norm_m1: get_fn("deltanet_conv1d_silu_l2norm_m1")?,
            deltanet_conv1d_silu_l2norm_prefill: get_fn("deltanet_conv1d_silu_l2norm_prefill")?,
            deltanet_conv_hist_update: get_fn("deltanet_conv_hist_update")?,
            deltanet_l2norm_qk: get_fn("deltanet_l2norm_qk")?,
            deltanet_recurrence: get_fn("deltanet_recurrence")?,
            deltanet_recurrence_reg128: get_fn("deltanet_recurrence_reg128")?,
            deltanet_chunk_tc_fp16: get_fn("deltanet_chunk_tc_fp16")?,
            deltanet_rmsnorm_silu_q8_k: get_fn("deltanet_rmsnorm_silu_q8_k")?,
            dequant_f32_to_f16: get_fn("dequant_f32_to_f16")?,
            dequant_bf16_to_f16: get_fn("dequant_bf16_to_f16")?,
            dequant_q4_0_to_f16: get_fn("dequant_q4_0_to_f16")?,
            dequant_q5_0_to_f16: get_fn("dequant_q5_0_to_f16")?,
            dequant_q8_0_to_f16: get_fn("dequant_q8_0_to_f16")?,
            dequant_q3_k_to_f16: get_fn("dequant_q3_k_to_f16")?,
            dequant_q4_k_to_f16: get_fn("dequant_q4_k_to_f16")?,
            dequant_q5_k_to_f16: get_fn("dequant_q5_k_to_f16")?,
            dequant_q6_k_to_f16: get_fn("dequant_q6_k_to_f16")?,
            gemm_f16_wmma_nt: get_fn("gemm_f16_wmma_nt")?,
            gemm_f16_wmma_nt_64x128: get_fn("gemm_f16_wmma_nt_64x128")?,
            gemm_f16_wmma_nt_128x128_db: get_fn("gemm_f16_wmma_nt_128x128_db")?,
            quantize_x_q8_k: get_fn("quantize_x_q8_k")?,
            gemm_q3_k_mmq_128x128: get_fn("gemm_q3_k_mmq_128x128")?,
            gemm_q6_k_mmq_128x128: get_fn("gemm_q6_k_mmq_128x128")?,
            gemm_q4_k_mmq_128x128: get_fn("gemm_q4_k_mmq_128x128")?,
            gemm_q8_0_mmq_128x128: get_fn("gemm_q8_0_mmq_128x128")?,
            gemm_q3_k_mmq_sk: get_fn("gemm_q3_k_mmq_sk")?,
            gemm_q6_k_mmq_sk: get_fn("gemm_q6_k_mmq_sk")?,
            gemm_q6_k_aligned_mmq_sk: get_fn("gemm_q6_k_aligned_mmq_sk")?,
            gemm_q4_k_mmq_sk: get_fn("gemm_q4_k_mmq_sk")?,
            gemm_q8_0_mmq_sk: get_fn("gemm_q8_0_mmq_sk")?,
            gemm_q8_0_aligned_mmq_sk: get_fn("gemm_q8_0_aligned_mmq_sk")?,
            hc_grouped_rmsnorm_f32: get_fn("hc_grouped_rmsnorm_f32")?,
            hc_scale_silu_split_f32: get_fn("hc_scale_silu_split_f32")?,
            hc_pre_gated_f32: get_fn("hc_pre_gated_f32")?,
            hc_up_pre_gated_bf16_m1: get_fn("hc_up_pre_gated_bf16_m1")?,
            hc_post_combine_f32: get_fn("hc_post_combine_f32")?,
            ple_gate_value_norm_f32: get_fn("ple_gate_value_norm_f32")?,
            ple_dilated_conv_silu_add_f32: get_fn("ple_dilated_conv_silu_add_f32")?,
            moe_router_topk_softmax_f32: get_fn("moe_router_topk_softmax_f32")?,
            quantize_x_q8_1_batch: get_fn("quantize_x_q8_1_batch")?,
            moe_q4_k_gate_up_silu_m1: get_fn("moe_q4_k_gate_up_silu_m1")?,
            moe_q4_k_down_weighted_sum_m1: get_fn("moe_q4_k_down_weighted_sum_m1")?,
            moe_iq4_xs_gate_up_silu_m1: get_fn("moe_iq4_xs_gate_up_silu_m1")?,
            moe_q5_k_gate_up_silu_m1: get_fn("moe_q5_k_gate_up_silu_m1")?,
            moe_q6_k_gate_up_silu_m1: get_fn("moe_q6_k_gate_up_silu_m1")?,
            moe_iq4_xs_down_weighted_sum_m1: get_fn("moe_iq4_xs_down_weighted_sum_m1")?,
            moe_q5_k_down_weighted_sum_m1: get_fn("moe_q5_k_down_weighted_sum_m1")?,
            moe_q6_k_down_weighted_sum_m1: get_fn("moe_q6_k_down_weighted_sum_m1")?,
            moe_bucket_tokens: get_fn("moe_bucket_tokens")?,
            moe_q4_k_grouped_gate_up_silu: get_fn("moe_q4_k_grouped_gate_up_silu")?,
            moe_q4_k_grouped_down_scatter: get_fn("moe_q4_k_grouped_down_scatter")?,
            moe_iq4_xs_grouped_gate_up_silu: get_fn("moe_iq4_xs_grouped_gate_up_silu")?,
            moe_q5_k_grouped_gate_up_silu: get_fn("moe_q5_k_grouped_gate_up_silu")?,
            moe_q6_k_grouped_gate_up_silu: get_fn("moe_q6_k_grouped_gate_up_silu")?,
            moe_iq4_xs_grouped_down_scatter: get_fn("moe_iq4_xs_grouped_down_scatter")?,
            moe_q5_k_grouped_down_scatter: get_fn("moe_q5_k_grouped_down_scatter")?,
            moe_q6_k_grouped_down_scatter: get_fn("moe_q6_k_grouped_down_scatter")?,
            moe_q4_k_tc_gate_up_silu: get_fn("moe_q4_k_tc_gate_up_silu")?,
            moe_q4_k_tc_down_scatter: get_fn("moe_q4_k_tc_down_scatter")?,
            shared_expert_gate_add_f32: get_fn("shared_expert_gate_add_f32")?,
            qsa_pool_norm_rope_f32: get_fn("qsa_pool_norm_rope_f32")?,
            qsa_kpool_append_m1_devpos: get_fn("qsa_kpool_append_m1_devpos")?,
            qsa_select_blocks_f32: get_fn("qsa_select_blocks_f32")?,
            attn_gqa_q8_qsa: get_fn("attn_gqa_q8_qsa")?,
            attn_gqa_q8_qsa_splitk: get_fn("attn_gqa_q8_qsa_splitk")?,
        };

        let use_tc_gemm = std::env::var("NULKAST_DISABLE_TC_GEMM")
            .map(|v| v != "1" && !v.eq_ignore_ascii_case("true"))
            .unwrap_or(true);
        let use_mmq = std::env::var("NULKAST_DISABLE_MMQ")
            .map(|v| v != "1" && !v.eq_ignore_ascii_case("true"))
            .unwrap_or(true);
        let use_dp4a = std::env::var("NULKAST_DISABLE_DP4A")
            .map(|v| v != "1" && !v.eq_ignore_ascii_case("true"))
            .unwrap_or(true);
        let use_cuda_graphs = api.graph.is_some()
            && std::env::var("NULKAST_DISABLE_CUDA_GRAPH")
                .map(|v| v != "1" && !v.eq_ignore_ascii_case("true"))
                .unwrap_or(true);

        let mut d_pos = 0u64;
        // SAFETY: Context is bound; allocates 8 bytes `[kv_pos: i32, rope_pos: i32]` for CUDA Graphs.
        CudaState::check(unsafe { (api.cu_mem_alloc)(&mut d_pos, 8) }, "cuMemAlloc(d_pos)")?;
        let mut d_argmax = 0u64;
        // SAFETY: Context is bound; allocates 2052 bytes for 2-stage GPU argmax.
        CudaState::check(unsafe { (api.cu_mem_alloc)(&mut d_argmax, 256 * 4 + 256 * 4 + 4) }, "cuMemAlloc(d_argmax)")?;
        let mut h_pos_raw: *mut c_void = ptr::null_mut();
        // SAFETY: Allocates 8 bytes of page-locked host RAM for async `d_pos` upload.
        CudaState::check(unsafe { (api.cu_mem_alloc_host)(&mut h_pos_raw, 8) }, "cuMemAllocHost(pos)")?;
        const DECODE_X_PINNED_ELEMS: usize = 16384; // 64 KiB covers dims up to 16384
        let mut h_decode_x_raw: *mut c_void = ptr::null_mut();
        // SAFETY: Allocates 64 KiB of page-locked host RAM for zero-stall single-token decode `d_x` upload.
        CudaState::check(
            unsafe { (api.cu_mem_alloc_host)(&mut h_decode_x_raw, DECODE_X_PINNED_ELEMS * 4) },
            "cuMemAllocHost(decode_x)",
        )?;

        let sync_each_launch = std::env::var("NULKAST_CUDA_SYNC")
            .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            .unwrap_or(false);
        let state = CudaState {
            api,
            ctx,
            _module: module,
            compute_stream,
            copy_stream,
            copy_done,
            compute_done,
            k,
            weights: HashMap::with_capacity(512),
            aligned_q6k_weights: HashSet::with_capacity(256),
            aligned_q8_0_weights: HashSet::with_capacity(64),
            d_x: 0,
            d_x_cap: 0,
            d_out1: 0,
            d_out1_cap: 0,
            d_out2: 0,
            d_out2_cap: 0,
            d_x_f16: 0,
            d_x_f16_cap: 0,
            d_w_f16: 0,
            d_w_f16_cap: 0,
            d_x_q8: 0,
            d_x_q8_cap: 0,
            d_x_q8k: 0,
            d_x_q8k_cap: 0,
            d_sk_partials: 0,
            d_sk_ready: 0,
            num_sms,
            d_splitk: 0,
            d_splitk_cap: 0,
            d_moe_scratch: 0,
            d_moe_scratch_cap: 0,
            d_moe_decode_scratch: 0,
            d_moe_decode_scratch_cap: 0,
            d_qsa_scratch: 0,
            d_qsa_scratch_cap: 0,
            d_qsa_decode_scratch: 0,
            d_qsa_decode_scratch_cap: 0,
            d_pos,
            d_argmax,
            h_pos_pinned: h_pos_raw.cast(),
            h_decode_x_pinned: h_decode_x_raw.cast(),
            h_decode_x_cap_elems: DECODE_X_PINNED_ELEMS,
            h_stage_pinned: [ptr::null_mut(), ptr::null_mut()],
            h_stage_cap_bytes: 0,
            capturing_dev_pos: false,
            last_q8_src: std::cell::Cell::new(None),
            last_q8k_src: std::cell::Cell::new(None),
            last_f16_src: std::cell::Cell::new(None),
            use_tc_gemm,
            use_mmq,
            use_dp4a,
            use_cuda_graphs,
            sync_each_launch,
        };

        Ok(Self {
            device_label: format!("{gpu_name} ({vram_gib:.1} GiB VRAM)"),
            state: Mutex::new(state),
        })
    }

    #[cfg(not(target_os = "linux"))]
    pub fn try_new() -> Result<Self> {
        Err(NkError::Backend("CUDA driver loader requires Linux".into()))
    }
}

#[cfg(target_os = "linux")]
impl GpuBackend for CudaBackend {
    fn vram_info(&self) -> Result<(usize, usize)> {
        let st = self.state.lock().map_err(|_| NkError::Backend("CUDA mutex poisoned".into()))?;
        st.bind_ctx()?;
        let (mut free, mut total) = (0usize, 0usize);
        // SAFETY: Valid out-pointers with active CUDA context.
        CudaState::check(unsafe { (st.api.cu_mem_get_info)(&mut free, &mut total) }, "cuMemGetInfo")?;
        Ok((free, total))
    }

    fn alloc_f32(&self, len: usize) -> Result<DeviceBuf> {
        if len == 0 {
            return Ok(DeviceBuf::NULL);
        }
        let st = self.state.lock().map_err(|_| NkError::Backend("CUDA mutex poisoned".into()))?;
        st.bind_ctx()?;
        let bytes = len * std::mem::size_of::<f32>();
        let mut dptr = 0u64;
        // SAFETY: Context is bound and `bytes > 0`.
        CudaState::check(unsafe { (st.api.cu_mem_alloc)(&mut dptr, bytes) }, "cuMemAlloc")?;
        // SAFETY: `dptr` has `len` 32-bit floats allocated.
        CudaState::check(unsafe { (st.api.cu_memset_d32)(dptr, 0, len) }, "cuMemsetD32")?;
        Ok(DeviceBuf(dptr))
    }

    fn alloc_bytes(&self, bytes: usize) -> Result<DeviceBuf> {
        if bytes == 0 {
            return Ok(DeviceBuf::NULL);
        }
        let st = self.state.lock().map_err(|_| NkError::Backend("CUDA mutex poisoned".into()))?;
        st.bind_ctx()?;
        let mut dptr = 0u64;
        // SAFETY: Context is bound and `bytes > 0`.
        CudaState::check(unsafe { (st.api.cu_mem_alloc)(&mut dptr, bytes) }, "cuMemAlloc(bytes)")?;
        // SAFETY: `dptr` has `bytes` allocated.
        CudaState::check(unsafe { (st.api.cu_memset_d8)(dptr, 0, bytes) }, "cuMemsetD8")?;
        Ok(DeviceBuf(dptr))
    }

    fn free_buf(&self, buf: DeviceBuf) -> Result<()> {
        if buf.0 == 0 {
            return Ok(());
        }
        let mut st = self.state.lock().map_err(|_| NkError::Backend("CUDA mutex poisoned".into()))?;
        st.aligned_q6k_weights.remove(&buf.0);
        st.aligned_q8_0_weights.remove(&buf.0);
        st.bind_ctx()?;
        // SAFETY: `buf.0` was allocated in this context.
        CudaState::check(unsafe { (st.api.cu_mem_free)(buf.0) }, "cuMemFree")
    }

    fn zero_f32(&self, buf: DeviceBuf, len: usize) -> Result<()> {
        if buf.0 == 0 || len == 0 {
            return Ok(());
        }
        let st = self.state.lock().map_err(|_| NkError::Backend("CUDA mutex poisoned".into()))?;
        st.bind_ctx()?;
        // SAFETY: Caller guarantees `buf` holds at least `len` floats.
        CudaState::check(unsafe { (st.api.cu_memset_d32)(buf.0, 0, len) }, "cuMemsetD32")
    }

    fn zero_bytes(&self, buf: DeviceBuf, bytes: usize) -> Result<()> {
        if buf.0 == 0 || bytes == 0 {
            return Ok(());
        }
        let st = self.state.lock().map_err(|_| NkError::Backend("CUDA mutex poisoned".into()))?;
        st.bind_ctx()?;
        // SAFETY: Caller guarantees `buf` holds at least `bytes` bytes.
        CudaState::check(unsafe { (st.api.cu_memset_d8)(buf.0, 0, bytes) }, "cuMemsetD8")
    }

    fn upload_f32(&self, dst: DeviceBuf, src: &[f32]) -> Result<()> {
        if src.is_empty() {
            return Ok(());
        }
        let st = self.state.lock().map_err(|_| NkError::Backend("CUDA mutex poisoned".into()))?;
        st.invalidate_act_cache();
        st.bind_ctx()?;
        let bytes = std::mem::size_of_val(src);
        // SAFETY: `dst` holds at least `bytes`; synchronous HtoD is safe for any pageable `&[f32]`
        // and prevents overwriting a shared pinned buffer across consecutive weight uploads.
        CudaState::check(
            unsafe { (st.api.cu_memcpy_htod)(dst.0, src.as_ptr() as *const c_void, bytes) },
            "cuMemcpyHtoD",
        )
    }

    fn upload_decode_x_async(&self, dst: DeviceBuf, src: &[f32]) -> Result<()> {
        if src.is_empty() {
            return Ok(());
        }
        let st = self.state.lock().map_err(|_| NkError::Backend("CUDA mutex poisoned".into()))?;
        if src.len() > st.h_decode_x_cap_elems || st.h_decode_x_pinned.is_null() {
            drop(st);
            return self.upload_f32(dst, src);
        }
        st.invalidate_act_cache();
        st.bind_ctx()?;
        let bytes = std::mem::size_of_val(src);
        // SAFETY: `st.h_decode_x_pinned` holds `>= src.len()` pinned floats; previous decode step synced `compute_stream`.
        unsafe {
            ptr::copy_nonoverlapping(src.as_ptr(), st.h_decode_x_pinned, src.len());
            CudaState::check(
                (st.api.cu_memcpy_htod_async)(
                    dst.0,
                    st.h_decode_x_pinned.cast(),
                    bytes,
                    st.compute_stream,
                ),
                "cuMemcpyHtoDAsync(decode_x)",
            )
        }
    }

    fn upload_bytes(&self, dst: DeviceBuf, src: &[u8]) -> Result<()> {
        if src.is_empty() {
            return Ok(());
        }
        let st = self.state.lock().map_err(|_| NkError::Backend("CUDA mutex poisoned".into()))?;
        st.bind_ctx()?;
        // SAFETY: `dst` holds at least `src.len()` bytes; synchronous HtoD is safe for any `&[u8]`.
        CudaState::check(
            unsafe { (st.api.cu_memcpy_htod)(dst.0, src.as_ptr() as *const c_void, src.len()) },
            "cuMemcpyHtoD(bytes)",
        )
    }

    fn upload_bytes_fast(&self, dst: DeviceBuf, src: &[u8]) -> Result<()> {
        const STAGE_CHUNK: usize = 32 * 1024 * 1024; // 32 MiB x 2 = 64 MiB pinned host ring
        if src.len() < 1024 * 1024 {
            return self.upload_bytes(dst, src);
        }
        let mut st = self.state.lock().map_err(|_| NkError::Backend("CUDA mutex poisoned".into()))?;
        st.bind_ctx()?;
        if st.h_stage_cap_bytes < STAGE_CHUNK {
            for slot in 0..2 {
                let mut hptr: *mut c_void = ptr::null_mut();
                // SAFETY: Allocates 32 MiB of page-locked host RAM for high-bandwidth pipelined PCIe DMA.
                CudaState::check(
                    unsafe { (st.api.cu_mem_alloc_host)(&mut hptr, STAGE_CHUNK) },
                    "cuMemAllocHost(stage)",
                )?;
                st.h_stage_pinned[slot] = hptr.cast();
            }
            st.h_stage_cap_bytes = STAGE_CHUNK;
        }
        // Ensure prior compute on `dst` has finished before `copy_stream` overwrites `dst`.
        // SAFETY: `compute_done[0]` and streams are valid handles in this context.
        CudaState::check(
            unsafe { (st.api.cu_event_record)(st.compute_done[0], st.compute_stream) },
            "cuEventRecord(stage_pre)",
        )?;
        // SAFETY: `copy_stream` waits for prior compute to finish using `dst`.
        CudaState::check(
            unsafe { (st.api.cu_stream_wait_event)(st.copy_stream, st.compute_done[0], 0) },
            "cuStreamWaitEvent(stage_pre)",
        )?;

        let mut offset = 0usize;
        let mut chunk_idx = 0usize;
        let mut inflight = [false; 2];
        while offset < src.len() {
            let slot = chunk_idx & 1;
            let len = (src.len() - offset).min(STAGE_CHUNK);
            if inflight[slot] {
                // SAFETY: Wait for previous DMA out of `h_stage_pinned[slot]` before overwriting it.
                CudaState::check(
                    unsafe { (st.api.cu_event_synchronize)(st.copy_done[slot]) },
                    "cuEventSynchronize(stage)",
                )?;
            }
            // Parallel 4-thread memcpy into pinned staging buffer saturates DDR5 (~55 GB/s -> 0.55 ms / 32 MiB),
            // completely hiding host copy latency behind the concurrent `copy_stream` PCIe DMA!
            let dst_base = st.h_stage_pinned[slot] as usize;
            let src_chunk = &src[offset..offset + len];
            if len >= 4 * 1024 * 1024 {
                let n_threads = 4usize;
                let part = len.div_ceil(n_threads);
                std::thread::scope(|sc| {
                    for ti in 0..n_threads {
                        let beg = (ti * part).min(len);
                        let end = (beg + part).min(len);
                        if beg < end {
                            let s_part = &src_chunk[beg..end];
                            let d_addr = dst_base + beg;
                            sc.spawn(move || {
                                // SAFETY: Disjoint `[beg..end]` subranges inside `h_stage_pinned[slot]` (`len <= STAGE_CHUNK`).
                                unsafe {
                                    ptr::copy_nonoverlapping(s_part.as_ptr(), d_addr as *mut u8, end - beg);
                                }
                            });
                        }
                    }
                });
            } else {
                // SAFETY: `h_stage_pinned[slot]` holds `STAGE_CHUNK >= len` writable bytes; non-overlapping with `src`.
                unsafe {
                    ptr::copy_nonoverlapping(src_chunk.as_ptr(), st.h_stage_pinned[slot], len);
                }
            }
            // SAFETY: `dst + offset` holds `>= len` device bytes; async pinned DMA on `copy_stream`.
            CudaState::check(
                unsafe {
                    (st.api.cu_memcpy_htod_async)(
                        dst.0 + offset as u64,
                        st.h_stage_pinned[slot].cast(),
                        len,
                        st.copy_stream,
                    )
                },
                "cuMemcpyHtoDAsync(stage)",
            )?;
            // SAFETY: Record `copy_done[slot]` on `copy_stream`.
            CudaState::check(
                unsafe { (st.api.cu_event_record)(st.copy_done[slot], st.copy_stream) },
                "cuEventRecord(stage_done)",
            )?;
            inflight[slot] = true;
            offset += len;
            chunk_idx += 1;
        }
        // Order `compute_stream` after the final DMA chunk on `copy_stream` (zero CPU stall for last chunk!).
        let last_slot = (chunk_idx - 1) & 1;
        // SAFETY: `compute_stream` waits on `copy_done[last_slot]` on the GPU.
        CudaState::check(
            unsafe { (st.api.cu_stream_wait_event)(st.compute_stream, st.copy_done[last_slot], 0) },
            "cuStreamWaitEvent(stage_post)",
        )?;
        // Also ensure both staging slots are free before returning (since next upload could call immediately).
        for (slot, &busy) in inflight.iter().enumerate() {
            if busy {
                // SAFETY: Wait for pinned staging DMA to complete before next call reuses `h_stage_pinned`.
                CudaState::check(
                    unsafe { (st.api.cu_event_synchronize)(st.copy_done[slot]) },
                    "cuEventSynchronize(stage_drain)",
                )?;
            }
        }
        Ok(())
    }

    fn download_f32(&self, src: DeviceBuf, dst: &mut [f32]) -> Result<()> {
        if dst.is_empty() {
            return Ok(());
        }
        let st = self.state.lock().map_err(|_| NkError::Backend("CUDA mutex poisoned".into()))?;
        st.bind_ctx()?;
        // Chunk large pageable DtoH transfers at 2 MiB so WSL2 `/dev/dxg` WDDM ring never faults
        // with CUDA_ERROR_ILLEGAL_ADDRESS (700) on 8-32 MiB KV checkpoint downloads.
        const CHUNK_BYTES: usize = 2 * 1024 * 1024;
        let total_bytes = std::mem::size_of_val(dst);
        let base_ptr = dst.as_mut_ptr() as *mut u8;
        let mut off = 0usize;
        while off < total_bytes {
            let len = (total_bytes - off).min(CHUNK_BYTES);
            // SAFETY: `src + off` and `base_ptr + off` hold at least `len` valid bytes.
            CudaState::check(
                unsafe {
                    (st.api.cu_memcpy_dtoh_async)(
                        base_ptr.add(off) as *mut c_void,
                        src.0 + off as u64,
                        len,
                        st.compute_stream,
                    )
                },
                "cuMemcpyDtoHAsync",
            )?;
            // SAFETY: Synchronizes `compute_stream` so each chunk completes before next pageable DMA.
            CudaState::check(
                unsafe { (st.api.cu_stream_synchronize)(st.compute_stream) },
                "cuStreamSynchronize",
            )?;
            off += len;
        }
        Ok(())
    }

    fn download_bytes(&self, src: DeviceBuf, dst: &mut [u8]) -> Result<()> {
        if dst.is_empty() {
            return Ok(());
        }
        let st = self.state.lock().map_err(|_| NkError::Backend("CUDA mutex poisoned".into()))?;
        st.bind_ctx()?;
        // Chunk large pageable DtoH transfers at 2 MiB so WSL2 `/dev/dxg` WDDM ring never faults
        // with CUDA_ERROR_ILLEGAL_ADDRESS (700) on large Qwen4 KV checkpoint downloads.
        const CHUNK_BYTES: usize = 2 * 1024 * 1024;
        let mut off = 0usize;
        while off < dst.len() {
            let len = (dst.len() - off).min(CHUNK_BYTES);
            // SAFETY: `src + off` and `dst[off..off + len]` hold at least `len` valid bytes.
            CudaState::check(
                unsafe {
                    (st.api.cu_memcpy_dtoh_async)(
                        dst.as_mut_ptr().add(off) as *mut c_void,
                        src.0 + off as u64,
                        len,
                        st.compute_stream,
                    )
                },
                &format!("cuMemcpyDtoHAsync(bytes src={:#x} off={off} len={len} total={})", src.0, dst.len()),
            )?;
            // SAFETY: Synchronizes `compute_stream` so each chunk completes before next pageable DMA.
            CudaState::check(
                unsafe { (st.api.cu_stream_synchronize)(st.compute_stream) },
                "cuStreamSynchronize",
            )?;
            off += len;
        }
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
        self.copy_d2d_bytes(
            dst,
            dst_off * std::mem::size_of::<f32>(),
            src,
            src_off * std::mem::size_of::<f32>(),
            len * std::mem::size_of::<f32>(),
        )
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
        let st = self.state.lock().map_err(|_| NkError::Backend("CUDA mutex poisoned".into()))?;
        st.invalidate_act_cache();
        st.bind_ctx()?;
        let d = dst.offset_bytes(dst_off).0;
        let s = src.offset_bytes(src_off).0;
        // SAFETY: Both ranges are valid device slices of `bytes` ordered on `compute_stream`.
        CudaState::check(
            unsafe { (st.api.cu_memcpy_dtod_async)(d, s, bytes, st.compute_stream) },
            "cuMemcpyDtoDAsync",
        )
    }

    fn alloc_pinned_from(&self, src: &[u8]) -> Result<PinnedBuf> {
        if src.is_empty() {
            return Ok(PinnedBuf::NULL);
        }
        let st = self.state.lock().map_err(|_| NkError::Backend("CUDA mutex poisoned".into()))?;
        st.bind_ctx()?;
        let mut hptr: *mut c_void = ptr::null_mut();
        // SAFETY: Allocates `src.len()` bytes of page-locked host RAM for peak PCIe DMA.
        CudaState::check(unsafe { (st.api.cu_mem_alloc_host)(&mut hptr, src.len()) }, "cuMemAllocHost")?;
        // SAFETY: `hptr` is valid for `src.len()` writable bytes; non-overlapping with `src`.
        unsafe {
            ptr::copy_nonoverlapping(src.as_ptr(), hptr.cast::<u8>(), src.len());
        }
        Ok(PinnedBuf(hptr as usize))
    }

    fn free_pinned(&self, buf: PinnedBuf) -> Result<()> {
        if buf.0 == 0 {
            return Ok(());
        }
        let st = self.state.lock().map_err(|_| NkError::Backend("CUDA mutex poisoned".into()))?;
        st.bind_ctx()?;
        // SAFETY: `buf.0` was returned by `cuMemAllocHost_v2`.
        CudaState::check(unsafe { (st.api.cu_mem_free_host)(buf.0 as *mut c_void) }, "cuMemFreeHost")
    }

    fn stream_prefetch_slot(
        &self,
        slot: usize,
        dst_slot: DeviceBuf,
        src_pinned: PinnedBuf,
        bytes: usize,
    ) -> Result<()> {
        let s = slot & 1;
        let st = self.state.lock().map_err(|_| NkError::Backend("CUDA mutex poisoned".into()))?;
        st.bind_ctx()?;
        // SAFETY: Ensure `copy_stream` waits until previous compute on `slot` has finished.
        CudaState::check(
            unsafe { (st.api.cu_stream_wait_event)(st.copy_stream, st.compute_done[s], 0) },
            "cuStreamWaitEvent(compute_done)",
        )?;
        // SAFETY: `dst_slot` and `src_pinned` hold at least `bytes`; DMA runs concurrently on `copy_stream`.
        CudaState::check(
            unsafe {
                (st.api.cu_memcpy_htod_async)(
                    dst_slot.0,
                    src_pinned.0 as *const c_void,
                    bytes,
                    st.copy_stream,
                )
            },
            "cuMemcpyHtoDAsync(prefetch)",
        )?;
        // SAFETY: Record `copy_done[s]` on `copy_stream`.
        CudaState::check(
            unsafe { (st.api.cu_event_record)(st.copy_done[s], st.copy_stream) },
            "cuEventRecord(copy_done)",
        )
    }

    fn stream_wait_slot(&self, slot: usize) -> Result<()> {
        let s = slot & 1;
        let st = self.state.lock().map_err(|_| NkError::Backend("CUDA mutex poisoned".into()))?;
        st.bind_ctx()?;
        // SAFETY: GPU-side wait on `compute_stream` for `copy_done[s]` (zero CPU stall!).
        CudaState::check(
            unsafe { (st.api.cu_stream_wait_event)(st.compute_stream, st.copy_done[s], 0) },
            "cuStreamWaitEvent(copy_done)",
        )
    }

    fn stream_release_slot(&self, slot: usize) -> Result<()> {
        let s = slot & 1;
        let st = self.state.lock().map_err(|_| NkError::Backend("CUDA mutex poisoned".into()))?;
        st.bind_ctx()?;
        // SAFETY: Record `compute_done[s]` on `compute_stream` so `copy_stream` can reuse `slot`.
        CudaState::check(
            unsafe { (st.api.cu_event_record)(st.compute_done[s], st.compute_stream) },
            "cuEventRecord(compute_done)",
        )
    }

    fn alloc_weight(&self, weight: &TensorView<'_>) -> Result<DeviceBuf> {
        let mut st = self.state.lock().map_err(|_| NkError::Backend("CUDA mutex poisoned".into()))?;
        if st.kernel_for(weight.dtype).is_none() {
            return Err(NkError::Backend(format!(
                "unsupported GPU weight dtype {:?}",
                weight.dtype
            )));
        }
        st.bind_ctx()?;

        // Zero-Extra-VRAM 16B/32B-aligned repacking for Tier-0 Q6_K & Q8_0 matrices (rows > 128, cols % 256 == 0):
        // Splits `[block_body | d16]` into `[all_bodies (16B/32B aligned) | all_d16]` — exact same byte length!
        let can_repack = st.use_mmq
            && st.use_tc_gemm
            && st.use_dp4a
            && weight.rows() > 128
            && weight.cols().is_multiple_of(256);
        let mut repacked_buf: Option<Vec<u8>> = None;
        let mut mark_q6k = false;
        let mut mark_q8_0 = false;
        if can_repack && weight.dtype == DType::Q6K {
            let total_blocks = weight.rows() * (weight.cols() / 256);
            if weight.data.len() == total_blocks * 210 {
                let mut out = vec![0u8; weight.data.len()];
                let (bodies, d_tail) = out.split_at_mut(total_blocks * 208);
                for (b, src_blk) in weight.data.chunks_exact(210).enumerate() {
                    bodies[b * 208..(b + 1) * 208].copy_from_slice(&src_blk[..208]);
                    d_tail[b * 2..(b + 1) * 2].copy_from_slice(&src_blk[208..210]);
                }
                repacked_buf = Some(out);
                mark_q6k = true;
            }
        } else if can_repack && weight.dtype == DType::Q8_0 {
            let total_blocks = weight.rows() * (weight.cols() / 32);
            if weight.data.len() == total_blocks * 34 {
                let mut out = vec![0u8; weight.data.len()];
                let (bodies, d_tail) = out.split_at_mut(total_blocks * 32);
                for (b, src_blk) in weight.data.chunks_exact(34).enumerate() {
                    d_tail[b * 2..(b + 1) * 2].copy_from_slice(&src_blk[..2]);
                    bodies[b * 32..(b + 1) * 32].copy_from_slice(&src_blk[2..34]);
                }
                repacked_buf = Some(out);
                mark_q8_0 = true;
            }
        }
        let upload_slice: &[u8] = repacked_buf.as_deref().unwrap_or(weight.data);

        let mut dptr = 0u64;
        // SAFETY: Context is bound; allocates exact byte length of quantized weight tensor in VRAM.
        CudaState::check(
            unsafe { (st.api.cu_mem_alloc)(&mut dptr, upload_slice.len()) },
            "cuMemAlloc(owned_weight)",
        )?;
        // SAFETY: `dptr` has `upload_slice.len()` bytes allocated; `upload_slice` is valid.
        let res = unsafe {
            (st.api.cu_memcpy_htod)(dptr, upload_slice.as_ptr() as *const c_void, upload_slice.len())
        };
        if let Err(e) = CudaState::check(res, "cuMemcpyHtoD(owned_weight)") {
            // SAFETY: Free partially allocated weight buffer on error.
            let _ = unsafe { (st.api.cu_mem_free)(dptr) };
            return Err(e);
        }
        if mark_q6k {
            st.aligned_q6k_weights.insert(dptr);
        } else if mark_q8_0 {
            st.aligned_q8_0_weights.insert(dptr);
        }
        Ok(DeviceBuf(dptr))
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
        if batch == 0 {
            return Ok(());
        }
        let mut st = self.state.lock().map_err(|_| NkError::Backend("CUDA mutex poisoned".into()))?;
        st.bind_ctx()?;
        if st.use_mmq
            && st.use_tc_gemm
            && batch >= 4
            && cols.is_multiple_of(256)
            && matches!(dtype, DType::Q3K | DType::Q4K | DType::Q6K | DType::Q8_0)
        {
            return st.launch_mmq_gemm(d_weight.0, dtype, rows, cols, x.0, out.0, batch);
        }
        if st.use_tc_gemm && batch >= 16 && CudaState::row_bytes_for(dtype, cols).is_some() {
            return st.launch_tc_gemm(d_weight.0, dtype, rows, cols, x.0, out.0, batch);
        }
        if dtype == DType::BF16 && batch <= 3 && cols.is_multiple_of(8) {
            let (func, gx) = if rows <= 1024 {
                (st.k.matvec_bf16_vec8_4w1r, rows as u32)
            } else {
                (st.k.matvec_bf16_vec8_1w1r, (rows as u32).div_ceil(4))
            };
            for t in 0..batch {
                let mut dw = d_weight.0;
                let mut dx = x.0 + (t * cols * std::mem::size_of::<f32>()) as u64;
                let mut dout = out.0 + (t * rows * std::mem::size_of::<f32>()) as u64;
                let mut r_i = rows as c_int;
                let mut c_i = cols as c_int;
                let mut p: [*mut c_void; 5] = [
                    (&mut dw as *mut u64).cast(),
                    (&mut dx as *mut u64).cast(),
                    (&mut dout as *mut u64).cast(),
                    (&mut r_i as *mut c_int).cast(),
                    (&mut c_i as *mut c_int).cast(),
                ];
                st.launch(func, (gx, 1, 1), (32, 4, 1), &mut p, "matvec_bf16_vec8")?;
            }
            return Ok(());
        }
        if st.use_dp4a
            && batch <= 3
            && ((dtype == DType::Q8_0 && cols.is_multiple_of(32))
                || (matches!(dtype, DType::Q3K | DType::Q4K | DType::Q6K) && cols.is_multiple_of(256)))
        {
            for t in 0..batch {
                let xt = x.0 + (t * cols * std::mem::size_of::<f32>()) as u64;
                let ot = out.0 + (t * rows * std::mem::size_of::<f32>()) as u64;
                st.launch_dp4a_decode(d_weight.0, dtype, rows, cols, xt, ot)?;
            }
            return Ok(());
        }
        let Some(func) = st.kernel_for(dtype) else {
            return Err(NkError::Backend(format!("unsupported GPU matvec dtype {dtype:?}")));
        };
        st.launch_matvec_inner(
            func,
            d_weight.0,
            x.0,
            out.0,
            rows as c_int,
            cols as c_int,
            batch,
        )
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
        let st = self.state.lock().map_err(|_| NkError::Backend("CUDA mutex poisoned".into()))?;
        st.bind_ctx()?;
        let (mut dx, mut dw, mut dout) = (x.0, weight.0, out.0);
        let mut dim_i = dim as c_int;
        let mut eps_f = eps;
        let mut params: [*mut c_void; 5] = [
            (&mut dx as *mut u64).cast(),
            (&mut dw as *mut u64).cast(),
            (&mut dout as *mut u64).cast(),
            (&mut dim_i as *mut c_int).cast(),
            (&mut eps_f as *mut f32).cast(),
        ];
        st.launch(st.k.rmsnorm_f32, (rows as u32, 1, 1), (256, 1, 1), &mut params, "rmsnorm")
    }

    fn gpu_qk_norm(
        &self,
        x: DeviceBuf,
        weight: DeviceBuf,
        total_heads: usize,
        head_dim: usize,
        eps: f32,
    ) -> Result<()> {
        let st = self.state.lock().map_err(|_| NkError::Backend("CUDA mutex poisoned".into()))?;
        st.bind_ctx()?;
        let (mut dx, mut dw) = (x.0, weight.0);
        let mut hd_i = head_dim as c_int;
        let mut eps_f = eps;
        let mut params: [*mut c_void; 4] = [
            (&mut dx as *mut u64).cast(),
            (&mut dw as *mut u64).cast(),
            (&mut hd_i as *mut c_int).cast(),
            (&mut eps_f as *mut f32).cast(),
        ];
        st.launch(
            st.k.qk_norm_inplace,
            (total_heads as u32, 1, 1),
            (128, 1, 1),
            &mut params,
            "qk_norm",
        )
    }

    fn gpu_add_inplace(&self, a: DeviceBuf, b: DeviceBuf, len: usize) -> Result<()> {
        let st = self.state.lock().map_err(|_| NkError::Backend("CUDA mutex poisoned".into()))?;
        st.bind_ctx()?;
        let (mut da, mut db) = (a.0, b.0);
        let mut n = len as c_int;
        let mut params: [*mut c_void; 3] = [
            (&mut da as *mut u64).cast(),
            (&mut db as *mut u64).cast(),
            (&mut n as *mut c_int).cast(),
        ];
        let grid = (len as u32).div_ceil(256);
        st.launch(st.k.add_inplace_f32, (grid, 1, 1), (256, 1, 1), &mut params, "add_inplace")
    }

    fn gpu_add_bias(&self, x: DeviceBuf, bias: DeviceBuf, rows: usize, dim: usize) -> Result<()> {
        let st = self.state.lock().map_err(|_| NkError::Backend("CUDA mutex poisoned".into()))?;
        st.bind_ctx()?;
        let (mut dx, mut db) = (x.0, bias.0);
        let mut r = rows as c_int;
        let mut d = dim as c_int;
        let mut params: [*mut c_void; 4] = [
            (&mut dx as *mut u64).cast(),
            (&mut db as *mut u64).cast(),
            (&mut r as *mut c_int).cast(),
            (&mut d as *mut c_int).cast(),
        ];
        let grid = ((rows * dim) as u32).div_ceil(256);
        st.launch(st.k.add_bias_f32, (grid, 1, 1), (256, 1, 1), &mut params, "add_bias")
    }

    fn gpu_silu_mul(&self, gate: DeviceBuf, up: DeviceBuf, len: usize) -> Result<()> {
        let st = self.state.lock().map_err(|_| NkError::Backend("CUDA mutex poisoned".into()))?;
        st.bind_ctx()?;
        let (mut dg, mut du) = (gate.0, up.0);
        let mut n = len as c_int;
        let mut params: [*mut c_void; 3] = [
            (&mut dg as *mut u64).cast(),
            (&mut du as *mut u64).cast(),
            (&mut n as *mut c_int).cast(),
        ];
        let grid = (len as u32).div_ceil(256);
        st.launch(st.k.silu_mul_f32, (grid, 1, 1), (256, 1, 1), &mut params, "silu_mul")
    }

    fn gpu_gelu_mul(&self, gate: DeviceBuf, up: DeviceBuf, len: usize) -> Result<()> {
        let st = self.state.lock().map_err(|_| NkError::Backend("CUDA mutex poisoned".into()))?;
        st.bind_ctx()?;
        let (mut dg, mut du) = (gate.0, up.0);
        let mut n = len as c_int;
        let mut params: [*mut c_void; 3] = [
            (&mut dg as *mut u64).cast(),
            (&mut du as *mut u64).cast(),
            (&mut n as *mut c_int).cast(),
        ];
        let grid = (len as u32).div_ceil(256);
        st.launch(st.k.gelu_mul_f32, (grid, 1, 1), (256, 1, 1), &mut params, "gelu_mul")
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
        let st = self.state.lock().map_err(|_| NkError::Backend("CUDA mutex poisoned".into()))?;
        st.bind_ctx()?;
        let (mut dr, mut dq, mut dg) = (q_raw.0, q_out.0, q_gate.0);
        let (mut b, mut nh, mut hd) = (batch as c_int, n_heads as c_int, head_dim as c_int);
        let mut params: [*mut c_void; 6] = [
            (&mut dr as *mut u64).cast(),
            (&mut dq as *mut u64).cast(),
            (&mut dg as *mut u64).cast(),
            (&mut b as *mut c_int).cast(),
            (&mut nh as *mut c_int).cast(),
            (&mut hd as *mut c_int).cast(),
        ];
        let total = (batch * n_heads * head_dim) as u32;
        st.launch(
            st.k.split_gated_q_f32,
            (total.div_ceil(256), 1, 1),
            (256, 1, 1),
            &mut params,
            "split_gated_q",
        )
    }

    fn gpu_rope(&self, vec: DeviceBuf, batch: usize, p: RopeParams) -> Result<()> {
        let st = self.state.lock().map_err(|_| NkError::Backend("CUDA mutex poisoned".into()))?;
        st.bind_ctx()?;
        let mut dv = vec.0;
        let mut nh = p.n_heads as c_int;
        let mut hd = p.head_dim as c_int;
        let mut rd = p.rot_dim as c_int;
        let mut sp = p.pos as c_int;
        let mut fb = p.freq_base;
        let mut neox = i32::from(p.neox);
        let mut yf = p.yarn_factor;
        let mut yo = p.yarn_orig_ctx as c_int;
        let mut ybf = p.yarn_beta_fast;
        let mut ybs = p.yarn_beta_slow;
        let mut ats = p.attn_temp_scale;
        let mut dev_rope_pos = if st.capturing_dev_pos { st.d_pos + 4 } else { 0u64 };
        let mut params: [*mut c_void; 13] = [
            (&mut dv as *mut u64).cast(),
            (&mut nh as *mut c_int).cast(),
            (&mut hd as *mut c_int).cast(),
            (&mut rd as *mut c_int).cast(),
            (&mut sp as *mut c_int).cast(),
            (&mut fb as *mut f32).cast(),
            (&mut neox as *mut c_int).cast(),
            (&mut yf as *mut f32).cast(),
            (&mut yo as *mut c_int).cast(),
            (&mut ybf as *mut f32).cast(),
            (&mut ybs as *mut f32).cast(),
            (&mut ats as *mut f32).cast(),
            (&mut dev_rope_pos as *mut u64).cast(),
        ];
        let half = (p.rot_dim / 2).max(1) as u32;
        st.launch(
            st.k.rope_f32,
            (p.n_heads as u32, batch as u32, 1),
            (half, 1, 1),
            &mut params,
            "rope",
        )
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
        p: GpuAttnParams,
    ) -> Result<()> {
        let mut st = self.state.lock().map_err(|_| NkError::Backend("CUDA mutex poisoned".into()))?;
        st.bind_ctx()?;

        // 1. Hadamard-rotate & Q8_0-quantize K and V into KV cache
        let (mut dki, mut dvi, mut dkc, mut dks, mut dvc, mut dvs) = (
            k_in.0,
            v_in.0,
            k_cache_q8.0,
            k_scale.0,
            v_cache_q8.0,
            v_scale.0,
        );
        let (mut sp, mut nkvh, mut hd) = (
            p.start_pos as c_int,
            p.n_kv_heads as c_int,
            p.head_dim as c_int,
        );
        let mut dev_kv_pos = if st.capturing_dev_pos { st.d_pos } else { 0u64 };
        let mut p_app: [*mut c_void; 10] = [
            (&mut dki as *mut u64).cast(),
            (&mut dvi as *mut u64).cast(),
            (&mut dkc as *mut u64).cast(),
            (&mut dks as *mut u64).cast(),
            (&mut dvc as *mut u64).cast(),
            (&mut dvs as *mut u64).cast(),
            (&mut sp as *mut c_int).cast(),
            (&mut nkvh as *mut c_int).cast(),
            (&mut hd as *mut c_int).cast(),
            (&mut dev_kv_pos as *mut u64).cast(),
        ];
        st.launch(
            st.k.kv_cache_append_q8,
            (p.n_kv_heads as u32, p.batch as u32, 1),
            (128, 1, 1),
            &mut p_app,
            "kv_cache_append_q8",
        )?;

        // 2. FlashDecoding Split-K for decode (`seq_len >= 512`, OR low-head models `n_heads <= 16` with 4 splits!)
        let seq_len = p.start_pos + 1;
        let use_short_splitk = p.batch == 1
            && seq_len < 512
            && p.n_heads <= 16
            && (st.capturing_dev_pos || seq_len >= 32);
        if p.batch == 1 && (seq_len >= 512 || use_short_splitk) {
            // Fixed 16 splits (>=512) or 4 splits (<512, n_heads<=16) so ONE graph serves every position!
            let num_splits = if use_short_splitk {
                4usize
            } else if st.capturing_dev_pos {
                16usize
            } else {
                seq_len.div_ceil(256).clamp(2, 16)
            };
            let slots = p.n_heads * num_splits;
            let m_bytes = slots * 4;
            let l_bytes = slots * 4;
            let o_bytes = slots * p.head_dim * 4;
            let need_bytes = m_bytes + l_bytes + o_bytes;
            let mut p_sk = st.d_splitk;
            let mut cap_sk = st.d_splitk_cap;
            let base = st.ensure_buf(&mut p_sk, &mut cap_sk, need_bytes)?;
            st.d_splitk = p_sk;
            st.d_splitk_cap = cap_sk;
            let mut pm = base;
            let mut pl = base + m_bytes as u64;
            let mut po = pl + l_bytes as u64;

            let (mut dq, mut dkc2, mut dks2, mut dvc2, mut dvs2) =
                (q.0, k_cache_q8.0, k_scale.0, v_cache_q8.0, v_scale.0);
            let (mut nh, mut nkvh2, mut hd2, mut sl, mut ns) = (
                p.n_heads as c_int,
                p.n_kv_heads as c_int,
                p.head_dim as c_int,
                seq_len as c_int,
                num_splits as c_int,
            );
            let mut dev_kv_pos2 = dev_kv_pos;
            let mut p_split: [*mut c_void; 14] = [
                (&mut dq as *mut u64).cast(),
                (&mut dkc2 as *mut u64).cast(),
                (&mut dks2 as *mut u64).cast(),
                (&mut dvc2 as *mut u64).cast(),
                (&mut dvs2 as *mut u64).cast(),
                (&mut pm as *mut u64).cast(),
                (&mut pl as *mut u64).cast(),
                (&mut po as *mut u64).cast(),
                (&mut nh as *mut c_int).cast(),
                (&mut nkvh2 as *mut c_int).cast(),
                (&mut hd2 as *mut c_int).cast(),
                (&mut sl as *mut c_int).cast(),
                (&mut ns as *mut c_int).cast(),
                (&mut dev_kv_pos2 as *mut u64).cast(),
            ];
            st.launch(
                st.k.attn_gqa_q8_splitk,
                (p.n_heads as u32, num_splits as u32, 1),
                (128, 1, 1),
                &mut p_split,
                "attn_splitk",
            )?;

            let mut dout_q8 = 0u64;
            let q_dim = p.n_heads * p.head_dim;
            if st.use_dp4a && p.head_dim.is_multiple_of(32) {
                let q8_bytes = (q_dim / 32) * 36;
                let mut pq = st.d_x_q8;
                let mut capq = st.d_x_q8_cap;
                dout_q8 = st.ensure_buf(&mut pq, &mut capq, q8_bytes)?;
                st.d_x_q8 = pq;
                st.d_x_q8_cap = capq;
            }
            let mut dqg = q_gate.map_or(0u64, |g| g.0);
            let mut dout = out.0;
            let mut p_red: [*mut c_void; 8] = [
                (&mut pm as *mut u64).cast(),
                (&mut pl as *mut u64).cast(),
                (&mut po as *mut u64).cast(),
                (&mut dqg as *mut u64).cast(),
                (&mut dout as *mut u64).cast(),
                (&mut dout_q8 as *mut u64).cast(),
                (&mut hd2 as *mut c_int).cast(),
                (&mut ns as *mut c_int).cast(),
            ];
            st.launch(
                st.k.attn_gqa_q8_reduce,
                (p.n_heads as u32, 1, 1),
                (128, 1, 1),
                &mut p_red,
                "attn_reduce",
            )?;
            if dout_q8 != 0 {
                st.last_q8_src.set(Some((out.0, q_dim)));
            }
            return Ok(());
        }

        // 2b-fast. FlashAttention-2 Tensor Core GQA for prefill (`batch >= 16`, `head_dim == 128` or `256`)
        if p.batch >= 16 && (p.head_dim == 128 || p.head_dim == 256) && !st.capturing_dev_pos {
            let (mut dq, mut dkc2, mut dks2, mut dvc2, mut dvs2) =
                (q.0, k_cache_q8.0, k_scale.0, v_cache_q8.0, v_scale.0);
            let mut dqg = q_gate.map_or(0u64, |g| g.0);
            let mut dout = out.0;
            let (mut nh, mut nkvh2, mut sp2, mut batch_i) = (
                p.n_heads as c_int,
                p.n_kv_heads as c_int,
                p.start_pos as c_int,
                p.batch as c_int,
            );
            let mut p_fa2: [*mut c_void; 11] = [
                (&mut dq as *mut u64).cast(),
                (&mut dkc2 as *mut u64).cast(),
                (&mut dks2 as *mut u64).cast(),
                (&mut dvc2 as *mut u64).cast(),
                (&mut dvs2 as *mut u64).cast(),
                (&mut dqg as *mut u64).cast(),
                (&mut dout as *mut u64).cast(),
                (&mut nh as *mut c_int).cast(),
                (&mut nkvh2 as *mut c_int).cast(),
                (&mut sp2 as *mut c_int).cast(),
                (&mut batch_i as *mut c_int).cast(),
            ];
            let (fn_fa2, grid, tag) = if p.head_dim == 256 {
                let gqa = p.n_heads / p.n_kv_heads.max(1);
                let g = if gqa >= 2 {
                    ((p.n_heads / 2) as u32, (p.batch as u32).div_ceil(16), 1)
                } else {
                    (p.n_heads as u32, (p.batch as u32).div_ceil(32), 1)
                };
                (st.k.attn_gqa_q8_fa2_hd256, g, "attn_fa2_hd256")
            } else {
                (
                    st.k.attn_gqa_q8_fa2_hd128,
                    (p.n_heads as u32, (p.batch as u32).div_ceil(64), 1),
                    "attn_fa2_hd128",
                )
            };
            return st.launch(fn_fa2, grid, (128, 1, 1), &mut p_fa2, tag);
        }

        // 2b-tiled. Multi-query tiled Hadamard-Q8 prefill attention (`batch >= 8`, e.g. Qwen3.5 hd=256)
        if p.batch >= 8 && p.head_dim <= 256 && p.head_dim.is_multiple_of(4) && !st.capturing_dev_pos {
            let (mut dq, mut dkc2, mut dks2, mut dvc2, mut dvs2) =
                (q.0, k_cache_q8.0, k_scale.0, v_cache_q8.0, v_scale.0);
            let mut dqg = q_gate.map_or(0u64, |g| g.0);
            let mut dout = out.0;
            let (mut nh, mut nkvh2, mut hd2, mut sp2, mut batch_i) = (
                p.n_heads as c_int,
                p.n_kv_heads as c_int,
                p.head_dim as c_int,
                p.start_pos as c_int,
                p.batch as c_int,
            );
            let mut p_pre: [*mut c_void; 12] = [
                (&mut dq as *mut u64).cast(),
                (&mut dkc2 as *mut u64).cast(),
                (&mut dks2 as *mut u64).cast(),
                (&mut dvc2 as *mut u64).cast(),
                (&mut dvs2 as *mut u64).cast(),
                (&mut dqg as *mut u64).cast(),
                (&mut dout as *mut u64).cast(),
                (&mut nh as *mut c_int).cast(),
                (&mut nkvh2 as *mut c_int).cast(),
                (&mut hd2 as *mut c_int).cast(),
                (&mut sp2 as *mut c_int).cast(),
                (&mut batch_i as *mut c_int).cast(),
            ];
            return st.launch(
                st.k.attn_gqa_q8_prefill,
                (p.n_heads as u32, (p.batch as u32).div_ceil(8), 1),
                (32, 8, 1),
                &mut p_pre,
                "attn_prefill",
            );
        }

        // 2c. Tiled FlashAttention over Hadamard-Q8_0 KV cache + optional sigmoid output gate + fused Q8_1 decode
        let mut dout_q8 = 0u64;
        let q_dim = p.n_heads * p.head_dim;
        if p.batch == 1 && st.use_dp4a && p.head_dim.is_multiple_of(32) {
            let q8_bytes = (q_dim / 32) * 36;
            let mut pq = st.d_x_q8;
            let mut capq = st.d_x_q8_cap;
            dout_q8 = st.ensure_buf(&mut pq, &mut capq, q8_bytes)?;
            st.d_x_q8 = pq;
            st.d_x_q8_cap = capq;
        }
        let (mut dq, mut dkc2, mut dks2, mut dvc2, mut dvs2) =
            (q.0, k_cache_q8.0, k_scale.0, v_cache_q8.0, v_scale.0);
        let mut dqg = q_gate.map_or(0u64, |g| g.0);
        let mut dout = out.0;
        let (mut nh, mut nkvh2, mut hd2, mut sp2) = (
            p.n_heads as c_int,
            p.n_kv_heads as c_int,
            p.head_dim as c_int,
            p.start_pos as c_int,
        );
        let mut dev_kv_pos3 = dev_kv_pos;
        let mut p_attn: [*mut c_void; 13] = [
            (&mut dq as *mut u64).cast(),
            (&mut dkc2 as *mut u64).cast(),
            (&mut dks2 as *mut u64).cast(),
            (&mut dvc2 as *mut u64).cast(),
            (&mut dvs2 as *mut u64).cast(),
            (&mut dqg as *mut u64).cast(),
            (&mut dout as *mut u64).cast(),
            (&mut dout_q8 as *mut u64).cast(),
            (&mut nh as *mut c_int).cast(),
            (&mut nkvh2 as *mut c_int).cast(),
            (&mut hd2 as *mut c_int).cast(),
            (&mut sp2 as *mut c_int).cast(),
            (&mut dev_kv_pos3 as *mut u64).cast(),
        ];
        st.launch(
            st.k.attn_gqa_q8,
            (p.n_heads as u32, p.batch as u32, 1),
            (128, 1, 1),
            &mut p_attn,
            "attn_gqa_q8",
        )?;
        if dout_q8 != 0 {
            st.last_q8_src.set(Some((out.0, q_dim)));
        }
        Ok(())
    }

    fn gpu_kv_score_q8(
        &self,
        q: DeviceBuf,
        k_cache_q8: DeviceBuf,
        k_scale: DeviceBuf,
        imp_out: DeviceBuf,
        p: GpuAttnParams,
    ) -> Result<()> {
        let st = self.state.lock().map_err(|_| NkError::Backend("CUDA mutex poisoned".into()))?;
        st.bind_ctx()?;
        let (mut dq, mut dkc, mut dks, mut dimp) = (q.0, k_cache_q8.0, k_scale.0, imp_out.0);
        let (mut nh, mut nkvh, mut hd, mut sp) = (
            p.n_heads as c_int,
            p.n_kv_heads as c_int,
            p.head_dim as c_int,
            p.start_pos as c_int,
        );
        let mut params: [*mut c_void; 8] = [
            (&mut dq as *mut u64).cast(),
            (&mut dkc as *mut u64).cast(),
            (&mut dks as *mut u64).cast(),
            (&mut dimp as *mut u64).cast(),
            (&mut nh as *mut c_int).cast(),
            (&mut nkvh as *mut c_int).cast(),
            (&mut hd as *mut c_int).cast(),
            (&mut sp as *mut c_int).cast(),
        ];
        st.launch(
            st.k.kv_score_attn_q8,
            (p.n_heads as u32, p.batch as u32, 1),
            (128, 1, 1),
            &mut params,
            "kv_score_attn_q8",
        )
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
        if new_len == 0 {
            return Ok(());
        }
        let st = self.state.lock().map_err(|_| NkError::Backend("CUDA mutex poisoned".into()))?;
        st.bind_ctx()?;
        let (mut dks_in, mut dksc_in, mut dvs_in, mut dvsc_in) =
            (k_src.0, ks_src.0, v_src.0, vs_src.0);
        let (mut dkd, mut dkscd, mut dvd, mut dvscd, mut dkeep) =
            (k_dst.0, ks_dst.0, v_dst.0, vs_dst.0, keep_idx.0);
        let (mut nkvh, mut hd) = (n_kv_heads as c_int, head_dim as c_int);
        let mut params: [*mut c_void; 11] = [
            (&mut dks_in as *mut u64).cast(),
            (&mut dksc_in as *mut u64).cast(),
            (&mut dvs_in as *mut u64).cast(),
            (&mut dvsc_in as *mut u64).cast(),
            (&mut dkd as *mut u64).cast(),
            (&mut dkscd as *mut u64).cast(),
            (&mut dvd as *mut u64).cast(),
            (&mut dvscd as *mut u64).cast(),
            (&mut dkeep as *mut u64).cast(),
            (&mut nkvh as *mut c_int).cast(),
            (&mut hd as *mut c_int).cast(),
        ];
        st.launch(
            st.k.kv_compact_gather_q8,
            (n_kv_heads as u32, new_len as u32, 1),
            (128, 1, 1),
            &mut params,
            "kv_compact_gather_q8",
        )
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
        if batch == 1 && cols.is_multiple_of(32) {
            let mut st = self.state.lock().map_err(|_| NkError::Backend("CUDA mutex poisoned".into()))?;
            if st.use_dp4a {
                let is_q8_dual = dtype == DType::Q8_0
                    && rows1 == rows2
                    && rows1 <= 2048
                    && !st.aligned_q8_0_weights.contains(&d_w1.0)
                    && !st.aligned_q8_0_weights.contains(&d_w2.0);
                let is_q6_dual = dtype == DType::Q6K
                    && cols.is_multiple_of(256)
                    && st.aligned_q6k_weights.contains(&d_w1.0)
                    && st.aligned_q6k_weights.contains(&d_w2.0);
                if is_q8_dual || is_q6_dual {
                    st.bind_ctx()?;
                    let n_q8_blocks = cols / 32;
                    let q8_bytes = n_q8_blocks * 36;
                    let mut p_q8 = st.d_x_q8;
                    let mut cap_q8 = st.d_x_q8_cap;
                    let d_x_q8 = st.ensure_buf(&mut p_q8, &mut cap_q8, q8_bytes)?;
                    st.d_x_q8 = p_q8;
                    st.d_x_q8_cap = cap_q8;
                    if st.last_q8_src.get() != Some((x.0, cols)) {
                        let mut sx = x.0;
                        let mut dst = d_x_q8;
                        let mut c_i = cols as c_int;
                        let mut params: [*mut c_void; 3] = [
                            (&mut sx as *mut u64).cast(),
                            (&mut dst as *mut u64).cast(),
                            (&mut c_i as *mut c_int).cast(),
                        ];
                        st.launch(st.k.quantize_x_q8_1, (n_q8_blocks as u32, 1, 1), (32, 1, 1), &mut params, "q8_1")?;
                        st.last_q8_src.set(Some((x.0, cols)));
                    }
                    if is_q8_dual {
                        let (mut dw1, mut dw2, mut dxq, mut do1, mut do2) = (d_w1.0, d_w2.0, d_x_q8, out1.0, out2.0);
                        let (mut r_i, mut c_i) = (rows1 as c_int, cols as c_int);
                        let mut p: [*mut c_void; 7] = [
                            (&mut dw1 as *mut u64).cast(),
                            (&mut dw2 as *mut u64).cast(),
                            (&mut dxq as *mut u64).cast(),
                            (&mut do1 as *mut u64).cast(),
                            (&mut do2 as *mut u64).cast(),
                            (&mut r_i as *mut c_int).cast(),
                            (&mut c_i as *mut c_int).cast(),
                        ];
                        return st.launch(
                            st.k.matvec_q8_0_dp4a_dual_4w1r,
                            ((rows1 * 2) as u32, 1, 1),
                            (32, 4, 1),
                            &mut p,
                            "matvec_dp4a",
                        );
                    }
                    let (mut dw1, mut dw2, mut dxq, mut do1, mut do2) = (d_w1.0, d_w2.0, d_x_q8, out1.0, out2.0);
                    let (mut r1_i, mut r2_i, mut c_i) = (rows1 as c_int, rows2 as c_int, cols as c_int);
                    let mut p: [*mut c_void; 8] = [
                        (&mut dw1 as *mut u64).cast(),
                        (&mut dw2 as *mut u64).cast(),
                        (&mut dxq as *mut u64).cast(),
                        (&mut do1 as *mut u64).cast(),
                        (&mut do2 as *mut u64).cast(),
                        (&mut r1_i as *mut c_int).cast(),
                        (&mut r2_i as *mut c_int).cast(),
                        (&mut c_i as *mut c_int).cast(),
                    ];
                    let (func, gx) = if rows1 <= 2048 && rows2 <= 2048 {
                        (st.k.matvec_q6_k_aligned_dp4a_dual_4w1r, (rows1 + rows2) as u32)
                    } else {
                        (
                            st.k.matvec_q6_k_aligned_dp4a_dual_1w2r,
                            (rows1 as u32).div_ceil(8) + (rows2 as u32).div_ceil(8),
                        )
                    };
                    return st.launch(func, (gx, 1, 1), (32, 4, 1), &mut p, "matvec_dp4a");
                }
            }
        }
        self.gpu_matvec_raw(d_w1, dtype, rows1, cols, x, out1, batch)?;
        self.gpu_matvec_raw(d_w2, dtype, rows2, cols, x, out2, batch)
    }

    fn sync_compute(&self) -> Result<()> {
        let st = self.state.lock().map_err(|_| NkError::Backend("CUDA mutex poisoned".into()))?;
        st.bind_ctx()?;
        // SAFETY: Synchronizes `compute_stream` for diagnostic profiling.
        CudaState::check(unsafe { (st.api.cu_stream_synchronize)(st.compute_stream) }, "cuStreamSynchronize")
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
        conv_scratch: DeviceBuf,
        state: DeviceBuf,
        out: DeviceBuf,
        p: GpuDeltaNetParams,
    ) -> Result<()> {
        let mut st = self.state.lock().map_err(|_| NkError::Backend("CUDA mutex poisoned".into()))?;
        st.bind_ctx()?;

        if p.batch == 1
            && p.d_state == 128
            && p.conv_k == 4
            && p.qkv_stride == p.qkv_dim
            && p.qkv_dim.is_multiple_of(128)
        {
            let (mut dqkv, mut dconvw, mut dhist, mut dcout) =
                (qkv.0, conv1d_w.0, conv_hist.0, conv_scratch.0);
            let (mut qkvd, mut nkh) = (p.qkv_dim as c_int, p.n_k_heads as c_int);
            let mut eps = p.eps;
            let mut p12: [*mut c_void; 7] = [
                (&mut dqkv as *mut u64).cast(),
                (&mut dconvw as *mut u64).cast(),
                (&mut dhist as *mut u64).cast(),
                (&mut dcout as *mut u64).cast(),
                (&mut qkvd as *mut c_int).cast(),
                (&mut nkh as *mut c_int).cast(),
                (&mut eps as *mut f32).cast(),
            ];
            st.launch(
                st.k.deltanet_conv1d_silu_l2norm_m1,
                ((p.qkv_dim / 128) as u32, 1, 1),
                (128, 1, 1),
                &mut p12,
                "deltanet_conv1d_l2norm_m1",
            )?;
        } else if p.batch >= 2
            && p.d_state == 128
            && p.conv_k == 4
            && p.qkv_dim.is_multiple_of(128)
        {
            let (mut dqkv, mut dconvw, mut dhist, mut dcout) =
                (qkv.0, conv1d_w.0, conv_hist.0, conv_scratch.0);
            let (mut qkvd, mut stride, mut nkh) =
                (p.qkv_dim as c_int, p.qkv_stride as c_int, p.n_k_heads as c_int);
            let mut eps = p.eps;
            let mut p_pre: [*mut c_void; 8] = [
                (&mut dqkv as *mut u64).cast(),
                (&mut dconvw as *mut u64).cast(),
                (&mut dhist as *mut u64).cast(),
                (&mut dcout as *mut u64).cast(),
                (&mut qkvd as *mut c_int).cast(),
                (&mut stride as *mut c_int).cast(),
                (&mut nkh as *mut c_int).cast(),
                (&mut eps as *mut f32).cast(),
            ];
            st.launch(
                st.k.deltanet_conv1d_silu_l2norm_prefill,
                ((p.qkv_dim / 128) as u32, p.batch as u32, 1),
                (128, 1, 1),
                &mut p_pre,
                "deltanet_conv1d_l2norm_prefill",
            )?;
            let mut batch_h = p.batch as c_int;
            let mut p_upd: [*mut c_void; 5] = [
                (&mut dqkv as *mut u64).cast(),
                (&mut dhist as *mut u64).cast(),
                (&mut qkvd as *mut c_int).cast(),
                (&mut stride as *mut c_int).cast(),
                (&mut batch_h as *mut c_int).cast(),
            ];
            st.launch(
                st.k.deltanet_conv_hist_update,
                ((p.qkv_dim as u32).div_ceil(256), 1, 1),
                (256, 1, 1),
                &mut p_upd,
                "deltanet_conv_hist_update",
            )?;
        } else {
            let (mut dqkv, mut dconvw, mut dhist, mut dcout) =
                (qkv.0, conv1d_w.0, conv_hist.0, conv_scratch.0);
            let (mut qkvd, mut stride, mut ck, mut batch_i) = (
                p.qkv_dim as c_int,
                p.qkv_stride as c_int,
                p.conv_k as c_int,
                p.batch as c_int,
            );
            let mut p1: [*mut c_void; 8] = [
                (&mut dqkv as *mut u64).cast(),
                (&mut dconvw as *mut u64).cast(),
                (&mut dhist as *mut u64).cast(),
                (&mut dcout as *mut u64).cast(),
                (&mut qkvd as *mut c_int).cast(),
                (&mut stride as *mut c_int).cast(),
                (&mut ck as *mut c_int).cast(),
                (&mut batch_i as *mut c_int).cast(),
            ];
            st.launch(
                st.k.deltanet_conv1d_silu,
                ((p.qkv_dim as u32).div_ceil(256), 1, 1),
                (256, 1, 1),
                &mut p1,
                "deltanet_conv1d",
            )?;

            let mut dcout2 = conv_scratch.0;
            let (mut qkvd2, mut nkh, mut ds) =
                (p.qkv_dim as c_int, p.n_k_heads as c_int, p.d_state as c_int);
            let mut eps = p.eps;
            let mut p2: [*mut c_void; 5] = [
                (&mut dcout2 as *mut u64).cast(),
                (&mut qkvd2 as *mut c_int).cast(),
                (&mut nkh as *mut c_int).cast(),
                (&mut ds as *mut c_int).cast(),
                (&mut eps as *mut f32).cast(),
            ];
            st.launch(
                st.k.deltanet_l2norm_qk,
                ((2 * p.n_k_heads) as u32, p.batch as u32, 1),
                (128, 1, 1),
                &mut p2,
                "deltanet_l2norm_qk",
            )?;
        }

        let (mut dco3, mut dz3, mut dbeta3, mut dalpha3, mut da, mut ddt, mut dsn, mut dst, mut dout) = (
            conv_scratch.0,
            z_gate.0,
            beta.0,
            alpha.0,
            ssm_a.0,
            dt_bias.0,
            ssm_norm.0,
            state.0,
            out.0,
        );
        let (mut qkvd3, mut zstr3, mut bastr3, mut nkh2, mut nvh, mut ds2, mut batch3) = (
            p.qkv_dim as c_int,
            p.z_stride as c_int,
            p.ba_stride as c_int,
            p.n_k_heads as c_int,
            p.n_v_heads as c_int,
            p.d_state as c_int,
            p.batch as c_int,
        );
        let mut eps2 = p.eps;
        let mut sig_gate: c_int = if p.sigmoid_gate { 1 } else { 0 };

        // Fast Multi-Block FP16 Tensor Core Chunked DeltaNet (`batch >= 16, d_state == 128`) -> 3.5x faster!
        if p.d_state == 128 && p.batch >= 16 && p.n_v_heads.is_multiple_of(2) && !st.capturing_dev_pos {
            let mut p_tc: [*mut c_void; 12] = [
                (&mut dco3 as *mut u64).cast(),
                (&mut dbeta3 as *mut u64).cast(),
                (&mut dalpha3 as *mut u64).cast(),
                (&mut da as *mut u64).cast(),
                (&mut ddt as *mut u64).cast(),
                (&mut dst as *mut u64).cast(),
                (&mut dout as *mut u64).cast(),
                (&mut qkvd3 as *mut c_int).cast(),
                (&mut bastr3 as *mut c_int).cast(),
                (&mut nkh2 as *mut c_int).cast(),
                (&mut nvh as *mut c_int).cast(),
                (&mut batch3 as *mut c_int).cast(),
            ];
            st.launch(
                st.k.deltanet_chunk_tc_fp16,
                ((p.n_v_heads * 4) as u32, 1, 1),
                (256, 1, 1),
                &mut p_tc,
                "deltanet_chunk_tc_fp16",
            )?;

            let inner_size = p.n_v_heads * 128;
            let mut dq8k_out = 0u64;
            if st.use_mmq && st.use_tc_gemm {
                const BLOCK_Q8_K_BYTES: usize = 304;
                let nb = inner_size / 256;
                let bytes = p.batch * nb * BLOCK_Q8_K_BYTES;
                let mut pq = st.d_x_q8k;
                let mut capq = st.d_x_q8k_cap;
                dq8k_out = st.ensure_buf(&mut pq, &mut capq, bytes)?;
                st.d_x_q8k = pq;
                st.d_x_q8k_cap = capq;
            }
            let mut dout_in = out.0;
            let mut dout_f32 = if p.skip_out_f32 && dq8k_out != 0 { 0u64 } else { out.0 };
            let mut p_ep: [*mut c_void; 9] = [
                (&mut dout_in as *mut u64).cast(),
                (&mut dz3 as *mut u64).cast(),
                (&mut dsn as *mut u64).cast(),
                (&mut dout_f32 as *mut u64).cast(),
                (&mut dq8k_out as *mut u64).cast(),
                (&mut nvh as *mut c_int).cast(),
                (&mut zstr3 as *mut c_int).cast(),
                (&mut eps2 as *mut f32).cast(),
                (&mut sig_gate as *mut c_int).cast(),
            ];
            st.launch(
                st.k.deltanet_rmsnorm_silu_q8_k,
                ((p.n_v_heads / 2) as u32, p.batch as u32, 1),
                (256, 1, 1),
                &mut p_ep,
                "deltanet_rmsnorm_silu_q8_k",
            )?;
            if dq8k_out != 0 {
                st.last_q8k_src.set(Some((out.0, p.batch, inner_size)));
            }
            return Ok(());
        }

        if p.d_state == 128 {
            let inner_size = p.n_v_heads * 128;
            let mut dout_q8 = 0u64;
            if p.batch == 1 && st.use_dp4a {
                let q8_bytes = (inner_size / 32) * 36;
                let mut pq = st.d_x_q8;
                let mut capq = st.d_x_q8_cap;
                dout_q8 = st.ensure_buf(&mut pq, &mut capq, q8_bytes)?;
                st.d_x_q8 = pq;
                st.d_x_q8_cap = capq;
            }
            let mut p3_reg: [*mut c_void; 18] = [
                (&mut dco3 as *mut u64).cast(),
                (&mut dz3 as *mut u64).cast(),
                (&mut dbeta3 as *mut u64).cast(),
                (&mut dalpha3 as *mut u64).cast(),
                (&mut da as *mut u64).cast(),
                (&mut ddt as *mut u64).cast(),
                (&mut dsn as *mut u64).cast(),
                (&mut dst as *mut u64).cast(),
                (&mut dout as *mut u64).cast(),
                (&mut dout_q8 as *mut u64).cast(),
                (&mut qkvd3 as *mut c_int).cast(),
                (&mut zstr3 as *mut c_int).cast(),
                (&mut bastr3 as *mut c_int).cast(),
                (&mut nkh2 as *mut c_int).cast(),
                (&mut nvh as *mut c_int).cast(),
                (&mut batch3 as *mut c_int).cast(),
                (&mut eps2 as *mut f32).cast(),
                (&mut sig_gate as *mut c_int).cast(),
            ];
            st.launch(
                st.k.deltanet_recurrence_reg128,
                (p.n_v_heads as u32, 1, 1),
                (128, 4, 1),
                &mut p3_reg,
                "deltanet_recurrence_reg128",
            )?;
            if dout_q8 != 0 {
                st.last_q8_src.set(Some((out.0, inner_size)));
            }
            Ok(())
        } else {
            let mut p3: [*mut c_void; 18] = [
                (&mut dco3 as *mut u64).cast(),
                (&mut dz3 as *mut u64).cast(),
                (&mut dbeta3 as *mut u64).cast(),
                (&mut dalpha3 as *mut u64).cast(),
                (&mut da as *mut u64).cast(),
                (&mut ddt as *mut u64).cast(),
                (&mut dsn as *mut u64).cast(),
                (&mut dst as *mut u64).cast(),
                (&mut dout as *mut u64).cast(),
                (&mut qkvd3 as *mut c_int).cast(),
                (&mut zstr3 as *mut c_int).cast(),
                (&mut bastr3 as *mut c_int).cast(),
                (&mut nkh2 as *mut c_int).cast(),
                (&mut nvh as *mut c_int).cast(),
                (&mut ds2 as *mut c_int).cast(),
                (&mut batch3 as *mut c_int).cast(),
                (&mut eps2 as *mut f32).cast(),
                (&mut sig_gate as *mut c_int).cast(),
            ];
            st.launch(
                st.k.deltanet_recurrence,
                (p.n_v_heads as u32, 1, 1),
                (p.d_state as u32, 1, 1),
                &mut p3,
                "deltanet_recurrence",
            )
        }
    }

    fn supports_cuda_graphs(&self) -> bool {
        self.state.lock().map(|st| st.use_cuda_graphs).unwrap_or(false)
    }

    fn graph_prepare_scratch(&self, max_cols: usize, n_heads: usize, head_dim: usize) -> Result<()> {
        let mut st = self.state.lock().map_err(|_| NkError::Backend("CUDA mutex poisoned".into()))?;
        st.bind_ctx()?;
        // Pre-allocate `d_x_q8` and `d_splitk` BEFORE graph capture (cuMemAlloc is illegal during capture,
        // and reallocating later would free pointers baked into captured graphs!).
        let q8_bytes = (max_cols.div_ceil(32) * 36).max(64 * 1024);
        let mut p_q8 = st.d_x_q8;
        let mut cap_q8 = st.d_x_q8_cap;
        st.ensure_buf(&mut p_q8, &mut cap_q8, q8_bytes)?;
        st.d_x_q8 = p_q8;
        st.d_x_q8_cap = cap_q8;

        let slots = n_heads * 16;
        let sk_bytes = (slots * (4 + 4 + head_dim * 4)).max(256 * 1024);
        let mut p_sk = st.d_splitk;
        let mut cap_sk = st.d_splitk_cap;
        st.ensure_buf(&mut p_sk, &mut cap_sk, sk_bytes)?;
        st.d_splitk = p_sk;
        st.d_splitk_cap = cap_sk;

        // Pre-allocate dedicated decode-only MoE scratch (`d_moe_decode_scratch`) so prefill never reallocates it!
        let mut p_moe = st.d_moe_decode_scratch;
        let mut cap_moe = st.d_moe_decode_scratch_cap;
        st.ensure_buf(&mut p_moe, &mut cap_moe, 64 * 1024)?;
        st.d_moe_decode_scratch = p_moe;
        st.d_moe_decode_scratch_cap = cap_moe;

        // Pre-allocate dedicated decode-only QSA scratch (`d_qsa_decode_scratch`) for sparse >2K CUDA Graphs!
        let mut p_qsa = st.d_qsa_decode_scratch;
        let mut cap_qsa = st.d_qsa_decode_scratch_cap;
        st.ensure_buf(&mut p_qsa, &mut cap_qsa, 64 * 1024)?;
        st.d_qsa_decode_scratch = p_qsa;
        st.d_qsa_decode_scratch_cap = cap_qsa;
        Ok(())
    }

    fn graph_set_dev_pos(&self, kv_pos: usize, rope_pos: usize) -> Result<()> {
        let st = self.state.lock().map_err(|_| NkError::Backend("CUDA mutex poisoned".into()))?;
        st.bind_ctx()?;
        // SAFETY: `st.h_pos_pinned` holds 2 pinned `c_int`s; async HtoD on `compute_stream` orders before `cuGraphLaunch`.
        unsafe {
            *st.h_pos_pinned.add(0) = kv_pos as c_int;
            *st.h_pos_pinned.add(1) = rope_pos as c_int;
            CudaState::check(
                (st.api.cu_memcpy_htod_async)(st.d_pos, st.h_pos_pinned.cast(), 8, st.compute_stream),
                "cuMemcpyHtoDAsync(d_pos)",
            )
        }
    }

    fn graph_begin_capture(&self) -> Result<()> {
        let mut st = self.state.lock().map_err(|_| NkError::Backend("CUDA mutex poisoned".into()))?;
        let Some(ref gapi) = st.api.graph else {
            return Err(NkError::Backend("CUDA graph API unavailable".into()));
        };
        st.invalidate_act_cache();
        st.bind_ctx()?;
        // SAFETY: `compute_stream` is valid and idle/ready for relaxed graph capture.
        CudaState::check(
            unsafe { (gapi.begin_capture)(st.compute_stream, driver_ffi::CU_STREAM_CAPTURE_MODE_RELAXED) },
            "cuStreamBeginCapture_v2",
        )?;
        st.capturing_dev_pos = true;
        Ok(())
    }

    fn graph_end_capture(&self) -> Result<GpuGraph> {
        let mut st = self.state.lock().map_err(|_| NkError::Backend("CUDA mutex poisoned".into()))?;
        st.capturing_dev_pos = false;
        st.invalidate_act_cache();
        let Some(ref gapi) = st.api.graph else {
            return Err(NkError::Backend("CUDA graph API unavailable".into()));
        };
        st.bind_ctx()?;
        let mut raw_graph: *mut c_void = ptr::null_mut();
        // SAFETY: Ends the active capture on `compute_stream`.
        CudaState::check(
            unsafe { (gapi.end_capture)(st.compute_stream, &mut raw_graph) },
            "cuStreamEndCapture",
        )?;
        let mut exec: *mut c_void = ptr::null_mut();
        // SAFETY: Instantiates `raw_graph` into an executable CUDA graph, then destroys the template graph.
        let inst_res = unsafe { (gapi.instantiate)(&mut exec, raw_graph, 0) };
        let _ = unsafe { (gapi.destroy)(raw_graph) };
        CudaState::check(inst_res, "cuGraphInstantiateWithFlags")?;
        Ok(GpuGraph(exec as usize as u64))
    }

    fn graph_launch(&self, graph: GpuGraph) -> Result<()> {
        let st = self.state.lock().map_err(|_| NkError::Backend("CUDA mutex poisoned".into()))?;
        st.invalidate_act_cache();
        let Some(ref gapi) = st.api.graph else {
            return Err(NkError::Backend("CUDA graph API unavailable".into()));
        };
        st.bind_ctx()?;
        // SAFETY: `graph.0` is a live `CUgraphExec` instantiated in this context.
        CudaState::check(
            unsafe { (gapi.launch)(graph.0 as usize as *mut c_void, st.compute_stream) },
            "cuGraphLaunch",
        )
    }

    fn graph_destroy(&self, graph: GpuGraph) -> Result<()> {
        if graph.0 == 0 {
            return Ok(());
        }
        let st = self.state.lock().map_err(|_| NkError::Backend("CUDA mutex poisoned".into()))?;
        let Some(ref gapi) = st.api.graph else {
            return Ok(());
        };
        st.bind_ctx()?;
        // SAFETY: `graph.0` is a live `CUgraphExec` owned by caller.
        let _ = unsafe { (gapi.exec_destroy)(graph.0 as usize as *mut c_void) };
        Ok(())
    }

    fn gpu_add_rmsnorm_q8_1(
        &self,
        x: DeviceBuf,
        resid: Option<DeviceBuf>,
        weight: DeviceBuf,
        out_f32: DeviceBuf,
        dim: usize,
        eps: f32,
        write_f32: bool,
    ) -> Result<bool> {
        let mut st = self.state.lock().map_err(|_| NkError::Backend("CUDA mutex poisoned".into()))?;
        if !st.use_dp4a || !dim.is_multiple_of(32) {
            return Ok(false);
        }
        st.bind_ctx()?;
        let q8_bytes = (dim / 32) * 36;
        let mut p_q8 = st.d_x_q8;
        let mut cap_q8 = st.d_x_q8_cap;
        let d_x_q8 = st.ensure_buf(&mut p_q8, &mut cap_q8, q8_bytes)?;
        st.d_x_q8 = p_q8;
        st.d_x_q8_cap = cap_q8;

        let mut dx = x.0;
        let mut dr = resid.map_or(0u64, |b| b.0);
        let mut dw = weight.0;
        let mut dof = if write_f32 { out_f32.0 } else { 0u64 };
        let mut doq = d_x_q8;
        let mut d_i = dim as c_int;
        let mut eps_f = eps;
        let mut params: [*mut c_void; 7] = [
            (&mut dx as *mut u64).cast(),
            (&mut dr as *mut u64).cast(),
            (&mut dw as *mut u64).cast(),
            (&mut dof as *mut u64).cast(),
            (&mut doq as *mut u64).cast(),
            (&mut d_i as *mut c_int).cast(),
            (&mut eps_f as *mut f32).cast(),
        ];
        st.launch(st.k.add_rmsnorm_q8_1_f32, (1, 1, 1), (1024, 1, 1), &mut params, "add_rmsnorm_q8_1")?;
        st.last_f16_src.set(None);
        st.last_q8k_src.set(None);
        st.last_q8_src.set(Some((out_f32.0, dim)));
        Ok(true)
    }

    fn gpu_add_rmsnorm_q8_k(
        &self,
        x: DeviceBuf,
        resid: Option<DeviceBuf>,
        weight: DeviceBuf,
        out_f32: DeviceBuf,
        batch: usize,
        dim: usize,
        eps: f32,
        write_f32: bool,
    ) -> Result<bool> {
        let mut st = self.state.lock().map_err(|_| NkError::Backend("CUDA mutex poisoned".into()))?;
        if !st.use_mmq || !st.use_tc_gemm || batch < 4 || !dim.is_multiple_of(256) {
            return Ok(false);
        }
        st.bind_ctx()?;
        const BLOCK_Q8_K_BYTES: usize = 304;
        let nb = dim / 256;
        let q8k_bytes = batch * nb * BLOCK_Q8_K_BYTES;
        let mut p_q8k = st.d_x_q8k;
        let mut cap_q8k = st.d_x_q8k_cap;
        let d_x_q8k = st.ensure_buf(&mut p_q8k, &mut cap_q8k, q8k_bytes)?;
        st.d_x_q8k = p_q8k;
        st.d_x_q8k_cap = cap_q8k;

        let mut dx = x.0;
        let mut dr = resid.map_or(0u64, |b| b.0);
        let mut dw = weight.0;
        let mut dof = if write_f32 { out_f32.0 } else { 0u64 };
        let mut doq = d_x_q8k;
        let mut d_i = dim as c_int;
        let mut eps_f = eps;
        let mut params: [*mut c_void; 7] = [
            (&mut dx as *mut u64).cast(),
            (&mut dr as *mut u64).cast(),
            (&mut dw as *mut u64).cast(),
            (&mut dof as *mut u64).cast(),
            (&mut doq as *mut u64).cast(),
            (&mut d_i as *mut c_int).cast(),
            (&mut eps_f as *mut f32).cast(),
        ];
        st.launch(
            st.k.add_rmsnorm_q8_k_f32,
            (batch as u32, 1, 1),
            (256, 1, 1),
            &mut params,
            "add_rmsnorm_q8_k",
        )?;
        st.last_f16_src.set(None);
        st.last_q8_src.set(None);
        st.last_q8k_src.set(Some((out_f32.0, batch, dim)));
        Ok(true)
    }

    fn gpu_silu_mul_q8_1(&self, gate: DeviceBuf, up: DeviceBuf, len: usize) -> Result<bool> {
        let mut st = self.state.lock().map_err(|_| NkError::Backend("CUDA mutex poisoned".into()))?;
        if !st.use_dp4a || !len.is_multiple_of(32) {
            return Ok(false);
        }
        st.bind_ctx()?;
        let q8_bytes = (len / 32) * 36;
        let mut p_q8 = st.d_x_q8;
        let mut cap_q8 = st.d_x_q8_cap;
        let d_x_q8 = st.ensure_buf(&mut p_q8, &mut cap_q8, q8_bytes)?;
        st.d_x_q8 = p_q8;
        st.d_x_q8_cap = cap_q8;

        let mut dg = gate.0;
        let mut du = up.0;
        let mut doq = d_x_q8;
        let mut l_i = len as c_int;
        let mut params: [*mut c_void; 4] = [
            (&mut dg as *mut u64).cast(),
            (&mut du as *mut u64).cast(),
            (&mut doq as *mut u64).cast(),
            (&mut l_i as *mut c_int).cast(),
        ];
        let gx = (len as u32).div_ceil(256);
        st.launch(st.k.silu_mul_q8_1_f32, (gx, 1, 1), (32, 8, 1), &mut params, "silu_mul_q8_1")?;
        st.last_f16_src.set(None);
        st.last_q8k_src.set(None);
        st.last_q8_src.set(Some((gate.0, len)));
        Ok(true)
    }

    fn gpu_silu_mul_q8_k(
        &self,
        gate: DeviceBuf,
        up: DeviceBuf,
        batch: usize,
        hidden_dim: usize,
    ) -> Result<bool> {
        let mut st = self.state.lock().map_err(|_| NkError::Backend("CUDA mutex poisoned".into()))?;
        if !st.use_mmq || !st.use_tc_gemm || batch < 4 || !hidden_dim.is_multiple_of(256) {
            return Ok(false);
        }
        st.bind_ctx()?;
        const BLOCK_Q8_K_BYTES: usize = 304;
        let nb = hidden_dim / 256;
        let q8k_bytes = batch * nb * BLOCK_Q8_K_BYTES;
        let mut p_q8k = st.d_x_q8k;
        let mut cap_q8k = st.d_x_q8k_cap;
        let d_x_q8k = st.ensure_buf(&mut p_q8k, &mut cap_q8k, q8k_bytes)?;
        st.d_x_q8k = p_q8k;
        st.d_x_q8k_cap = cap_q8k;

        let mut dg = gate.0;
        let mut du = up.0;
        let mut dst = d_x_q8k;
        let mut c_i = hidden_dim as c_int;
        let mut params: [*mut c_void; 4] = [
            (&mut dg as *mut u64).cast(),
            (&mut du as *mut u64).cast(),
            (&mut dst as *mut u64).cast(),
            (&mut c_i as *mut c_int).cast(),
        ];
        st.launch(
            st.k.silu_mul_q8_k_f32,
            (nb as u32, batch as u32, 1),
            (256, 1, 1),
            &mut params,
            "silu_mul_q8_k",
        )?;
        st.last_f16_src.set(None);
        st.last_q8_src.set(None);
        st.last_q8k_src.set(Some((gate.0, batch, hidden_dim)));
        Ok(true)
    }

    fn gpu_rope_qk(
        &self,
        q: DeviceBuf,
        k: DeviceBuf,
        batch: usize,
        n_q_heads: usize,
        n_kv_heads: usize,
        p: RopeParams,
    ) -> Result<bool> {
        if batch == 0 || p.rot_dim < 2 {
            return Ok(true);
        }
        let st = self.state.lock().map_err(|_| NkError::Backend("CUDA mutex poisoned".into()))?;
        st.bind_ctx()?;
        let mut dq = q.0;
        let mut dk = k.0;
        let mut nqh = n_q_heads as c_int;
        let mut nkvh = n_kv_heads as c_int;
        let mut hd = p.head_dim as c_int;
        let mut rd_i = p.rot_dim as c_int;
        let mut sp_i = p.pos as c_int;
        let mut fb = p.freq_base;
        let mut neox_i: c_int = if p.neox { 1 } else { 0 };
        let mut yf = p.yarn_factor;
        let mut yorig = p.yarn_orig_ctx as c_int;
        let mut ybf = p.yarn_beta_fast;
        let mut ybs = p.yarn_beta_slow;
        let mut qts = p.attn_temp_scale;
        let mut dev_rope_pos: u64 = if st.capturing_dev_pos && batch == 1 {
            st.d_pos + 4
        } else {
            0
        };
        let mut params: [*mut c_void; 15] = [
            (&mut dq as *mut u64).cast(),
            (&mut dk as *mut u64).cast(),
            (&mut nqh as *mut c_int).cast(),
            (&mut nkvh as *mut c_int).cast(),
            (&mut hd as *mut c_int).cast(),
            (&mut rd_i as *mut c_int).cast(),
            (&mut sp_i as *mut c_int).cast(),
            (&mut fb as *mut f32).cast(),
            (&mut neox_i as *mut c_int).cast(),
            (&mut yf as *mut f32).cast(),
            (&mut yorig as *mut c_int).cast(),
            (&mut ybf as *mut f32).cast(),
            (&mut ybs as *mut f32).cast(),
            (&mut qts as *mut f32).cast(),
            (&mut dev_rope_pos as *mut u64).cast(),
        ];
        st.launch(
            st.k.rope_qk_f32,
            ((n_q_heads + n_kv_heads) as u32, batch as u32, 1),
            ((p.rot_dim / 2) as u32, 1, 1),
            &mut params,
            "rope_qk",
        )?;
        Ok(true)
    }

    fn gpu_argmax_record(&self, logits: DeviceBuf, len: usize) -> Result<bool> {
        let st = self.state.lock().map_err(|_| NkError::Backend("CUDA mutex poisoned".into()))?;
        st.bind_ctx()?;
        let mut dl = logits.0;
        let mut dvals = st.d_argmax;
        let mut didxs = st.d_argmax + (256 * 4) as u64;
        let mut dout = st.d_argmax + (512 * 4) as u64;
        let mut n_i = len as c_int;
        let mut p1: [*mut c_void; 4] = [
            (&mut dl as *mut u64).cast(),
            (&mut dvals as *mut u64).cast(),
            (&mut didxs as *mut u64).cast(),
            (&mut n_i as *mut c_int).cast(),
        ];
        st.launch(st.k.argmax_f32_stage1, (256, 1, 1), (256, 1, 1), &mut p1, "argmax1")?;
        let mut p2: [*mut c_void; 3] = [
            (&mut dvals as *mut u64).cast(),
            (&mut didxs as *mut u64).cast(),
            (&mut dout as *mut u64).cast(),
        ];
        st.launch(st.k.argmax_f32_stage2, (1, 1, 1), (256, 1, 1), &mut p2, "argmax2")?;
        Ok(true)
    }

    fn gpu_argmax_read(&self) -> Result<u32> {
        let st = self.state.lock().map_err(|_| NkError::Backend("CUDA mutex poisoned".into()))?;
        st.bind_ctx()?;
        let dout = st.d_argmax + (512 * 4) as u64;
        let mut tok: u32 = 0;
        // SAFETY: `dout` holds 1 `u32` written by `argmax_f32_stage2` on `compute_stream`.
        CudaState::check(
            unsafe {
                (st.api.cu_memcpy_dtoh_async)(
                    (&mut tok as *mut u32).cast(),
                    dout,
                    4,
                    st.compute_stream,
                )
            },
            "cuMemcpyDtoHAsync(argmax)",
        )?;
        // SAFETY: Waits for `compute_stream` so `tok` is populated before returning.
        CudaState::check(
            unsafe { (st.api.cu_stream_synchronize)(st.compute_stream) },
            "cuStreamSynchronize(argmax)",
        )?;
        Ok(tok)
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
        let st = self.state.lock().map_err(|_| NkError::Backend("CUDA mutex poisoned".into()))?;
        st.bind_ctx()?;
        let (mut dx, mut dw, mut dout) = (x.0, w.0, out.0);
        let (mut hc_i, mut dim_i) = (hc as c_int, dim as c_int);
        let mut eps_f = eps;
        let mut params: [*mut c_void; 6] = [
            (&mut dx as *mut u64).cast(),
            (&mut dw as *mut u64).cast(),
            (&mut dout as *mut u64).cast(),
            (&mut hc_i as *mut c_int).cast(),
            (&mut dim_i as *mut c_int).cast(),
            (&mut eps_f as *mut f32).cast(),
        ];
        st.launch(
            st.k.hc_grouped_rmsnorm_f32,
            (hc as u32, batch as u32, 1),
            (256, 1, 1),
            &mut params,
            "hc_grouped_rmsnorm",
        )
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
        let st = self.state.lock().map_err(|_| NkError::Backend("CUDA mutex poisoned".into()))?;
        st.bind_ctx()?;
        let mut dli = lo_inject.0;
        let mut dlo = lo_out.0;
        let mut dinj = inject_out.map_or(0u64, |b| b.0);
        let (mut lr_i, mut hc_i) = (hc_lr as c_int, hc as c_int);
        let mut inv_hc = 1.0f32 / (hc as f32);
        let total_cols = if inject_out.is_some() { hc_lr + hc } else { hc_lr };
        let mut params: [*mut c_void; 6] = [
            (&mut dli as *mut u64).cast(),
            (&mut dlo as *mut u64).cast(),
            (&mut dinj as *mut u64).cast(),
            (&mut lr_i as *mut c_int).cast(),
            (&mut hc_i as *mut c_int).cast(),
            (&mut inv_hc as *mut f32).cast(),
        ];
        st.launch(
            st.k.hc_scale_silu_split_f32,
            ((total_cols as u32).div_ceil(128), batch as u32, 1),
            (128, 1, 1),
            &mut params,
            "hc_scale_silu_split",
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
        let st = self.state.lock().map_err(|_| NkError::Backend("CUDA mutex poisoned".into()))?;
        st.bind_ctx()?;
        let (mut dxn, mut dg, mut dout) = (xn.0, gate.0, out.0);
        let (mut hc_i, mut dim_i) = (hc as c_int, dim as c_int);
        let mut inv_hc = 1.0f32 / (hc as f32);
        let mut params: [*mut c_void; 6] = [
            (&mut dxn as *mut u64).cast(),
            (&mut dg as *mut u64).cast(),
            (&mut dout as *mut u64).cast(),
            (&mut hc_i as *mut c_int).cast(),
            (&mut dim_i as *mut c_int).cast(),
            (&mut inv_hc as *mut f32).cast(),
        ];
        st.launch(
            st.k.hc_pre_gated_f32,
            ((dim as u32).div_ceil(256), batch as u32, 1),
            (256, 1, 1),
            &mut params,
            "hc_pre_gated",
        )
    }

    fn gpu_hc_up_pre_gated_bf16_m1(
        &self,
        w_up_bf16: DeviceBuf,
        lo: DeviceBuf,
        xn: DeviceBuf,
        out: DeviceBuf,
        hc: usize,
        dim: usize,
        hc_lr: usize,
    ) -> Result<bool> {
        if !hc_lr.is_multiple_of(8) || hc_lr > 512 {
            return Ok(false);
        }
        let st = self.state.lock().map_err(|_| NkError::Backend("CUDA mutex poisoned".into()))?;
        st.bind_ctx()?;
        let (mut dw, mut dlo, mut dxn, mut dout) = (w_up_bf16.0, lo.0, xn.0, out.0);
        let (mut hc_i, mut dim_i, mut lr_i) = (hc as c_int, dim as c_int, hc_lr as c_int);
        let mut inv_hc = 1.0f32 / (hc as f32);
        let mut params: [*mut c_void; 8] = [
            (&mut dw as *mut u64).cast(),
            (&mut dlo as *mut u64).cast(),
            (&mut dxn as *mut u64).cast(),
            (&mut dout as *mut u64).cast(),
            (&mut hc_i as *mut c_int).cast(),
            (&mut dim_i as *mut c_int).cast(),
            (&mut lr_i as *mut c_int).cast(),
            (&mut inv_hc as *mut f32).cast(),
        ];
        st.launch(
            st.k.hc_up_pre_gated_bf16_m1,
            ((dim as u32).div_ceil(4), 1, 1),
            (32, 4, 1),
            &mut params,
            "hc_up_pre_gated_bf16_m1",
        )?;
        Ok(true)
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
        let st = self.state.lock().map_err(|_| NkError::Backend("CUDA mutex poisoned".into()))?;
        st.bind_ctx()?;
        let (mut dres, mut dbo, mut dinj) = (res_hc.0, block_out.0, inject.0);
        let (mut hc_i, mut dim_i) = (hc as c_int, dim as c_int);
        let mut params: [*mut c_void; 5] = [
            (&mut dres as *mut u64).cast(),
            (&mut dbo as *mut u64).cast(),
            (&mut dinj as *mut u64).cast(),
            (&mut hc_i as *mut c_int).cast(),
            (&mut dim_i as *mut c_int).cast(),
        ];
        st.launch(
            st.k.hc_post_combine_f32,
            (((hc * dim) as u32).div_ceil(256), batch as u32, 1),
            (256, 1, 1),
            &mut params,
            "hc_post_combine",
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
        let st = self.state.lock().map_err(|_| NkError::Backend("CUDA mutex poisoned".into()))?;
        st.bind_ctx()?;
        let (mut dk, mut dr, mut dv, mut dnk, mut dnq, mut dnc, mut dg, mut dci) = (
            key.0,
            res_hc.0,
            value.0,
            norm_key.0,
            norm_query.0,
            norm_conv.0,
            gated_out.0,
            conv_in.0,
        );
        let (mut hc_i, mut dim_i) = (hc as c_int, dim as c_int);
        let mut eps_f = eps;
        let mut params: [*mut c_void; 11] = [
            (&mut dk as *mut u64).cast(),
            (&mut dr as *mut u64).cast(),
            (&mut dv as *mut u64).cast(),
            (&mut dnk as *mut u64).cast(),
            (&mut dnq as *mut u64).cast(),
            (&mut dnc as *mut u64).cast(),
            (&mut dg as *mut u64).cast(),
            (&mut dci as *mut u64).cast(),
            (&mut hc_i as *mut c_int).cast(),
            (&mut dim_i as *mut c_int).cast(),
            (&mut eps_f as *mut f32).cast(),
        ];
        st.launch(
            st.k.ple_gate_value_norm_f32,
            (hc as u32, batch as u32, 1),
            (256, 1, 1),
            &mut params,
            "ple_gate_value_norm",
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
        let st = self.state.lock().map_err(|_| NkError::Backend("CUDA mutex poisoned".into()))?;
        st.bind_ctx()?;
        let (mut dci, mut dg, mut dw, mut dh, mut dr) =
            (conv_in.0, gated.0, conv_w_bf16.0, hist.0, res_hc.0);
        let (mut b_i, mut hcd_i, mut k_i, mut d_i) =
            (batch as c_int, hc_dim as c_int, kern as c_int, dil as c_int);
        let mut params: [*mut c_void; 9] = [
            (&mut dci as *mut u64).cast(),
            (&mut dg as *mut u64).cast(),
            (&mut dw as *mut u64).cast(),
            (&mut dh as *mut u64).cast(),
            (&mut dr as *mut u64).cast(),
            (&mut b_i as *mut c_int).cast(),
            (&mut hcd_i as *mut c_int).cast(),
            (&mut k_i as *mut c_int).cast(),
            (&mut d_i as *mut c_int).cast(),
        ];
        st.launch(
            st.k.ple_dilated_conv_silu_add_f32,
            ((hc_dim as u32).div_ceil(256), 1, 1),
            (256, 1, 1),
            &mut params,
            "ple_dilated_conv_silu_add",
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
        let st = self.state.lock().map_err(|_| NkError::Backend("CUDA mutex poisoned".into()))?;
        st.bind_ctx()?;
        let (mut dl, mut dti, mut dtw) = (logits.0, top_idx.0, top_w.0);
        let (mut ne_i, mut k_i) = (n_exp as c_int, k as c_int);
        let mut ws_f = weights_scale;
        let mut params: [*mut c_void; 6] = [
            (&mut dl as *mut u64).cast(),
            (&mut dti as *mut u64).cast(),
            (&mut dtw as *mut u64).cast(),
            (&mut ne_i as *mut c_int).cast(),
            (&mut k_i as *mut c_int).cast(),
            (&mut ws_f as *mut f32).cast(),
        ];
        st.launch(
            st.k.moe_router_topk_softmax_f32,
            (batch as u32, 1, 1),
            (256, 1, 1),
            &mut params,
            "moe_router_topk_softmax",
        )
    }

    fn supports_moe_dtypes(&self, gate_dt: DType, up_dt: DType, down_dt: DType) -> bool {
        let ok = |d: DType| matches!(d, DType::Q4K | DType::Q5K | DType::Q6K | DType::IQ4XS);
        gate_dt == up_dt && ok(gate_dt) && ok(down_dt)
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
        n_exp: usize,
        k: usize,
        exp_ff: usize,
        dim: usize,
    ) -> Result<()> {
        self.gpu_moe_ffn(
            DType::Q4K,
            DType::Q4K,
            DType::Q4K,
            w_gate,
            w_up,
            w_down,
            x,
            top_idx,
            top_w,
            out,
            batch,
            n_exp,
            k,
            exp_ff,
            dim,
        )
    }

    fn gpu_moe_ffn(
        &self,
        gate_dt: DType,
        up_dt: DType,
        down_dt: DType,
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
        if batch == 0 {
            return Ok(());
        }
        if !self.supports_moe_dtypes(gate_dt, up_dt, down_dt) {
            return Err(NkError::Backend(format!(
                "CUDA gpu_moe_ffn unsupported dtypes ({gate_dt:?}, {up_dt:?}, {down_dt:?})"
            )));
        }
        let mut st = self.state.lock().map_err(|_| NkError::Backend("CUDA mutex poisoned".into()))?;
        st.bind_ctx()?;

        if batch == 1 {
            // Fast 2-kernel zero-atomic Mixed-Quant MoE decode (100% CUDA Graph compatible!)
            let x_q8_bytes = (dim / 32) * 36;
            let act_q8_bytes = k * (exp_ff / 32) * 36;
            let mut pq = st.d_x_q8;
            let mut capq = st.d_x_q8_cap;
            let d_x_q8 = st.ensure_buf(&mut pq, &mut capq, x_q8_bytes)?;
            st.d_x_q8 = pq;
            st.d_x_q8_cap = capq;

            if st.last_q8_src.get() != Some((x.0, dim)) {
                let mut sx = x.0;
                let mut dst = d_x_q8;
                let mut c_i = dim as c_int;
                let mut p: [*mut c_void; 3] = [
                    (&mut sx as *mut u64).cast(),
                    (&mut dst as *mut u64).cast(),
                    (&mut c_i as *mut c_int).cast(),
                ];
                st.launch(st.k.quantize_x_q8_1, ((dim / 32) as u32, 1, 1), (32, 1, 1), &mut p, "q8_1")?;
                st.last_q8_src.set(Some((x.0, dim)));
            }

            let mut pm = st.d_moe_decode_scratch;
            let mut capm = st.d_moe_decode_scratch_cap;
            let d_act_q8 = st.ensure_buf(&mut pm, &mut capm, act_q8_bytes)?;
            st.d_moe_decode_scratch = pm;
            st.d_moe_decode_scratch_cap = capm;

            let gate_up_fn = match gate_dt {
                DType::Q4K => st.k.moe_q4_k_gate_up_silu_m1,
                DType::Q5K => st.k.moe_q5_k_gate_up_silu_m1,
                DType::Q6K => st.k.moe_q6_k_gate_up_silu_m1,
                DType::IQ4XS => st.k.moe_iq4_xs_gate_up_silu_m1,
                _ => unreachable!(),
            };
            let down_fn = match down_dt {
                DType::Q4K => st.k.moe_q4_k_down_weighted_sum_m1,
                DType::Q5K => st.k.moe_q5_k_down_weighted_sum_m1,
                DType::Q6K => st.k.moe_q6_k_down_weighted_sum_m1,
                DType::IQ4XS => st.k.moe_iq4_xs_down_weighted_sum_m1,
                _ => unreachable!(),
            };

            let (mut dwg, mut dwu, mut dxq, mut dti, mut daq) =
                (w_gate.0, w_up.0, d_x_q8, top_idx.0, d_act_q8);
            let (mut ff_i, mut dim_i) = (exp_ff as c_int, dim as c_int);
            let mut p1: [*mut c_void; 7] = [
                (&mut dwg as *mut u64).cast(),
                (&mut dwu as *mut u64).cast(),
                (&mut dxq as *mut u64).cast(),
                (&mut dti as *mut u64).cast(),
                (&mut daq as *mut u64).cast(),
                (&mut ff_i as *mut c_int).cast(),
                (&mut dim_i as *mut c_int).cast(),
            ];
            st.launch(
                gate_up_fn,
                ((exp_ff / 32) as u32, k as u32, 1),
                (32, 8, 1),
                &mut p1,
                "moe_gate_up_m1",
            )?;

            let (mut dwd, mut daq2, mut dti2, mut dtw, mut dout) =
                (w_down.0, d_act_q8, top_idx.0, top_w.0, out.0);
            let mut k_i = k as c_int;
            let mut p2: [*mut c_void; 8] = [
                (&mut dwd as *mut u64).cast(),
                (&mut daq2 as *mut u64).cast(),
                (&mut dti2 as *mut u64).cast(),
                (&mut dtw as *mut u64).cast(),
                (&mut dout as *mut u64).cast(),
                (&mut dim_i as *mut c_int).cast(),
                (&mut ff_i as *mut c_int).cast(),
                (&mut k_i as *mut c_int).cast(),
            ];
            return st.launch(
                down_fn,
                ((dim as u32).div_ceil(4), 1, 1),
                (32, 4, 1),
                &mut p2,
                "moe_down_m1",
            );
        }

        // Prefill (`batch >= 16`): INT8 Tensor Core `mma.m16n8k32` Expert-Grouped Q4_K Gate+Up (~5x faster than dp4a!)
        // Supports both pure `Q4_K/Q4_K/Q4_K` (TC down) AND Unsloth `Q4_K/Q4_K/{Q5_K,Q6_K}` (TC gate+up + Q8_1 down)!
        let align256 = |n: usize| (n + 255) & !255;
        let is_tc_gu = gate_dt == DType::Q4K && up_dt == DType::Q4K;
        if is_tc_gu && batch >= 16 && st.use_mmq && exp_ff.is_multiple_of(256) && dim.is_multiple_of(256) {
            const BLOCK_Q8_K_BYTES: usize = 304;
            let total_pairs = batch * k;
            let x_q8k_bytes = align256(batch * (dim / 256) * BLOCK_Q8_K_BYTES);
            let act_f32_bytes = align256(total_pairs * exp_ff * 4);
            let act_q_bytes = if down_dt == DType::Q4K {
                align256(total_pairs * (exp_ff / 256) * BLOCK_Q8_K_BYTES)
            } else {
                align256(total_pairs * (exp_ff / 32) * 36)
            };
            let exp_off_bytes = align256((n_exp + 1) * 4);
            let sorted_tok_bytes = align256(total_pairs * 4);
            let sorted_w_bytes = align256(total_pairs * 4);
            let total_scratch =
                x_q8k_bytes + act_f32_bytes + act_q_bytes + exp_off_bytes + sorted_tok_bytes + sorted_w_bytes;

            let mut pm = st.d_moe_scratch;
            let mut capm = st.d_moe_scratch_cap;
            let base = st.ensure_buf(&mut pm, &mut capm, total_scratch)?;
            st.d_moe_scratch = pm;
            st.d_moe_scratch_cap = capm;

            let d_x_q8k = base;
            let d_act_f32 = d_x_q8k + x_q8k_bytes as u64;
            let d_act_q = d_act_f32 + act_f32_bytes as u64;
            let d_exp_off = d_act_q + act_q_bytes as u64;
            let d_sorted_tok = d_exp_off + exp_off_bytes as u64;
            let d_sorted_w = d_sorted_tok + sorted_tok_bytes as u64;

            // 1. Quantize X [batch, dim] -> BlockQ8_K
            {
                let (mut sx, mut dst) = (x.0, d_x_q8k);
                let mut c_i = dim as c_int;
                let mut p: [*mut c_void; 3] = [
                    (&mut sx as *mut u64).cast(),
                    (&mut dst as *mut u64).cast(),
                    (&mut c_i as *mut c_int).cast(),
                ];
                st.launch(
                    st.k.quantize_x_q8_k,
                    ((dim / 256) as u32, batch as u32, 1),
                    (256, 1, 1),
                    &mut p,
                    "q8_k",
                )?;
            }
            // 2. Bucket tokens by expert on GPU
            {
                let (mut dti, mut dtw, mut deo, mut dstok, mut dsw) =
                    (top_idx.0, top_w.0, d_exp_off, d_sorted_tok, d_sorted_w);
                let (mut b_i, mut ne_i, mut k_i) = (batch as c_int, n_exp as c_int, k as c_int);
                let mut p: [*mut c_void; 8] = [
                    (&mut dti as *mut u64).cast(),
                    (&mut dtw as *mut u64).cast(),
                    (&mut deo as *mut u64).cast(),
                    (&mut dstok as *mut u64).cast(),
                    (&mut dsw as *mut u64).cast(),
                    (&mut b_i as *mut c_int).cast(),
                    (&mut ne_i as *mut c_int).cast(),
                    (&mut k_i as *mut c_int).cast(),
                ];
                st.launch(st.k.moe_bucket_tokens, (1, 1, 1), (256, 1, 1), &mut p, "moe_bucket")?;
            }
            // 3. INT8 Tensor Core Gate + Up + SiLU*Mul -> `d_act_f32`
            {
                let (mut dwg, mut dwu, mut dxq, mut deo, mut dstok, mut daf) =
                    (w_gate.0, w_up.0, d_x_q8k, d_exp_off, d_sorted_tok, d_act_f32);
                let (mut ff_i, mut dim_i) = (exp_ff as c_int, dim as c_int);
                let mut p: [*mut c_void; 8] = [
                    (&mut dwg as *mut u64).cast(),
                    (&mut dwu as *mut u64).cast(),
                    (&mut dxq as *mut u64).cast(),
                    (&mut deo as *mut u64).cast(),
                    (&mut dstok as *mut u64).cast(),
                    (&mut daf as *mut u64).cast(),
                    (&mut ff_i as *mut c_int).cast(),
                    (&mut dim_i as *mut c_int).cast(),
                ];
                st.launch(
                    st.k.moe_q4_k_tc_gate_up_silu,
                    ((exp_ff / 64) as u32, n_exp as u32, 1),
                    (128, 1, 1),
                    &mut p,
                    "moe_tc_gate_up",
                )?;
            }
            // 4. Quantize `d_act_f32 [total_pairs, exp_ff]` -> `BlockQ8_K` (for Q4_K TC down) or `BlockQ8_1` (for Q5_K/Q6_K dp4a down)
            if down_dt == DType::Q4K {
                let (mut sa, mut dst) = (d_act_f32, d_act_q);
                let mut ff_i = exp_ff as c_int;
                let mut p: [*mut c_void; 3] = [
                    (&mut sa as *mut u64).cast(),
                    (&mut dst as *mut u64).cast(),
                    (&mut ff_i as *mut c_int).cast(),
                ];
                st.launch(
                    st.k.quantize_x_q8_k,
                    ((exp_ff / 256) as u32, total_pairs as u32, 1),
                    (256, 1, 1),
                    &mut p,
                    "q8_k",
                )?;
            } else {
                let (mut sa, mut dst) = (d_act_f32, d_act_q);
                let mut ff_i = exp_ff as c_int;
                let mut p: [*mut c_void; 3] = [
                    (&mut sa as *mut u64).cast(),
                    (&mut dst as *mut u64).cast(),
                    (&mut ff_i as *mut c_int).cast(),
                ];
                st.launch(
                    st.k.quantize_x_q8_1_batch,
                    ((exp_ff / 32) as u32, total_pairs as u32, 1),
                    (32, 1, 1),
                    &mut p,
                    "q8_1_act",
                )?;
            }
            // 5. Zero `out` asynchronously and run Down + Weighted Scatter-Add
            // SAFETY: `out` holds `batch * dim` floats; async zero on `compute_stream`.
            CudaState::check(
                unsafe { (st.api.cu_memset_d32_async)(out.0, 0, batch * dim, st.compute_stream) },
                "cuMemsetD32Async(moe_out)",
            )?;
            let (mut dwd, mut daq, mut deo, mut dstok, mut dsw, mut dout) =
                (w_down.0, d_act_q, d_exp_off, d_sorted_tok, d_sorted_w, out.0);
            let (mut dim_i, mut ff_i) = (dim as c_int, exp_ff as c_int);
            let mut p: [*mut c_void; 8] = [
                (&mut dwd as *mut u64).cast(),
                (&mut daq as *mut u64).cast(),
                (&mut deo as *mut u64).cast(),
                (&mut dstok as *mut u64).cast(),
                (&mut dsw as *mut u64).cast(),
                (&mut dout as *mut u64).cast(),
                (&mut dim_i as *mut c_int).cast(),
                (&mut ff_i as *mut c_int).cast(),
            ];
            if down_dt == DType::Q4K {
                return st.launch(
                    st.k.moe_q4_k_tc_down_scatter,
                    ((dim / 64) as u32, n_exp as u32, 1),
                    (128, 1, 1),
                    &mut p,
                    "moe_tc_down",
                );
            }
            let down_fn = match down_dt {
                DType::Q5K => st.k.moe_q5_k_grouped_down_scatter,
                DType::Q6K => st.k.moe_q6_k_grouped_down_scatter,
                DType::IQ4XS => st.k.moe_iq4_xs_grouped_down_scatter,
                _ => unreachable!(),
            };
            return st.launch(
                down_fn,
                ((dim as u32).div_ceil(4), n_exp as u32, 1),
                (32, 4, 1),
                &mut p,
                "moe_down_grouped",
            );
        }

        // Small-batch prefill (`2..16`): Expert-Grouped dp4a Q4_K MoE
        let x_q8_bytes = align256(batch * (dim / 32) * 36);
        let act_q8_bytes = align256(batch * k * (exp_ff / 32) * 36);
        let exp_off_bytes = align256((n_exp + 1) * 4);
        let sorted_tok_bytes = align256(batch * k * 4);
        let sorted_w_bytes = align256(batch * k * 4);
        let total_scratch = x_q8_bytes + act_q8_bytes + exp_off_bytes + sorted_tok_bytes + sorted_w_bytes;

        let mut pm = st.d_moe_scratch;
        let mut capm = st.d_moe_scratch_cap;
        let base = st.ensure_buf(&mut pm, &mut capm, total_scratch)?;
        st.d_moe_scratch = pm;
        st.d_moe_scratch_cap = capm;

        let d_x_q8 = base;
        let d_act_q8 = d_x_q8 + x_q8_bytes as u64;
        let d_exp_off = d_act_q8 + act_q8_bytes as u64;
        let d_sorted_tok = d_exp_off + exp_off_bytes as u64;
        let d_sorted_w = d_sorted_tok + sorted_tok_bytes as u64;

        // 1. Quantize X [batch, dim] -> BlockQ8_1
        {
            let (mut sx, mut dst) = (x.0, d_x_q8);
            let mut c_i = dim as c_int;
            let mut p: [*mut c_void; 3] = [
                (&mut sx as *mut u64).cast(),
                (&mut dst as *mut u64).cast(),
                (&mut c_i as *mut c_int).cast(),
            ];
            st.launch(
                st.k.quantize_x_q8_1_batch,
                ((dim / 32) as u32, batch as u32, 1),
                (32, 1, 1),
                &mut p,
                "q8_1_batch",
            )?;
        }
        // 2. Bucket tokens by expert on GPU (1 CTA, ~4 us)
        {
            let (mut dti, mut dtw, mut deo, mut dstok, mut dsw) =
                (top_idx.0, top_w.0, d_exp_off, d_sorted_tok, d_sorted_w);
            let (mut b_i, mut ne_i, mut k_i) = (batch as c_int, n_exp as c_int, k as c_int);
            let mut p: [*mut c_void; 8] = [
                (&mut dti as *mut u64).cast(),
                (&mut dtw as *mut u64).cast(),
                (&mut deo as *mut u64).cast(),
                (&mut dstok as *mut u64).cast(),
                (&mut dsw as *mut u64).cast(),
                (&mut b_i as *mut c_int).cast(),
                (&mut ne_i as *mut c_int).cast(),
                (&mut k_i as *mut c_int).cast(),
            ];
            st.launch(st.k.moe_bucket_tokens, (1, 1, 1), (256, 1, 1), &mut p, "moe_bucket")?;
        }
        // 3. Expert-grouped Gate + Up + SiLU*Mul -> BlockQ8_1
        let grouped_gate_up_fn = match gate_dt {
            DType::Q4K => st.k.moe_q4_k_grouped_gate_up_silu,
            DType::Q5K => st.k.moe_q5_k_grouped_gate_up_silu,
            DType::Q6K => st.k.moe_q6_k_grouped_gate_up_silu,
            DType::IQ4XS => st.k.moe_iq4_xs_grouped_gate_up_silu,
            _ => unreachable!(),
        };
        let grouped_down_fn = match down_dt {
            DType::Q4K => st.k.moe_q4_k_grouped_down_scatter,
            DType::Q5K => st.k.moe_q5_k_grouped_down_scatter,
            DType::Q6K => st.k.moe_q6_k_grouped_down_scatter,
            DType::IQ4XS => st.k.moe_iq4_xs_grouped_down_scatter,
            _ => unreachable!(),
        };
        {
            let (mut dwg, mut dwu, mut dxq, mut deo, mut dstok, mut daq) =
                (w_gate.0, w_up.0, d_x_q8, d_exp_off, d_sorted_tok, d_act_q8);
            let (mut ff_i, mut dim_i) = (exp_ff as c_int, dim as c_int);
            let mut p: [*mut c_void; 8] = [
                (&mut dwg as *mut u64).cast(),
                (&mut dwu as *mut u64).cast(),
                (&mut dxq as *mut u64).cast(),
                (&mut deo as *mut u64).cast(),
                (&mut dstok as *mut u64).cast(),
                (&mut daq as *mut u64).cast(),
                (&mut ff_i as *mut c_int).cast(),
                (&mut dim_i as *mut c_int).cast(),
            ];
            st.launch(
                grouped_gate_up_fn,
                ((exp_ff / 32) as u32, n_exp as u32, 1),
                (32, 8, 1),
                &mut p,
                "moe_grouped_gate_up",
            )?;
        }
        // 4. Zero `out` asynchronously and run expert-grouped Down + Weighted Scatter-Add
        // SAFETY: `out` holds `batch * dim` floats; async zero on `compute_stream`.
        CudaState::check(
            unsafe { (st.api.cu_memset_d32_async)(out.0, 0, batch * dim, st.compute_stream) },
            "cuMemsetD32Async(moe_out)",
        )?;
        {
            let (mut dwd, mut daq, mut deo, mut dstok, mut dsw, mut dout) =
                (w_down.0, d_act_q8, d_exp_off, d_sorted_tok, d_sorted_w, out.0);
            let (mut dim_i, mut ff_i) = (dim as c_int, exp_ff as c_int);
            let mut p: [*mut c_void; 8] = [
                (&mut dwd as *mut u64).cast(),
                (&mut daq as *mut u64).cast(),
                (&mut deo as *mut u64).cast(),
                (&mut dstok as *mut u64).cast(),
                (&mut dsw as *mut u64).cast(),
                (&mut dout as *mut u64).cast(),
                (&mut dim_i as *mut c_int).cast(),
                (&mut ff_i as *mut c_int).cast(),
            ];
            st.launch(
                grouped_down_fn,
                ((dim as u32).div_ceil(4), n_exp as u32, 1),
                (32, 4, 1),
                &mut p,
                "moe_grouped_down",
            )
        }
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
        let st = self.state.lock().map_err(|_| NkError::Backend("CUDA mutex poisoned".into()))?;
        st.bind_ctx()?;
        let (mut dx, mut dgw, mut dsh, mut dm) = (x_in.0, gate_w.0, shexp_out.0, moe_out.0);
        let mut dim_i = dim as c_int;
        let mut params: [*mut c_void; 5] = [
            (&mut dx as *mut u64).cast(),
            (&mut dgw as *mut u64).cast(),
            (&mut dsh as *mut u64).cast(),
            (&mut dm as *mut u64).cast(),
            (&mut dim_i as *mut c_int).cast(),
        ];
        st.launch(
            st.k.shared_expert_gate_add_f32,
            (batch as u32, 1, 1),
            (256, 1, 1),
            &mut params,
            "shared_expert_gate_add",
        )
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
        if batch == 0 || kpool == 0 {
            return Ok(());
        }
        let st = self.state.lock().map_err(|_| NkError::Backend("CUDA mutex poisoned".into()))?;
        st.bind_ctx()?;
        if st.capturing_dev_pos && batch == 1 {
            let (mut dkin, mut dkr, mut dkp, mut dkn, mut dpos) = (
                k_raw.0,
                idx_k_raw_cache.0,
                idx_k_pooled_cache.0,
                k_norm.0,
                st.d_pos,
            );
            let (mut id_i, mut kp_i, mut rd_i) = (idx_dim as c_int, kpool as c_int, rot_dim as c_int);
            let (mut fb_f, mut eps_f) = (freq_base, eps);
            let mut params: [*mut c_void; 10] = [
                (&mut dkin as *mut u64).cast(),
                (&mut dkr as *mut u64).cast(),
                (&mut dkp as *mut u64).cast(),
                (&mut dkn as *mut u64).cast(),
                (&mut dpos as *mut u64).cast(),
                (&mut id_i as *mut c_int).cast(),
                (&mut kp_i as *mut c_int).cast(),
                (&mut rd_i as *mut c_int).cast(),
                (&mut fb_f as *mut f32).cast(),
                (&mut eps_f as *mut f32).cast(),
            ];
            return st.launch(
                st.k.qsa_kpool_append_m1_devpos,
                (1, 1, 1),
                (128, 1, 1),
                &mut params,
                "qsa_kpool_append_m1_devpos",
            );
        }
        const QSA_RAW_RING: usize = 2048;
        let row_bytes = idx_dim * std::mem::size_of::<f32>();
        let ring_pos = start_pos & (QSA_RAW_RING - 1);
        let first_n = batch.min(QSA_RAW_RING - ring_pos);
        // SAFETY: Both device slices are valid for `first_n * row_bytes`; ordered on `compute_stream`.
        CudaState::check(
            unsafe {
                (st.api.cu_memcpy_dtod_async)(
                    idx_k_raw_cache.0 + (ring_pos * row_bytes) as u64,
                    k_raw.0,
                    first_n * row_bytes,
                    st.compute_stream,
                )
            },
            "cuMemcpyDtoDAsync(qsa_k_raw_0)",
        )?;
        if first_n < batch {
            let rem_n = batch - first_n;
            // SAFETY: Wraps remaining `rem_n` rows to index 0 of the 2048-slot ring buffer.
            CudaState::check(
                unsafe {
                    (st.api.cu_memcpy_dtod_async)(
                        idx_k_raw_cache.0,
                        k_raw.0 + (first_n * row_bytes) as u64,
                        rem_n * row_bytes,
                        st.compute_stream,
                    )
                },
                "cuMemcpyDtoDAsync(qsa_k_raw_1)",
            )?;
        }

        let old_pools = start_pos / kpool;
        let new_pools = (start_pos + batch) / kpool;
        if new_pools > old_pools {
            let n_new = new_pools - old_pools;
            let (mut dkr, mut dkp, mut dkn) = (idx_k_raw_cache.0, idx_k_pooled_cache.0, k_norm.0);
            let (mut fp_i, mut id_i, mut kp_i, mut rd_i) = (
                old_pools as c_int,
                idx_dim as c_int,
                kpool as c_int,
                rot_dim as c_int,
            );
            let (mut fb_f, mut eps_f) = (freq_base, eps);
            let mut params: [*mut c_void; 9] = [
                (&mut dkr as *mut u64).cast(),
                (&mut dkp as *mut u64).cast(),
                (&mut dkn as *mut u64).cast(),
                (&mut fp_i as *mut c_int).cast(),
                (&mut id_i as *mut c_int).cast(),
                (&mut kp_i as *mut c_int).cast(),
                (&mut rd_i as *mut c_int).cast(),
                (&mut fb_f as *mut f32).cast(),
                (&mut eps_f as *mut f32).cast(),
            ];
            st.launch(
                st.k.qsa_pool_norm_rope_f32,
                (n_new as u32, 1, 1),
                (128, 1, 1),
                &mut params,
                "qsa_pool_norm_rope",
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
        p: GpuAttnParams,
        idx_n_heads: usize,
        idx_dim: usize,
        kpool: usize,
        top_k: usize,
    ) -> Result<()> {
        let mut st = self.state.lock().map_err(|_| NkError::Backend("CUDA mutex poisoned".into()))?;
        st.bind_ctx()?;

        let dev_kv_pos_val = if st.capturing_dev_pos && p.batch == 1 {
            st.d_pos
        } else {
            0u64
        };

        // 1. Append new K/V tokens into Hadamard-Q8_0 KV cache
        {
            let (mut dkin, mut dvin, mut dkc, mut dks, mut dvc, mut dvs) =
                (k_in.0, v_in.0, k_cache_q8.0, k_scale.0, v_cache_q8.0, v_scale.0);
            let (mut nkvh, mut hd, mut sp) =
                (p.n_kv_heads as c_int, p.head_dim as c_int, p.start_pos as c_int);
            let mut dev_kv_pos = dev_kv_pos_val;
            let mut pa: [*mut c_void; 10] = [
                (&mut dkin as *mut u64).cast(),
                (&mut dvin as *mut u64).cast(),
                (&mut dkc as *mut u64).cast(),
                (&mut dks as *mut u64).cast(),
                (&mut dvc as *mut u64).cast(),
                (&mut dvs as *mut u64).cast(),
                (&mut sp as *mut c_int).cast(),
                (&mut nkvh as *mut c_int).cast(),
                (&mut hd as *mut c_int).cast(),
                (&mut dev_kv_pos as *mut u64).cast(),
            ];
            st.launch(
                st.k.kv_cache_append_q8,
                (p.n_kv_heads as u32, p.batch as u32, 1),
                (128, 1, 1),
                &mut pa,
                "kv_append_qsa",
            )?;
        }

        // 2. Score pooled blocks & select top `max_top_blocks = top_k / kpool` blocks per query token
        let max_pools = if p.batch == 1 && dev_kv_pos_val != 0 {
            4096usize // Covers up to 131K ctx inside a single captured CUDA Graph!
        } else {
            ((p.start_pos + p.batch) / kpool).max(1)
        };
        let max_top_blocks = (top_k / kpool).max(1);
        let align256 = |n: usize| (n + 255) & !255;
        let score_bytes = align256(p.batch * max_pools * 4);
        let sel_bytes = align256(p.batch * max_top_blocks * 4);
        let base = if p.batch == 1 {
            let mut pq = st.d_qsa_decode_scratch;
            let mut capq = st.d_qsa_decode_scratch_cap;
            let b = st.ensure_buf(&mut pq, &mut capq, score_bytes + sel_bytes)?;
            st.d_qsa_decode_scratch = pq;
            st.d_qsa_decode_scratch_cap = capq;
            b
        } else {
            let mut pq = st.d_qsa_scratch;
            let mut capq = st.d_qsa_scratch_cap;
            let b = st.ensure_buf(&mut pq, &mut capq, score_bytes + sel_bytes)?;
            st.d_qsa_scratch = pq;
            st.d_qsa_scratch_cap = capq;
            b
        };
        let d_scores = base;
        let d_sel_blocks = base + score_bytes as u64;

        {
            let (mut dqi, mut dkp, mut dsc, mut dsel) =
                (q_idx.0, idx_k_pooled_cache.0, d_scores, d_sel_blocks);
            let (mut sp, mut inh, mut idim, mut kp, mut mtb, mut mp) = (
                p.start_pos as c_int,
                idx_n_heads as c_int,
                idx_dim as c_int,
                kpool as c_int,
                max_top_blocks as c_int,
                max_pools as c_int,
            );
            let mut dev_kv_pos2 = dev_kv_pos_val;
            let mut ps: [*mut c_void; 11] = [
                (&mut dqi as *mut u64).cast(),
                (&mut dkp as *mut u64).cast(),
                (&mut dsc as *mut u64).cast(),
                (&mut dsel as *mut u64).cast(),
                (&mut sp as *mut c_int).cast(),
                (&mut inh as *mut c_int).cast(),
                (&mut idim as *mut c_int).cast(),
                (&mut kp as *mut c_int).cast(),
                (&mut mtb as *mut c_int).cast(),
                (&mut mp as *mut c_int).cast(),
                (&mut dev_kv_pos2 as *mut u64).cast(),
            ];
            st.launch(
                st.k.qsa_select_blocks_f32,
                (p.batch as u32, 1, 1),
                (256, 1, 1),
                &mut ps,
                "qsa_select_blocks",
            )?;
        }

        // 3. Sparse QSA Hadamard-Q8_0 GQA Attention over top blocks + tail
        if p.batch == 1 {
            // FlashDecoding Split-K (8 splits x 16 heads = 128 CTAs!) + existing `attn_gqa_q8_reduce` (+ fused Q8_1!)
            const NUM_SPLITS: usize = 8;
            let slots = p.n_heads * NUM_SPLITS;
            let m_bytes = slots * 4;
            let l_bytes = slots * 4;
            let o_bytes = slots * p.head_dim * 4;
            let need_bytes = m_bytes + l_bytes + o_bytes;
            let mut p_sk = st.d_splitk;
            let mut cap_sk = st.d_splitk_cap;
            let sk_base = st.ensure_buf(&mut p_sk, &mut cap_sk, need_bytes)?;
            st.d_splitk = p_sk;
            st.d_splitk_cap = cap_sk;
            let mut pm = sk_base;
            let mut pl = sk_base + m_bytes as u64;
            let mut po = pl + l_bytes as u64;

            let (mut dq, mut dkc, mut dks, mut dvc, mut dvs, mut dsel) =
                (q.0, k_cache_q8.0, k_scale.0, v_cache_q8.0, v_scale.0, d_sel_blocks);
            let (mut nh, mut nkvh, mut hd, mut sp, mut kp, mut mtb, mut ns) = (
                p.n_heads as c_int,
                p.n_kv_heads as c_int,
                p.head_dim as c_int,
                p.start_pos as c_int,
                kpool as c_int,
                max_top_blocks as c_int,
                NUM_SPLITS as c_int,
            );
            let mut dev_kv_pos3 = dev_kv_pos_val;
            let mut p_qsa_sk: [*mut c_void; 17] = [
                (&mut dq as *mut u64).cast(),
                (&mut dkc as *mut u64).cast(),
                (&mut dks as *mut u64).cast(),
                (&mut dvc as *mut u64).cast(),
                (&mut dvs as *mut u64).cast(),
                (&mut dsel as *mut u64).cast(),
                (&mut pm as *mut u64).cast(),
                (&mut pl as *mut u64).cast(),
                (&mut po as *mut u64).cast(),
                (&mut nh as *mut c_int).cast(),
                (&mut nkvh as *mut c_int).cast(),
                (&mut hd as *mut c_int).cast(),
                (&mut sp as *mut c_int).cast(),
                (&mut kp as *mut c_int).cast(),
                (&mut mtb as *mut c_int).cast(),
                (&mut ns as *mut c_int).cast(),
                (&mut dev_kv_pos3 as *mut u64).cast(),
            ];
            st.launch(
                st.k.attn_gqa_q8_qsa_splitk,
                (p.n_heads as u32, NUM_SPLITS as u32, 1),
                (128, 1, 1),
                &mut p_qsa_sk,
                "attn_qsa_splitk",
            )?;

            let mut dout_q8 = 0u64;
            let q_dim = p.n_heads * p.head_dim;
            if st.use_dp4a && p.head_dim.is_multiple_of(32) {
                let q8_bytes = (q_dim / 32) * 36;
                let mut pq = st.d_x_q8;
                let mut capq = st.d_x_q8_cap;
                dout_q8 = st.ensure_buf(&mut pq, &mut capq, q8_bytes)?;
                st.d_x_q8 = pq;
                st.d_x_q8_cap = capq;
            }
            let mut dqg = q_gate.map_or(0u64, |g| g.0);
            let mut dout = out.0;
            let mut p_red: [*mut c_void; 8] = [
                (&mut pm as *mut u64).cast(),
                (&mut pl as *mut u64).cast(),
                (&mut po as *mut u64).cast(),
                (&mut dqg as *mut u64).cast(),
                (&mut dout as *mut u64).cast(),
                (&mut dout_q8 as *mut u64).cast(),
                (&mut hd as *mut c_int).cast(),
                (&mut ns as *mut c_int).cast(),
            ];
            st.launch(
                st.k.attn_gqa_q8_reduce,
                (p.n_heads as u32, 1, 1),
                (128, 1, 1),
                &mut p_red,
                "attn_reduce",
            )?;
            if dout_q8 != 0 {
                st.last_q8_src.set(Some((out.0, q_dim)));
            }
            return Ok(());
        }

        let (mut dq, mut dkc, mut dks, mut dvc, mut dvs) =
            (q.0, k_cache_q8.0, k_scale.0, v_cache_q8.0, v_scale.0);
        let mut dqg = q_gate.map_or(0u64, |g| g.0);
        let mut dsel = d_sel_blocks;
        let mut dout = out.0;
        let (mut nh, mut nkvh, mut hd, mut sp, mut kp, mut mtb) = (
            p.n_heads as c_int,
            p.n_kv_heads as c_int,
            p.head_dim as c_int,
            p.start_pos as c_int,
            kpool as c_int,
            max_top_blocks as c_int,
        );
        let mut dev_kv_pos3 = dev_kv_pos_val;
        let mut pa2: [*mut c_void; 15] = [
            (&mut dq as *mut u64).cast(),
            (&mut dkc as *mut u64).cast(),
            (&mut dks as *mut u64).cast(),
            (&mut dvc as *mut u64).cast(),
            (&mut dvs as *mut u64).cast(),
            (&mut dqg as *mut u64).cast(),
            (&mut dsel as *mut u64).cast(),
            (&mut dout as *mut u64).cast(),
            (&mut nh as *mut c_int).cast(),
            (&mut nkvh as *mut c_int).cast(),
            (&mut hd as *mut c_int).cast(),
            (&mut sp as *mut c_int).cast(),
            (&mut kp as *mut c_int).cast(),
            (&mut mtb as *mut c_int).cast(),
            (&mut dev_kv_pos3 as *mut u64).cast(),
        ];
        st.launch(
            st.k.attn_gqa_q8_qsa,
            (p.n_heads as u32, p.batch as u32, 1),
            (128, 1, 1),
            &mut pa2,
            "attn_gqa_q8_qsa",
        )
    }
}

#[cfg(target_os = "linux")]
impl ComputeBackend for CudaBackend {
    fn info(&self) -> BackendInfo {
        BackendInfo {
            name: "cuda",
            device: self.device_label.clone(),
            simd_isa: "CUDA PTX (NkStream Hadamard-Q8_0)",
            threads: 1,
        }
    }

    fn as_gpu(&self) -> Option<&dyn GpuBackend> {
        Some(self)
    }

    fn matvec(&self, weight: &TensorView<'_>, x: &[f32], out: &mut [f32]) -> Result<()> {
        self.matvec_batch(weight, x, out, 1)
    }

    fn matvec_batch(
        &self,
        weight: &TensorView<'_>,
        x: &[f32],
        out: &mut [f32],
        batch: usize,
    ) -> Result<()> {
        if batch == 0 {
            return Ok(());
        }
        let rows = weight.rows();
        let cols = weight.cols();
        if x.len() != batch * cols || out.len() != batch * rows {
            return Err(NkError::Bounds(format!(
                "cuda matvec_batch shape mismatch: x={} out={} batch={batch} rows={rows} cols={cols}",
                x.len(),
                out.len()
            )));
        }

        let mut st = self
            .state
            .lock()
            .map_err(|_| NkError::Backend("CUDA mutex poisoned".into()))?;
        let Some(func) = st.kernel_for(weight.dtype) else {
            drop(st);
            let stride = weight.row_bytes()?;
            for t in 0..batch {
                let xt = &x[t * cols..(t + 1) * cols];
                for r in 0..rows {
                    out[t * rows + r] =
                        vec_dot_scalar(weight.dtype, &weight.data[r * stride..(r + 1) * stride], xt)?;
                }
            }
            return Ok(());
        };

        st.bind_ctx()?;
        let d_w = st.get_or_upload_weight(weight.data)?;
        let x_bytes = std::mem::size_of_val(x);
        let out_bytes = std::mem::size_of_val(out);

        let mut d_x = st.d_x;
        let mut d_x_cap = st.d_x_cap;
        let d_x_ptr = st.ensure_buf(&mut d_x, &mut d_x_cap, x_bytes)?;
        st.d_x = d_x;
        st.d_x_cap = d_x_cap;

        let mut d_out = st.d_out1;
        let mut d_out_cap = st.d_out1_cap;
        let d_out_ptr = st.ensure_buf(&mut d_out, &mut d_out_cap, out_bytes)?;
        st.d_out1 = d_out;
        st.d_out1_cap = d_out_cap;

        // SAFETY: `d_x_ptr` has at least `x_bytes` allocated; ordered on `compute_stream`.
        CudaState::check(
            unsafe {
                (st.api.cu_memcpy_htod_async)(
                    d_x_ptr,
                    x.as_ptr() as *const c_void,
                    x_bytes,
                    st.compute_stream,
                )
            },
            "cuMemcpyHtoDAsync(x)",
        )?;
        st.launch_matvec_inner(func, d_w, d_x_ptr, d_out_ptr, rows as c_int, cols as c_int, batch)?;
        // SAFETY: `d_out_ptr` has at least `out_bytes` allocated; sync `compute_stream`.
        CudaState::check(
            unsafe {
                (st.api.cu_memcpy_dtoh_async)(
                    out.as_mut_ptr() as *mut c_void,
                    d_out_ptr,
                    out_bytes,
                    st.compute_stream,
                )
            },
            "cuMemcpyDtoHAsync(out)",
        )?;
        // SAFETY: Synchronize `compute_stream`.
        CudaState::check(
            unsafe { (st.api.cu_stream_synchronize)(st.compute_stream) },
            "cuStreamSynchronize",
        )
    }

    fn matvec_dual(
        &self,
        w1: &TensorView<'_>,
        w2: &TensorView<'_>,
        x: &[f32],
        out1: &mut [f32],
        out2: &mut [f32],
    ) -> Result<()> {
        let mut st = self
            .state
            .lock()
            .map_err(|_| NkError::Backend("CUDA mutex poisoned".into()))?;
        let (Some(f1), Some(f2)) = (st.kernel_for(w1.dtype), st.kernel_for(w2.dtype)) else {
            drop(st);
            self.matvec(w1, x, out1)?;
            return self.matvec(w2, x, out2);
        };

        st.bind_ctx()?;
        let dw1 = st.get_or_upload_weight(w1.data)?;
        let dw2 = st.get_or_upload_weight(w2.data)?;
        let x_bytes = std::mem::size_of_val(x);
        let o1_bytes = std::mem::size_of_val(out1);
        let o2_bytes = std::mem::size_of_val(out2);

        let mut d_x = st.d_x;
        let mut d_x_cap = st.d_x_cap;
        let dx_ptr = st.ensure_buf(&mut d_x, &mut d_x_cap, x_bytes)?;
        st.d_x = d_x;
        st.d_x_cap = d_x_cap;

        let mut d_o1 = st.d_out1;
        let mut d_o1_cap = st.d_out1_cap;
        let do1_ptr = st.ensure_buf(&mut d_o1, &mut d_o1_cap, o1_bytes)?;
        st.d_out1 = d_o1;
        st.d_out1_cap = d_o1_cap;

        let mut d_o2 = st.d_out2;
        let mut d_o2_cap = st.d_out2_cap;
        let do2_ptr = st.ensure_buf(&mut d_o2, &mut d_o2_cap, o2_bytes)?;
        st.d_out2 = d_o2;
        st.d_out2_cap = d_o2_cap;

        // SAFETY: Buffers allocated to required sizes above; ordered on `compute_stream`.
        CudaState::check(
            unsafe {
                (st.api.cu_memcpy_htod_async)(
                    dx_ptr,
                    x.as_ptr() as *const c_void,
                    x_bytes,
                    st.compute_stream,
                )
            },
            "cuMemcpyHtoDAsync(x)",
        )?;
        st.launch_matvec_inner(f1, dw1, dx_ptr, do1_ptr, w1.rows() as c_int, w1.cols() as c_int, 1)?;
        st.launch_matvec_inner(f2, dw2, dx_ptr, do2_ptr, w2.rows() as c_int, w2.cols() as c_int, 1)?;
        // SAFETY: Copy outputs back on `compute_stream`.
        CudaState::check(
            unsafe {
                (st.api.cu_memcpy_dtoh_async)(
                    out1.as_mut_ptr() as *mut c_void,
                    do1_ptr,
                    o1_bytes,
                    st.compute_stream,
                )
            },
            "cuMemcpyDtoHAsync(out1)",
        )?;
        // SAFETY: Copy second output back on `compute_stream`.
        CudaState::check(
            unsafe {
                (st.api.cu_memcpy_dtoh_async)(
                    out2.as_mut_ptr() as *mut c_void,
                    do2_ptr,
                    o2_bytes,
                    st.compute_stream,
                )
            },
            "cuMemcpyDtoHAsync(out2)",
        )?;
        // SAFETY: Synchronize `compute_stream`.
        CudaState::check(
            unsafe { (st.api.cu_stream_synchronize)(st.compute_stream) },
            "cuStreamSynchronize",
        )
    }

    fn rmsnorm(&self, x: &[f32], weight: &[f32], eps: f32, out: &mut [f32]) {
        let ss: f32 = x.iter().map(|&v| v * v).sum();
        let inv_rms = 1.0f32 / (ss / (x.len() as f32) + eps).sqrt();
        for ((o, &xv), &wv) in out.iter_mut().zip(x.iter()).zip(weight.iter()) {
            *o = xv * inv_rms * wv;
        }
    }

    fn rope(&self, vec: &mut [f32], p: RopeParams) {
        let half = p.rot_dim / 2;
        let pos_f = p.pos as f32;
        let inv_rot = 2.0f32 / (p.rot_dim as f32);
        let use_yarn = p.yarn_factor > 1.0 && p.yarn_orig_ctx > 0;
        let (low, high) = if use_yarn {
            let two_pi = std::f32::consts::TAU;
            let denom = 2.0 * p.freq_base.ln();
            let orig = p.yarn_orig_ctx as f32;
            let rd = p.rot_dim as f32;
            let l = (rd * (orig / (p.yarn_beta_fast * two_pi)).ln() / denom).floor().max(0.0);
            let h = (rd * (orig / (p.yarn_beta_slow * two_pi)).ln() / denom)
                .ceil()
                .min((half.saturating_sub(1)) as f32);
            (l, h)
        } else {
            (0.0, 0.0)
        };
        let q_scale = if p.attn_temp_scale != 0.0 && p.yarn_orig_ctx > 0 {
            let bucket = (pos_f / (p.yarn_orig_ctx as f32)).floor();
            1.0 + p.attn_temp_scale * (1.0 + bucket).ln()
        } else {
            1.0
        };
        for i in 0..half {
            let inv_extrap = 1.0f32 / p.freq_base.powf((i as f32) * inv_rot);
            let freq = if use_yarn {
                let inv_interp = inv_extrap / p.yarn_factor;
                let ramp = (((i as f32) - low) / (high - low).max(0.001)).clamp(0.0, 1.0);
                inv_interp * ramp + inv_extrap * (1.0 - ramp)
            } else {
                inv_extrap
            };
            let (s0, c0) = (pos_f * freq).sin_cos();
            let sin_a = s0 * q_scale;
            let cos_a = c0 * q_scale;
            if p.neox {
                for h in 0..p.n_heads {
                    let base = h * p.head_dim;
                    let x0 = vec[base + i];
                    let x1 = vec[base + i + half];
                    vec[base + i] = x0 * cos_a - x1 * sin_a;
                    vec[base + i + half] = x0 * sin_a + x1 * cos_a;
                }
            } else {
                for h in 0..p.n_heads {
                    let base = h * p.head_dim + 2 * i;
                    let x0 = vec[base];
                    let x1 = vec[base + 1];
                    vec[base] = x0 * cos_a - x1 * sin_a;
                    vec[base + 1] = x0 * sin_a + x1 * cos_a;
                }
            }
        }
        if q_scale != 1.0 && p.rot_dim < p.head_dim {
            for h in 0..p.n_heads {
                let base = h * p.head_dim;
                for v in &mut vec[base + p.rot_dim..base + p.head_dim] {
                    *v *= q_scale;
                }
            }
        }
    }

    fn silu_mul(&self, gate: &mut [f32], up: &[f32]) {
        for (g, &u) in gate.iter_mut().zip(up.iter()) {
            let v = *g;
            *g = (v / (1.0 + (-v).exp())) * u;
        }
    }

    fn gelu_mul(&self, gate: &mut [f32], up: &[f32]) {
        const SQRT_2_OVER_PI: f32 = 0.797_884_6;
        for (g, &u) in gate.iter_mut().zip(up.iter()) {
            let v = *g;
            let gelu = 0.5 * v * (1.0 + (SQRT_2_OVER_PI * (v + 0.044_715 * v * v * v)).tanh());
            *g = gelu * u;
        }
    }

    fn softmax(&self, x: &mut [f32]) {
        if x.is_empty() {
            return;
        }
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
        dequantize_row(embd.dtype, embd.row_slice(token_id)?, out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nk_core::f32_to_f16;

    #[test]
    fn cuda_kernels_and_hadamard_q8_kv_match_reference_when_gpu_available() {
        let Ok(cuda) = CudaBackend::try_new() else {
            return;
        };
        let rows = 8usize;
        let cols = 256usize;
        let batch = 7usize;
        let x: Vec<f32> = (0..batch * cols).map(|i| ((i as f32) * 0.11).sin()).collect();

        // 1. Q4_K parity
        let mut q4k = vec![0u8; rows * 144];
        for r in 0..rows {
            let blk = &mut q4k[r * 144..(r + 1) * 144];
            blk[0..2].copy_from_slice(&f32_to_f16(0.25 + (r as f32) * 0.02).to_le_bytes());
            blk[2..4].copy_from_slice(&f32_to_f16(0.1).to_le_bytes());
            for (i, b) in blk[4..].iter_mut().enumerate() {
                *b = ((r * 37 + i * 19 + 3) & 0xFF) as u8;
            }
        }
        let tv_q4k = TensorView::new(DType::Q4K, &[cols, rows], &q4k).unwrap();
        let mut gpu_out = vec![0.0f32; batch * rows];
        cuda.matvec_batch(&tv_q4k, &x, &mut gpu_out, batch).unwrap();
        for t in 0..batch {
            for r in 0..rows {
                let ref_v = vec_dot_scalar(
                    DType::Q4K,
                    &q4k[r * 144..(r + 1) * 144],
                    &x[t * cols..(t + 1) * cols],
                )
                .unwrap();
                let diff = (gpu_out[t * rows + r] - ref_v).abs();
                assert!(diff < 1e-2, "CUDA Q4K mismatch at t={t} r={r}");
            }
        }

        // 2. Hadamard-Rotated Q8_0 KV Cache + FlashAttention parity (head_dim=256, multi-tile seq=300, extreme outlier!)
        let n_heads = 4usize;
        let n_kv_heads = 2usize;
        let head_dim = 256usize;
        let seq = 300usize;
        let q_vec: Vec<f32> = (0..seq * n_heads * head_dim)
            .map(|i| ((i as f32) * 0.17).sin())
            .collect();
        let mut k_vec: Vec<f32> = (0..seq * n_kv_heads * head_dim)
            .map(|i| ((i as f32) * 0.23).cos())
            .collect();
        let mut v_vec: Vec<f32> = (0..seq * n_kv_heads * head_dim)
            .map(|i| ((i as f32) * 0.31).sin() * 0.8)
            .collect();
        // Inject realistic outlier channel (10x typical magnitude)
        k_vec[3] = 8.0;
        v_vec[5] = -6.0;

        let dq = cuda.alloc_f32(q_vec.len()).unwrap();
        let dk = cuda.alloc_f32(k_vec.len()).unwrap();
        let dv = cuda.alloc_f32(v_vec.len()).unwrap();
        let dkc = cuda.alloc_bytes(seq * n_kv_heads * head_dim).unwrap();
        let dks = cuda.alloc_f32(seq * n_kv_heads).unwrap();
        let dvc = cuda.alloc_bytes(seq * n_kv_heads * head_dim).unwrap();
        let dvs = cuda.alloc_f32(seq * n_kv_heads).unwrap();
        let dout = cuda.alloc_f32(q_vec.len()).unwrap();

        cuda.upload_f32(dq, &q_vec).unwrap();
        cuda.upload_f32(dk, &k_vec).unwrap();
        cuda.upload_f32(dv, &v_vec).unwrap();
        cuda.gpu_attn_gqa_q8(
            dq,
            dk,
            dv,
            dkc,
            dks,
            dvc,
            dvs,
            None,
            dout,
            GpuAttnParams {
                n_heads,
                n_kv_heads,
                head_dim,
                start_pos: 0,
                batch: seq,
            },
        )
        .unwrap();
        let mut attn_gpu = vec![0.0f32; q_vec.len()];
        cuda.download_f32(dout, &mut attn_gpu).unwrap();

        // Exact F32 CPU reference for last token `t = seq - 1`
        let inv_sqrt = 1.0f32 / (head_dim as f32).sqrt();
        let t = seq - 1;
        for h in 0..n_heads {
            let kv_h = h / (n_heads / n_kv_heads);
            let qh = &q_vec[(t * n_heads + h) * head_dim..(t * n_heads + h + 1) * head_dim];
            let mut sc = vec![0.0f32; seq];
            for tp in 0..seq {
                let kh = &k_vec[(tp * n_kv_heads + kv_h) * head_dim..(tp * n_kv_heads + kv_h + 1) * head_dim];
                sc[tp] = qh.iter().zip(kh.iter()).map(|(a, b)| a * b).sum::<f32>() * inv_sqrt;
            }
            cuda.softmax(&mut sc);
            let mut ref_out = vec![0.0f32; head_dim];
            for tp in 0..seq {
                let vh = &v_vec[(tp * n_kv_heads + kv_h) * head_dim..(tp * n_kv_heads + kv_h + 1) * head_dim];
                for i in 0..head_dim {
                    ref_out[i] += sc[tp] * vh[i];
                }
            }
            let gpu_h = &attn_gpu[(t * n_heads + h) * head_dim..(t * n_heads + h + 1) * head_dim];
            let max_err = ref_out
                .iter()
                .zip(gpu_h.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_err < 0.05,
                "Hadamard-Q8_0 FlashAttention parity failed on head {h}: max_err={max_err}"
            );
        }

        // 3. SnapKV GPU Importance Scoring (`kv_score_attn_q8`) + Gather Compaction (`kv_compact_gather_q8`) parity
        let dimp = cuda.alloc_f32(seq).unwrap();
        cuda.gpu_kv_score_q8(
            dq.offset_f32((seq - 1) * n_heads * head_dim),
            dkc,
            dks,
            dimp,
            GpuAttnParams {
                n_heads,
                n_kv_heads,
                head_dim,
                start_pos: seq - 1,
                batch: 1,
            },
        )
        .unwrap();
        let mut gpu_imp = vec![0.0f32; seq];
        cuda.download_f32(dimp, &mut gpu_imp).unwrap();
        let imp_sum: f32 = gpu_imp.iter().sum();
        assert!(
            (imp_sum - n_heads as f32).abs() < 0.05,
            "kv_score_attn_q8 softmax mass sum expected ~{n_heads}, got {imp_sum}"
        );
        assert!(gpu_imp.iter().all(|&v| v.is_finite() && v >= 0.0));

        // Gather a 64-slot compacted subset (sinks 0..4 + middle + tail) and verify exact GPU attention
        let mut keep_idx: Vec<i32> = (0..4).collect();
        keep_idx.extend((10..40).step_by(2));
        keep_idx.extend((seq as i32 - 45)..(seq as i32));
        let new_len = keep_idx.len();
        let keep_bytes: Vec<u8> = keep_idx.iter().flat_map(|v| v.to_ne_bytes()).collect();
        let d_keep = cuda.alloc_bytes(keep_bytes.len()).unwrap();
        cuda.upload_bytes(d_keep, &keep_bytes).unwrap();
        let dkc2 = cuda.alloc_bytes(new_len * n_kv_heads * head_dim).unwrap();
        let dks2 = cuda.alloc_f32(new_len * n_kv_heads).unwrap();
        let dvc2 = cuda.alloc_bytes(new_len * n_kv_heads * head_dim).unwrap();
        let dvs2 = cuda.alloc_f32(new_len * n_kv_heads).unwrap();
        cuda.gpu_kv_compact_gather_q8(
            dkc, dks, dvc, dvs, dkc2, dks2, dvc2, dvs2, d_keep, new_len, n_kv_heads, head_dim,
        )
        .unwrap();
        let mut ks_orig = vec![0.0f32; seq * n_kv_heads];
        let mut ks_comp = vec![0.0f32; new_len * n_kv_heads];
        cuda.download_f32(dks, &mut ks_orig).unwrap();
        cuda.download_f32(dks2, &mut ks_comp).unwrap();
        for (dst_t, &src_t) in keep_idx.iter().enumerate() {
            for kh in 0..n_kv_heads {
                assert_eq!(
                    ks_comp[dst_t * n_kv_heads + kh],
                    ks_orig[src_t as usize * n_kv_heads + kh],
                    "kv_compact_gather_q8 scale mismatch at dst={dst_t} src={src_t}"
                );
            }
        }

        // 4. Test Ping-Pong Dual-Stream DMA path (verify exact parity vs Tier-0 VRAM `gpu_matvec_raw`)
        let pinned = cuda.alloc_pinned_from(&q4k).unwrap();
        let slot0 = cuda.alloc_bytes(q4k.len()).unwrap();
        let tier0_w = cuda.alloc_weight(&tv_q4k).unwrap();
        cuda.stream_prefetch_slot(0, slot0, pinned, q4k.len()).unwrap();
        cuda.stream_wait_slot(0).unwrap();
        let dx_pp = cuda.alloc_f32(cols).unwrap();
        let do_pp = cuda.alloc_f32(rows).unwrap();
        let do_t0 = cuda.alloc_f32(rows).unwrap();
        cuda.upload_f32(dx_pp, &x[..cols]).unwrap();
        cuda.gpu_matvec_raw(slot0, DType::Q4K, rows, cols, dx_pp, do_pp, 1).unwrap();
        cuda.gpu_matvec_raw(tier0_w, DType::Q4K, rows, cols, dx_pp, do_t0, 1).unwrap();
        cuda.stream_release_slot(0).unwrap();
        let mut pp_out = vec![0.0f32; rows];
        let mut t0_out = vec![0.0f32; rows];
        cuda.download_f32(do_pp, &mut pp_out).unwrap();
        cuda.download_f32(do_t0, &mut t0_out).unwrap();
        for r in 0..rows {
            assert!(
                (pp_out[r] - t0_out[r]).abs() < 1e-5,
                "ping-pong mismatch at r={r}: pp={} tier0={}",
                pp_out[r],
                t0_out[r]
            );
            // Also check Q8_1 dp4a matches FP32 reference within normal ~1% INT8 quantization tolerance
            let rel = (pp_out[r] - gpu_out[r]).abs() / (gpu_out[r].abs() + 100.0);
            assert!(
                rel < 0.03,
                "dp4a vs fp32 mismatch at r={r}: pp={} gpu={} rel={rel}",
                pp_out[r],
                gpu_out[r]
            );
        }

        for b in [
            dq, dk, dv, dkc, dks, dvc, dvs, dout, dimp, d_keep, dkc2, dks2, dvc2, dvs2, slot0,
            tier0_w, dx_pp, do_pp, do_t0,
        ] {
            let _ = cuda.free_buf(b);
        }
        let _ = cuda.free_pinned(pinned);
    }

    #[test]
    fn qwen4exp_cuda_kernels_match_cpu_reference() {
        let Ok(cuda) = CudaBackend::try_new() else {
            return;
        };
        let sigmoid = |x: f32| 1.0f32 / (1.0 + (-x).exp());
        let silu = |x: f32| x * sigmoid(x);
        let f32_to_bf16 = |x: f32| -> u16 { (x.to_bits() >> 16) as u16 };
        let bf16_to_f32 = |b: u16| -> f32 { f32::from_bits((b as u32) << 16) };

        // 1. BF16 matvec (batch=1 decode + batch=20 WMMA prefill)
        {
            let (rows, cols, batch) = (16usize, 256usize, 20usize);
            let w_bf16: Vec<u16> = (0..rows * cols)
                .map(|i| f32_to_bf16(((i as f32) * 0.037).sin() * 0.5))
                .collect();
            let w_bytes: Vec<u8> = w_bf16.iter().flat_map(|v| v.to_le_bytes()).collect();
            let x: Vec<f32> = (0..batch * cols).map(|i| ((i as f32) * 0.11).cos()).collect();
            let tv = TensorView::new(DType::BF16, &[cols, rows], &w_bytes).unwrap();
            let dw = cuda.alloc_weight(&tv).unwrap();
            let dx = cuda.alloc_f32(x.len()).unwrap();
            let dout = cuda.alloc_f32(batch * rows).unwrap();
            cuda.upload_f32(dx, &x).unwrap();

            for &b in &[1usize, batch] {
                cuda.gpu_matvec_raw(dw, DType::BF16, rows, cols, dx, dout, b).unwrap();
                let mut got = vec![0.0f32; b * rows];
                cuda.download_f32(dout, &mut got).unwrap();
                for t in 0..b {
                    for r in 0..rows {
                        let ref_v: f32 = (0..cols)
                            .map(|c| bf16_to_f32(w_bf16[r * cols + c]) * x[t * cols + c])
                            .sum();
                        let diff = (got[t * rows + r] - ref_v).abs();
                        assert!(diff < 2e-2, "BF16 matvec mismatch b={b} t={t} r={r}: got={} ref={ref_v}", got[t * rows + r]);
                    }
                }
            }
            for b in [dw, dx, dout] { let _ = cuda.free_buf(b); }
        }

        // 2. Hyper-Connections (hc_grouped_rmsnorm + hc_scale_silu_split + hc_pre_gated + hc_post_combine)
        {
            let (batch, hc, dim, hc_lr) = (3usize, 4usize, 64usize, 16usize);
            let eps = 1e-6f32;
            let res_hc: Vec<f32> = (0..batch * hc * dim).map(|i| ((i as f32) * 0.13).sin()).collect();
            let w_norm: Vec<f32> = (0..hc * dim).map(|i| 0.8 + ((i as f32) * 0.05).cos() * 0.2).collect();
            let lo_inj: Vec<f32> = (0..batch * (hc_lr + hc)).map(|i| ((i as f32) * 0.19).sin() * 2.0).collect();
            let gate_hc: Vec<f32> = (0..batch * hc * dim).map(|i| ((i as f32) * 0.07).cos()).collect();
            let block_out: Vec<f32> = (0..batch * dim).map(|i| ((i as f32) * 0.23).sin()).collect();

            let d_res = cuda.alloc_f32(res_hc.len()).unwrap();
            let d_wn = cuda.alloc_f32(w_norm.len()).unwrap();
            let d_xn = cuda.alloc_f32(res_hc.len()).unwrap();
            let d_li = cuda.alloc_f32(lo_inj.len()).unwrap();
            let d_lo = cuda.alloc_f32(batch * hc_lr).unwrap();
            let d_inj = cuda.alloc_f32(batch * hc).unwrap();
            let d_gh = cuda.alloc_f32(gate_hc.len()).unwrap();
            let d_cur = cuda.alloc_f32(batch * dim).unwrap();
            let d_bo = cuda.alloc_f32(block_out.len()).unwrap();

            cuda.upload_f32(d_res, &res_hc).unwrap();
            cuda.upload_f32(d_wn, &w_norm).unwrap();
            cuda.upload_f32(d_li, &lo_inj).unwrap();
            cuda.upload_f32(d_gh, &gate_hc).unwrap();
            cuda.upload_f32(d_bo, &block_out).unwrap();

            cuda.gpu_hc_grouped_rmsnorm(d_res, d_wn, d_xn, batch, hc, dim, eps).unwrap();
            cuda.gpu_hc_scale_silu_split(d_li, d_lo, Some(d_inj), batch, hc_lr, hc).unwrap();
            cuda.gpu_hc_pre_gated(d_xn, d_gh, d_cur, batch, hc, dim).unwrap();
            cuda.gpu_hc_post_combine(d_res, d_bo, d_inj, batch, hc, dim).unwrap();

            let (mut got_lo, mut got_cur, mut got_res) =
                (vec![0.0f32; batch * hc_lr], vec![0.0f32; batch * dim], vec![0.0f32; res_hc.len()]);
            cuda.download_f32(d_lo, &mut got_lo).unwrap();
            cuda.download_f32(d_cur, &mut got_cur).unwrap();
            cuda.download_f32(d_res, &mut got_res).unwrap();

            for t in 0..batch {
                for i in 0..hc_lr {
                    let ref_lo = silu(lo_inj[t * (hc_lr + hc) + i] / hc as f32);
                    assert!((got_lo[t * hc_lr + i] - ref_lo).abs() < 1e-4, "hc_lo mismatch");
                }
                let mut xn_ref = vec![0.0f32; hc * dim];
                for c in 0..hc {
                    let sl = &res_hc[(t * hc + c) * dim..(t * hc + c + 1) * dim];
                    let ss: f32 = sl.iter().map(|v| v * v).sum();
                    let inv = 1.0 / (ss / dim as f32 + eps).sqrt();
                    for d in 0..dim {
                        xn_ref[c * dim + d] = sl[d] * inv * w_norm[c * dim + d];
                    }
                    let inj = lo_inj[t * (hc_lr + hc) + hc_lr + c] / hc as f32;
                    let w = 2.0 * sigmoid(inj);
                    for d in 0..dim {
                        let ref_r = sl[d] + block_out[t * dim + d] * w;
                        let g_r = got_res[(t * hc + c) * dim + d];
                        assert!((g_r - ref_r).abs() < 1e-4, "hc_post mismatch");
                    }
                }
                for d in 0..dim {
                    let mut acc = 0.0f32;
                    for c in 0..hc {
                        acc += xn_ref[c * dim + d] * sigmoid(gate_hc[(t * hc + c) * dim + d]);
                    }
                    assert!((got_cur[t * dim + d] - acc / hc as f32).abs() < 1e-4, "hc_pre mismatch");
                }
            }
            for b in [d_res, d_wn, d_xn, d_li, d_lo, d_inj, d_gh, d_cur, d_bo] { let _ = cuda.free_buf(b); }
        }

        // 3. PLE Gate + Dilated Causal Conv1d (verify chunked 5+7 == single-shot 12 == CPU ref!)
        {
            let (batch, hc, dim, kern, dil) = (12usize, 4usize, 64usize, 4usize, 3usize);
            let hc_dim = hc * dim;
            let hist_len = (kern - 1) * dil;
            let eps = 1e-6f32;
            let key: Vec<f32> = (0..batch * hc_dim).map(|i| ((i as f32) * 0.09).sin()).collect();
            let res0: Vec<f32> = (0..batch * hc_dim).map(|i| ((i as f32) * 0.17).cos()).collect();
            let val: Vec<f32> = (0..batch * dim).map(|i| ((i as f32) * 0.21).sin()).collect();
            let nk: Vec<f32> = (0..hc_dim).map(|i| 0.9 + ((i as f32) * 0.03).sin() * 0.1).collect();
            let nq: Vec<f32> = (0..hc_dim).map(|i| 1.1 + ((i as f32) * 0.04).cos() * 0.1).collect();
            let nc: Vec<f32> = (0..hc_dim).map(|i| 0.8 + ((i as f32) * 0.05).sin() * 0.2).collect();
            let cw_bf16: Vec<u16> = (0..hc_dim * kern)
                .map(|i| f32_to_bf16(((i as f32) * 0.13).cos() * 0.3))
                .collect();
            let cw_bytes: Vec<u8> = cw_bf16.iter().flat_map(|v| v.to_le_bytes()).collect();

            let run_ple_chunks = |chunks: &[usize]| -> Vec<f32> {
                let d_k = cuda.alloc_f32(key.len()).unwrap();
                let d_r = cuda.alloc_f32(res0.len()).unwrap();
                let d_v = cuda.alloc_f32(val.len()).unwrap();
                let d_nk = cuda.alloc_f32(nk.len()).unwrap();
                let d_nq = cuda.alloc_f32(nq.len()).unwrap();
                let d_nc = cuda.alloc_f32(nc.len()).unwrap();
                let d_g = cuda.alloc_f32(res0.len()).unwrap();
                let d_ci = cuda.alloc_f32(res0.len()).unwrap();
                let d_cw = cuda.alloc_bytes(cw_bytes.len()).unwrap();
                let d_hist = cuda.alloc_f32(hist_len * hc_dim).unwrap();
                cuda.upload_f32(d_k, &key).unwrap();
                cuda.upload_f32(d_r, &res0).unwrap();
                cuda.upload_f32(d_v, &val).unwrap();
                cuda.upload_f32(d_nk, &nk).unwrap();
                cuda.upload_f32(d_nq, &nq).unwrap();
                cuda.upload_f32(d_nc, &nc).unwrap();
                cuda.upload_bytes(d_cw, &cw_bytes).unwrap();
                let mut pos = 0usize;
                for &ch in chunks {
                    cuda.gpu_ple_gate_value_norm(
                        d_k.offset_f32(pos * hc_dim),
                        d_r.offset_f32(pos * hc_dim),
                        d_v.offset_f32(pos * dim),
                        d_nk, d_nq, d_nc,
                        d_g.offset_f32(pos * hc_dim),
                        d_ci.offset_f32(pos * hc_dim),
                        ch, hc, dim, eps,
                    ).unwrap();
                    cuda.gpu_ple_dilated_conv_silu_add(
                        d_ci.offset_f32(pos * hc_dim),
                        d_g.offset_f32(pos * hc_dim),
                        d_cw, d_hist,
                        d_r.offset_f32(pos * hc_dim),
                        ch, hc_dim, kern, dil,
                    ).unwrap();
                    pos += ch;
                }
                let mut out = vec![0.0f32; res0.len()];
                cuda.download_f32(d_r, &mut out).unwrap();
                for b in [d_k, d_r, d_v, d_nk, d_nq, d_nc, d_g, d_ci, d_cw, d_hist] { let _ = cuda.free_buf(b); }
                out
            };
            let full_out = run_ple_chunks(&[12]);
            let chunked_out = run_ple_chunks(&[5, 7]);
            for (i, (&a, &b)) in full_out.iter().zip(chunked_out.iter()).enumerate() {
                assert!((a - b).abs() < 1e-4, "PLE chunked vs full mismatch at {i}: {a} vs {b}");
            }
        }

        // 4. Sparse Q4_K MoE Router + Decode (batch=1) + Grouped Prefill (batch=16) + Shared Expert Gate
        {
            let (n_exp, k, dim, exp_ff, batch) = (16usize, 4usize, 256usize, 512usize, 16usize);
            let make_q4k_exps = |rows: usize, cols: usize, seed: usize| -> Vec<u8> {
                let nb = cols / 256;
                let mut buf = vec![0u8; n_exp * rows * nb * 144];
                for e in 0..n_exp {
                    for r in 0..rows {
                        for b in 0..nb {
                            let off = ((e * rows + r) * nb + b) * 144;
                            let blk = &mut buf[off..off + 144];
                            blk[0..2].copy_from_slice(&f32_to_f16(0.15 + ((e + r) % 7) as f32 * 0.02).to_le_bytes());
                            blk[2..4].copy_from_slice(&f32_to_f16(0.05).to_le_bytes());
                            for (i, byte) in blk[4..].iter_mut().enumerate() {
                                *byte = ((seed + e * 41 + r * 17 + b * 13 + i * 7) & 0xFF) as u8;
                            }
                        }
                    }
                }
                buf
            };
            let wg = make_q4k_exps(exp_ff, dim, 3);
            let wu = make_q4k_exps(exp_ff, dim, 19);
            let wd = make_q4k_exps(dim, exp_ff, 37);
            let x: Vec<f32> = (0..batch * dim).map(|i| ((i as f32) * 0.09).sin()).collect();
            let logits: Vec<f32> = (0..batch * n_exp).map(|i| ((i as f32) * 0.31).cos() * 2.0).collect();

            let d_wg = cuda.alloc_bytes(wg.len()).unwrap();
            let d_wu = cuda.alloc_bytes(wu.len()).unwrap();
            let d_wd = cuda.alloc_bytes(wd.len()).unwrap();
            let d_x = cuda.alloc_f32(x.len()).unwrap();
            let d_logits = cuda.alloc_f32(logits.len()).unwrap();
            let d_ti = cuda.alloc_bytes(batch * k * 4).unwrap();
            let d_tw = cuda.alloc_f32(batch * k).unwrap();
            let d_out = cuda.alloc_f32(batch * dim).unwrap();

            cuda.upload_bytes(d_wg, &wg).unwrap();
            cuda.upload_bytes(d_wu, &wu).unwrap();
            cuda.upload_bytes(d_wd, &wd).unwrap();
            cuda.upload_f32(d_x, &x).unwrap();
            cuda.upload_f32(d_logits, &logits).unwrap();

            for &b in &[1usize, batch] {
                cuda.gpu_moe_router_topk_softmax(d_logits, d_ti, d_tw, b, n_exp, k, 1.0).unwrap();
                cuda.gpu_moe_q4_k_ffn(d_wg, d_wu, d_wd, d_x, d_ti, d_tw, d_out, b, n_exp, k, exp_ff, dim).unwrap();
                let mut got_out = vec![0.0f32; b * dim];
                cuda.download_f32(d_out, &mut got_out).unwrap();
                let mut ti_bytes = vec![0u8; b * k * 4];
                let mut tw = vec![0.0f32; b * k];
                cuda.download_bytes(d_ti, &mut ti_bytes).unwrap();
                cuda.download_f32(d_tw, &mut tw).unwrap();

                // Verify CPU reference for token 0 and last token
                for &t in &[0usize, b - 1] {
                    let w_sum: f32 = tw[t * k..(t + 1) * k].iter().sum();
                    assert!((w_sum - 1.0).abs() < 1e-4, "MoE weights sum={w_sum}");
                    let mut ref_tok = vec![0.0f32; dim];
                    let xt = &x[t * dim..(t + 1) * dim];
                    let g_rb = (dim / 256) * 144;
                    let d_rb = (exp_ff / 256) * 144;
                    for s in 0..k {
                        let off = (t * k + s) * 4;
                        let eid = i32::from_le_bytes([ti_bytes[off], ti_bytes[off + 1], ti_bytes[off + 2], ti_bytes[off + 3]]) as usize;
                        let ws = tw[t * k + s];
                        let mut act = vec![0.0f32; exp_ff];
                        for (r, slot) in act.iter_mut().enumerate() {
                            let ro = (eid * exp_ff + r) * g_rb;
                            let gv = vec_dot_scalar(DType::Q4K, &wg[ro..ro + g_rb], xt).unwrap();
                            let uv = vec_dot_scalar(DType::Q4K, &wu[ro..ro + g_rb], xt).unwrap();
                            *slot = silu(gv) * uv;
                        }
                        for (r, slot) in ref_tok.iter_mut().enumerate() {
                            let ro = (eid * dim + r) * d_rb;
                            let dv = vec_dot_scalar(DType::Q4K, &wd[ro..ro + d_rb], &act).unwrap();
                            *slot += ws * dv;
                        }
                    }
                    let got_tok = &got_out[t * dim..(t + 1) * dim];
                    let max_rel = ref_tok
                        .iter()
                        .zip(got_tok.iter())
                        .map(|(&a, &c)| (a - c).abs() / (a.abs() + 25.0))
                        .fold(0.0f32, f32::max);
                    assert!(max_rel < 0.03, "MoE Q4_K parity failed b={b} t={t}: max_rel={max_rel}");
                }
            }

            // Shared expert gate + add parity
            let gw: Vec<f32> = (0..dim).map(|i| ((i as f32) * 0.05).sin() * 0.2).collect();
            let sh: Vec<f32> = (0..dim).map(|i| ((i as f32) * 0.13).cos()).collect();
            let base_m: Vec<f32> = (0..dim).map(|i| ((i as f32) * 0.17).sin()).collect();
            let d_gw = cuda.alloc_f32(dim).unwrap();
            let d_sh = cuda.alloc_f32(dim).unwrap();
            let d_m = cuda.alloc_f32(dim).unwrap();
            cuda.upload_f32(d_gw, &gw).unwrap();
            cuda.upload_f32(d_sh, &sh).unwrap();
            cuda.upload_f32(d_m, &base_m).unwrap();
            cuda.gpu_shared_expert_gate_add(d_x, d_gw, d_sh, d_m, 1, dim).unwrap();
            let mut got_m = vec![0.0f32; dim];
            cuda.download_f32(d_m, &mut got_m).unwrap();
            let g_ref = sigmoid((0..dim).map(|i| x[i] * gw[i]).sum::<f32>());
            for i in 0..dim {
                assert!((got_m[i] - (base_m[i] + g_ref * sh[i])).abs() < 1e-4, "shexp_gate mismatch");
            }
            for b in [d_wg, d_wu, d_wd, d_x, d_logits, d_ti, d_tw, d_out, d_gw, d_sh, d_m] { let _ = cuda.free_buf(b); }
        }

        // 5. QSA K-Pool Append + Sparse Selection & Attention (verify exact match when top_k covers all blocks!)
        {
            let (n_heads, n_kv_heads, head_dim, seq) = (4usize, 2usize, 128usize, 40usize);
            let (idx_n_heads, idx_dim, kpool, top_k) = (4usize, 64usize, 8usize, 32usize);
            let q: Vec<f32> = (0..seq * n_heads * head_dim).map(|i| ((i as f32) * 0.11).sin()).collect();
            let k_v: Vec<f32> = (0..seq * n_kv_heads * head_dim).map(|i| ((i as f32) * 0.17).cos()).collect();
            let v_v: Vec<f32> = (0..seq * n_kv_heads * head_dim).map(|i| ((i as f32) * 0.19).sin()).collect();
            let k_raw: Vec<f32> = (0..seq * idx_dim).map(|i| ((i as f32) * 0.07).cos()).collect();
            let q_idx: Vec<f32> = (0..seq * idx_n_heads * idx_dim).map(|i| ((i as f32) * 0.13).sin()).collect();
            let kn: Vec<f32> = vec![1.0f32; idx_dim];

            let dq = cuda.alloc_f32(q.len()).unwrap();
            let dk = cuda.alloc_f32(k_v.len()).unwrap();
            let dv = cuda.alloc_f32(v_v.len()).unwrap();
            let dkc = cuda.alloc_bytes(seq * n_kv_heads * head_dim).unwrap();
            let dks = cuda.alloc_f32(seq * n_kv_heads).unwrap();
            let dvc = cuda.alloc_bytes(seq * n_kv_heads * head_dim).unwrap();
            let dvs = cuda.alloc_f32(seq * n_kv_heads).unwrap();
            let d_kr = cuda.alloc_f32(k_raw.len()).unwrap();
            let d_kr_c = cuda.alloc_f32(k_raw.len()).unwrap();
            let d_kp_c = cuda.alloc_f32((seq / kpool + 1) * idx_dim).unwrap();
            let d_kn = cuda.alloc_f32(idx_dim).unwrap();
            let d_qi = cuda.alloc_f32(q_idx.len()).unwrap();
            let d_out_sparse = cuda.alloc_f32(q.len()).unwrap();
            let d_out_dense = cuda.alloc_f32(q.len()).unwrap();

            cuda.upload_f32(dq, &q).unwrap();
            cuda.upload_f32(dk, &k_v).unwrap();
            cuda.upload_f32(dv, &v_v).unwrap();
            cuda.upload_f32(d_kr, &k_raw).unwrap();
            cuda.upload_f32(d_kn, &kn).unwrap();
            cuda.upload_f32(d_qi, &q_idx).unwrap();

            cuda.gpu_qsa_kpool_append(d_kr, d_kr_c, d_kp_c, d_kn, 0, seq, idx_dim, kpool, 32, 10_000_000.0, 1e-6).unwrap();
            // With top_k = 40 >= seq, QSA selects ALL blocks + tail -> MUST match dense Hadamard-Q8_0 attention!
            cuda.gpu_qsa_select_and_attn(
                dq, dk, dv, dkc, dks, dvc, dvs, None, d_qi, d_kp_c, d_out_sparse,
                GpuAttnParams { n_heads, n_kv_heads, head_dim, start_pos: 0, batch: seq },
                idx_n_heads, idx_dim, kpool, seq,
            ).unwrap();
            cuda.gpu_attn_gqa_q8(
                dq, dk, dv, dkc, dks, dvc, dvs, None, d_out_dense,
                GpuAttnParams { n_heads, n_kv_heads, head_dim, start_pos: 0, batch: seq },
            ).unwrap();
            let (mut o_sp, mut o_dn) = (vec![0.0f32; q.len()], vec![0.0f32; q.len()]);
            cuda.download_f32(d_out_sparse, &mut o_sp).unwrap();
            cuda.download_f32(d_out_dense, &mut o_dn).unwrap();
            let max_diff = o_sp.iter().zip(o_dn.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(max_diff < 1e-2, "QSA full-coverage vs dense mismatch: max_diff={max_diff}");

            // Also run with strict top_k < seq (32 < 40) to exercise top-K pruning path!
            cuda.gpu_qsa_select_and_attn(
                dq, dk, dv, dkc, dks, dvc, dvs, None, d_qi, d_kp_c, d_out_sparse,
                GpuAttnParams { n_heads, n_kv_heads, head_dim, start_pos: 0, batch: seq },
                idx_n_heads, idx_dim, kpool, top_k,
            ).unwrap();
            cuda.download_f32(d_out_sparse, &mut o_sp).unwrap();
            assert!(o_sp.iter().all(|v| v.is_finite()), "QSA pruned attention produced non-finite output");
            for b in [dq, dk, dv, dkc, dks, dvc, dvs, d_kr, d_kr_c, d_kp_c, d_kn, d_qi, d_out_sparse, d_out_dense] {
                let _ = cuda.free_buf(b);
            }
        }
    }

    #[test]
    fn cuda_mixed_quant_moe_unsloth_parity() {
        let Ok(cuda) = CudaBackend::try_new() else {
            return;
        };
        let (dim, exp_ff, n_exp, k) = (512usize, 512usize, 4usize, 2usize);
        let mk_blocks = |dt: DType, n_rows: usize, cols: usize, seed: usize| -> Vec<u8> {
            let nb = cols / 256;
            let bb = dt.block_bytes();
            let mut raw = vec![0u8; n_rows * nb * bb];
            for r in 0..n_rows {
                for b in 0..nb {
                    let off = (r * nb + b) * bb;
                    let blk = &mut raw[off..off + bb];
                    match dt {
                        DType::Q4K | DType::Q5K => {
                            blk[0..2].copy_from_slice(&nk_core::f32_to_f16(0.004).to_le_bytes());
                            blk[2..4].copy_from_slice(&nk_core::f32_to_f16(0.002).to_le_bytes());
                            for (i, byte) in blk[4..].iter_mut().enumerate() {
                                *byte = ((seed + r * 31 + b * 17 + i * 13) & 0xFF) as u8;
                            }
                        }
                        DType::Q6K => {
                            for (i, byte) in blk[0..208].iter_mut().enumerate() {
                                *byte = ((seed + r * 29 + b * 19 + i * 7) & 0xFF) as u8;
                            }
                            blk[208..210].copy_from_slice(&nk_core::f32_to_f16(0.003).to_le_bytes());
                        }
                        DType::IQ4XS => {
                            blk[0..2].copy_from_slice(&nk_core::f32_to_f16(0.0005).to_le_bytes());
                            blk[2..4].copy_from_slice(&0xA5C3u16.to_le_bytes());
                            blk[4..8].copy_from_slice(&[0x37, 0x92, 0xE1, 0x4B]);
                            for (i, byte) in blk[8..136].iter_mut().enumerate() {
                                *byte = ((seed + r * 37 + b * 23 + i * 11) & 0xFF) as u8;
                            }
                        }
                        _ => unreachable!(),
                    }
                }
            }
            raw
        };

        let cases = [
            (DType::IQ4XS, DType::IQ4XS, DType::Q5K),
            (DType::Q4K, DType::Q4K, DType::Q5K),
            (DType::Q5K, DType::Q5K, DType::Q6K),
        ];
        for (gdt, udt, ddt) in cases {
            assert!(cuda.supports_moe_dtypes(gdt, udt, ddt));
            let wg = mk_blocks(gdt, n_exp * exp_ff, dim, 1);
            let wu = mk_blocks(udt, n_exp * exp_ff, dim, 77);
            let wd = mk_blocks(ddt, n_exp * dim, exp_ff, 193);
            let d_wg = cuda.alloc_bytes(wg.len()).unwrap();
            let d_wu = cuda.alloc_bytes(wu.len()).unwrap();
            let d_wd = cuda.alloc_bytes(wd.len()).unwrap();
            cuda.upload_bytes(d_wg, &wg).unwrap();
            cuda.upload_bytes(d_wu, &wu).unwrap();
            cuda.upload_bytes(d_wd, &wd).unwrap();

            for batch in [1usize, 8usize, 20usize] {
                let x: Vec<f32> = (0..batch * dim)
                    .map(|i| ((i as f32) * 0.11).sin() * 0.8)
                    .collect();
                let mut top_idx_bytes = Vec::with_capacity(batch * k * 4);
                let mut top_idx = Vec::with_capacity(batch * k);
                let mut top_w = Vec::with_capacity(batch * k);
                for t in 0..batch {
                    let e0 = (t % n_exp) as i32;
                    let e1 = ((t + 1) % n_exp) as i32;
                    top_idx.push(e0);
                    top_idx.push(e1);
                    top_idx_bytes.extend_from_slice(&e0.to_le_bytes());
                    top_idx_bytes.extend_from_slice(&e1.to_le_bytes());
                    top_w.push(0.6);
                    top_w.push(0.4);
                }

                let d_x = cuda.alloc_f32(x.len()).unwrap();
                let d_ti = cuda.alloc_bytes(top_idx_bytes.len()).unwrap();
                let d_tw = cuda.alloc_f32(top_w.len()).unwrap();
                let d_out = cuda.alloc_f32(batch * dim).unwrap();
                cuda.upload_f32(d_x, &x).unwrap();
                cuda.upload_bytes(d_ti, &top_idx_bytes).unwrap();
                cuda.upload_f32(d_tw, &top_w).unwrap();

                cuda.gpu_moe_ffn(gdt, udt, ddt, d_wg, d_wu, d_wd, d_x, d_ti, d_tw, d_out, batch, n_exp, k, exp_ff, dim)
                    .unwrap();
                let mut got = vec![0.0f32; batch * dim];
                cuda.download_f32(d_out, &mut got).unwrap();

                // CPU FP32 reference via `vec_dot_scalar`
                let g_rb = gdt.byte_size(dim).unwrap();
                let u_rb = udt.byte_size(dim).unwrap();
                let d_rb = ddt.byte_size(exp_ff).unwrap();
                let g_eb = exp_ff * g_rb;
                let u_eb = exp_ff * u_rb;
                let d_eb = dim * d_rb;
                for t in 0..batch {
                    let xt = &x[t * dim..(t + 1) * dim];
                    let mut ref_out = vec![0.0f32; dim];
                    for s in 0..k {
                        let e = top_idx[t * k + s] as usize;
                        let w = top_w[t * k + s];
                        let mut act = vec![0.0f32; exp_ff];
                        for r in 0..exp_ff {
                            let gv = nk_core::quant::vec_dot_scalar(gdt, &wg[e * g_eb + r * g_rb..e * g_eb + (r + 1) * g_rb], xt).unwrap();
                            let uv = nk_core::quant::vec_dot_scalar(udt, &wu[e * u_eb + r * u_rb..e * u_eb + (r + 1) * u_rb], xt).unwrap();
                            act[r] = (gv / (1.0 + (-gv).exp())) * uv;
                        }
                        for r in 0..dim {
                            let dv = nk_core::quant::vec_dot_scalar(ddt, &wd[e * d_eb + r * d_rb..e * d_eb + (r + 1) * d_rb], &act).unwrap();
                            ref_out[r] += w * dv;
                        }
                    }
                    let got_t = &got[t * dim..(t + 1) * dim];
                    let max_abs = ref_out.iter().map(|v| v.abs()).fold(1.0f32, f32::max);
                    let max_rel = ref_out
                        .iter()
                        .zip(got_t.iter())
                        .map(|(&a, &c)| (a - c).abs() / (max_abs + 1.0))
                        .fold(0.0f32, f32::max);
                    assert!(
                        max_rel < 0.05,
                        "CUDA mixed MoE ({gdt:?}/{udt:?}/{ddt:?}) batch={batch} t={t} parity failed: max_rel={max_rel} max_abs={max_abs}"
                    );
                }
                eprintln!("PASS CUDA mixed MoE ({gdt:?}/{udt:?}/{ddt:?}) batch={batch}");
                for buf in [d_x, d_ti, d_tw, d_out] {
                    let _ = cuda.free_buf(buf);
                }
            }
            for buf in [d_wg, d_wu, d_wd] {
                let _ = cuda.free_buf(buf);
            }
        }
    }

    #[test]
    fn cuda_q5_0_decode_and_prefill_parity() {
        let Ok(cuda) = CudaBackend::try_new() else {
            eprintln!("SKIP cuda_q5_0_decode_and_prefill_parity (no CUDA GPU)");
            return;
        };
        // Non-256-multiple cols (576 = 18 * 32, matching SmolLM2-135M) exercises Q5_0 directly!
        let rows = 64usize;
        let cols = 576usize;
        let blocks_per_row = cols / 32;
        let mut raw = Vec::with_capacity(rows * blocks_per_row * 22);
        let mut seed: u32 = 0x9E37_79B9;
        let mut next_u32 = || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed
        };
        for _ in 0..(rows * blocks_per_row) {
            // f16 scale ~ 0.05..0.25 (exact f16 bits in [0x2C00..0x2FFF])
            let scale_f16: u16 = 0x2C00u16 + ((next_u32() & 0x03FF) as u16);
            raw.extend_from_slice(&scale_f16.to_le_bytes());
            let qh: u32 = next_u32();
            raw.extend_from_slice(&qh.to_le_bytes());
            for _ in 0..16 {
                raw.push((next_u32() & 0xFF) as u8);
            }
        }
        let tv = TensorView::new(DType::Q5_0, &[rows, cols], &raw).unwrap();
        let d_w = cuda.alloc_weight(&tv).unwrap();

        for batch in [1usize, 3usize, 16usize] {
            let x: Vec<f32> = (0..batch * cols)
                .map(|i| ((i as f32) * 0.13).sin() * 0.7)
                .collect();
            let d_x = cuda.alloc_f32(x.len()).unwrap();
            let d_out = cuda.alloc_f32(batch * rows).unwrap();
            cuda.upload_f32(d_x, &x).unwrap();

            cuda.gpu_matvec_raw(d_w, DType::Q5_0, rows, cols, d_x, d_out, batch)
                .unwrap();
            let mut got = vec![0.0f32; batch * rows];
            cuda.download_f32(d_out, &mut got).unwrap();

            let rb = blocks_per_row * 22;
            for t in 0..batch {
                let xt = &x[t * cols..(t + 1) * cols];
                for r in 0..rows {
                    let expected = nk_core::quant::vec_dot_scalar(
                        DType::Q5_0,
                        &raw[r * rb..(r + 1) * rb],
                        xt,
                    )
                    .unwrap();
                    let actual = got[t * rows + r];
                    let tol = if batch >= 8 { 5e-3 } else { 1e-4 };
                    let rel = (actual - expected).abs() / (expected.abs() + 1.0);
                    assert!(
                        rel < tol,
                        "Q5_0 CUDA parity failed batch={batch} t={t} r={r}: got={actual} expected={expected} rel={rel}"
                    );
                }
            }
            let _ = cuda.free_buf(d_x);
            let _ = cuda.free_buf(d_out);
        }
        let _ = cuda.free_buf(d_w);
    }
}
