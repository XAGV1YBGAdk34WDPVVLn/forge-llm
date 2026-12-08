//! NVIDIA CUDA/PTX backend ("ForgeStream") targeting Blackwell sm_120+ (and sm_80+)
//! using runtime-loaded `libcuda.so.1` (CUDA Driver API), embedded forward-compatible PTX,
//! Hadamard-Rotated `Q8_0` KV Cache + Tiled FlashAttention, Auto VRAM Budgeting, and
//! Dual-Stream Async Ping-Pong Layer Streaming (`compute_stream` + `copy_stream`).

use std::collections::HashMap;
use std::ffi::{CStr, CString, c_char, c_int, c_uint, c_void};
use std::path::Path;
use std::ptr;
use std::sync::Mutex;

use forge_backend::{
    BackendInfo, ComputeBackend, DeviceBuf, GpuAttnParams, GpuBackend, GpuDeltaNetParams,
    GpuGraph, PinnedBuf, RopeParams,
};
use forge_core::quant::{dequantize_row, vec_dot_scalar};
use forge_core::{DType, ForgeError, Result, TensorView};

pub const CRATE_NAME: &str = "forge-backend-cuda";

const PTX_SOURCE: &str = include_str!("../kernels/forge_kernels.ptx");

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
    pub type CuDeviceGetName = unsafe extern "C" fn(*mut c_char, c_int, c_int) -> c_int;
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
        pub cu_launch_kernel: CuLaunchKernel,
        pub graph: Option<CudaGraphApi>,
    }

    unsafe fn load_sym<T>(lib: *mut c_void, name: &str) -> Result<T> {
        let cname = CString::new(name).map_err(|e| ForgeError::Backend(e.to_string()))?;
        // SAFETY: `lib` is a valid dlopen handle and `cname` is NUL-terminated.
        let sym = unsafe { dlsym(lib, cname.as_ptr()) };
        if sym.is_null() {
            return Err(ForgeError::Backend(format!("missing CUDA symbol {name}")));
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
                let cpath = CString::new(cand).map_err(|e| ForgeError::Backend(e.to_string()))?;
                // SAFETY: `cpath` is a valid NUL-terminated library path.
                lib = unsafe { dlopen(cpath.as_ptr(), RTLD_LAZY) };
                if !lib.is_null() {
                    break;
                }
            }
            if lib.is_null() {
                return Err(ForgeError::Backend("libcuda.so.1 not found".into()));
            }
            // SAFETY: `lib` is a valid handle to `libcuda.so.1` exposing the CUDA Driver API.
            unsafe {
                Ok(Self {
                    lib,
                    cu_init: load_sym(lib, "cuInit")?,
                    cu_device_get: load_sym(lib, "cuDeviceGet")?,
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
    matvec_q8_0: *mut c_void,
    matvec_q4_0: *mut c_void,
    matvec_q3_k: *mut c_void,
    matvec_q4_k: *mut c_void,
    matvec_q5_k: *mut c_void,
    matvec_q6_k: *mut c_void,
    quantize_x_q8_1: *mut c_void,
    matvec_q8_0_dp4a: *mut c_void,
    matvec_q3_k_dp4a: *mut c_void,
    matvec_q4_k_dp4a: *mut c_void,
    matvec_q6_k_dp4a: *mut c_void,
    rmsnorm_f32: *mut c_void,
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
    attn_gqa_q8_splitk: *mut c_void,
    attn_gqa_q8_reduce: *mut c_void,
    kv_score_attn_q8: *mut c_void,
    kv_compact_gather_q8: *mut c_void,
    deltanet_conv1d_silu: *mut c_void,
    deltanet_l2norm_qk: *mut c_void,
    deltanet_recurrence: *mut c_void,
    deltanet_recurrence_reg128: *mut c_void,
    dequant_f32_to_f16: *mut c_void,
    dequant_bf16_to_f16: *mut c_void,
    dequant_q4_0_to_f16: *mut c_void,
    dequant_q8_0_to_f16: *mut c_void,
    dequant_q3_k_to_f16: *mut c_void,
    dequant_q4_k_to_f16: *mut c_void,
    dequant_q5_k_to_f16: *mut c_void,
    dequant_q6_k_to_f16: *mut c_void,
    gemm_f16_wmma_nt: *mut c_void,
    gemm_f16_wmma_nt_64x128: *mut c_void,
    gemm_f16_wmma_nt_128x128_db: *mut c_void,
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
    /// Reusable BlockQ8_1 activation scratch for hardware `__dp4a` Q4_K / Q6_K decode.
    d_x_q8: u64,
    d_x_q8_cap: usize,
    /// Reusable Split-K FlashDecoding scratch (partial_m, partial_l, partial_o).
    d_splitk: u64,
    d_splitk_cap: usize,
    /// 8-byte device position buffer `[kv_pos: i32, rope_pos: i32]` for zero-recapture CUDA Graph decode.
    d_pos: u64,
    capturing_dev_pos: bool,
    /// Activation quantization/conversion cache so shared projections (`wq/wk/wv`, `w_gate/w_up`)
    /// convert `d_xb` to `BlockQ8_1` (decode) or `FP16` (prefill) ONCE instead of 2-3x per layer!
    last_q8_src: std::cell::Cell<Option<(u64, usize)>>,
    last_f16_src: std::cell::Cell<Option<(u64, usize, usize)>>,
    use_tc_gemm: bool,
    use_dp4a: bool,
    use_cuda_graphs: bool,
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
            Err(ForgeError::Backend(format!("CUDA {op} failed with code {code}")))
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
            // SAFETY: `*ptr` was allocated by `cuMemAlloc_v2` in this context.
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
            DType::Q8_0 => Some(self.k.matvec_q8_0),
            DType::Q4_0 => Some(self.k.matvec_q4_0),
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
            "q8_1" | "matvec_dp4a" | "x_to_f16" | "dq_f32" | "dq_bf16" | "dq_quant" | "gemm_wmma"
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
        )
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
        let q8_bytes = n_q8_blocks * 40; // sizeof(BlockQ8_1) = 40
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

        let func = match dtype {
            DType::Q8_0 => self.k.matvec_q8_0_dp4a,
            DType::Q3K => self.k.matvec_q3_k_dp4a,
            DType::Q4K => self.k.matvec_q4_k_dp4a,
            DType::Q6K => self.k.matvec_q6_k_dp4a,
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
        self.launch(func, ((rows as u32).div_ceil(4), 1, 1), (32, 4, 1), &mut params, "matvec_dp4a")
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
            return Err(ForgeError::Backend(format!("unsupported TC GEMM dtype/cols {dtype:?}/{cols}")));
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
            // SAFETY: `d_out` holds `batch * rows` floats; `compute_stream` (flags=0) is stream-0 ordered.
            Self::check(
                unsafe { (self.api.cu_memset_d32)(d_out, 0, batch * rows) },
                "cuMemsetD32(splitk_gemm)",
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
                DType::Q4_0 | DType::Q8_0 | DType::Q3K | DType::Q4K | DType::Q5K | DType::Q6K => {
                    let (func, qk) = match dtype {
                        DType::Q4_0 => (self.k.dequant_q4_0_to_f16, 32usize),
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
                    return Err(ForgeError::Backend(format!("unsupported TC GEMM dtype {other:?}")));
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
            for dptr in [self.d_x, self.d_out1, self.d_out2, self.d_x_f16, self.d_w_f16, self.d_x_q8, self.d_splitk, self.d_pos] {
                if dptr != 0 {
                    // SAFETY: Buffer allocated via `cuMemAlloc_v2`.
                    let _ = unsafe { (self.api.cu_mem_free)(dptr) };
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

        let mut ctx: *mut c_void = ptr::null_mut();
        // SAFETY: Creates a CUDA context on device `dev`.
        CudaState::check(unsafe { (api.cu_ctx_create)(&mut ctx, 0, dev) }, "cuCtxCreate")?;
        BOUND_CUDA_CTX.with(|c| c.set(ctx as usize));

        let ptx_c = CString::new(PTX_SOURCE).map_err(|e| ForgeError::Backend(e.to_string()))?;
        let mut module: *mut c_void = ptr::null_mut();
        // SAFETY: `ptx_c` is valid NUL-terminated PTX source; context is active on this thread.
        if let Err(e) = CudaState::check(
            unsafe { (api.cu_module_load_data)(&mut module, ptx_c.as_ptr() as *const c_void) },
            "cuModuleLoadData",
        ) {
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
            let cs = CString::new(sym).map_err(|e| ForgeError::Backend(e.to_string()))?;
            let mut f: *mut c_void = ptr::null_mut();
            // SAFETY: `module` is a loaded CUDA module and `cs` is NUL-terminated.
            CudaState::check(unsafe { (api.cu_module_get_function)(&mut f, module, cs.as_ptr()) }, sym)?;
            Ok(f)
        };

        let k = CudaKernels {
            matvec_f32: get_fn("matvec_f32")?,
            matvec_f16: get_fn("matvec_f16")?,
            matvec_q8_0: get_fn("matvec_q8_0")?,
            matvec_q4_0: get_fn("matvec_q4_0")?,
            matvec_q3_k: get_fn("matvec_q3_k")?,
            matvec_q4_k: get_fn("matvec_q4_k")?,
            matvec_q5_k: get_fn("matvec_q5_k")?,
            matvec_q6_k: get_fn("matvec_q6_k")?,
            quantize_x_q8_1: get_fn("quantize_x_q8_1")?,
            matvec_q8_0_dp4a: get_fn("matvec_q8_0_dp4a")?,
            matvec_q3_k_dp4a: get_fn("matvec_q3_k_dp4a")?,
            matvec_q4_k_dp4a: get_fn("matvec_q4_k_dp4a")?,
            matvec_q6_k_dp4a: get_fn("matvec_q6_k_dp4a")?,
            rmsnorm_f32: get_fn("rmsnorm_f32")?,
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
            attn_gqa_q8_splitk: get_fn("attn_gqa_q8_splitk")?,
            attn_gqa_q8_reduce: get_fn("attn_gqa_q8_reduce")?,
            kv_score_attn_q8: get_fn("kv_score_attn_q8")?,
            kv_compact_gather_q8: get_fn("kv_compact_gather_q8")?,
            deltanet_conv1d_silu: get_fn("deltanet_conv1d_silu")?,
            deltanet_l2norm_qk: get_fn("deltanet_l2norm_qk")?,
            deltanet_recurrence: get_fn("deltanet_recurrence")?,
            deltanet_recurrence_reg128: get_fn("deltanet_recurrence_reg128")?,
            dequant_f32_to_f16: get_fn("dequant_f32_to_f16")?,
            dequant_bf16_to_f16: get_fn("dequant_bf16_to_f16")?,
            dequant_q4_0_to_f16: get_fn("dequant_q4_0_to_f16")?,
            dequant_q8_0_to_f16: get_fn("dequant_q8_0_to_f16")?,
            dequant_q3_k_to_f16: get_fn("dequant_q3_k_to_f16")?,
            dequant_q4_k_to_f16: get_fn("dequant_q4_k_to_f16")?,
            dequant_q5_k_to_f16: get_fn("dequant_q5_k_to_f16")?,
            dequant_q6_k_to_f16: get_fn("dequant_q6_k_to_f16")?,
            gemm_f16_wmma_nt: get_fn("gemm_f16_wmma_nt")?,
            gemm_f16_wmma_nt_64x128: get_fn("gemm_f16_wmma_nt_64x128")?,
            gemm_f16_wmma_nt_128x128_db: get_fn("gemm_f16_wmma_nt_128x128_db")?,
        };

        let use_tc_gemm = std::env::var("FORGE_DISABLE_TC_GEMM")
            .map(|v| v != "1" && !v.eq_ignore_ascii_case("true"))
            .unwrap_or(true);
        let use_dp4a = std::env::var("FORGE_DISABLE_DP4A")
            .map(|v| v != "1" && !v.eq_ignore_ascii_case("true"))
            .unwrap_or(true);
        let use_cuda_graphs = api.graph.is_some()
            && std::env::var("FORGE_DISABLE_CUDA_GRAPH")
                .map(|v| v != "1" && !v.eq_ignore_ascii_case("true"))
                .unwrap_or(true);

        let mut d_pos = 0u64;
        // SAFETY: Context is bound; allocates 8 bytes `[kv_pos: i32, rope_pos: i32]` for CUDA Graphs.
        CudaState::check(unsafe { (api.cu_mem_alloc)(&mut d_pos, 8) }, "cuMemAlloc(d_pos)")?;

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
            d_splitk: 0,
            d_splitk_cap: 0,
            d_pos,
            capturing_dev_pos: false,
            last_q8_src: std::cell::Cell::new(None),
            last_f16_src: std::cell::Cell::new(None),
            use_tc_gemm,
            use_dp4a,
            use_cuda_graphs,
        };

        Ok(Self {
            device_label: format!("{gpu_name} ({vram_gib:.1} GiB VRAM)"),
            state: Mutex::new(state),
        })
    }

    #[cfg(not(target_os = "linux"))]
    pub fn try_new() -> Result<Self> {
        Err(ForgeError::Backend("CUDA driver loader requires Linux".into()))
    }
}

#[cfg(target_os = "linux")]
impl GpuBackend for CudaBackend {
    fn vram_info(&self) -> Result<(usize, usize)> {
        let st = self.state.lock().map_err(|_| ForgeError::Backend("CUDA mutex poisoned".into()))?;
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
        let st = self.state.lock().map_err(|_| ForgeError::Backend("CUDA mutex poisoned".into()))?;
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
        let st = self.state.lock().map_err(|_| ForgeError::Backend("CUDA mutex poisoned".into()))?;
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
        let st = self.state.lock().map_err(|_| ForgeError::Backend("CUDA mutex poisoned".into()))?;
        st.bind_ctx()?;
        // SAFETY: `buf.0` was allocated in this context.
        CudaState::check(unsafe { (st.api.cu_mem_free)(buf.0) }, "cuMemFree")
    }

    fn zero_f32(&self, buf: DeviceBuf, len: usize) -> Result<()> {
        if buf.0 == 0 || len == 0 {
            return Ok(());
        }
        let st = self.state.lock().map_err(|_| ForgeError::Backend("CUDA mutex poisoned".into()))?;
        st.bind_ctx()?;
        // SAFETY: Caller guarantees `buf` holds at least `len` floats.
        CudaState::check(unsafe { (st.api.cu_memset_d32)(buf.0, 0, len) }, "cuMemsetD32")
    }

    fn zero_bytes(&self, buf: DeviceBuf, bytes: usize) -> Result<()> {
        if buf.0 == 0 || bytes == 0 {
            return Ok(());
        }
        let st = self.state.lock().map_err(|_| ForgeError::Backend("CUDA mutex poisoned".into()))?;
        st.bind_ctx()?;
        // SAFETY: Caller guarantees `buf` holds at least `bytes` bytes.
        CudaState::check(unsafe { (st.api.cu_memset_d8)(buf.0, 0, bytes) }, "cuMemsetD8")
    }

    fn upload_f32(&self, dst: DeviceBuf, src: &[f32]) -> Result<()> {
        if src.is_empty() {
            return Ok(());
        }
        let st = self.state.lock().map_err(|_| ForgeError::Backend("CUDA mutex poisoned".into()))?;
        st.invalidate_act_cache();
        st.bind_ctx()?;
        let bytes = std::mem::size_of_val(src);
        // SAFETY: `dst` holds at least `bytes`; synchronous HtoD is safe for any pageable `&[f32]`.
        CudaState::check(
            unsafe { (st.api.cu_memcpy_htod)(dst.0, src.as_ptr() as *const c_void, bytes) },
            "cuMemcpyHtoD",
        )
    }

    fn upload_bytes(&self, dst: DeviceBuf, src: &[u8]) -> Result<()> {
        if src.is_empty() {
            return Ok(());
        }
        let st = self.state.lock().map_err(|_| ForgeError::Backend("CUDA mutex poisoned".into()))?;
        st.bind_ctx()?;
        // SAFETY: `dst` holds at least `src.len()` bytes; synchronous HtoD is safe for any `&[u8]`.
        CudaState::check(
            unsafe { (st.api.cu_memcpy_htod)(dst.0, src.as_ptr() as *const c_void, src.len()) },
            "cuMemcpyHtoD(bytes)",
        )
    }

    fn download_f32(&self, src: DeviceBuf, dst: &mut [f32]) -> Result<()> {
        if dst.is_empty() {
            return Ok(());
        }
        let st = self.state.lock().map_err(|_| ForgeError::Backend("CUDA mutex poisoned".into()))?;
        st.bind_ctx()?;
        let bytes = std::mem::size_of_val(dst);
        // SAFETY: `src` holds at least `bytes`; copy & synchronize ONLY `compute_stream`.
        CudaState::check(
            unsafe {
                (st.api.cu_memcpy_dtoh_async)(
                    dst.as_mut_ptr() as *mut c_void,
                    src.0,
                    bytes,
                    st.compute_stream,
                )
            },
            "cuMemcpyDtoHAsync",
        )?;
        // SAFETY: Synchronizes `compute_stream` so `dst` is ready on host.
        CudaState::check(
            unsafe { (st.api.cu_stream_synchronize)(st.compute_stream) },
            "cuStreamSynchronize",
        )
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
        let st = self.state.lock().map_err(|_| ForgeError::Backend("CUDA mutex poisoned".into()))?;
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
        let st = self.state.lock().map_err(|_| ForgeError::Backend("CUDA mutex poisoned".into()))?;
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
        let st = self.state.lock().map_err(|_| ForgeError::Backend("CUDA mutex poisoned".into()))?;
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
        let st = self.state.lock().map_err(|_| ForgeError::Backend("CUDA mutex poisoned".into()))?;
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
        let st = self.state.lock().map_err(|_| ForgeError::Backend("CUDA mutex poisoned".into()))?;
        st.bind_ctx()?;
        // SAFETY: GPU-side wait on `compute_stream` for `copy_done[s]` (zero CPU stall!).
        CudaState::check(
            unsafe { (st.api.cu_stream_wait_event)(st.compute_stream, st.copy_done[s], 0) },
            "cuStreamWaitEvent(copy_done)",
        )
    }

    fn stream_release_slot(&self, slot: usize) -> Result<()> {
        let s = slot & 1;
        let st = self.state.lock().map_err(|_| ForgeError::Backend("CUDA mutex poisoned".into()))?;
        st.bind_ctx()?;
        // SAFETY: Record `compute_done[s]` on `compute_stream` so `copy_stream` can reuse `slot`.
        CudaState::check(
            unsafe { (st.api.cu_event_record)(st.compute_done[s], st.compute_stream) },
            "cuEventRecord(compute_done)",
        )
    }

    fn alloc_weight(&self, weight: &TensorView<'_>) -> Result<DeviceBuf> {
        let st = self.state.lock().map_err(|_| ForgeError::Backend("CUDA mutex poisoned".into()))?;
        if st.kernel_for(weight.dtype).is_none() {
            return Err(ForgeError::Backend(format!(
                "unsupported GPU weight dtype {:?}",
                weight.dtype
            )));
        }
        st.bind_ctx()?;
        let mut dptr = 0u64;
        // SAFETY: Context is bound; allocates exact byte length of quantized weight tensor in VRAM.
        CudaState::check(
            unsafe { (st.api.cu_mem_alloc)(&mut dptr, weight.data.len()) },
            "cuMemAlloc(owned_weight)",
        )?;
        // SAFETY: `dptr` has `weight.data.len()` bytes allocated; `weight.data` is valid.
        let res = unsafe {
            (st.api.cu_memcpy_htod)(dptr, weight.data.as_ptr() as *const c_void, weight.data.len())
        };
        if let Err(e) = CudaState::check(res, "cuMemcpyHtoD(owned_weight)") {
            // SAFETY: Free partially allocated weight buffer on error.
            let _ = unsafe { (st.api.cu_mem_free)(dptr) };
            return Err(e);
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
        let mut st = self.state.lock().map_err(|_| ForgeError::Backend("CUDA mutex poisoned".into()))?;
        st.bind_ctx()?;
        if st.use_tc_gemm && batch >= 16 && CudaState::row_bytes_for(dtype, cols).is_some() {
            return st.launch_tc_gemm(d_weight.0, dtype, rows, cols, x.0, out.0, batch);
        }
        if st.use_dp4a
            && batch == 1
            && ((dtype == DType::Q8_0 && cols.is_multiple_of(32))
                || (matches!(dtype, DType::Q3K | DType::Q4K | DType::Q6K) && cols.is_multiple_of(256)))
        {
            return st.launch_dp4a_decode(d_weight.0, dtype, rows, cols, x.0, out.0);
        }
        let Some(func) = st.kernel_for(dtype) else {
            return Err(ForgeError::Backend(format!("unsupported GPU matvec dtype {dtype:?}")));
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
        let st = self.state.lock().map_err(|_| ForgeError::Backend("CUDA mutex poisoned".into()))?;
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
        let st = self.state.lock().map_err(|_| ForgeError::Backend("CUDA mutex poisoned".into()))?;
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
        let st = self.state.lock().map_err(|_| ForgeError::Backend("CUDA mutex poisoned".into()))?;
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
        let st = self.state.lock().map_err(|_| ForgeError::Backend("CUDA mutex poisoned".into()))?;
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
        let st = self.state.lock().map_err(|_| ForgeError::Backend("CUDA mutex poisoned".into()))?;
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
        let st = self.state.lock().map_err(|_| ForgeError::Backend("CUDA mutex poisoned".into()))?;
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
        let st = self.state.lock().map_err(|_| ForgeError::Backend("CUDA mutex poisoned".into()))?;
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
        let st = self.state.lock().map_err(|_| ForgeError::Backend("CUDA mutex poisoned".into()))?;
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
        let mut st = self.state.lock().map_err(|_| ForgeError::Backend("CUDA mutex poisoned".into()))?;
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

        // 2. FlashDecoding Split-K for long-context decode (`batch == 1 && seq_len >= 512`)
        let seq_len = p.start_pos + 1;
        if p.batch == 1 && seq_len >= 512 {
            // Fixed 16 splits when graph-capturing so ONE graph serves all positions 512..max_seq!
            let num_splits = if st.capturing_dev_pos {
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

            let mut dqg = q_gate.map_or(0u64, |g| g.0);
            let mut dout = out.0;
            let mut p_red: [*mut c_void; 7] = [
                (&mut pm as *mut u64).cast(),
                (&mut pl as *mut u64).cast(),
                (&mut po as *mut u64).cast(),
                (&mut dqg as *mut u64).cast(),
                (&mut dout as *mut u64).cast(),
                (&mut hd2 as *mut c_int).cast(),
                (&mut ns as *mut c_int).cast(),
            ];
            return st.launch(
                st.k.attn_gqa_q8_reduce,
                (p.n_heads as u32, 1, 1),
                (128, 1, 1),
                &mut p_red,
                "attn_reduce",
            );
        }

        // 2b-fast. FlashAttention-2 Tensor Core GQA for prefill (`batch >= 16 && head_dim == 128`)
        if p.batch >= 16 && p.head_dim == 128 && !st.capturing_dev_pos {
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
            return st.launch(
                st.k.attn_gqa_q8_fa2_hd128,
                (p.n_heads as u32, (p.batch as u32).div_ceil(64), 1),
                (128, 1, 1),
                &mut p_fa2,
                "attn_fa2_hd128",
            );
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

        // 2c. Tiled FlashAttention over Hadamard-Q8_0 KV cache + optional sigmoid output gate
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
        let mut p_attn: [*mut c_void; 12] = [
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
            (&mut dev_kv_pos3 as *mut u64).cast(),
        ];
        st.launch(
            st.k.attn_gqa_q8,
            (p.n_heads as u32, p.batch as u32, 1),
            (128, 1, 1),
            &mut p_attn,
            "attn_gqa_q8",
        )
    }

    fn gpu_kv_score_q8(
        &self,
        q: DeviceBuf,
        k_cache_q8: DeviceBuf,
        k_scale: DeviceBuf,
        imp_out: DeviceBuf,
        p: GpuAttnParams,
    ) -> Result<()> {
        let st = self.state.lock().map_err(|_| ForgeError::Backend("CUDA mutex poisoned".into()))?;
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
        let st = self.state.lock().map_err(|_| ForgeError::Backend("CUDA mutex poisoned".into()))?;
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
        let st = self.state.lock().map_err(|_| ForgeError::Backend("CUDA mutex poisoned".into()))?;
        st.bind_ctx()?;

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
        if p.d_state == 128 {
            let mut p3_reg: [*mut c_void; 16] = [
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
                (&mut batch3 as *mut c_int).cast(),
                (&mut eps2 as *mut f32).cast(),
            ];
            st.launch(
                st.k.deltanet_recurrence_reg128,
                (p.n_v_heads as u32, 1, 1),
                (128, 4, 1),
                &mut p3_reg,
                "deltanet_recurrence_reg128",
            )
        } else {
            let mut p3: [*mut c_void; 17] = [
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
        let mut st = self.state.lock().map_err(|_| ForgeError::Backend("CUDA mutex poisoned".into()))?;
        st.bind_ctx()?;
        // Pre-allocate `d_x_q8` and `d_splitk` BEFORE graph capture (cuMemAlloc is illegal during capture!).
        let q8_bytes = max_cols.div_ceil(32) * 40;
        let mut p_q8 = st.d_x_q8;
        let mut cap_q8 = st.d_x_q8_cap;
        st.ensure_buf(&mut p_q8, &mut cap_q8, q8_bytes)?;
        st.d_x_q8 = p_q8;
        st.d_x_q8_cap = cap_q8;

        let slots = n_heads * 16;
        let sk_bytes = slots * (4 + 4 + head_dim * 4);
        let mut p_sk = st.d_splitk;
        let mut cap_sk = st.d_splitk_cap;
        st.ensure_buf(&mut p_sk, &mut cap_sk, sk_bytes)?;
        st.d_splitk = p_sk;
        st.d_splitk_cap = cap_sk;
        Ok(())
    }

    fn graph_set_dev_pos(&self, kv_pos: usize, rope_pos: usize) -> Result<()> {
        let st = self.state.lock().map_err(|_| ForgeError::Backend("CUDA mutex poisoned".into()))?;
        st.bind_ctx()?;
        let pos_pair: [c_int; 2] = [kv_pos as c_int, rope_pos as c_int];
        // SAFETY: `st.d_pos` is an 8-byte device buffer; `pos_pair` is 8 bytes; synchronous HtoD completes before return.
        CudaState::check(
            unsafe { (st.api.cu_memcpy_htod)(st.d_pos, pos_pair.as_ptr().cast(), 8) },
            "cuMemcpyHtoD(d_pos)",
        )
    }

    fn graph_begin_capture(&self) -> Result<()> {
        let mut st = self.state.lock().map_err(|_| ForgeError::Backend("CUDA mutex poisoned".into()))?;
        let Some(ref gapi) = st.api.graph else {
            return Err(ForgeError::Backend("CUDA graph API unavailable".into()));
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
        let mut st = self.state.lock().map_err(|_| ForgeError::Backend("CUDA mutex poisoned".into()))?;
        st.capturing_dev_pos = false;
        st.invalidate_act_cache();
        let Some(ref gapi) = st.api.graph else {
            return Err(ForgeError::Backend("CUDA graph API unavailable".into()));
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
        let st = self.state.lock().map_err(|_| ForgeError::Backend("CUDA mutex poisoned".into()))?;
        st.invalidate_act_cache();
        let Some(ref gapi) = st.api.graph else {
            return Err(ForgeError::Backend("CUDA graph API unavailable".into()));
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
        let st = self.state.lock().map_err(|_| ForgeError::Backend("CUDA mutex poisoned".into()))?;
        let Some(ref gapi) = st.api.graph else {
            return Ok(());
        };
        st.bind_ctx()?;
        // SAFETY: `graph.0` is a live `CUgraphExec` owned by caller.
        let _ = unsafe { (gapi.exec_destroy)(graph.0 as usize as *mut c_void) };
        Ok(())
    }
}

#[cfg(target_os = "linux")]
impl ComputeBackend for CudaBackend {
    fn info(&self) -> BackendInfo {
        BackendInfo {
            name: "cuda",
            device: self.device_label.clone(),
            simd_isa: "CUDA PTX (ForgeStream Hadamard-Q8_0)",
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
            return Err(ForgeError::Bounds(format!(
                "cuda matvec_batch shape mismatch: x={} out={} batch={batch} rows={rows} cols={cols}",
                x.len(),
                out.len()
            )));
        }

        let mut st = self
            .state
            .lock()
            .map_err(|_| ForgeError::Backend("CUDA mutex poisoned".into()))?;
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
            .map_err(|_| ForgeError::Backend("CUDA mutex poisoned".into()))?;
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
    use forge_core::f32_to_f16;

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

        // 4. Test Ping-Pong Dual-Stream DMA path
        let pinned = cuda.alloc_pinned_from(&q4k).unwrap();
        let slot0 = cuda.alloc_bytes(q4k.len()).unwrap();
        cuda.stream_prefetch_slot(0, slot0, pinned, q4k.len()).unwrap();
        cuda.stream_wait_slot(0).unwrap();
        let dx_pp = cuda.alloc_f32(cols).unwrap();
        let do_pp = cuda.alloc_f32(rows).unwrap();
        cuda.upload_f32(dx_pp, &x[..cols]).unwrap();
        cuda.gpu_matvec_raw(slot0, DType::Q4K, rows, cols, dx_pp, do_pp, 1).unwrap();
        cuda.stream_release_slot(0).unwrap();
        let mut pp_out = vec![0.0f32; rows];
        cuda.download_f32(do_pp, &mut pp_out).unwrap();
        for r in 0..rows {
            assert!((pp_out[r] - gpu_out[r]).abs() < 1e-3, "ping-pong mismatch at r={r}");
        }

        for b in [
            dq, dk, dv, dkc, dks, dvc, dvs, dout, dimp, d_keep, dkc2, dks2, dvc2, dvs2, slot0, dx_pp, do_pp,
        ] {
            let _ = cuda.free_buf(b);
        }
        let _ = cuda.free_pinned(pinned);
    }
}
