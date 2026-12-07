//! NVIDIA CUDA/PTX backend targeting Blackwell sm_120+ (and Ampere/Ada/Hopper sm_80+)
//! using runtime-loaded `libcuda.so.1` (CUDA Driver API), embedded forward-compatible PTX,
//! persistent GDDR7 VRAM weight cache, and full GPU-resident execution (`GpuBackend`)
//! with zero intermediate PCIe syncs per layer.

use std::collections::HashMap;
use std::ffi::{CStr, CString, c_char, c_int, c_uint, c_void};
use std::path::Path;
use std::ptr;
use std::sync::Mutex;

use forge_backend::{
    BackendInfo, ComputeBackend, DeviceBuf, GpuAttnParams, GpuBackend, GpuDeltaNetParams,
    RopeParams,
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
    pub type CuMemAlloc = unsafe extern "C" fn(*mut u64, usize) -> c_int;
    pub type CuMemFree = unsafe extern "C" fn(u64) -> c_int;
    pub type CuMemsetD32 = unsafe extern "C" fn(u64, c_uint, usize) -> c_int;
    pub type CuMemcpyHtoD = unsafe extern "C" fn(u64, *const c_void, usize) -> c_int;
    pub type CuMemcpyDtoH = unsafe extern "C" fn(*mut c_void, u64, usize) -> c_int;
    pub type CuMemcpyDtoD = unsafe extern "C" fn(u64, u64, usize) -> c_int;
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
        pub cu_mem_alloc: CuMemAlloc,
        pub cu_mem_free: CuMemFree,
        pub cu_memset_d32: CuMemsetD32,
        pub cu_memcpy_htod: CuMemcpyHtoD,
        pub cu_memcpy_dtoh: CuMemcpyDtoH,
        pub cu_memcpy_dtod: CuMemcpyDtoD,
        pub cu_launch_kernel: CuLaunchKernel,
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
                    cu_mem_alloc: load_sym(lib, "cuMemAlloc_v2")?,
                    cu_mem_free: load_sym(lib, "cuMemFree_v2")?,
                    cu_memset_d32: load_sym(lib, "cuMemsetD32_v2")?,
                    cu_memcpy_htod: load_sym(lib, "cuMemcpyHtoD_v2")?,
                    cu_memcpy_dtoh: load_sym(lib, "cuMemcpyDtoH_v2")?,
                    cu_memcpy_dtod: load_sym(lib, "cuMemcpyDtoD_v2")?,
                    cu_launch_kernel: load_sym(lib, "cuLaunchKernel")?,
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
    matvec_q4_k: *mut c_void,
    matvec_q6_k: *mut c_void,
    rmsnorm_f32: *mut c_void,
    qk_norm_inplace: *mut c_void,
    add_inplace_f32: *mut c_void,
    add_bias_f32: *mut c_void,
    silu_mul_f32: *mut c_void,
    gelu_mul_f32: *mut c_void,
    split_gated_q_f32: *mut c_void,
    rope_f32: *mut c_void,
    kv_cache_append_f32: *mut c_void,
    attn_gqa_f32: *mut c_void,
    deltanet_conv1d_silu: *mut c_void,
    deltanet_l2norm_qk: *mut c_void,
    deltanet_recurrence: *mut c_void,
}

#[cfg(target_os = "linux")]
struct CudaState {
    api: driver_ffi::CudaApi,
    ctx: *mut c_void,
    _module: *mut c_void,
    k: CudaKernels,
    /// Persistent VRAM weight cache keyed by `(host_mmap_ptr, byte_len)`.
    weights: HashMap<(usize, usize), u64>,
    d_x: u64,
    d_x_cap: usize,
    d_out1: u64,
    d_out1_cap: usize,
    d_out2: u64,
    d_out2_cap: usize,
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
            DType::Q4K => Some(self.k.matvec_q4_k),
            DType::Q6K => Some(self.k.matvec_q6_k),
            _ => None,
        }
    }

    fn launch(
        &self,
        func: *mut c_void,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        params: &mut [*mut c_void],
        name: &str,
    ) -> Result<()> {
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
                    ptr::null_mut(),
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
}

#[cfg(target_os = "linux")]
impl Drop for CudaState {
    fn drop(&mut self) {
        if self.bind_ctx().is_ok() {
            for &dptr in self.weights.values() {
                // SAFETY: Each `dptr` was allocated via `cuMemAlloc_v2` in this context.
                let _ = unsafe { (self.api.cu_mem_free)(dptr) };
            }
            for dptr in [self.d_x, self.d_out1, self.d_out2] {
                if dptr != 0 {
                    // SAFETY: Buffer allocated via `cuMemAlloc_v2`.
                    let _ = unsafe { (self.api.cu_mem_free)(dptr) };
                }
            }
        }
        if !self.ctx.is_null() {
            // SAFETY: Context was created by `cuCtxCreate_v2`.
            let _ = unsafe { (self.api.cu_ctx_destroy)(self.ctx) };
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
    /// Attempt to initialize CUDA device 0, JIT-compile our embedded PTX module, and return a ready backend.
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

        let ptx_c = CString::new(PTX_SOURCE).map_err(|e| ForgeError::Backend(e.to_string()))?;
        let mut module: *mut c_void = ptr::null_mut();
        // SAFETY: `ptx_c` is valid NUL-terminated PTX source; context is active on this thread.
        if let Err(e) = CudaState::check(
            unsafe { (api.cu_module_load_data)(&mut module, ptx_c.as_ptr() as *const c_void) },
            "cuModuleLoadData",
        ) {
            // SAFETY: Clean up created context on module load failure.
            let _ = unsafe { (api.cu_ctx_destroy)(ctx) };
            return Err(e);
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
            matvec_q4_k: get_fn("matvec_q4_k")?,
            matvec_q6_k: get_fn("matvec_q6_k")?,
            rmsnorm_f32: get_fn("rmsnorm_f32")?,
            qk_norm_inplace: get_fn("qk_norm_inplace")?,
            add_inplace_f32: get_fn("add_inplace_f32")?,
            add_bias_f32: get_fn("add_bias_f32")?,
            silu_mul_f32: get_fn("silu_mul_f32")?,
            gelu_mul_f32: get_fn("gelu_mul_f32")?,
            split_gated_q_f32: get_fn("split_gated_q_f32")?,
            rope_f32: get_fn("rope_f32")?,
            kv_cache_append_f32: get_fn("kv_cache_append_f32")?,
            attn_gqa_f32: get_fn("attn_gqa_f32")?,
            deltanet_conv1d_silu: get_fn("deltanet_conv1d_silu")?,
            deltanet_l2norm_qk: get_fn("deltanet_l2norm_qk")?,
            deltanet_recurrence: get_fn("deltanet_recurrence")?,
        };

        let state = CudaState {
            api,
            ctx,
            _module: module,
            k,
            weights: HashMap::with_capacity(512),
            d_x: 0,
            d_x_cap: 0,
            d_out1: 0,
            d_out1_cap: 0,
            d_out2: 0,
            d_out2_cap: 0,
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

    fn free_buf(&self, buf: DeviceBuf) -> Result<()> {
        if buf.0 == 0 {
            return Ok(());
        }
        let st = self.state.lock().map_err(|_| ForgeError::Backend("CUDA mutex poisoned".into()))?;
        st.bind_ctx()?;
        // SAFETY: `buf.0` was allocated by `alloc_f32` in this context.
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

    fn upload_f32(&self, dst: DeviceBuf, src: &[f32]) -> Result<()> {
        if src.is_empty() {
            return Ok(());
        }
        let st = self.state.lock().map_err(|_| ForgeError::Backend("CUDA mutex poisoned".into()))?;
        st.bind_ctx()?;
        let bytes = std::mem::size_of_val(src);
        // SAFETY: Caller guarantees `dst` holds at least `src.len()` floats.
        CudaState::check(
            unsafe { (st.api.cu_memcpy_htod)(dst.0, src.as_ptr() as *const c_void, bytes) },
            "cuMemcpyHtoD",
        )
    }

    fn download_f32(&self, src: DeviceBuf, dst: &mut [f32]) -> Result<()> {
        if dst.is_empty() {
            return Ok(());
        }
        let st = self.state.lock().map_err(|_| ForgeError::Backend("CUDA mutex poisoned".into()))?;
        st.bind_ctx()?;
        let bytes = std::mem::size_of_val(dst);
        // SAFETY: Caller guarantees `src` holds at least `dst.len()` floats.
        CudaState::check(
            unsafe { (st.api.cu_memcpy_dtoh)(dst.as_mut_ptr() as *mut c_void, src.0, bytes) },
            "cuMemcpyDtoH",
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
        if len == 0 {
            return Ok(());
        }
        let st = self.state.lock().map_err(|_| ForgeError::Backend("CUDA mutex poisoned".into()))?;
        st.bind_ctx()?;
        let d = dst.offset_f32(dst_off).0;
        let s = src.offset_f32(src_off).0;
        let bytes = len * std::mem::size_of::<f32>();
        // SAFETY: Both ranges are valid non-overlapping device slices of `bytes`.
        CudaState::check(unsafe { (st.api.cu_memcpy_dtod)(d, s, bytes) }, "cuMemcpyDtoD")
    }

    fn preupload_weight(&self, weight: &TensorView<'_>) -> Result<()> {
        let mut st = self.state.lock().map_err(|_| ForgeError::Backend("CUDA mutex poisoned".into()))?;
        if st.kernel_for(weight.dtype).is_none() {
            return Ok(());
        }
        st.bind_ctx()?;
        let _ = st.get_or_upload_weight(weight.data)?;
        Ok(())
    }

    fn gpu_matvec(
        &self,
        weight: &TensorView<'_>,
        x: DeviceBuf,
        out: DeviceBuf,
        batch: usize,
    ) -> Result<()> {
        if batch == 0 {
            return Ok(());
        }
        let mut st = self.state.lock().map_err(|_| ForgeError::Backend("CUDA mutex poisoned".into()))?;
        let Some(func) = st.kernel_for(weight.dtype) else {
            return Err(ForgeError::Backend(format!(
                "unsupported GPU matvec dtype {:?}",
                weight.dtype
            )));
        };
        st.bind_ctx()?;
        let d_w = st.get_or_upload_weight(weight.data)?;
        st.launch_matvec_inner(
            func,
            d_w,
            x.0,
            out.0,
            weight.rows() as c_int,
            weight.cols() as c_int,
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
        let mut params: [*mut c_void; 7] = [
            (&mut dv as *mut u64).cast(),
            (&mut nh as *mut c_int).cast(),
            (&mut hd as *mut c_int).cast(),
            (&mut rd as *mut c_int).cast(),
            (&mut sp as *mut c_int).cast(),
            (&mut fb as *mut f32).cast(),
            (&mut neox as *mut c_int).cast(),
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

    fn gpu_attn_gqa_kv(
        &self,
        q: DeviceBuf,
        k_in: DeviceBuf,
        v_in: DeviceBuf,
        k_cache: DeviceBuf,
        v_cache: DeviceBuf,
        q_gate: Option<DeviceBuf>,
        out: DeviceBuf,
        p: GpuAttnParams,
    ) -> Result<()> {
        let st = self.state.lock().map_err(|_| ForgeError::Backend("CUDA mutex poisoned".into()))?;
        st.bind_ctx()?;

        // 1. Append K and V into VRAM KV cache
        let kv_dim = p.n_kv_heads * p.head_dim;
        let (mut dki, mut dvi, mut dkc, mut dvc) = (k_in.0, v_in.0, k_cache.0, v_cache.0);
        let (mut sp, mut b, mut kvd) = (p.start_pos as c_int, p.batch as c_int, kv_dim as c_int);
        let mut p_app: [*mut c_void; 7] = [
            (&mut dki as *mut u64).cast(),
            (&mut dvi as *mut u64).cast(),
            (&mut dkc as *mut u64).cast(),
            (&mut dvc as *mut u64).cast(),
            (&mut sp as *mut c_int).cast(),
            (&mut b as *mut c_int).cast(),
            (&mut kvd as *mut c_int).cast(),
        ];
        let total = (p.batch * kv_dim) as u32;
        st.launch(
            st.k.kv_cache_append_f32,
            (total.div_ceil(256), 1, 1),
            (256, 1, 1),
            &mut p_app,
            "kv_cache_append",
        )?;

        // 2. Causal GQA Attention + optional sigmoid output gate
        let (mut dq, mut dkc2, mut dvc2) = (q.0, k_cache.0, v_cache.0);
        let mut dqg = q_gate.map_or(0u64, |g| g.0);
        let mut dout = out.0;
        let (mut nh, mut nkvh, mut hd, mut sp2) = (
            p.n_heads as c_int,
            p.n_kv_heads as c_int,
            p.head_dim as c_int,
            p.start_pos as c_int,
        );
        let mut p_attn: [*mut c_void; 9] = [
            (&mut dq as *mut u64).cast(),
            (&mut dkc2 as *mut u64).cast(),
            (&mut dvc2 as *mut u64).cast(),
            (&mut dqg as *mut u64).cast(),
            (&mut dout as *mut u64).cast(),
            (&mut nh as *mut c_int).cast(),
            (&mut nkvh as *mut c_int).cast(),
            (&mut hd as *mut c_int).cast(),
            (&mut sp2 as *mut c_int).cast(),
        ];
        st.launch(
            st.k.attn_gqa_f32,
            (p.n_heads as u32, p.batch as u32, 1),
            (128, 1, 1),
            &mut p_attn,
            "attn_gqa",
        )
    }

    fn gpu_deltanet_step(
        &self,
        qkv_gate: DeviceBuf,
        ba: DeviceBuf,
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

        // 4a. Causal Conv1d + SiLU + roll conv_hist over all `p.batch` tokens in 1 launch
        let (mut dqkv, mut dconvw, mut dhist, mut dcout) =
            (qkv_gate.0, conv1d_w.0, conv_hist.0, conv_scratch.0);
        let (mut qkvd, mut stride, mut ck, mut batch_i) = (
            p.qkv_dim as c_int,
            p.qkv_gate_stride as c_int,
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

        // 4b. L2-normalize Q & K per K-head across all `p.batch` tokens in 1 launch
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

        // 4c. Coalesced Gated Delta Rule + Gated RMSNorm over all `p.batch` tokens in 1 launch
        let (mut dco3, mut dqkv3, mut dba, mut da, mut ddt, mut dsn, mut dst, mut dout) = (
            conv_scratch.0,
            qkv_gate.0,
            ba.0,
            ssm_a.0,
            dt_bias.0,
            ssm_norm.0,
            state.0,
            out.0,
        );
        let (mut qkvd3, mut stride3, mut nkh2, mut nvh, mut ds2, mut batch3) = (
            p.qkv_dim as c_int,
            p.qkv_gate_stride as c_int,
            p.n_k_heads as c_int,
            p.n_v_heads as c_int,
            p.d_state as c_int,
            p.batch as c_int,
        );
        let mut eps2 = p.eps;
        let mut p3: [*mut c_void; 15] = [
            (&mut dco3 as *mut u64).cast(),
            (&mut dqkv3 as *mut u64).cast(),
            (&mut dba as *mut u64).cast(),
            (&mut da as *mut u64).cast(),
            (&mut ddt as *mut u64).cast(),
            (&mut dsn as *mut u64).cast(),
            (&mut dst as *mut u64).cast(),
            (&mut dout as *mut u64).cast(),
            (&mut qkvd3 as *mut c_int).cast(),
            (&mut stride3 as *mut c_int).cast(),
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

#[cfg(target_os = "linux")]
impl ComputeBackend for CudaBackend {
    fn info(&self) -> BackendInfo {
        BackendInfo {
            name: "cuda",
            device: self.device_label.clone(),
            simd_isa: "CUDA PTX (GPU-Resident VRAM)",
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

        // SAFETY: `d_x_ptr` has at least `x_bytes` allocated; `x` is valid for `x_bytes`.
        CudaState::check(
            unsafe { (st.api.cu_memcpy_htod)(d_x_ptr, x.as_ptr() as *const c_void, x_bytes) },
            "cuMemcpyHtoD(x)",
        )?;
        st.launch_matvec_inner(func, d_w, d_x_ptr, d_out_ptr, rows as c_int, cols as c_int, batch)?;
        // SAFETY: `d_out_ptr` has at least `out_bytes` allocated; `cuMemcpyDtoH` synchronizes default stream.
        CudaState::check(
            unsafe { (st.api.cu_memcpy_dtoh)(out.as_mut_ptr() as *mut c_void, d_out_ptr, out_bytes) },
            "cuMemcpyDtoH(out)",
        )?;
        Ok(())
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

        // SAFETY: Buffers allocated to required sizes above.
        CudaState::check(
            unsafe { (st.api.cu_memcpy_htod)(dx_ptr, x.as_ptr() as *const c_void, x_bytes) },
            "cuMemcpyHtoD(x)",
        )?;
        st.launch_matvec_inner(f1, dw1, dx_ptr, do1_ptr, w1.rows() as c_int, w1.cols() as c_int, 1)?;
        st.launch_matvec_inner(f2, dw2, dx_ptr, do2_ptr, w2.rows() as c_int, w2.cols() as c_int, 1)?;
        // SAFETY: Copies completed outputs back to host slices.
        CudaState::check(
            unsafe { (st.api.cu_memcpy_dtoh)(out1.as_mut_ptr() as *mut c_void, do1_ptr, o1_bytes) },
            "cuMemcpyDtoH(out1)",
        )?;
        // SAFETY: Copies second output back to host slice.
        CudaState::check(
            unsafe { (st.api.cu_memcpy_dtoh)(out2.as_mut_ptr() as *mut c_void, do2_ptr, o2_bytes) },
            "cuMemcpyDtoH(out2)",
        )?;
        Ok(())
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
        for i in 0..half {
            let freq = 1.0f32 / p.freq_base.powf((i as f32) * inv_rot);
            let (sin_a, cos_a) = (pos_f * freq).sin_cos();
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
    fn cuda_kernels_match_scalar_parity_when_gpu_available() {
        let Ok(cuda) = CudaBackend::try_new() else {
            return;
        };
        let rows = 8usize;
        let cols = 256usize;
        let batch = 7usize; // tests 4-wide batch + 3 remainder tokens
        let x: Vec<f32> = (0..batch * cols).map(|i| ((i as f32) * 0.11).sin()).collect();

        // Q4_K parity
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
                assert!(
                    diff < 1e-2,
                    "CUDA Q4K mismatch at t={t} r={r}: gpu={} ref={ref_v}",
                    gpu_out[t * rows + r]
                );
            }
        }

        // Q6_K parity
        let mut q6k = vec![0u8; rows * 210];
        for r in 0..rows {
            let blk = &mut q6k[r * 210..(r + 1) * 210];
            for (i, b) in blk[0..208].iter_mut().enumerate() {
                *b = ((r * 41 + i * 29 + 7) & 0xFF) as u8;
            }
            blk[208..210].copy_from_slice(&f32_to_f16(0.05).to_le_bytes());
        }
        let tv_q6k = TensorView::new(DType::Q6K, &[cols, rows], &q6k).unwrap();
        cuda.matvec_batch(&tv_q6k, &x, &mut gpu_out, batch).unwrap();
        for t in 0..batch {
            for r in 0..rows {
                let ref_v = vec_dot_scalar(
                    DType::Q6K,
                    &q6k[r * 210..(r + 1) * 210],
                    &x[t * cols..(t + 1) * cols],
                )
                .unwrap();
                let diff = (gpu_out[t * rows + r] - ref_v).abs();
                assert!(
                    diff < 1e-2,
                    "CUDA Q6K mismatch at t={t} r={r}: gpu={} ref={ref_v}",
                    gpu_out[t * rows + r]
                );
            }
        }
    }
}
