//! Dedicated GPU + Hybrid-CPU runtime for `qwen4exp` (Qwen4-35B-A3B / Qwen4-Exp):
//! - 4-stream Hyper-Connections (`hc_mix` / `hc_combine` + final `output_hc_*`)
//! - Layer-1 PLE / Engram n-gram hash table (`per_layer_token_embd.weight` IQ4_NL zero-copy mmap)
//! - Hybrid 3:1 Gated DeltaNet (`sigmoid(z)` output gate) + QSA Full Attention (dense FA2 for `seq <= 2048`,
//!   sparse k-pool Lightning Indexer for `seq > 2048`)
//! - Auto-budgeted Tier-0 VRAM + Tier-1 RAM Sparse `Q4_K` MoE:
//!   - Decode (`batch == 1`): Tier-0 runs fused 2-kernel GPU dp4a; Tier-1 runs persistent multi-thread
//!     AVX2 `Q4_K x Q8_K` CPU MoE overlapped concurrently with the GPU shared expert!
//!   - Prefill (`batch >= 2`): Tier-0 runs expert-grouped GPU `Q4_K` MoE; Tier-1 runs 16-thread
//!     expert-grouped 4-token AVX2 `Q4_K x Q8_K` CPU MoE directly from DDR5 RAM (zero PCIe weight
//!     streaming, freeing 442 MiB VRAM for an extra Tier-0 GPU layer!) overlapped with GPU shared expert!

use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Instant;

use nk_backend::{DeviceBuf, GpuAttnParams, GpuBackend, GpuDeltaNetParams, GpuGraph, RopeParams};
use nk_core::quant::{
    BlockQ8K, MoeVnniScratch, dequantize_row, is_fast_k_moe_dtype, moe_mixed_down_accum_rows_cpu,
    moe_mixed_expert_batch_out_cpu, moe_mixed_gate_up_silu_block256_cpu, quantize_row_q8_k,
    vec_dot_scalar,
};
use nk_core::{DType, NkError, Result, TensorView};
use nk_gguf::{GgufFile, TensorHandle};

use crate::gpu_runtime::GpuTierStats;
use crate::{GenerationStats, ModelSessionCache, Sampler, SamplerConfig, TransformerModel, common_prefix_len};

/// Prefill tile size for Qwen4Exp (`512` keeps peak VRAM ~230 MiB below the WDDM cliff for peak 63+ t/s decode
/// while delivering >1,000 t/s on both `pp512` and `pp2048`!).
const QWEN4_PREFILL_TILE: usize = 512;

fn q4_profile_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("NULKAST_PROFILE")
            .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            .unwrap_or(false)
    })
}

fn read_f32_vec(gguf: &GgufFile, name: &str) -> Result<Vec<f32>> {
    let tv = gguf.tensor(name)?;
    let mut out = vec![0.0f32; tv.num_elements()];
    dequantize_row(tv.dtype, tv.data, &mut out)?;
    Ok(out)
}

// ============================================================================
// Persistent Lock-Free Hybrid-Spin Single-Dispatch CPU Pool for Tier-1 Q4_K MoE
// ============================================================================

struct MoeCpuJob {
    gate_dt: DType,
    up_dt: DType,
    down_dt: DType,
    w_gate: *const u8,
    w_up: *const u8,
    w_down: *const u8,
    w_down_len: usize,
    x_q8k: *const BlockQ8K,
    top_idx: [i32; 16],
    top_w: [f32; 16],
    k: usize,
    exp_ff: usize,
    dim: usize,
    /// Shared `[k, exp_ff / 256]` intermediate activations quantized to `BlockQ8K`.
    act_q8k: *mut BlockQ8K,
    /// Output `[dim]` written during phase 2.
    out: *mut f32,
}

// SAFETY: Pointers in `MoeCpuJob` point to immutable mmap weight buffers and caller-owned scratch
// slices that remain valid for the entire synchronous `run_moe_q4_k_decode()` call before returning.
unsafe impl Send for MoeCpuJob {}
unsafe impl Sync for MoeCpuJob {}

#[repr(align(64))]
struct CachePadded<T>(T);

struct SpinPoolShared {
    generation: CachePadded<AtomicUsize>,
    p1_cursor: CachePadded<AtomicUsize>,
    p2_cursor: CachePadded<AtomicUsize>,
    phase1_done: CachePadded<AtomicUsize>,
    done_count: CachePadded<AtomicUsize>,
    sleeping_workers: AtomicUsize,
    shutdown: AtomicBool,
    job_ptr: AtomicPtr<MoeCpuJob>,
    sleep_mtx: Mutex<()>,
    sleep_cv: Condvar,
}

struct CpuMoePool {
    n_threads: usize,
    n_helpers: usize,
    shared: Arc<SpinPoolShared>,
    handles: Vec<std::thread::JoinHandle<()>>,
}

impl std::fmt::Debug for CpuMoePool {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CpuMoePool")
            .field("n_threads", &self.n_threads)
            .finish()
    }
}

impl CpuMoePool {
    fn new() -> Self {
        let avail = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(8);
        let n_threads = std::env::var("NULKAST_MOE_CPU_THREADS")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .filter(|&n| n >= 1)
            .unwrap_or_else(|| avail.clamp(4, 8));
        // Main thread participates as Worker 0 so `n_threads == 8` spawns 7 helpers + main = 8 total
        // active threads (ZERO 9-on-8 P-core oversubscription on Core Ultra 9 275HX!).
        let n_helpers = n_threads.saturating_sub(1);
        let shared = Arc::new(SpinPoolShared {
            generation: CachePadded(AtomicUsize::new(0)),
            p1_cursor: CachePadded(AtomicUsize::new(0)),
            p2_cursor: CachePadded(AtomicUsize::new(0)),
            phase1_done: CachePadded(AtomicUsize::new(0)),
            done_count: CachePadded(AtomicUsize::new(0)),
            sleeping_workers: AtomicUsize::new(0),
            shutdown: AtomicBool::new(false),
            job_ptr: AtomicPtr::new(std::ptr::null_mut()),
            sleep_mtx: Mutex::new(()),
            sleep_cv: Condvar::new(),
        });
        let mut handles = Vec::with_capacity(n_helpers);
        for _tid in 0..n_helpers {
            let s = Arc::clone(&shared);
            let nt = n_threads;
            handles.push(std::thread::spawn(move || {
                let mut seen_gen = 0usize;
                loop {
                    // Hybrid spin-wait (~80k spins ~= 0.8ms) keeps workers hot across all layers with ZERO syscalls!
                    let mut spins = 0u32;
                    let mut cur_gen = s.generation.0.load(Ordering::Acquire);
                    while cur_gen == seen_gen && !s.shutdown.load(Ordering::Relaxed) {
                        if spins < 80_000 {
                            std::hint::spin_loop();
                            spins += 1;
                        } else {
                            let guard = s.sleep_mtx.lock().expect("moe spin sleep lock");
                            // Dekker SeqCst protocol: publish sleeping intent BEFORE re-checking `generation`!
                            s.sleeping_workers.fetch_add(1, Ordering::SeqCst);
                            if s.generation.0.load(Ordering::SeqCst) == seen_gen
                                && !s.shutdown.load(Ordering::SeqCst)
                            {
                                drop(s.sleep_cv.wait(guard).expect("moe spin sleep wait"));
                            }
                            s.sleeping_workers.fetch_sub(1, Ordering::SeqCst);
                            spins = 0;
                        }
                        cur_gen = s.generation.0.load(Ordering::Acquire);
                    }
                    if s.shutdown.load(Ordering::Acquire) {
                        return;
                    }
                    seen_gen = cur_gen;
                    let jp = s.job_ptr.load(Ordering::Acquire);
                    // SAFETY: Main thread keeps `MoeCpuJob` alive until `done_count == n_helpers`.
                    let job = unsafe { &*jp };
                    Self::run_fused_phases(job, &s, nt);
                    s.done_count.0.fetch_add(1, Ordering::Release);
                }
            }));
        }
        Self {
            n_threads,
            n_helpers,
            shared,
            handles,
        }
    }

    fn run_fused_phases(job: &MoeCpuJob, s: &SpinPoolShared, n_threads: usize) {
        let nb_dim = job.dim / 256;
        let nb_ff = job.exp_ff / 256;
        let gate_row_bytes = nb_dim * job.gate_dt.block_bytes();
        let up_row_bytes = nb_dim * job.up_dt.block_bytes();
        let gate_exp_bytes = job.exp_ff * gate_row_bytes;
        let up_exp_bytes = job.exp_ff * up_row_bytes;
        let down_row_bytes = nb_ff * job.down_dt.block_bytes();
        let down_exp_bytes = job.dim * down_row_bytes;

        // Phase 1: L1-local 256-row units (`k * nb_ff` units, zero cross-core act_f32 coherence traffic!)
        let total_units = job.k * nb_ff;
        // SAFETY: `x_q8k` points to `nb_dim` valid `BlockQ8K` blocks.
        let x_q8k = unsafe { std::slice::from_raw_parts(job.x_q8k, nb_dim) };
        let g_blk_bytes = 256 * gate_row_bytes;
        let u_blk_bytes = 256 * up_row_bytes;
        loop {
            let unit = s.p1_cursor.0.fetch_add(1, Ordering::Relaxed);
            if unit >= total_units {
                break;
            }
            let slot = unit / nb_ff;
            let ff_blk = unit % nb_ff;
            let exp_id = job.top_idx[slot] as usize;
            let g_off = exp_id * gate_exp_bytes + (ff_blk * 256) * gate_row_bytes;
            let u_off = exp_id * up_exp_bytes + (ff_blk * 256) * up_row_bytes;
            // SAFETY: `g_off + g_blk_bytes` is inside `w_gate`, `u_off + u_blk_bytes` inside `w_up`; `act_q8k[unit]` is uniquely owned.
            let (wg, wu, dst) = unsafe {
                (
                    std::slice::from_raw_parts(job.w_gate.add(g_off), g_blk_bytes),
                    std::slice::from_raw_parts(job.w_up.add(u_off), u_blk_bytes),
                    &mut *job.act_q8k.add(unit),
                )
            };
            moe_mixed_gate_up_silu_block256_cpu(
                job.gate_dt,
                job.up_dt,
                wg,
                wu,
                gate_row_bytes,
                up_row_bytes,
                x_q8k,
                dst,
            );
        }

        // Cache-line-isolated lock-free atomic spin barrier between Phase 1 and Phase 2 (~100 ns, ZERO futex!)
        s.phase1_done.0.fetch_add(1, Ordering::AcqRel);
        while s.phase1_done.0.load(Ordering::Acquire) < n_threads {
            std::hint::spin_loop();
        }

        // Phase 2: Dynamic work-stealing over 64-row output chunks (sequential per-expert AVX2+F16C!)
        const CHUNK_ROWS: usize = 64;
        // SAFETY: `w_down` holds `w_down_len` bytes, `act_q8k` holds `k * nb_ff` blocks.
        let (wd, act) = unsafe {
            (
                std::slice::from_raw_parts(job.w_down, job.w_down_len),
                std::slice::from_raw_parts(job.act_q8k, job.k * nb_ff),
            )
        };
        loop {
            let r_beg = s.p2_cursor.0.fetch_add(CHUNK_ROWS, Ordering::Relaxed);
            if r_beg >= job.dim {
                break;
            }
            let r_end = (r_beg + CHUNK_ROWS).min(job.dim);
            // SAFETY: Disjoint `[r_beg..r_end]` slice uniquely claimed via atomic `fetch_add`.
            let out_sl = unsafe { std::slice::from_raw_parts_mut(job.out.add(r_beg), r_end - r_beg) };
            moe_mixed_down_accum_rows_cpu(
                job.down_dt,
                wd,
                down_exp_bytes,
                down_row_bytes,
                act,
                nb_ff,
                &job.top_idx[..job.k],
                &job.top_w[..job.k],
                r_beg,
                out_sl,
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn run_moe_decode(
        &self,
        gate_dt: DType,
        up_dt: DType,
        down_dt: DType,
        w_gate: &[u8],
        w_up: &[u8],
        w_down: &[u8],
        x_q8k: &[BlockQ8K],
        top_idx: &[i32],
        top_w: &[f32],
        exp_ff: usize,
        dim: usize,
        act_q8k: &mut [BlockQ8K],
        out: &mut [f32],
    ) {
        let k = top_idx.len().min(16);
        let mut ti = [0i32; 16];
        let mut tw = [0.0f32; 16];
        ti[..k].copy_from_slice(&top_idx[..k]);
        tw[..k].copy_from_slice(&top_w[..k]);

        let mut job = MoeCpuJob {
            gate_dt,
            up_dt,
            down_dt,
            w_gate: w_gate.as_ptr(),
            w_up: w_up.as_ptr(),
            w_down: w_down.as_ptr(),
            w_down_len: w_down.len(),
            x_q8k: x_q8k.as_ptr(),
            top_idx: ti,
            top_w: tw,
            k,
            exp_ff,
            dim,
            act_q8k: act_q8k.as_mut_ptr(),
            out: out.as_mut_ptr(),
        };

        self.shared.p1_cursor.0.store(0, Ordering::Relaxed);
        self.shared.p2_cursor.0.store(0, Ordering::Relaxed);
        self.shared.phase1_done.0.store(0, Ordering::Relaxed);
        self.shared.done_count.0.store(0, Ordering::Relaxed);
        self.shared.job_ptr.store(&mut job as *mut MoeCpuJob, Ordering::Release);
        // Dekker SeqCst protocol: publish `generation` BEFORE checking `sleeping_workers`!
        self.shared.generation.0.fetch_add(1, Ordering::SeqCst);
        // Zero-mutex fast path when workers are already spinning during active decode!
        if self.shared.sleeping_workers.load(Ordering::SeqCst) > 0 {
            let _g = self.shared.sleep_mtx.lock().expect("moe wake lock");
            self.shared.sleep_cv.notify_all();
        }
        // Main thread participates as Worker 0 (zero idle spin on P-core, L1-hot `x_q8k`!)
        Self::run_fused_phases(&job, &self.shared, self.n_threads);
        while self.shared.done_count.0.load(Ordering::Acquire) < self.n_helpers {
            std::hint::spin_loop();
        }
        self.shared.job_ptr.store(std::ptr::null_mut(), Ordering::Relaxed);
    }
}

impl Drop for CpuMoePool {
    fn drop(&mut self) {
        {
            let _g = self.shared.sleep_mtx.lock().expect("moe shutdown lock");
            self.shared.shutdown.store(true, Ordering::SeqCst);
            self.shared.sleep_cv.notify_all();
        }
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}

// ============================================================================
// Persistent Hybrid-Spin Prefill Pool with Per-Worker `MoeVnniScratch`
// (Eliminates 512 pthread_create/join syscalls & 4,096 scratch allocs per prefill!)
// ============================================================================

#[repr(align(64))]
struct TokLock(AtomicBool);

struct MoePrefillJob {
    gate_dt: DType,
    up_dt: DType,
    down_dt: DType,
    w_gate: *const u8,
    w_up: *const u8,
    w_down: *const u8,
    w_gate_len: usize,
    w_up_len: usize,
    w_down_len: usize,
    h_x: *const f32,
    x_q8k: *mut BlockQ8K,
    h_out: *mut f32,
    active_exps: *const usize,
    active_len: usize,
    exp_off: *const usize,
    flat_toks: *const u32,
    flat_ws: *const f32,
    tok_locks: *const TokLock,
    batch: usize,
    dim: usize,
    exp_ff: usize,
    nb_dim: usize,
    gate_exp_bytes: usize,
    up_exp_bytes: usize,
    down_exp_bytes: usize,
}

// SAFETY: All pointers inside `MoePrefillJob` point to immutable mmap weights or caller-owned buffers
// that remain live for the entire synchronous `run_moe_q4_k_prefill()` call before returning.
unsafe impl Send for MoePrefillJob {}
unsafe impl Sync for MoePrefillJob {}

struct PrefillPoolShared {
    generation: AtomicUsize,
    p1_cursor: AtomicUsize,
    p2_cursor: AtomicUsize,
    phase1_done: AtomicUsize,
    done_count: AtomicUsize,
    sleeping_workers: AtomicUsize,
    shutdown: AtomicBool,
    job_ptr: AtomicPtr<MoePrefillJob>,
    sleep_mtx: Mutex<()>,
    sleep_cv: Condvar,
}

struct CpuPrefillPool {
    n_threads: usize,
    shared: Arc<PrefillPoolShared>,
    handles: Vec<std::thread::JoinHandle<()>>,
}

impl std::fmt::Debug for CpuPrefillPool {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CpuPrefillPool")
            .field("n_threads", &self.n_threads)
            .finish()
    }
}

impl CpuPrefillPool {
    fn new() -> Self {
        let avail = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(16);
        let n_threads = std::env::var("NULKAST_MOE_PREFILL_THREADS")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .filter(|&n| n >= 1)
            .unwrap_or_else(|| avail.clamp(4, 16));
        let shared = Arc::new(PrefillPoolShared {
            generation: AtomicUsize::new(0),
            p1_cursor: AtomicUsize::new(0),
            p2_cursor: AtomicUsize::new(0),
            phase1_done: AtomicUsize::new(0),
            done_count: AtomicUsize::new(0),
            sleeping_workers: AtomicUsize::new(0),
            shutdown: AtomicBool::new(false),
            job_ptr: AtomicPtr::new(std::ptr::null_mut()),
            sleep_mtx: Mutex::new(()),
            sleep_cv: Condvar::new(),
        });
        let mut handles = Vec::with_capacity(n_threads);
        for _tid in 0..n_threads {
            let s = Arc::clone(&shared);
            let nt = n_threads;
            handles.push(std::thread::spawn(move || {
                let mut scratch = MoeVnniScratch::default();
                let mut seen_gen = 0usize;
                loop {
                    let mut spins = 0u32;
                    let mut cur_gen = s.generation.load(Ordering::Acquire);
                    while cur_gen == seen_gen && !s.shutdown.load(Ordering::Relaxed) {
                        if spins < 2_000 {
                            std::hint::spin_loop();
                            spins += 1;
                        } else {
                            let guard = s.sleep_mtx.lock().expect("prefill spin sleep lock");
                            // Dekker SeqCst protocol: publish sleeping intent BEFORE re-checking `generation`!
                            s.sleeping_workers.fetch_add(1, Ordering::SeqCst);
                            if s.generation.load(Ordering::SeqCst) == seen_gen
                                && !s.shutdown.load(Ordering::SeqCst)
                            {
                                drop(s.sleep_cv.wait(guard).expect("prefill spin sleep wait"));
                            }
                            s.sleeping_workers.fetch_sub(1, Ordering::SeqCst);
                            spins = 0;
                        }
                        cur_gen = s.generation.load(Ordering::Acquire);
                    }
                    if s.shutdown.load(Ordering::Acquire) {
                        return;
                    }
                    seen_gen = cur_gen;
                    let jp = s.job_ptr.load(Ordering::Acquire);
                    // SAFETY: Caller keeps `MoePrefillJob` alive until `done_count == nt`.
                    let job = unsafe { &*jp };
                    Self::run_job(job, &s, nt, &mut scratch);
                    s.done_count.fetch_add(1, Ordering::Release);
                }
            }));
        }
        Self {
            n_threads,
            shared,
            handles,
        }
    }

    fn run_job(job: &MoePrefillJob, s: &PrefillPoolShared, n_threads: usize, scratch: &mut MoeVnniScratch) {
        // Phase 1: Parallel `quantize_row_q8_k` over `batch` tokens in 16-token chunks!
        const Q_CHUNK: usize = 16;
        loop {
            let t0 = s.p1_cursor.fetch_add(Q_CHUNK, Ordering::Relaxed);
            if t0 >= job.batch {
                break;
            }
            let t1 = (t0 + Q_CHUNK).min(job.batch);
            for t in t0..t1 {
                // SAFETY: Disjoint token `t` claimed via atomic `fetch_add`.
                let (x_row, q_dst) = unsafe {
                    (
                        std::slice::from_raw_parts(job.h_x.add(t * job.dim), job.dim),
                        std::slice::from_raw_parts_mut(job.x_q8k.add(t * job.nb_dim), job.nb_dim),
                    )
                };
                quantize_row_q8_k(x_row, q_dst);
            }
        }

        // Lock-free spin barrier between quantize & expert GEMM (~100 ns!)
        s.phase1_done.fetch_add(1, Ordering::AcqRel);
        while s.phase1_done.load(Ordering::Acquire) < n_threads {
            std::hint::spin_loop();
        }

        // Phase 2: Dynamic work-stealing over LPT-sorted active experts using persistent `MoeVnniScratch`!
        // SAFETY: All slices are read-only here (`x_q8k` fully populated before `phase1_done` barrier).
        let (x_q8k_all, wg_all, wu_all, wd_all) = unsafe {
            (
                std::slice::from_raw_parts(job.x_q8k as *const BlockQ8K, job.batch * job.nb_dim),
                std::slice::from_raw_parts(job.w_gate, job.w_gate_len),
                std::slice::from_raw_parts(job.w_up, job.w_up_len),
                std::slice::from_raw_parts(job.w_down, job.w_down_len),
            )
        };
        loop {
            let idx = s.p2_cursor.fetch_add(1, Ordering::Relaxed);
            if idx >= job.active_len {
                break;
            }
            // SAFETY: `idx < job.active_len`; `beg..end` are valid CSR bounds into `flat_toks`/`flat_ws`.
            let (e, tids, tws) = unsafe {
                let e = *job.active_exps.add(idx);
                let beg = *job.exp_off.add(e);
                let end = *job.exp_off.add(e + 1);
                (
                    e,
                    std::slice::from_raw_parts(job.flat_toks.add(beg), end - beg),
                    std::slice::from_raw_parts(job.flat_ws.add(beg), end - beg),
                )
            };
            let goff = e * job.gate_exp_bytes;
            let uoff = e * job.up_exp_bytes;
            let doff = e * job.down_exp_bytes;
            moe_mixed_expert_batch_out_cpu(
                job.gate_dt,
                job.up_dt,
                job.down_dt,
                &wg_all[goff..goff + job.gate_exp_bytes],
                &wu_all[uoff..uoff + job.up_exp_bytes],
                &wd_all[doff..doff + job.down_exp_bytes],
                x_q8k_all,
                job.nb_dim,
                tids,
                tws,
                job.exp_ff,
                job.dim,
                scratch,
            );
            for (tk, &tid) in tids.iter().enumerate() {
                let t_idx = tid as usize;
                // SAFETY: `t_idx < job.batch`; per-token spinlock guards disjoint `h_out[t_idx * dim..]`.
                unsafe {
                    let lock = &(*job.tok_locks.add(t_idx)).0;
                    while lock
                        .compare_exchange_weak(false, true, Ordering::Acquire, Ordering::Relaxed)
                        .is_err()
                    {
                        std::hint::spin_loop();
                    }
                    let dst = std::slice::from_raw_parts_mut(job.h_out.add(t_idx * job.dim), job.dim);
                    let src = &scratch.exp_out[tk * job.dim..(tk + 1) * job.dim];
                    for (d, &v) in dst.iter_mut().zip(src.iter()) {
                        *d += v;
                    }
                    lock.store(false, Ordering::Release);
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn run_moe_prefill(
        &self,
        gate_dt: DType,
        up_dt: DType,
        down_dt: DType,
        w_gate: &[u8],
        w_up: &[u8],
        w_down: &[u8],
        h_x: &[f32],
        x_q8k: &mut [BlockQ8K],
        h_out: &mut [f32],
        active_exps: &[usize],
        exp_off: &[usize],
        flat_toks: &[u32],
        flat_ws: &[f32],
        tok_locks: &[TokLock],
        batch: usize,
        dim: usize,
        exp_ff: usize,
    ) {
        let nb_dim = dim / 256;
        let nb_ff = exp_ff / 256;
        let mut job = MoePrefillJob {
            gate_dt,
            up_dt,
            down_dt,
            w_gate: w_gate.as_ptr(),
            w_up: w_up.as_ptr(),
            w_down: w_down.as_ptr(),
            w_gate_len: w_gate.len(),
            w_up_len: w_up.len(),
            w_down_len: w_down.len(),
            h_x: h_x.as_ptr(),
            x_q8k: x_q8k.as_mut_ptr(),
            h_out: h_out.as_mut_ptr(),
            active_exps: active_exps.as_ptr(),
            active_len: active_exps.len(),
            exp_off: exp_off.as_ptr(),
            flat_toks: flat_toks.as_ptr(),
            flat_ws: flat_ws.as_ptr(),
            tok_locks: tok_locks.as_ptr(),
            batch,
            dim,
            exp_ff,
            nb_dim,
            gate_exp_bytes: exp_ff * nb_dim * gate_dt.block_bytes(),
            up_exp_bytes: exp_ff * nb_dim * up_dt.block_bytes(),
            down_exp_bytes: dim * nb_ff * down_dt.block_bytes(),
        };
        self.shared.p1_cursor.store(0, Ordering::Relaxed);
        self.shared.p2_cursor.store(0, Ordering::Relaxed);
        self.shared.phase1_done.store(0, Ordering::Relaxed);
        self.shared.done_count.store(0, Ordering::Relaxed);
        self.shared.job_ptr.store(&mut job as *mut MoePrefillJob, Ordering::Release);
        // Dekker SeqCst protocol: publish `generation` BEFORE checking `sleeping_workers`!
        self.shared.generation.fetch_add(1, Ordering::SeqCst);
        if self.shared.sleeping_workers.load(Ordering::SeqCst) > 0 {
            let _g = self.shared.sleep_mtx.lock().expect("prefill wake lock");
            self.shared.sleep_cv.notify_all();
        }
        while self.shared.done_count.load(Ordering::Acquire) < self.n_threads {
            std::hint::spin_loop();
        }
        self.shared.job_ptr.store(std::ptr::null_mut(), Ordering::Relaxed);
    }
}

impl Drop for CpuPrefillPool {
    fn drop(&mut self) {
        {
            let _g = self.shared.sleep_mtx.lock().expect("prefill shutdown lock");
            self.shared.shutdown.store(true, Ordering::SeqCst);
            self.shared.sleep_cv.notify_all();
        }
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}

// ============================================================================
// Qwen4Exp Architecture Configuration & Device Weight Layout
// ============================================================================

#[derive(Debug, Clone)]
pub(crate) struct Qwen4PleConfig {
    pub layer_idx: usize,
    pub ngram_size: usize,
    pub heads_per_ngram: usize,
    pub n_heads: usize,
    pub head_dim: usize,
    pub conv_kernel: usize,
    pub eos_token_id: u32,
    pub multipliers: Vec<u64>,
    pub head_offsets: Vec<u32>,
    pub head_vocab_sizes: Vec<u32>,
    pub scale: f32,
    pub embd_handle: TensorHandle,
}

#[derive(Debug, Clone)]
pub(crate) struct Qwen4Config {
    pub hc: usize,
    pub hc_lr: usize,
    pub n_expert: usize,
    pub n_expert_used: usize,
    pub exp_ff: usize,
    pub shexp_ff: usize,
    pub expert_weights_scale: f32,
    pub idx_n_head: usize,
    pub idx_head_dim: usize,
    pub idx_top_k: usize,
    pub idx_kpool: usize,
    pub ple: Option<Qwen4PleConfig>,
}

#[derive(Debug, Clone, Copy)]
struct GpuWeight {
    buf: DeviceBuf,
    dtype: DType,
    rows: usize,
    cols: usize,
}

impl GpuWeight {
    fn alloc(gpu: &dyn GpuBackend, tv: &TensorView<'_>) -> Result<Self> {
        let buf = gpu.alloc_weight(tv)?;
        Ok(Self {
            buf,
            dtype: tv.dtype,
            rows: tv.rows(),
            cols: tv.cols(),
        })
    }

    fn alloc_raw(gpu: &dyn GpuBackend, tv: &TensorView<'_>) -> Result<Self> {
        let buf = gpu.alloc_bytes(tv.data.len())?;
        if let Err(e) = gpu.upload_bytes(buf, tv.data) {
            let _ = gpu.free_buf(buf);
            return Err(e);
        }
        Ok(Self {
            buf,
            dtype: tv.dtype,
            rows: tv.rows(),
            cols: tv.cols(),
        })
    }

    fn free(self, gpu: &dyn GpuBackend) {
        if self.buf != DeviceBuf::NULL {
            let _ = gpu.free_buf(self.buf);
        }
    }
}

#[derive(Debug)]
enum HcDownInject {
    Merged(GpuWeight),
    Split { down: GpuWeight, inject: GpuWeight },
}

#[derive(Debug)]
struct HcWeights {
    norm: DeviceBuf, // [hc * dim] f32
    down_inject: HcDownInject,
    up: GpuWeight,   // [hc_lr, hc * dim]
}

#[derive(Debug)]
struct PleLayerWeights {
    key: GpuWeight,        // [ple_dim, hc * dim]
    value: GpuWeight,      // [ple_dim, dim]
    norm_key: DeviceBuf,   // [hc * dim] f32
    norm_query: DeviceBuf, // [hc * dim] f32
    norm_conv: DeviceBuf,  // [hc * dim] f32
    conv1d_bf16: DeviceBuf,// [hc * dim, kern] bf16 raw bytes
}

#[derive(Debug)]
struct QsaAttnWeights {
    wq: GpuWeight,
    wk: GpuWeight,
    wv: GpuWeight,
    wo: GpuWeight,
    q_norm: DeviceBuf,
    k_norm: DeviceBuf,
    idx_q_proj: GpuWeight,
    idx_k_proj: GpuWeight,
    idx_q_norm: DeviceBuf,
    idx_k_norm: DeviceBuf,
}

#[derive(Debug)]
enum GdnProjs {
    Fused {
        qkv_gate: GpuWeight,
        beta_alpha: GpuWeight,
    },
    Split {
        qkv: GpuWeight,
        gate: GpuWeight,
        beta: GpuWeight,
        alpha: GpuWeight,
    },
}

#[derive(Debug)]
struct GdnWeights {
    projs: GdnProjs,
    conv1d: DeviceBuf,
    ssm_a: DeviceBuf,
    ssm_dt_bias: DeviceBuf,
    ssm_norm: DeviceBuf,
    ssm_out: GpuWeight,
}

#[derive(Debug)]
enum Qwen4Mixer {
    QsaAttn(QsaAttnWeights),
    DeltaNet(GdnWeights),
}

#[derive(Debug)]
enum MoeStorage {
    /// Tier-0 VRAM-resident experts (`Q4_K`, `Q5_K`, `Q6_K`, `IQ4_XS`)
    Tier0 {
        gate_dt: DType,
        up_dt: DType,
        down_dt: DType,
        w_gate: DeviceBuf,
        w_up: DeviceBuf,
        w_down: DeviceBuf,
    },
    /// Tier-1 mmap'd Host RAM experts (zero duplicate host allocation!)
    Tier1Host {
        h_gate: TensorHandle,
        h_up: TensorHandle,
        h_down: TensorHandle,
    },
}

#[derive(Debug)]
struct Qwen4Layer {
    ple: Option<PleLayerWeights>,
    hc_attn: HcWeights,
    mixer: Qwen4Mixer,
    hc_ffn: HcWeights,
    router: GpuWeight,       // [dim, n_exp] F32
    moe: MoeStorage,
    shexp_gate_inp: DeviceBuf, // [dim] F32
    shexp_gate: GpuWeight,
    shexp_up: GpuWeight,
    shexp_down: GpuWeight,
}

pub(crate) struct Qwen4ModelWeights {
    pub cfg: Qwen4Config,
    pub stats: GpuTierStats,
    backend: Arc<dyn nk_backend::ComputeBackend>,
    layers: Vec<Qwen4Layer>,
    out_hc_norm: DeviceBuf,
    out_hc_down: GpuWeight,
    out_hc_up: GpuWeight,
    lm_head: GpuWeight,
    cpu_pool: CpuMoePool,
    prefill_pool: Option<CpuPrefillPool>,
}

impl std::fmt::Debug for Qwen4ModelWeights {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Qwen4ModelWeights")
            .field("stats", &self.stats)
            .field("layers", &self.layers.len())
            .finish()
    }
}

impl Drop for Qwen4ModelWeights {
    fn drop(&mut self) {
        let Some(gpu) = self.backend.as_gpu() else {
            return;
        };
        for l in &self.layers {
            if let Some(p) = &l.ple {
                p.key.free(gpu);
                p.value.free(gpu);
                let _ = gpu.free_buf(p.norm_key);
                let _ = gpu.free_buf(p.norm_query);
                let _ = gpu.free_buf(p.norm_conv);
                let _ = gpu.free_buf(p.conv1d_bf16);
            }
            let free_hc = |hc: &HcWeights| {
                let _ = gpu.free_buf(hc.norm);
                match &hc.down_inject {
                    HcDownInject::Merged(w) => w.free(gpu),
                    HcDownInject::Split { down, inject } => {
                        down.free(gpu);
                        inject.free(gpu);
                    }
                }
                hc.up.free(gpu);
            };
            free_hc(&l.hc_attn);
            free_hc(&l.hc_ffn);
            match &l.mixer {
                Qwen4Mixer::QsaAttn(a) => {
                    a.wq.free(gpu);
                    a.wk.free(gpu);
                    a.wv.free(gpu);
                    a.wo.free(gpu);
                    let _ = gpu.free_buf(a.q_norm);
                    let _ = gpu.free_buf(a.k_norm);
                    a.idx_q_proj.free(gpu);
                    a.idx_k_proj.free(gpu);
                    let _ = gpu.free_buf(a.idx_q_norm);
                    let _ = gpu.free_buf(a.idx_k_norm);
                }
                Qwen4Mixer::DeltaNet(g) => {
                    match &g.projs {
                        GdnProjs::Fused { qkv_gate, beta_alpha } => {
                            qkv_gate.free(gpu);
                            beta_alpha.free(gpu);
                        }
                        GdnProjs::Split { qkv, gate, beta, alpha } => {
                            qkv.free(gpu);
                            gate.free(gpu);
                            beta.free(gpu);
                            alpha.free(gpu);
                        }
                    }
                    let _ = gpu.free_buf(g.conv1d);
                    let _ = gpu.free_buf(g.ssm_a);
                    let _ = gpu.free_buf(g.ssm_dt_bias);
                    let _ = gpu.free_buf(g.ssm_norm);
                    g.ssm_out.free(gpu);
                }
            }
            l.router.free(gpu);
            if let MoeStorage::Tier0 { w_gate, w_up, w_down, .. } = l.moe {
                let _ = gpu.free_buf(w_gate);
                let _ = gpu.free_buf(w_up);
                let _ = gpu.free_buf(w_down);
            }
            let _ = gpu.free_buf(l.shexp_gate_inp);
            l.shexp_gate.free(gpu);
            l.shexp_up.free(gpu);
            l.shexp_down.free(gpu);
        }
        let _ = gpu.free_buf(self.out_hc_norm);
        self.out_hc_down.free(gpu);
        self.out_hc_up.free(gpu);
        self.lm_head.free(gpu);
    }
}

/// Hint to the Linux kernel that mmap pages already uploaded to Tier-0 GPU VRAM can be evicted
/// from host RAM page cache immediately so Tier-1 overflow experts have maximum free RAM.
#[cfg(target_os = "linux")]
fn release_mmap_pages(slice: &[u8]) {
    const MADV_DONTNEED: std::ffi::c_int = 4;
    unsafe extern "C" {
        fn madvise(addr: *mut std::ffi::c_void, length: usize, advice: std::ffi::c_int) -> std::ffi::c_int;
    }
    let page = 4096usize;
    let start = slice.as_ptr() as usize;
    let aligned_start = (start + page - 1) & !(page - 1);
    let end = (start + slice.len()) & !(page - 1);
    if end > aligned_start {
        // SAFETY: `aligned_start..end` is a page-aligned subrange of a read-only file-backed mmap.
        // Calling `MADV_DONTNEED` on a clean file-backed mapping only drops page cache entries;
        // future reads fault them back transparently from disk.
        let _ = unsafe { madvise(aligned_start as *mut std::ffi::c_void, end - aligned_start, MADV_DONTNEED) };
    }
}

#[cfg(not(target_os = "linux"))]
fn release_mmap_pages(_slice: &[u8]) {}

impl Qwen4ModelWeights {
    pub fn try_build(model: &TransformerModel) -> Result<Self> {
        let gpu = model
            .backend
            .as_gpu()
            .ok_or_else(|| NkError::Backend("Qwen4Exp currently requires a CUDA GPU backend".into()))?;
        let gguf = &model.gguf;
        let mcfg = &model.config;
        let arch = &mcfg.arch_name;

        let hc = gguf
            .get_u32(&format!("{arch}.hyper_connection.count"))
            .unwrap_or(4) as usize;
        let hc_lr = gguf
            .get_u32(&format!("{arch}.hyper_connection.low_rank"))
            .unwrap_or(256) as usize;
        let n_expert = gguf
            .get_u32(&format!("{arch}.expert_count"))
            .unwrap_or(256) as usize;
        let n_expert_used = gguf
            .get_u32(&format!("{arch}.expert_used_count"))
            .unwrap_or(8) as usize;
        let exp_ff = gguf
            .get_u32(&format!("{arch}.expert_feed_forward_length"))
            .or_else(|| {
                gguf.get_u32_array(&format!("{arch}.expert_feed_forward_length"))
                    .and_then(|v| v.first().copied())
            })
            .unwrap_or(512) as usize;
        let shexp_ff = gguf
            .get_u32(&format!("{arch}.expert_shared_feed_forward_length"))
            .unwrap_or(512) as usize;
        let expert_weights_scale = gguf
            .get_f32(&format!("{arch}.expert_weights_scale"))
            .unwrap_or(0.0);
        let idx_n_head = gguf
            .get_u32(&format!("{arch}.attention.indexer.head_count"))
            .unwrap_or(4) as usize;
        let idx_head_dim = gguf
            .get_u32(&format!("{arch}.attention.indexer.key_length"))
            .unwrap_or(128) as usize;
        let idx_top_k = gguf
            .get_u32(&format!("{arch}.attention.indexer.top_k"))
            .unwrap_or(2048) as usize;
        let idx_kpool = gguf
            .get_u32_array(&format!("{arch}.attention.compress_ratios"))
            .and_then(|v| v.into_iter().find(|&r| r > 0))
            .or_else(|| gguf.get_u32(&format!("{arch}.attention.compress_ratios")))
            .unwrap_or(32) as usize;

        let ple = if let Some(ple_layers) = gguf.get_u32_array(&format!("{arch}.ple.layers")) {
            if let Some(&layer_idx) = ple_layers.first() {
                let ngram_size = gguf.get_u32(&format!("{arch}.ple.ngram_size")).unwrap_or(3) as usize;
                let heads_per_ngram =
                    gguf.get_u32(&format!("{arch}.ple.heads_per_ngram")).unwrap_or(8) as usize;
                let n_heads = (ngram_size - 1) * heads_per_ngram;
                let head_dim = gguf
                    .get_u32(&format!("{arch}.embedding_length_per_layer_input"))
                    .unwrap_or(128) as usize;
                let conv_kernel = gguf.get_u32(&format!("{arch}.ple.conv_kernel")).unwrap_or(4) as usize;
                let eos_token_id = gguf
                    .get_u32(&format!("{arch}.ple.eos_token_id"))
                    .unwrap_or(model.tokenizer.eos_id);
                let multipliers = gguf
                    .get_u64_array(&format!("{arch}.ple.layer_multipliers"))
                    .ok_or_else(|| NkError::Missing(format!("{arch}.ple.layer_multipliers")))?;
                let head_offsets: Vec<u32> = gguf
                    .get_u64_array(&format!("{arch}.ple.head_offsets"))
                    .ok_or_else(|| NkError::Missing(format!("{arch}.ple.head_offsets")))?
                    .into_iter()
                    .map(|v| v as u32)
                    .collect();
                let head_vocab_sizes: Vec<u32> = gguf
                    .get_u64_array(&format!("{arch}.ple.head_vocab_sizes"))
                    .ok_or_else(|| NkError::Missing(format!("{arch}.ple.head_vocab_sizes")))?
                    .into_iter()
                    .map(|v| v as u32)
                    .collect();
                let scale = if gguf.has_tensor("per_layer_token_embd.scale") {
                    read_f32_vec(gguf, "per_layer_token_embd.scale")?
                        .first()
                        .copied()
                        .unwrap_or(1.0)
                } else {
                    1.0
                };
                let embd_handle = gguf.tensor_handle("per_layer_token_embd.weight")?;
                Some(Qwen4PleConfig {
                    layer_idx: layer_idx as usize,
                    ngram_size,
                    heads_per_ngram,
                    n_heads,
                    head_dim,
                    conv_kernel,
                    eos_token_id,
                    multipliers,
                    head_offsets,
                    head_vocab_sizes,
                    scale,
                    embd_handle,
                })
            } else {
                None
            }
        } else {
            None
        };

        let q4_cfg = Qwen4Config {
            hc,
            hc_lr,
            n_expert,
            n_expert_used,
            exp_ff,
            shexp_ff,
            expert_weights_scale,
            idx_n_head,
            idx_head_dim,
            idx_top_k,
            idx_kpool,
            ple,
        };

        let upload_f32_tensor = |name: &str| -> Result<DeviceBuf> {
            let v = read_f32_vec(gguf, name)?;
            let buf = gpu.alloc_f32(v.len())?;
            gpu.upload_f32(buf, &v)?;
            Ok(buf)
        };
        let upload_hc = |prefix: &str| -> Result<HcWeights> {
            let norm = upload_f32_tensor(&format!("{prefix}_norm.weight"))?;
            let down_inject = if gguf.has_tensor(&format!("{prefix}_down_inject.weight")) {
                let tv = gguf.tensor(&format!("{prefix}_down_inject.weight"))?;
                HcDownInject::Merged(GpuWeight::alloc(gpu, &tv)?)
            } else {
                let d_tv = gguf.tensor(&format!("{prefix}_down.weight"))?;
                let i_tv = gguf.tensor(&format!("{prefix}_inject.weight"))?;
                HcDownInject::Split {
                    down: GpuWeight::alloc(gpu, &d_tv)?,
                    inject: GpuWeight::alloc(gpu, &i_tv)?,
                }
            };
            let up_tv = gguf.tensor(&format!("{prefix}_up.weight"))?;
            let up = GpuWeight::alloc(gpu, &up_tv)?;
            Ok(HcWeights {
                norm,
                down_inject,
                up,
            })
        };

        // 1. Upload Output HC + LM Head first
        let out_hc_norm = upload_f32_tensor("output_hc_norm.weight")?;
        let out_hc_down = GpuWeight::alloc(gpu, &gguf.tensor("output_hc_down.weight")?)?;
        let out_hc_up = GpuWeight::alloc(gpu, &gguf.tensor("output_hc_up.weight")?)?;
        let lm_tv = gguf.tensor_from_handle(&model.out_handle);
        let lm_head = GpuWeight::alloc(gpu, &lm_tv)?;
        release_mmap_pages(lm_tv.data);

        // 2. Upload ALL non-expert weights across all 40 layers (~2.0 GiB total) first so VRAM budgeting for MoE is exact!
        let mut dense_parts = Vec::with_capacity(mcfg.n_layers);
        for l in 0..mcfg.n_layers {
            let ple_w = if q4_cfg.ple.as_ref().is_some_and(|p| p.layer_idx == l) {
                let key_tv = gguf.tensor(&format!("blk.{l}.ple_key.weight"))?;
                let val_tv = gguf.tensor(&format!("blk.{l}.ple_value.weight"))?;
                let conv_tv = gguf.tensor(&format!("blk.{l}.ple_conv1d.weight"))?;
                let conv_buf = gpu.alloc_bytes(conv_tv.data.len())?;
                gpu.upload_bytes(conv_buf, conv_tv.data)?;
                Some(PleLayerWeights {
                    key: GpuWeight::alloc(gpu, &key_tv)?,
                    value: GpuWeight::alloc(gpu, &val_tv)?,
                    norm_key: upload_f32_tensor(&format!("blk.{l}.ple_norm_key.weight"))?,
                    norm_query: upload_f32_tensor(&format!("blk.{l}.ple_norm_query.weight"))?,
                    norm_conv: upload_f32_tensor(&format!("blk.{l}.ple_norm_conv.weight"))?,
                    conv1d_bf16: conv_buf,
                })
            } else {
                None
            };

            let hc_attn = upload_hc(&format!("blk.{l}.hc_attn"))?;
            let hc_ffn = upload_hc(&format!("blk.{l}.hc_ffn"))?;

            let mixer = if gguf.has_tensor(&format!("blk.{l}.ssm_out.weight")) {
                let projs = if gguf.has_tensor(&format!("blk.{l}.attn_qkv_gate.weight")) {
                    let qg_tv = gguf.tensor(&format!("blk.{l}.attn_qkv_gate.weight"))?;
                    let ba_tv = gguf.tensor(&format!("blk.{l}.ssm_beta_alpha.weight"))?;
                    let qkv_gate = GpuWeight::alloc(gpu, &qg_tv)?;
                    let beta_alpha = GpuWeight::alloc(gpu, &ba_tv)?;
                    release_mmap_pages(qg_tv.data);
                    GdnProjs::Fused { qkv_gate, beta_alpha }
                } else {
                    GdnProjs::Split {
                        qkv: GpuWeight::alloc(gpu, &gguf.tensor(&format!("blk.{l}.attn_qkv.weight"))?)?,
                        gate: GpuWeight::alloc(gpu, &gguf.tensor(&format!("blk.{l}.attn_gate.weight"))?)?,
                        beta: GpuWeight::alloc(gpu, &gguf.tensor(&format!("blk.{l}.ssm_beta.weight"))?)?,
                        alpha: GpuWeight::alloc(gpu, &gguf.tensor(&format!("blk.{l}.ssm_alpha.weight"))?)?,
                    }
                };
                let out_tv = gguf.tensor(&format!("blk.{l}.ssm_out.weight"))?;
                let ssm_out = GpuWeight::alloc(gpu, &out_tv)?;
                release_mmap_pages(out_tv.data);
                Qwen4Mixer::DeltaNet(GdnWeights {
                    projs,
                    conv1d: upload_f32_tensor(&format!("blk.{l}.ssm_conv1d.weight"))?,
                    ssm_a: upload_f32_tensor(&format!("blk.{l}.ssm_a"))?,
                    ssm_dt_bias: upload_f32_tensor(&format!("blk.{l}.ssm_dt.bias"))?,
                    ssm_norm: upload_f32_tensor(&format!("blk.{l}.ssm_norm.weight"))?,
                    ssm_out,
                })
            } else {
                let wq_tv = gguf.tensor(&format!("blk.{l}.attn_q.weight"))?;
                let wk_tv = gguf.tensor(&format!("blk.{l}.attn_k.weight"))?;
                let wv_tv = gguf.tensor(&format!("blk.{l}.attn_v.weight"))?;
                let wo_tv = gguf.tensor(&format!("blk.{l}.attn_output.weight"))?;
                let wq = GpuWeight::alloc(gpu, &wq_tv)?;
                let wk = GpuWeight::alloc(gpu, &wk_tv)?;
                let wv = GpuWeight::alloc(gpu, &wv_tv)?;
                let wo = GpuWeight::alloc(gpu, &wo_tv)?;
                release_mmap_pages(wq_tv.data);
                release_mmap_pages(wo_tv.data);
                Qwen4Mixer::QsaAttn(QsaAttnWeights {
                    wq,
                    wk,
                    wv,
                    wo,
                    q_norm: upload_f32_tensor(&format!("blk.{l}.attn_q_norm.weight"))?,
                    k_norm: upload_f32_tensor(&format!("blk.{l}.attn_k_norm.weight"))?,
                    idx_q_proj: GpuWeight::alloc(gpu, &gguf.tensor(&format!("blk.{l}.indexer.q_proj.weight"))?)?,
                    idx_k_proj: GpuWeight::alloc(gpu, &gguf.tensor(&format!("blk.{l}.indexer.k_proj.weight"))?)?,
                    idx_q_norm: upload_f32_tensor(&format!("blk.{l}.indexer.q_norm.weight"))?,
                    idx_k_norm: upload_f32_tensor(&format!("blk.{l}.indexer.k_norm.weight"))?,
                })
            };

            let router = GpuWeight::alloc(gpu, &gguf.tensor(&format!("blk.{l}.ffn_gate_inp.weight"))?)?;
            let shexp_gate_inp = upload_f32_tensor(&format!("blk.{l}.ffn_gate_inp_shexp.weight"))?;
            let shexp_gate = GpuWeight::alloc(gpu, &gguf.tensor(&format!("blk.{l}.ffn_gate_shexp.weight"))?)?;
            let shexp_up = GpuWeight::alloc(gpu, &gguf.tensor(&format!("blk.{l}.ffn_up_shexp.weight"))?)?;
            let shexp_down = GpuWeight::alloc(gpu, &gguf.tensor(&format!("blk.{l}.ffn_down_shexp.weight"))?)?;

            dense_parts.push((
                ple_w,
                hc_attn,
                mixer,
                hc_ffn,
                router,
                shexp_gate_inp,
                shexp_gate,
                shexp_up,
                shexp_down,
            ));
        }

        // 3. Auto-budget remaining free VRAM for Tier-0 MoE layers!
        let (free_vram, total_vram) = gpu.vram_info()?;
        let default_reserve_mb = if std::path::Path::new("/dev/dxg").exists()
            && total_vram <= 13usize * 1024 * 1024 * 1024
        {
            1600
        } else {
            960
        };
        let reserve_mb = std::env::var("NULKAST_VRAM_RESERVE_MB")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(default_reserve_mb);
        // Session KV + SSM + QSA + activations scratch estimate (~410 MiB at 16K ctx)
        let n_attn = dense_parts
            .iter()
            .filter(|p| matches!(p.2, Qwen4Mixer::QsaAttn(_)))
            .count();
        let n_gdn = mcfg.n_layers - n_attn;
        let kv_bytes = n_attn * mcfg.max_seq_len * mcfg.n_kv_heads * (mcfg.head_dim * 2 + 8);
        let qsa_bytes = n_attn
            * (mcfg.max_seq_len.min(2048) * q4_cfg.idx_head_dim * 4
                + (mcfg.max_seq_len / q4_cfg.idx_kpool.max(1) + 1) * q4_cfg.idx_head_dim * 4);
        let ssm_bytes = n_gdn
            * (mcfg.ssm_time_step_rank * mcfg.ssm_state_size * mcfg.ssm_state_size * 4
                + mcfg.ssm_conv_kernel * mcfg.ssm_qkv_dim() * 4);
        let act_scratch_est = 160 * 1024 * 1024;
        let session_est = kv_bytes + qsa_bytes + ssm_bytes + act_scratch_est;

        let reserve_bytes = reserve_mb * 1024 * 1024 + session_est;
        let max_t0_override = std::env::var("NULKAST_QWEN4_TIER0_LAYERS")
            .ok()
            .and_then(|s| s.parse::<usize>().ok());

        // Exact per-layer VRAM budgeting for Tier-0 MoE layers (supports mixed-quant Unsloth UD-Q4_K_M:
        // IQ4_XS/Q4_K/Q5_K/Q6_K!). Keeps Tier-0 layers contiguous from layer 0 for full CUDA Graph capture!
        let mut remaining_vram = free_vram.saturating_sub(reserve_bytes);
        let max_t0_layers = max_t0_override.unwrap_or(mcfg.n_layers).min(mcfg.n_layers);

        let mut layers = Vec::with_capacity(mcfg.n_layers);
        let mut tier0_loaded = 0usize;
        let mut tier0_open = true;
        let mut tier1_host_bytes = 0usize;

        for (l, part) in dense_parts.into_iter().enumerate() {
            let (ple, hc_attn, mixer, hc_ffn, router, shexp_gate_inp, shexp_gate, shexp_up, shexp_down) = part;
            let h_gate = gguf.tensor_handle(&format!("blk.{l}.ffn_gate_exps.weight"))?;
            let h_up = gguf.tensor_handle(&format!("blk.{l}.ffn_up_exps.weight"))?;
            let h_down = gguf.tensor_handle(&format!("blk.{l}.ffn_down_exps.weight"))?;
            let layer_bytes = h_gate.byte_len + h_up.byte_len + h_down.byte_len;

            let gpu_supported = gpu.supports_moe_dtypes(h_gate.dtype, h_up.dtype, h_down.dtype);
            let fits_budget = max_t0_override.is_some() || layer_bytes <= remaining_vram;
            let moe = if tier0_open && gpu_supported && tier0_loaded < max_t0_layers && fits_budget {
                let tg = gguf.tensor_from_handle(&h_gate);
                let tu = gguf.tensor_from_handle(&h_up);
                let td = gguf.tensor_from_handle(&h_down);
                match (
                    GpuWeight::alloc_raw(gpu, &tg),
                    GpuWeight::alloc_raw(gpu, &tu),
                    GpuWeight::alloc_raw(gpu, &td),
                ) {
                    (Ok(wg), Ok(wu), Ok(wd)) => {
                        release_mmap_pages(tg.data);
                        release_mmap_pages(tu.data);
                        release_mmap_pages(td.data);
                        tier0_loaded += 1;
                        remaining_vram = remaining_vram.saturating_sub(layer_bytes);
                        MoeStorage::Tier0 {
                            gate_dt: h_gate.dtype,
                            up_dt: h_up.dtype,
                            down_dt: h_down.dtype,
                            w_gate: wg.buf,
                            w_up: wu.buf,
                            w_down: wd.buf,
                        }
                    }
                    (rg, ru, rd) => {
                        if let Ok(w) = rg { w.free(gpu); }
                        if let Ok(w) = ru { w.free(gpu); }
                        if let Ok(w) = rd { w.free(gpu); }
                        tier0_open = false;
                        tier1_host_bytes += layer_bytes;
                        MoeStorage::Tier1Host { h_gate, h_up, h_down }
                    }
                }
            } else {
                tier0_open = false;
                tier1_host_bytes += layer_bytes;
                MoeStorage::Tier1Host { h_gate, h_up, h_down }
            };

            layers.push(Qwen4Layer {
                ple,
                hc_attn,
                mixer,
                hc_ffn,
                router,
                moe,
                shexp_gate_inp,
                shexp_gate,
                shexp_up,
                shexp_down,
            });
        }

        let n_tier1 = mcfg.n_layers - tier0_loaded;
        let (free_after, _) = gpu.vram_info().unwrap_or((0, total_vram));
        let vram_used_mb = total_vram.saturating_sub(free_after) / (1024 * 1024);
        let stats = GpuTierStats {
            kv_format: "Hadamard-Q8_0+QSA",
            vram_total_mb: total_vram / (1024 * 1024),
            vram_free_mb: free_after / (1024 * 1024),
            tier0_layers: tier0_loaded,
            tier1_streamed_layers: n_tier1,
            kv_budget_mb: (kv_bytes + qsa_bytes + ssm_bytes) / (1024 * 1024),
            weights_vram_mb: vram_used_mb,
        };

        let cpu_pool = CpuMoePool::new();
        let prefill_pool = if n_tier1 > 0 { Some(CpuPrefillPool::new()) } else { None };
        eprintln!(
            "[qwen4] loaded {} layers: {tier0_loaded} Tier-0 VRAM + {n_tier1} Tier-1 RAM/CPU ({:.1} GiB host, {} dec / {} pre CPU threads), VRAM {}/{} MiB",
            mcfg.n_layers,
            tier1_host_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            cpu_pool.n_threads,
            prefill_pool.as_ref().map_or(0, |p| p.n_threads),
            stats.weights_vram_mb,
            stats.vram_total_mb
        );

        Ok(Self {
            cfg: q4_cfg,
            stats,
            backend: Arc::clone(&model.backend),
            layers,
            out_hc_norm,
            out_hc_down,
            out_hc_up,
            lm_head,
            cpu_pool,
            prefill_pool,
        })
    }
}

// ============================================================================
// Qwen4Exp Session State (KV + QSA Indexer + DeltaNet + PLE Conv History)
// ============================================================================

struct QsaKvLayerState {
    k_q8: DeviceBuf,
    k_scale: DeviceBuf,
    v_q8: DeviceBuf,
    v_scale: DeviceBuf,
    idx_k_raw: DeviceBuf,
    idx_k_pooled: DeviceBuf,
}

struct GdnLayerState {
    conv_hist: DeviceBuf,
    state: DeviceBuf,
}

enum Qwen4LayerState {
    Qsa(QsaKvLayerState),
    Gdn(GdnLayerState),
}

struct Qwen4QsaSnap {
    k_q8: Vec<u8>,
    k_scale: Vec<f32>,
    v_q8: Vec<u8>,
    v_scale: Vec<f32>,
    idx_k_raw: Vec<f32>,
    idx_k_pooled: Vec<f32>,
}

struct Qwen4Checkpoint {
    tokens: Vec<u32>,
    qsa_layers: Vec<Qwen4QsaSnap>,
    gdn_layers: Vec<(Vec<f32>, Vec<f32>)>,
    ple_conv_hist: Vec<f32>,
}

pub(crate) struct Qwen4SessionState {
    backend: Arc<dyn nk_backend::ComputeBackend>,
    layer_states: Vec<Qwen4LayerState>,
    ple_conv_hist: DeviceBuf,
    ple_conv_hist_len: usize,
    ssm_hist_len: usize,
    ssm_state_len: usize,
    kv_dim: usize,
    n_kv_heads: usize,
    idx_head_dim: usize,
    idx_kpool: usize,
    prev_tokens: Vec<u32>,
    max_seq: usize,
    system_checkpoint: Option<Qwen4Checkpoint>,
    turn_checkpoint: Option<Qwen4Checkpoint>,
    // Reusable activation buffers sized for `MAX_GPU_TILE` tokens
    d_res_hc: DeviceBuf,       // [T, hc * dim]
    d_xn: DeviceBuf,           // [T, hc * dim]
    d_lo_inj: DeviceBuf,       // [T, hc_lr + hc]
    d_lo: DeviceBuf,           // [T, hc_lr]
    d_inj_attn: DeviceBuf,     // [T, hc]
    d_inj_ffn: DeviceBuf,      // [T, hc]
    d_gate_hc: DeviceBuf,      // [T, hc * dim]
    d_cur: DeviceBuf,          // [T, dim]
    d_block_out: DeviceBuf,    // [T, dim]
    // Attention & QSA buffers
    d_q_raw: DeviceBuf,        // [T, 2 * q_dim]
    d_q: DeviceBuf,            // [T, q_dim]
    d_q_gate: DeviceBuf,       // [T, q_dim]
    d_k: DeviceBuf,            // [T, kv_dim]
    d_v: DeviceBuf,            // [T, kv_dim]
    d_attn_out: DeviceBuf,     // [T, q_dim]
    d_idx_q: DeviceBuf,        // [T, idx_n_head * idx_head_dim]
    d_idx_k: DeviceBuf,        // [T, idx_head_dim]
    // DeltaNet buffers
    d_ssm_qkv_gate: DeviceBuf, // [T, qkv_dim + inner_size]
    d_ssm_ba: DeviceBuf,       // [T, 2 * n_v_heads]
    d_ssm_conv: DeviceBuf,     // [T, qkv_dim]
    d_ssm_out: DeviceBuf,      // [T, inner_size]
    // PLE buffers
    d_ple_emb: DeviceBuf,      // [T, ple_n_heads * ple_head_dim]
    d_ple_key: DeviceBuf,      // [T, hc * dim]
    d_ple_val: DeviceBuf,      // [T, dim]
    d_ple_gated: DeviceBuf,    // [T, hc * dim]
    d_ple_conv_in: DeviceBuf,  // [T, hc * dim]
    // MoE + Shared Expert + Logits buffers
    d_router_logits: DeviceBuf,// [T, n_exp]
    d_top_idx: DeviceBuf,      // [T, k] i32
    d_top_w: DeviceBuf,        // [T, k] f32
    d_shexp_gate: DeviceBuf,   // [T, shexp_ff]
    d_shexp_up: DeviceBuf,     // [T, shexp_ff]
    d_shexp_out: DeviceBuf,    // [T, dim]
    d_logits: DeviceBuf,       // [vocab_size]
    // Host scratch for decode CPU MoE & PLE
    h_ple_emb: Vec<f32>,
    h_handoff_bytes: Vec<u8>,
    h_x_decode: Vec<f32>,
    h_x_q8k: Vec<BlockQ8K>,
    h_act_q8k: Vec<BlockQ8K>,
    h_moe_out: Vec<f32>,
    h_top_w: Vec<f32>,
    // Reusable host scratch for Tier-1 CPU expert-grouped prefill (avoids per-layer mmap/page-faults!)
    h_pre_x: Vec<f32>,
    h_pre_ti_bytes: Vec<u8>,
    h_pre_tw: Vec<f32>,
    h_pre_x_q8k: Vec<BlockQ8K>,
    h_pre_out: Vec<f32>,
    h_pre_tok_locks: Vec<TokLock>,
    // Captured CUDA Graphs for single-token decode (33 cuGraphLaunch calls instead of ~560 kernel launches!)
    graph_captured: bool,
    graph_is_greedy: bool,
    graph_is_sparse: bool,
    graph_first_t1: Option<usize>,
    head_prefix_graph: Option<GpuGraph>,
    t1_shexp_graphs: Vec<GpuGraph>,
    t1_bridge_graphs: Vec<GpuGraph>,
    tail_graph: Option<GpuGraph>,
}

impl std::fmt::Debug for Qwen4SessionState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Qwen4SessionState")
            .field("max_seq", &self.max_seq)
            .field("prev_tokens", &self.prev_tokens.len())
            .finish()
    }
}

impl Qwen4SessionState {
    fn destroy_graphs(&mut self) {
        if let Some(gpu) = self.backend.as_gpu() {
            if let Some(g) = self.head_prefix_graph.take() {
                let _ = gpu.graph_destroy(g);
            }
            for g in self.t1_shexp_graphs.drain(..) {
                let _ = gpu.graph_destroy(g);
            }
            for g in self.t1_bridge_graphs.drain(..) {
                let _ = gpu.graph_destroy(g);
            }
            if let Some(g) = self.tail_graph.take() {
                let _ = gpu.graph_destroy(g);
            }
        }
        self.graph_captured = false;
        self.graph_first_t1 = None;
    }
}

impl Drop for Qwen4SessionState {
    fn drop(&mut self) {
        self.destroy_graphs();
        let Some(gpu) = self.backend.as_gpu() else {
            return;
        };
        for st in &self.layer_states {
            match st {
                Qwen4LayerState::Qsa(q) => {
                    let _ = gpu.free_buf(q.k_q8);
                    let _ = gpu.free_buf(q.k_scale);
                    let _ = gpu.free_buf(q.v_q8);
                    let _ = gpu.free_buf(q.v_scale);
                    let _ = gpu.free_buf(q.idx_k_raw);
                    let _ = gpu.free_buf(q.idx_k_pooled);
                }
                Qwen4LayerState::Gdn(g) => {
                    let _ = gpu.free_buf(g.conv_hist);
                    let _ = gpu.free_buf(g.state);
                }
            }
        }
        for b in [
            self.ple_conv_hist,
            self.d_res_hc,
            self.d_lo_inj,
            self.d_lo,
            self.d_inj_attn,
            self.d_inj_ffn,
            self.d_gate_hc,
            self.d_cur,
            self.d_block_out,
            self.d_ssm_qkv_gate,
            self.d_ssm_ba,
            self.d_ssm_conv,
            self.d_ssm_out,
            self.d_ple_emb,
            self.d_top_idx,
            self.d_top_w,
            self.d_logits,
        ] {
            let _ = gpu.free_buf(b);
        }
    }
}

impl Qwen4SessionState {
    pub fn try_new(model: &TransformerModel) -> Option<Self> {
        let qw = model.qwen4_weights.as_ref()?;
        let gpu = model.backend.as_gpu()?;
        let mcfg = &model.config;
        let qcfg = &qw.cfg;

        let max_seq = mcfg.max_seq_len;
        let kv_dim = mcfg.n_kv_heads * mcfg.head_dim;
        let q_dim = mcfg.n_heads * mcfg.head_dim;
        let hc_dim = qcfg.hc * mcfg.dim;
        let ssm_qkv_dim = mcfg.ssm_qkv_dim();
        let ssm_hist_len = mcfg.ssm_conv_kernel.saturating_sub(1) * ssm_qkv_dim;
        let ssm_state_len = mcfg.ssm_time_step_rank * mcfg.ssm_state_size * mcfg.ssm_state_size;
        let max_pools = max_seq / qcfg.idx_kpool.max(1) + 1;

        let mut layer_states = Vec::with_capacity(qw.layers.len());
        for l in &qw.layers {
            match l.mixer {
                Qwen4Mixer::QsaAttn(_) => {
                    layer_states.push(Qwen4LayerState::Qsa(QsaKvLayerState {
                        k_q8: gpu.alloc_bytes(max_seq * kv_dim).ok()?,
                        k_scale: gpu.alloc_f32(max_seq * mcfg.n_kv_heads).ok()?,
                        v_q8: gpu.alloc_bytes(max_seq * kv_dim).ok()?,
                        v_scale: gpu.alloc_f32(max_seq * mcfg.n_kv_heads).ok()?,
                        idx_k_raw: gpu.alloc_f32(2048 * qcfg.idx_head_dim).ok()?,
                        idx_k_pooled: gpu.alloc_f32(max_pools * qcfg.idx_head_dim).ok()?,
                    }));
                }
                Qwen4Mixer::DeltaNet(_) => {
                    layer_states.push(Qwen4LayerState::Gdn(GdnLayerState {
                        conv_hist: gpu.alloc_f32(ssm_hist_len).ok()?,
                        state: gpu.alloc_f32(ssm_state_len).ok()?,
                    }));
                }
            }
        }

        let ple_conv_hist_len = qcfg
            .ple
            .as_ref()
            .map(|p| (p.conv_kernel.saturating_sub(1)) * p.ngram_size * hc_dim)
            .unwrap_or(0);
        let ple_conv_hist = if ple_conv_hist_len > 0 {
            gpu.alloc_f32(ple_conv_hist_len).ok()?
        } else {
            DeviceBuf::NULL
        };
        let ple_emb_dim = qcfg.ple.as_ref().map(|p| p.n_heads * p.head_dim).unwrap_or(0);
        let t = QWEN4_PREFILL_TILE;
        let has_tier1 = qw.stats.tier1_streamed_layers > 0;

        // Alias strictly disjoint buffers (PLE vs HC vs Mixer vs MoE shared-expert) to save ~155 MiB VRAM at T=1024!
        let align64 = |n: usize| (n + 63) & !63;
        let router_elems = align64(t * qcfg.n_expert);
        let shexp_ff_elems = align64(t * qcfg.shexp_ff);
        let shexp_out_elems = align64(t * mcfg.dim);
        let moe_pack_elems = router_elems + shexp_ff_elems * 2 + shexp_out_elems;
        let big_scratch_elems = (t * (ssm_qkv_dim + mcfg.ssm_inner_size))
            .max(t * q_dim * 2)
            .max(t * hc_dim)
            .max(moe_pack_elems);
        let d_ssm_qkv_gate = gpu.alloc_f32(big_scratch_elems).ok()?;
        let d_xn = d_ssm_qkv_gate;
        let d_router_logits = d_ssm_qkv_gate;
        let d_shexp_gate = d_ssm_qkv_gate.offset_f32(router_elems);
        let d_shexp_up = d_ssm_qkv_gate.offset_f32(router_elems + shexp_ff_elems);
        let d_shexp_out = d_ssm_qkv_gate.offset_f32(router_elems + shexp_ff_elems * 2);

        // Alias QsaAttn-only buffers (`d_q_gate`, `d_k`, `d_v`, `d_idx_q`, `d_idx_k`) inside `d_gate_hc` (-22.5 MiB!)
        let qg_elems = align64(t * q_dim);
        let kv_elems = align64(t * kv_dim);
        let idxq_elems = align64(t * qcfg.idx_n_head * qcfg.idx_head_dim);
        let idxk_elems = align64(t * qcfg.idx_head_dim);
        let qsa_pack_elems = qg_elems + kv_elems * 2 + idxq_elems + idxk_elems;
        let d_gate_hc = gpu.alloc_f32((t * hc_dim).max(qsa_pack_elems)).ok()?;
        let d_q_gate = d_gate_hc;
        let d_k = d_gate_hc.offset_f32(qg_elems);
        let d_v = d_gate_hc.offset_f32(qg_elems + kv_elems);
        let d_idx_q = d_gate_hc.offset_f32(qg_elems + kv_elems * 2);
        let d_idx_k = d_gate_hc.offset_f32(qg_elems + kv_elems * 2 + idxq_elems);

        let d_block_out = gpu.alloc_f32(t * mcfg.dim).ok()?;
        let d_ssm_conv = gpu.alloc_f32(t * ssm_qkv_dim.max(q_dim).max(hc_dim)).ok()?;
        let d_ssm_out = gpu.alloc_f32(t * mcfg.ssm_inner_size.max(q_dim)).ok()?;

        Some(Self {
            backend: Arc::clone(&model.backend),
            layer_states,
            ple_conv_hist,
            ple_conv_hist_len,
            ssm_hist_len,
            ssm_state_len,
            kv_dim,
            n_kv_heads: mcfg.n_kv_heads,
            idx_head_dim: qcfg.idx_head_dim,
            idx_kpool: qcfg.idx_kpool,
            prev_tokens: Vec::with_capacity(max_seq),
            max_seq,
            system_checkpoint: None,
            turn_checkpoint: None,
            d_res_hc: gpu.alloc_f32(t * hc_dim).ok()?,
            d_xn,
            d_lo_inj: gpu.alloc_f32(t * (qcfg.hc_lr + qcfg.hc)).ok()?,
            d_lo: gpu.alloc_f32(t * qcfg.hc_lr).ok()?,
            d_inj_attn: gpu.alloc_f32(t * qcfg.hc).ok()?,
            d_inj_ffn: gpu.alloc_f32(t * qcfg.hc).ok()?,
            d_gate_hc,
            d_cur: gpu.alloc_f32(t * mcfg.dim + 64).ok()?,
            d_block_out,
            d_q_raw: d_ssm_qkv_gate,
            d_q: d_ssm_conv,
            d_q_gate,
            d_k,
            d_v,
            d_attn_out: d_ssm_out,
            d_idx_q,
            d_idx_k,
            d_ssm_qkv_gate,
            d_ssm_ba: gpu.alloc_f32(t * mcfg.ssm_time_step_rank * 2).ok()?,
            d_ssm_conv,
            d_ssm_out,
            d_ple_emb: if ple_emb_dim > 0 { gpu.alloc_f32(t * ple_emb_dim).ok()? } else { DeviceBuf::NULL },
            d_ple_key: d_xn,
            d_ple_val: d_block_out,
            d_ple_gated: d_gate_hc,
            d_ple_conv_in: d_ssm_conv,
            d_router_logits,
            d_top_idx: gpu.alloc_bytes(t * qcfg.n_expert_used * 4).ok()?,
            d_top_w: gpu.alloc_f32(t * qcfg.n_expert_used).ok()?,
            d_shexp_gate,
            d_shexp_up,
            d_shexp_out,
            d_logits: gpu.alloc_f32(mcfg.vocab_size).ok()?,
            h_ple_emb: vec![0.0f32; t * ple_emb_dim],
            h_handoff_bytes: vec![0u8; (mcfg.dim + qcfg.n_expert_used * 2) * 4],
            h_x_decode: vec![0.0f32; mcfg.dim],
            h_x_q8k: vec![BlockQ8K::default(); mcfg.dim / 256],
            h_act_q8k: vec![BlockQ8K::default(); qcfg.n_expert_used * (qcfg.exp_ff / 256)],
            h_moe_out: vec![0.0f32; mcfg.dim],
            h_top_w: vec![0.0f32; qcfg.n_expert_used],
            h_pre_x: if has_tier1 { vec![0.0f32; t * mcfg.dim] } else { Vec::new() },
            h_pre_ti_bytes: if has_tier1 { vec![0u8; t * qcfg.n_expert_used * 4] } else { Vec::new() },
            h_pre_tw: if has_tier1 { vec![0.0f32; t * qcfg.n_expert_used] } else { Vec::new() },
            h_pre_x_q8k: if has_tier1 {
                vec![BlockQ8K::default(); t * (mcfg.dim / 256)]
            } else {
                Vec::new()
            },
            h_pre_out: if has_tier1 { vec![0.0f32; t * mcfg.dim] } else { Vec::new() },
            h_pre_tok_locks: if has_tier1 {
                (0..t).map(|_| TokLock(AtomicBool::new(false))).collect()
            } else {
                Vec::new()
            },
            graph_captured: false,
            graph_is_greedy: false,
            graph_is_sparse: false,
            graph_first_t1: None,
            head_prefix_graph: None,
            t1_shexp_graphs: Vec::new(),
            t1_bridge_graphs: Vec::new(),
            tail_graph: None,
        })
    }

    pub fn clear(&mut self) -> Result<()> {
        let Some(gpu) = self.backend.as_gpu() else {
            return Ok(());
        };
        for st in &self.layer_states {
            if let Qwen4LayerState::Gdn(g) = st {
                gpu.zero_f32(g.conv_hist, self.ssm_hist_len)?;
                gpu.zero_f32(g.state, self.ssm_state_len)?;
            }
        }
        if self.ple_conv_hist != DeviceBuf::NULL && self.ple_conv_hist_len > 0 {
            gpu.zero_f32(self.ple_conv_hist, self.ple_conv_hist_len)?;
        }
        self.prev_tokens.clear();
        Ok(())
    }

    /// Snapshot KV + QSA + DeltaNet SSM + PLE state into host RAM (zero extra VRAM!).
    fn capture_checkpoint(&self, tokens: &[u32]) -> Result<Option<Qwen4Checkpoint>> {
        let Some(gpu) = self.backend.as_gpu() else {
            return Ok(None);
        };
        let kv_len = tokens.len();
        let n_pools = kv_len.checked_div(self.idx_kpool).unwrap_or(0);
        let raw_rows = kv_len.min(2048);
        let mut qsa_layers = Vec::new();
        let mut gdn_layers = Vec::new();
        for st in &self.layer_states {
            match st {
                Qwen4LayerState::Qsa(q) => {
                    let mut k_q8 = vec![0u8; kv_len * self.kv_dim];
                    let mut k_scale = vec![0.0f32; kv_len * self.n_kv_heads];
                    let mut v_q8 = vec![0u8; kv_len * self.kv_dim];
                    let mut v_scale = vec![0.0f32; kv_len * self.n_kv_heads];
                    let mut idx_k_raw = vec![0.0f32; raw_rows * self.idx_head_dim];
                    let mut idx_k_pooled = vec![0.0f32; n_pools * self.idx_head_dim];
                    if kv_len > 0 {
                        gpu.download_bytes(q.k_q8, &mut k_q8)?;
                        gpu.download_f32(q.k_scale, &mut k_scale)?;
                        gpu.download_bytes(q.v_q8, &mut v_q8)?;
                        gpu.download_f32(q.v_scale, &mut v_scale)?;
                        gpu.download_f32(q.idx_k_raw, &mut idx_k_raw)?;
                    }
                    if n_pools > 0 {
                        gpu.download_f32(q.idx_k_pooled, &mut idx_k_pooled)?;
                    }
                    qsa_layers.push(Qwen4QsaSnap {
                        k_q8,
                        k_scale,
                        v_q8,
                        v_scale,
                        idx_k_raw,
                        idx_k_pooled,
                    });
                }
                Qwen4LayerState::Gdn(g) => {
                    let mut conv_hist = vec![0.0f32; self.ssm_hist_len];
                    let mut state = vec![0.0f32; self.ssm_state_len];
                    gpu.download_f32(g.conv_hist, &mut conv_hist)?;
                    gpu.download_f32(g.state, &mut state)?;
                    gdn_layers.push((conv_hist, state));
                }
            }
        }
        let mut ple_conv_hist = vec![0.0f32; self.ple_conv_hist_len];
        if self.ple_conv_hist != DeviceBuf::NULL && self.ple_conv_hist_len > 0 {
            gpu.download_f32(self.ple_conv_hist, &mut ple_conv_hist)?;
        }
        Ok(Some(Qwen4Checkpoint {
            tokens: tokens.to_vec(),
            qsa_layers,
            gdn_layers,
            ple_conv_hist,
        }))
    }

    fn save_checkpoint(&mut self, tokens: &[u32]) -> Result<()> {
        if let Some(ckpt) = self.capture_checkpoint(tokens)? {
            self.system_checkpoint = Some(ckpt);
        }
        Ok(())
    }

    fn save_turn_checkpoint(&mut self, tokens: &[u32]) -> Result<()> {
        if let Some(ckpt) = self.capture_checkpoint(tokens)? {
            self.turn_checkpoint = Some(ckpt);
        }
        Ok(())
    }

    fn restore_from_snapshot(
        backend: &dyn nk_backend::ComputeBackend,
        layer_states: &[Qwen4LayerState],
        ple_conv_hist: DeviceBuf,
        prev_tokens: &mut Vec<u32>,
        snap: &Qwen4Checkpoint,
    ) -> Result<usize> {
        let Some(gpu) = backend.as_gpu() else {
            return Ok(0);
        };
        let mut qi = 0usize;
        let mut gi = 0usize;
        for st in layer_states {
            match st {
                Qwen4LayerState::Qsa(q) => {
                    let s = &snap.qsa_layers[qi];
                    qi += 1;
                    if !s.k_q8.is_empty() {
                        gpu.upload_bytes(q.k_q8, &s.k_q8)?;
                        gpu.upload_f32(q.k_scale, &s.k_scale)?;
                        gpu.upload_bytes(q.v_q8, &s.v_q8)?;
                        gpu.upload_f32(q.v_scale, &s.v_scale)?;
                        gpu.upload_f32(q.idx_k_raw, &s.idx_k_raw)?;
                    }
                    if !s.idx_k_pooled.is_empty() {
                        gpu.upload_f32(q.idx_k_pooled, &s.idx_k_pooled)?;
                    }
                }
                Qwen4LayerState::Gdn(g) => {
                    let (ch, ss) = &snap.gdn_layers[gi];
                    gi += 1;
                    gpu.upload_f32(g.conv_hist, ch)?;
                    gpu.upload_f32(g.state, ss)?;
                }
            }
        }
        if ple_conv_hist != DeviceBuf::NULL && !snap.ple_conv_hist.is_empty() {
            gpu.upload_f32(ple_conv_hist, &snap.ple_conv_hist)?;
        }
        *prev_tokens = snap.tokens.clone();
        Ok(snap.tokens.len())
    }

    /// Restore host-RAM system checkpoint back into GPU VRAM (returns restored token count).
    fn restore_checkpoint(&mut self) -> Result<usize> {
        let Some(snap) = self.system_checkpoint.as_ref() else {
            return Ok(0);
        };
        Self::restore_from_snapshot(
            self.backend.as_ref(),
            &self.layer_states,
            self.ple_conv_hist,
            &mut self.prev_tokens,
            snap,
        )
    }

    /// Restore host-RAM pre-decode turn checkpoint back into GPU VRAM (returns restored token count).
    fn restore_turn_checkpoint(&mut self) -> Result<usize> {
        let Some(snap) = self.turn_checkpoint.as_ref() else {
            return Ok(0);
        };
        Self::restore_from_snapshot(
            self.backend.as_ref(),
            &self.layer_states,
            self.ple_conv_hist,
            &mut self.prev_tokens,
            snap,
        )
    }
}

// ============================================================================
// Forward Pass & Generation Loop
// ============================================================================

#[allow(clippy::too_many_arguments)]
fn run_hc_mix(
    gpu: &dyn GpuBackend,
    hc: &HcWeights,
    res_hc: DeviceBuf,
    d_xn: DeviceBuf,
    d_lo_inj: DeviceBuf,
    d_lo: DeviceBuf,
    d_inj: DeviceBuf,
    d_gate_hc: DeviceBuf,
    d_out: DeviceBuf,
    batch: usize,
    hc_mult: usize,
    hc_lr: usize,
    dim: usize,
    eps: f32,
) -> Result<()> {
    gpu.gpu_hc_grouped_rmsnorm(res_hc, hc.norm, d_xn, batch, hc_mult, dim, eps)?;
    match &hc.down_inject {
        HcDownInject::Merged(w) => {
            gpu.gpu_matvec_raw(w.buf, w.dtype, w.rows, w.cols, d_xn, d_lo_inj, batch)?;
            gpu.gpu_hc_scale_silu_split(d_lo_inj, d_lo, Some(d_inj), batch, hc_lr, hc_mult)?;
        }
        HcDownInject::Split { down, inject } => {
            gpu.gpu_matvec_raw(down.buf, down.dtype, down.rows, down.cols, d_xn, d_lo_inj, batch)?;
            gpu.gpu_hc_scale_silu_split(d_lo_inj, d_lo, None, batch, hc_lr, hc_mult)?;
            gpu.gpu_matvec_raw(inject.buf, inject.dtype, inject.rows, inject.cols, d_xn, d_inj, batch)?;
            // Scale inject by 1/hc using a quick split-free path (handled by scale_silu_split with hc_lr=0!)
            gpu.gpu_hc_scale_silu_split(d_inj, d_lo_inj, Some(d_inj), batch, 0, hc_mult)?;
        }
    }
    if batch == 1
        && hc.up.dtype == DType::BF16
        && gpu.gpu_hc_up_pre_gated_bf16_m1(hc.up.buf, d_lo, d_xn, d_out, hc_mult, dim, hc_lr)?
    {
        return Ok(());
    }
    gpu.gpu_matvec_raw(hc.up.buf, hc.up.dtype, hc.up.rows, hc.up.cols, d_lo, d_gate_hc, batch)?;
    gpu.gpu_hc_pre_gated(d_xn, d_gate_hc, d_out, batch, hc_mult, dim)
}

#[cfg(target_os = "linux")]
fn prefetch_mmap_row(slice: &[u8]) {
    const MADV_WILLNEED: std::ffi::c_int = 3;
    unsafe extern "C" {
        fn madvise(addr: *mut std::ffi::c_void, length: usize, advice: std::ffi::c_int) -> std::ffi::c_int;
    }
    let page = 4096usize;
    let start = slice.as_ptr() as usize;
    let aligned = start & !(page - 1);
    let end = (start + slice.len() + page - 1) & !(page - 1);
    // SAFETY: `aligned..end` is the page-aligned span covering a valid file-backed mmap row.
    // `MADV_WILLNEED` is a pure read-ahead hint that issues parallel NVMe I/O at full queue depth.
    let _ = unsafe { madvise(aligned as *mut std::ffi::c_void, end - aligned, MADV_WILLNEED) };
}

#[cfg(not(target_os = "linux"))]
fn prefetch_mmap_row(_slice: &[u8]) {}

/// Compute PLE / Engram n-gram hash rows, issue parallel `MADV_WILLNEED` read-ahead across all rows,
/// and dequantize `IQ4_NL` rows directly from zero-copy mmap.
fn gather_ple_embeddings(
    gguf: &GgufFile,
    ple: &Qwen4PleConfig,
    prev_tokens: &[u32],
    new_tokens: &[u32],
    out: &mut [f32],
) -> Result<()> {
    let tv = gguf.tensor_from_handle(&ple.embd_handle);
    let row_bytes = tv.row_bytes()?;
    let eos = ple.eos_token_id as u64;
    let ngram = ple.ngram_size;
    let per_gram = ple.heads_per_ngram;
    let n_heads = ple.n_heads;
    let hdim = ple.head_dim;
    let ple_dim = n_heads * hdim;
    let prev_len = prev_tokens.len();

    // 1. Compute all row indices first & issue parallel NVMe read-ahead (`MADV_WILLNEED`)!
    let mut rows = Vec::with_capacity(new_tokens.len() * n_heads);
    for (i, &tok) in new_tokens.iter().enumerate() {
        let mut ctx = [eos; 8];
        ctx[0] = tok as u64;
        let mut cut = false;
        for s in 1..ngram {
            let pred = if cut {
                None
            } else if i >= s {
                Some(new_tokens[i - s])
            } else {
                let back = s - i;
                if prev_len >= back {
                    Some(prev_tokens[prev_len - back])
                } else {
                    None
                }
            };
            match pred {
                Some(pt) if (pt as u64) != eos => ctx[s] = pt as u64,
                _ => {
                    cut = true;
                    ctx[s] = eos;
                }
            }
        }
        for n in 2..=ngram {
            let mut mixed = ctx[0].wrapping_mul(ple.multipliers[0]);
            for j in 1..n {
                mixed ^= ctx[j].wrapping_mul(ple.multipliers[j]);
            }
            let base = (n - 2) * per_gram;
            for g in 0..per_gram {
                let h_i = base + g;
                let row = ((mixed % (ple.head_vocab_sizes[h_i] as u64)) as usize)
                    + (ple.head_offsets[h_i] as usize);
                rows.push(row);
                prefetch_mmap_row(&tv.data[row * row_bytes..(row + 1) * row_bytes]);
            }
        }
    }

    // 2. Dequantize all prefetched `IQ4_NL` rows into `out`
    for i in 0..new_tokens.len() {
        let tok_out = &mut out[i * ple_dim..(i + 1) * ple_dim];
        for h_i in 0..n_heads {
            let row = rows[i * n_heads + h_i];
            let src = &tv.data[row * row_bytes..(row + 1) * row_bytes];
            let dst = &mut tok_out[h_i * hdim..(h_i + 1) * hdim];
            dequantize_row(tv.dtype, src, dst)?;
            if (ple.scale - 1.0).abs() > 1e-6 {
                for v in dst.iter_mut() {
                    *v *= ple.scale;
                }
            }
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_layer_pre_moe_m1(
    gpu: &dyn GpuBackend,
    mcfg: &crate::ModelConfig,
    qcfg: &Qwen4Config,
    layer: &Qwen4Layer,
    l_state: &Qwen4LayerState,
    st: &Qwen4SessionState,
    start_pos: usize,
    use_sparse_qsa: bool,
    pack_t1_handoff: bool,
) -> Result<()> {
    let dim = mcfg.dim;
    let hc = qcfg.hc;
    let hc_dim = hc * dim;
    let ssm_qkv_dim = mcfg.ssm_qkv_dim();
    let ssm_qkv_gate_dim = ssm_qkv_dim + mcfg.ssm_inner_size;

    if let (Some(ple_w), Some(ple_cfg)) = (&layer.ple, &qcfg.ple) {
        gpu.gpu_matvec_raw(
            ple_w.key.buf,
            ple_w.key.dtype,
            ple_w.key.rows,
            ple_w.key.cols,
            st.d_ple_emb,
            st.d_ple_key,
            1,
        )?;
        gpu.gpu_matvec_raw(
            ple_w.value.buf,
            ple_w.value.dtype,
            ple_w.value.rows,
            ple_w.value.cols,
            st.d_ple_emb,
            st.d_ple_val,
            1,
        )?;
        gpu.gpu_ple_gate_value_norm(
            st.d_ple_key,
            st.d_res_hc,
            st.d_ple_val,
            ple_w.norm_key,
            ple_w.norm_query,
            ple_w.norm_conv,
            st.d_ple_gated,
            st.d_ple_conv_in,
            1,
            hc,
            dim,
            mcfg.rms_eps,
        )?;
        gpu.gpu_ple_dilated_conv_silu_add(
            st.d_ple_conv_in,
            st.d_ple_gated,
            ple_w.conv1d_bf16,
            st.ple_conv_hist,
            st.d_res_hc,
            1,
            hc_dim,
            ple_cfg.conv_kernel,
            ple_cfg.ngram_size,
        )?;
    }

    run_hc_mix(
        gpu,
        &layer.hc_attn,
        st.d_res_hc,
        st.d_xn,
        st.d_lo_inj,
        st.d_lo,
        st.d_inj_attn,
        st.d_gate_hc,
        st.d_cur,
        1,
        hc,
        qcfg.hc_lr,
        dim,
        mcfg.rms_eps,
    )?;

    match (&layer.mixer, l_state) {
        (Qwen4Mixer::QsaAttn(att), Qwen4LayerState::Qsa(kv_st)) => {
            gpu.gpu_matvec_raw(
                att.idx_k_proj.buf,
                att.idx_k_proj.dtype,
                att.idx_k_proj.rows,
                att.idx_k_proj.cols,
                st.d_cur,
                st.d_idx_k,
                1,
            )?;
            gpu.gpu_qsa_kpool_append(
                st.d_idx_k,
                kv_st.idx_k_raw,
                kv_st.idx_k_pooled,
                att.idx_k_norm,
                start_pos,
                1,
                qcfg.idx_head_dim,
                qcfg.idx_kpool,
                mcfg.rot_dim,
                mcfg.rope_freq_base,
                mcfg.rms_eps,
            )?;
            if use_sparse_qsa {
                gpu.gpu_matvec_raw(
                    att.idx_q_proj.buf,
                    att.idx_q_proj.dtype,
                    att.idx_q_proj.rows,
                    att.idx_q_proj.cols,
                    st.d_cur,
                    st.d_idx_q,
                    1,
                )?;
                gpu.gpu_qk_norm(st.d_idx_q, att.idx_q_norm, qcfg.idx_n_head, qcfg.idx_head_dim, mcfg.rms_eps)?;
                gpu.gpu_rope(
                    st.d_idx_q,
                    1,
                    RopeParams {
                        n_heads: qcfg.idx_n_head,
                        head_dim: qcfg.idx_head_dim,
                        rot_dim: mcfg.rot_dim,
                        pos: start_pos,
                        freq_base: mcfg.rope_freq_base,
                        neox: true,
                        yarn_factor: mcfg.rope_yarn_factor,
                        yarn_orig_ctx: mcfg.rope_yarn_orig_ctx,
                        yarn_beta_fast: mcfg.rope_yarn_beta_fast,
                        yarn_beta_slow: mcfg.rope_yarn_beta_slow,
                        attn_temp_scale: 0.0,
                    },
                )?;
            }
            gpu.gpu_matvec_raw(
                att.wq.buf,
                att.wq.dtype,
                att.wq.rows,
                att.wq.cols,
                st.d_cur,
                st.d_q_raw,
                1,
            )?;
            gpu.gpu_split_gated_q(st.d_q_raw, st.d_q, st.d_q_gate, 1, mcfg.n_heads, mcfg.head_dim)?;
            gpu.gpu_matvec_dual_raw(
                att.wk.buf,
                att.wv.buf,
                att.wk.dtype,
                att.wk.rows,
                att.wv.rows,
                att.wk.cols,
                st.d_cur,
                st.d_k,
                st.d_v,
                1,
            )?;
            gpu.gpu_qk_norm(st.d_q, att.q_norm, mcfg.n_heads, mcfg.head_dim, mcfg.rms_eps)?;
            gpu.gpu_qk_norm(st.d_k, att.k_norm, mcfg.n_kv_heads, mcfg.head_dim, mcfg.rms_eps)?;
            let q_rope = mcfg.rope_params(mcfg.n_heads, start_pos, true);
            if !gpu.gpu_rope_qk(st.d_q, st.d_k, 1, mcfg.n_heads, mcfg.n_kv_heads, q_rope)? {
                gpu.gpu_rope(st.d_q, 1, q_rope)?;
                gpu.gpu_rope(st.d_k, 1, mcfg.rope_params(mcfg.n_kv_heads, start_pos, false))?;
            }
            let attn_p = GpuAttnParams {
                n_heads: mcfg.n_heads,
                n_kv_heads: mcfg.n_kv_heads,
                head_dim: mcfg.head_dim,
                start_pos,
                batch: 1,
            };
            if use_sparse_qsa {
                gpu.gpu_qsa_select_and_attn(
                    st.d_q,
                    st.d_k,
                    st.d_v,
                    kv_st.k_q8,
                    kv_st.k_scale,
                    kv_st.v_q8,
                    kv_st.v_scale,
                    Some(st.d_q_gate),
                    st.d_idx_q,
                    kv_st.idx_k_pooled,
                    st.d_attn_out,
                    attn_p,
                    qcfg.idx_n_head,
                    qcfg.idx_head_dim,
                    qcfg.idx_kpool,
                    qcfg.idx_top_k,
                )?;
            } else {
                gpu.gpu_attn_gqa_q8(
                    st.d_q,
                    st.d_k,
                    st.d_v,
                    kv_st.k_q8,
                    kv_st.k_scale,
                    kv_st.v_q8,
                    kv_st.v_scale,
                    Some(st.d_q_gate),
                    st.d_attn_out,
                    attn_p,
                )?;
            }
            gpu.gpu_matvec_raw(
                att.wo.buf,
                att.wo.dtype,
                att.wo.rows,
                att.wo.cols,
                st.d_attn_out,
                st.d_block_out,
                1,
            )?;
        }
        (Qwen4Mixer::DeltaNet(gdn), Qwen4LayerState::Gdn(g_st)) => {
            let (qkv_buf, z_buf, qkv_stride, z_stride, beta_buf, alpha_buf, ba_stride) = match &gdn.projs {
                GdnProjs::Fused { qkv_gate, beta_alpha } => {
                    gpu.gpu_matvec_raw(
                        qkv_gate.buf,
                        qkv_gate.dtype,
                        qkv_gate.rows,
                        qkv_gate.cols,
                        st.d_cur,
                        st.d_ssm_qkv_gate,
                        1,
                    )?;
                    gpu.gpu_matvec_raw(
                        beta_alpha.buf,
                        beta_alpha.dtype,
                        beta_alpha.rows,
                        beta_alpha.cols,
                        st.d_cur,
                        st.d_ssm_ba,
                        1,
                    )?;
                    (
                        st.d_ssm_qkv_gate,
                        st.d_ssm_qkv_gate.offset_f32(ssm_qkv_dim),
                        ssm_qkv_gate_dim,
                        ssm_qkv_gate_dim,
                        st.d_ssm_ba,
                        st.d_ssm_ba.offset_f32(mcfg.ssm_time_step_rank),
                        mcfg.ssm_time_step_rank * 2,
                    )
                }
                GdnProjs::Split { qkv, gate, beta, alpha } => {
                    let z_off = st.d_ssm_qkv_gate.offset_f32(ssm_qkv_dim);
                    let a_off = st.d_ssm_ba.offset_f32(mcfg.ssm_time_step_rank);
                    gpu.gpu_matvec_raw(qkv.buf, qkv.dtype, qkv.rows, qkv.cols, st.d_cur, st.d_ssm_qkv_gate, 1)?;
                    gpu.gpu_matvec_raw(gate.buf, gate.dtype, gate.rows, gate.cols, st.d_cur, z_off, 1)?;
                    gpu.gpu_matvec_raw(beta.buf, beta.dtype, beta.rows, beta.cols, st.d_cur, st.d_ssm_ba, 1)?;
                    gpu.gpu_matvec_raw(alpha.buf, alpha.dtype, alpha.rows, alpha.cols, st.d_cur, a_off, 1)?;
                    (
                        st.d_ssm_qkv_gate,
                        z_off,
                        ssm_qkv_dim,
                        mcfg.ssm_inner_size,
                        st.d_ssm_ba,
                        a_off,
                        mcfg.ssm_time_step_rank,
                    )
                }
            };
            gpu.gpu_deltanet_step(
                qkv_buf,
                z_buf,
                beta_buf,
                alpha_buf,
                gdn.conv1d,
                gdn.ssm_a,
                gdn.ssm_dt_bias,
                gdn.ssm_norm,
                g_st.conv_hist,
                st.d_ssm_conv,
                g_st.state,
                st.d_ssm_out,
                GpuDeltaNetParams {
                    qkv_dim: ssm_qkv_dim,
                    qkv_stride,
                    z_stride,
                    ba_stride,
                    conv_k: mcfg.ssm_conv_kernel,
                    n_k_heads: mcfg.ssm_group_count,
                    n_v_heads: mcfg.ssm_time_step_rank,
                    d_state: mcfg.ssm_state_size,
                    batch: 1,
                    eps: mcfg.rms_eps,
                    skip_out_f32: false,
                    sigmoid_gate: true,
                },
            )?;
            gpu.gpu_matvec_raw(
                gdn.ssm_out.buf,
                gdn.ssm_out.dtype,
                gdn.ssm_out.rows,
                gdn.ssm_out.cols,
                st.d_ssm_out,
                st.d_block_out,
                1,
            )?;
        }
        _ => unreachable!("mixer/state mismatch"),
    }

    gpu.gpu_hc_post_combine(st.d_res_hc, st.d_block_out, st.d_inj_attn, 1, hc, dim)?;
    run_hc_mix(
        gpu,
        &layer.hc_ffn,
        st.d_res_hc,
        st.d_xn,
        st.d_lo_inj,
        st.d_lo,
        st.d_inj_ffn,
        st.d_gate_hc,
        st.d_cur,
        1,
        hc,
        qcfg.hc_lr,
        dim,
        mcfg.rms_eps,
    )?;

    let (router_idx_dst, router_w_dst) = if pack_t1_handoff {
        (st.d_cur.offset_f32(dim), st.d_cur.offset_f32(dim + qcfg.n_expert_used))
    } else {
        (st.d_top_idx, st.d_top_w)
    };
    gpu.gpu_matvec_raw(
        layer.router.buf,
        layer.router.dtype,
        layer.router.rows,
        layer.router.cols,
        st.d_cur,
        st.d_router_logits,
        1,
    )?;
    gpu.gpu_moe_router_topk_softmax(
        st.d_router_logits,
        router_idx_dst,
        router_w_dst,
        1,
        qcfg.n_expert,
        qcfg.n_expert_used,
        qcfg.expert_weights_scale,
    )
}

fn run_shared_expert_m1(
    gpu: &dyn GpuBackend,
    qcfg: &Qwen4Config,
    layer: &Qwen4Layer,
    st: &Qwen4SessionState,
) -> Result<()> {
    gpu.gpu_matvec_dual_raw(
        layer.shexp_gate.buf,
        layer.shexp_up.buf,
        layer.shexp_gate.dtype,
        layer.shexp_gate.rows,
        layer.shexp_up.rows,
        layer.shexp_gate.cols,
        st.d_cur,
        st.d_shexp_gate,
        st.d_shexp_up,
        1,
    )?;
    if !gpu.gpu_silu_mul_q8_1(st.d_shexp_gate, st.d_shexp_up, qcfg.shexp_ff)? {
        gpu.gpu_silu_mul(st.d_shexp_gate, st.d_shexp_up, qcfg.shexp_ff)?;
    }
    gpu.gpu_matvec_raw(
        layer.shexp_down.buf,
        layer.shexp_down.dtype,
        layer.shexp_down.rows,
        layer.shexp_down.cols,
        st.d_shexp_gate,
        st.d_shexp_out,
        1,
    )
}

fn run_output_head_m1(
    gpu: &dyn GpuBackend,
    qw: &Qwen4ModelWeights,
    mcfg: &crate::ModelConfig,
    st: &Qwen4SessionState,
    gpu_greedy: bool,
) -> Result<()> {
    let qcfg = &qw.cfg;
    let hc = qcfg.hc;
    let dim = mcfg.dim;
    gpu.gpu_hc_grouped_rmsnorm(st.d_res_hc, qw.out_hc_norm, st.d_xn, 1, hc, dim, mcfg.rms_eps)?;
    gpu.gpu_matvec_raw(
        qw.out_hc_down.buf,
        qw.out_hc_down.dtype,
        qw.out_hc_down.rows,
        qw.out_hc_down.cols,
        st.d_xn,
        st.d_lo_inj,
        1,
    )?;
    gpu.gpu_hc_scale_silu_split(st.d_lo_inj, st.d_lo, None, 1, qcfg.hc_lr, hc)?;
    if !(qw.out_hc_up.dtype == DType::BF16
        && gpu.gpu_hc_up_pre_gated_bf16_m1(qw.out_hc_up.buf, st.d_lo, st.d_xn, st.d_cur, hc, dim, qcfg.hc_lr)?)
    {
        gpu.gpu_matvec_raw(
            qw.out_hc_up.buf,
            qw.out_hc_up.dtype,
            qw.out_hc_up.rows,
            qw.out_hc_up.cols,
            st.d_lo,
            st.d_gate_hc,
            1,
        )?;
        gpu.gpu_hc_pre_gated(st.d_xn, st.d_gate_hc, st.d_cur, 1, hc, dim)?;
    }
    gpu.gpu_matvec_raw(
        qw.lm_head.buf,
        qw.lm_head.dtype,
        qw.lm_head.rows,
        qw.lm_head.cols,
        st.d_cur,
        st.d_logits,
        1,
    )?;
    if gpu_greedy {
        let _ = gpu.gpu_argmax_record(st.d_logits, mcfg.vocab_size)?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn capture_decode_graphs(
    gpu: &dyn GpuBackend,
    qw: &Qwen4ModelWeights,
    mcfg: &crate::ModelConfig,
    st: &mut Qwen4SessionState,
    first_t1: Option<usize>,
    start_pos: usize,
    use_sparse_qsa: bool,
    gpu_greedy: bool,
) -> Result<()> {
    st.destroy_graphs();
    let qcfg = &qw.cfg;
    let dim = mcfg.dim;
    let hc = qcfg.hc;
    let hc_dim = hc * dim;
    let max_cols = hc_dim
        .max(mcfg.ssm_qkv_dim())
        .max(mcfg.ssm_inner_size)
        .max(mcfg.n_heads * mcfg.head_dim)
        .max(qcfg.exp_ff)
        .max(qcfg.shexp_ff)
        .max(mcfg.hidden_dim);
    gpu.graph_prepare_scratch(max_cols, mcfg.n_heads, mcfg.head_dim)?;

    let n_layers = qw.layers.len();
    match first_t1 {
        None => {
            // All 40 layers Tier-0 VRAM -> capture ENTIRE model + LM head into ONE single CUDA Graph!
            gpu.graph_begin_capture()?;
            for l in 0..n_layers {
                let layer = &qw.layers[l];
                run_layer_pre_moe_m1(gpu, mcfg, qcfg, layer, &st.layer_states[l], st, start_pos, use_sparse_qsa, false)?;
                if let MoeStorage::Tier0 { gate_dt, up_dt, down_dt, w_gate, w_up, w_down } = layer.moe {
                    gpu.gpu_moe_ffn(
                        gate_dt,
                        up_dt,
                        down_dt,
                        w_gate,
                        w_up,
                        w_down,
                        st.d_cur,
                        st.d_top_idx,
                        st.d_top_w,
                        st.d_block_out,
                        1,
                        qcfg.n_expert,
                        qcfg.n_expert_used,
                        qcfg.exp_ff,
                        dim,
                    )?;
                }
                run_shared_expert_m1(gpu, qcfg, layer, st)?;
                gpu.gpu_shared_expert_gate_add(st.d_cur, layer.shexp_gate_inp, st.d_shexp_out, st.d_block_out, 1, dim)?;
                gpu.gpu_hc_post_combine(st.d_res_hc, st.d_block_out, st.d_inj_ffn, 1, hc, dim)?;
            }
            run_output_head_m1(gpu, qw, mcfg, st, gpu_greedy)?;
            st.head_prefix_graph = Some(gpu.graph_end_capture()?);
        }
        Some(f_t1) => {
            // 1. Head prefix graph: ALL Tier-0 layers `0..f_t1` + layer `f_t1`'s pre-CPU half!
            gpu.graph_begin_capture()?;
            for l in 0..f_t1 {
                let layer = &qw.layers[l];
                run_layer_pre_moe_m1(gpu, mcfg, qcfg, layer, &st.layer_states[l], st, start_pos, use_sparse_qsa, false)?;
                if let MoeStorage::Tier0 { gate_dt, up_dt, down_dt, w_gate, w_up, w_down } = layer.moe {
                    gpu.gpu_moe_ffn(
                        gate_dt,
                        up_dt,
                        down_dt,
                        w_gate,
                        w_up,
                        w_down,
                        st.d_cur,
                        st.d_top_idx,
                        st.d_top_w,
                        st.d_block_out,
                        1,
                        qcfg.n_expert,
                        qcfg.n_expert_used,
                        qcfg.exp_ff,
                        dim,
                    )?;
                }
                run_shared_expert_m1(gpu, qcfg, layer, st)?;
                gpu.gpu_shared_expert_gate_add(st.d_cur, layer.shexp_gate_inp, st.d_shexp_out, st.d_block_out, 1, dim)?;
                gpu.gpu_hc_post_combine(st.d_res_hc, st.d_block_out, st.d_inj_ffn, 1, hc, dim)?;
            }
            run_layer_pre_moe_m1(
                gpu,
                mcfg,
                qcfg,
                &qw.layers[f_t1],
                &st.layer_states[f_t1],
                st,
                start_pos,
                use_sparse_qsa,
                true,
            )?;
            st.head_prefix_graph = Some(gpu.graph_end_capture()?);

            // 2. For each Tier-1 layer: shared-expert micro-graph + bridge graph `post(l) + pre(l+1)` (or tail!)
            let n_t1 = n_layers - f_t1;
            st.t1_shexp_graphs.reserve(n_t1);
            st.t1_bridge_graphs.reserve(n_t1.saturating_sub(1));
            for l in f_t1..n_layers {
                let layer = &qw.layers[l];
                gpu.graph_begin_capture()?;
                run_shared_expert_m1(gpu, qcfg, layer, st)?;
                st.t1_shexp_graphs.push(gpu.graph_end_capture()?);

                gpu.graph_begin_capture()?;
                gpu.gpu_shared_expert_gate_add(st.d_cur, layer.shexp_gate_inp, st.d_shexp_out, st.d_block_out, 1, dim)?;
                gpu.gpu_hc_post_combine(st.d_res_hc, st.d_block_out, st.d_inj_ffn, 1, hc, dim)?;
                if l + 1 < n_layers {
                    run_layer_pre_moe_m1(
                        gpu,
                        mcfg,
                        qcfg,
                        &qw.layers[l + 1],
                        &st.layer_states[l + 1],
                        st,
                        start_pos,
                        use_sparse_qsa,
                        true,
                    )?;
                    st.t1_bridge_graphs.push(gpu.graph_end_capture()?);
                } else {
                    run_output_head_m1(gpu, qw, mcfg, st, gpu_greedy)?;
                    st.tail_graph = Some(gpu.graph_end_capture()?);
                }
            }
        }
    }
    st.graph_captured = true;
    st.graph_is_greedy = gpu_greedy;
    st.graph_is_sparse = use_sparse_qsa;
    st.graph_first_t1 = first_t1;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn forward_qwen4_batch(
    model: &TransformerModel,
    st: &mut Qwen4SessionState,
    tokens: &[u32],
    start_pos: usize,
    compute_logits: bool,
    gpu_greedy: bool,
    logits_out: Option<&mut [f32]>,
) -> Result<u32> {
    let batch = tokens.len();
    if batch == 0 {
        return Ok(0);
    }
    let qw = model
        .qwen4_weights
        .as_ref()
        .ok_or_else(|| NkError::Backend("missing Qwen4ModelWeights".into()))?;
    let gpu = model
        .backend
        .as_gpu()
        .ok_or_else(|| NkError::Backend("missing GPU backend".into()))?;
    let mcfg = &model.config;
    let qcfg = &qw.cfg;

    let dim = mcfg.dim;
    let hc = qcfg.hc;
    let hc_dim = hc * dim;
    let ssm_qkv_dim = mcfg.ssm_qkv_dim();
    let ssm_qkv_gate_dim = ssm_qkv_dim + mcfg.ssm_inner_size;

    let prof = q4_profile_enabled();
    let (mut t_ple, mut t_hc, mut t_attn, mut t_gdn, mut t_moe_t0, mut t_moe_t1, mut t_head) =
        (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64);

    // 1. Gather PLE / Engram embeddings on CPU & upload first (synchronous 8 KiB HtoD avoids aliasing `h_decode_x_pinned`!)
    if let Some(ple_cfg) = &qcfg.ple {
        let t0 = Instant::now();
        let ple_dim = ple_cfg.n_heads * ple_cfg.head_dim;
        gather_ple_embeddings(
            &model.gguf,
            ple_cfg,
            &st.prev_tokens,
            tokens,
            &mut st.h_ple_emb[..batch * ple_dim],
        )?;
        gpu.upload_f32(st.d_ple_emb, &st.h_ple_emb[..batch * ple_dim])?;
        if prof {
            t_ple += t0.elapsed().as_secs_f64() * 1000.0;
        }
    }

    // 2. Token embeddings -> replicate across `hc` streams -> upload to `d_res_hc`
    let embd = model.gguf.tensor_from_handle(&model.embd_handle);
    let mut h_res = vec![0.0f32; batch * hc_dim];
    let mut tok_emb = vec![0.0f32; dim];
    for (i, &tok) in tokens.iter().enumerate() {
        model.backend.embed_lookup(&embd, tok as usize, &mut tok_emb)?;
        for c in 0..hc {
            let off = (i * hc + c) * dim;
            h_res[off..off + dim].copy_from_slice(&tok_emb);
        }
    }
    if batch == 1 {
        gpu.upload_decode_x_async(st.d_res_hc, &h_res)?;
    } else {
        gpu.upload_f32(st.d_res_hc, &h_res)?;
    }
    st.prev_tokens.extend_from_slice(tokens);

    // 2b. Ultra-fast CUDA Graph Decode Path (33 cuGraphLaunch calls instead of ~560 WDDM launches!)
    let need_any_sparse_qsa =
        qcfg.idx_kpool > 0 && (start_pos + batch) > (qcfg.idx_top_k + qcfg.idx_kpool - 1);
    let first_t1 = qw
        .layers
        .iter()
        .position(|l| matches!(l.moe, MoeStorage::Tier1Host { .. }));
    let all_t1_after = first_t1.is_none_or(|f| {
        qw.layers[f..]
            .iter()
            .all(|l| matches!(l.moe, MoeStorage::Tier1Host { .. }))
    });
    // Use CUDA Graphs for dense short-context decode (`!need_any_sparse_qsa`).
    // For sparse QSA (>2048 tokens), eager dispatch runs at ~20+ tok/s (CPU Tier-1 MoE bound)
    // and avoids intermittent WSL2/CUDA Graph `code 700` faults on 16k-64k contexts.
    if batch == 1 && !prof && !need_any_sparse_qsa && compute_logits && gpu.supports_cuda_graphs() && all_t1_after {
        if !st.graph_captured
            || st.graph_is_greedy != gpu_greedy
            || st.graph_is_sparse != need_any_sparse_qsa
            || st.graph_first_t1 != first_t1
        {
            capture_decode_graphs(gpu, qw, mcfg, st, first_t1, start_pos, need_any_sparse_qsa, gpu_greedy)?;
        }
        gpu.graph_set_dev_pos(start_pos, start_pos)?;
        let prefix_g = st
            .head_prefix_graph
            .ok_or_else(|| NkError::Backend("missing head_prefix_graph".into()))?;
        gpu.graph_launch(prefix_g)?;

        if let Some(f_t1) = first_t1 {
            let k_used = qcfg.n_expert_used;
            let x_bytes = dim * 4;
            let idx_bytes = k_used * 4;
            let n_t1 = qw.layers.len() - f_t1;
            for j in 0..n_t1 {
                let l = f_t1 + j;
                let MoeStorage::Tier1Host { h_gate, h_up, h_down } = &qw.layers[l].moe else {
                    unreachable!("verified contiguous Tier-1 suffix");
                };
                let tg = model.gguf.tensor_from_handle(h_gate);
                let tu = model.gguf.tensor_from_handle(h_up);
                let td = model.gguf.tensor_from_handle(h_down);

                // ONE 8.2 KiB DtoH sync grabs [x | top_idx | top_w], then fire shared-expert graph ASYNC!
                gpu.download_bytes(st.d_cur, &mut st.h_handoff_bytes)?;
                gpu.graph_launch(st.t1_shexp_graphs[j])?;

                for (dst, chunk) in st
                    .h_x_decode
                    .iter_mut()
                    .zip(st.h_handoff_bytes[..x_bytes].chunks_exact(4))
                {
                    *dst = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                }
                let mut top_idx_i32 = [0i32; 16];
                for (s, chunk) in st.h_handoff_bytes[x_bytes..x_bytes + idx_bytes]
                    .chunks_exact(4)
                    .enumerate()
                {
                    top_idx_i32[s] = i32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                }
                for (dst, chunk) in st.h_top_w.iter_mut().zip(
                    st.h_handoff_bytes[x_bytes + idx_bytes..x_bytes + idx_bytes * 2].chunks_exact(4),
                ) {
                    *dst = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                }

                if is_fast_k_moe_dtype(tg.dtype)
                    && is_fast_k_moe_dtype(tu.dtype)
                    && is_fast_k_moe_dtype(td.dtype)
                {
                    quantize_row_q8_k(&st.h_x_decode, &mut st.h_x_q8k);
                    qw.cpu_pool.run_moe_decode(
                        tg.dtype,
                        tu.dtype,
                        td.dtype,
                        tg.data,
                        tu.data,
                        td.data,
                        &st.h_x_q8k,
                        &top_idx_i32[..k_used],
                        &st.h_top_w,
                        qcfg.exp_ff,
                        dim,
                        &mut st.h_act_q8k,
                        &mut st.h_moe_out,
                    );
                } else {
                    run_moe_generic_cpu_decode(
                        &tg,
                        &tu,
                        &td,
                        &st.h_x_decode,
                        &top_idx_i32[..k_used],
                        &st.h_top_w,
                        qcfg.exp_ff,
                        dim,
                        &mut st.h_moe_out,
                    )?;
                }
                gpu.upload_decode_x_async(st.d_block_out, &st.h_moe_out)?;
                if j < st.t1_bridge_graphs.len() {
                    gpu.graph_launch(st.t1_bridge_graphs[j])?;
                } else if let Some(tail_g) = st.tail_graph {
                    gpu.graph_launch(tail_g)?;
                }
            }
        }

        let mut greedy_tok = 0u32;
        if gpu_greedy {
            greedy_tok = gpu.gpu_argmax_read()?;
        } else if let Some(out) = logits_out {
            gpu.download_f32(st.d_logits, out)?;
        }
        return Ok(greedy_tok);
    }

    // 3. Layer loop (40 layers)
    for (l, layer) in qw.layers.iter().enumerate() {
        // 3a. PLE / Engram (Layer 1 only)
        if let (Some(ple_w), Some(ple_cfg)) = (&layer.ple, &qcfg.ple) {
            let t0 = Instant::now();
            gpu.gpu_matvec_raw(
                ple_w.key.buf,
                ple_w.key.dtype,
                ple_w.key.rows,
                ple_w.key.cols,
                st.d_ple_emb,
                st.d_ple_key,
                batch,
            )?;
            gpu.gpu_matvec_raw(
                ple_w.value.buf,
                ple_w.value.dtype,
                ple_w.value.rows,
                ple_w.value.cols,
                st.d_ple_emb,
                st.d_ple_val,
                batch,
            )?;
            gpu.gpu_ple_gate_value_norm(
                st.d_ple_key,
                st.d_res_hc,
                st.d_ple_val,
                ple_w.norm_key,
                ple_w.norm_query,
                ple_w.norm_conv,
                st.d_ple_gated,
                st.d_ple_conv_in,
                batch,
                hc,
                dim,
                mcfg.rms_eps,
            )?;
            gpu.gpu_ple_dilated_conv_silu_add(
                st.d_ple_conv_in,
                st.d_ple_gated,
                ple_w.conv1d_bf16,
                st.ple_conv_hist,
                st.d_res_hc,
                batch,
                hc_dim,
                ple_cfg.conv_kernel,
                ple_cfg.ngram_size,
            )?;
            if prof {
                gpu.sync_compute()?;
                t_ple += t0.elapsed().as_secs_f64() * 1000.0;
            }
        }

        // 3b. Pre-Attention Hyper-Connection mix
        let t0 = Instant::now();
        run_hc_mix(
            gpu,
            &layer.hc_attn,
            st.d_res_hc,
            st.d_xn,
            st.d_lo_inj,
            st.d_lo,
            st.d_inj_attn,
            st.d_gate_hc,
            st.d_cur,
            batch,
            hc,
            qcfg.hc_lr,
            dim,
            mcfg.rms_eps,
        )?;
        if prof {
            gpu.sync_compute()?;
            t_hc += t0.elapsed().as_secs_f64() * 1000.0;
        }

        // 3c. Token Mixer (QSA Full Attention OR Gated DeltaNet)
        let t0 = Instant::now();
        match (&layer.mixer, &st.layer_states[l]) {
            (Qwen4Mixer::QsaAttn(att), Qwen4LayerState::Qsa(kv_st)) => {
                // Always update QSA indexer raw & pooled keys so seq > 2048 transitions seamlessly!
                gpu.gpu_matvec_raw(
                    att.idx_k_proj.buf,
                    att.idx_k_proj.dtype,
                    att.idx_k_proj.rows,
                    att.idx_k_proj.cols,
                    st.d_cur,
                    st.d_idx_k,
                    batch,
                )?;
                gpu.gpu_qsa_kpool_append(
                    st.d_idx_k,
                    kv_st.idx_k_raw,
                    kv_st.idx_k_pooled,
                    att.idx_k_norm,
                    start_pos,
                    batch,
                    qcfg.idx_head_dim,
                    qcfg.idx_kpool,
                    mcfg.rot_dim,
                    mcfg.rope_freq_base,
                    mcfg.rms_eps,
                )?;

                let need_sparse_qsa =
                    qcfg.idx_kpool > 0 && (start_pos + batch) > (qcfg.idx_top_k + qcfg.idx_kpool - 1);
                if need_sparse_qsa {
                    gpu.gpu_matvec_raw(
                        att.idx_q_proj.buf,
                        att.idx_q_proj.dtype,
                        att.idx_q_proj.rows,
                        att.idx_q_proj.cols,
                        st.d_cur,
                        st.d_idx_q,
                        batch,
                    )?;
                    gpu.gpu_qk_norm(
                        st.d_idx_q,
                        att.idx_q_norm,
                        batch * qcfg.idx_n_head,
                        qcfg.idx_head_dim,
                        mcfg.rms_eps,
                    )?;
                    gpu.gpu_rope(
                        st.d_idx_q,
                        batch,
                        RopeParams {
                            n_heads: qcfg.idx_n_head,
                            head_dim: qcfg.idx_head_dim,
                            rot_dim: mcfg.rot_dim,
                            pos: start_pos,
                            freq_base: mcfg.rope_freq_base,
                            neox: true,
                            yarn_factor: mcfg.rope_yarn_factor,
                            yarn_orig_ctx: mcfg.rope_yarn_orig_ctx,
                            yarn_beta_fast: mcfg.rope_yarn_beta_fast,
                            yarn_beta_slow: mcfg.rope_yarn_beta_slow,
                            attn_temp_scale: 0.0,
                        },
                    )?;
                }

                // Q (gated interleaved [q|gate]), K, V projections
                gpu.gpu_matvec_raw(
                    att.wq.buf,
                    att.wq.dtype,
                    att.wq.rows,
                    att.wq.cols,
                    st.d_cur,
                    st.d_q_raw,
                    batch,
                )?;
                gpu.gpu_split_gated_q(st.d_q_raw, st.d_q, st.d_q_gate, batch, mcfg.n_heads, mcfg.head_dim)?;
                gpu.gpu_matvec_dual_raw(
                    att.wk.buf,
                    att.wv.buf,
                    att.wk.dtype,
                    att.wk.rows,
                    att.wv.rows,
                    att.wk.cols,
                    st.d_cur,
                    st.d_k,
                    st.d_v,
                    batch,
                )?;
                gpu.gpu_qk_norm(st.d_q, att.q_norm, batch * mcfg.n_heads, mcfg.head_dim, mcfg.rms_eps)?;
                gpu.gpu_qk_norm(st.d_k, att.k_norm, batch * mcfg.n_kv_heads, mcfg.head_dim, mcfg.rms_eps)?;

                let q_rope = mcfg.rope_params(mcfg.n_heads, start_pos, true);
                if !gpu.gpu_rope_qk(st.d_q, st.d_k, batch, mcfg.n_heads, mcfg.n_kv_heads, q_rope)? {
                    gpu.gpu_rope(st.d_q, batch, q_rope)?;
                    gpu.gpu_rope(st.d_k, batch, mcfg.rope_params(mcfg.n_kv_heads, start_pos, false))?;
                }

                let attn_p = GpuAttnParams {
                    n_heads: mcfg.n_heads,
                    n_kv_heads: mcfg.n_kv_heads,
                    head_dim: mcfg.head_dim,
                    start_pos,
                    batch,
                };
                if need_sparse_qsa {
                    gpu.gpu_qsa_select_and_attn(
                        st.d_q,
                        st.d_k,
                        st.d_v,
                        kv_st.k_q8,
                        kv_st.k_scale,
                        kv_st.v_q8,
                        kv_st.v_scale,
                        Some(st.d_q_gate),
                        st.d_idx_q,
                        kv_st.idx_k_pooled,
                        st.d_attn_out,
                        attn_p,
                        qcfg.idx_n_head,
                        qcfg.idx_head_dim,
                        qcfg.idx_kpool,
                        qcfg.idx_top_k,
                    )?;
                } else {
                    gpu.gpu_attn_gqa_q8(
                        st.d_q,
                        st.d_k,
                        st.d_v,
                        kv_st.k_q8,
                        kv_st.k_scale,
                        kv_st.v_q8,
                        kv_st.v_scale,
                        Some(st.d_q_gate),
                        st.d_attn_out,
                        attn_p,
                    )?;
                }
                gpu.gpu_matvec_raw(
                    att.wo.buf,
                    att.wo.dtype,
                    att.wo.rows,
                    att.wo.cols,
                    st.d_attn_out,
                    st.d_block_out,
                    batch,
                )?;
                if prof {
                    gpu.sync_compute()?;
                    t_attn += t0.elapsed().as_secs_f64() * 1000.0;
                }
            }
            (Qwen4Mixer::DeltaNet(gdn), Qwen4LayerState::Gdn(g_st)) => {
                let (qkv_buf, z_buf, qkv_stride, z_stride, beta_buf, alpha_buf, ba_stride) =
                    match &gdn.projs {
                        GdnProjs::Fused { qkv_gate, beta_alpha } => {
                            gpu.gpu_matvec_raw(
                                qkv_gate.buf,
                                qkv_gate.dtype,
                                qkv_gate.rows,
                                qkv_gate.cols,
                                st.d_cur,
                                st.d_ssm_qkv_gate,
                                batch,
                            )?;
                            gpu.gpu_matvec_raw(
                                beta_alpha.buf,
                                beta_alpha.dtype,
                                beta_alpha.rows,
                                beta_alpha.cols,
                                st.d_cur,
                                st.d_ssm_ba,
                                batch,
                            )?;
                            (
                                st.d_ssm_qkv_gate,
                                st.d_ssm_qkv_gate.offset_f32(ssm_qkv_dim),
                                ssm_qkv_gate_dim,
                                ssm_qkv_gate_dim,
                                st.d_ssm_ba,
                                st.d_ssm_ba.offset_f32(mcfg.ssm_time_step_rank),
                                mcfg.ssm_time_step_rank * 2,
                            )
                        }
                        GdnProjs::Split { qkv, gate, beta, alpha } => {
                            let z_off = st.d_ssm_qkv_gate.offset_f32(batch * ssm_qkv_dim);
                            let a_off = st.d_ssm_ba.offset_f32(batch * mcfg.ssm_time_step_rank);
                            gpu.gpu_matvec_raw(qkv.buf, qkv.dtype, qkv.rows, qkv.cols, st.d_cur, st.d_ssm_qkv_gate, batch)?;
                            gpu.gpu_matvec_raw(gate.buf, gate.dtype, gate.rows, gate.cols, st.d_cur, z_off, batch)?;
                            gpu.gpu_matvec_raw(beta.buf, beta.dtype, beta.rows, beta.cols, st.d_cur, st.d_ssm_ba, batch)?;
                            gpu.gpu_matvec_raw(alpha.buf, alpha.dtype, alpha.rows, alpha.cols, st.d_cur, a_off, batch)?;
                            (
                                st.d_ssm_qkv_gate,
                                z_off,
                                ssm_qkv_dim,
                                mcfg.ssm_inner_size,
                                st.d_ssm_ba,
                                a_off,
                                mcfg.ssm_time_step_rank,
                            )
                        }
                    };
                gpu.gpu_deltanet_step(
                    qkv_buf,
                    z_buf,
                    beta_buf,
                    alpha_buf,
                    gdn.conv1d,
                    gdn.ssm_a,
                    gdn.ssm_dt_bias,
                    gdn.ssm_norm,
                    g_st.conv_hist,
                    st.d_ssm_conv,
                    g_st.state,
                    st.d_ssm_out,
                    GpuDeltaNetParams {
                        qkv_dim: ssm_qkv_dim,
                        qkv_stride,
                        z_stride,
                        ba_stride,
                        conv_k: mcfg.ssm_conv_kernel,
                        n_k_heads: mcfg.ssm_group_count,
                        n_v_heads: mcfg.ssm_time_step_rank,
                        d_state: mcfg.ssm_state_size,
                        batch,
                        eps: mcfg.rms_eps,
                        skip_out_f32: batch >= 16,
                        sigmoid_gate: true, // Qwen4Exp uses sigmoid(z), NOT silu(z)!
                    },
                )?;
                gpu.gpu_matvec_raw(
                    gdn.ssm_out.buf,
                    gdn.ssm_out.dtype,
                    gdn.ssm_out.rows,
                    gdn.ssm_out.cols,
                    st.d_ssm_out,
                    st.d_block_out,
                    batch,
                )?;
                if prof {
                    gpu.sync_compute()?;
                    t_gdn += t0.elapsed().as_secs_f64() * 1000.0;
                }
            }
            _ => unreachable!("mixer/state mismatch"),
        }

        // 3d. Post-Attention HC combine + Pre-FFN HC mix
        let t0 = Instant::now();
        gpu.gpu_hc_post_combine(st.d_res_hc, st.d_block_out, st.d_inj_attn, batch, hc, dim)?;
        run_hc_mix(
            gpu,
            &layer.hc_ffn,
            st.d_res_hc,
            st.d_xn,
            st.d_lo_inj,
            st.d_lo,
            st.d_inj_ffn,
            st.d_gate_hc,
            st.d_cur,
            batch,
            hc,
            qcfg.hc_lr,
            dim,
            mcfg.rms_eps,
        )?;
        if prof {
            gpu.sync_compute()?;
            t_hc += t0.elapsed().as_secs_f64() * 1000.0;
        }

        // 3e. MoE Router + Routed Experts + Shared Expert
        let t0 = Instant::now();
        let is_tier1_decode = batch == 1 && matches!(layer.moe, MoeStorage::Tier1Host { .. });
        let (router_idx_dst, router_w_dst) = if is_tier1_decode {
            // Pack [x (dim) | top_idx (k) | top_w (k)] contiguously inside `d_cur` -> ONE single DtoH sync!
            (st.d_cur.offset_f32(dim), st.d_cur.offset_f32(dim + qcfg.n_expert_used))
        } else {
            (st.d_top_idx, st.d_top_w)
        };
        gpu.gpu_matvec_raw(
            layer.router.buf,
            layer.router.dtype,
            layer.router.rows,
            layer.router.cols,
            st.d_cur,
            st.d_router_logits,
            batch,
        )?;
        gpu.gpu_moe_router_topk_softmax(
            st.d_router_logits,
            router_idx_dst,
            router_w_dst,
            batch,
            qcfg.n_expert,
            qcfg.n_expert_used,
            qcfg.expert_weights_scale,
        )?;

        let run_shared_expert = || -> Result<()> {
            gpu.gpu_matvec_dual_raw(
                layer.shexp_gate.buf,
                layer.shexp_up.buf,
                layer.shexp_gate.dtype,
                layer.shexp_gate.rows,
                layer.shexp_up.rows,
                layer.shexp_gate.cols,
                st.d_cur,
                st.d_shexp_gate,
                st.d_shexp_up,
                batch,
            )?;
            if batch == 1 {
                if !gpu.gpu_silu_mul_q8_1(st.d_shexp_gate, st.d_shexp_up, qcfg.shexp_ff)? {
                    gpu.gpu_silu_mul(st.d_shexp_gate, st.d_shexp_up, qcfg.shexp_ff)?;
                }
            } else if batch >= 4 && qcfg.shexp_ff.is_multiple_of(256) {
                if !gpu.gpu_silu_mul_q8_k(st.d_shexp_gate, st.d_shexp_up, batch, qcfg.shexp_ff)? {
                    gpu.gpu_silu_mul(st.d_shexp_gate, st.d_shexp_up, batch * qcfg.shexp_ff)?;
                }
            } else {
                gpu.gpu_silu_mul(st.d_shexp_gate, st.d_shexp_up, batch * qcfg.shexp_ff)?;
            }
            gpu.gpu_matvec_raw(
                layer.shexp_down.buf,
                layer.shexp_down.dtype,
                layer.shexp_down.rows,
                layer.shexp_down.cols,
                st.d_shexp_gate,
                st.d_shexp_out,
                batch,
            )
        };

        match &layer.moe {
            MoeStorage::Tier0 { gate_dt, up_dt, down_dt, w_gate, w_up, w_down } => {
                gpu.gpu_moe_ffn(
                    *gate_dt,
                    *up_dt,
                    *down_dt,
                    *w_gate,
                    *w_up,
                    *w_down,
                    st.d_cur,
                    st.d_top_idx,
                    st.d_top_w,
                    st.d_block_out,
                    batch,
                    qcfg.n_expert,
                    qcfg.n_expert_used,
                    qcfg.exp_ff,
                    dim,
                )?;
                run_shared_expert()?;
                gpu.gpu_shared_expert_gate_add(
                    st.d_cur,
                    layer.shexp_gate_inp,
                    st.d_shexp_out,
                    st.d_block_out,
                    batch,
                    dim,
                )?;
                if prof {
                    gpu.sync_compute()?;
                    t_moe_t0 += t0.elapsed().as_secs_f64() * 1000.0;
                }
            }
            MoeStorage::Tier1Host { h_gate, h_up, h_down } => {
                let tg = model.gguf.tensor_from_handle(h_gate);
                let tu = model.gguf.tensor_from_handle(h_up);
                let td = model.gguf.tensor_from_handle(h_down);
                if batch == 1 {
                    // Decode fast path: ONE contiguous 8.2 KiB DtoH sync grabs [x | top_idx | top_w],
                    // then launch GPU shared expert ASYNC while persistent AVX2 CPU MoE runs in parallel!
                    gpu.download_bytes(st.d_cur, &mut st.h_handoff_bytes)?;
                    // Launch GPU shared expert IMMEDIATELY before CPU work so GPU & CPU overlap!
                    run_shared_expert()?;

                    let k_used = qcfg.n_expert_used;
                    let x_bytes = dim * 4;
                    let idx_bytes = k_used * 4;
                    for (dst, chunk) in st.h_x_decode.iter_mut().zip(st.h_handoff_bytes[..x_bytes].chunks_exact(4)) {
                        *dst = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                    }
                    let mut top_idx_i32 = [0i32; 16];
                    for (s, chunk) in st.h_handoff_bytes[x_bytes..x_bytes + idx_bytes].chunks_exact(4).enumerate() {
                        top_idx_i32[s] = i32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                    }
                    for (dst, chunk) in st.h_top_w.iter_mut().zip(
                        st.h_handoff_bytes[x_bytes + idx_bytes..x_bytes + idx_bytes * 2].chunks_exact(4),
                    ) {
                        *dst = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                    }

                    if is_fast_k_moe_dtype(tg.dtype)
                        && is_fast_k_moe_dtype(tu.dtype)
                        && is_fast_k_moe_dtype(td.dtype)
                    {
                        quantize_row_q8_k(&st.h_x_decode, &mut st.h_x_q8k);
                        qw.cpu_pool.run_moe_decode(
                            tg.dtype,
                            tu.dtype,
                            td.dtype,
                            tg.data,
                            tu.data,
                            td.data,
                            &st.h_x_q8k,
                            &top_idx_i32[..k_used],
                            &st.h_top_w,
                            qcfg.exp_ff,
                            dim,
                            &mut st.h_act_q8k,
                            &mut st.h_moe_out,
                        );
                    } else {
                        run_moe_generic_cpu_decode(
                            &tg,
                            &tu,
                            &td,
                            &st.h_x_decode,
                            &top_idx_i32[..k_used],
                            &st.h_top_w,
                            qcfg.exp_ff,
                            dim,
                            &mut st.h_moe_out,
                        )?;
                    }
                    gpu.upload_decode_x_async(st.d_block_out, &st.h_moe_out)?;
                    gpu.gpu_shared_expert_gate_add(
                        st.d_cur,
                        layer.shexp_gate_inp,
                        st.d_shexp_out,
                        st.d_block_out,
                        1,
                        dim,
                    )?;
                } else {
                    // Prefill (`batch >= 2`): 16-thread expert-grouped 4-token AVX2 CPU MoE directly on DDR5 RAM
                    // (reads 442 MiB weights ONCE from DDR5 at ~75 GB/s, ZERO PCIe streaming!)
                    // overlapped concurrently with GPU shared expert!
                    let k_used = qcfg.n_expert_used;
                    let nb_dim = dim / 256;

                    let h_x = &mut st.h_pre_x[..batch * dim];
                    let h_ti_b = &mut st.h_pre_ti_bytes[..batch * k_used * 4];
                    let h_tw = &mut st.h_pre_tw[..batch * k_used];
                    gpu.download_f32(st.d_cur, h_x)?;
                    gpu.download_bytes(st.d_top_idx, h_ti_b)?;
                    gpu.download_f32(st.d_top_w, h_tw)?;
                    // Launch GPU shared expert ASYNC immediately so GPU & 16 CPU threads overlap 100%!
                    run_shared_expert()?;

                    // Flat CSR bucketing by expert (ZERO 512 per-layer Vec allocs!) + LPT descending sort!
                    let n_exp = qcfg.n_expert;
                    let total_pairs = batch * k_used;
                    let mut exp_cnt = vec![0usize; n_exp];
                    let mut pair_eids = vec![0u16; total_pairs];
                    for tok in 0..batch {
                        for s in 0..k_used {
                            let idx = tok * k_used + s;
                            let off = idx * 4;
                            let eid = i32::from_le_bytes([
                                h_ti_b[off],
                                h_ti_b[off + 1],
                                h_ti_b[off + 2],
                                h_ti_b[off + 3],
                            ]) as usize;
                            if eid < n_exp {
                                exp_cnt[eid] += 1;
                                pair_eids[idx] = eid as u16;
                            } else {
                                pair_eids[idx] = u16::MAX;
                            }
                        }
                    }
                    let mut exp_off = vec![0usize; n_exp + 1];
                    for e in 0..n_exp {
                        exp_off[e + 1] = exp_off[e] + exp_cnt[e];
                    }
                    let mut exp_pos = exp_off[..n_exp].to_vec();
                    let mut flat_toks = vec![0u32; exp_off[n_exp]];
                    let mut flat_ws = vec![0.0f32; exp_off[n_exp]];
                    for tok in 0..batch {
                        for s in 0..k_used {
                            let idx = tok * k_used + s;
                            let eid = pair_eids[idx] as usize;
                            if eid < n_exp {
                                let p = exp_pos[eid];
                                exp_pos[eid] = p + 1;
                                flat_toks[p] = tok as u32;
                                flat_ws[p] = h_tw[idx];
                            }
                        }
                    }
                    let mut active_exps: Vec<usize> = (0..n_exp).filter(|&e| exp_cnt[e] > 0).collect();
                    active_exps.sort_unstable_by(|&a, &b| exp_cnt[b].cmp(&exp_cnt[a]));

                    let x_q8k_all = &mut st.h_pre_x_q8k[..batch * nb_dim];
                    let h_out = &mut st.h_pre_out[..batch * dim];
                    h_out.fill(0.0);

                    let is_fast_k = is_fast_k_moe_dtype(tg.dtype)
                        && is_fast_k_moe_dtype(tu.dtype)
                        && is_fast_k_moe_dtype(td.dtype);
                    if is_fast_k && let Some(ppool) = &qw.prefill_pool {
                        ppool.run_moe_prefill(
                            tg.dtype,
                            tu.dtype,
                            td.dtype,
                            tg.data,
                            tu.data,
                            td.data,
                            h_x,
                            x_q8k_all,
                            h_out,
                            &active_exps,
                            &exp_off,
                            &flat_toks,
                            &flat_ws,
                            &st.h_pre_tok_locks[..batch],
                            batch,
                            dim,
                            qcfg.exp_ff,
                        );
                    } else {
                        run_moe_generic_cpu_prefill(
                            &tg,
                            &tu,
                            &td,
                            h_x,
                            h_out,
                            &active_exps,
                            &exp_off,
                            &flat_toks,
                            &flat_ws,
                            dim,
                            qcfg.exp_ff,
                        )?;
                    }

                    gpu.upload_f32(st.d_block_out, h_out)?;
                    gpu.gpu_shared_expert_gate_add(
                        st.d_cur,
                        layer.shexp_gate_inp,
                        st.d_shexp_out,
                        st.d_block_out,
                        batch,
                        dim,
                    )?;
                }
                if prof {
                    gpu.sync_compute()?;
                    t_moe_t1 += t0.elapsed().as_secs_f64() * 1000.0;
                }
            }
        }

        // 3f. Post-FFN HC combine
        let t0 = Instant::now();
        gpu.gpu_hc_post_combine(st.d_res_hc, st.d_block_out, st.d_inj_ffn, batch, hc, dim)?;
        if prof {
            gpu.sync_compute()?;
            t_hc += t0.elapsed().as_secs_f64() * 1000.0;
        }
    }

    let mut greedy_tok = 0u32;
    if compute_logits {
        let t0 = Instant::now();
        // Final Output HC mixer (last token only!) + LM head (`output.weight`)
        let last_res = st.d_res_hc.offset_f32((batch - 1) * hc_dim);
        gpu.gpu_hc_grouped_rmsnorm(last_res, qw.out_hc_norm, st.d_xn, 1, hc, dim, mcfg.rms_eps)?;
        gpu.gpu_matvec_raw(
            qw.out_hc_down.buf,
            qw.out_hc_down.dtype,
            qw.out_hc_down.rows,
            qw.out_hc_down.cols,
            st.d_xn,
            st.d_lo_inj,
            1,
        )?;
        gpu.gpu_hc_scale_silu_split(st.d_lo_inj, st.d_lo, None, 1, qcfg.hc_lr, hc)?;
        if !(qw.out_hc_up.dtype == DType::BF16
            && gpu.gpu_hc_up_pre_gated_bf16_m1(qw.out_hc_up.buf, st.d_lo, st.d_xn, st.d_cur, hc, dim, qcfg.hc_lr)?)
        {
            gpu.gpu_matvec_raw(
                qw.out_hc_up.buf,
                qw.out_hc_up.dtype,
                qw.out_hc_up.rows,
                qw.out_hc_up.cols,
                st.d_lo,
                st.d_gate_hc,
                1,
            )?;
            gpu.gpu_hc_pre_gated(st.d_xn, st.d_gate_hc, st.d_cur, 1, hc, dim)?;
        }
        gpu.gpu_matvec_raw(
            qw.lm_head.buf,
            qw.lm_head.dtype,
            qw.lm_head.rows,
            qw.lm_head.cols,
            st.d_cur,
            st.d_logits,
            1,
        )?;

        if gpu_greedy && gpu.gpu_argmax_record(st.d_logits, mcfg.vocab_size)? {
            greedy_tok = gpu.gpu_argmax_read()?;
        } else if let Some(out) = logits_out {
            gpu.download_f32(st.d_logits, out)?;
        }
        if prof {
            t_head += t0.elapsed().as_secs_f64() * 1000.0;
        }
    }

    if prof {
        static CALL_N: AtomicUsize = AtomicUsize::new(0);
        let n = CALL_N.fetch_add(1, Ordering::Relaxed);
        if batch > 1 || n < 6 || n.is_multiple_of(32) {
            let tot = t_ple + t_hc + t_attn + t_gdn + t_moe_t0 + t_moe_t1 + t_head;
            eprintln!(
                "[qwen4-prof b={batch} pos={start_pos}] total={tot:.2}ms | ple={t_ple:.2} hc={t_hc:.2} attn={t_attn:.2} gdn={t_gdn:.2} moe_t0={t_moe_t0:.2} moe_t1={t_moe_t1:.2} head={t_head:.2}"
            );
        }
    }

    Ok(greedy_tok)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn generate_qwen4_with_cache<P, F>(
    model: &TransformerModel,
    prompt_tokens: &[u32],
    checkpoint_prefix: Option<&str>,
    max_tokens: usize,
    sampler_cfg: SamplerConfig,
    cache: &mut ModelSessionCache,
    mut on_prefill: P,
    mut on_token: F,
) -> Result<GenerationStats>
where
    P: FnMut(usize, usize, f64),
    F: FnMut(&str),
{
    let total_prompt = prompt_tokens.len();
    let max_seq = model.config.max_seq_len;
    let max_reusable = total_prompt.saturating_sub(1).min(max_seq.saturating_sub(1));
    let lcp = common_prefix_len(&cache.cached_tokens, prompt_tokens);
    let q4_st = cache
        .qwen4
        .as_mut()
        .ok_or_else(|| NkError::Backend("missing Qwen4 session state".into()))?;

    let turn_match_len = q4_st
        .turn_checkpoint
        .as_ref()
        .filter(|s| {
            !s.tokens.is_empty()
                && s.tokens.len() <= max_reusable
                && prompt_tokens[..s.tokens.len()] == s.tokens[..]
        })
        .map_or(0, |s| s.tokens.len());
    let sys_match_len = q4_st
        .system_checkpoint
        .as_ref()
        .filter(|s| {
            !s.tokens.is_empty()
                && s.tokens.len() <= max_reusable
                && prompt_tokens[..s.tokens.len()] == s.tokens[..]
        })
        .map_or(0, |s| s.tokens.len());

    let reuse = if !cache.cached_tokens.is_empty()
        && lcp == cache.cached_tokens.len()
        && lcp <= max_reusable
    {
        lcp
    } else if turn_match_len > 0 && turn_match_len >= sys_match_len {
        q4_st.restore_turn_checkpoint()?
    } else if sys_match_len > 0 {
        q4_st.restore_checkpoint()?
    } else {
        q4_st.clear()?;
        q4_st.turn_checkpoint = None;
        0
    };
    if reuse > 0 {
        cache.cache_hits += 1;
        cache.tokens_reused += reuse as u64;
    }

    let checkpoint_len = checkpoint_prefix
        .map(|p| model.tokenizer.encode(p, true))
        .filter(|toks| {
            toks.len() >= 16
                && toks.len() <= max_reusable
                && prompt_tokens[..toks.len()] == toks[..]
        })
        .map(|toks| toks.len());
    let need_checkpoint = checkpoint_len.is_some_and(|cl| {
        cl > reuse
            && q4_st
                .system_checkpoint
                .as_ref()
                .is_none_or(|s| s.tokens != prompt_tokens[..cl])
    });

    let stop_seqs = sampler_cfg.stop.clone();
    let cancel_flag = sampler_cfg.cancel.clone();
    let is_cancelled = || cancel_flag.as_ref().is_some_and(|c| c.load(Ordering::Relaxed));
    let use_gpu_greedy =
        sampler_cfg.temperature <= 1e-5 && (sampler_cfg.repeat_penalty - 1.0).abs() <= 1e-4;
    let mut sampler = Sampler::new(sampler_cfg);
    let mut logits = if use_gpu_greedy {
        Vec::new()
    } else {
        vec![0.0f32; model.config.vocab_size]
    };
    let mut history = prompt_tokens.to_vec();
    let mut greedy_next_id = 0u32;

    let t_prefill = Instant::now();
    on_prefill(reuse, total_prompt, 0.0);

    let mut cursor = reuse;
    let mut cancelled = false;
    while cursor < total_prompt {
        if is_cancelled() {
            cancelled = true;
            break;
        }
        let mut tile_end = (cursor + QWEN4_PREFILL_TILE).min(total_prompt);
        if need_checkpoint
            && let Some(cl) = checkpoint_len
            && cursor < cl
            && tile_end > cl
        {
            tile_end = cl;
        }
        let is_last = tile_end == total_prompt;
        let slice = &prompt_tokens[cursor..tile_end];
        if cursor + slice.len() > max_seq {
            return Err(NkError::Bounds(format!(
                "prompt length {} exceeds max_seq {}",
                cursor + slice.len(),
                max_seq
            )));
        }
        greedy_next_id = forward_qwen4_batch(
            model,
            q4_st,
            slice,
            cursor,
            is_last,
            use_gpu_greedy,
            if is_last && !use_gpu_greedy {
                Some(&mut logits)
            } else {
                None
            },
        )?;
        cursor = tile_end;
        if need_checkpoint && checkpoint_len == Some(cursor) {
            q4_st.save_checkpoint(&prompt_tokens[..cursor])?;
        }
        let computed = cursor - reuse;
        let elapsed = t_prefill.elapsed().as_secs_f64().max(0.001);
        on_prefill(cursor, total_prompt, (computed as f64) / elapsed);
    }
    if !cancelled && total_prompt >= 16 {
        q4_st.save_turn_checkpoint(prompt_tokens)?;
    }
    let prefill_ms = t_prefill.elapsed().as_secs_f64() * 1000.0;

    let t_decode = Instant::now();
    let mut generated_tokens = 0usize;
    let mut full_text = String::new();
    let mut forwarded_tokens = prompt_tokens.to_vec();

    if !cancelled {
        for _ in 0..max_tokens {
            if is_cancelled() {
                cancelled = true;
                break;
            }
            let next_id = if use_gpu_greedy {
                greedy_next_id
            } else {
                sampler.sample(&mut logits, &history)
            };
            if model.tokenizer.is_stop_token(next_id) {
                break;
            }
            let piece = model.tokenizer.decode_token(next_id);
            full_text.push_str(&piece);
            if let Some(matched) = stop_seqs
                .iter()
                .find(|s| !s.is_empty() && full_text.ends_with(s.as_str()))
            {
                full_text.truncate(full_text.len() - matched.len());
                break;
            }
            on_token(&piece);
            history.push(next_id);
            generated_tokens += 1;

            if cursor >= max_seq {
                break;
            }
            greedy_next_id = forward_qwen4_batch(
                model,
                q4_st,
                &[next_id],
                cursor,
                true,
                use_gpu_greedy,
                if use_gpu_greedy { None } else { Some(&mut logits) },
            )?;
            cursor += 1;
            forwarded_tokens.push(next_id);
        }
    }
    let decode_ms = t_decode.elapsed().as_secs_f64() * 1000.0;
    cache.cached_tokens = if cancelled { Vec::new() } else { forwarded_tokens };

    Ok(GenerationStats {
        prompt_tokens: total_prompt,
        cached_prompt_tokens: reuse,
        generated_tokens,
        kv_compactions: 0,
        kv_tokens_evicted: 0,
        prefill_ms,
        decode_ms,
        text: full_text,
    })
}

/// Generic multi-threaded CPU MoE decode for mixed-quant layers (e.g. Unsloth `UD-Q4_K_M`
/// combining `IQ4_XS` / `Q4_K` / `Q5_K` / `Q6_K` experts). Runs in parallel across active experts.
#[allow(clippy::too_many_arguments)]
fn run_moe_generic_cpu_decode(
    tg: &nk_core::TensorView<'_>,
    tu: &nk_core::TensorView<'_>,
    td: &nk_core::TensorView<'_>,
    x: &[f32],
    top_idx: &[i32],
    top_w: &[f32],
    exp_ff: usize,
    dim: usize,
    out: &mut [f32],
) -> Result<()> {
    let gate_rb = tg.dtype.byte_size(dim)?;
    let up_rb = tu.dtype.byte_size(dim)?;
    let down_rb = td.dtype.byte_size(exp_ff)?;
    let gate_eb = exp_ff * gate_rb;
    let up_eb = exp_ff * up_rb;
    let down_eb = dim * down_rb;

    let k = top_idx.len();
    let partials: Vec<Vec<f32>> = std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(k);
        for slot in 0..k {
            let eid = top_idx[slot];
            let w = top_w[slot];
            handles.push(s.spawn(move || -> Result<Vec<f32>> {
                if eid < 0 {
                    return Ok(vec![0.0f32; dim]);
                }
                let e = eid as usize;
                let g_base = e * gate_eb;
                let u_base = e * up_eb;
                let d_base = e * down_eb;
                let mut act = vec![0.0f32; exp_ff];
                for r in 0..exp_ff {
                    let gv = vec_dot_scalar(tg.dtype, &tg.data[g_base + r * gate_rb..g_base + (r + 1) * gate_rb], x)?;
                    let uv = vec_dot_scalar(tu.dtype, &tu.data[u_base + r * up_rb..u_base + (r + 1) * up_rb], x)?;
                    act[r] = (gv / (1.0 + (-gv).exp())) * uv;
                }
                let mut local_out = vec![0.0f32; dim];
                for r in 0..dim {
                    let dv = vec_dot_scalar(td.dtype, &td.data[d_base + r * down_rb..d_base + (r + 1) * down_rb], &act)?;
                    local_out[r] = w * dv;
                }
                Ok(local_out)
            }));
        }
        let mut res = Vec::with_capacity(k);
        for h in handles {
            res.push(h.join().expect("generic moe decode worker panicked")?);
        }
        Ok::<_, NkError>(res)
    })?;

    out.fill(0.0);
    for p in &partials {
        for (o, &v) in out.iter_mut().zip(p.iter()) {
            *o += v;
        }
    }
    Ok(())
}

/// Generic multi-threaded CPU MoE prefill for mixed-quant layers (`IQ4_XS` / `Q4_K` / `Q5_K` / `Q6_K`).
#[allow(clippy::too_many_arguments)]
fn run_moe_generic_cpu_prefill(
    tg: &nk_core::TensorView<'_>,
    tu: &nk_core::TensorView<'_>,
    td: &nk_core::TensorView<'_>,
    h_x: &[f32],
    h_out: &mut [f32],
    active_exps: &[usize],
    exp_off: &[usize],
    flat_toks: &[u32],
    flat_ws: &[f32],
    dim: usize,
    exp_ff: usize,
) -> Result<()> {
    let gate_rb = tg.dtype.byte_size(dim)?;
    let up_rb = tu.dtype.byte_size(dim)?;
    let down_rb = td.dtype.byte_size(exp_ff)?;
    let gate_eb = exp_ff * gate_rb;
    let up_eb = exp_ff * up_rb;
    let down_eb = dim * down_rb;

    let n_threads = std::thread::available_parallelism()
        .map(|n| n.get().clamp(1, 16))
        .unwrap_or(8);
    let cursor = AtomicUsize::new(0);
    let out_len = h_out.len();
    let partials: Vec<Vec<f32>> = std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(n_threads);
        for _ in 0..n_threads {
            let cur = &cursor;
            handles.push(s.spawn(move || -> Result<Vec<f32>> {
                let mut local = vec![0.0f32; out_len];
                let mut act = vec![0.0f32; exp_ff];
                loop {
                    let idx = cur.fetch_add(1, Ordering::Relaxed);
                    if idx >= active_exps.len() {
                        break;
                    }
                    let eid = active_exps[idx];
                    let g_base = eid * gate_eb;
                    let u_base = eid * up_eb;
                    let d_base = eid * down_eb;
                    let beg = exp_off[eid];
                    let end = exp_off[eid + 1];
                    for p in beg..end {
                        let tok = flat_toks[p] as usize;
                        let w = flat_ws[p];
                        let xt = &h_x[tok * dim..(tok + 1) * dim];
                        for r in 0..exp_ff {
                            let gv = vec_dot_scalar(tg.dtype, &tg.data[g_base + r * gate_rb..g_base + (r + 1) * gate_rb], xt)?;
                            let uv = vec_dot_scalar(tu.dtype, &tu.data[u_base + r * up_rb..u_base + (r + 1) * up_rb], xt)?;
                            act[r] = (gv / (1.0 + (-gv).exp())) * uv;
                        }
                        let dst = &mut local[tok * dim..(tok + 1) * dim];
                        for r in 0..dim {
                            let dv = vec_dot_scalar(td.dtype, &td.data[d_base + r * down_rb..d_base + (r + 1) * down_rb], &act)?;
                            dst[r] += w * dv;
                        }
                    }
                }
                Ok(local)
            }));
        }
        let mut res = Vec::with_capacity(n_threads);
        for h in handles {
            res.push(h.join().expect("generic moe prefill worker panicked")?);
        }
        Ok::<_, NkError>(res)
    })?;

    for p in &partials {
        for (o, &v) in h_out.iter_mut().zip(p.iter()) {
            *o += v;
        }
    }
    Ok(())
}

#[cfg(test)]
mod spin_pool_tests {
    use super::*;

    #[test]
    fn cpu_moe_and_prefill_pools_have_no_lost_wakeup() {
        let dec_pool = CpuMoePool::new();
        let pre_pool = CpuPrefillPool::new();

        let dim = 256usize;
        let exp_ff = 256usize;
        let w_gate = vec![0u8; 2 * exp_ff * 144];
        let w_up = vec![0u8; 2 * exp_ff * 144];
        let w_down = vec![0u8; 2 * dim * 144];
        let x_q8k = vec![BlockQ8K::default(); 1];
        let mut act_q8k = vec![BlockQ8K::default(); 2];
        let mut out = vec![0.0f32; dim];

        // Hammer spin-to-sleep transition boundary across varied inter-arrival gaps!
        for iter in 0..400usize {
            if iter % 13 == 0 {
                std::thread::sleep(std::time::Duration::from_micros((iter % 17) as u64 * 120));
            }
            dec_pool.run_moe_decode(
                DType::Q4K,
                DType::Q4K,
                DType::Q4K,
                &w_gate,
                &w_up,
                &w_down,
                &x_q8k,
                &[0, 1],
                &[0.5, 0.5],
                exp_ff,
                dim,
                &mut act_q8k,
                &mut out,
            );
        }

        let h_x = vec![0.0f32; 4 * dim];
        let mut xq_pre = vec![BlockQ8K::default(); 4];
        let mut h_out = vec![0.0f32; 4 * dim];
        let locks: Vec<TokLock> = (0..4).map(|_| TokLock(AtomicBool::new(false))).collect();
        let active = [0usize, 1usize];
        let exp_off = [0usize, 2, 4];
        let flat_toks = [0u32, 1, 2, 3];
        let flat_ws = [0.5f32; 4];
        for iter in 0..200usize {
            if iter % 11 == 0 {
                std::thread::sleep(std::time::Duration::from_micros((iter % 13) as u64 * 100));
            }
            pre_pool.run_moe_prefill(
                DType::Q4K,
                DType::Q4K,
                DType::Q4K,
                &w_gate,
                &w_up,
                &w_down,
                &h_x,
                &mut xq_pre,
                &mut h_out,
                &active,
                &exp_off,
                &flat_toks,
                &flat_ws,
                &locks,
                4,
                dim,
                exp_ff,
            );
        }
    }
}
