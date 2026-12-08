//! Runtime-dispatched CPU SIMD backend (AVX2 + FMA + F16C, portable scalar fallback) + Rayon.

use forge_backend::{BackendInfo, ComputeBackend, RopeParams};
use forge_core::quant::{dequantize_row, vec_dot_scalar};
use forge_core::{DType, ForgeError, Result, TensorView};
use rayon::prelude::*;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SimdIsa {
    #[cfg(target_arch = "x86_64")]
    Avx2FmaF16c,
    Scalar,
}

#[derive(Debug)]
pub struct CpuBackend {
    isa: SimdIsa,
    pool: rayon::ThreadPool,
    threads: usize,
}

impl Default for CpuBackend {
    fn default() -> Self {
        Self::new()
    }
}

impl CpuBackend {
    pub fn new() -> Self {
        let isa = Self::detect_isa();
        let default_threads = std::thread::available_parallelism()
            .map(|n| n.get().min(8))
            .unwrap_or(4);
        let threads = std::env::var("FORGE_THREADS")
            .or_else(|_| std::env::var("RAYON_NUM_THREADS"))
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .filter(|&n| n > 0)
            .unwrap_or(default_threads);
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .expect("build cpu rayon pool");
        Self { isa, pool, threads }
    }

    fn detect_isa() -> SimdIsa {
        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma")
                && std::arch::is_x86_feature_detected!("f16c")
            {
                return SimdIsa::Avx2FmaF16c;
            }
        }
        SimdIsa::Scalar
    }

    #[inline]
    fn dot_row(&self, dtype: DType, raw: &[u8], x: &[f32]) -> Result<f32> {
        #[cfg(target_arch = "x86_64")]
        if self.isa == SimdIsa::Avx2FmaF16c {
            match dtype {
                DType::F32 => {
                    // SAFETY: `self.isa == Avx2FmaF16c` guarantees AVX2+FMA; `raw.len() >= x.len() * 4` checked by caller.
                    return Ok(unsafe { avx2::dot_f32(raw, x) });
                }
                DType::F16 => {
                    // SAFETY: `self.isa == Avx2FmaF16c` guarantees AVX2+FMA+F16C; `raw.len() >= x.len() * 2` checked by caller.
                    return Ok(unsafe { avx2::dot_f16(raw, x) });
                }
                DType::Q8_0 => {
                    // SAFETY: `self.isa == Avx2FmaF16c` guarantees AVX2+FMA+F16C; block alignment verified by caller.
                    return Ok(unsafe { avx2::dot_q8_0(raw, x) });
                }
                DType::Q4_0 => {
                    // SAFETY: `self.isa == Avx2FmaF16c` guarantees AVX2+FMA+F16C; block alignment verified by caller.
                    return Ok(unsafe { avx2::dot_q4_0(raw, x) });
                }
                DType::Q4K => {
                    // SAFETY: `self.isa == Avx2FmaF16c` guarantees AVX2+FMA+F16C; block alignment verified by caller.
                    return Ok(unsafe { avx2::dot_q4_k(raw, x) });
                }
                DType::Q6K => {
                    // SAFETY: `self.isa == Avx2FmaF16c` guarantees AVX2+FMA+F16C; block alignment verified by caller.
                    return Ok(unsafe { avx2::dot_q6_k(raw, x) });
                }
                _ => {}
            }
        }
        vec_dot_scalar(dtype, raw, x)
    }

    #[inline]
    fn dot_f32_slice(&self, w: &[f32], x: &[f32]) -> f32 {
        #[cfg(target_arch = "x86_64")]
        if self.isa == SimdIsa::Avx2FmaF16c {
            // SAFETY: `self.isa == Avx2FmaF16c` guarantees AVX2+FMA; slices have equal length.
            return unsafe { avx2::dot_f32_slice(w, x) };
        }
        w.iter().zip(x.iter()).map(|(&a, &b)| a * b).sum()
    }

    #[inline]
    fn dot_f32_4(&self, w: &[f32], x0: &[f32], x1: &[f32], x2: &[f32], x3: &[f32]) -> [f32; 4] {
        #[cfg(target_arch = "x86_64")]
        if self.isa == SimdIsa::Avx2FmaF16c {
            // SAFETY: `self.isa == Avx2FmaF16c` guarantees AVX2+FMA; all slices have equal length.
            return unsafe { avx2::dot_f32_4(w, x0, x1, x2, x3) };
        }
        let mut s0 = 0.0f32;
        let mut s1 = 0.0f32;
        let mut s2 = 0.0f32;
        let mut s3 = 0.0f32;
        for i in 0..w.len() {
            let wi = w[i];
            s0 += wi * x0[i];
            s1 += wi * x1[i];
            s2 += wi * x2[i];
            s3 += wi * x3[i];
        }
        [s0, s1, s2, s3]
    }
}

impl ComputeBackend for CpuBackend {
    fn info(&self) -> BackendInfo {
        let simd_isa = match self.isa {
            #[cfg(target_arch = "x86_64")]
            SimdIsa::Avx2FmaF16c => "x86_64 AVX2+FMA+F16C",
            SimdIsa::Scalar => "scalar",
        };
        BackendInfo {
            name: "cpu",
            device: format!("Host CPU ({} threads)", self.threads),
            simd_isa,
            threads: self.threads,
        }
    }

    fn matvec(&self, weight: &TensorView<'_>, x: &[f32], out: &mut [f32]) -> Result<()> {
        let rows = weight.rows();
        let cols = weight.cols();
        if x.len() != cols {
            return Err(ForgeError::Bounds(format!(
                "matvec input len {} != weight cols {}",
                x.len(),
                cols
            )));
        }
        if out.len() != rows {
            return Err(ForgeError::Bounds(format!(
                "matvec output len {} != weight rows {}",
                out.len(),
                rows
            )));
        }
        let stride = weight.row_bytes()?;
        let dtype = weight.dtype;
        let data = weight.data;

        // Fine-grained 8-row work-stealing chunks on our dedicated P-core-sized pool.
        let work = rows * cols;
        if work >= 32_768 && rows >= 32 && self.threads > 1 {
            self.pool.install(|| {
                out.par_chunks_mut(8).enumerate().try_for_each(|(chunk_idx, out_chunk)| -> Result<()> {
                    let base_row = chunk_idx * 8;
                    for (i, slot) in out_chunk.iter_mut().enumerate() {
                        let r = base_row + i;
                        let start = r * stride;
                        *slot = self.dot_row(dtype, &data[start..start + stride], x)?;
                    }
                    Ok(())
                })
            })?;
        } else {
            for (r, slot) in out.iter_mut().enumerate() {
                let start = r * stride;
                *slot = self.dot_row(dtype, &data[start..start + stride], x)?;
            }
        }
        Ok(())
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
        if batch == 1 {
            return self.matvec(weight, x, out);
        }
        let rows = weight.rows();
        let cols = weight.cols();
        if x.len() != batch * cols {
            return Err(ForgeError::Bounds(format!(
                "matvec_batch input len {} != batch({}) * cols({})",
                x.len(),
                batch,
                cols
            )));
        }
        if out.len() != batch * rows {
            return Err(ForgeError::Bounds(format!(
                "matvec_batch output len {} != batch({}) * rows({})",
                out.len(),
                batch,
                rows
            )));
        }
        let stride = weight.row_bytes()?;
        let dtype = weight.dtype;
        let data = weight.data;

        #[derive(Clone, Copy)]
        struct OutPtr(*mut f32);
        // SAFETY: Each parallel task owns a strictly disjoint range of row indices `r in 0..rows`,
        // and only writes to `t * rows + r` where `(t * rows + r) % rows == r`, so no two threads
        // ever access the same element.
        unsafe impl Sync for OutPtr {}
        unsafe impl Send for OutPtr {}

        let out_ptr = OutPtr(out.as_mut_ptr());
        let row_chunks = rows.div_ceil(8);

        let run_chunk = |chunk_idx: usize, row_buf: &mut Vec<f32>| -> Result<()> {
            let r_start = chunk_idx * 8;
            let r_end = (r_start + 8).min(rows);
            for r in r_start..r_end {
                let raw = &data[r * stride..(r + 1) * stride];
                dequantize_row(dtype, raw, row_buf)?;
                let mut t = 0usize;
                while t + 4 <= batch {
                    let x0 = &x[t * cols..(t + 1) * cols];
                    let x1 = &x[(t + 1) * cols..(t + 2) * cols];
                    let x2 = &x[(t + 2) * cols..(t + 3) * cols];
                    let x3 = &x[(t + 3) * cols..(t + 4) * cols];
                    let [d0, d1, d2, d3] = self.dot_f32_4(row_buf, x0, x1, x2, x3);
                    // SAFETY: `r < rows` and `t + 3 < batch`, and `r` is uniquely owned by this task.
                    unsafe {
                        let ptr = out_ptr;
                        *ptr.0.add(t * rows + r) = d0;
                        *ptr.0.add((t + 1) * rows + r) = d1;
                        *ptr.0.add((t + 2) * rows + r) = d2;
                        *ptr.0.add((t + 3) * rows + r) = d3;
                    }
                    t += 4;
                }
                while t < batch {
                    let xt = &x[t * cols..(t + 1) * cols];
                    let d = self.dot_f32_slice(row_buf, xt);
                    // SAFETY: `r < rows` and `t < batch`, and `r` is uniquely owned by this task.
                    unsafe {
                        let ptr = out_ptr;
                        *ptr.0.add(t * rows + r) = d;
                    }
                    t += 1;
                }
            }
            Ok(())
        };

        if rows >= 16 && self.threads > 1 {
            self.pool.install(|| {
                (0..row_chunks)
                    .into_par_iter()
                    .try_for_each_init(|| vec![0.0f32; cols], |row_buf, ci| run_chunk(ci, row_buf))
            })?;
        } else {
            let mut row_buf = vec![0.0f32; cols];
            for ci in 0..row_chunks {
                run_chunk(ci, &mut row_buf)?;
            }
        }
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
        if self.threads <= 1 {
            self.matvec(w1, x, out1)?;
            return self.matvec(w2, x, out2);
        }
        let s1 = w1.row_bytes()?;
        let s2 = w2.row_bytes()?;
        let d1 = w1.dtype;
        let d2 = w2.dtype;
        let b1 = w1.data;
        let b2 = w2.data;
        self.pool.install(|| {
            let (r1, r2) = rayon::join(
                || {
                    out1.par_chunks_mut(8).enumerate().try_for_each(|(ci, chunk)| -> Result<()> {
                        let base = ci * 8;
                        for (i, slot) in chunk.iter_mut().enumerate() {
                            let start = (base + i) * s1;
                            *slot = self.dot_row(d1, &b1[start..start + s1], x)?;
                        }
                        Ok(())
                    })
                },
                || {
                    out2.par_chunks_mut(8).enumerate().try_for_each(|(ci, chunk)| -> Result<()> {
                        let base = ci * 8;
                        for (i, slot) in chunk.iter_mut().enumerate() {
                            let start = (base + i) * s2;
                            *slot = self.dot_row(d2, &b2[start..start + s2], x)?;
                        }
                        Ok(())
                    })
                },
            );
            r1.and(r2)
        })
    }

    fn rmsnorm(&self, x: &[f32], weight: &[f32], eps: f32, out: &mut [f32]) {
        debug_assert_eq!(x.len(), weight.len());
        debug_assert_eq!(x.len(), out.len());
        let ss: f32 = x.iter().map(|&v| v * v).sum();
        let inv_rms = 1.0f32 / (ss / (x.len() as f32) + eps).sqrt();
        for ((o, &xv), &wv) in out.iter_mut().zip(x.iter()).zip(weight.iter()) {
            *o = xv * inv_rms * wv;
        }
    }

    fn rope(&self, vec: &mut [f32], p: RopeParams) {
        // Hoist sin/cos computation per frequency index across all heads (saves n_heads-1x trig calls).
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
        let inv = 1.0f32 / sum;
        for v in x.iter_mut() {
            *v *= inv;
        }
    }

    fn embed_lookup(&self, embd: &TensorView<'_>, token_id: usize, out: &mut [f32]) -> Result<()> {
        let row = embd.row_slice(token_id)?;
        dequantize_row(embd.dtype, row, out)
    }
}

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use std::arch::x86_64::*;
    use forge_core::f16_to_f32;
    use forge_core::quant::get_scale_min_k4;

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn hsum256_ps(v: __m256) -> f32 {
        let lo = _mm256_castps256_ps128(v);
        let hi = _mm256_extractf128_ps(v, 1);
        let sum4 = _mm_add_ps(lo, hi);
        let shuf = _mm_movehdup_ps(sum4);
        let sum2 = _mm_add_ps(sum4, shuf);
        let shuf2 = _mm_movehl_ps(shuf, sum2);
        let sum1 = _mm_add_ss(sum2, shuf2);
        _mm_cvtss_f32(sum1)
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn dot_f32(raw: &[u8], x: &[f32]) -> f32 {
        let n = x.len();
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut i = 0usize;
        let w_ptr = raw.as_ptr();
        let x_ptr = x.as_ptr();
        while i + 16 <= n {
            // SAFETY: `i + 16 <= n` guarantees 64 bytes readable from `w_ptr + i*4` and `x_ptr + i`.
            unsafe {
                let w0 = _mm256_loadu_ps(w_ptr.add(i * 4) as *const f32);
                let x0 = _mm256_loadu_ps(x_ptr.add(i));
                acc0 = _mm256_fmadd_ps(w0, x0, acc0);
                let w1 = _mm256_loadu_ps(w_ptr.add((i + 8) * 4) as *const f32);
                let x1 = _mm256_loadu_ps(x_ptr.add(i + 8));
                acc1 = _mm256_fmadd_ps(w1, x1, acc1);
            }
            i += 16;
        }
        acc0 = _mm256_add_ps(acc0, acc1);
        while i + 8 <= n {
            // SAFETY: `i + 8 <= n` guarantees 32 bytes readable.
            unsafe {
                let wv = _mm256_loadu_ps(w_ptr.add(i * 4) as *const f32);
                let xv = _mm256_loadu_ps(x_ptr.add(i));
                acc0 = _mm256_fmadd_ps(wv, xv, acc0);
            }
            i += 8;
        }
        // SAFETY: AVX2 enabled by target_feature.
        let mut sum = unsafe { hsum256_ps(acc0) };
        while i < n {
            let b = &raw[i * 4..i * 4 + 4];
            sum += f32::from_le_bytes([b[0], b[1], b[2], b[3]]) * x[i];
            i += 1;
        }
        sum
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn dot_f32_slice(w: &[f32], x: &[f32]) -> f32 {
        let n = w.len().min(x.len());
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut i = 0usize;
        let wp = w.as_ptr();
        let xp = x.as_ptr();
        while i + 16 <= n {
            // SAFETY: `i + 16 <= n` guarantees 16 f32s readable from both pointers.
            unsafe {
                acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(wp.add(i)), _mm256_loadu_ps(xp.add(i)), acc0);
                acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(wp.add(i + 8)), _mm256_loadu_ps(xp.add(i + 8)), acc1);
            }
            i += 16;
        }
        acc0 = _mm256_add_ps(acc0, acc1);
        while i + 8 <= n {
            // SAFETY: `i + 8 <= n` guarantees 8 f32s readable.
            unsafe {
                acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(wp.add(i)), _mm256_loadu_ps(xp.add(i)), acc0);
            }
            i += 8;
        }
        // SAFETY: AVX2 enabled by target_feature.
        let mut sum = unsafe { hsum256_ps(acc0) };
        while i < n {
            sum += w[i] * x[i];
            i += 1;
        }
        sum
    }

    /// 4-way batched F32 dot product: loads each 8-float weight vector ONCE from L1 cache
    /// and FMAs it against 4 input vectors simultaneously.
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn dot_f32_4(w: &[f32], x0: &[f32], x1: &[f32], x2: &[f32], x3: &[f32]) -> [f32; 4] {
        let n = w.len();
        let mut a0 = _mm256_setzero_ps();
        let mut a1 = _mm256_setzero_ps();
        let mut a2 = _mm256_setzero_ps();
        let mut a3 = _mm256_setzero_ps();
        let mut i = 0usize;
        let wp = w.as_ptr();
        let p0 = x0.as_ptr();
        let p1 = x1.as_ptr();
        let p2 = x2.as_ptr();
        let p3 = x3.as_ptr();
        while i + 8 <= n {
            // SAFETY: `i + 8 <= n` and caller verified all slices have length `n`.
            unsafe {
                let wv = _mm256_loadu_ps(wp.add(i));
                a0 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(p0.add(i)), a0);
                a1 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(p1.add(i)), a1);
                a2 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(p2.add(i)), a2);
                a3 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(p3.add(i)), a3);
            }
            i += 8;
        }
        // SAFETY: AVX2 enabled by target_feature.
        let (mut s0, mut s1, mut s2, mut s3) = unsafe {
            (hsum256_ps(a0), hsum256_ps(a1), hsum256_ps(a2), hsum256_ps(a3))
        };
        while i < n {
            let wi = w[i];
            s0 += wi * x0[i];
            s1 += wi * x1[i];
            s2 += wi * x2[i];
            s3 += wi * x3[i];
            i += 1;
        }
        [s0, s1, s2, s3]
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn dot_f16(raw: &[u8], x: &[f32]) -> f32 {
        let n = x.len();
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut i = 0usize;
        let w_ptr = raw.as_ptr();
        let x_ptr = x.as_ptr();
        while i + 16 <= n {
            // SAFETY: `i + 16 <= n` guarantees 32 bytes readable from `w_ptr + i*2` and 64 bytes from `x_ptr + i`.
            unsafe {
                let h0 = _mm_loadu_si128(w_ptr.add(i * 2) as *const __m128i);
                let w0 = _mm256_cvtph_ps(h0);
                let x0 = _mm256_loadu_ps(x_ptr.add(i));
                acc0 = _mm256_fmadd_ps(w0, x0, acc0);

                let h1 = _mm_loadu_si128(w_ptr.add((i + 8) * 2) as *const __m128i);
                let w1 = _mm256_cvtph_ps(h1);
                let x1 = _mm256_loadu_ps(x_ptr.add(i + 8));
                acc1 = _mm256_fmadd_ps(w1, x1, acc1);
            }
            i += 16;
        }
        acc0 = _mm256_add_ps(acc0, acc1);
        while i + 8 <= n {
            // SAFETY: `i + 8 <= n` guarantees 16 bytes from `w_ptr + i*2` and 32 bytes from `x_ptr + i`.
            unsafe {
                let h = _mm_loadu_si128(w_ptr.add(i * 2) as *const __m128i);
                let wv = _mm256_cvtph_ps(h);
                let xv = _mm256_loadu_ps(x_ptr.add(i));
                acc0 = _mm256_fmadd_ps(wv, xv, acc0);
            }
            i += 8;
        }
        // SAFETY: AVX2 enabled by target_feature.
        let mut sum = unsafe { hsum256_ps(acc0) };
        while i < n {
            let bits = u16::from_le_bytes([raw[i * 2], raw[i * 2 + 1]]);
            sum += f16_to_f32(bits) * x[i];
            i += 1;
        }
        sum
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn dot_q8_0(raw: &[u8], x: &[f32]) -> f32 {
        let mut total = _mm256_setzero_ps();
        for (blk, xs) in raw.chunks_exact(34).zip(x.chunks_exact(32)) {
            let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
            let vd = _mm256_set1_ps(d);
            let mut local = _mm256_setzero_ps();
            let q_ptr = blk.as_ptr().wrapping_add(2);
            let x_ptr = xs.as_ptr();
            for chunk in 0..4 {
                // SAFETY: `blk` has 34 bytes (32 i8 at offset 2), `xs` has 32 f32.
                unsafe {
                    let q8 = _mm_loadl_epi64(q_ptr.add(chunk * 8) as *const __m128i);
                    let q32 = _mm256_cvtepi8_epi32(q8);
                    let qf = _mm256_cvtepi32_ps(q32);
                    let xf = _mm256_loadu_ps(x_ptr.add(chunk * 8));
                    local = _mm256_fmadd_ps(qf, xf, local);
                }
            }
            total = _mm256_fmadd_ps(local, vd, total);
        }
        // SAFETY: AVX2 enabled by target_feature.
        unsafe { hsum256_ps(total) }
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn dot_q4_0(raw: &[u8], x: &[f32]) -> f32 {
        let mask_lo = _mm_set1_epi8(0x0F);
        let bias = _mm256_set1_epi32(8);
        let mut total = _mm256_setzero_ps();
        for (blk, xs) in raw.chunks_exact(18).zip(x.chunks_exact(32)) {
            let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
            let vd = _mm256_set1_ps(d);
            // SAFETY: `blk` has 18 bytes (16 packed bytes at offset 2), `xs` has 32 f32.
            unsafe {
                let packed = _mm_loadu_si128(blk.as_ptr().add(2) as *const __m128i);
                let lo_bytes = _mm_and_si128(packed, mask_lo);
                let hi_bytes = _mm_and_si128(_mm_srli_epi16(packed, 4), mask_lo);

                let lo0 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(lo_bytes), bias));
                let lo1 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(_mm_srli_si128(lo_bytes, 8)), bias));
                let hi0 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(hi_bytes), bias));
                let hi1 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(_mm_srli_si128(hi_bytes, 8)), bias));

                let x_ptr = xs.as_ptr();
                let mut local = _mm256_mul_ps(lo0, _mm256_loadu_ps(x_ptr));
                local = _mm256_fmadd_ps(lo1, _mm256_loadu_ps(x_ptr.add(8)), local);
                local = _mm256_fmadd_ps(hi0, _mm256_loadu_ps(x_ptr.add(16)), local);
                local = _mm256_fmadd_ps(hi1, _mm256_loadu_ps(x_ptr.add(24)), local);
                total = _mm256_fmadd_ps(local, vd, total);
            }
        }
        // SAFETY: AVX2 enabled by target_feature.
        unsafe { hsum256_ps(total) }
    }

    /// Vectorized AVX2+FMA Q4_K dot product (144 bytes / 256 elements per super-block).
    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn dot_q4_k(raw: &[u8], x: &[f32]) -> f32 {
        let mask_lo = _mm_set1_epi8(0x0F);
        let mut total = _mm256_setzero_ps();

        for (blk, xs) in raw.chunks_exact(144).zip(x.chunks_exact(256)) {
            let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
            let dmin = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
            let scales = &blk[4..16];
            let qs = blk.as_ptr().wrapping_add(16);
            let xp = xs.as_ptr();

            for g in 0..4 {
                let (sc1, m1) = get_scale_min_k4(g * 2, scales);
                let (sc2, m2) = get_scale_min_k4(g * 2 + 1, scales);
                let vd1 = _mm256_set1_ps(d * (sc1 as f32));
                let vm1 = _mm256_set1_ps(dmin * (m1 as f32));
                let vd2 = _mm256_set1_ps(d * (sc2 as f32));
                let vm2 = _mm256_set1_ps(dmin * (m2 as f32));

                let mut s1 = _mm256_setzero_ps();
                let mut x1 = _mm256_setzero_ps();
                let mut s2 = _mm256_setzero_ps();
                let mut x2 = _mm256_setzero_ps();

                let q_base = g * 32;
                let x_base = g * 64;
                for half in 0..2 {
                    // SAFETY: `q_base + half*16 + 16 <= 128` inside `qs`, and `x_base + 64 <= 256` inside `xs`.
                    unsafe {
                        let packed = _mm_loadu_si128(qs.add(q_base + half * 16) as *const __m128i);
                        let lo = _mm_and_si128(packed, mask_lo);
                        let hi = _mm_and_si128(_mm_srli_epi16(packed, 4), mask_lo);

                        let q_lo0 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo));
                        let q_lo1 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(lo, 8)));
                        let xv0 = _mm256_loadu_ps(xp.add(x_base + half * 16));
                        let xv1 = _mm256_loadu_ps(xp.add(x_base + half * 16 + 8));
                        s1 = _mm256_fmadd_ps(q_lo0, xv0, s1);
                        s1 = _mm256_fmadd_ps(q_lo1, xv1, s1);
                        x1 = _mm256_add_ps(x1, _mm256_add_ps(xv0, xv1));

                        let q_hi0 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi));
                        let q_hi1 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(hi, 8)));
                        let yv0 = _mm256_loadu_ps(xp.add(x_base + 32 + half * 16));
                        let yv1 = _mm256_loadu_ps(xp.add(x_base + 32 + half * 16 + 8));
                        s2 = _mm256_fmadd_ps(q_hi0, yv0, s2);
                        s2 = _mm256_fmadd_ps(q_hi1, yv1, s2);
                        x2 = _mm256_add_ps(x2, _mm256_add_ps(yv0, yv1));
                    }
                }
                total = _mm256_fmadd_ps(vd1, s1, total);
                total = _mm256_fnmadd_ps(vm1, x1, total);
                total = _mm256_fmadd_ps(vd2, s2, total);
                total = _mm256_fnmadd_ps(vm2, x2, total);
            }
        }
        // SAFETY: AVX2 enabled by target_feature.
        unsafe { hsum256_ps(total) }
    }

    /// Vectorized AVX2+FMA Q6_K dot product (210 bytes / 256 elements per super-block).
    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn dot_q6_k(raw: &[u8], x: &[f32]) -> f32 {
        let mask_lo4 = _mm_set1_epi8(0x0F);
        let mask_2b = _mm_set1_epi8(0x03);
        let bias32 = _mm256_set1_epi32(32);
        let mut total = _mm256_setzero_ps();

        for (blk, xs) in raw.chunks_exact(210).zip(x.chunks_exact(256)) {
            let ql = blk.as_ptr();
            let qh = blk.as_ptr().wrapping_add(128);
            let sc = &blk[192..208];
            let d = f16_to_f32(u16::from_le_bytes([blk[208], blk[209]]));
            let xp = xs.as_ptr();
            let mut blk_acc = _mm256_setzero_ps();

            for n in (0..256).step_by(128) {
                let ql_off = n / 2;
                let qh_off = n / 4;
                let sc_off = n / 16;
                for half in 0..2 {
                    let l = half * 16;
                    let is = half;
                    let vsc0 = _mm256_set1_ps(sc[sc_off + is] as i8 as f32);
                    let vsc2 = _mm256_set1_ps(sc[sc_off + is + 2] as i8 as f32);
                    let vsc4 = _mm256_set1_ps(sc[sc_off + is + 4] as i8 as f32);
                    let vsc6 = _mm256_set1_ps(sc[sc_off + is + 6] as i8 as f32);

                    // SAFETY: `ql_off + l + 48 <= 128`, `qh_off + l + 16 <= 64`, `n + l + 112 <= 256`.
                    unsafe {
                        let ql0 = _mm_loadu_si128(ql.add(ql_off + l) as *const __m128i);
                        let ql1 = _mm_loadu_si128(ql.add(ql_off + l + 32) as *const __m128i);
                        let qhv = _mm_loadu_si128(qh.add(qh_off + l) as *const __m128i);

                        let q1_b = _mm_or_si128(_mm_and_si128(ql0, mask_lo4), _mm_slli_epi16(_mm_and_si128(qhv, mask_2b), 4));
                        let q2_b = _mm_or_si128(_mm_and_si128(ql1, mask_lo4), _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qhv, 2), mask_2b), 4));
                        let q3_b = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(ql0, 4), mask_lo4), _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qhv, 4), mask_2b), 4));
                        let q4_b = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(ql1, 4), mask_lo4), _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qhv, 6), mask_2b), 4));

                        let mut acc = _mm256_setzero_ps();
                        for (qb, vsc, x_shift) in [(q1_b, vsc0, 0), (q2_b, vsc2, 32), (q3_b, vsc4, 64), (q4_b, vsc6, 96)] {
                            let f0 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(qb), bias32));
                            let f1 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(_mm_srli_si128(qb, 8)), bias32));
                            let m0 = _mm256_mul_ps(f0, _mm256_loadu_ps(xp.add(n + l + x_shift)));
                            let m1 = _mm256_mul_ps(f1, _mm256_loadu_ps(xp.add(n + l + x_shift + 8)));
                            acc = _mm256_fmadd_ps(vsc, _mm256_add_ps(m0, m1), acc);
                        }
                        blk_acc = _mm256_add_ps(blk_acc, acc);
                    }
                }
            }
            total = _mm256_fmadd_ps(_mm256_set1_ps(d), blk_acc, total);
        }
        // SAFETY: AVX2 enabled by target_feature.
        unsafe { hsum256_ps(total) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use forge_core::f32_to_f16;

    #[test]
    fn simd_matches_scalar_parity() {
        let be = CpuBackend::new();
        let x: Vec<f32> = (0..256).map(|i| ((i as f32) * 0.13).sin()).collect();
        let w_f32: Vec<f32> = (0..256).map(|i| ((i as f32) * 0.29).cos()).collect();
        let w_bytes: Vec<u8> = w_f32.iter().flat_map(|v| v.to_le_bytes()).collect();
        let tv_f32 = TensorView::new(DType::F32, &[256, 1], &w_bytes).unwrap();
        let mut out = [0.0f32; 1];
        be.matvec(&tv_f32, &x, &mut out).unwrap();
        let ref_v = vec_dot_scalar(DType::F32, &w_bytes, &x).unwrap();
        assert!((out[0] - ref_v).abs() < 1e-4, "F32 parity: {} vs {}", out[0], ref_v);

        let w_f16_bytes: Vec<u8> = w_f32.iter().flat_map(|&v| f32_to_f16(v).to_le_bytes()).collect();
        let tv_f16 = TensorView::new(DType::F16, &[256, 1], &w_f16_bytes).unwrap();
        be.matvec(&tv_f16, &x, &mut out).unwrap();
        let ref_f16 = vec_dot_scalar(DType::F16, &w_f16_bytes, &x).unwrap();
        assert!((out[0] - ref_f16).abs() < 1e-4, "F16 parity: {} vs {}", out[0], ref_f16);

        // Deterministic Q4_K block parity (144 bytes)
        let mut q4k = vec![0u8; 144];
        q4k[0..2].copy_from_slice(&f32_to_f16(0.25).to_le_bytes());
        q4k[2..4].copy_from_slice(&f32_to_f16(0.125).to_le_bytes());
        for (i, b) in q4k[4..].iter_mut().enumerate() {
            *b = ((i * 37 + 11) & 0xFF) as u8;
        }
        let tv_q4k = TensorView::new(DType::Q4K, &[256, 1], &q4k).unwrap();
        be.matvec(&tv_q4k, &x, &mut out).unwrap();
        let ref_q4k = vec_dot_scalar(DType::Q4K, &q4k, &x).unwrap();
        assert!((out[0] - ref_q4k).abs() < 1e-3, "Q4K parity: {} vs {}", out[0], ref_q4k);

        // Deterministic Q6_K block parity (210 bytes)
        let mut q6k = vec![0u8; 210];
        for (i, b) in q6k[0..208].iter_mut().enumerate() {
            *b = ((i * 53 + 7) & 0xFF) as u8;
        }
        q6k[208..210].copy_from_slice(&f32_to_f16(0.05).to_le_bytes());
        let tv_q6k = TensorView::new(DType::Q6K, &[256, 1], &q6k).unwrap();
        be.matvec(&tv_q6k, &x, &mut out).unwrap();
        let ref_q6k = vec_dot_scalar(DType::Q6K, &q6k, &x).unwrap();
        assert!((out[0] - ref_q6k).abs() < 1e-3, "Q6K parity: {} vs {}", out[0], ref_q6k);
    }

    #[test]
    fn matvec_batch_matches_matvec() {
        let be = CpuBackend::new();
        let rows = 20usize;
        let cols = 256usize;
        let batch = 7usize; // tests 4-wide path + 3 remainder tokens

        let mut q4k_data = vec![0u8; rows * 144];
        for r in 0..rows {
            let blk = &mut q4k_data[r * 144..(r + 1) * 144];
            blk[0..2].copy_from_slice(&f32_to_f16(0.2 + (r as f32) * 0.01).to_le_bytes());
            blk[2..4].copy_from_slice(&f32_to_f16(0.1).to_le_bytes());
            for (i, b) in blk[4..].iter_mut().enumerate() {
                *b = ((r * 31 + i * 17 + 5) & 0xFF) as u8;
            }
        }
        let tv = TensorView::new(DType::Q4K, &[cols, rows], &q4k_data).unwrap();
        let x: Vec<f32> = (0..batch * cols)
            .map(|i| ((i as f32) * 0.07).sin())
            .collect();

        let mut batch_out = vec![0.0f32; batch * rows];
        be.matvec_batch(&tv, &x, &mut batch_out, batch).unwrap();

        let mut single_out = vec![0.0f32; rows];
        for t in 0..batch {
            be.matvec(&tv, &x[t * cols..(t + 1) * cols], &mut single_out).unwrap();
            for r in 0..rows {
                let diff = (batch_out[t * rows + r] - single_out[r]).abs();
                assert!(diff < 1e-3, "batch mismatch at t={t} r={r}: {} vs {}", batch_out[t * rows + r], single_out[r]);
            }
        }
    }
}
