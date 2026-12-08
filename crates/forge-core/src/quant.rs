//! Exact GGML-compatible quantized block dequantization and scalar reference dot products.
//!
//! Covers F32, F16, BF16, Q4_0, Q4_1, Q5_0, Q8_0, Q4_K, Q5_K, Q6_K — which accounts
//! for virtually all Ollama and Hugging Face GGUF models.

use crate::dtype::{DType, bf16_to_f32, f16_to_f32};
use crate::error::{ForgeError, Result};

#[inline]
fn read_u16_le(b: &[u8]) -> u16 {
    u16::from_le_bytes([b[0], b[1]])
}

#[inline]
fn read_u32_le(b: &[u8]) -> u32 {
    u32::from_le_bytes([b[0], b[1], b[2], b[3]])
}

#[inline]
fn read_f32_le(b: &[u8]) -> f32 {
    f32::from_le_bytes([b[0], b[1], b[2], b[3]])
}

/// Helper to unpack GGML K-quant 6-bit scale & min from `scales[12]` for sub-block `j` (`0..8`).
#[inline]
pub fn get_scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        let d = (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4);
        let m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
        (d, m)
    }
}

/// Dequantize a single row of `dtype` bytes into `out` (`out.len()` elements).
pub fn dequantize_row(dtype: DType, raw: &[u8], out: &mut [f32]) -> Result<()> {
    let expected = dtype.byte_size(out.len())?;
    if raw.len() < expected {
        return Err(ForgeError::Bounds(format!(
            "dequantize_row: got {} bytes, need {}",
            raw.len(),
            expected
        )));
    }
    match dtype {
        DType::F32 => {
            for (o, chunk) in out.iter_mut().zip(raw.chunks_exact(4)) {
                *o = read_f32_le(chunk);
            }
        }
        DType::F16 => {
            for (o, chunk) in out.iter_mut().zip(raw.chunks_exact(2)) {
                *o = f16_to_f32(read_u16_le(chunk));
            }
        }
        DType::BF16 => {
            for (o, chunk) in out.iter_mut().zip(raw.chunks_exact(2)) {
                *o = bf16_to_f32(read_u16_le(chunk));
            }
        }
        DType::Q4_0 => {
            for (blk, dst) in raw.chunks_exact(18).zip(out.chunks_exact_mut(32)) {
                let d = f16_to_f32(read_u16_le(&blk[0..2]));
                let qs = &blk[2..18];
                for i in 0..16 {
                    let lo = (qs[i] & 0x0F) as i32 - 8;
                    let hi = (qs[i] >> 4) as i32 - 8;
                    dst[i] = (lo as f32) * d;
                    dst[i + 16] = (hi as f32) * d;
                }
            }
        }
        DType::Q4_1 => {
            for (blk, dst) in raw.chunks_exact(20).zip(out.chunks_exact_mut(32)) {
                let d = f16_to_f32(read_u16_le(&blk[0..2]));
                let m = f16_to_f32(read_u16_le(&blk[2..4]));
                let qs = &blk[4..20];
                for i in 0..16 {
                    let lo = (qs[i] & 0x0F) as f32;
                    let hi = (qs[i] >> 4) as f32;
                    dst[i] = lo * d + m;
                    dst[i + 16] = hi * d + m;
                }
            }
        }
        DType::Q5_0 => {
            for (blk, dst) in raw.chunks_exact(22).zip(out.chunks_exact_mut(32)) {
                let d = f16_to_f32(read_u16_le(&blk[0..2]));
                let qh = read_u32_le(&blk[2..6]);
                let qs = &blk[6..22];
                for i in 0..16 {
                    let xh_0 = (((qh >> i) & 1) << 4) as i32;
                    let xh_1 = (((qh >> (i + 16)) & 1) << 4) as i32;
                    let x0 = ((qs[i] & 0x0F) as i32 | xh_0) - 16;
                    let x1 = ((qs[i] >> 4) as i32 | xh_1) - 16;
                    dst[i] = (x0 as f32) * d;
                    dst[i + 16] = (x1 as f32) * d;
                }
            }
        }
        DType::Q8_0 => {
            for (blk, dst) in raw.chunks_exact(34).zip(out.chunks_exact_mut(32)) {
                let d = f16_to_f32(read_u16_le(&blk[0..2]));
                for i in 0..32 {
                    dst[i] = (blk[2 + i] as i8 as f32) * d;
                }
            }
        }
        DType::Q3K => {
            const KMASK1: u32 = 0x0303_0303;
            const KMASK2: u32 = 0x0f0f_0f0f;
            for (blk, dst) in raw.chunks_exact(110).zip(out.chunks_exact_mut(256)) {
                let hmask = &blk[0..32];
                let qs = &blk[32..96];
                let sc_raw = &blk[96..108];
                let d_all = f16_to_f32(read_u16_le(&blk[108..110]));
                let a0 = read_u32_le(&sc_raw[0..4]);
                let a1 = read_u32_le(&sc_raw[4..8]);
                let tmp = read_u32_le(&sc_raw[8..12]);
                let aux = [
                    (a0 & KMASK2) | ((tmp & KMASK1) << 4),
                    (a1 & KMASK2) | (((tmp >> 2) & KMASK1) << 4),
                    ((a0 >> 4) & KMASK2) | (((tmp >> 4) & KMASK1) << 4),
                    ((a1 >> 4) & KMASK2) | (((tmp >> 6) & KMASK1) << 4),
                ];
                let mut scales = [0i8; 16];
                for (i, &w) in aux.iter().enumerate() {
                    let bs = w.to_le_bytes();
                    for j in 0..4 {
                        scales[i * 4 + j] = (bs[j] as i32 - 32) as i8;
                    }
                }
                let mut is = 0usize;
                let mut m: u8 = 1;
                let mut out_off = 0usize;
                for n in 0..2 {
                    let q = &qs[n * 32..n * 32 + 32];
                    for j in 0..4 {
                        let shift = j * 2;
                        let dl1 = d_all * (scales[is] as f32);
                        is += 1;
                        for l in 0..16 {
                            let q3 = ((q[l] >> shift) & 3) as i32 - if (hmask[l] & m) != 0 { 0 } else { 4 };
                            dst[out_off + l] = dl1 * (q3 as f32);
                        }
                        out_off += 16;
                        let dl2 = d_all * (scales[is] as f32);
                        is += 1;
                        for l in 0..16 {
                            let q3 = ((q[l + 16] >> shift) & 3) as i32 - if (hmask[l + 16] & m) != 0 { 0 } else { 4 };
                            dst[out_off + l] = dl2 * (q3 as f32);
                        }
                        out_off += 16;
                        m = m.wrapping_shl(1);
                    }
                }
            }
        }
        DType::Q4K => {
            for (blk, dst) in raw.chunks_exact(144).zip(out.chunks_exact_mut(256)) {
                let d = f16_to_f32(read_u16_le(&blk[0..2]));
                let dmin = f16_to_f32(read_u16_le(&blk[2..4]));
                let scales = &blk[4..16];
                let qs = &blk[16..144];
                let mut is = 0usize;
                let mut q_off = 0usize;
                let mut out_off = 0usize;
                for _ in 0..4 {
                    let (sc1, m1) = get_scale_min_k4(is, scales);
                    let d1 = d * (sc1 as f32);
                    let min1 = dmin * (m1 as f32);
                    let (sc2, m2) = get_scale_min_k4(is + 1, scales);
                    let d2 = d * (sc2 as f32);
                    let min2 = dmin * (m2 as f32);
                    for l in 0..32 {
                        dst[out_off + l] = d1 * ((qs[q_off + l] & 0x0F) as f32) - min1;
                    }
                    for l in 0..32 {
                        dst[out_off + 32 + l] = d2 * ((qs[q_off + l] >> 4) as f32) - min2;
                    }
                    q_off += 32;
                    out_off += 64;
                    is += 2;
                }
            }
        }
        DType::Q5K => {
            for (blk, dst) in raw.chunks_exact(176).zip(out.chunks_exact_mut(256)) {
                let d = f16_to_f32(read_u16_le(&blk[0..2]));
                let dmin = f16_to_f32(read_u16_le(&blk[2..4]));
                let scales = &blk[4..16];
                let qh = &blk[16..48];
                let qs = &blk[48..176];
                let mut is = 0usize;
                let mut u1: u8 = 1;
                let mut u2: u8 = 2;
                let mut q_off = 0usize;
                let mut out_off = 0usize;
                for _ in 0..4 {
                    let (sc1, m1) = get_scale_min_k4(is, scales);
                    let d1 = d * (sc1 as f32);
                    let min1 = dmin * (m1 as f32);
                    let (sc2, m2) = get_scale_min_k4(is + 1, scales);
                    let d2 = d * (sc2 as f32);
                    let min2 = dmin * (m2 as f32);
                    for l in 0..32 {
                        let hi = if (qh[l] & u1) != 0 { 16 } else { 0 };
                        dst[out_off + l] = d1 * (((qs[q_off + l] & 0x0F) + hi) as f32) - min1;
                    }
                    for l in 0..32 {
                        let hi = if (qh[l] & u2) != 0 { 16 } else { 0 };
                        dst[out_off + 32 + l] = d2 * (((qs[q_off + l] >> 4) + hi) as f32) - min2;
                    }
                    q_off += 32;
                    out_off += 64;
                    is += 2;
                    u1 <<= 2;
                    u2 <<= 2;
                }
            }
        }
        DType::Q6K => {
            for (blk, dst) in raw.chunks_exact(210).zip(out.chunks_exact_mut(256)) {
                let ql = &blk[0..128];
                let qh = &blk[128..192];
                let sc = &blk[192..208];
                let d = f16_to_f32(read_u16_le(&blk[208..210]));
                for n in (0..256).step_by(128) {
                    let ql_off = n / 2;
                    let qh_off = n / 4;
                    let sc_off = n / 16;
                    for l in 0..32 {
                        let is = l / 16;
                        let q1 = (((ql[ql_off + l] & 0x0F) | ((qh[qh_off + l] & 3) << 4)) as i32) - 32;
                        let q2 = (((ql[ql_off + l + 32] & 0x0F) | (((qh[qh_off + l] >> 2) & 3) << 4)) as i32) - 32;
                        let q3 = (((ql[ql_off + l] >> 4) | (((qh[qh_off + l] >> 4) & 3) << 4)) as i32) - 32;
                        let q4 = (((ql[ql_off + l + 32] >> 4) | (((qh[qh_off + l] >> 6) & 3) << 4)) as i32) - 32;
                        dst[n + l] = d * (sc[sc_off + is] as i8 as f32) * (q1 as f32);
                        dst[n + l + 32] = d * (sc[sc_off + is + 2] as i8 as f32) * (q2 as f32);
                        dst[n + l + 64] = d * (sc[sc_off + is + 4] as i8 as f32) * (q3 as f32);
                        dst[n + l + 96] = d * (sc[sc_off + is + 6] as i8 as f32) * (q4 as f32);
                    }
                }
            }
        }
        other => {
            return Err(ForgeError::UnsupportedDType(format!(
                "dequantize_row not implemented for {other:?}"
            )));
        }
    }
    Ok(())
}

/// Portable scalar reference dot product: quantized row `raw` (in `dtype`) dot `x: &[f32]`.
/// Used both as portable fallback and as golden numerical truth for SIMD/CUDA/Vulkan parity tests.
pub fn vec_dot_scalar(dtype: DType, raw: &[u8], x: &[f32]) -> Result<f32> {
    let n = x.len();
    let expected = dtype.byte_size(n)?;
    if raw.len() < expected {
        return Err(ForgeError::Bounds(format!(
            "vec_dot_scalar: got {} bytes, need {}",
            raw.len(),
            expected
        )));
    }
    let mut sum = 0.0f32;
    match dtype {
        DType::F32 => {
            for (chunk, &xv) in raw.chunks_exact(4).zip(x.iter()) {
                sum += read_f32_le(chunk) * xv;
            }
        }
        DType::F16 => {
            for (chunk, &xv) in raw.chunks_exact(2).zip(x.iter()) {
                sum += f16_to_f32(read_u16_le(chunk)) * xv;
            }
        }
        DType::BF16 => {
            for (chunk, &xv) in raw.chunks_exact(2).zip(x.iter()) {
                sum += bf16_to_f32(read_u16_le(chunk)) * xv;
            }
        }
        DType::Q4_0 => {
            for (blk, xs) in raw.chunks_exact(18).zip(x.chunks_exact(32)) {
                let d = f16_to_f32(read_u16_le(&blk[0..2]));
                let qs = &blk[2..18];
                let mut local = 0.0f32;
                for i in 0..16 {
                    let lo = ((qs[i] & 0x0F) as i32 - 8) as f32;
                    let hi = ((qs[i] >> 4) as i32 - 8) as f32;
                    local += lo * xs[i] + hi * xs[i + 16];
                }
                sum += local * d;
            }
        }
        DType::Q4_1 => {
            for (blk, xs) in raw.chunks_exact(20).zip(x.chunks_exact(32)) {
                let d = f16_to_f32(read_u16_le(&blk[0..2]));
                let m = f16_to_f32(read_u16_le(&blk[2..4]));
                let qs = &blk[4..20];
                let mut s_q = 0.0f32;
                let mut s_x = 0.0f32;
                for i in 0..16 {
                    let lo = (qs[i] & 0x0F) as f32;
                    let hi = (qs[i] >> 4) as f32;
                    s_q += lo * xs[i] + hi * xs[i + 16];
                    s_x += xs[i] + xs[i + 16];
                }
                sum += s_q * d + s_x * m;
            }
        }
        DType::Q5_0 => {
            for (blk, xs) in raw.chunks_exact(22).zip(x.chunks_exact(32)) {
                let d = f16_to_f32(read_u16_le(&blk[0..2]));
                let qh = read_u32_le(&blk[2..6]);
                let qs = &blk[6..22];
                let mut local = 0.0f32;
                for i in 0..16 {
                    let xh_0 = (((qh >> i) & 1) << 4) as i32;
                    let xh_1 = (((qh >> (i + 16)) & 1) << 4) as i32;
                    let x0 = (((qs[i] & 0x0F) as i32 | xh_0) - 16) as f32;
                    let x1 = (((qs[i] >> 4) as i32 | xh_1) - 16) as f32;
                    local += x0 * xs[i] + x1 * xs[i + 16];
                }
                sum += local * d;
            }
        }
        DType::Q8_0 => {
            for (blk, xs) in raw.chunks_exact(34).zip(x.chunks_exact(32)) {
                let d = f16_to_f32(read_u16_le(&blk[0..2]));
                let mut local = 0.0f32;
                for i in 0..32 {
                    local += (blk[2 + i] as i8 as f32) * xs[i];
                }
                sum += local * d;
            }
        }
        DType::Q4K => {
            for (blk, xs) in raw.chunks_exact(144).zip(x.chunks_exact(256)) {
                let d = f16_to_f32(read_u16_le(&blk[0..2]));
                let dmin = f16_to_f32(read_u16_le(&blk[2..4]));
                let scales = &blk[4..16];
                let qs = &blk[16..144];
                let mut is = 0usize;
                let mut q_off = 0usize;
                let mut x_off = 0usize;
                for _ in 0..4 {
                    let (sc1, m1) = get_scale_min_k4(is, scales);
                    let d1 = d * (sc1 as f32);
                    let min1 = dmin * (m1 as f32);
                    let (sc2, m2) = get_scale_min_k4(is + 1, scales);
                    let d2 = d * (sc2 as f32);
                    let min2 = dmin * (m2 as f32);
                    let mut s1 = 0.0f32;
                    let mut x1 = 0.0f32;
                    for l in 0..32 {
                        let xv = xs[x_off + l];
                        s1 += ((qs[q_off + l] & 0x0F) as f32) * xv;
                        x1 += xv;
                    }
                    let mut s2 = 0.0f32;
                    let mut x2 = 0.0f32;
                    for l in 0..32 {
                        let xv = xs[x_off + 32 + l];
                        s2 += ((qs[q_off + l] >> 4) as f32) * xv;
                        x2 += xv;
                    }
                    sum += d1 * s1 - min1 * x1 + d2 * s2 - min2 * x2;
                    q_off += 32;
                    x_off += 64;
                    is += 2;
                }
            }
        }
        DType::Q5K => {
            for (blk, xs) in raw.chunks_exact(176).zip(x.chunks_exact(256)) {
                let d = f16_to_f32(read_u16_le(&blk[0..2]));
                let dmin = f16_to_f32(read_u16_le(&blk[2..4]));
                let scales = &blk[4..16];
                let qh = &blk[16..48];
                let qs = &blk[48..176];
                let mut is = 0usize;
                let mut u1: u8 = 1;
                let mut u2: u8 = 2;
                let mut q_off = 0usize;
                let mut x_off = 0usize;
                for _ in 0..4 {
                    let (sc1, m1) = get_scale_min_k4(is, scales);
                    let d1 = d * (sc1 as f32);
                    let min1 = dmin * (m1 as f32);
                    let (sc2, m2) = get_scale_min_k4(is + 1, scales);
                    let d2 = d * (sc2 as f32);
                    let min2 = dmin * (m2 as f32);
                    let mut s1 = 0.0f32;
                    let mut x1 = 0.0f32;
                    for l in 0..32 {
                        let hi = if (qh[l] & u1) != 0 { 16 } else { 0 };
                        let xv = xs[x_off + l];
                        s1 += (((qs[q_off + l] & 0x0F) + hi) as f32) * xv;
                        x1 += xv;
                    }
                    let mut s2 = 0.0f32;
                    let mut x2 = 0.0f32;
                    for l in 0..32 {
                        let hi = if (qh[l] & u2) != 0 { 16 } else { 0 };
                        let xv = xs[x_off + 32 + l];
                        s2 += (((qs[q_off + l] >> 4) + hi) as f32) * xv;
                        x2 += xv;
                    }
                    sum += d1 * s1 - min1 * x1 + d2 * s2 - min2 * x2;
                    q_off += 32;
                    x_off += 64;
                    is += 2;
                    u1 <<= 2;
                    u2 <<= 2;
                }
            }
        }
        DType::Q3K => {
            let mut buf = [0.0f32; 256];
            for (blk, xs) in raw.chunks_exact(110).zip(x.chunks_exact(256)) {
                dequantize_row(DType::Q3K, blk, &mut buf)?;
                let mut local = 0.0f32;
                for (&w, &xv) in buf.iter().zip(xs.iter()) {
                    local += w * xv;
                }
                sum += local;
            }
        }
        DType::Q6K => {
            for (blk, xs) in raw.chunks_exact(210).zip(x.chunks_exact(256)) {
                let ql = &blk[0..128];
                let qh = &blk[128..192];
                let sc = &blk[192..208];
                let d = f16_to_f32(read_u16_le(&blk[208..210]));
                let mut local = 0.0f32;
                for n in (0..256).step_by(128) {
                    let ql_off = n / 2;
                    let qh_off = n / 4;
                    let sc_off = n / 16;
                    for l in 0..32 {
                        let is = l / 16;
                        let q1 = (((ql[ql_off + l] & 0x0F) | ((qh[qh_off + l] & 3) << 4)) as i32) - 32;
                        let q2 = (((ql[ql_off + l + 32] & 0x0F) | (((qh[qh_off + l] >> 2) & 3) << 4)) as i32) - 32;
                        let q3 = (((ql[ql_off + l] >> 4) | (((qh[qh_off + l] >> 4) & 3) << 4)) as i32) - 32;
                        let q4 = (((ql[ql_off + l + 32] >> 4) | (((qh[qh_off + l] >> 6) & 3) << 4)) as i32) - 32;
                        local += (sc[sc_off + is] as i8 as f32) * (q1 as f32) * xs[n + l]
                            + (sc[sc_off + is + 2] as i8 as f32) * (q2 as f32) * xs[n + l + 32]
                            + (sc[sc_off + is + 4] as i8 as f32) * (q3 as f32) * xs[n + l + 64]
                            + (sc[sc_off + is + 6] as i8 as f32) * (q4 as f32) * xs[n + l + 96];
                    }
                }
                sum += d * local;
            }
        }
        other => {
            return Err(ForgeError::UnsupportedDType(format!(
                "vec_dot_scalar not implemented for {other:?}"
            )));
        }
    }
    Ok(sum)
}
