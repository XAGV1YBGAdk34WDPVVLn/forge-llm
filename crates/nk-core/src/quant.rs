//! Exact GGML-compatible quantized block dequantization and scalar reference dot products.
//!
//! Covers F32, F16, BF16, Q4_0, Q4_1, Q5_0, Q8_0, Q4_K, Q5_K, Q6_K — which accounts
//! for virtually all Ollama and Hugging Face GGUF models.

use crate::dtype::{DType, bf16_to_f32, f16_to_f32};
use crate::error::{NkError, Result};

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

/// Non-linear 4-bit quantization lookup table (`GGML_TYPE_IQ4_NL`, 18 bytes / 32 elements).
pub const KVALUES_IQ4NL: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

/// Dequantize a single row of `dtype` bytes into `out` (`out.len()` elements).
pub fn dequantize_row(dtype: DType, raw: &[u8], out: &mut [f32]) -> Result<()> {
    let expected = dtype.byte_size(out.len())?;
    if raw.len() < expected {
        return Err(NkError::Bounds(format!(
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
        DType::IQ4NL => {
            for (blk, dst) in raw.chunks_exact(18).zip(out.chunks_exact_mut(32)) {
                let d = f16_to_f32(read_u16_le(&blk[0..2]));
                let qs = &blk[2..18];
                for i in 0..16 {
                    let lo = KVALUES_IQ4NL[(qs[i] & 0x0F) as usize] as f32;
                    let hi = KVALUES_IQ4NL[(qs[i] >> 4) as usize] as f32;
                    dst[i] = lo * d;
                    dst[i + 16] = hi * d;
                }
            }
        }
        DType::IQ4XS => {
            // llama.cpp `block_iq4_xs` (136 bytes / 256 elements):
            //   d: f16 [0..2], scales_h: u16 [2..4], scales_l: [u8; 4] [4..8], qs: [u8; 128] [8..136]
            for (blk, dst) in raw.chunks_exact(136).zip(out.chunks_exact_mut(256)) {
                let d = f16_to_f32(read_u16_le(&blk[0..2]));
                let scales_h = read_u16_le(&blk[2..4]);
                let scales_l = &blk[4..8];
                let qs = &blk[8..136];
                for ib in 0..8 {
                    let lo4 = ((scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0F) as i32;
                    let hi2 = (((scales_h >> (2 * ib)) & 3) as i32) << 4;
                    let dl = d * ((lo4 | hi2) - 32) as f32;
                    let q = &qs[ib * 16..(ib + 1) * 16];
                    let base = ib * 32;
                    for j in 0..16 {
                        dst[base + j] = dl * (KVALUES_IQ4NL[(q[j] & 0x0F) as usize] as f32);
                        dst[base + 16 + j] = dl * (KVALUES_IQ4NL[(q[j] >> 4) as usize] as f32);
                    }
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
            return Err(NkError::UnsupportedDType(format!(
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
        return Err(NkError::Bounds(format!(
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
        DType::IQ4NL => {
            for (blk, xs) in raw.chunks_exact(18).zip(x.chunks_exact(32)) {
                let d = f16_to_f32(read_u16_le(&blk[0..2]));
                let qs = &blk[2..18];
                let mut local = 0.0f32;
                for i in 0..16 {
                    let lo = KVALUES_IQ4NL[(qs[i] & 0x0F) as usize] as f32;
                    let hi = KVALUES_IQ4NL[(qs[i] >> 4) as usize] as f32;
                    local += lo * xs[i] + hi * xs[i + 16];
                }
                sum += local * d;
            }
        }
        DType::IQ4XS => {
            for (blk, xs) in raw.chunks_exact(136).zip(x.chunks_exact(256)) {
                let d = f16_to_f32(read_u16_le(&blk[0..2]));
                let scales_h = read_u16_le(&blk[2..4]);
                let scales_l = &blk[4..8];
                let qs = &blk[8..136];
                for ib in 0..8 {
                    let lo4 = ((scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0F) as i32;
                    let hi2 = (((scales_h >> (2 * ib)) & 3) as i32) << 4;
                    let dl = d * ((lo4 | hi2) - 32) as f32;
                    let q = &qs[ib * 16..(ib + 1) * 16];
                    let xb = &xs[ib * 32..(ib + 1) * 32];
                    let mut local = 0.0f32;
                    for j in 0..16 {
                        let lo = KVALUES_IQ4NL[(q[j] & 0x0F) as usize] as f32;
                        let hi = KVALUES_IQ4NL[(q[j] >> 4) as usize] as f32;
                        local += lo * xb[j] + hi * xb[j + 16];
                    }
                    sum += local * dl;
                }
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
            return Err(NkError::UnsupportedDType(format!(
                "vec_dot_scalar not implemented for {other:?}"
            )));
        }
    }
    Ok(sum)
}


/// 256-element `Q8_K` quantized activation block for fast AVX2 integer `Q4_K x Q8_K` CPU MoE decode.
#[repr(C, align(32))]
#[derive(Debug, Clone, Copy)]
pub struct BlockQ8K {
    pub d: f32,
    pub qs: [i8; 256],
    pub bsums: [i16; 16],
}

impl Default for BlockQ8K {
    fn default() -> Self {
        Self {
            d: 0.0,
            qs: [0; 256],
            bsums: [0; 16],
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn quantize_block_q8_k_avx2(xs: &[f32], blk: &mut BlockQ8K) {
    use std::arch::x86_64::*;

    let xp = xs.as_ptr();
    let abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFF_FFFFu32 as i32));
    let mut amax_v = _mm256_setzero_ps();
    // SAFETY: `xs.len() >= 256`; 32 iterations of 8 floats cover `0..256`.
    unsafe {
        for i in 0..32 {
            let v = _mm256_loadu_ps(xp.add(i * 8));
            amax_v = _mm256_max_ps(amax_v, _mm256_and_ps(v, abs_mask));
        }
    }
    let hi = _mm256_extractf128_ps(amax_v, 1);
    let lo = _mm256_castps256_ps128(amax_v);
    let m4 = _mm_max_ps(lo, hi);
    let m2 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
    let m1 = _mm_max_ss(m2, _mm_shuffle_ps(m2, m2, 1));
    let amax = _mm_cvtss_f32(m1);

    let d = amax / 127.0;
    let inv_d = if d > 0.0 { 1.0 / d } else { 0.0 };
    blk.d = d;

    let v_inv_d = _mm256_set1_ps(inv_d);
    let c_127 = _mm256_set1_ps(127.0);
    let c_n127 = _mm256_set1_ps(-127.0);
    let ones16 = _mm256_set1_epi16(1);
    let qs_p = blk.qs.as_mut_ptr();

    for (g, bsum_slot) in blk.bsums.iter_mut().enumerate() {
        // SAFETY: `g * 16 + 16 <= 256` inside `xs` and `blk.qs`.
        unsafe {
            let v0 = _mm256_loadu_ps(xp.add(g * 16));
            let v1 = _mm256_loadu_ps(xp.add(g * 16 + 8));
            let q0 = _mm256_cvtps_epi32(_mm256_max_ps(c_n127, _mm256_min_ps(c_127, _mm256_mul_ps(v0, v_inv_d))));
            let q1 = _mm256_cvtps_epi32(_mm256_max_ps(c_n127, _mm256_min_ps(c_127, _mm256_mul_ps(v1, v_inv_d))));
            // Pack [q0_lo, q1_lo, q0_hi, q1_hi] -> permute to [q0_lo, q0_hi, q1_lo, q1_hi] (16 contiguous i16)
            let p16 = _mm256_permute4x64_epi64(_mm256_packs_epi32(q0, q1), 0xD8);
            let lo128 = _mm256_castsi256_si128(p16);
            let hi128 = _mm256_extracti128_si256(p16, 1);
            let p8 = _mm_packs_epi16(lo128, hi128);
            _mm_storeu_si128(qs_p.add(g * 16) as *mut __m128i, p8);

            // Sum 16 x i16 -> i16 bsum
            let sum32 = _mm256_madd_epi16(p16, ones16);
            let s4 = _mm_add_epi32(_mm256_castsi256_si128(sum32), _mm256_extracti128_si256(sum32, 1));
            let s2 = _mm_add_epi32(s4, _mm_srli_si128(s4, 8));
            let s1 = _mm_add_epi32(s2, _mm_srli_si128(s2, 4));
            *bsum_slot = _mm_cvtsi128_si32(s1) as i16;
        }
    }
}

/// Quantize a contiguous slice of `n` floats (`n % 256 == 0`) into `BlockQ8K` blocks.
pub fn quantize_row_q8_k(x: &[f32], out: &mut [BlockQ8K]) {
    debug_assert_eq!(x.len() % 256, 0);
    debug_assert_eq!(out.len(), x.len() / 256);
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
            for (xs, blk) in x.chunks_exact(256).zip(out.iter_mut()) {
                // SAFETY: Runtime check confirmed AVX2+FMA; `xs.len() == 256`.
                unsafe { quantize_block_q8_k_avx2(xs, blk) };
            }
            return;
        }
    }
    for (xs, blk) in x.chunks_exact(256).zip(out.iter_mut()) {
        let mut amax = 0.0f32;
        for &v in xs {
            let a = v.abs();
            if a > amax {
                amax = a;
            }
        }
        let d = amax / 127.0;
        let inv_d = if d > 0.0 { 1.0 / d } else { 0.0 };
        blk.d = d;
        for g in 0..16 {
            let mut bsum = 0i16;
            let base = g * 16;
            for i in 0..16 {
                let q = (xs[base + i] * inv_d).round().clamp(-127.0, 127.0) as i8;
                blk.qs[base + i] = q;
                bsum += q as i16;
            }
            blk.bsums[g] = bsum;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn vec_dot_q4_k_q8_k_avx2(raw: &[u8], y: &[BlockQ8K]) -> f32 {
    use std::arch::x86_64::*;

    let mask_lo = _mm256_set1_epi8(0x0F);
    let mut acc_f = _mm256_setzero_ps();
    let mut sum_min_f = 0.0f32;

    for (blk, yb) in raw.chunks_exact(144).zip(y.iter()) {
        let d = f16_to_f32(read_u16_le(&blk[0..2])) * yb.d;
        let dmin = f16_to_f32(read_u16_le(&blk[2..4])) * yb.d;
        let scales = &blk[4..16];
        let qs_ptr = blk.as_ptr().wrapping_add(16);
        let yq_ptr = yb.qs.as_ptr();

        let mut sum_min_i = 0i32;
        let mut sum_dot_i = _mm256_setzero_si256();

        for g in 0..4 {
            let (sc1, m1) = get_scale_min_k4(g * 2, scales);
            let (sc2, m2) = get_scale_min_k4(g * 2 + 1, scales);
            let bs1 = (yb.bsums[g * 4] as i32) + (yb.bsums[g * 4 + 1] as i32);
            let bs2 = (yb.bsums[g * 4 + 2] as i32) + (yb.bsums[g * 4 + 3] as i32);
            sum_min_i += (m1 as i32) * bs1 + (m2 as i32) * bs2;

            // SAFETY: `g * 32 + 32 <= 128` inside `blk[16..144]`, and `g * 64 + 64 <= 256` inside `yb.qs`.
            unsafe {
                let q_raw = _mm256_loadu_si256(qs_ptr.add(g * 32) as *const __m256i);
                let q_lo = _mm256_and_si256(q_raw, mask_lo);
                let q_hi = _mm256_and_si256(_mm256_srli_epi16(q_raw, 4), mask_lo);

                let y_lo = _mm256_loadu_si256(yq_ptr.add(g * 64) as *const __m256i);
                let y_hi = _mm256_loadu_si256(yq_ptr.add(g * 64 + 32) as *const __m256i);

                let p_lo = _mm256_maddubs_epi16(q_lo, y_lo);
                let p_hi = _mm256_maddubs_epi16(q_hi, y_hi);

                let d_lo = _mm256_madd_epi16(p_lo, _mm256_set1_epi16(sc1 as i16));
                let d_hi = _mm256_madd_epi16(p_hi, _mm256_set1_epi16(sc2 as i16));
                sum_dot_i = _mm256_add_epi32(sum_dot_i, _mm256_add_epi32(d_lo, d_hi));
            }
        }
        acc_f = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sum_dot_i), acc_f);
        sum_min_f -= dmin * (sum_min_i as f32);
    }

    let hi = _mm256_extractf128_ps(acc_f, 1);
    let lo = _mm256_castps256_ps128(acc_f);
    let s4 = _mm_add_ps(lo, hi);
    let s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
    let s1 = _mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 1));
    _mm_cvtss_f32(s1) + sum_min_f
}

/// Fast quantized `Q4_K x Q8_K` dot product using AVX2 integer `vpmaddubsw` + `vpmaddwd` (4-5x faster than FP32).
#[inline]
pub fn vec_dot_q4_k_q8_k(raw: &[u8], y: &[BlockQ8K]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
            // SAFETY: Runtime feature check confirmed AVX2+FMA; `raw` and `y` lengths are zipped safely.
            return unsafe { vec_dot_q4_k_q8_k_avx2(raw, y) };
        }
    }
    let mut sum = 0.0f32;
    for (blk, yb) in raw.chunks_exact(144).zip(y.iter()) {
        let d = f16_to_f32(read_u16_le(&blk[0..2])) * yb.d;
        let dmin = f16_to_f32(read_u16_le(&blk[2..4])) * yb.d;
        let scales = &blk[4..16];
        let qs = &blk[16..144];
        let mut sum_min = 0i32;
        let mut sum_dot = 0i32;
        for g in 0..4 {
            let (sc1, m1) = get_scale_min_k4(g * 2, scales);
            let (sc2, m2) = get_scale_min_k4(g * 2 + 1, scales);
            sum_min += (m1 as i32) * ((yb.bsums[g * 4] as i32) + (yb.bsums[g * 4 + 1] as i32))
                + (m2 as i32) * ((yb.bsums[g * 4 + 2] as i32) + (yb.bsums[g * 4 + 3] as i32));
            let mut s1 = 0i32;
            let mut s2 = 0i32;
            for l in 0..32 {
                let q = qs[g * 32 + l];
                s1 += ((q & 0x0F) as i32) * (yb.qs[g * 64 + l] as i32);
                s2 += ((q >> 4) as i32) * (yb.qs[g * 64 + 32 + l] as i32);
            }
            sum_dot += (sc1 as i32) * s1 + (sc2 as i32) * s2;
        }
        sum += d * (sum_dot as f32) - dmin * (sum_min as f32);
    }
    sum
}

/// Fused AVX2 `Q4_K x Q8_K` dual dot product sharing `y` in registers (for `w_gate` + `w_up` of the same row!).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn vec_dot_q4_k_q8_k_pair_avx2(raw_a: &[u8], raw_b: &[u8], y: &[BlockQ8K]) -> (f32, f32) {
    use std::arch::x86_64::*;

    let mask_lo = _mm256_set1_epi8(0x0F);
    let mut acc_a = _mm256_setzero_ps();
    let mut acc_b = _mm256_setzero_ps();
    let mut min_a = 0.0f32;
    let mut min_b = 0.0f32;

    for ((ba, bb), yb) in raw_a.chunks_exact(144).zip(raw_b.chunks_exact(144)).zip(y.iter()) {
        let da = f16_to_f32(read_u16_le(&ba[0..2])) * yb.d;
        let dma = f16_to_f32(read_u16_le(&ba[2..4])) * yb.d;
        let db = f16_to_f32(read_u16_le(&bb[0..2])) * yb.d;
        let dmb = f16_to_f32(read_u16_le(&bb[2..4])) * yb.d;
        let sca = &ba[4..16];
        let scb = &bb[4..16];
        let qsa = ba.as_ptr().wrapping_add(16);
        let qsb = bb.as_ptr().wrapping_add(16);
        let yqp = yb.qs.as_ptr();

        let mut smin_a = 0i32;
        let mut smin_b = 0i32;
        let mut sdot_a = _mm256_setzero_si256();
        let mut sdot_b = _mm256_setzero_si256();

        for g in 0..4 {
            let bs1 = (yb.bsums[g * 4] as i32) + (yb.bsums[g * 4 + 1] as i32);
            let bs2 = (yb.bsums[g * 4 + 2] as i32) + (yb.bsums[g * 4 + 3] as i32);
            let (sa1, ma1) = get_scale_min_k4(g * 2, sca);
            let (sa2, ma2) = get_scale_min_k4(g * 2 + 1, sca);
            smin_a += (ma1 as i32) * bs1 + (ma2 as i32) * bs2;
            let (sb1, mb1) = get_scale_min_k4(g * 2, scb);
            let (sb2, mb2) = get_scale_min_k4(g * 2 + 1, scb);
            smin_b += (mb1 as i32) * bs1 + (mb2 as i32) * bs2;

            // SAFETY: `g * 32 + 32 <= 128` inside `ba/bb[16..144]`, `g * 64 + 64 <= 256` inside `yb.qs`.
            unsafe {
                let y_lo = _mm256_loadu_si256(yqp.add(g * 64) as *const __m256i);
                let y_hi = _mm256_loadu_si256(yqp.add(g * 64 + 32) as *const __m256i);

                let qa = _mm256_loadu_si256(qsa.add(g * 32) as *const __m256i);
                let qa_lo = _mm256_and_si256(qa, mask_lo);
                let qa_hi = _mm256_and_si256(_mm256_srli_epi16(qa, 4), mask_lo);
                let pa_lo = _mm256_maddubs_epi16(qa_lo, y_lo);
                let pa_hi = _mm256_maddubs_epi16(qa_hi, y_hi);
                sdot_a = _mm256_add_epi32(
                    sdot_a,
                    _mm256_add_epi32(
                        _mm256_madd_epi16(pa_lo, _mm256_set1_epi16(sa1 as i16)),
                        _mm256_madd_epi16(pa_hi, _mm256_set1_epi16(sa2 as i16)),
                    ),
                );

                let qb = _mm256_loadu_si256(qsb.add(g * 32) as *const __m256i);
                let qb_lo = _mm256_and_si256(qb, mask_lo);
                let qb_hi = _mm256_and_si256(_mm256_srli_epi16(qb, 4), mask_lo);
                let pb_lo = _mm256_maddubs_epi16(qb_lo, y_lo);
                let pb_hi = _mm256_maddubs_epi16(qb_hi, y_hi);
                sdot_b = _mm256_add_epi32(
                    sdot_b,
                    _mm256_add_epi32(
                        _mm256_madd_epi16(pb_lo, _mm256_set1_epi16(sb1 as i16)),
                        _mm256_madd_epi16(pb_hi, _mm256_set1_epi16(sb2 as i16)),
                    ),
                );
            }
        }
        acc_a = _mm256_fmadd_ps(_mm256_set1_ps(da), _mm256_cvtepi32_ps(sdot_a), acc_a);
        acc_b = _mm256_fmadd_ps(_mm256_set1_ps(db), _mm256_cvtepi32_ps(sdot_b), acc_b);
        min_a -= dma * (smin_a as f32);
        min_b -= dmb * (smin_b as f32);
    }

    let hsum = |v: __m256| -> f32 {
        let hi = _mm256_extractf128_ps(v, 1);
        let lo = _mm256_castps256_ps128(v);
        let s4 = _mm_add_ps(lo, hi);
        let s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
        let s1 = _mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 1));
        _mm_cvtss_f32(s1)
    };
    (hsum(acc_a) + min_a, hsum(acc_b) + min_b)
}

/// Fused AVX2+F16C `Q4_K x Q8_K` dual dot product sharing `y` in registers with hardware F16C scale decode.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn vec_dot_q4_k_q8_k_pair_f16c(raw_a: &[u8], raw_b: &[u8], y: &[BlockQ8K]) -> (f32, f32) {
    use std::arch::x86_64::*;

    let mask_lo = _mm256_set1_epi8(0x0F);
    let mut acc_a = _mm256_setzero_ps();
    let mut acc_b = _mm256_setzero_ps();
    let mut min_a = 0.0f32;
    let mut min_b = 0.0f32;

    for ((ba, bb), yb) in raw_a.chunks_exact(144).zip(raw_b.chunks_exact(144)).zip(y.iter()) {
        let ha = read_u32_le(&ba[0..4]) as i32;
        let hb = read_u32_le(&bb[0..4]) as i32;
        let d4 = _mm_mul_ps(_mm_cvtph_ps(_mm_set_epi32(0, 0, hb, ha)), _mm_set1_ps(yb.d));
        let da = _mm_cvtss_f32(d4);
        let dma = _mm_cvtss_f32(_mm_shuffle_ps(d4, d4, 0x55));
        let d4_hi = _mm_movehl_ps(d4, d4);
        let db = _mm_cvtss_f32(d4_hi);
        let dmb = _mm_cvtss_f32(_mm_shuffle_ps(d4_hi, d4_hi, 0x55));
        let sca = &ba[4..16];
        let scb = &bb[4..16];
        let qsa = ba.as_ptr().wrapping_add(16);
        let qsb = bb.as_ptr().wrapping_add(16);
        let yqp = yb.qs.as_ptr();

        let mut smin_a = 0i32;
        let mut smin_b = 0i32;
        let mut sdot_a = _mm256_setzero_si256();
        let mut sdot_b = _mm256_setzero_si256();

        for g in 0..4 {
            let bs1 = (yb.bsums[g * 4] as i32) + (yb.bsums[g * 4 + 1] as i32);
            let bs2 = (yb.bsums[g * 4 + 2] as i32) + (yb.bsums[g * 4 + 3] as i32);
            let (sa1, ma1) = get_scale_min_k4(g * 2, sca);
            let (sa2, ma2) = get_scale_min_k4(g * 2 + 1, sca);
            smin_a += (ma1 as i32) * bs1 + (ma2 as i32) * bs2;
            let (sb1, mb1) = get_scale_min_k4(g * 2, scb);
            let (sb2, mb2) = get_scale_min_k4(g * 2 + 1, scb);
            smin_b += (mb1 as i32) * bs1 + (mb2 as i32) * bs2;

            // SAFETY: `g * 32 + 32 <= 128` inside `ba/bb[16..144]`, `g * 64 + 64 <= 256` inside `yb.qs`.
            unsafe {
                let y_lo = _mm256_loadu_si256(yqp.add(g * 64) as *const __m256i);
                let y_hi = _mm256_loadu_si256(yqp.add(g * 64 + 32) as *const __m256i);

                let qa = _mm256_loadu_si256(qsa.add(g * 32) as *const __m256i);
                let qa_lo = _mm256_and_si256(qa, mask_lo);
                let qa_hi = _mm256_and_si256(_mm256_srli_epi16(qa, 4), mask_lo);
                let pa_lo = _mm256_maddubs_epi16(qa_lo, y_lo);
                let pa_hi = _mm256_maddubs_epi16(qa_hi, y_hi);
                sdot_a = _mm256_add_epi32(
                    sdot_a,
                    _mm256_add_epi32(
                        _mm256_madd_epi16(pa_lo, _mm256_set1_epi16(sa1 as i16)),
                        _mm256_madd_epi16(pa_hi, _mm256_set1_epi16(sa2 as i16)),
                    ),
                );

                let qb = _mm256_loadu_si256(qsb.add(g * 32) as *const __m256i);
                let qb_lo = _mm256_and_si256(qb, mask_lo);
                let qb_hi = _mm256_and_si256(_mm256_srli_epi16(qb, 4), mask_lo);
                let pb_lo = _mm256_maddubs_epi16(qb_lo, y_lo);
                let pb_hi = _mm256_maddubs_epi16(qb_hi, y_hi);
                sdot_b = _mm256_add_epi32(
                    sdot_b,
                    _mm256_add_epi32(
                        _mm256_madd_epi16(pb_lo, _mm256_set1_epi16(sb1 as i16)),
                        _mm256_madd_epi16(pb_hi, _mm256_set1_epi16(sb2 as i16)),
                    ),
                );
            }
        }
        acc_a = _mm256_fmadd_ps(_mm256_set1_ps(da), _mm256_cvtepi32_ps(sdot_a), acc_a);
        acc_b = _mm256_fmadd_ps(_mm256_set1_ps(db), _mm256_cvtepi32_ps(sdot_b), acc_b);
        min_a -= dma * (smin_a as f32);
        min_b -= dmb * (smin_b as f32);
    }

    let hsum = |v: __m256| -> f32 {
        let hi = _mm256_extractf128_ps(v, 1);
        let lo = _mm256_castps256_ps128(v);
        let s4 = _mm_add_ps(lo, hi);
        let s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
        let s1 = _mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 1));
        _mm_cvtss_f32(s1)
    };
    (hsum(acc_a) + min_a, hsum(acc_b) + min_b)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn moe_q4_k_gate_up_silu_block256_f16c(
    w_gate_256: &[u8],
    w_up_256: &[u8],
    row_bytes: usize,
    x_q8k: &[BlockQ8K],
    out_q8k: &mut BlockQ8K,
) {
    use std::arch::x86_64::*;
    let mut g_buf = [0.0f32; 256];
    let mut u_buf = [0.0f32; 256];
    for i in 0..256 {
        let off = i * row_bytes;
        if i + 2 < 256 {
            let p_off = (i + 2) * row_bytes;
            // SAFETY: `p_off < 256 * row_bytes == w_gate_256.len()`; prefetch is a non-faulting hint.
            unsafe {
                _mm_prefetch(w_gate_256.as_ptr().add(p_off) as *const i8, _MM_HINT_T0);
                _mm_prefetch(w_up_256.as_ptr().add(p_off) as *const i8, _MM_HINT_T0);
            }
        }
        // SAFETY: AVX2+FMA+F16C enabled by target_feature; slice ranges verified by `256 * row_bytes`.
        let (g, u) = unsafe {
            vec_dot_q4_k_q8_k_pair_f16c(
                &w_gate_256[off..off + row_bytes],
                &w_up_256[off..off + row_bytes],
                x_q8k,
            )
        };
        g_buf[i] = g;
        u_buf[i] = u;
    }
    let mut act = [0.0f32; 256];
    // SAFETY: `g_buf`, `u_buf`, `act` are 256-float arrays; AVX2+FMA enabled.
    unsafe {
        for i in (0..256).step_by(8) {
            let gv = _mm256_loadu_ps(g_buf.as_ptr().add(i));
            let uv = _mm256_loadu_ps(u_buf.as_ptr().add(i));
            _mm256_storeu_ps(act.as_mut_ptr().add(i), fast_silu_mul_avx2(gv, uv));
        }
        quantize_block_q8_k_avx2(&act, out_q8k);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn moe_q4_k_gate_up_silu_block256_avx2(
    w_gate_256: &[u8],
    w_up_256: &[u8],
    row_bytes: usize,
    x_q8k: &[BlockQ8K],
    out_q8k: &mut BlockQ8K,
) {
    use std::arch::x86_64::{_MM_HINT_T0, _mm_prefetch};
    let mut tmp = [0.0f32; 256];
    for (i, slot) in tmp.iter_mut().enumerate() {
        let off = i * row_bytes;
        if i + 2 < 256 {
            let p_off = (i + 2) * row_bytes;
            // SAFETY: `p_off < 256 * row_bytes == w_gate_256.len()`; prefetch is a non-faulting hint.
            unsafe {
                _mm_prefetch(w_gate_256.as_ptr().add(p_off) as *const i8, _MM_HINT_T0);
                _mm_prefetch(w_up_256.as_ptr().add(p_off) as *const i8, _MM_HINT_T0);
            }
        }
        // SAFETY: AVX2+FMA enabled by target_feature; slice ranges verified by `256 * row_bytes`.
        let (g, u) = unsafe {
            vec_dot_q4_k_q8_k_pair_avx2(
                &w_gate_256[off..off + row_bytes],
                &w_up_256[off..off + row_bytes],
                x_q8k,
            )
        };
        *slot = (g / (1.0 + (-g).exp())) * u;
    }
    quantize_row_q8_k(&tmp, std::slice::from_mut(out_q8k));
}

/// Compute 256 rows of `silu(W_gate * x) * (W_up * x)` quantized into one `BlockQ8K`
/// with a single runtime AVX2+F16C dispatch, register-shared `x_q8k`, and software prefetching.
pub fn moe_q4_k_gate_up_silu_block256_cpu(
    w_gate_256: &[u8],
    w_up_256: &[u8],
    row_bytes: usize,
    x_q8k: &[BlockQ8K],
    out_q8k: &mut BlockQ8K,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
            && std::arch::is_x86_feature_detected!("f16c")
        {
            // SAFETY: Runtime check confirmed AVX2+FMA+F16C; caller guarantees slices hold `256 * row_bytes`.
            unsafe {
                moe_q4_k_gate_up_silu_block256_f16c(w_gate_256, w_up_256, row_bytes, x_q8k, out_q8k);
            }
            return;
        }
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
            // SAFETY: Runtime check confirmed AVX2+FMA; caller guarantees slices hold `256 * row_bytes`.
            unsafe {
                moe_q4_k_gate_up_silu_block256_avx2(w_gate_256, w_up_256, row_bytes, x_q8k, out_q8k);
            }
            return;
        }
    }
    let mut tmp = [0.0f32; 256];
    for (i, slot) in tmp.iter_mut().enumerate() {
        let off = i * row_bytes;
        let g = vec_dot_q4_k_q8_k(&w_gate_256[off..off + row_bytes], x_q8k);
        let u = vec_dot_q4_k_q8_k(&w_up_256[off..off + row_bytes], x_q8k);
        *slot = (g / (1.0 + (-g).exp())) * u;
    }
    quantize_row_q8_k(&tmp, std::slice::from_mut(out_q8k));
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
#[allow(clippy::too_many_arguments)]
unsafe fn moe_q4_k_down_accum_rows_f16c(
    w_down: &[u8],
    exp_bytes: usize,
    row_bytes: usize,
    act_q8k: &[BlockQ8K],
    nb_ff: usize,
    top_idx: &[i32],
    top_w: &[f32],
    r_beg: usize,
    out_slice: &mut [f32],
) {
    use std::arch::x86_64::{_MM_HINT_T0, _mm_prefetch};
    let n_rows = out_slice.len();
    out_slice.fill(0.0);
    for (s, (&eid, &ws)) in top_idx.iter().zip(top_w.iter()).enumerate() {
        let exp_base = (eid as usize) * exp_bytes;
        let ax = &act_q8k[s * nb_ff..(s + 1) * nb_ff];
        let mut i = 0usize;
        while i + 2 <= n_rows {
            let off0 = exp_base + (r_beg + i) * row_bytes;
            let off1 = off0 + row_bytes;
            if i + 4 <= n_rows {
                let p_off = off0 + 2 * row_bytes;
                // SAFETY: `p_off < w_down.len()`; prefetch is a non-faulting hint.
                unsafe {
                    _mm_prefetch(w_down.as_ptr().add(p_off) as *const i8, _MM_HINT_T0);
                    _mm_prefetch(w_down.as_ptr().add(p_off + row_bytes) as *const i8, _MM_HINT_T0);
                }
            }
            // SAFETY: AVX2+FMA+F16C enabled by target_feature; bounds guaranteed by caller.
            let (d0, d1) = unsafe {
                vec_dot_q4_k_q8_k_pair_f16c(
                    &w_down[off0..off0 + row_bytes],
                    &w_down[off1..off1 + row_bytes],
                    ax,
                )
            };
            out_slice[i] += ws * d0;
            out_slice[i + 1] += ws * d1;
            i += 2;
        }
        if i < n_rows {
            let off = exp_base + (r_beg + i) * row_bytes;
            // SAFETY: AVX2+FMA enabled by target_feature; bounds guaranteed by caller.
            let d0 = unsafe { vec_dot_q4_k_q8_k_avx2(&w_down[off..off + row_bytes], ax) };
            out_slice[i] += ws * d0;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn moe_q4_k_down_accum_rows_avx2(
    w_down: &[u8],
    exp_bytes: usize,
    row_bytes: usize,
    act_q8k: &[BlockQ8K],
    nb_ff: usize,
    top_idx: &[i32],
    top_w: &[f32],
    r_beg: usize,
    out_slice: &mut [f32],
) {
    use std::arch::x86_64::{_MM_HINT_T0, _mm_prefetch};
    let n_rows = out_slice.len();
    out_slice.fill(0.0);
    // Outer loop over active experts `s` -> sequential row reads within each expert (`100% HW prefetcher hit!`)
    // + 2-row register-paired `vec_dot_q4_k_q8_k_pair_avx2` sharing `act_q8k` in YMM registers!
    for (s, (&eid, &ws)) in top_idx.iter().zip(top_w.iter()).enumerate() {
        let exp_base = (eid as usize) * exp_bytes;
        let ax = &act_q8k[s * nb_ff..(s + 1) * nb_ff];
        let mut i = 0usize;
        while i + 2 <= n_rows {
            let off0 = exp_base + (r_beg + i) * row_bytes;
            let off1 = off0 + row_bytes;
            if i + 4 <= n_rows {
                let p_off = off0 + 2 * row_bytes;
                // SAFETY: `p_off < w_down.len()`; prefetch is a non-faulting hint.
                unsafe {
                    _mm_prefetch(w_down.as_ptr().add(p_off) as *const i8, _MM_HINT_T0);
                    _mm_prefetch(w_down.as_ptr().add(p_off + row_bytes) as *const i8, _MM_HINT_T0);
                }
            }
            // SAFETY: AVX2+FMA enabled by target_feature; bounds guaranteed by caller.
            let (d0, d1) = unsafe {
                vec_dot_q4_k_q8_k_pair_avx2(
                    &w_down[off0..off0 + row_bytes],
                    &w_down[off1..off1 + row_bytes],
                    ax,
                )
            };
            out_slice[i] += ws * d0;
            out_slice[i + 1] += ws * d1;
            i += 2;
        }
        if i < n_rows {
            let off = exp_base + (r_beg + i) * row_bytes;
            // SAFETY: AVX2+FMA enabled by target_feature; bounds guaranteed by caller.
            let d0 = unsafe { vec_dot_q4_k_q8_k_avx2(&w_down[off..off + row_bytes], ax) };
            out_slice[i] += ws * d0;
        }
    }
}

/// Accumulate `out_slice[i] = sum_s top_w[s] * dot(w_down[top_idx[s], r_beg + i], act_q8k[s])`
/// with sequential per-expert memory access, 2-row AVX2+F16C register sharing, and software prefetching!
#[allow(clippy::too_many_arguments)]
pub fn moe_q4_k_down_accum_rows_cpu(
    w_down: &[u8],
    exp_bytes: usize,
    row_bytes: usize,
    act_q8k: &[BlockQ8K],
    nb_ff: usize,
    top_idx: &[i32],
    top_w: &[f32],
    r_beg: usize,
    out_slice: &mut [f32],
) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
            && std::arch::is_x86_feature_detected!("f16c")
        {
            // SAFETY: Runtime check confirmed AVX2+FMA+F16C; caller guarantees bounds.
            unsafe {
                moe_q4_k_down_accum_rows_f16c(
                    w_down, exp_bytes, row_bytes, act_q8k, nb_ff, top_idx, top_w, r_beg, out_slice,
                );
            }
            return;
        }
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
            // SAFETY: Runtime check confirmed AVX2+FMA; caller guarantees bounds.
            unsafe {
                moe_q4_k_down_accum_rows_avx2(
                    w_down, exp_bytes, row_bytes, act_q8k, nb_ff, top_idx, top_w, r_beg, out_slice,
                );
            }
            return;
        }
    }
    out_slice.fill(0.0);
    for (s, (&eid, &ws)) in top_idx.iter().zip(top_w.iter()).enumerate() {
        let exp_base = (eid as usize) * exp_bytes;
        let ax = &act_q8k[s * nb_ff..(s + 1) * nb_ff];
        for (i, slot) in out_slice.iter_mut().enumerate() {
            let off = exp_base + (r_beg + i) * row_bytes;
            *slot += ws * vec_dot_q4_k_q8_k(&w_down[off..off + row_bytes], ax);
        }
    }
}

/// 4-token register-reused AVX2 `Q4_K x Q8_K` dot product:
/// Decodes each 144-byte `Q4_K` weight block ONCE and multiplies against 4 tokens simultaneously!
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn vec_dot_q4_k_q8_k_4tok_avx2(
    raw: &[u8],
    y0: &[BlockQ8K],
    y1: &[BlockQ8K],
    y2: &[BlockQ8K],
    y3: &[BlockQ8K],
) -> [f32; 4] {
    use std::arch::x86_64::*;

    let mask_lo = _mm256_set1_epi8(0x0F);
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut acc2 = _mm256_setzero_ps();
    let mut acc3 = _mm256_setzero_ps();
    let (mut min0, mut min1, mut min2, mut min3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);

    let nb = y0.len();
    for b in 0..nb {
        let blk = &raw[b * 144..(b + 1) * 144];
        let wd = f16_to_f32(read_u16_le(&blk[0..2]));
        let wdm = f16_to_f32(read_u16_le(&blk[2..4]));
        let scales = &blk[4..16];
        let qsp = blk.as_ptr().wrapping_add(16);

        let (b0, b1, b2, b3) = (&y0[b], &y1[b], &y2[b], &y3[b]);
        let (mut sm0, mut sm1, mut sm2, mut sm3) = (0i32, 0i32, 0i32, 0i32);
        let mut sd0 = _mm256_setzero_si256();
        let mut sd1 = _mm256_setzero_si256();
        let mut sd2 = _mm256_setzero_si256();
        let mut sd3 = _mm256_setzero_si256();

        for g in 0..4 {
            let (sc1, m1) = get_scale_min_k4(g * 2, scales);
            let (sc2, m2) = get_scale_min_k4(g * 2 + 1, scales);
            let vsc1 = _mm256_set1_epi16(sc1 as i16);
            let vsc2 = _mm256_set1_epi16(sc2 as i16);
            let (m1i, m2i) = (m1 as i32, m2 as i32);

            sm0 += m1i * ((b0.bsums[g * 4] as i32) + (b0.bsums[g * 4 + 1] as i32))
                + m2i * ((b0.bsums[g * 4 + 2] as i32) + (b0.bsums[g * 4 + 3] as i32));
            sm1 += m1i * ((b1.bsums[g * 4] as i32) + (b1.bsums[g * 4 + 1] as i32))
                + m2i * ((b1.bsums[g * 4 + 2] as i32) + (b1.bsums[g * 4 + 3] as i32));
            sm2 += m1i * ((b2.bsums[g * 4] as i32) + (b2.bsums[g * 4 + 1] as i32))
                + m2i * ((b2.bsums[g * 4 + 2] as i32) + (b2.bsums[g * 4 + 3] as i32));
            sm3 += m1i * ((b3.bsums[g * 4] as i32) + (b3.bsums[g * 4 + 1] as i32))
                + m2i * ((b3.bsums[g * 4 + 2] as i32) + (b3.bsums[g * 4 + 3] as i32));

            // SAFETY: `g * 32 + 32 <= 128` inside `blk[16..144]`, `g * 64 + 64 <= 256` inside `qs`.
            unsafe {
                let q_raw = _mm256_loadu_si256(qsp.add(g * 32) as *const __m256i);
                let q_lo = _mm256_and_si256(q_raw, mask_lo);
                let q_hi = _mm256_and_si256(_mm256_srli_epi16(q_raw, 4), mask_lo);

                let off_lo = g * 64;
                let off_hi = off_lo + 32;

                let p0l = _mm256_maddubs_epi16(q_lo, _mm256_loadu_si256(b0.qs.as_ptr().add(off_lo) as *const __m256i));
                let p0h = _mm256_maddubs_epi16(q_hi, _mm256_loadu_si256(b0.qs.as_ptr().add(off_hi) as *const __m256i));
                sd0 = _mm256_add_epi32(sd0, _mm256_add_epi32(_mm256_madd_epi16(p0l, vsc1), _mm256_madd_epi16(p0h, vsc2)));

                let p1l = _mm256_maddubs_epi16(q_lo, _mm256_loadu_si256(b1.qs.as_ptr().add(off_lo) as *const __m256i));
                let p1h = _mm256_maddubs_epi16(q_hi, _mm256_loadu_si256(b1.qs.as_ptr().add(off_hi) as *const __m256i));
                sd1 = _mm256_add_epi32(sd1, _mm256_add_epi32(_mm256_madd_epi16(p1l, vsc1), _mm256_madd_epi16(p1h, vsc2)));

                let p2l = _mm256_maddubs_epi16(q_lo, _mm256_loadu_si256(b2.qs.as_ptr().add(off_lo) as *const __m256i));
                let p2h = _mm256_maddubs_epi16(q_hi, _mm256_loadu_si256(b2.qs.as_ptr().add(off_hi) as *const __m256i));
                sd2 = _mm256_add_epi32(sd2, _mm256_add_epi32(_mm256_madd_epi16(p2l, vsc1), _mm256_madd_epi16(p2h, vsc2)));

                let p3l = _mm256_maddubs_epi16(q_lo, _mm256_loadu_si256(b3.qs.as_ptr().add(off_lo) as *const __m256i));
                let p3h = _mm256_maddubs_epi16(q_hi, _mm256_loadu_si256(b3.qs.as_ptr().add(off_hi) as *const __m256i));
                sd3 = _mm256_add_epi32(sd3, _mm256_add_epi32(_mm256_madd_epi16(p3l, vsc1), _mm256_madd_epi16(p3h, vsc2)));
            }
        }
        acc0 = _mm256_fmadd_ps(_mm256_set1_ps(wd * b0.d), _mm256_cvtepi32_ps(sd0), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_set1_ps(wd * b1.d), _mm256_cvtepi32_ps(sd1), acc1);
        acc2 = _mm256_fmadd_ps(_mm256_set1_ps(wd * b2.d), _mm256_cvtepi32_ps(sd2), acc2);
        acc3 = _mm256_fmadd_ps(_mm256_set1_ps(wd * b3.d), _mm256_cvtepi32_ps(sd3), acc3);
        min0 -= (wdm * b0.d) * (sm0 as f32);
        min1 -= (wdm * b1.d) * (sm1 as f32);
        min2 -= (wdm * b2.d) * (sm2 as f32);
        min3 -= (wdm * b3.d) * (sm3 as f32);
    }

    let hsum = |v: __m256| -> f32 {
        let hi = _mm256_extractf128_ps(v, 1);
        let lo = _mm256_castps256_ps128(v);
        let s4 = _mm_add_ps(lo, hi);
        let s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
        let s1 = _mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 1));
        _mm_cvtss_f32(s1)
    };
    [
        hsum(acc0) + min0,
        hsum(acc1) + min1,
        hsum(acc2) + min2,
        hsum(acc3) + min3,
    ]
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn moe_q4_k_expert_batch_avx2(
    w_gate_exp: &[u8],
    w_up_exp: &[u8],
    w_down_exp: &[u8],
    x_q8k_all: &[BlockQ8K],
    nb_dim: usize,
    tok_ids: &[u32],
    tok_ws: &[f32],
    exp_ff: usize,
    dim: usize,
    local_out: &mut [f32],
) {
    use std::arch::x86_64::{_MM_HINT_T0, _mm_prefetch};
    let nb_ff = exp_ff / 256;
    let gate_rb = nb_dim * 144;
    let down_rb = nb_ff * 144;
    let cnt = tok_ids.len();

    // Single-pass weight streaming: read each row of `w_gate`, `w_up`, `w_down` ONCE from DRAM
    // and reuse it hot in L1 across ALL `cnt` routed tokens in 4-token AVX2 register tiles!
    let mut act_f32 = vec![0.0f32; cnt * exp_ff];
    let mut act_q8k = vec![BlockQ8K::default(); cnt * nb_ff];

    // 1. Gate + Up -> SiLU * Mul
    for r in 0..exp_ff {
        let off = r * gate_rb;
        if r + 2 < exp_ff {
            let poff = (r + 2) * gate_rb;
            // SAFETY: `poff < exp_ff * gate_rb`; prefetch is a non-faulting hint.
            unsafe {
                _mm_prefetch(w_gate_exp.as_ptr().add(poff) as *const i8, _MM_HINT_T0);
                _mm_prefetch(w_up_exp.as_ptr().add(poff) as *const i8, _MM_HINT_T0);
            }
        }
        let wg_row = &w_gate_exp[off..off + gate_rb];
        let wu_row = &w_up_exp[off..off + gate_rb];
        let mut t0 = 0usize;
        while t0 < cnt {
            let nt = (cnt - t0).min(4);
            if nt >= 2 {
                let id0 = tok_ids[t0] as usize;
                let id1 = tok_ids[t0 + 1] as usize;
                let id2 = if nt > 2 { tok_ids[t0 + 2] as usize } else { id0 };
                let id3 = if nt > 3 { tok_ids[t0 + 3] as usize } else { id0 };
                let y0 = &x_q8k_all[id0 * nb_dim..(id0 + 1) * nb_dim];
                let y1 = &x_q8k_all[id1 * nb_dim..(id1 + 1) * nb_dim];
                let y2 = &x_q8k_all[id2 * nb_dim..(id2 + 1) * nb_dim];
                let y3 = &x_q8k_all[id3 * nb_dim..(id3 + 1) * nb_dim];
                // SAFETY: AVX2+FMA enabled; bounds verified by `exp_ff * gate_rb`.
                let g = unsafe { vec_dot_q4_k_q8_k_4tok_avx2(wg_row, y0, y1, y2, y3) };
                // SAFETY: AVX2+FMA enabled; bounds verified by `exp_ff * gate_rb`.
                let u = unsafe { vec_dot_q4_k_q8_k_4tok_avx2(wu_row, y0, y1, y2, y3) };
                for tk in 0..nt {
                    act_f32[(t0 + tk) * exp_ff + r] = (g[tk] / (1.0 + (-g[tk]).exp())) * u[tk];
                }
            } else {
                let id0 = tok_ids[t0] as usize;
                let y0 = &x_q8k_all[id0 * nb_dim..(id0 + 1) * nb_dim];
                // SAFETY: AVX2+FMA enabled; bounds verified by `exp_ff * gate_rb`.
                let (g, u) = unsafe { vec_dot_q4_k_q8_k_pair_avx2(wg_row, wu_row, y0) };
                act_f32[t0 * exp_ff + r] = (g / (1.0 + (-g).exp())) * u;
            }
            t0 += nt;
        }
    }

    // 2. Quantize all `cnt` tokens' `act_f32` -> `act_q8k` (100% L1/L2 resident!)
    for tk in 0..cnt {
        quantize_row_q8_k(
            &act_f32[tk * exp_ff..(tk + 1) * exp_ff],
            &mut act_q8k[tk * nb_ff..(tk + 1) * nb_ff],
        );
    }

    // 3. Down projection across `dim` rows sharing `w_down_exp[r]` across ALL `cnt` tokens!
    for r in 0..dim {
        let off = r * down_rb;
        if r + 4 < dim {
            let poff = (r + 4) * down_rb;
            // SAFETY: `poff < dim * down_rb`; prefetch is a non-faulting hint.
            unsafe {
                _mm_prefetch(w_down_exp.as_ptr().add(poff) as *const i8, _MM_HINT_T0);
            }
        }
        let wd_row = &w_down_exp[off..off + down_rb];
        let mut t0 = 0usize;
        while t0 < cnt {
            let nt = (cnt - t0).min(4);
            if nt >= 2 {
                let a0 = &act_q8k[t0 * nb_ff..(t0 + 1) * nb_ff];
                let a1 = &act_q8k[(t0 + 1) * nb_ff..(t0 + 2) * nb_ff];
                let a2 = if nt > 2 { &act_q8k[(t0 + 2) * nb_ff..(t0 + 3) * nb_ff] } else { a0 };
                let a3 = if nt > 3 { &act_q8k[(t0 + 3) * nb_ff..(t0 + 4) * nb_ff] } else { a0 };
                // SAFETY: AVX2+FMA enabled; bounds verified by `dim * down_rb`.
                let d = unsafe { vec_dot_q4_k_q8_k_4tok_avx2(wd_row, a0, a1, a2, a3) };
                for tk in 0..nt {
                    let id = tok_ids[t0 + tk] as usize;
                    local_out[id * dim + r] += tok_ws[t0 + tk] * d[tk];
                }
            } else {
                let a0 = &act_q8k[t0 * nb_ff..(t0 + 1) * nb_ff];
                // SAFETY: AVX2+FMA enabled; bounds verified by `dim * down_rb`.
                let d = unsafe { vec_dot_q4_k_q8_k_avx2(wd_row, a0) };
                let id = tok_ids[t0] as usize;
                local_out[id * dim + r] += tok_ws[t0] * d;
            }
            t0 += nt;
        }
    }
}

#[repr(align(32))]
#[derive(Clone, Copy)]
struct Aligned32<T>(T);

/// Reusable per-thread scratch workspace for `moe_q4_k_expert_batch_out_cpu` (zero heap allocations per expert!).
#[derive(Debug, Default)]
pub struct MoeVnniScratch {
    x_vnni: Vec<i32>,
    x_bsums: Vec<i32>,
    x_bsums16: Vec<i32>,
    x_d: Vec<f32>,
    gate_out: Vec<f32>,
    up_out: Vec<f32>,
    act_vnni: Vec<i32>,
    act_bsums: Vec<i32>,
    act_bsums16: Vec<i32>,
    act_d: Vec<f32>,
    down_out: Vec<f32>,
    pub exp_out: Vec<f32>,
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn fast_silu_mul_avx2(g: std::arch::x86_64::__m256, u: std::arch::x86_64::__m256) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::*;
    // Compute exp(-g) clamped to [-20, 20] via degree-5 minimax polynomial (~1.5e-6 rel accuracy!)
    let neg_g = _mm256_sub_ps(_mm256_setzero_ps(), g);
    let x = _mm256_max_ps(_mm256_set1_ps(-20.0), _mm256_min_ps(_mm256_set1_ps(20.0), neg_g));
    let k = _mm256_round_ps(
        _mm256_mul_ps(x, _mm256_set1_ps(std::f32::consts::LOG2_E)),
        _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC,
    );
    let r = _mm256_fnmadd_ps(k, _mm256_set1_ps(std::f32::consts::LN_2), x);
    let mut p = _mm256_fmadd_ps(r, _mm256_set1_ps(0.008_333_334_f32), _mm256_set1_ps(0.041_666_668_f32));
    p = _mm256_fmadd_ps(r, p, _mm256_set1_ps(0.166_666_67_f32));
    p = _mm256_fmadd_ps(r, p, _mm256_set1_ps(0.5_f32));
    p = _mm256_fmadd_ps(r, p, _mm256_set1_ps(1.0_f32));
    p = _mm256_fmadd_ps(r, p, _mm256_set1_ps(1.0_f32));
    let ki = _mm256_add_epi32(_mm256_cvtps_epi32(k), _mm256_set1_epi32(127));
    let pow2k = _mm256_castsi256_ps(_mm256_slli_epi32(ki, 23));
    let exp_ng = _mm256_mul_ps(p, pow2k);
    let sig = _mm256_div_ps(g, _mm256_add_ps(_mm256_set1_ps(1.0), exp_ng));
    _mm256_mul_ps(sig, u)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c,avxvnni")]
#[allow(clippy::too_many_arguments, clippy::incompatible_msrv)]
unsafe fn q4_k_gemm_4x8_vnni(
    w_rows: &[u8],       // [n_rows * nb * 144]
    n_rows: usize,       // multiple of 4 (e.g. exp_ff=512 or dim=2048)
    nb: usize,           // K / 256 (<= 8 for dim<=2048; loops in slabs if > 8)
    x_vnni: &[i32],      // [n_grp, nb, 64, 8] transposed 4-byte-per-tok VNNI layout
    x_bsums: &[i32],     // [n_grp, nb, 8, 8] pre-summed 32-elem subblock bsums
    x_d: &[f32],         // [n_grp, nb, 8] block scales
    n_grp: usize,        // ceil(cnt / 8)
    out: &mut [f32],     // [n_rows, n_grp * 8] row-major (8-token groups contiguous!)
) {
    use std::arch::x86_64::*;

    let mask_lo = _mm256_set1_epi8(0x0F);
    let rb = nb * 144;
    let out_stride = n_grp * 8;
    const MAX_NB_SLAB: usize = 8;

    // Stack-allocated L1-resident unpacked 4-row weight panel (~10 KiB total!)
    let mut wq = Aligned32([0u8; MAX_NB_SLAB * 4 * 256]);
    let mut wsc = [[[0i32; 8]; 4]; MAX_NB_SLAB];
    let mut wmn = [[[0i32; 8]; 4]; MAX_NB_SLAB];
    let mut wd = [[0.0f32; 4]; MAX_NB_SLAB];
    let mut wdmin = [[0.0f32; 4]; MAX_NB_SLAB];

    let mut r0 = 0usize;
    while r0 + 4 <= n_rows {
        // Software prefetch the NEXT 4 weight rows from DDR5 while we compute the current 4 rows!
        if r0 + 8 <= n_rows {
            // SAFETY: `(r0 + 7) * rb < n_rows * rb == w_rows.len()`; prefetch is non-faulting.
            unsafe {
                for pr in 4..8 {
                    _mm_prefetch(w_rows.as_ptr().add((r0 + pr) * rb) as *const i8, _MM_HINT_T0);
                }
            }
        }
        let mut b_base = 0usize;
        while b_base < nb {
            let nb_cur = (nb - b_base).min(MAX_NB_SLAB);

            // 1. Unpack 4 consecutive weight rows ONCE into L1 stack (~10 KiB)!
            for bi in 0..nb_cur {
                let b = b_base + bi;
                let mut f16_d = [0u16; 8];
                for r in 0..4 {
                    let off = (r0 + r) * rb + b * 144;
                    let blk = &w_rows[off..off + 144];
                    f16_d[r] = read_u16_le(&blk[0..2]);
                    f16_d[r + 4] = read_u16_le(&blk[2..4]);
                    let scales = &blk[4..16];
                    for s in 0..8 {
                        let (sc, mn) = get_scale_min_k4(s, scales);
                        wsc[bi][r][s] = sc as i32;
                        wmn[bi][r][s] = mn as i32;
                    }
                    let qsp = blk.as_ptr().wrapping_add(16);
                    let dst = wq.0.as_mut_ptr().wrapping_add((bi * 4 + r) * 256);
                    // SAFETY: `g * 32 + 32 <= 128` inside `blk[16..144]`, `g * 64 + 64 <= 256` inside `wq`.
                    unsafe {
                        for g in 0..4 {
                            let raw = _mm256_loadu_si256(qsp.add(g * 32) as *const __m256i);
                            let lo = _mm256_and_si256(raw, mask_lo);
                            let hi = _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask_lo);
                            _mm256_store_si256(dst.add(g * 64) as *mut __m256i, lo);
                            _mm256_store_si256(dst.add(g * 64 + 32) as *mut __m256i, hi);
                        }
                    }
                }
                // Hardware F16C converts all 4 `d` and 4 `dmin` in ONE single instruction!
                // SAFETY: F16C enabled by `target_feature`; `f16_d` holds 8 `u16`s.
                unsafe {
                    let h8 = _mm_loadu_si128(f16_d.as_ptr() as *const __m128i);
                    let f8 = _mm256_cvtph_ps(h8);
                    let mut tmp = [0.0f32; 8];
                    _mm256_storeu_ps(tmp.as_mut_ptr(), f8);
                    wd[bi].copy_from_slice(&tmp[0..4]);
                    wdmin[bi].copy_from_slice(&tmp[4..8]);
                }
            }

            // 2. Sweep ALL 8-token groups against the L1-hot 4-row weight panel using 256-bit AVX-VNNI `vpdpbusd`!
            //    `s2` (mins * bsums) is computed AFTER the dpbusd loop so live YMM count stays <= 14 (ZERO spills!).
            for g in 0..n_grp {
                // SAFETY: `out` has `n_rows * n_grp * 8` floats; AVX2+FMA+AVXVNNI enabled.
                unsafe {
                    let mut facc0 = if b_base == 0 {
                        _mm256_setzero_ps()
                    } else {
                        _mm256_loadu_ps(out.as_ptr().add((r0) * out_stride + g * 8))
                    };
                    let mut facc1 = if b_base == 0 {
                        _mm256_setzero_ps()
                    } else {
                        _mm256_loadu_ps(out.as_ptr().add((r0 + 1) * out_stride + g * 8))
                    };
                    let mut facc2 = if b_base == 0 {
                        _mm256_setzero_ps()
                    } else {
                        _mm256_loadu_ps(out.as_ptr().add((r0 + 2) * out_stride + g * 8))
                    };
                    let mut facc3 = if b_base == 0 {
                        _mm256_setzero_ps()
                    } else {
                        _mm256_loadu_ps(out.as_ptr().add((r0 + 3) * out_stride + g * 8))
                    };

                    for bi in 0..nb_cur {
                        let b = b_base + bi;
                        let xv_blk = x_vnni.as_ptr().add((g * nb + b) * 64 * 8);
                        let xb_blk = x_bsums.as_ptr().add((g * nb + b) * 8 * 8);

                        let w0p = wq.0.as_ptr().add((bi * 4) * 256) as *const i32;
                        let w1p = wq.0.as_ptr().add((bi * 4 + 1) * 256) as *const i32;
                        let w2p = wq.0.as_ptr().add((bi * 4 + 2) * 256) as *const i32;
                        let w3p = wq.0.as_ptr().add((bi * 4 + 3) * 256) as *const i32;

                        // Pass A: Pure `vpdpbusd` + scale accumulation (14 YMM live -> ZERO register spills!)
                        let mut s1_0 = _mm256_setzero_si256();
                        let mut s1_1 = _mm256_setzero_si256();
                        let mut s1_2 = _mm256_setzero_si256();
                        let mut s1_3 = _mm256_setzero_si256();
                        for s in 0..8 {
                            let mut a0 = _mm256_setzero_si256();
                            let mut a1 = _mm256_setzero_si256();
                            let mut a2 = _mm256_setzero_si256();
                            let mut a3 = _mm256_setzero_si256();
                            let kg0 = s * 8;
                            for u in 0..8 {
                                let kg = kg0 + u;
                                let codes = _mm256_loadu_si256(xv_blk.add(kg * 8) as *const __m256i);
                                a0 = _mm256_dpbusd_avx_epi32(a0, _mm256_set1_epi32(*w0p.add(kg)), codes);
                                a1 = _mm256_dpbusd_avx_epi32(a1, _mm256_set1_epi32(*w1p.add(kg)), codes);
                                a2 = _mm256_dpbusd_avx_epi32(a2, _mm256_set1_epi32(*w2p.add(kg)), codes);
                                a3 = _mm256_dpbusd_avx_epi32(a3, _mm256_set1_epi32(*w3p.add(kg)), codes);
                            }
                            s1_0 = _mm256_add_epi32(s1_0, _mm256_mullo_epi32(a0, _mm256_set1_epi32(wsc[bi][0][s])));
                            s1_1 = _mm256_add_epi32(s1_1, _mm256_mullo_epi32(a1, _mm256_set1_epi32(wsc[bi][1][s])));
                            s1_2 = _mm256_add_epi32(s1_2, _mm256_mullo_epi32(a2, _mm256_set1_epi32(wsc[bi][2][s])));
                            s1_3 = _mm256_add_epi32(s1_3, _mm256_mullo_epi32(a3, _mm256_set1_epi32(wsc[bi][3][s])));
                        }

                        // Pass B: Independent `mins * bsums` accumulation (zero pressure on Pass A!)
                        let mut s2_0 = _mm256_setzero_si256();
                        let mut s2_1 = _mm256_setzero_si256();
                        let mut s2_2 = _mm256_setzero_si256();
                        let mut s2_3 = _mm256_setzero_si256();
                        for s in 0..8 {
                            let bsv = _mm256_loadu_si256(xb_blk.add(s * 8) as *const __m256i);
                            s2_0 = _mm256_add_epi32(s2_0, _mm256_mullo_epi32(bsv, _mm256_set1_epi32(wmn[bi][0][s])));
                            s2_1 = _mm256_add_epi32(s2_1, _mm256_mullo_epi32(bsv, _mm256_set1_epi32(wmn[bi][1][s])));
                            s2_2 = _mm256_add_epi32(s2_2, _mm256_mullo_epi32(bsv, _mm256_set1_epi32(wmn[bi][2][s])));
                            s2_3 = _mm256_add_epi32(s2_3, _mm256_mullo_epi32(bsv, _mm256_set1_epi32(wmn[bi][3][s])));
                        }

                        let xd = _mm256_loadu_ps(x_d.as_ptr().add((g * nb + b) * 8));
                        let res0 = _mm256_fnmadd_ps(
                            _mm256_set1_ps(wdmin[bi][0]),
                            _mm256_cvtepi32_ps(s2_0),
                            _mm256_mul_ps(_mm256_set1_ps(wd[bi][0]), _mm256_cvtepi32_ps(s1_0)),
                        );
                        let res1 = _mm256_fnmadd_ps(
                            _mm256_set1_ps(wdmin[bi][1]),
                            _mm256_cvtepi32_ps(s2_1),
                            _mm256_mul_ps(_mm256_set1_ps(wd[bi][1]), _mm256_cvtepi32_ps(s1_1)),
                        );
                        let res2 = _mm256_fnmadd_ps(
                            _mm256_set1_ps(wdmin[bi][2]),
                            _mm256_cvtepi32_ps(s2_2),
                            _mm256_mul_ps(_mm256_set1_ps(wd[bi][2]), _mm256_cvtepi32_ps(s1_2)),
                        );
                        let res3 = _mm256_fnmadd_ps(
                            _mm256_set1_ps(wdmin[bi][3]),
                            _mm256_cvtepi32_ps(s2_3),
                            _mm256_mul_ps(_mm256_set1_ps(wd[bi][3]), _mm256_cvtepi32_ps(s1_3)),
                        );

                        facc0 = _mm256_fmadd_ps(res0, xd, facc0);
                        facc1 = _mm256_fmadd_ps(res1, xd, facc1);
                        facc2 = _mm256_fmadd_ps(res2, xd, facc2);
                        facc3 = _mm256_fmadd_ps(res3, xd, facc3);
                    }

                    _mm256_storeu_ps(out.as_mut_ptr().add((r0) * out_stride + g * 8), facc0);
                    _mm256_storeu_ps(out.as_mut_ptr().add((r0 + 1) * out_stride + g * 8), facc1);
                    _mm256_storeu_ps(out.as_mut_ptr().add((r0 + 2) * out_stride + g * 8), facc2);
                    _mm256_storeu_ps(out.as_mut_ptr().add((r0 + 3) * out_stride + g * 8), facc3);
                }
            }
            b_base += nb_cur;
        }
        r0 += 4;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c,avxvnni")]
#[allow(clippy::too_many_arguments)]
unsafe fn moe_q4_k_expert_batch_vnni(
    w_gate_exp: &[u8],
    w_up_exp: &[u8],
    w_down_exp: &[u8],
    x_q8k_all: &[BlockQ8K],
    nb_dim: usize,
    tok_ids: &[u32],
    tok_ws: &[f32],
    exp_ff: usize,
    dim: usize,
    scratch: &mut MoeVnniScratch,
    out_buf: &mut [f32], // [cnt * dim] token-major output for THIS expert (scaled by tok_ws!)
) {
    use std::arch::x86_64::*;

    let cnt = tok_ids.len();
    let nb_ff = exp_ff / 256;

    // Fast path for single-token experts (zero packing overhead!)
    if cnt == 1 {
        let gate_rb = nb_dim * 144;
        let down_rb = nb_ff * 144;
        let y0 = &x_q8k_all[(tok_ids[0] as usize) * nb_dim..((tok_ids[0] as usize) + 1) * nb_dim];
        let mut act_f32 = [0.0f32; 512];
        let mut act_vec: Vec<f32> = Vec::new();
        let act_sl: &mut [f32] = if exp_ff <= 512 {
            &mut act_f32[..exp_ff]
        } else {
            act_vec.resize(exp_ff, 0.0);
            &mut act_vec
        };
        let mut act_q8k = [BlockQ8K::default(); 4];
        let mut act_q_vec: Vec<BlockQ8K> = Vec::new();
        let aq_sl: &mut [BlockQ8K] = if nb_ff <= 4 {
            &mut act_q8k[..nb_ff]
        } else {
            act_q_vec.resize(nb_ff, BlockQ8K::default());
            &mut act_q_vec
        };
        for (r, slot) in act_sl.iter_mut().enumerate() {
            let off = r * gate_rb;
            // SAFETY: AVX2+FMA enabled; bounds verified.
            let (g, u) = unsafe {
                vec_dot_q4_k_q8_k_pair_avx2(
                    &w_gate_exp[off..off + gate_rb],
                    &w_up_exp[off..off + gate_rb],
                    y0,
                )
            };
            *slot = (g / (1.0 + (-g).exp())) * u;
        }
        quantize_row_q8_k(act_sl, aq_sl);
        let ws = tok_ws[0];
        for (r, slot) in out_buf[..dim].iter_mut().enumerate() {
            let off = r * down_rb;
            // SAFETY: AVX2+FMA enabled; bounds verified.
            *slot = ws * unsafe { vec_dot_q4_k_q8_k_avx2(&w_down_exp[off..off + down_rb], aq_sl) };
        }
        return;
    }

    let n_grp = cnt.div_ceil(8);
    let cols = n_grp * 8;

    // Reuse per-thread scratch buffers (ZERO heap allocs/frees across all 4,096 expert calls!)
    let ensure_i32 = |v: &mut Vec<i32>, n: usize| {
        if v.len() < n {
            v.resize(n, 0);
        }
    };
    let ensure_f32 = |v: &mut Vec<f32>, n: usize| {
        if v.len() < n {
            v.resize(n, 0.0);
        }
    };
    let x_vnni_len = n_grp * nb_dim * 512;
    let x_bsum_len = n_grp * nb_dim * 64;
    let x_d_len = n_grp * nb_dim * 8;
    let gu_len = exp_ff * cols;
    let a_vnni_len = n_grp * nb_ff * 512;
    let a_bsum_len = n_grp * nb_ff * 64;
    let a_d_len = n_grp * nb_ff * 8;
    let d_out_len = dim * cols;

    ensure_i32(&mut scratch.x_vnni, x_vnni_len);
    ensure_i32(&mut scratch.x_bsums, x_bsum_len);
    ensure_f32(&mut scratch.x_d, x_d_len);
    ensure_f32(&mut scratch.gate_out, gu_len);
    ensure_f32(&mut scratch.up_out, gu_len);
    ensure_i32(&mut scratch.act_vnni, a_vnni_len);
    ensure_i32(&mut scratch.act_bsums, a_bsum_len);
    ensure_f32(&mut scratch.act_d, a_d_len);
    ensure_f32(&mut scratch.down_out, d_out_len);

    // 1. Pack `x_q8k` ONCE for this expert into transposed 4-byte VNNI panels!
    let x_vnni = &mut scratch.x_vnni[..x_vnni_len];
    let x_bsums = &mut scratch.x_bsums[..x_bsum_len];
    let x_d = &mut scratch.x_d[..x_d_len];
    for g in 0..n_grp {
        let nt = (cnt - g * 8).min(8);
        if nt < 8 {
            // Only zero tail group when padded (< 8 tokens)
            for b in 0..nb_dim {
                let gb = g * nb_dim + b;
                x_d[gb * 8 + nt..(gb + 1) * 8].fill(0.0);
                for s in 0..8 {
                    x_bsums[gb * 64 + s * 8 + nt..gb * 64 + (s + 1) * 8].fill(0);
                }
                for kg in 0..64 {
                    x_vnni[gb * 512 + kg * 8 + nt..gb * 512 + (kg + 1) * 8].fill(0);
                }
            }
        }
        for tk in 0..nt {
            let tid = tok_ids[g * 8 + tk] as usize;
            let x_row = &x_q8k_all[tid * nb_dim..(tid + 1) * nb_dim];
            for (b, blk) in x_row.iter().enumerate() {
                let gb = g * nb_dim + b;
                x_d[gb * 8 + tk] = blk.d;
                let bsum_dst = &mut x_bsums[gb * 64..(gb + 1) * 64];
                for s in 0..8 {
                    bsum_dst[s * 8 + tk] = (blk.bsums[s * 2] as i32) + (blk.bsums[s * 2 + 1] as i32);
                }
                let v_dst = &mut x_vnni[gb * 512..(gb + 1) * 512];
                // SAFETY: `blk.qs` has 256 bytes = 64 `i32`s; unaligned load is safe on x86_64.
                let q32 = blk.qs.as_ptr() as *const i32;
                for kg in 0..64 {
                    // SAFETY: `kg < 64` within 256-byte `blk.qs`.
                    v_dst[kg * 8 + tk] = unsafe { q32.add(kg).read_unaligned() };
                }
            }
        }
    }

    // 2. Gate & Up projections via zero-spill 4x8 AVX-VNNI (`vpdpbusd`!) -> `gate_out`, `up_out` [exp_ff, cols]
    let gate_out = &mut scratch.gate_out[..gu_len];
    let up_out = &mut scratch.up_out[..gu_len];
    // SAFETY: AVX2+FMA+F16C+AVXVNNI enabled; shapes verified.
    unsafe {
        q4_k_gemm_4x8_vnni(w_gate_exp, exp_ff, nb_dim, x_vnni, x_bsums, x_d, n_grp, gate_out);
        q4_k_gemm_4x8_vnni(w_up_exp, exp_ff, nb_dim, x_vnni, x_bsums, x_d, n_grp, up_out);
    }

    // 3. 100% AVX2-vectorized SiLU(gate)*up -> Q8_K quantize DIRECTLY into `act_vnni` (ZERO scalar expf!)
    let act_vnni = &mut scratch.act_vnni[..a_vnni_len];
    let act_bsums = &mut scratch.act_bsums[..a_bsum_len];
    let act_d = &mut scratch.act_d[..a_d_len];
    let mut act_blk = Aligned32([0.0f32; 256 * 8]); // 8 KiB L1-resident block for 8 tokens x 256 rows!
    let abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFF_FFFFu32 as i32));
    let c_127 = _mm256_set1_ps(127.0);
    let c_n127 = _mm256_set1_ps(-127.0);
    let c_inv127 = _mm256_set1_ps(1.0 / 127.0);
    let mask_byte = _mm256_set1_epi32(0xFF);

    for g in 0..n_grp {
        let g8 = g * 8;
        for b in 0..nb_ff {
            let r_off = b * 256;
            let gb = g * nb_ff + b;
            // SAFETY: `gate_out`, `up_out`, `act_blk`, `act_d`, `act_bsums`, `act_vnni` bounds verified.
            unsafe {
                // Pass 3a: 8-wide AVX2 SiLU * Mul + per-token abs-max across all 256 rows!
                let mut amax_v = _mm256_setzero_ps();
                for i in 0..256 {
                    let idx = (r_off + i) * cols + g8;
                    let gv = _mm256_loadu_ps(gate_out.as_ptr().add(idx));
                    let uv = _mm256_loadu_ps(up_out.as_ptr().add(idx));
                    let v = fast_silu_mul_avx2(gv, uv);
                    _mm256_store_ps(act_blk.0.as_mut_ptr().add(i * 8), v);
                    amax_v = _mm256_max_ps(amax_v, _mm256_and_ps(v, abs_mask));
                }
                let d_v = _mm256_mul_ps(amax_v, c_inv127);
                _mm256_storeu_ps(act_d.as_mut_ptr().add(gb * 8), d_v);
                // Safe reciprocal: `d > 0 ? 1/d : 0`
                let nz_mask = _mm256_cmp_ps::<_CMP_GT_OQ>(d_v, _mm256_setzero_ps());
                let inv_d_v = _mm256_and_ps(nz_mask, _mm256_div_ps(_mm256_set1_ps(1.0), d_v));

                // Pass 3b: Quantize 4 consecutive rows at a time across 8 tokens & pack directly into `act_vnni`!
                let bsum_dst = act_bsums.as_mut_ptr().add(gb * 64);
                let v_dst = act_vnni.as_mut_ptr().add(gb * 512);
                for s in 0..8 {
                    let mut bsum_v = _mm256_setzero_si256();
                    let kg0 = s * 8;
                    for u in 0..8 {
                        let kg = kg0 + u;
                        let r0 = kg * 4;
                        let q0 = _mm256_cvtps_epi32(_mm256_max_ps(
                            c_n127,
                            _mm256_min_ps(c_127, _mm256_mul_ps(_mm256_load_ps(act_blk.0.as_ptr().add((r0) * 8)), inv_d_v)),
                        ));
                        let q1 = _mm256_cvtps_epi32(_mm256_max_ps(
                            c_n127,
                            _mm256_min_ps(c_127, _mm256_mul_ps(_mm256_load_ps(act_blk.0.as_ptr().add((r0 + 1) * 8)), inv_d_v)),
                        ));
                        let q2 = _mm256_cvtps_epi32(_mm256_max_ps(
                            c_n127,
                            _mm256_min_ps(c_127, _mm256_mul_ps(_mm256_load_ps(act_blk.0.as_ptr().add((r0 + 2) * 8)), inv_d_v)),
                        ));
                        let q3 = _mm256_cvtps_epi32(_mm256_max_ps(
                            c_n127,
                            _mm256_min_ps(c_127, _mm256_mul_ps(_mm256_load_ps(act_blk.0.as_ptr().add((r0 + 3) * 8)), inv_d_v)),
                        ));
                        bsum_v = _mm256_add_epi32(bsum_v, _mm256_add_epi32(_mm256_add_epi32(q0, q1), _mm256_add_epi32(q2, q3)));
                        let packed = _mm256_or_si256(
                            _mm256_or_si256(
                                _mm256_and_si256(q0, mask_byte),
                                _mm256_slli_epi32(_mm256_and_si256(q1, mask_byte), 8),
                            ),
                            _mm256_or_si256(
                                _mm256_slli_epi32(_mm256_and_si256(q2, mask_byte), 16),
                                _mm256_slli_epi32(_mm256_and_si256(q3, mask_byte), 24),
                            ),
                        );
                        _mm256_storeu_si256(v_dst.add(kg * 8) as *mut __m256i, packed);
                    }
                    _mm256_storeu_si256(bsum_dst.add(s * 8) as *mut __m256i, bsum_v);
                }
            }
        }
    }

    // 4. Down projection via zero-spill 4x8 AVX-VNNI -> `down_out` [dim, cols], then scale into `out_buf[cnt, dim]`!
    let down_out = &mut scratch.down_out[..d_out_len];
    // SAFETY: AVX2+FMA+F16C+AVXVNNI enabled; shapes verified.
    unsafe {
        q4_k_gemm_4x8_vnni(w_down_exp, dim, nb_ff, act_vnni, act_bsums, act_d, n_grp, down_out);
    }
    for tk in 0..cnt {
        let ws = tok_ws[tk];
        let dst = &mut out_buf[tk * dim..(tk + 1) * dim];
        for r in 0..dim {
            dst[r] = ws * down_out[r * cols + tk];
        }
    }
}

/// Execute ONE complete MoE expert (`gate + up -> silu*mul -> down`) for all tokens routed to it,
/// writing weighted token-major outputs `[cnt, dim]` into `scratch.exp_out[..cnt * dim]`.
/// Automatically dispatches to zero-alloc 4x8 AVX-VNNI (`vpdpbusd` + F16C) when available, else AVX2!
#[allow(clippy::too_many_arguments)]
pub fn moe_q4_k_expert_batch_out_cpu(
    w_gate_exp: &[u8],
    w_up_exp: &[u8],
    w_down_exp: &[u8],
    x_q8k_all: &[BlockQ8K],
    nb_dim: usize,
    tok_ids: &[u32],
    tok_ws: &[f32],
    exp_ff: usize,
    dim: usize,
    scratch: &mut MoeVnniScratch,
) {
    if tok_ids.is_empty() {
        return;
    }
    let need = tok_ids.len() * dim;
    if scratch.exp_out.len() < need {
        scratch.exp_out.resize(need, 0.0);
    }
    #[cfg(target_arch = "x86_64")]
    {
        if exp_ff.is_multiple_of(4)
            && dim.is_multiple_of(4)
            && std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
            && std::arch::is_x86_feature_detected!("f16c")
            && std::arch::is_x86_feature_detected!("avxvnni")
        {
            let mut exp_out = std::mem::take(&mut scratch.exp_out);
            // SAFETY: Runtime check confirmed AVX2+FMA+F16C+AVXVNNI; caller guarantees bounds.
            unsafe {
                moe_q4_k_expert_batch_vnni(
                    w_gate_exp,
                    w_up_exp,
                    w_down_exp,
                    x_q8k_all,
                    nb_dim,
                    tok_ids,
                    tok_ws,
                    exp_ff,
                    dim,
                    scratch,
                    &mut exp_out[..need],
                );
            }
            scratch.exp_out = exp_out;
            return;
        }
    }
    // Fallback: compute via scalar/AVX2 directly into token-major `scratch.exp_out[tk * dim..]`
    let nb_ff = exp_ff / 256;
    let gate_rb = nb_dim * 144;
    let down_rb = nb_ff * 144;
    let mut act_f32 = vec![0.0f32; exp_ff];
    let mut act_q8k = vec![BlockQ8K::default(); nb_ff];
    for (tk, (&tid, &ws)) in tok_ids.iter().zip(tok_ws.iter()).enumerate() {
        let t = tid as usize;
        let xq = &x_q8k_all[t * nb_dim..(t + 1) * nb_dim];
        for (r, slot) in act_f32.iter_mut().enumerate() {
            let off = r * gate_rb;
            let g = vec_dot_q4_k_q8_k(&w_gate_exp[off..off + gate_rb], xq);
            let u = vec_dot_q4_k_q8_k(&w_up_exp[off..off + gate_rb], xq);
            *slot = (g / (1.0 + (-g).exp())) * u;
        }
        quantize_row_q8_k(&act_f32, &mut act_q8k);
        let dst = &mut scratch.exp_out[tk * dim..(tk + 1) * dim];
        for (r, slot) in dst.iter_mut().enumerate() {
            let off = r * down_rb;
            *slot = ws * vec_dot_q4_k_q8_k(&w_down_exp[off..off + down_rb], &act_q8k);
        }
    }
}

/// Execute ONE complete MoE expert (`gate + up -> silu*mul -> down`) for all tokens routed to it,
/// accumulating weighted outputs into `local_out[tok_id * dim..]`.
#[allow(clippy::too_many_arguments)]
pub fn moe_q4_k_expert_batch_cpu(
    w_gate_exp: &[u8],
    w_up_exp: &[u8],
    w_down_exp: &[u8],
    x_q8k_all: &[BlockQ8K],
    nb_dim: usize,
    tok_ids: &[u32],
    tok_ws: &[f32],
    exp_ff: usize,
    dim: usize,
    local_out: &mut [f32],
) {
    if tok_ids.is_empty() {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if exp_ff.is_multiple_of(4)
            && dim.is_multiple_of(4)
            && std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
            && std::arch::is_x86_feature_detected!("f16c")
            && std::arch::is_x86_feature_detected!("avxvnni")
        {
            let mut scratch = MoeVnniScratch::default();
            moe_q4_k_expert_batch_out_cpu(
                w_gate_exp, w_up_exp, w_down_exp, x_q8k_all, nb_dim, tok_ids, tok_ws, exp_ff, dim, &mut scratch,
            );
            for (tk, &tid) in tok_ids.iter().enumerate() {
                let dst = &mut local_out[(tid as usize) * dim..((tid as usize) + 1) * dim];
                let src = &scratch.exp_out[tk * dim..(tk + 1) * dim];
                for (d, &s) in dst.iter_mut().zip(src.iter()) {
                    *d += s;
                }
            }
            return;
        }
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
            // SAFETY: Runtime check confirmed AVX2+FMA; caller guarantees bounds.
            unsafe {
                moe_q4_k_expert_batch_avx2(
                    w_gate_exp, w_up_exp, w_down_exp, x_q8k_all, nb_dim, tok_ids, tok_ws, exp_ff, dim, local_out,
                );
            }
            return;
        }
    }
    let nb_ff = exp_ff / 256;
    let gate_rb = nb_dim * 144;
    let down_rb = nb_ff * 144;
    let mut act_f32 = vec![0.0f32; exp_ff];
    let mut act_q8k = vec![BlockQ8K::default(); nb_ff];
    for (&tid, &ws) in tok_ids.iter().zip(tok_ws.iter()) {
        let t = tid as usize;
        let xq = &x_q8k_all[t * nb_dim..(t + 1) * nb_dim];
        for (r, slot) in act_f32.iter_mut().enumerate() {
            let off = r * gate_rb;
            let g = vec_dot_q4_k_q8_k(&w_gate_exp[off..off + gate_rb], xq);
            let u = vec_dot_q4_k_q8_k(&w_up_exp[off..off + gate_rb], xq);
            *slot = (g / (1.0 + (-g).exp())) * u;
        }
        quantize_row_q8_k(&act_f32, &mut act_q8k);
        for r in 0..dim {
            let off = r * down_rb;
            local_out[t * dim + r] += ws * vec_dot_q4_k_q8_k(&w_down_exp[off..off + down_rb], &act_q8k);
        }
    }
}

// ============================================================================
// High-Speed AVX2+FMA Q5_K, Q6_K, and IQ4_XS x Q8_K Kernels (Unsloth UD-Q4_K_M)
// ============================================================================

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn vec_dot_q5_k_q8_k_avx2(raw: &[u8], y: &[BlockQ8K]) -> f32 {
    use std::arch::x86_64::*;

    let mask_lo = _mm256_set1_epi8(0x0F);
    let bit16 = _mm256_set1_epi8(0x10);
    let zero = _mm256_setzero_si256();
    let mut acc_f = _mm256_setzero_ps();
    let mut sum_min_f = 0.0f32;

    for (blk, yb) in raw.chunks_exact(176).zip(y.iter()) {
        let d = f16_to_f32(read_u16_le(&blk[0..2])) * yb.d;
        let dmin = f16_to_f32(read_u16_le(&blk[2..4])) * yb.d;
        let scales = &blk[4..16];
        let qh_ptr = blk.as_ptr().wrapping_add(16);
        let qs_ptr = blk.as_ptr().wrapping_add(48);
        let yq_ptr = yb.qs.as_ptr();

        let mut sum_min_i = 0i32;
        let mut sum_dot_i = _mm256_setzero_si256();

        // SAFETY: `qh_ptr` covers `blk[16..48]` (32 bytes).
        let qh_vec = unsafe { _mm256_loadu_si256(qh_ptr as *const __m256i) };

        for g in 0..4 {
            let (sc1, m1) = get_scale_min_k4(g * 2, scales);
            let (sc2, m2) = get_scale_min_k4(g * 2 + 1, scales);
            let bs1 = (yb.bsums[g * 4] as i32) + (yb.bsums[g * 4 + 1] as i32);
            let bs2 = (yb.bsums[g * 4 + 2] as i32) + (yb.bsums[g * 4 + 3] as i32);
            sum_min_i += (m1 as i32) * bs1 + (m2 as i32) * bs2;

            let m_u1 = _mm256_set1_epi8((1u8 << (g * 2)) as i8);
            let m_u2 = _mm256_set1_epi8((1u8 << (g * 2 + 1)) as i8);

            // SAFETY: `g * 32 + 32 <= 128` inside `blk[48..176]`, `g * 64 + 64 <= 256` inside `yb.qs`.
            unsafe {
                let q_raw = _mm256_loadu_si256(qs_ptr.add(g * 32) as *const __m256i);
                let h1 = _mm256_andnot_si256(
                    _mm256_cmpeq_epi8(_mm256_and_si256(qh_vec, m_u1), zero),
                    bit16,
                );
                let h2 = _mm256_andnot_si256(
                    _mm256_cmpeq_epi8(_mm256_and_si256(qh_vec, m_u2), zero),
                    bit16,
                );
                let q_lo = _mm256_or_si256(_mm256_and_si256(q_raw, mask_lo), h1);
                let q_hi = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q_raw, 4), mask_lo), h2);

                let y_lo = _mm256_loadu_si256(yq_ptr.add(g * 64) as *const __m256i);
                let y_hi = _mm256_loadu_si256(yq_ptr.add(g * 64 + 32) as *const __m256i);

                let p_lo = _mm256_maddubs_epi16(q_lo, y_lo);
                let p_hi = _mm256_maddubs_epi16(q_hi, y_hi);

                let d_lo = _mm256_madd_epi16(p_lo, _mm256_set1_epi16(sc1 as i16));
                let d_hi = _mm256_madd_epi16(p_hi, _mm256_set1_epi16(sc2 as i16));
                sum_dot_i = _mm256_add_epi32(sum_dot_i, _mm256_add_epi32(d_lo, d_hi));
            }
        }
        acc_f = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sum_dot_i), acc_f);
        sum_min_f -= dmin * (sum_min_i as f32);
    }

    let hi = _mm256_extractf128_ps(acc_f, 1);
    let lo = _mm256_castps256_ps128(acc_f);
    let s4 = _mm_add_ps(lo, hi);
    let s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
    let s1 = _mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 1));
    _mm_cvtss_f32(s1) + sum_min_f
}

/// High-speed zero-spill AVX-VNNI (`vpdpbusd` + F16C) `Q5_K x Q8_K` dot product.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c,avxvnni")]
#[allow(clippy::incompatible_msrv)]
unsafe fn vec_dot_q5_k_q8_k_vnni(raw: &[u8], y: &[BlockQ8K]) -> f32 {
    use std::arch::x86_64::*;

    let mask_lo = _mm256_set1_epi8(0x0F);
    let bit16 = _mm256_set1_epi8(0x10);
    let zero = _mm256_setzero_si256();
    let mut acc_f = _mm256_setzero_ps();
    let mut sum_min_f = 0.0f32;

    for (blk, yb) in raw.chunks_exact(176).zip(y.iter()) {
        // SAFETY: F16C enabled; `blk[0..4]` holds two LE f16s.
        let (d, dmin) = unsafe {
            let pair = (blk.as_ptr() as *const u32).read_unaligned();
            let f4 = _mm_cvtph_ps(_mm_cvtsi32_si128(pair as i32));
            let mut tmp = [0.0f32; 4];
            _mm_storeu_ps(tmp.as_mut_ptr(), f4);
            (tmp[0] * yb.d, tmp[1] * yb.d)
        };
        let scales = &blk[4..16];
        let qh_ptr = blk.as_ptr().wrapping_add(16);
        let qs_ptr = blk.as_ptr().wrapping_add(48);
        let yq_ptr = yb.qs.as_ptr();

        let mut sum_min_i = 0i32;
        let mut sum_dot_i = zero;
        // SAFETY: `qh_ptr` covers `blk[16..48]` (32 bytes).
        let qh_vec = unsafe { _mm256_loadu_si256(qh_ptr as *const __m256i) };

        for g in 0..4 {
            let (sc1, m1) = get_scale_min_k4(g * 2, scales);
            let (sc2, m2) = get_scale_min_k4(g * 2 + 1, scales);
            let bs1 = (yb.bsums[g * 4] as i32) + (yb.bsums[g * 4 + 1] as i32);
            let bs2 = (yb.bsums[g * 4 + 2] as i32) + (yb.bsums[g * 4 + 3] as i32);
            sum_min_i += (m1 as i32) * bs1 + (m2 as i32) * bs2;

            let m_u1 = _mm256_set1_epi8((1u8 << (g * 2)) as i8);
            let m_u2 = _mm256_set1_epi8((1u8 << (g * 2 + 1)) as i8);
            // SAFETY: `g * 32 + 32 <= 128` inside `blk[48..176]`, `g * 64 + 64 <= 256` inside `yb.qs`.
            unsafe {
                let q_raw = _mm256_loadu_si256(qs_ptr.add(g * 32) as *const __m256i);
                let h1 = _mm256_andnot_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qh_vec, m_u1), zero), bit16);
                let h2 = _mm256_andnot_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qh_vec, m_u2), zero), bit16);
                let q_lo = _mm256_or_si256(_mm256_and_si256(q_raw, mask_lo), h1);
                let q_hi = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q_raw, 4), mask_lo), h2);

                let y_lo = _mm256_loadu_si256(yq_ptr.add(g * 64) as *const __m256i);
                let y_hi = _mm256_loadu_si256(yq_ptr.add(g * 64 + 32) as *const __m256i);

                let d_lo = _mm256_dpbusd_avx_epi32(zero, q_lo, y_lo);
                let d_hi = _mm256_dpbusd_avx_epi32(zero, q_hi, y_hi);
                sum_dot_i = _mm256_add_epi32(
                    sum_dot_i,
                    _mm256_add_epi32(
                        _mm256_mullo_epi32(d_lo, _mm256_set1_epi32(sc1 as i32)),
                        _mm256_mullo_epi32(d_hi, _mm256_set1_epi32(sc2 as i32)),
                    ),
                );
            }
        }
        acc_f = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sum_dot_i), acc_f);
        sum_min_f -= dmin * (sum_min_i as f32);
    }

    let hi = _mm256_extractf128_ps(acc_f, 1);
    let lo = _mm256_castps256_ps128(acc_f);
    let s4 = _mm_add_ps(lo, hi);
    let s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
    let s1 = _mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 1));
    _mm_cvtss_f32(s1) + sum_min_f
}

/// Fast quantized `Q5_K x Q8_K` dot product using AVX-VNNI (`vpdpbusd` + F16C) when available, else AVX2.
#[inline]
pub fn vec_dot_q5_k_q8_k(raw: &[u8], y: &[BlockQ8K]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
            && std::arch::is_x86_feature_detected!("f16c")
            && std::arch::is_x86_feature_detected!("avxvnni")
        {
            // SAFETY: Runtime check confirmed AVX2+FMA+F16C+AVXVNNI; `raw` and `y` lengths are zipped safely.
            return unsafe { vec_dot_q5_k_q8_k_vnni(raw, y) };
        }
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
            // SAFETY: Runtime check confirmed AVX2+FMA; `raw` and `y` lengths are zipped safely.
            return unsafe { vec_dot_q5_k_q8_k_avx2(raw, y) };
        }
    }
    let mut sum = 0.0f32;
    for (blk, yb) in raw.chunks_exact(176).zip(y.iter()) {
        let d = f16_to_f32(read_u16_le(&blk[0..2])) * yb.d;
        let dmin = f16_to_f32(read_u16_le(&blk[2..4])) * yb.d;
        let scales = &blk[4..16];
        let qh = &blk[16..48];
        let qs = &blk[48..176];
        let mut sum_min = 0i32;
        let mut sum_dot = 0i32;
        for g in 0..4 {
            let (sc1, m1) = get_scale_min_k4(g * 2, scales);
            let (sc2, m2) = get_scale_min_k4(g * 2 + 1, scales);
            sum_min += (m1 as i32) * ((yb.bsums[g * 4] as i32) + (yb.bsums[g * 4 + 1] as i32))
                + (m2 as i32) * ((yb.bsums[g * 4 + 2] as i32) + (yb.bsums[g * 4 + 3] as i32));
            let u1 = 1u8 << (g * 2);
            let u2 = 1u8 << (g * 2 + 1);
            let mut s1 = 0i32;
            let mut s2 = 0i32;
            for l in 0..32 {
                let q = qs[g * 32 + l];
                let q1 = (q & 0x0F) as i32 + if (qh[l] & u1) != 0 { 16 } else { 0 };
                let q2 = (q >> 4) as i32 + if (qh[l] & u2) != 0 { 16 } else { 0 };
                s1 += q1 * (yb.qs[g * 64 + l] as i32);
                s2 += q2 * (yb.qs[g * 64 + 32 + l] as i32);
            }
            sum_dot += (sc1 as i32) * s1 + (sc2 as i32) * s2;
        }
        sum += d * (sum_dot as f32) - dmin * (sum_min as f32);
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn vec_dot_q6_k_q8_k_avx2(raw: &[u8], y: &[BlockQ8K]) -> f32 {
    use std::arch::x86_64::*;

    let mask_lo = _mm256_set1_epi8(0x0F);
    let mask_h2 = _mm256_set1_epi8(0x03);
    let mut acc_f = _mm256_setzero_ps();
    let mut bias_f = 0.0f32;

    for (blk, yb) in raw.chunks_exact(210).zip(y.iter()) {
        let d = f16_to_f32(read_u16_le(&blk[208..210])) * yb.d;
        let ql_ptr = blk.as_ptr();
        let qh_ptr = blk.as_ptr().wrapping_add(128);
        let sc = &blk[192..208];
        let yq_ptr = yb.qs.as_ptr();

        let mut bias_i = 0i32;
        for s in 0..16 {
            bias_i += (sc[s] as i8 as i32) * (yb.bsums[s] as i32);
        }
        bias_f -= d * 32.0 * (bias_i as f32);

        let mut sum_dot_i = _mm256_setzero_si256();
        for half in 0..2 {
            let ql_off = half * 64;
            let qh_off = half * 32;
            let sc_base = half * 8;
            let y_base = half * 128;

            // SAFETY: `ql_off + 64 <= 128`, `qh_off + 32 <= 64`, `y_base + 128 <= 256`.
            unsafe {
                let ql0 = _mm256_loadu_si256(ql_ptr.add(ql_off) as *const __m256i);
                let ql1 = _mm256_loadu_si256(ql_ptr.add(ql_off + 32) as *const __m256i);
                let qh = _mm256_loadu_si256(qh_ptr.add(qh_off) as *const __m256i);

                let q1 = _mm256_or_si256(
                    _mm256_and_si256(ql0, mask_lo),
                    _mm256_slli_epi16(_mm256_and_si256(qh, mask_h2), 4),
                );
                let q2 = _mm256_or_si256(
                    _mm256_and_si256(ql1, mask_lo),
                    _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh, 2), mask_h2), 4),
                );
                let q3 = _mm256_or_si256(
                    _mm256_and_si256(_mm256_srli_epi16(ql0, 4), mask_lo),
                    _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh, 4), mask_h2), 4),
                );
                let q4 = _mm256_or_si256(
                    _mm256_and_si256(_mm256_srli_epi16(ql1, 4), mask_lo),
                    _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh, 6), mask_h2), 4),
                );

                // Each 32-byte vector splits into low 16 (scale sc_base+k) and high 16 (scale sc_base+k+1)
                let pair_sc = |s_lo: i8, s_hi: i8| {
                    let lo128 = _mm_set1_epi16(s_lo as i16);
                    let hi128 = _mm_set1_epi16(s_hi as i16);
                    _mm256_set_m128i(hi128, lo128)
                };

                let y1 = _mm256_loadu_si256(yq_ptr.add(y_base) as *const __m256i);
                let y2 = _mm256_loadu_si256(yq_ptr.add(y_base + 32) as *const __m256i);
                let y3 = _mm256_loadu_si256(yq_ptr.add(y_base + 64) as *const __m256i);
                let y4 = _mm256_loadu_si256(yq_ptr.add(y_base + 96) as *const __m256i);

                let d1 = _mm256_madd_epi16(_mm256_maddubs_epi16(q1, y1), pair_sc(sc[sc_base] as i8, sc[sc_base + 1] as i8));
                let d2 = _mm256_madd_epi16(_mm256_maddubs_epi16(q2, y2), pair_sc(sc[sc_base + 2] as i8, sc[sc_base + 3] as i8));
                let d3 = _mm256_madd_epi16(_mm256_maddubs_epi16(q3, y3), pair_sc(sc[sc_base + 4] as i8, sc[sc_base + 5] as i8));
                let d4 = _mm256_madd_epi16(_mm256_maddubs_epi16(q4, y4), pair_sc(sc[sc_base + 6] as i8, sc[sc_base + 7] as i8));

                sum_dot_i = _mm256_add_epi32(sum_dot_i, _mm256_add_epi32(_mm256_add_epi32(d1, d2), _mm256_add_epi32(d3, d4)));
            }
        }
        acc_f = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sum_dot_i), acc_f);
    }

    let hi = _mm256_extractf128_ps(acc_f, 1);
    let lo = _mm256_castps256_ps128(acc_f);
    let s4 = _mm_add_ps(lo, hi);
    let s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
    let s1 = _mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 1));
    _mm_cvtss_f32(s1) + bias_f
}

/// High-speed zero-spill AVX-VNNI (`vpdpbusd` + F16C) `Q6_K x Q8_K` dot product.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c,avxvnni")]
#[allow(clippy::incompatible_msrv)]
unsafe fn vec_dot_q6_k_q8_k_vnni(raw: &[u8], y: &[BlockQ8K]) -> f32 {
    use std::arch::x86_64::*;

    let mask_lo = _mm256_set1_epi8(0x0F);
    let mask_h2 = _mm256_set1_epi8(0x03);
    let zero = _mm256_setzero_si256();
    let mut acc_f = _mm256_setzero_ps();
    let mut bias_f = 0.0f32;

    for (blk, yb) in raw.chunks_exact(210).zip(y.iter()) {
        let h = read_u16_le(&blk[208..210]) as i32;
        let d = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(h))) * yb.d;
        let ql_ptr = blk.as_ptr();
        let qh_ptr = blk.as_ptr().wrapping_add(128);
        let sc = &blk[192..208];
        let yq_ptr = yb.qs.as_ptr();

        let mut bias_i = 0i32;
        for s in 0..16 {
            bias_i += (sc[s] as i8 as i32) * (yb.bsums[s] as i32);
        }
        bias_f -= d * 32.0 * (bias_i as f32);

        let mut sum_dot_i = zero;
        for half in 0..2 {
            let ql_off = half * 64;
            let qh_off = half * 32;
            let sc_base = half * 8;
            let y_base = half * 128;

            // SAFETY: `ql_off + 64 <= 128`, `qh_off + 32 <= 64`, `y_base + 128 <= 256`.
            unsafe {
                let ql0 = _mm256_loadu_si256(ql_ptr.add(ql_off) as *const __m256i);
                let ql1 = _mm256_loadu_si256(ql_ptr.add(ql_off + 32) as *const __m256i);
                let qh = _mm256_loadu_si256(qh_ptr.add(qh_off) as *const __m256i);

                let q1 = _mm256_or_si256(_mm256_and_si256(ql0, mask_lo), _mm256_slli_epi16(_mm256_and_si256(qh, mask_h2), 4));
                let q2 = _mm256_or_si256(_mm256_and_si256(ql1, mask_lo), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh, 2), mask_h2), 4));
                let q3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql0, 4), mask_lo), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh, 4), mask_h2), 4));
                let q4 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql1, 4), mask_lo), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh, 6), mask_h2), 4));

                let pair_sc32 = |s_lo: i8, s_hi: i8| _mm256_set_m128i(_mm_set1_epi32(s_hi as i32), _mm_set1_epi32(s_lo as i32));

                let d1 = _mm256_mullo_epi32(
                    _mm256_dpbusd_avx_epi32(zero, q1, _mm256_loadu_si256(yq_ptr.add(y_base) as *const __m256i)),
                    pair_sc32(sc[sc_base] as i8, sc[sc_base + 1] as i8),
                );
                let d2 = _mm256_mullo_epi32(
                    _mm256_dpbusd_avx_epi32(zero, q2, _mm256_loadu_si256(yq_ptr.add(y_base + 32) as *const __m256i)),
                    pair_sc32(sc[sc_base + 2] as i8, sc[sc_base + 3] as i8),
                );
                let d3 = _mm256_mullo_epi32(
                    _mm256_dpbusd_avx_epi32(zero, q3, _mm256_loadu_si256(yq_ptr.add(y_base + 64) as *const __m256i)),
                    pair_sc32(sc[sc_base + 4] as i8, sc[sc_base + 5] as i8),
                );
                let d4 = _mm256_mullo_epi32(
                    _mm256_dpbusd_avx_epi32(zero, q4, _mm256_loadu_si256(yq_ptr.add(y_base + 96) as *const __m256i)),
                    pair_sc32(sc[sc_base + 6] as i8, sc[sc_base + 7] as i8),
                );
                sum_dot_i = _mm256_add_epi32(sum_dot_i, _mm256_add_epi32(_mm256_add_epi32(d1, d2), _mm256_add_epi32(d3, d4)));
            }
        }
        acc_f = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sum_dot_i), acc_f);
    }

    let hi = _mm256_extractf128_ps(acc_f, 1);
    let lo = _mm256_castps256_ps128(acc_f);
    let s4 = _mm_add_ps(lo, hi);
    let s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
    let s1 = _mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 1));
    _mm_cvtss_f32(s1) + bias_f
}

/// Fast quantized `Q6_K x Q8_K` dot product using AVX-VNNI (`vpdpbusd` + F16C) when available, else AVX2.
#[inline]
pub fn vec_dot_q6_k_q8_k(raw: &[u8], y: &[BlockQ8K]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
            && std::arch::is_x86_feature_detected!("f16c")
            && std::arch::is_x86_feature_detected!("avxvnni")
        {
            // SAFETY: Runtime check confirmed AVX2+FMA+F16C+AVXVNNI; `raw` and `y` lengths are zipped safely.
            return unsafe { vec_dot_q6_k_q8_k_vnni(raw, y) };
        }
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
            // SAFETY: Runtime check confirmed AVX2+FMA; `raw` and `y` lengths are zipped safely.
            return unsafe { vec_dot_q6_k_q8_k_avx2(raw, y) };
        }
    }
    let mut sum = 0.0f32;
    for (blk, yb) in raw.chunks_exact(210).zip(y.iter()) {
        let d = f16_to_f32(read_u16_le(&blk[208..210])) * yb.d;
        let ql = &blk[0..128];
        let qh = &blk[128..192];
        let sc = &blk[192..208];
        let mut sum_i = 0i32;
        for half in 0..2 {
            let ql_b = half * 64;
            let qh_b = half * 32;
            let sc_b = half * 8;
            let y_b = half * 128;
            for l in 0..32 {
                let is = l / 16;
                let q1 = (((ql[ql_b + l] & 0x0F) | ((qh[qh_b + l] & 0x03) << 4)) as i32) - 32;
                let q2 = (((ql[ql_b + l + 32] & 0x0F) | (((qh[qh_b + l] >> 2) & 0x03) << 4)) as i32) - 32;
                let q3 = (((ql[ql_b + l] >> 4) | (((qh[qh_b + l] >> 4) & 0x03) << 4)) as i32) - 32;
                let q4 = (((ql[ql_b + l + 32] >> 4) | (((qh[qh_b + l] >> 6) & 0x03) << 4)) as i32) - 32;
                sum_i += (sc[sc_b + is] as i8 as i32) * q1 * (yb.qs[y_b + l] as i32);
                sum_i += (sc[sc_b + is + 2] as i8 as i32) * q2 * (yb.qs[y_b + l + 32] as i32);
                sum_i += (sc[sc_b + is + 4] as i8 as i32) * q3 * (yb.qs[y_b + l + 64] as i32);
                sum_i += (sc[sc_b + is + 6] as i8 as i32) * q4 * (yb.qs[y_b + l + 96] as i32);
            }
        }
        sum += d * (sum_i as f32);
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn vec_dot_iq4_xs_q8_k_avx2(raw: &[u8], y: &[BlockQ8K]) -> f32 {
    use std::arch::x86_64::*;

    // SAFETY: `KVALUES_IQ4NL` is a 16-byte static array.
    let lut128 = unsafe { _mm_loadu_si128(KVALUES_IQ4NL.as_ptr() as *const __m128i) };
    let mask_lo128 = _mm_set1_epi8(0x0F);
    let mut acc_f = _mm256_setzero_ps();

    for (blk, yb) in raw.chunks_exact(136).zip(y.iter()) {
        let d = f16_to_f32(read_u16_le(&blk[0..2])) * yb.d;
        let scales_h = read_u16_le(&blk[2..4]);
        let scales_l = &blk[4..8];
        let qs_ptr = blk.as_ptr().wrapping_add(8);
        let yq_ptr = yb.qs.as_ptr();

        let mut sum_dot_i = _mm256_setzero_si256();
        for ib in 0..8 {
            let ls = (((scales_l[ib / 2] >> (4 * (ib & 1))) & 0x0F) as i32
                | ((((scales_h >> (2 * ib)) & 0x03) as i32) << 4))
                - 32;
            // SAFETY: `ib * 16 + 16 <= 128` inside `blk[8..136]`, `ib * 32 + 32 <= 256` inside `yb.qs`.
            unsafe {
                let q16 = _mm_loadu_si128(qs_ptr.add(ib * 16) as *const __m128i);
                let n_lo = _mm_and_si128(q16, mask_lo128);
                let n_hi = _mm_and_si128(_mm_srli_epi16(q16, 4), mask_lo128);
                let v_lo = _mm_shuffle_epi8(lut128, n_lo);
                let v_hi = _mm_shuffle_epi8(lut128, n_hi);

                let y_lo = _mm_loadu_si128(yq_ptr.add(ib * 32) as *const __m128i);
                let y_hi = _mm_loadu_si128(yq_ptr.add(ib * 32 + 16) as *const __m128i);

                let p_lo = _mm256_madd_epi16(_mm256_cvtepi8_epi16(v_lo), _mm256_cvtepi8_epi16(y_lo));
                let p_hi = _mm256_madd_epi16(_mm256_cvtepi8_epi16(v_hi), _mm256_cvtepi8_epi16(y_hi));
                let sub = _mm256_add_epi32(p_lo, p_hi);
                sum_dot_i = _mm256_add_epi32(sum_dot_i, _mm256_mullo_epi32(sub, _mm256_set1_epi32(ls)));
            }
        }
        acc_f = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sum_dot_i), acc_f);
    }

    let hi = _mm256_extractf128_ps(acc_f, 1);
    let lo = _mm256_castps256_ps128(acc_f);
    let s4 = _mm_add_ps(lo, hi);
    let s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
    let s1 = _mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 1));
    _mm_cvtss_f32(s1)
}

/// Fast quantized `IQ4_XS x Q8_K` dot product using AVX2 `pshufb` LUT + `vpmaddwd`.
#[inline]
pub fn vec_dot_iq4_xs_q8_k(raw: &[u8], y: &[BlockQ8K]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
            // SAFETY: Runtime check confirmed AVX2+FMA; `raw` and `y` lengths are zipped safely.
            return unsafe { vec_dot_iq4_xs_q8_k_avx2(raw, y) };
        }
    }
    let mut sum = 0.0f32;
    for (blk, yb) in raw.chunks_exact(136).zip(y.iter()) {
        let d = f16_to_f32(read_u16_le(&blk[0..2])) * yb.d;
        let scales_h = read_u16_le(&blk[2..4]);
        let scales_l = &blk[4..8];
        let qs = &blk[8..136];
        let mut sum_i = 0i32;
        for ib in 0..8 {
            let ls = (((scales_l[ib / 2] >> (4 * (ib & 1))) & 0x0F) as i32
                | ((((scales_h >> (2 * ib)) & 0x03) as i32) << 4))
                - 32;
            let q = &qs[ib * 16..(ib + 1) * 16];
            let base = ib * 32;
            let mut s = 0i32;
            for j in 0..16 {
                s += (KVALUES_IQ4NL[(q[j] & 0x0F) as usize] as i32) * (yb.qs[base + j] as i32);
                s += (KVALUES_IQ4NL[(q[j] >> 4) as usize] as i32) * (yb.qs[base + 16 + j] as i32);
            }
            sum_i += ls * s;
        }
        sum += d * (sum_i as f32);
    }
    sum
}

/// Dispatch any super-block-256 K-quant (`Q4_K`, `Q5_K`, `Q6_K`, `IQ4_XS`) against `BlockQ8K` using AVX2+FMA.
#[inline]
pub fn vec_dot_k_q8_k(dtype: DType, raw: &[u8], y: &[BlockQ8K]) -> f32 {
    match dtype {
        DType::Q4K => vec_dot_q4_k_q8_k(raw, y),
        DType::Q5K => vec_dot_q5_k_q8_k(raw, y),
        DType::Q6K => vec_dot_q6_k_q8_k(raw, y),
        DType::IQ4XS => vec_dot_iq4_xs_q8_k(raw, y),
        _ => 0.0,
    }
}

/// Returns `true` if `dtype` is supported by our fast AVX2 `BlockQ8K` MoE kernels (`Q4_K`, `Q5_K`, `Q6_K`, `IQ4_XS`).
#[inline]
pub const fn is_fast_k_moe_dtype(dtype: DType) -> bool {
    matches!(dtype, DType::Q4K | DType::Q5K | DType::Q6K | DType::IQ4XS)
}

/// Fused 2-row AVX2 `Q5_K x Q8_K` dot product sharing `y` in YMM registers.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn vec_dot_q5_k_q8_k_pair_avx2(raw_a: &[u8], raw_b: &[u8], y: &[BlockQ8K]) -> (f32, f32) {
    use std::arch::x86_64::*;

    let mask_lo = _mm256_set1_epi8(0x0F);
    let bit16 = _mm256_set1_epi8(0x10);
    let zero = _mm256_setzero_si256();
    let mut acc_a = _mm256_setzero_ps();
    let mut acc_b = _mm256_setzero_ps();
    let mut min_a = 0.0f32;
    let mut min_b = 0.0f32;

    for ((ba, bb), yb) in raw_a.chunks_exact(176).zip(raw_b.chunks_exact(176)).zip(y.iter()) {
        let da = f16_to_f32(read_u16_le(&ba[0..2])) * yb.d;
        let dma = f16_to_f32(read_u16_le(&ba[2..4])) * yb.d;
        let db = f16_to_f32(read_u16_le(&bb[0..2])) * yb.d;
        let dmb = f16_to_f32(read_u16_le(&bb[2..4])) * yb.d;
        let sca = &ba[4..16];
        let scb = &bb[4..16];
        let qha_p = ba.as_ptr().wrapping_add(16);
        let qhb_p = bb.as_ptr().wrapping_add(16);
        let qsa_p = ba.as_ptr().wrapping_add(48);
        let qsb_p = bb.as_ptr().wrapping_add(48);
        let yq_p = yb.qs.as_ptr();

        // SAFETY: `qha_p` and `qhb_p` cover 32-byte `qh` slices inside 176-byte Q5_K blocks.
        let (qha, qhb) = unsafe {
            (
                _mm256_loadu_si256(qha_p as *const __m256i),
                _mm256_loadu_si256(qhb_p as *const __m256i),
            )
        };
        let mut ma_i = 0i32;
        let mut mb_i = 0i32;
        let mut sa_i = _mm256_setzero_si256();
        let mut sb_i = _mm256_setzero_si256();

        for g in 0..4 {
            let (sa1, ma1) = get_scale_min_k4(g * 2, sca);
            let (sa2, ma2) = get_scale_min_k4(g * 2 + 1, sca);
            let (sb1, mb1) = get_scale_min_k4(g * 2, scb);
            let (sb2, mb2) = get_scale_min_k4(g * 2 + 1, scb);
            let bs1 = (yb.bsums[g * 4] as i32) + (yb.bsums[g * 4 + 1] as i32);
            let bs2 = (yb.bsums[g * 4 + 2] as i32) + (yb.bsums[g * 4 + 3] as i32);
            ma_i += (ma1 as i32) * bs1 + (ma2 as i32) * bs2;
            mb_i += (mb1 as i32) * bs1 + (mb2 as i32) * bs2;
            let m_u1 = _mm256_set1_epi8((1u8 << (g * 2)) as i8);
            let m_u2 = _mm256_set1_epi8((1u8 << (g * 2 + 1)) as i8);

            // SAFETY: `g * 32 + 32 <= 128`, `g * 64 + 64 <= 256`.
            unsafe {
                let y_lo = _mm256_loadu_si256(yq_p.add(g * 64) as *const __m256i);
                let y_hi = _mm256_loadu_si256(yq_p.add(g * 64 + 32) as *const __m256i);

                let qa = _mm256_loadu_si256(qsa_p.add(g * 32) as *const __m256i);
                let ha1 = _mm256_andnot_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qha, m_u1), zero), bit16);
                let ha2 = _mm256_andnot_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qha, m_u2), zero), bit16);
                let qa_lo = _mm256_or_si256(_mm256_and_si256(qa, mask_lo), ha1);
                let qa_hi = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(qa, 4), mask_lo), ha2);
                let da_l = _mm256_madd_epi16(_mm256_maddubs_epi16(qa_lo, y_lo), _mm256_set1_epi16(sa1 as i16));
                let da_h = _mm256_madd_epi16(_mm256_maddubs_epi16(qa_hi, y_hi), _mm256_set1_epi16(sa2 as i16));
                sa_i = _mm256_add_epi32(sa_i, _mm256_add_epi32(da_l, da_h));

                let qb = _mm256_loadu_si256(qsb_p.add(g * 32) as *const __m256i);
                let hb1 = _mm256_andnot_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qhb, m_u1), zero), bit16);
                let hb2 = _mm256_andnot_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qhb, m_u2), zero), bit16);
                let qb_lo = _mm256_or_si256(_mm256_and_si256(qb, mask_lo), hb1);
                let qb_hi = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(qb, 4), mask_lo), hb2);
                let db_l = _mm256_madd_epi16(_mm256_maddubs_epi16(qb_lo, y_lo), _mm256_set1_epi16(sb1 as i16));
                let db_h = _mm256_madd_epi16(_mm256_maddubs_epi16(qb_hi, y_hi), _mm256_set1_epi16(sb2 as i16));
                sb_i = _mm256_add_epi32(sb_i, _mm256_add_epi32(db_l, db_h));
            }
        }
        acc_a = _mm256_fmadd_ps(_mm256_set1_ps(da), _mm256_cvtepi32_ps(sa_i), acc_a);
        acc_b = _mm256_fmadd_ps(_mm256_set1_ps(db), _mm256_cvtepi32_ps(sb_i), acc_b);
        min_a -= dma * (ma_i as f32);
        min_b -= dmb * (mb_i as f32);
    }

    let hsum = |v: __m256| -> f32 {
        let hi = _mm256_extractf128_ps(v, 1);
        let lo = _mm256_castps256_ps128(v);
        let s4 = _mm_add_ps(lo, hi);
        let s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
        _mm_cvtss_f32(_mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 1)))
    };
    (hsum(acc_a) + min_a, hsum(acc_b) + min_b)
}

/// 4-token register-reused AVX2 `Q5_K x Q8_K` dot product (loads weight row ONCE from DDR5 for 4 tokens!).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn vec_dot_q5_k_q8_k_4tok_avx2(
    raw: &[u8],
    y0: &[BlockQ8K],
    y1: &[BlockQ8K],
    y2: &[BlockQ8K],
    y3: &[BlockQ8K],
) -> [f32; 4] {
    use std::arch::x86_64::*;

    let mask_lo = _mm256_set1_epi8(0x0F);
    let bit16 = _mm256_set1_epi8(0x10);
    let zero = _mm256_setzero_si256();
    let mut acc = [_mm256_setzero_ps(); 4];
    let mut mins = [0.0f32; 4];

    for (bi, blk) in raw.chunks_exact(176).enumerate() {
        let dw = f16_to_f32(read_u16_le(&blk[0..2]));
        let dmw = f16_to_f32(read_u16_le(&blk[2..4]));
        let scales = &blk[4..16];
        let qh_p = blk.as_ptr().wrapping_add(16);
        let qs_p = blk.as_ptr().wrapping_add(48);
        let yb = [&y0[bi], &y1[bi], &y2[bi], &y3[bi]];

        // SAFETY: `qh_p` covers `blk[16..48]` (32 bytes).
        let qh_vec = unsafe { _mm256_loadu_si256(qh_p as *const __m256i) };
        let mut s_dot = [_mm256_setzero_si256(); 4];
        let mut s_min = [0i32; 4];

        for g in 0..4 {
            let (sc1, m1) = get_scale_min_k4(g * 2, scales);
            let (sc2, m2) = get_scale_min_k4(g * 2 + 1, scales);
            let vsc1 = _mm256_set1_epi16(sc1 as i16);
            let vsc2 = _mm256_set1_epi16(sc2 as i16);
            let m_u1 = _mm256_set1_epi8((1u8 << (g * 2)) as i8);
            let m_u2 = _mm256_set1_epi8((1u8 << (g * 2 + 1)) as i8);

            // SAFETY: `g * 32 + 32 <= 128` inside `blk[48..176]`, `g * 64 + 64 <= 256` inside `yb[tk].qs`.
            unsafe {
                let q_raw = _mm256_loadu_si256(qs_p.add(g * 32) as *const __m256i);
                let h1 = _mm256_andnot_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qh_vec, m_u1), zero), bit16);
                let h2 = _mm256_andnot_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qh_vec, m_u2), zero), bit16);
                let q_lo = _mm256_or_si256(_mm256_and_si256(q_raw, mask_lo), h1);
                let q_hi = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q_raw, 4), mask_lo), h2);

                for tk in 0..4 {
                    let yq = yb[tk].qs.as_ptr();
                    let bs1 = (yb[tk].bsums[g * 4] as i32) + (yb[tk].bsums[g * 4 + 1] as i32);
                    let bs2 = (yb[tk].bsums[g * 4 + 2] as i32) + (yb[tk].bsums[g * 4 + 3] as i32);
                    s_min[tk] += (m1 as i32) * bs1 + (m2 as i32) * bs2;
                    let y_lo = _mm256_loadu_si256(yq.add(g * 64) as *const __m256i);
                    let y_hi = _mm256_loadu_si256(yq.add(g * 64 + 32) as *const __m256i);
                    let d_lo = _mm256_madd_epi16(_mm256_maddubs_epi16(q_lo, y_lo), vsc1);
                    let d_hi = _mm256_madd_epi16(_mm256_maddubs_epi16(q_hi, y_hi), vsc2);
                    s_dot[tk] = _mm256_add_epi32(s_dot[tk], _mm256_add_epi32(d_lo, d_hi));
                }
            }
        }
        for tk in 0..4 {
            acc[tk] = _mm256_fmadd_ps(_mm256_set1_ps(dw * yb[tk].d), _mm256_cvtepi32_ps(s_dot[tk]), acc[tk]);
            mins[tk] -= (dmw * yb[tk].d) * (s_min[tk] as f32);
        }
    }

    let hsum = |v: __m256| -> f32 {
        let hi = _mm256_extractf128_ps(v, 1);
        let lo = _mm256_castps256_ps128(v);
        let s4 = _mm_add_ps(lo, hi);
        let s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
        _mm_cvtss_f32(_mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 1)))
    };
    [
        hsum(acc[0]) + mins[0],
        hsum(acc[1]) + mins[1],
        hsum(acc[2]) + mins[2],
        hsum(acc[3]) + mins[3],
    ]
}

/// 4-token register-reused AVX2 `Q6_K x Q8_K` dot product (loads weight row ONCE from DDR5 for 4 tokens!).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn vec_dot_q6_k_q8_k_4tok_avx2(
    raw: &[u8],
    y0: &[BlockQ8K],
    y1: &[BlockQ8K],
    y2: &[BlockQ8K],
    y3: &[BlockQ8K],
) -> [f32; 4] {
    use std::arch::x86_64::*;

    let mask_lo = _mm256_set1_epi8(0x0F);
    let mask_h2 = _mm256_set1_epi8(0x03);
    let mut acc = [_mm256_setzero_ps(); 4];
    let mut bias = [0.0f32; 4];

    for (bi, blk) in raw.chunks_exact(210).enumerate() {
        let dw = f16_to_f32(read_u16_le(&blk[208..210]));
        let ql_p = blk.as_ptr();
        let qh_p = blk.as_ptr().wrapping_add(128);
        let sc = &blk[192..208];
        let yb = [&y0[bi], &y1[bi], &y2[bi], &y3[bi]];

        for tk in 0..4 {
            let mut bi_sum = 0i32;
            for s in 0..16 {
                bi_sum += (sc[s] as i8 as i32) * (yb[tk].bsums[s] as i32);
            }
            bias[tk] -= (dw * yb[tk].d) * 32.0 * (bi_sum as f32);
        }

        let mut s_dot = [_mm256_setzero_si256(); 4];
        for half in 0..2 {
            let ql_off = half * 64;
            let qh_off = half * 32;
            let sc_base = half * 8;
            let y_base = half * 128;

            // SAFETY: `ql_off + 64 <= 128`, `qh_off + 32 <= 64`, `y_base + 128 <= 256`.
            unsafe {
                let ql0 = _mm256_loadu_si256(ql_p.add(ql_off) as *const __m256i);
                let ql1 = _mm256_loadu_si256(ql_p.add(ql_off + 32) as *const __m256i);
                let qh = _mm256_loadu_si256(qh_p.add(qh_off) as *const __m256i);

                let q1 = _mm256_or_si256(_mm256_and_si256(ql0, mask_lo), _mm256_slli_epi16(_mm256_and_si256(qh, mask_h2), 4));
                let q2 = _mm256_or_si256(_mm256_and_si256(ql1, mask_lo), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh, 2), mask_h2), 4));
                let q3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql0, 4), mask_lo), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh, 4), mask_h2), 4));
                let q4 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql1, 4), mask_lo), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh, 6), mask_h2), 4));

                let pair_sc = |s_lo: i8, s_hi: i8| _mm256_set_m128i(_mm_set1_epi16(s_hi as i16), _mm_set1_epi16(s_lo as i16));
                let sc1 = pair_sc(sc[sc_base] as i8, sc[sc_base + 1] as i8);
                let sc2 = pair_sc(sc[sc_base + 2] as i8, sc[sc_base + 3] as i8);
                let sc3 = pair_sc(sc[sc_base + 4] as i8, sc[sc_base + 5] as i8);
                let sc4 = pair_sc(sc[sc_base + 6] as i8, sc[sc_base + 7] as i8);

                for tk in 0..4 {
                    let yq = yb[tk].qs.as_ptr();
                    let d1 = _mm256_madd_epi16(_mm256_maddubs_epi16(q1, _mm256_loadu_si256(yq.add(y_base) as *const __m256i)), sc1);
                    let d2 = _mm256_madd_epi16(_mm256_maddubs_epi16(q2, _mm256_loadu_si256(yq.add(y_base + 32) as *const __m256i)), sc2);
                    let d3 = _mm256_madd_epi16(_mm256_maddubs_epi16(q3, _mm256_loadu_si256(yq.add(y_base + 64) as *const __m256i)), sc3);
                    let d4 = _mm256_madd_epi16(_mm256_maddubs_epi16(q4, _mm256_loadu_si256(yq.add(y_base + 96) as *const __m256i)), sc4);
                    s_dot[tk] = _mm256_add_epi32(s_dot[tk], _mm256_add_epi32(_mm256_add_epi32(d1, d2), _mm256_add_epi32(d3, d4)));
                }
            }
        }
        for tk in 0..4 {
            acc[tk] = _mm256_fmadd_ps(_mm256_set1_ps(dw * yb[tk].d), _mm256_cvtepi32_ps(s_dot[tk]), acc[tk]);
        }
    }

    let hsum = |v: __m256| -> f32 {
        let hi = _mm256_extractf128_ps(v, 1);
        let lo = _mm256_castps256_ps128(v);
        let s4 = _mm_add_ps(lo, hi);
        let s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
        _mm_cvtss_f32(_mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 1)))
    };
    [
        hsum(acc[0]) + bias[0],
        hsum(acc[1]) + bias[1],
        hsum(acc[2]) + bias[2],
        hsum(acc[3]) + bias[3],
    ]
}

/// Fused 2-row AVX2 `Q6_K x Q8_K` dot product sharing `y` in YMM registers (for Tier-1 Q6_K down decode!).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn vec_dot_q6_k_q8_k_pair_avx2(raw_a: &[u8], raw_b: &[u8], y: &[BlockQ8K]) -> (f32, f32) {
    use std::arch::x86_64::*;

    let mask_lo = _mm256_set1_epi8(0x0F);
    let mask_h2 = _mm256_set1_epi8(0x03);
    let mut acc_a = _mm256_setzero_ps();
    let mut acc_b = _mm256_setzero_ps();
    let mut bias_a = 0.0f32;
    let mut bias_b = 0.0f32;

    for ((ba, bb), yb) in raw_a.chunks_exact(210).zip(raw_b.chunks_exact(210)).zip(y.iter()) {
        let da = f16_to_f32(read_u16_le(&ba[208..210])) * yb.d;
        let db = f16_to_f32(read_u16_le(&bb[208..210])) * yb.d;
        let qla_p = ba.as_ptr();
        let qha_p = ba.as_ptr().wrapping_add(128);
        let sca = &ba[192..208];
        let qlb_p = bb.as_ptr();
        let qhb_p = bb.as_ptr().wrapping_add(128);
        let scb = &bb[192..208];
        let yq_p = yb.qs.as_ptr();

        let mut ba_i = 0i32;
        let mut bb_i = 0i32;
        for s in 0..16 {
            let bs = yb.bsums[s] as i32;
            ba_i += (sca[s] as i8 as i32) * bs;
            bb_i += (scb[s] as i8 as i32) * bs;
        }
        bias_a -= da * 32.0 * (ba_i as f32);
        bias_b -= db * 32.0 * (bb_i as f32);

        let mut sa_i = _mm256_setzero_si256();
        let mut sb_i = _mm256_setzero_si256();
        for half in 0..2 {
            let ql_off = half * 64;
            let qh_off = half * 32;
            let sc_b = half * 8;
            let y_b = half * 128;

            // SAFETY: `ql_off + 64 <= 128`, `qh_off + 32 <= 64`, `y_b + 128 <= 256`.
            unsafe {
                let y1 = _mm256_loadu_si256(yq_p.add(y_b) as *const __m256i);
                let y2 = _mm256_loadu_si256(yq_p.add(y_b + 32) as *const __m256i);
                let y3 = _mm256_loadu_si256(yq_p.add(y_b + 64) as *const __m256i);
                let y4 = _mm256_loadu_si256(yq_p.add(y_b + 96) as *const __m256i);

                let pair_sc = |s_lo: i8, s_hi: i8| _mm256_set_m128i(_mm_set1_epi16(s_hi as i16), _mm_set1_epi16(s_lo as i16));

                let ql0a = _mm256_loadu_si256(qla_p.add(ql_off) as *const __m256i);
                let ql1a = _mm256_loadu_si256(qla_p.add(ql_off + 32) as *const __m256i);
                let qha = _mm256_loadu_si256(qha_p.add(qh_off) as *const __m256i);
                let qa1 = _mm256_or_si256(_mm256_and_si256(ql0a, mask_lo), _mm256_slli_epi16(_mm256_and_si256(qha, mask_h2), 4));
                let qa2 = _mm256_or_si256(_mm256_and_si256(ql1a, mask_lo), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qha, 2), mask_h2), 4));
                let qa3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql0a, 4), mask_lo), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qha, 4), mask_h2), 4));
                let qa4 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql1a, 4), mask_lo), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qha, 6), mask_h2), 4));
                let da1 = _mm256_madd_epi16(_mm256_maddubs_epi16(qa1, y1), pair_sc(sca[sc_b] as i8, sca[sc_b + 1] as i8));
                let da2 = _mm256_madd_epi16(_mm256_maddubs_epi16(qa2, y2), pair_sc(sca[sc_b + 2] as i8, sca[sc_b + 3] as i8));
                let da3 = _mm256_madd_epi16(_mm256_maddubs_epi16(qa3, y3), pair_sc(sca[sc_b + 4] as i8, sca[sc_b + 5] as i8));
                let da4 = _mm256_madd_epi16(_mm256_maddubs_epi16(qa4, y4), pair_sc(sca[sc_b + 6] as i8, sca[sc_b + 7] as i8));
                sa_i = _mm256_add_epi32(sa_i, _mm256_add_epi32(_mm256_add_epi32(da1, da2), _mm256_add_epi32(da3, da4)));

                let ql0b = _mm256_loadu_si256(qlb_p.add(ql_off) as *const __m256i);
                let ql1b = _mm256_loadu_si256(qlb_p.add(ql_off + 32) as *const __m256i);
                let qhb = _mm256_loadu_si256(qhb_p.add(qh_off) as *const __m256i);
                let qb1 = _mm256_or_si256(_mm256_and_si256(ql0b, mask_lo), _mm256_slli_epi16(_mm256_and_si256(qhb, mask_h2), 4));
                let qb2 = _mm256_or_si256(_mm256_and_si256(ql1b, mask_lo), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhb, 2), mask_h2), 4));
                let qb3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql0b, 4), mask_lo), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhb, 4), mask_h2), 4));
                let qb4 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql1b, 4), mask_lo), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhb, 6), mask_h2), 4));
                let db1 = _mm256_madd_epi16(_mm256_maddubs_epi16(qb1, y1), pair_sc(scb[sc_b] as i8, scb[sc_b + 1] as i8));
                let db2 = _mm256_madd_epi16(_mm256_maddubs_epi16(qb2, y2), pair_sc(scb[sc_b + 2] as i8, scb[sc_b + 3] as i8));
                let db3 = _mm256_madd_epi16(_mm256_maddubs_epi16(qb3, y3), pair_sc(scb[sc_b + 4] as i8, scb[sc_b + 5] as i8));
                let db4 = _mm256_madd_epi16(_mm256_maddubs_epi16(qb4, y4), pair_sc(scb[sc_b + 6] as i8, scb[sc_b + 7] as i8));
                sb_i = _mm256_add_epi32(sb_i, _mm256_add_epi32(_mm256_add_epi32(db1, db2), _mm256_add_epi32(db3, db4)));
            }
        }
        acc_a = _mm256_fmadd_ps(_mm256_set1_ps(da), _mm256_cvtepi32_ps(sa_i), acc_a);
        acc_b = _mm256_fmadd_ps(_mm256_set1_ps(db), _mm256_cvtepi32_ps(sb_i), acc_b);
    }

    let hsum = |v: __m256| -> f32 {
        let hi = _mm256_extractf128_ps(v, 1);
        let lo = _mm256_castps256_ps128(v);
        let s4 = _mm_add_ps(lo, hi);
        let s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
        _mm_cvtss_f32(_mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 1)))
    };
    (hsum(acc_a) + bias_a, hsum(acc_b) + bias_b)
}

/// Zero-spill 4x8 AVX-VNNI (`vpdpbusd` + F16C) tiled GEMM for `Q5_K` against VNNI-packed `Q8_K`!
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c,avxvnni")]
#[allow(clippy::too_many_arguments, clippy::incompatible_msrv)]
unsafe fn q5_k_gemm_4x8_vnni(
    w_rows: &[u8],
    n_rows: usize,
    nb: usize,
    x_vnni: &[i32],
    x_bsums: &[i32],
    x_d: &[f32],
    n_grp: usize,
    out: &mut [f32],
) {
    use std::arch::x86_64::*;

    let mask_lo = _mm256_set1_epi8(0x0F);
    let bit16 = _mm256_set1_epi8(0x10);
    let zero = _mm256_setzero_si256();
    let rb = nb * 176;
    let out_stride = n_grp * 8;
    const MAX_NB_SLAB: usize = 8;

    let mut wq = Aligned32([0u8; MAX_NB_SLAB * 4 * 256]);
    let mut wsc = [[[0i32; 8]; 4]; MAX_NB_SLAB];
    let mut wmn = [[[0i32; 8]; 4]; MAX_NB_SLAB];
    let mut wd = [[0.0f32; 4]; MAX_NB_SLAB];
    let mut wdmin = [[0.0f32; 4]; MAX_NB_SLAB];

    let mut r0 = 0usize;
    while r0 + 4 <= n_rows {
        if r0 + 8 <= n_rows {
            // SAFETY: `(r0 + 7) * rb < w_rows.len()`; prefetch is non-faulting.
            unsafe {
                for pr in 4..8 {
                    _mm_prefetch(w_rows.as_ptr().add((r0 + pr) * rb) as *const i8, _MM_HINT_T0);
                }
            }
        }
        let mut b_base = 0usize;
        while b_base < nb {
            let nb_cur = (nb - b_base).min(MAX_NB_SLAB);
            for bi in 0..nb_cur {
                let b = b_base + bi;
                let mut f16_d = [0u16; 8];
                for r in 0..4 {
                    let off = (r0 + r) * rb + b * 176;
                    let blk = &w_rows[off..off + 176];
                    f16_d[r] = read_u16_le(&blk[0..2]);
                    f16_d[r + 4] = read_u16_le(&blk[2..4]);
                    let scales = &blk[4..16];
                    for s in 0..8 {
                        let (sc, mn) = get_scale_min_k4(s, scales);
                        wsc[bi][r][s] = sc as i32;
                        wmn[bi][r][s] = mn as i32;
                    }
                    let qhp = blk.as_ptr().wrapping_add(16);
                    let qsp = blk.as_ptr().wrapping_add(48);
                    let dst = wq.0.as_mut_ptr().wrapping_add((bi * 4 + r) * 256);
                    // SAFETY: `qhp` covers 32 bytes, `g*32+32 <= 128` inside `blk[48..176]`, `g*64+64 <= 256` inside `wq`.
                    unsafe {
                        let qh_vec = _mm256_loadu_si256(qhp as *const __m256i);
                        for g in 0..4 {
                            let m1 = _mm256_set1_epi8((1u8 << (g * 2)) as i8);
                            let m2 = _mm256_set1_epi8((1u8 << (g * 2 + 1)) as i8);
                            let h1 = _mm256_andnot_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qh_vec, m1), zero), bit16);
                            let h2 = _mm256_andnot_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qh_vec, m2), zero), bit16);
                            let raw = _mm256_loadu_si256(qsp.add(g * 32) as *const __m256i);
                            let lo = _mm256_or_si256(_mm256_and_si256(raw, mask_lo), h1);
                            let hi = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(raw, 4), mask_lo), h2);
                            _mm256_store_si256(dst.add(g * 64) as *mut __m256i, lo);
                            _mm256_store_si256(dst.add(g * 64 + 32) as *mut __m256i, hi);
                        }
                    }
                }
                // SAFETY: F16C enabled; `f16_d` holds 8 `u16`s.
                unsafe {
                    let h8 = _mm_loadu_si128(f16_d.as_ptr() as *const __m128i);
                    let mut tmp = [0.0f32; 8];
                    _mm256_storeu_ps(tmp.as_mut_ptr(), _mm256_cvtph_ps(h8));
                    wd[bi].copy_from_slice(&tmp[0..4]);
                    wdmin[bi].copy_from_slice(&tmp[4..8]);
                }
            }

            for g in 0..n_grp {
                // SAFETY: `out` has `n_rows * n_grp * 8` floats; AVX2+FMA+AVXVNNI enabled.
                unsafe {
                    let mut facc0 = if b_base == 0 { _mm256_setzero_ps() } else { _mm256_loadu_ps(out.as_ptr().add((r0) * out_stride + g * 8)) };
                    let mut facc1 = if b_base == 0 { _mm256_setzero_ps() } else { _mm256_loadu_ps(out.as_ptr().add((r0 + 1) * out_stride + g * 8)) };
                    let mut facc2 = if b_base == 0 { _mm256_setzero_ps() } else { _mm256_loadu_ps(out.as_ptr().add((r0 + 2) * out_stride + g * 8)) };
                    let mut facc3 = if b_base == 0 { _mm256_setzero_ps() } else { _mm256_loadu_ps(out.as_ptr().add((r0 + 3) * out_stride + g * 8)) };

                    for bi in 0..nb_cur {
                        let b = b_base + bi;
                        let xv_blk = x_vnni.as_ptr().add((g * nb + b) * 64 * 8);
                        let xb_blk = x_bsums.as_ptr().add((g * nb + b) * 8 * 8);
                        let w0p = wq.0.as_ptr().add((bi * 4) * 256) as *const i32;
                        let w1p = wq.0.as_ptr().add((bi * 4 + 1) * 256) as *const i32;
                        let w2p = wq.0.as_ptr().add((bi * 4 + 2) * 256) as *const i32;
                        let w3p = wq.0.as_ptr().add((bi * 4 + 3) * 256) as *const i32;

                        let mut s1_0 = _mm256_setzero_si256();
                        let mut s1_1 = _mm256_setzero_si256();
                        let mut s1_2 = _mm256_setzero_si256();
                        let mut s1_3 = _mm256_setzero_si256();
                        for s in 0..8 {
                            let mut a0 = _mm256_setzero_si256();
                            let mut a1 = _mm256_setzero_si256();
                            let mut a2 = _mm256_setzero_si256();
                            let mut a3 = _mm256_setzero_si256();
                            let kg0 = s * 8;
                            for u in 0..8 {
                                let kg = kg0 + u;
                                let codes = _mm256_loadu_si256(xv_blk.add(kg * 8) as *const __m256i);
                                a0 = _mm256_dpbusd_avx_epi32(a0, _mm256_set1_epi32(*w0p.add(kg)), codes);
                                a1 = _mm256_dpbusd_avx_epi32(a1, _mm256_set1_epi32(*w1p.add(kg)), codes);
                                a2 = _mm256_dpbusd_avx_epi32(a2, _mm256_set1_epi32(*w2p.add(kg)), codes);
                                a3 = _mm256_dpbusd_avx_epi32(a3, _mm256_set1_epi32(*w3p.add(kg)), codes);
                            }
                            s1_0 = _mm256_add_epi32(s1_0, _mm256_mullo_epi32(a0, _mm256_set1_epi32(wsc[bi][0][s])));
                            s1_1 = _mm256_add_epi32(s1_1, _mm256_mullo_epi32(a1, _mm256_set1_epi32(wsc[bi][1][s])));
                            s1_2 = _mm256_add_epi32(s1_2, _mm256_mullo_epi32(a2, _mm256_set1_epi32(wsc[bi][2][s])));
                            s1_3 = _mm256_add_epi32(s1_3, _mm256_mullo_epi32(a3, _mm256_set1_epi32(wsc[bi][3][s])));
                        }

                        let mut s2_0 = _mm256_setzero_si256();
                        let mut s2_1 = _mm256_setzero_si256();
                        let mut s2_2 = _mm256_setzero_si256();
                        let mut s2_3 = _mm256_setzero_si256();
                        for s in 0..8 {
                            let bsv = _mm256_loadu_si256(xb_blk.add(s * 8) as *const __m256i);
                            s2_0 = _mm256_add_epi32(s2_0, _mm256_mullo_epi32(bsv, _mm256_set1_epi32(wmn[bi][0][s])));
                            s2_1 = _mm256_add_epi32(s2_1, _mm256_mullo_epi32(bsv, _mm256_set1_epi32(wmn[bi][1][s])));
                            s2_2 = _mm256_add_epi32(s2_2, _mm256_mullo_epi32(bsv, _mm256_set1_epi32(wmn[bi][2][s])));
                            s2_3 = _mm256_add_epi32(s2_3, _mm256_mullo_epi32(bsv, _mm256_set1_epi32(wmn[bi][3][s])));
                        }

                        let xd = _mm256_loadu_ps(x_d.as_ptr().add((g * nb + b) * 8));
                        let res0 = _mm256_fnmadd_ps(_mm256_set1_ps(wdmin[bi][0]), _mm256_cvtepi32_ps(s2_0), _mm256_mul_ps(_mm256_set1_ps(wd[bi][0]), _mm256_cvtepi32_ps(s1_0)));
                        let res1 = _mm256_fnmadd_ps(_mm256_set1_ps(wdmin[bi][1]), _mm256_cvtepi32_ps(s2_1), _mm256_mul_ps(_mm256_set1_ps(wd[bi][1]), _mm256_cvtepi32_ps(s1_1)));
                        let res2 = _mm256_fnmadd_ps(_mm256_set1_ps(wdmin[bi][2]), _mm256_cvtepi32_ps(s2_2), _mm256_mul_ps(_mm256_set1_ps(wd[bi][2]), _mm256_cvtepi32_ps(s1_2)));
                        let res3 = _mm256_fnmadd_ps(_mm256_set1_ps(wdmin[bi][3]), _mm256_cvtepi32_ps(s2_3), _mm256_mul_ps(_mm256_set1_ps(wd[bi][3]), _mm256_cvtepi32_ps(s1_3)));
                        facc0 = _mm256_fmadd_ps(res0, xd, facc0);
                        facc1 = _mm256_fmadd_ps(res1, xd, facc1);
                        facc2 = _mm256_fmadd_ps(res2, xd, facc2);
                        facc3 = _mm256_fmadd_ps(res3, xd, facc3);
                    }
                    _mm256_storeu_ps(out.as_mut_ptr().add((r0) * out_stride + g * 8), facc0);
                    _mm256_storeu_ps(out.as_mut_ptr().add((r0 + 1) * out_stride + g * 8), facc1);
                    _mm256_storeu_ps(out.as_mut_ptr().add((r0 + 2) * out_stride + g * 8), facc2);
                    _mm256_storeu_ps(out.as_mut_ptr().add((r0 + 3) * out_stride + g * 8), facc3);
                }
            }
            b_base += nb_cur;
        }
        r0 += 4;
    }
}

/// Zero-spill 4x8 AVX-VNNI (`vpdpbusd` + F16C) tiled GEMM for `Q6_K` against VNNI-packed `Q8_K`!
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c,avxvnni")]
#[allow(clippy::too_many_arguments, clippy::incompatible_msrv)]
unsafe fn q6_k_gemm_4x8_vnni(
    w_rows: &[u8],
    n_rows: usize,
    nb: usize,
    x_vnni: &[i32],
    x_bsums16: &[i32], // [n_grp, nb, 16, 8]
    x_d: &[f32],
    n_grp: usize,
    out: &mut [f32],
) {
    use std::arch::x86_64::*;

    let mask_lo = _mm256_set1_epi8(0x0F);
    let mask_h2 = _mm256_set1_epi8(0x03);
    let rb = nb * 210;
    let out_stride = n_grp * 8;
    const MAX_NB_SLAB: usize = 8;

    let mut wq = Aligned32([0u8; MAX_NB_SLAB * 4 * 256]);
    let mut wsc = [[[0i32; 16]; 4]; MAX_NB_SLAB];
    let mut wd = [[0.0f32; 4]; MAX_NB_SLAB];

    let mut r0 = 0usize;
    while r0 + 4 <= n_rows {
        if r0 + 8 <= n_rows {
            // SAFETY: `(r0 + 7) * rb < w_rows.len()`; prefetch is non-faulting.
            unsafe {
                for pr in 4..8 {
                    _mm_prefetch(w_rows.as_ptr().add((r0 + pr) * rb) as *const i8, _MM_HINT_T0);
                }
            }
        }
        let mut b_base = 0usize;
        while b_base < nb {
            let nb_cur = (nb - b_base).min(MAX_NB_SLAB);
            for bi in 0..nb_cur {
                let b = b_base + bi;
                let mut f16_d = [0u16; 8];
                for r in 0..4 {
                    let off = (r0 + r) * rb + b * 210;
                    let blk = &w_rows[off..off + 210];
                    f16_d[r] = read_u16_le(&blk[208..210]);
                    let sc = &blk[192..208];
                    for s in 0..16 {
                        wsc[bi][r][s] = sc[s] as i8 as i32;
                    }
                    let qlp = blk.as_ptr();
                    let qhp = blk.as_ptr().wrapping_add(128);
                    let dst = wq.0.as_mut_ptr().wrapping_add((bi * 4 + r) * 256);
                    // SAFETY: `qlp` covers 128 bytes, `qhp` covers 64 bytes, `dst` covers 256 bytes.
                    unsafe {
                        for half in 0..2 {
                            let ql0 = _mm256_loadu_si256(qlp.add(half * 64) as *const __m256i);
                            let ql1 = _mm256_loadu_si256(qlp.add(half * 64 + 32) as *const __m256i);
                            let qh = _mm256_loadu_si256(qhp.add(half * 32) as *const __m256i);
                            let q1 = _mm256_or_si256(_mm256_and_si256(ql0, mask_lo), _mm256_slli_epi16(_mm256_and_si256(qh, mask_h2), 4));
                            let q2 = _mm256_or_si256(_mm256_and_si256(ql1, mask_lo), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh, 2), mask_h2), 4));
                            let q3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql0, 4), mask_lo), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh, 4), mask_h2), 4));
                            let q4 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql1, 4), mask_lo), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh, 6), mask_h2), 4));
                            let db = half * 128;
                            _mm256_store_si256(dst.add(db) as *mut __m256i, q1);
                            _mm256_store_si256(dst.add(db + 32) as *mut __m256i, q2);
                            _mm256_store_si256(dst.add(db + 64) as *mut __m256i, q3);
                            _mm256_store_si256(dst.add(db + 96) as *mut __m256i, q4);
                        }
                    }
                }
                // SAFETY: F16C enabled; `f16_d` holds 8 `u16`s.
                unsafe {
                    let h8 = _mm_loadu_si128(f16_d.as_ptr() as *const __m128i);
                    let mut tmp = [0.0f32; 8];
                    _mm256_storeu_ps(tmp.as_mut_ptr(), _mm256_cvtph_ps(h8));
                    wd[bi].copy_from_slice(&tmp[0..4]);
                }
            }

            for g in 0..n_grp {
                // SAFETY: `out` has `n_rows * n_grp * 8` floats; AVX2+FMA+AVXVNNI enabled.
                unsafe {
                    let mut facc0 = if b_base == 0 { _mm256_setzero_ps() } else { _mm256_loadu_ps(out.as_ptr().add((r0) * out_stride + g * 8)) };
                    let mut facc1 = if b_base == 0 { _mm256_setzero_ps() } else { _mm256_loadu_ps(out.as_ptr().add((r0 + 1) * out_stride + g * 8)) };
                    let mut facc2 = if b_base == 0 { _mm256_setzero_ps() } else { _mm256_loadu_ps(out.as_ptr().add((r0 + 2) * out_stride + g * 8)) };
                    let mut facc3 = if b_base == 0 { _mm256_setzero_ps() } else { _mm256_loadu_ps(out.as_ptr().add((r0 + 3) * out_stride + g * 8)) };

                    for bi in 0..nb_cur {
                        let b = b_base + bi;
                        let xv_blk = x_vnni.as_ptr().add((g * nb + b) * 64 * 8);
                        let xb_blk = x_bsums16.as_ptr().add((g * nb + b) * 16 * 8);
                        let w0p = wq.0.as_ptr().add((bi * 4) * 256) as *const i32;
                        let w1p = wq.0.as_ptr().add((bi * 4 + 1) * 256) as *const i32;
                        let w2p = wq.0.as_ptr().add((bi * 4 + 2) * 256) as *const i32;
                        let w3p = wq.0.as_ptr().add((bi * 4 + 3) * 256) as *const i32;

                        let mut s1_0 = _mm256_setzero_si256();
                        let mut s1_1 = _mm256_setzero_si256();
                        let mut s1_2 = _mm256_setzero_si256();
                        let mut s1_3 = _mm256_setzero_si256();
                        for s in 0..16 {
                            let bs32 = _mm256_slli_epi32(_mm256_loadu_si256(xb_blk.add(s * 8) as *const __m256i), 5);
                            let mut a0 = _mm256_sub_epi32(_mm256_setzero_si256(), bs32);
                            let mut a1 = a0;
                            let mut a2 = a0;
                            let mut a3 = a0;
                            let kg0 = s * 4;
                            for u in 0..4 {
                                let kg = kg0 + u;
                                let codes = _mm256_loadu_si256(xv_blk.add(kg * 8) as *const __m256i);
                                a0 = _mm256_dpbusd_avx_epi32(a0, _mm256_set1_epi32(*w0p.add(kg)), codes);
                                a1 = _mm256_dpbusd_avx_epi32(a1, _mm256_set1_epi32(*w1p.add(kg)), codes);
                                a2 = _mm256_dpbusd_avx_epi32(a2, _mm256_set1_epi32(*w2p.add(kg)), codes);
                                a3 = _mm256_dpbusd_avx_epi32(a3, _mm256_set1_epi32(*w3p.add(kg)), codes);
                            }
                            s1_0 = _mm256_add_epi32(s1_0, _mm256_mullo_epi32(a0, _mm256_set1_epi32(wsc[bi][0][s])));
                            s1_1 = _mm256_add_epi32(s1_1, _mm256_mullo_epi32(a1, _mm256_set1_epi32(wsc[bi][1][s])));
                            s1_2 = _mm256_add_epi32(s1_2, _mm256_mullo_epi32(a2, _mm256_set1_epi32(wsc[bi][2][s])));
                            s1_3 = _mm256_add_epi32(s1_3, _mm256_mullo_epi32(a3, _mm256_set1_epi32(wsc[bi][3][s])));
                        }

                        let xd = _mm256_loadu_ps(x_d.as_ptr().add((g * nb + b) * 8));
                        facc0 = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_set1_ps(wd[bi][0]), _mm256_cvtepi32_ps(s1_0)), xd, facc0);
                        facc1 = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_set1_ps(wd[bi][1]), _mm256_cvtepi32_ps(s1_1)), xd, facc1);
                        facc2 = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_set1_ps(wd[bi][2]), _mm256_cvtepi32_ps(s1_2)), xd, facc2);
                        facc3 = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_set1_ps(wd[bi][3]), _mm256_cvtepi32_ps(s1_3)), xd, facc3);
                    }
                    _mm256_storeu_ps(out.as_mut_ptr().add((r0) * out_stride + g * 8), facc0);
                    _mm256_storeu_ps(out.as_mut_ptr().add((r0 + 1) * out_stride + g * 8), facc1);
                    _mm256_storeu_ps(out.as_mut_ptr().add((r0 + 2) * out_stride + g * 8), facc2);
                    _mm256_storeu_ps(out.as_mut_ptr().add((r0 + 3) * out_stride + g * 8), facc3);
                }
            }
            b_base += nb_cur;
        }
        r0 += 4;
    }
}

/// Zero-alloc 4x8 AVX-VNNI (`vpdpbusd` + F16C) mixed-quant expert batch prefill (`Q4_K`/`Q5_K`/`Q6_K`)!
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c,avxvnni")]
#[allow(clippy::too_many_arguments, clippy::incompatible_msrv)]
unsafe fn moe_mixed_expert_batch_vnni(
    gate_dt: DType,
    up_dt: DType,
    down_dt: DType,
    w_gate_exp: &[u8],
    w_up_exp: &[u8],
    w_down_exp: &[u8],
    x_q8k_all: &[BlockQ8K],
    nb_dim: usize,
    tok_ids: &[u32],
    tok_ws: &[f32],
    exp_ff: usize,
    dim: usize,
    scratch: &mut MoeVnniScratch,
    out_buf: &mut [f32],
) {
    use std::arch::x86_64::*;

    let cnt = tok_ids.len();
    let nb_ff = exp_ff / 256;
    if cnt == 1 {
        let gate_rb = nb_dim * gate_dt.block_bytes();
        let up_rb = nb_dim * up_dt.block_bytes();
        let down_rb = nb_ff * down_dt.block_bytes();
        let y0 = &x_q8k_all[(tok_ids[0] as usize) * nb_dim..((tok_ids[0] as usize) + 1) * nb_dim];
        let mut act_f32 = [0.0f32; 512];
        let mut act_vec = Vec::new();
        let act_sl: &mut [f32] = if exp_ff <= 512 {
            &mut act_f32[..exp_ff]
        } else {
            act_vec.resize(exp_ff, 0.0);
            &mut act_vec
        };
        let mut act_q8k = [BlockQ8K::default(); 4];
        let mut act_q_vec = Vec::new();
        let aq_sl: &mut [BlockQ8K] = if nb_ff <= 4 {
            &mut act_q8k[..nb_ff]
        } else {
            act_q_vec.resize(nb_ff, BlockQ8K::default());
            &mut act_q_vec
        };
        for (r, slot) in act_sl.iter_mut().enumerate() {
            let (g, u) = if gate_dt == DType::Q4K && up_dt == DType::Q4K {
                // SAFETY: AVX2+FMA enabled; bounds verified.
                unsafe { vec_dot_q4_k_q8_k_pair_avx2(&w_gate_exp[r * gate_rb..(r + 1) * gate_rb], &w_up_exp[r * up_rb..(r + 1) * up_rb], y0) }
            } else if gate_dt == DType::Q5K && up_dt == DType::Q5K {
                // SAFETY: AVX2+FMA enabled; bounds verified.
                unsafe { vec_dot_q5_k_q8_k_pair_avx2(&w_gate_exp[r * gate_rb..(r + 1) * gate_rb], &w_up_exp[r * up_rb..(r + 1) * up_rb], y0) }
            } else {
                (
                    vec_dot_k_q8_k(gate_dt, &w_gate_exp[r * gate_rb..(r + 1) * gate_rb], y0),
                    vec_dot_k_q8_k(up_dt, &w_up_exp[r * up_rb..(r + 1) * up_rb], y0),
                )
            };
            *slot = (g / (1.0 + (-g).exp())) * u;
        }
        quantize_row_q8_k(act_sl, aq_sl);
        let ws = tok_ws[0];
        let mut r = 0usize;
        while r + 1 < dim {
            let o0 = r * down_rb;
            let o1 = o0 + down_rb;
            let (d0, d1) = match down_dt {
                // SAFETY: AVX2+FMA enabled by `target_feature`; `o1 + down_rb <= w_down_exp.len()`.
                DType::Q4K => unsafe { vec_dot_q4_k_q8_k_pair_avx2(&w_down_exp[o0..o0 + down_rb], &w_down_exp[o1..o1 + down_rb], aq_sl) },
                // SAFETY: AVX2+FMA enabled by `target_feature`; `o1 + down_rb <= w_down_exp.len()`.
                DType::Q5K => unsafe { vec_dot_q5_k_q8_k_pair_avx2(&w_down_exp[o0..o0 + down_rb], &w_down_exp[o1..o1 + down_rb], aq_sl) },
                // SAFETY: AVX2+FMA enabled by `target_feature`; `o1 + down_rb <= w_down_exp.len()`.
                DType::Q6K => unsafe { vec_dot_q6_k_q8_k_pair_avx2(&w_down_exp[o0..o0 + down_rb], &w_down_exp[o1..o1 + down_rb], aq_sl) },
                _ => (vec_dot_k_q8_k(down_dt, &w_down_exp[o0..o0 + down_rb], aq_sl), vec_dot_k_q8_k(down_dt, &w_down_exp[o1..o1 + down_rb], aq_sl)),
            };
            out_buf[r] = ws * d0;
            out_buf[r + 1] = ws * d1;
            r += 2;
        }
        if r < dim {
            out_buf[r] = ws * vec_dot_k_q8_k(down_dt, &w_down_exp[r * down_rb..(r + 1) * down_rb], aq_sl);
        }
        return;
    }

    let n_grp = cnt.div_ceil(8);
    let cols = n_grp * 8;
    let need_x_bs16 = gate_dt == DType::Q6K || up_dt == DType::Q6K;
    let need_a_bs16 = down_dt == DType::Q6K;

    let ensure_i32 = |v: &mut Vec<i32>, n: usize| { if v.len() < n { v.resize(n, 0); } };
    let ensure_f32 = |v: &mut Vec<f32>, n: usize| { if v.len() < n { v.resize(n, 0.0); } };
    let x_vnni_len = n_grp * nb_dim * 512;
    let x_bsum_len = n_grp * nb_dim * 64;
    let x_bsum16_len = n_grp * nb_dim * 128;
    let x_d_len = n_grp * nb_dim * 8;
    let gu_len = exp_ff * cols;
    let a_vnni_len = n_grp * nb_ff * 512;
    let a_bsum_len = n_grp * nb_ff * 64;
    let a_bsum16_len = n_grp * nb_ff * 128;
    let a_d_len = n_grp * nb_ff * 8;
    let d_out_len = dim * cols;

    ensure_i32(&mut scratch.x_vnni, x_vnni_len);
    ensure_i32(&mut scratch.x_bsums, x_bsum_len);
    if need_x_bs16 { ensure_i32(&mut scratch.x_bsums16, x_bsum16_len); }
    ensure_f32(&mut scratch.x_d, x_d_len);
    ensure_f32(&mut scratch.gate_out, gu_len);
    ensure_f32(&mut scratch.up_out, gu_len);
    ensure_i32(&mut scratch.act_vnni, a_vnni_len);
    ensure_i32(&mut scratch.act_bsums, a_bsum_len);
    if need_a_bs16 { ensure_i32(&mut scratch.act_bsums16, a_bsum16_len); }
    ensure_f32(&mut scratch.act_d, a_d_len);
    ensure_f32(&mut scratch.down_out, d_out_len);

    // 1. Pack `x_q8k` into transposed 4-byte VNNI panels
    let x_vnni = &mut scratch.x_vnni[..x_vnni_len];
    let x_bsums = &mut scratch.x_bsums[..x_bsum_len];
    let x_d = &mut scratch.x_d[..x_d_len];
    for g in 0..n_grp {
        let nt = (cnt - g * 8).min(8);
        if nt < 8 {
            for b in 0..nb_dim {
                let gb = g * nb_dim + b;
                x_d[gb * 8 + nt..(gb + 1) * 8].fill(0.0);
                for s in 0..8 {
                    x_bsums[gb * 64 + s * 8 + nt..gb * 64 + (s + 1) * 8].fill(0);
                }
                if need_x_bs16 {
                    for s in 0..16 {
                        scratch.x_bsums16[gb * 128 + s * 8 + nt..gb * 128 + (s + 1) * 8].fill(0);
                    }
                }
                for kg in 0..64 {
                    x_vnni[gb * 512 + kg * 8 + nt..gb * 512 + (kg + 1) * 8].fill(0);
                }
            }
        }
        for tk in 0..nt {
            let tid = tok_ids[g * 8 + tk] as usize;
            let x_row = &x_q8k_all[tid * nb_dim..(tid + 1) * nb_dim];
            for (b, blk) in x_row.iter().enumerate() {
                let gb = g * nb_dim + b;
                x_d[gb * 8 + tk] = blk.d;
                let bsum_dst = &mut x_bsums[gb * 64..(gb + 1) * 64];
                for s in 0..8 {
                    bsum_dst[s * 8 + tk] = (blk.bsums[s * 2] as i32) + (blk.bsums[s * 2 + 1] as i32);
                }
                if need_x_bs16 {
                    let b16_dst = &mut scratch.x_bsums16[gb * 128..(gb + 1) * 128];
                    for s in 0..16 {
                        b16_dst[s * 8 + tk] = blk.bsums[s] as i32;
                    }
                }
                let v_dst = &mut x_vnni[gb * 512..(gb + 1) * 512];
                let q32 = blk.qs.as_ptr() as *const i32;
                for kg in 0..64 {
                    // SAFETY: `kg < 64` within 256-byte `blk.qs`.
                    v_dst[kg * 8 + tk] = unsafe { q32.add(kg).read_unaligned() };
                }
            }
        }
    }

    // 2. Gate & Up projections via zero-spill 4x8 AVX-VNNI (`vpdpbusd` + F16C)!
    let gate_out = &mut scratch.gate_out[..gu_len];
    let up_out = &mut scratch.up_out[..gu_len];
    // SAFETY: AVX2+FMA+F16C+AVXVNNI enabled; shapes verified.
    unsafe {
        match gate_dt {
            DType::Q4K => q4_k_gemm_4x8_vnni(w_gate_exp, exp_ff, nb_dim, x_vnni, x_bsums, x_d, n_grp, gate_out),
            DType::Q5K => q5_k_gemm_4x8_vnni(w_gate_exp, exp_ff, nb_dim, x_vnni, x_bsums, x_d, n_grp, gate_out),
            DType::Q6K => q6_k_gemm_4x8_vnni(w_gate_exp, exp_ff, nb_dim, x_vnni, &scratch.x_bsums16[..x_bsum16_len], x_d, n_grp, gate_out),
            _ => unreachable!(),
        }
        match up_dt {
            DType::Q4K => q4_k_gemm_4x8_vnni(w_up_exp, exp_ff, nb_dim, x_vnni, x_bsums, x_d, n_grp, up_out),
            DType::Q5K => q5_k_gemm_4x8_vnni(w_up_exp, exp_ff, nb_dim, x_vnni, x_bsums, x_d, n_grp, up_out),
            DType::Q6K => q6_k_gemm_4x8_vnni(w_up_exp, exp_ff, nb_dim, x_vnni, &scratch.x_bsums16[..x_bsum16_len], x_d, n_grp, up_out),
            _ => unreachable!(),
        }
    }

    // 3. 100% AVX2-vectorized SiLU(gate)*up -> Q8_K quantize DIRECTLY into `act_vnni` (+ `act_bsums` / `act_bsums16`)!
    let act_vnni = &mut scratch.act_vnni[..a_vnni_len];
    let act_bsums = &mut scratch.act_bsums[..a_bsum_len];
    let act_d = &mut scratch.act_d[..a_d_len];
    let mut act_blk = Aligned32([0.0f32; 256 * 8]);
    let abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFF_FFFFu32 as i32));
    let c_127 = _mm256_set1_ps(127.0);
    let c_n127 = _mm256_set1_ps(-127.0);
    let c_inv127 = _mm256_set1_ps(1.0 / 127.0);
    let mask_byte = _mm256_set1_epi32(0xFF);

    for g in 0..n_grp {
        let g8 = g * 8;
        for b in 0..nb_ff {
            let r_off = b * 256;
            let gb = g * nb_ff + b;
            // SAFETY: All scratch slices sized for `n_grp * nb_ff`; AVX2 enabled.
            unsafe {
                let mut amax_v = _mm256_setzero_ps();
                for i in 0..256 {
                    let idx = (r_off + i) * cols + g8;
                    let gv = _mm256_loadu_ps(gate_out.as_ptr().add(idx));
                    let uv = _mm256_loadu_ps(up_out.as_ptr().add(idx));
                    let v = fast_silu_mul_avx2(gv, uv);
                    _mm256_store_ps(act_blk.0.as_mut_ptr().add(i * 8), v);
                    amax_v = _mm256_max_ps(amax_v, _mm256_and_ps(v, abs_mask));
                }
                let d_v = _mm256_mul_ps(amax_v, c_inv127);
                _mm256_storeu_ps(act_d.as_mut_ptr().add(gb * 8), d_v);
                let nz_mask = _mm256_cmp_ps::<_CMP_GT_OQ>(d_v, _mm256_setzero_ps());
                let inv_d_v = _mm256_and_ps(nz_mask, _mm256_div_ps(_mm256_set1_ps(1.0), d_v));

                let bsum_dst = act_bsums.as_mut_ptr().add(gb * 64);
                let v_dst = act_vnni.as_mut_ptr().add(gb * 512);
                for s in 0..8 {
                    let mut bsum_lo = _mm256_setzero_si256();
                    let mut bsum_hi = _mm256_setzero_si256();
                    let kg0 = s * 8;
                    for u in 0..8 {
                        let kg = kg0 + u;
                        let r0 = kg * 4;
                        let q0 = _mm256_cvtps_epi32(_mm256_max_ps(c_n127, _mm256_min_ps(c_127, _mm256_mul_ps(_mm256_load_ps(act_blk.0.as_ptr().add((r0) * 8)), inv_d_v))));
                        let q1 = _mm256_cvtps_epi32(_mm256_max_ps(c_n127, _mm256_min_ps(c_127, _mm256_mul_ps(_mm256_load_ps(act_blk.0.as_ptr().add((r0 + 1) * 8)), inv_d_v))));
                        let q2 = _mm256_cvtps_epi32(_mm256_max_ps(c_n127, _mm256_min_ps(c_127, _mm256_mul_ps(_mm256_load_ps(act_blk.0.as_ptr().add((r0 + 2) * 8)), inv_d_v))));
                        let q3 = _mm256_cvtps_epi32(_mm256_max_ps(c_n127, _mm256_min_ps(c_127, _mm256_mul_ps(_mm256_load_ps(act_blk.0.as_ptr().add((r0 + 3) * 8)), inv_d_v))));
                        let qsum = _mm256_add_epi32(_mm256_add_epi32(q0, q1), _mm256_add_epi32(q2, q3));
                        if u < 4 {
                            bsum_lo = _mm256_add_epi32(bsum_lo, qsum);
                        } else {
                            bsum_hi = _mm256_add_epi32(bsum_hi, qsum);
                        }
                        let packed = _mm256_or_si256(
                            _mm256_or_si256(_mm256_and_si256(q0, mask_byte), _mm256_slli_epi32(_mm256_and_si256(q1, mask_byte), 8)),
                            _mm256_or_si256(_mm256_slli_epi32(_mm256_and_si256(q2, mask_byte), 16), _mm256_slli_epi32(_mm256_and_si256(q3, mask_byte), 24)),
                        );
                        _mm256_storeu_si256(v_dst.add(kg * 8) as *mut __m256i, packed);
                    }
                    _mm256_storeu_si256(bsum_dst.add(s * 8) as *mut __m256i, _mm256_add_epi32(bsum_lo, bsum_hi));
                    if need_a_bs16 {
                        let b16_dst = scratch.act_bsums16.as_mut_ptr().add(gb * 128);
                        _mm256_storeu_si256(b16_dst.add((s * 2) * 8) as *mut __m256i, bsum_lo);
                        _mm256_storeu_si256(b16_dst.add((s * 2 + 1) * 8) as *mut __m256i, bsum_hi);
                    }
                }
            }
        }
    }

    // 4. Down projection via zero-spill 4x8 AVX-VNNI -> `down_out` [dim, cols] -> scale into `out_buf[cnt, dim]`!
    let down_out = &mut scratch.down_out[..d_out_len];
    // SAFETY: AVX2+FMA+F16C+AVXVNNI enabled; shapes verified.
    unsafe {
        match down_dt {
            DType::Q4K => q4_k_gemm_4x8_vnni(w_down_exp, dim, nb_ff, act_vnni, act_bsums, act_d, n_grp, down_out),
            DType::Q5K => q5_k_gemm_4x8_vnni(w_down_exp, dim, nb_ff, act_vnni, act_bsums, act_d, n_grp, down_out),
            DType::Q6K => q6_k_gemm_4x8_vnni(w_down_exp, dim, nb_ff, act_vnni, &scratch.act_bsums16[..a_bsum16_len], act_d, n_grp, down_out),
            _ => unreachable!(),
        }
    }
    for tk in 0..cnt {
        let ws = tok_ws[tk];
        let dst = &mut out_buf[tk * dim..(tk + 1) * dim];
        for r in 0..dim {
            dst[r] = ws * down_out[r * cols + tk];
        }
    }
}

/// Dispatch 4-token register-reused AVX2 dot product for `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_XS`.
#[inline]
fn vec_dot_k_q8_k_4tok(
    dtype: DType,
    raw: &[u8],
    y0: &[BlockQ8K],
    y1: &[BlockQ8K],
    y2: &[BlockQ8K],
    y3: &[BlockQ8K],
) -> [f32; 4] {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
            match dtype {
                DType::Q4K => {
                    // SAFETY: Runtime check confirmed AVX2+FMA; `raw` and `y*` have matching super-block counts.
                    return unsafe { vec_dot_q4_k_q8_k_4tok_avx2(raw, y0, y1, y2, y3) };
                }
                DType::Q5K => {
                    // SAFETY: Runtime check confirmed AVX2+FMA; `raw` and `y*` have matching super-block counts.
                    return unsafe { vec_dot_q5_k_q8_k_4tok_avx2(raw, y0, y1, y2, y3) };
                }
                DType::Q6K => {
                    // SAFETY: Runtime check confirmed AVX2+FMA; `raw` and `y*` have matching super-block counts.
                    return unsafe { vec_dot_q6_k_q8_k_4tok_avx2(raw, y0, y1, y2, y3) };
                }
                _ => {}
            }
        }
    }
    [
        vec_dot_k_q8_k(dtype, raw, y0),
        vec_dot_k_q8_k(dtype, raw, y1),
        vec_dot_k_q8_k(dtype, raw, y2),
        vec_dot_k_q8_k(dtype, raw, y3),
    ]
}

/// Zero-spill 2-row paired AVX2+F16C `Q5_K x Q8_K` dot product:
/// Uses 1-uop `vpmaddubsw + vpmaddwd`, 2-instruction `slli+and` high-bit unpack (zero `cmpeq`,
/// freeing 3 YMM regs!), and single-instruction hardware F16C scale decode.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn vec_dot_q5_k_q8_k_pair_f16c(raw_a: &[u8], raw_b: &[u8], y: &[BlockQ8K]) -> (f32, f32) {
    use std::arch::x86_64::*;

    let mask_lo = _mm256_set1_epi8(0x0F);
    let bit16 = _mm256_set1_epi8(0x10);
    let mut acc_a = _mm256_setzero_ps();
    let mut acc_b = _mm256_setzero_ps();
    let mut min_a = 0.0f32;
    let mut min_b = 0.0f32;

    for ((ba, bb), yb) in raw_a.chunks_exact(176).zip(raw_b.chunks_exact(176)).zip(y.iter()) {
        let ha = read_u32_le(&ba[0..4]) as i32;
        let hb = read_u32_le(&bb[0..4]) as i32;
        let d4 = _mm_mul_ps(_mm_cvtph_ps(_mm_set_epi32(0, 0, hb, ha)), _mm_set1_ps(yb.d));
        let da = _mm_cvtss_f32(d4);
        let dma = _mm_cvtss_f32(_mm_shuffle_ps(d4, d4, 0x55));
        let d4_hi = _mm_movehl_ps(d4, d4);
        let db = _mm_cvtss_f32(d4_hi);
        let dmb = _mm_cvtss_f32(_mm_shuffle_ps(d4_hi, d4_hi, 0x55));
        let sca = &ba[4..16];
        let scb = &bb[4..16];
        let qha_p = ba.as_ptr().wrapping_add(16);
        let qhb_p = bb.as_ptr().wrapping_add(16);
        let qsa_p = ba.as_ptr().wrapping_add(48);
        let qsb_p = bb.as_ptr().wrapping_add(48);
        let yq_p = yb.qs.as_ptr();

        // SAFETY: `qha_p` and `qhb_p` cover 32-byte `qh` slices inside 176-byte Q5_K blocks.
        let (mut qha, mut qhb) = unsafe {
            (
                _mm256_loadu_si256(qha_p as *const __m256i),
                _mm256_loadu_si256(qhb_p as *const __m256i),
            )
        };
        let mut ma_i = 0i32;
        let mut mb_i = 0i32;
        let mut sa_i = _mm256_setzero_si256();
        let mut sb_i = _mm256_setzero_si256();

        for g in 0..4 {
            let (sa1, ma1) = get_scale_min_k4(g * 2, sca);
            let (sa2, ma2) = get_scale_min_k4(g * 2 + 1, sca);
            let (sb1, mb1) = get_scale_min_k4(g * 2, scb);
            let (sb2, mb2) = get_scale_min_k4(g * 2 + 1, scb);
            let bs1 = (yb.bsums[g * 4] as i32) + (yb.bsums[g * 4 + 1] as i32);
            let bs2 = (yb.bsums[g * 4 + 2] as i32) + (yb.bsums[g * 4 + 3] as i32);
            ma_i += (ma1 as i32) * bs1 + (ma2 as i32) * bs2;
            mb_i += (mb1 as i32) * bs1 + (mb2 as i32) * bs2;

            // SAFETY: `g * 32 + 32 <= 128`, `g * 64 + 64 <= 256`.
            unsafe {
                let y_lo = _mm256_loadu_si256(yq_p.add(g * 64) as *const __m256i);
                let y_hi = _mm256_loadu_si256(yq_p.add(g * 64 + 32) as *const __m256i);

                let qa = _mm256_loadu_si256(qsa_p.add(g * 32) as *const __m256i);
                let ha1 = _mm256_and_si256(_mm256_slli_epi16(qha, 4), bit16);
                let ha2 = _mm256_and_si256(_mm256_slli_epi16(qha, 3), bit16);
                let qa_lo = _mm256_or_si256(_mm256_and_si256(qa, mask_lo), ha1);
                let qa_hi = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(qa, 4), mask_lo), ha2);
                let da_l = _mm256_madd_epi16(_mm256_maddubs_epi16(qa_lo, y_lo), _mm256_set1_epi16(sa1 as i16));
                let da_h = _mm256_madd_epi16(_mm256_maddubs_epi16(qa_hi, y_hi), _mm256_set1_epi16(sa2 as i16));
                sa_i = _mm256_add_epi32(sa_i, _mm256_add_epi32(da_l, da_h));

                let qb = _mm256_loadu_si256(qsb_p.add(g * 32) as *const __m256i);
                let hb1 = _mm256_and_si256(_mm256_slli_epi16(qhb, 4), bit16);
                let hb2 = _mm256_and_si256(_mm256_slli_epi16(qhb, 3), bit16);
                let qb_lo = _mm256_or_si256(_mm256_and_si256(qb, mask_lo), hb1);
                let qb_hi = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(qb, 4), mask_lo), hb2);
                let db_l = _mm256_madd_epi16(_mm256_maddubs_epi16(qb_lo, y_lo), _mm256_set1_epi16(sb1 as i16));
                let db_h = _mm256_madd_epi16(_mm256_maddubs_epi16(qb_hi, y_hi), _mm256_set1_epi16(sb2 as i16));
                sb_i = _mm256_add_epi32(sb_i, _mm256_add_epi32(db_l, db_h));
            }
            if g < 3 {
                qha = _mm256_srli_epi16(qha, 2);
                qhb = _mm256_srli_epi16(qhb, 2);
            }
        }
        acc_a = _mm256_fmadd_ps(_mm256_set1_ps(da), _mm256_cvtepi32_ps(sa_i), acc_a);
        acc_b = _mm256_fmadd_ps(_mm256_set1_ps(db), _mm256_cvtepi32_ps(sb_i), acc_b);
        min_a -= dma * (ma_i as f32);
        min_b -= dmb * (mb_i as f32);
    }

    let hsum = |v: __m256| -> f32 {
        let hi = _mm256_extractf128_ps(v, 1);
        let lo = _mm256_castps256_ps128(v);
        let s4 = _mm_add_ps(lo, hi);
        let s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
        _mm_cvtss_f32(_mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 1)))
    };
    (hsum(acc_a) + min_a, hsum(acc_b) + min_b)
}

/// Zero-spill 2-row paired AVX2+F16C `Q6_K x Q8_K` dot product:
/// Splits `(ql0 -> q1/q3)` and `(ql1 -> q2/q4)` so peak live YMM <= 13 (ZERO stack spills!),
/// uses 1-uop `vpmaddubsw + vpmaddwd`, and folds AVX2 `32 * dot(sc, bsums)` directly into `sa_i`/`sb_i`!
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn vec_dot_q6_k_q8_k_pair_f16c(raw_a: &[u8], raw_b: &[u8], y: &[BlockQ8K]) -> (f32, f32) {
    use std::arch::x86_64::*;

    let mask_lo = _mm256_set1_epi8(0x0F);
    let mask_h0 = _mm256_set1_epi8(0x03);
    let mask_h1 = _mm256_set1_epi8(0x0C);
    let mask_h2 = _mm256_set1_epi8(0x30);
    let mask_h3 = _mm256_set1_epi8(-64i8);
    let mut acc_a = _mm256_setzero_ps();
    let mut acc_b = _mm256_setzero_ps();

    let pair_sc = |s_lo: i8, s_hi: i8| _mm256_set_m128i(_mm_set1_epi16(s_hi as i16), _mm_set1_epi16(s_lo as i16));

    for ((ba, bb), yb) in raw_a.chunks_exact(210).zip(raw_b.chunks_exact(210)).zip(y.iter()) {
        let hab = (read_u16_le(&ba[208..210]) as i32) | ((read_u16_le(&bb[208..210]) as i32) << 16);
        let d2 = _mm_mul_ps(_mm_cvtph_ps(_mm_cvtsi32_si128(hab)), _mm_set1_ps(yb.d));
        let da = _mm_cvtss_f32(d2);
        let db = _mm_cvtss_f32(_mm_shuffle_ps(d2, d2, 1));

        let qla_p = ba.as_ptr();
        let qha_p = ba.as_ptr().wrapping_add(128);
        let sca = &ba[192..208];
        let qlb_p = bb.as_ptr();
        let qhb_p = bb.as_ptr().wrapping_add(128);
        let scb = &bb[192..208];
        let yq_p = yb.qs.as_ptr();

        // Fold `-32 * sum_s(sc[s] * bsums[s])` directly into `sa_i`/`sb_i` in 4 AVX2 instructions!
        // SAFETY: `sca`/`scb` are 16 bytes; `yb.bsums` is 16 `i16`s (32 bytes).
        let (mut sa_i, mut sb_i) = unsafe {
            let bs16 = _mm256_loadu_si256(yb.bsums.as_ptr() as *const __m256i);
            let sca16 = _mm256_cvtepi8_epi16(_mm_loadu_si128(sca.as_ptr() as *const __m128i));
            let scb16 = _mm256_cvtepi8_epi16(_mm_loadu_si128(scb.as_ptr() as *const __m128i));
            let zero = _mm256_setzero_si256();
            (
                _mm256_sub_epi32(zero, _mm256_slli_epi32(_mm256_madd_epi16(sca16, bs16), 5)),
                _mm256_sub_epi32(zero, _mm256_slli_epi32(_mm256_madd_epi16(scb16, bs16), 5)),
            )
        };

        for half in 0..2 {
            let ql_off = half * 64;
            let qh_off = half * 32;
            let sc_b = half * 8;
            let y_b = half * 128;

            // SAFETY: `ql_off + 64 <= 128`, `qh_off + 32 <= 64`, `y_b + 128 <= 256`.
            unsafe {
                let qha = _mm256_loadu_si256(qha_p.add(qh_off) as *const __m256i);
                let qhb = _mm256_loadu_si256(qhb_p.add(qh_off) as *const __m256i);

                // Phase A: ql0 -> q1 (y1) & q3 (y3)
                let ql0a = _mm256_loadu_si256(qla_p.add(ql_off) as *const __m256i);
                let ql0b = _mm256_loadu_si256(qlb_p.add(ql_off) as *const __m256i);

                let y1 = _mm256_loadu_si256(yq_p.add(y_b) as *const __m256i);
                let qa1 = _mm256_or_si256(_mm256_and_si256(ql0a, mask_lo), _mm256_slli_epi16(_mm256_and_si256(qha, mask_h0), 4));
                let qb1 = _mm256_or_si256(_mm256_and_si256(ql0b, mask_lo), _mm256_slli_epi16(_mm256_and_si256(qhb, mask_h0), 4));
                sa_i = _mm256_add_epi32(sa_i, _mm256_madd_epi16(_mm256_maddubs_epi16(qa1, y1), pair_sc(sca[sc_b] as i8, sca[sc_b + 1] as i8)));
                sb_i = _mm256_add_epi32(sb_i, _mm256_madd_epi16(_mm256_maddubs_epi16(qb1, y1), pair_sc(scb[sc_b] as i8, scb[sc_b + 1] as i8)));

                let y3 = _mm256_loadu_si256(yq_p.add(y_b + 64) as *const __m256i);
                let qa3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql0a, 4), mask_lo), _mm256_and_si256(qha, mask_h2));
                let qb3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql0b, 4), mask_lo), _mm256_and_si256(qhb, mask_h2));
                sa_i = _mm256_add_epi32(sa_i, _mm256_madd_epi16(_mm256_maddubs_epi16(qa3, y3), pair_sc(sca[sc_b + 4] as i8, sca[sc_b + 5] as i8)));
                sb_i = _mm256_add_epi32(sb_i, _mm256_madd_epi16(_mm256_maddubs_epi16(qb3, y3), pair_sc(scb[sc_b + 4] as i8, scb[sc_b + 5] as i8)));

                // Phase B: ql1 -> q2 (y2) & q4 (y4) (reuses ql0a/ql0b registers!)
                let ql1a = _mm256_loadu_si256(qla_p.add(ql_off + 32) as *const __m256i);
                let ql1b = _mm256_loadu_si256(qlb_p.add(ql_off + 32) as *const __m256i);

                let y2 = _mm256_loadu_si256(yq_p.add(y_b + 32) as *const __m256i);
                let qa2 = _mm256_or_si256(_mm256_and_si256(ql1a, mask_lo), _mm256_slli_epi16(_mm256_and_si256(qha, mask_h1), 2));
                let qb2 = _mm256_or_si256(_mm256_and_si256(ql1b, mask_lo), _mm256_slli_epi16(_mm256_and_si256(qhb, mask_h1), 2));
                sa_i = _mm256_add_epi32(sa_i, _mm256_madd_epi16(_mm256_maddubs_epi16(qa2, y2), pair_sc(sca[sc_b + 2] as i8, sca[sc_b + 3] as i8)));
                sb_i = _mm256_add_epi32(sb_i, _mm256_madd_epi16(_mm256_maddubs_epi16(qb2, y2), pair_sc(scb[sc_b + 2] as i8, scb[sc_b + 3] as i8)));

                let y4 = _mm256_loadu_si256(yq_p.add(y_b + 96) as *const __m256i);
                let qa4 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql1a, 4), mask_lo), _mm256_srli_epi16(_mm256_and_si256(qha, mask_h3), 2));
                let qb4 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql1b, 4), mask_lo), _mm256_srli_epi16(_mm256_and_si256(qhb, mask_h3), 2));
                sa_i = _mm256_add_epi32(sa_i, _mm256_madd_epi16(_mm256_maddubs_epi16(qa4, y4), pair_sc(sca[sc_b + 6] as i8, sca[sc_b + 7] as i8)));
                sb_i = _mm256_add_epi32(sb_i, _mm256_madd_epi16(_mm256_maddubs_epi16(qb4, y4), pair_sc(scb[sc_b + 6] as i8, scb[sc_b + 7] as i8)));
            }
        }
        acc_a = _mm256_fmadd_ps(_mm256_set1_ps(da), _mm256_cvtepi32_ps(sa_i), acc_a);
        acc_b = _mm256_fmadd_ps(_mm256_set1_ps(db), _mm256_cvtepi32_ps(sb_i), acc_b);
    }

    let hsum = |v: __m256| -> f32 {
        let hi = _mm256_extractf128_ps(v, 1);
        let lo = _mm256_castps256_ps128(v);
        let s4 = _mm_add_ps(lo, hi);
        let s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
        _mm_cvtss_f32(_mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 1)))
    };
    (hsum(acc_a), hsum(acc_b))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn moe_q5_k_gate_up_silu_block256_f16c(
    w_gate_256: &[u8],
    w_up_256: &[u8],
    row_bytes: usize,
    x_q8k: &[BlockQ8K],
    out_q8k: &mut BlockQ8K,
) {
    use std::arch::x86_64::*;
    let mut g_buf = [0.0f32; 256];
    let mut u_buf = [0.0f32; 256];
    for i in 0..256 {
        let off = i * row_bytes;
        if i + 2 < 256 {
            let p_off = (i + 2) * row_bytes;
            // SAFETY: `p_off < 256 * row_bytes`; prefetch is non-faulting.
            unsafe {
                _mm_prefetch(w_gate_256.as_ptr().add(p_off) as *const i8, _MM_HINT_T0);
                _mm_prefetch(w_up_256.as_ptr().add(p_off) as *const i8, _MM_HINT_T0);
            }
        }
        // SAFETY: AVX2+FMA+F16C enabled; slice bounds verified by `256 * row_bytes`.
        let (g, u) = unsafe {
            vec_dot_q5_k_q8_k_pair_f16c(
                &w_gate_256[off..off + row_bytes],
                &w_up_256[off..off + row_bytes],
                x_q8k,
            )
        };
        g_buf[i] = g;
        u_buf[i] = u;
    }
    let mut act = [0.0f32; 256];
    // SAFETY: `g_buf`, `u_buf`, `act` hold 256 floats; AVX2+FMA enabled.
    unsafe {
        for i in (0..256).step_by(8) {
            let gv = _mm256_loadu_ps(g_buf.as_ptr().add(i));
            let uv = _mm256_loadu_ps(u_buf.as_ptr().add(i));
            _mm256_storeu_ps(act.as_mut_ptr().add(i), fast_silu_mul_avx2(gv, uv));
        }
        quantize_block_q8_k_avx2(&act, out_q8k);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
#[allow(clippy::too_many_arguments)]
unsafe fn moe_q5_k_down_accum_rows_f16c(
    w_down: &[u8],
    down_exp_bytes: usize,
    down_row_bytes: usize,
    act_q8k: &[BlockQ8K],
    nb_ff: usize,
    top_idx: &[i32],
    top_w: &[f32],
    r_beg: usize,
    out_sl: &mut [f32],
) {
    use std::arch::x86_64::{_MM_HINT_T0, _mm_prefetch};
    let n = out_sl.len();
    out_sl.fill(0.0);
    for (slot, (&eid, &ws)) in top_idx.iter().zip(top_w.iter()).enumerate() {
        if eid < 0 {
            continue;
        }
        let exp_off = (eid as usize) * down_exp_bytes;
        let ax = &act_q8k[slot * nb_ff..(slot + 1) * nb_ff];
        let mut i = 0usize;
        while i + 2 <= n {
            let o0 = exp_off + (r_beg + i) * down_row_bytes;
            let o1 = o0 + down_row_bytes;
            if i + 4 <= n {
                let p_off = o0 + 2 * down_row_bytes;
                // SAFETY: `p_off + down_row_bytes < w_down.len()`; prefetch is non-faulting.
                unsafe {
                    _mm_prefetch(w_down.as_ptr().add(p_off) as *const i8, _MM_HINT_T0);
                    _mm_prefetch(w_down.as_ptr().add(p_off + down_row_bytes) as *const i8, _MM_HINT_T0);
                }
            }
            // SAFETY: AVX2+FMA+F16C enabled; bounds guaranteed by caller.
            let (d0, d1) = unsafe {
                vec_dot_q5_k_q8_k_pair_f16c(
                    &w_down[o0..o0 + down_row_bytes],
                    &w_down[o1..o1 + down_row_bytes],
                    ax,
                )
            };
            out_sl[i] += ws * d0;
            out_sl[i + 1] += ws * d1;
            i += 2;
        }
        if i < n {
            let off = exp_off + (r_beg + i) * down_row_bytes;
            // SAFETY: AVX2+FMA enabled; bounds guaranteed by caller.
            let d0 = unsafe { vec_dot_q5_k_q8_k_avx2(&w_down[off..off + down_row_bytes], ax) };
            out_sl[i] += ws * d0;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
#[allow(clippy::too_many_arguments)]
unsafe fn moe_q6_k_down_accum_rows_f16c(
    w_down: &[u8],
    down_exp_bytes: usize,
    down_row_bytes: usize,
    act_q8k: &[BlockQ8K],
    nb_ff: usize,
    top_idx: &[i32],
    top_w: &[f32],
    r_beg: usize,
    out_sl: &mut [f32],
) {
    use std::arch::x86_64::{_MM_HINT_T0, _mm_prefetch};
    let n = out_sl.len();
    out_sl.fill(0.0);
    for (slot, (&eid, &ws)) in top_idx.iter().zip(top_w.iter()).enumerate() {
        if eid < 0 {
            continue;
        }
        let exp_off = (eid as usize) * down_exp_bytes;
        let ax = &act_q8k[slot * nb_ff..(slot + 1) * nb_ff];
        let mut i = 0usize;
        while i + 2 <= n {
            let o0 = exp_off + (r_beg + i) * down_row_bytes;
            let o1 = o0 + down_row_bytes;
            if i + 4 <= n {
                let p_off = o0 + 2 * down_row_bytes;
                // SAFETY: `p_off + down_row_bytes < w_down.len()`; prefetch is non-faulting.
                unsafe {
                    _mm_prefetch(w_down.as_ptr().add(p_off) as *const i8, _MM_HINT_T0);
                    _mm_prefetch(w_down.as_ptr().add(p_off + down_row_bytes) as *const i8, _MM_HINT_T0);
                }
            }
            // SAFETY: AVX2+FMA+F16C enabled; bounds guaranteed by caller.
            let (d0, d1) = unsafe {
                vec_dot_q6_k_q8_k_pair_f16c(
                    &w_down[o0..o0 + down_row_bytes],
                    &w_down[o1..o1 + down_row_bytes],
                    ax,
                )
            };
            out_sl[i] += ws * d0;
            out_sl[i + 1] += ws * d1;
            i += 2;
        }
        if i < n {
            let off = exp_off + (r_beg + i) * down_row_bytes;
            // SAFETY: AVX2+FMA enabled; bounds guaranteed by caller.
            let d0 = unsafe { vec_dot_q6_k_q8_k_avx2(&w_down[off..off + down_row_bytes], ax) };
            out_sl[i] += ws * d0;
        }
    }
}

/// Mixed-quant AVX2+F16C CPU MoE decode Phase 1: computes 256 rows of `silu(gate)*up` -> `BlockQ8K`.
#[allow(clippy::too_many_arguments)]
pub fn moe_mixed_gate_up_silu_block256_cpu(
    gate_dt: DType,
    up_dt: DType,
    w_gate_256: &[u8],
    w_up_256: &[u8],
    gate_row_bytes: usize,
    up_row_bytes: usize,
    x_q8k: &[BlockQ8K],
    out_q8k: &mut BlockQ8K,
) {
    if gate_dt == DType::Q4K && up_dt == DType::Q4K {
        moe_q4_k_gate_up_silu_block256_cpu(w_gate_256, w_up_256, gate_row_bytes, x_q8k, out_q8k);
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if gate_dt == DType::Q5K
        && up_dt == DType::Q5K
        && std::arch::is_x86_feature_detected!("avx2")
        && std::arch::is_x86_feature_detected!("fma")
        && std::arch::is_x86_feature_detected!("f16c")
    {
        // SAFETY: Runtime check confirmed AVX2+FMA+F16C; caller guarantees `256 * gate_row_bytes`.
        unsafe {
            moe_q5_k_gate_up_silu_block256_f16c(w_gate_256, w_up_256, gate_row_bytes, x_q8k, out_q8k);
        }
        return;
    }
    let mut act = [0.0f32; 256];
    #[cfg(target_arch = "x86_64")]
    if gate_dt == DType::Q5K
        && up_dt == DType::Q5K
        && std::arch::is_x86_feature_detected!("avx2")
        && std::arch::is_x86_feature_detected!("fma")
    {
        for (r, slot) in act.iter_mut().enumerate() {
            let off = r * gate_row_bytes;
            // SAFETY: Runtime check confirmed AVX2+FMA; slices are bounded by `256 * gate_row_bytes`.
            let (g, u) = unsafe {
                vec_dot_q5_k_q8_k_pair_avx2(
                    &w_gate_256[off..off + gate_row_bytes],
                    &w_up_256[off..off + gate_row_bytes],
                    x_q8k,
                )
            };
            *slot = (g / (1.0 + (-g).exp())) * u;
        }
        quantize_row_q8_k(&act, std::slice::from_mut(out_q8k));
        return;
    }
    for (r, slot) in act.iter_mut().enumerate() {
        let g = vec_dot_k_q8_k(gate_dt, &w_gate_256[r * gate_row_bytes..(r + 1) * gate_row_bytes], x_q8k);
        let u = vec_dot_k_q8_k(up_dt, &w_up_256[r * up_row_bytes..(r + 1) * up_row_bytes], x_q8k);
        *slot = (g / (1.0 + (-g).exp())) * u;
    }
    quantize_row_q8_k(&act, std::slice::from_mut(out_q8k));
}

/// Mixed-quant AVX2+F16C CPU MoE decode Phase 2: weighted accumulation across `k` experts into `out_sl`.
#[allow(clippy::too_many_arguments)]
pub fn moe_mixed_down_accum_rows_cpu(
    down_dt: DType,
    w_down: &[u8],
    down_exp_bytes: usize,
    down_row_bytes: usize,
    act_q8k: &[BlockQ8K],
    nb_ff: usize,
    top_idx: &[i32],
    top_w: &[f32],
    r_beg: usize,
    out_sl: &mut [f32],
) {
    if down_dt == DType::Q4K {
        moe_q4_k_down_accum_rows_cpu(
            w_down,
            down_exp_bytes,
            down_row_bytes,
            act_q8k,
            nb_ff,
            top_idx,
            top_w,
            r_beg,
            out_sl,
        );
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2")
        && std::arch::is_x86_feature_detected!("fma")
        && std::arch::is_x86_feature_detected!("f16c")
    {
        if down_dt == DType::Q5K {
            // SAFETY: Runtime check confirmed AVX2+FMA+F16C; caller guarantees bounds.
            unsafe {
                moe_q5_k_down_accum_rows_f16c(
                    w_down,
                    down_exp_bytes,
                    down_row_bytes,
                    act_q8k,
                    nb_ff,
                    top_idx,
                    top_w,
                    r_beg,
                    out_sl,
                );
            }
            return;
        }
        if down_dt == DType::Q6K {
            // SAFETY: Runtime check confirmed AVX2+FMA+F16C; caller guarantees bounds.
            unsafe {
                moe_q6_k_down_accum_rows_f16c(
                    w_down,
                    down_exp_bytes,
                    down_row_bytes,
                    act_q8k,
                    nb_ff,
                    top_idx,
                    top_w,
                    r_beg,
                    out_sl,
                );
            }
            return;
        }
    }
    out_sl.fill(0.0);
    #[cfg(target_arch = "x86_64")]
    if down_dt == DType::Q5K
        && std::arch::is_x86_feature_detected!("avx2")
        && std::arch::is_x86_feature_detected!("fma")
    {
        let n = out_sl.len();
        for (slot, (&eid, &ws)) in top_idx.iter().zip(top_w.iter()).enumerate() {
            if eid < 0 {
                continue;
            }
            let exp_off = (eid as usize) * down_exp_bytes;
            let ax = &act_q8k[slot * nb_ff..(slot + 1) * nb_ff];
            let mut i = 0usize;
            while i + 1 < n {
                let o0 = exp_off + (r_beg + i) * down_row_bytes;
                let o1 = o0 + down_row_bytes;
                // SAFETY: Runtime check confirmed AVX2+FMA; `o1 + down_row_bytes <= w_down.len()`.
                let (d0, d1) = unsafe {
                    vec_dot_q5_k_q8_k_pair_avx2(
                        &w_down[o0..o0 + down_row_bytes],
                        &w_down[o1..o1 + down_row_bytes],
                        ax,
                    )
                };
                out_sl[i] += ws * d0;
                out_sl[i + 1] += ws * d1;
                i += 2;
            }
            if i < n {
                let off = exp_off + (r_beg + i) * down_row_bytes;
                out_sl[i] += ws * vec_dot_q5_k_q8_k(&w_down[off..off + down_row_bytes], ax);
            }
        }
        return;
    }
    for (slot, (&eid, &ws)) in top_idx.iter().zip(top_w.iter()).enumerate() {
        if eid < 0 {
            continue;
        }
        let exp_off = (eid as usize) * down_exp_bytes;
        let ax = &act_q8k[slot * nb_ff..(slot + 1) * nb_ff];
        for (i, dst) in out_sl.iter_mut().enumerate() {
            let off = exp_off + (r_beg + i) * down_row_bytes;
            *dst += ws * vec_dot_k_q8_k(down_dt, &w_down[off..off + down_row_bytes], ax);
        }
    }
}

/// Mixed-quant 4-token register-reused AVX2 CPU MoE prefill for one expert (`IQ4_XS`/`Q4_K`/`Q5_K`/`Q6_K`),
/// cutting DDR5 weight bandwidth by 4x!
#[allow(clippy::too_many_arguments)]
pub fn moe_mixed_expert_batch_out_cpu(
    gate_dt: DType,
    up_dt: DType,
    down_dt: DType,
    w_gate_exp: &[u8],
    w_up_exp: &[u8],
    w_down_exp: &[u8],
    x_q8k_all: &[BlockQ8K],
    nb_dim: usize,
    tok_ids: &[u32],
    tok_ws: &[f32],
    exp_ff: usize,
    dim: usize,
    scratch: &mut MoeVnniScratch,
) {
    if gate_dt == DType::Q4K && up_dt == DType::Q4K && down_dt == DType::Q4K {
        moe_q4_k_expert_batch_out_cpu(
            w_gate_exp,
            w_up_exp,
            w_down_exp,
            x_q8k_all,
            nb_dim,
            tok_ids,
            tok_ws,
            exp_ff,
            dim,
            scratch,
        );
        return;
    }
    let n_tok = tok_ids.len();
    if n_tok == 0 {
        return;
    }
    let need = n_tok * dim;
    if scratch.exp_out.len() < need {
        scratch.exp_out.resize(need, 0.0);
    }
    #[cfg(target_arch = "x86_64")]
    {
        let is_vnni_dt = |d: DType| matches!(d, DType::Q4K | DType::Q5K | DType::Q6K);
        if is_vnni_dt(gate_dt)
            && is_vnni_dt(up_dt)
            && is_vnni_dt(down_dt)
            && exp_ff.is_multiple_of(4)
            && dim.is_multiple_of(4)
            && std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
            && std::arch::is_x86_feature_detected!("f16c")
            && std::arch::is_x86_feature_detected!("avxvnni")
        {
            let mut exp_out = std::mem::take(&mut scratch.exp_out);
            // SAFETY: Runtime check confirmed AVX2+FMA+F16C+AVXVNNI; caller guarantees bounds.
            unsafe {
                moe_mixed_expert_batch_vnni(
                    gate_dt,
                    up_dt,
                    down_dt,
                    w_gate_exp,
                    w_up_exp,
                    w_down_exp,
                    x_q8k_all,
                    nb_dim,
                    tok_ids,
                    tok_ws,
                    exp_ff,
                    dim,
                    scratch,
                    &mut exp_out[..need],
                );
            }
            scratch.exp_out = exp_out;
            return;
        }
    }
    let nb_ff = exp_ff / 256;
    let gate_rb = nb_dim * gate_dt.block_bytes();
    let up_rb = nb_dim * up_dt.block_bytes();
    let down_rb = nb_ff * down_dt.block_bytes();

    // Process 4 tokens at a time, loading each weight row ONCE from DDR5 across all 4 tokens!
    let mut act_f32 = vec![0.0f32; 4 * exp_ff];
    let mut act_q8k = vec![BlockQ8K::default(); 4 * nb_ff];

    let mut tk = 0usize;
    while tk + 4 <= n_tok {
        let y0 = &x_q8k_all[(tok_ids[tk] as usize) * nb_dim..(tok_ids[tk] as usize + 1) * nb_dim];
        let y1 = &x_q8k_all[(tok_ids[tk + 1] as usize) * nb_dim..(tok_ids[tk + 1] as usize + 1) * nb_dim];
        let y2 = &x_q8k_all[(tok_ids[tk + 2] as usize) * nb_dim..(tok_ids[tk + 2] as usize + 1) * nb_dim];
        let y3 = &x_q8k_all[(tok_ids[tk + 3] as usize) * nb_dim..(tok_ids[tk + 3] as usize + 1) * nb_dim];
        for r in 0..exp_ff {
            let g4 = vec_dot_k_q8_k_4tok(gate_dt, &w_gate_exp[r * gate_rb..(r + 1) * gate_rb], y0, y1, y2, y3);
            let u4 = vec_dot_k_q8_k_4tok(up_dt, &w_up_exp[r * up_rb..(r + 1) * up_rb], y0, y1, y2, y3);
            for j in 0..4 {
                act_f32[j * exp_ff + r] = (g4[j] / (1.0 + (-g4[j]).exp())) * u4[j];
            }
        }
        for j in 0..4 {
            quantize_row_q8_k(
                &act_f32[j * exp_ff..(j + 1) * exp_ff],
                &mut act_q8k[j * nb_ff..(j + 1) * nb_ff],
            );
        }
        let a0 = &act_q8k[0..nb_ff];
        let a1 = &act_q8k[nb_ff..2 * nb_ff];
        let a2 = &act_q8k[2 * nb_ff..3 * nb_ff];
        let a3 = &act_q8k[3 * nb_ff..4 * nb_ff];
        let (w0, w1, w2, w3) = (tok_ws[tk], tok_ws[tk + 1], tok_ws[tk + 2], tok_ws[tk + 3]);
        for r in 0..dim {
            let d4 = vec_dot_k_q8_k_4tok(down_dt, &w_down_exp[r * down_rb..(r + 1) * down_rb], a0, a1, a2, a3);
            scratch.exp_out[tk * dim + r] = w0 * d4[0];
            scratch.exp_out[(tk + 1) * dim + r] = w1 * d4[1];
            scratch.exp_out[(tk + 2) * dim + r] = w2 * d4[2];
            scratch.exp_out[(tk + 3) * dim + r] = w3 * d4[3];
        }
        tk += 4;
    }

    while tk < n_tok {
        let t = tok_ids[tk] as usize;
        let ws = tok_ws[tk];
        let xq = &x_q8k_all[t * nb_dim..(t + 1) * nb_dim];
        for r in 0..exp_ff {
            let g = vec_dot_k_q8_k(gate_dt, &w_gate_exp[r * gate_rb..(r + 1) * gate_rb], xq);
            let u = vec_dot_k_q8_k(up_dt, &w_up_exp[r * up_rb..(r + 1) * up_rb], xq);
            act_f32[r] = (g / (1.0 + (-g).exp())) * u;
        }
        quantize_row_q8_k(&act_f32[..exp_ff], &mut act_q8k[..nb_ff]);
        let dst = &mut scratch.exp_out[tk * dim..(tk + 1) * dim];
        for (r, slot) in dst.iter_mut().enumerate() {
            let off = r * down_rb;
            *slot = ws * vec_dot_k_q8_k(down_dt, &w_down_exp[off..off + down_rb], &act_q8k[..nb_ff]);
        }
        tk += 1;
    }
}

#[cfg(test)]
mod q8k_tests {
    use super::*;
    use crate::f32_to_f16;

    #[test]
    fn q4_k_q8_k_dot_matches_scalar() {
        let mut raw = vec![0u8; 8 * 144];
        for (b, blk) in raw.chunks_exact_mut(144).enumerate() {
            blk[0..2].copy_from_slice(&f32_to_f16(0.2 + (b as f32) * 0.03).to_le_bytes());
            blk[2..4].copy_from_slice(&f32_to_f16(0.11).to_le_bytes());
            for (i, byte) in blk[4..].iter_mut().enumerate() {
                *byte = ((b * 53 + i * 29 + 7) & 0xFF) as u8;
            }
        }
        let x: Vec<f32> = (0..2048).map(|i| ((i as f32) * 0.07).sin() * 1.5).collect();
        let mut y = vec![BlockQ8K::default(); 8];
        quantize_row_q8_k(&x, &mut y);
        let fast = vec_dot_q4_k_q8_k(&raw, &y);
        let ref_v = vec_dot_scalar(DType::Q4K, &raw, &x).unwrap();
        let rel = (fast - ref_v).abs() / (ref_v.abs() + 10.0);
        assert!(rel < 0.02, "q4_k_q8_k mismatch: fast={fast} ref={ref_v} rel={rel}");
    }

    #[test]
    fn moe_q4_k_expert_batch_matches_scalar() {
        let dim = 512usize;
        let exp_ff = 256usize;
        let nb_dim = dim / 256;
        let nb_ff = exp_ff / 256;
        let gate_rb = nb_dim * 144;
        let down_rb = nb_ff * 144;

        let make_q4k = |rows: usize, rb: usize, seed: usize| -> Vec<u8> {
            let mut raw = vec![0u8; rows * rb];
            for (b, blk) in raw.chunks_exact_mut(144).enumerate() {
                blk[0..2].copy_from_slice(&f32_to_f16(0.08 + ((b + seed) % 7) as f32 * 0.01).to_le_bytes());
                blk[2..4].copy_from_slice(&f32_to_f16(0.04).to_le_bytes());
                for (i, byte) in blk[4..].iter_mut().enumerate() {
                    *byte = ((b * 41 + i * 19 + seed * 13 + 5) & 0xFF) as u8;
                }
            }
            raw
        };
        let w_gate = make_q4k(exp_ff, gate_rb, 1);
        let w_up = make_q4k(exp_ff, gate_rb, 3);
        let w_down = make_q4k(dim, down_rb, 7);

        let batch = 7usize; // exercises 4-token tile + 3-token remainder!
        let mut x = vec![0.0f32; batch * dim];
        let mut x_q8k = vec![BlockQ8K::default(); batch * nb_dim];
        for t in 0..batch {
            for d in 0..dim {
                x[t * dim + d] = (((t * 17 + d) as f32) * 0.09).sin() * 0.8;
            }
            quantize_row_q8_k(&x[t * dim..(t + 1) * dim], &mut x_q8k[t * nb_dim..(t + 1) * nb_dim]);
        }
        let tok_ids: Vec<u32> = (0..batch as u32).collect();
        let tok_ws: Vec<f32> = (0..batch).map(|t| 0.1 + 0.05 * t as f32).collect();

        let mut fast_out = vec![0.0f32; batch * dim];
        moe_q4_k_expert_batch_cpu(
            &w_gate, &w_up, &w_down, &x_q8k, nb_dim, &tok_ids, &tok_ws, exp_ff, dim, &mut fast_out,
        );

        let mut ref_q8k_out = vec![0.0f32; batch * dim];
        let mut ref_f32_out = vec![0.0f32; batch * dim];
        let mut act = vec![0.0f32; exp_ff];
        let mut act_q = vec![BlockQ8K::default(); nb_ff];
        for t in 0..batch {
            let xt = &x[t * dim..(t + 1) * dim];
            let xq = &x_q8k[t * nb_dim..(t + 1) * nb_dim];
            for r in 0..exp_ff {
                let g = vec_dot_q4_k_q8_k(&w_gate[r * gate_rb..(r + 1) * gate_rb], xq);
                let u = vec_dot_q4_k_q8_k(&w_up[r * gate_rb..(r + 1) * gate_rb], xq);
                act[r] = (g / (1.0 + (-g).exp())) * u;
            }
            quantize_row_q8_k(&act, &mut act_q);
            for r in 0..dim {
                let d = vec_dot_q4_k_q8_k(&w_down[r * down_rb..(r + 1) * down_rb], &act_q);
                ref_q8k_out[t * dim + r] = tok_ws[t] * d;
            }
            for r in 0..exp_ff {
                let g = vec_dot_scalar(DType::Q4K, &w_gate[r * gate_rb..(r + 1) * gate_rb], xt).unwrap();
                let u = vec_dot_scalar(DType::Q4K, &w_up[r * gate_rb..(r + 1) * gate_rb], xt).unwrap();
                act[r] = (g / (1.0 + (-g).exp())) * u;
            }
            for r in 0..dim {
                let d = vec_dot_scalar(DType::Q4K, &w_down[r * down_rb..(r + 1) * down_rb], &act).unwrap();
                ref_f32_out[t * dim + r] = tok_ws[t] * d;
            }
        }
        let max_q8k_diff = fast_out
            .iter()
            .zip(ref_q8k_out.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let max_abs_f32 = ref_f32_out.iter().map(|v| v.abs()).fold(1.0f32, f32::max);
        let max_f32_diff = fast_out
            .iter()
            .zip(ref_f32_out.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_q8k_diff <= max_abs_f32 * 1e-5 + 1e-3,
            "moe_q4_k_expert_batch 4tok AVX2 mismatch vs Q8K ref: max_q8k_diff={max_q8k_diff} max_abs={max_abs_f32}"
        );
        assert!(
            max_f32_diff / max_abs_f32 < 0.03,
            "moe_q4_k_expert_batch mismatch vs FP32 ref: rel={} max_diff={max_f32_diff} max_abs={max_abs_f32}",
            max_f32_diff / max_abs_f32
        );
    }

    #[test]
    fn iq4_xs_dequant_matches_vec_dot() {
        let mut blk = vec![0u8; 136];
        // d = 0.5 (f16 = 0x3800)
        blk[0..2].copy_from_slice(&0x3800u16.to_le_bytes());
        // scales_h: mixed 2-bit high scale bits
        blk[2..4].copy_from_slice(&0xA5C3u16.to_le_bytes());
        // scales_l: 4-bit low scale bits
        blk[4..8].copy_from_slice(&[0x37, 0x92, 0xE1, 0x4B]);
        for (i, b) in blk[8..136].iter_mut().enumerate() {
            *b = ((i * 37 + 11) & 0xFF) as u8;
        }
        let x: Vec<f32> = (0..256).map(|i| ((i as f32) * 0.17).sin()).collect();
        let mut deq = vec![0.0f32; 256];
        dequantize_row(DType::IQ4XS, &blk, &mut deq).unwrap();
        let ref_dot: f32 = deq.iter().zip(x.iter()).map(|(a, b)| a * b).sum();
        let fast_dot = vec_dot_scalar(DType::IQ4XS, &blk, &x).unwrap();
        let rel = (ref_dot - fast_dot).abs() / ref_dot.abs().max(1.0);
        assert!(
            rel < 1e-5,
            "IQ4_XS parity mismatch: ref={ref_dot} fast={fast_dot} rel={rel}"
        );
    }

    #[test]
    fn mixed_k_q8k_avx2_dots_match_scalar_f32() {
        let n_blocks = 8usize;
        let n = n_blocks * 256;
        let x: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.13).sin() * 1.5).collect();
        let mut y = vec![BlockQ8K::default(); n_blocks];
        quantize_row_q8_k(&x, &mut y);

        // Q5_K
        let mut raw_q5 = vec![0u8; n_blocks * 176];
        for (b, blk) in raw_q5.chunks_exact_mut(176).enumerate() {
            blk[0..2].copy_from_slice(&f32_to_f16(0.25 + (b as f32) * 0.02).to_le_bytes());
            blk[2..4].copy_from_slice(&f32_to_f16(0.09).to_le_bytes());
            for (i, byte) in blk[4..].iter_mut().enumerate() {
                *byte = ((b * 41 + i * 19 + 5) & 0xFF) as u8;
            }
        }
        let q5_ref = vec_dot_scalar(DType::Q5K, &raw_q5, &x).unwrap();
        let q5_fast = vec_dot_q5_k_q8_k(&raw_q5, &y);
        assert!(
            (q5_ref - q5_fast).abs() / q5_ref.abs().max(1.0) < 0.02,
            "Q5_K Q8K parity mismatch: ref={q5_ref} fast={q5_fast}"
        );

        // Q6_K
        let mut raw_q6 = vec![0u8; n_blocks * 210];
        for (b, blk) in raw_q6.chunks_exact_mut(210).enumerate() {
            for (i, byte) in blk[0..208].iter_mut().enumerate() {
                *byte = ((b * 37 + i * 23 + 11) & 0xFF) as u8;
            }
            blk[208..210].copy_from_slice(&f32_to_f16(0.18 + (b as f32) * 0.015).to_le_bytes());
        }
        let q6_ref = vec_dot_scalar(DType::Q6K, &raw_q6, &x).unwrap();
        let q6_fast = vec_dot_q6_k_q8_k(&raw_q6, &y);
        assert!(
            (q6_ref - q6_fast).abs() / q6_ref.abs().max(1.0) < 0.02,
            "Q6_K Q8K parity mismatch: ref={q6_ref} fast={q6_fast}"
        );

        // IQ4_XS
        let mut raw_iq4 = vec![0u8; n_blocks * 136];
        for (b, blk) in raw_iq4.chunks_exact_mut(136).enumerate() {
            blk[0..2].copy_from_slice(&f32_to_f16(0.4 + (b as f32) * 0.02).to_le_bytes());
            blk[2..4].copy_from_slice(&0xA5C3u16.to_le_bytes());
            blk[4..8].copy_from_slice(&[0x37, 0x92, 0xE1, 0x4B]);
            for (i, byte) in blk[8..136].iter_mut().enumerate() {
                *byte = ((b * 29 + i * 31 + 3) & 0xFF) as u8;
            }
        }
        let iq4_ref = vec_dot_scalar(DType::IQ4XS, &raw_iq4, &x).unwrap();
        let iq4_fast = vec_dot_iq4_xs_q8_k(&raw_iq4, &y);
        // Also compare directly against exact dequantized-x (Q8_K) dot product to prove AVX2 is bit-exact!
        let mut x_deq = vec![0.0f32; n];
        for (b, yb) in y.iter().enumerate() {
            for i in 0..256 {
                x_deq[b * 256 + i] = yb.d * (yb.qs[i] as f32);
            }
        }
        let iq4_q8k_ref = vec_dot_scalar(DType::IQ4XS, &raw_iq4, &x_deq).unwrap();
        assert!(
            (iq4_q8k_ref - iq4_fast).abs() / iq4_q8k_ref.abs().max(1.0) < 1e-5,
            "IQ4_XS AVX2 vs exact Q8K ref mismatch: q8k_ref={iq4_q8k_ref} fast={iq4_fast}"
        );
        let q5_q8k_ref = vec_dot_scalar(DType::Q5K, &raw_q5, &x_deq).unwrap();
        assert!(
            (q5_q8k_ref - q5_fast).abs() / q5_q8k_ref.abs().max(1.0) < 1e-5,
            "Q5_K AVX2 vs exact Q8K ref mismatch: q8k_ref={q5_q8k_ref} fast={q5_fast}"
        );
        let q6_q8k_ref = vec_dot_scalar(DType::Q6K, &raw_q6, &x_deq).unwrap();
        assert!(
            (q6_q8k_ref - q6_fast).abs() / q6_q8k_ref.abs().max(1.0) < 1e-5,
            "Q6_K AVX2 vs exact Q8K ref mismatch: q8k_ref={q6_q8k_ref} fast={q6_fast}"
        );
        assert!(
            (iq4_ref - iq4_fast).abs() / iq4_ref.abs().max(1.0) < 0.03,
            "IQ4_XS Q8K vs F32 parity mismatch: ref={iq4_ref} fast={iq4_fast}"
        );
        // Verify 4-token register-reused AVX2 matches 1-token bit-for-bit!
        let q5_4 = vec_dot_k_q8_k_4tok(DType::Q5K, &raw_q5, &y, &y, &y, &y);
        let q6_4 = vec_dot_k_q8_k_4tok(DType::Q6K, &raw_q6, &y, &y, &y, &y);
        for v in q5_4 {
            assert!((v - q5_fast).abs() / q5_fast.abs().max(1.0) < 1e-5, "Q5_K 4tok mismatch: {v} vs {q5_fast}");
        }
        for v in q6_4 {
            assert!((v - q6_fast).abs() / q6_fast.abs().max(1.0) < 1e-5, "Q6_K 4tok mismatch: {v} vs {q6_fast}");
        }
    }

    #[test]
    fn moe_mixed_vnni_q5k_q6k_matches_q8k_reference() {
        let (dim, exp_ff, n_tok) = (256usize, 256usize, 10usize);
        let mk_w = |dt: DType, rows: usize, cols: usize, seed: usize| -> Vec<u8> {
            let nb = cols / 256;
            let bb = dt.block_bytes();
            let mut raw = vec![0u8; rows * nb * bb];
            for r in 0..rows {
                for b in 0..nb {
                    let blk = &mut raw[(r * nb + b) * bb..(r * nb + b + 1) * bb];
                    match dt {
                        DType::Q4K | DType::Q5K => {
                            blk[0..2].copy_from_slice(&f32_to_f16(0.008).to_le_bytes());
                            blk[2..4].copy_from_slice(&f32_to_f16(0.003).to_le_bytes());
                            for (i, byte) in blk[4..].iter_mut().enumerate() {
                                *byte = ((seed + r * 31 + b * 17 + i * 13) & 0xFF) as u8;
                            }
                        }
                        DType::Q6K => {
                            for (i, byte) in blk[0..208].iter_mut().enumerate() {
                                *byte = ((seed + r * 29 + b * 19 + i * 7) & 0xFF) as u8;
                            }
                            blk[208..210].copy_from_slice(&f32_to_f16(0.005).to_le_bytes());
                        }
                        _ => unreachable!(),
                    }
                }
            }
            raw
        };
        let mut x_q8k = vec![BlockQ8K::default(); n_tok];
        for t in 0..n_tok {
            let xt: Vec<f32> = (0..dim).map(|i| (((t * 17 + i) as f32) * 0.11).sin()).collect();
            quantize_row_q8_k(&xt, &mut x_q8k[t..t + 1]);
        }
        let tok_ids: Vec<u32> = (0..n_tok as u32).collect();
        let tok_ws: Vec<f32> = (0..n_tok).map(|t| 0.3 + (t as f32) * 0.05).collect();
        let mut scratch = MoeVnniScratch::default();

        for (gdt, udt, ddt) in [(DType::Q4K, DType::Q4K, DType::Q5K), (DType::Q5K, DType::Q5K, DType::Q6K)] {
            let wg = mk_w(gdt, exp_ff, dim, 1);
            let wu = mk_w(udt, exp_ff, dim, 53);
            let wd = mk_w(ddt, dim, exp_ff, 127);
            moe_mixed_expert_batch_out_cpu(
                gdt, udt, ddt, &wg, &wu, &wd, &x_q8k, 1, &tok_ids, &tok_ws, exp_ff, dim, &mut scratch,
            );
            let grb = gdt.block_bytes();
            let urb = udt.block_bytes();
            let drb = ddt.block_bytes();
            let mut max_diff = 0.0f32;
            let mut max_abs = 1.0f32;
            for t in 0..n_tok {
                let mut act = vec![0.0f32; exp_ff];
                for r in 0..exp_ff {
                    let g = vec_dot_k_q8_k(gdt, &wg[r * grb..(r + 1) * grb], &x_q8k[t..t + 1]);
                    let u = vec_dot_k_q8_k(udt, &wu[r * urb..(r + 1) * urb], &x_q8k[t..t + 1]);
                    act[r] = (g / (1.0 + (-g).exp())) * u;
                }
                let mut aq = [BlockQ8K::default(); 1];
                quantize_row_q8_k(&act, &mut aq);
                for r in 0..dim {
                    let expected = tok_ws[t] * vec_dot_k_q8_k(ddt, &wd[r * drb..(r + 1) * drb], &aq);
                    let got = scratch.exp_out[t * dim + r];
                    max_abs = max_abs.max(expected.abs());
                    max_diff = max_diff.max((expected - got).abs());
                }
            }
            assert!(
                max_diff / max_abs < 1e-4,
                "mixed VNNI ({gdt:?}/{udt:?}/{ddt:?}) mismatch vs Q8K ref: max_diff={max_diff} max_abs={max_abs}"
            );
        }
    }

    #[test]
    fn moe_mixed_decode_f16c_matches_reference() {
        let dim = 512usize;
        let exp_ff = 256usize;
        let nb_dim = dim / 256;
        let nb_ff = exp_ff / 256;
        let n_exp = 3usize;
        let mk_w = |dt: DType, rows: usize, cols: usize, seed: usize| -> Vec<u8> {
            let nb = cols / 256;
            let bb = dt.block_bytes();
            let mut raw = vec![0u8; rows * nb * bb];
            for r in 0..rows {
                for b in 0..nb {
                    let blk = &mut raw[(r * nb + b) * bb..(r * nb + b + 1) * bb];
                    match dt {
                        DType::Q4K | DType::Q5K => {
                            blk[0..2].copy_from_slice(&f32_to_f16(0.012).to_le_bytes());
                            blk[2..4].copy_from_slice(&f32_to_f16(0.004).to_le_bytes());
                            for (i, byte) in blk[4..].iter_mut().enumerate() {
                                *byte = ((seed + r * 37 + b * 23 + i * 11) & 0xFF) as u8;
                            }
                        }
                        DType::Q6K => {
                            for (i, byte) in blk[0..208].iter_mut().enumerate() {
                                *byte = ((seed + r * 31 + b * 17 + i * 13) & 0xFF) as u8;
                            }
                            blk[208..210].copy_from_slice(&f32_to_f16(0.006).to_le_bytes());
                        }
                        _ => unreachable!(),
                    }
                }
            }
            raw
        };
        let x: Vec<f32> = (0..dim).map(|i| ((i as f32) * 0.13).sin() * 1.4).collect();
        let mut x_q8k = vec![BlockQ8K::default(); nb_dim];
        quantize_row_q8_k(&x, &mut x_q8k);
        let top_idx = [2i32, 0i32];
        let top_w = [0.65f32, 0.35f32];

        for (gdt, udt, ddt) in [
            (DType::Q4K, DType::Q4K, DType::Q4K),
            (DType::Q4K, DType::Q4K, DType::Q5K),
            (DType::Q5K, DType::Q5K, DType::Q6K),
        ] {
            let grb = nb_dim * gdt.block_bytes();
            let urb = nb_dim * udt.block_bytes();
            let drb = nb_ff * ddt.block_bytes();
            let wg = mk_w(gdt, n_exp * exp_ff, dim, 3);
            let wu = mk_w(udt, n_exp * exp_ff, dim, 41);
            let wd = mk_w(ddt, n_exp * dim, exp_ff, 97);

            let mut act_fast = vec![BlockQ8K::default(); top_idx.len() * nb_ff];
            for (s, &eid) in top_idx.iter().enumerate() {
                let g_off = (eid as usize) * exp_ff * grb;
                let u_off = (eid as usize) * exp_ff * urb;
                moe_mixed_gate_up_silu_block256_cpu(
                    gdt,
                    udt,
                    &wg[g_off..g_off + 256 * grb],
                    &wu[u_off..u_off + 256 * urb],
                    grb,
                    urb,
                    &x_q8k,
                    &mut act_fast[s],
                );
            }
            let mut out_fast = vec![0.0f32; 63]; // odd chunk length tests pair + tail!
            moe_mixed_down_accum_rows_cpu(
                ddt,
                &wd,
                dim * drb,
                drb,
                &act_fast,
                nb_ff,
                &top_idx,
                &top_w,
                7,
                &mut out_fast,
            );

            let mut max_diff = 0.0f32;
            let mut max_abs = 1.0f32;
            for (i, &got) in out_fast.iter().enumerate() {
                let r = 7 + i;
                let mut expected = 0.0f32;
                for (s, (&eid, &ws)) in top_idx.iter().zip(top_w.iter()).enumerate() {
                    let mut act_ref = vec![0.0f32; exp_ff];
                    for (row, slot) in act_ref.iter_mut().enumerate() {
                        let go = (eid as usize) * exp_ff * grb + row * grb;
                        let uo = (eid as usize) * exp_ff * urb + row * urb;
                        let g = vec_dot_k_q8_k(gdt, &wg[go..go + grb], &x_q8k);
                        let u = vec_dot_k_q8_k(udt, &wu[uo..uo + urb], &x_q8k);
                        *slot = (g / (1.0 + (-g).exp())) * u;
                    }
                    let mut aq = [BlockQ8K::default(); 1];
                    quantize_row_q8_k(&act_ref, &mut aq);
                    let d_off = (eid as usize) * dim * drb + r * drb;
                    expected += ws * vec_dot_k_q8_k(ddt, &wd[d_off..d_off + drb], &aq);
                    let _ = s;
                }
                max_abs = max_abs.max(expected.abs());
                max_diff = max_diff.max((expected - got).abs());
            }
            assert!(
                max_diff / max_abs < 5e-4,
                "decode f16c ({gdt:?}/{udt:?}/{ddt:?}) mismatch: max_diff={max_diff} max_abs={max_abs}"
            );
        }
    }
}
