// ForgeLLM Full GPU-Resident CUDA Kernels
// Targets Blackwell sm_120+ (and Ampere/Ada/Hopper sm_80+) via forward-compatible PTX.
//
// Includes:
//   - 4-token-per-warp batched + single-token quantized GEMV/GEMM (F32, F16, Q8_0, Q4_0, Q4_K, Q6_K)
//   - GPU Embedding lookup (F32, F16, Q8_0, Q4_0, Q4_K, Q6_K)
//   - Elementwise & Norm kernels: rmsnorm, add_inplace, add_bias, silu_mul, gelu_mul
//   - Attention kernels: split_gated_q, qk_norm, rope (Llama + NeoX), fused kv_append + causal GQA + gate
//   - Qwen3.5 Hybrid SSM kernels: deltanet_conv1d_silu, deltanet_l2norm_qk, coalesced deltanet_recurrence

#include <cuda_fp16.h>
#include <math.h>
#include <stdint.h>

__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xFFFFFFFFu, val, offset);
    }
    return val;
}

__device__ __forceinline__ float warp_reduce_max(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val = fmaxf(val, __shfl_down_sync(0xFFFFFFFFu, val, offset));
    }
    return val;
}

__device__ __forceinline__ float load_f16_le(const uint8_t* p) {
    uint16_t bits = static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
    return __half2float(__ushort_as_half(bits));
}

__device__ __forceinline__ float d_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float d_silu(float x) {
    return x * d_sigmoid(x);
}

__device__ __forceinline__ float d_softplus(float x) {
    if (x > 20.0f) return x;
    if (x < -20.0f) return expf(x);
    return log1pf(expf(x));
}

__device__ __forceinline__ void get_scale_min_k4(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

// ============================================================================
// 1. Quantized GEMV / 4-Token-Per-Warp Batched GEMM Kernels
//    blockDim = (32, 4, 1)  -> 4 warps/block, 1 warp = 1 row
//    gridDim  = (ceil(rows / 4), ceil(batch / 4), 1)
//    When batch == 1 (decode), uses lean 1-accumulator path.
//    When batch > 1 (prefill), unpacks each weight block ONCE for up to 4 tokens!
// ============================================================================

extern "C" __global__ void matvec_f32(
    const float* __restrict__ w,
    const float* __restrict__ x,
    float* __restrict__ out,
    int rows,
    int cols,
    int batch
) {
    int row = blockIdx.x * blockDim.y + threadIdx.y;
    int t0  = blockIdx.y * 4;
    if (row >= rows || t0 >= batch) return;
    int nt = min(4, batch - t0);
    int lane = threadIdx.x;
    const float* w_row = w + static_cast<size_t>(row) * cols;

    if (nt == 1) {
        const float* x0 = x + static_cast<size_t>(t0) * cols;
        float s0 = 0.0f;
        for (int i = lane; i < cols; i += 32) {
            s0 = fmaf(w_row[i], x0[i], s0);
        }
        s0 = warp_reduce_sum(s0);
        if (lane == 0) out[static_cast<size_t>(t0) * rows + row] = s0;
    } else {
        const float* x0 = x + static_cast<size_t>(t0) * cols;
        const float* x1 = x + static_cast<size_t>(t0 + 1) * cols;
        const float* x2 = (nt > 2) ? (x + static_cast<size_t>(t0 + 2) * cols) : x0;
        const float* x3 = (nt > 3) ? (x + static_cast<size_t>(t0 + 3) * cols) : x0;
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        for (int i = lane; i < cols; i += 32) {
            float wv = w_row[i];
            s0 = fmaf(wv, x0[i], s0);
            s1 = fmaf(wv, x1[i], s1);
            if (nt > 2) s2 = fmaf(wv, x2[i], s2);
            if (nt > 3) s3 = fmaf(wv, x3[i], s3);
        }
        s0 = warp_reduce_sum(s0);
        s1 = warp_reduce_sum(s1);
        if (nt > 2) s2 = warp_reduce_sum(s2);
        if (nt > 3) s3 = warp_reduce_sum(s3);
        if (lane == 0) {
            out[static_cast<size_t>(t0) * rows + row] = s0;
            out[static_cast<size_t>(t0 + 1) * rows + row] = s1;
            if (nt > 2) out[static_cast<size_t>(t0 + 2) * rows + row] = s2;
            if (nt > 3) out[static_cast<size_t>(t0 + 3) * rows + row] = s3;
        }
    }
}

extern "C" __global__ void matvec_f16(
    const uint16_t* __restrict__ w,
    const float* __restrict__ x,
    float* __restrict__ out,
    int rows,
    int cols,
    int batch
) {
    int row = blockIdx.x * blockDim.y + threadIdx.y;
    int t0  = blockIdx.y * 4;
    if (row >= rows || t0 >= batch) return;
    int nt = min(4, batch - t0);
    int lane = threadIdx.x;
    const uint16_t* w_row = w + static_cast<size_t>(row) * cols;

    if (nt == 1) {
        const float* x0 = x + static_cast<size_t>(t0) * cols;
        float s0 = 0.0f;
        for (int i = lane; i < cols; i += 32) {
            float wv = __half2float(__ushort_as_half(w_row[i]));
            s0 = fmaf(wv, x0[i], s0);
        }
        s0 = warp_reduce_sum(s0);
        if (lane == 0) out[static_cast<size_t>(t0) * rows + row] = s0;
    } else {
        const float* x0 = x + static_cast<size_t>(t0) * cols;
        const float* x1 = x + static_cast<size_t>(t0 + 1) * cols;
        const float* x2 = (nt > 2) ? (x + static_cast<size_t>(t0 + 2) * cols) : x0;
        const float* x3 = (nt > 3) ? (x + static_cast<size_t>(t0 + 3) * cols) : x0;
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        for (int i = lane; i < cols; i += 32) {
            float wv = __half2float(__ushort_as_half(w_row[i]));
            s0 = fmaf(wv, x0[i], s0);
            s1 = fmaf(wv, x1[i], s1);
            if (nt > 2) s2 = fmaf(wv, x2[i], s2);
            if (nt > 3) s3 = fmaf(wv, x3[i], s3);
        }
        s0 = warp_reduce_sum(s0);
        s1 = warp_reduce_sum(s1);
        if (nt > 2) s2 = warp_reduce_sum(s2);
        if (nt > 3) s3 = warp_reduce_sum(s3);
        if (lane == 0) {
            out[static_cast<size_t>(t0) * rows + row] = s0;
            out[static_cast<size_t>(t0 + 1) * rows + row] = s1;
            if (nt > 2) out[static_cast<size_t>(t0 + 2) * rows + row] = s2;
            if (nt > 3) out[static_cast<size_t>(t0 + 3) * rows + row] = s3;
        }
    }
}

extern "C" __global__ void matvec_q8_0(
    const uint8_t* __restrict__ w,
    const float* __restrict__ x,
    float* __restrict__ out,
    int rows,
    int cols,
    int batch
) {
    int row = blockIdx.x * blockDim.y + threadIdx.y;
    int t0  = blockIdx.y * 4;
    if (row >= rows || t0 >= batch) return;
    int nt = min(4, batch - t0);
    int lane = threadIdx.x;
    int nb = cols >> 5;
    size_t row_bytes = static_cast<size_t>(nb) * 34;
    const uint8_t* w_row = w + static_cast<size_t>(row) * row_bytes;

    if (nt == 1) {
        const float* x0 = x + static_cast<size_t>(t0) * cols;
        float s0 = 0.0f;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = w_row + static_cast<size_t>(b) * 34;
            float wv = load_f16_le(blk) * static_cast<float>(static_cast<int8_t>(blk[2 + lane]));
            s0 = fmaf(wv, x0[b * 32 + lane], s0);
        }
        s0 = warp_reduce_sum(s0);
        if (lane == 0) out[static_cast<size_t>(t0) * rows + row] = s0;
    } else {
        const float* x0 = x + static_cast<size_t>(t0) * cols;
        const float* x1 = x + static_cast<size_t>(t0 + 1) * cols;
        const float* x2 = (nt > 2) ? (x + static_cast<size_t>(t0 + 2) * cols) : x0;
        const float* x3 = (nt > 3) ? (x + static_cast<size_t>(t0 + 3) * cols) : x0;
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = w_row + static_cast<size_t>(b) * 34;
            float wv = load_f16_le(blk) * static_cast<float>(static_cast<int8_t>(blk[2 + lane]));
            int idx = b * 32 + lane;
            s0 = fmaf(wv, x0[idx], s0);
            s1 = fmaf(wv, x1[idx], s1);
            if (nt > 2) s2 = fmaf(wv, x2[idx], s2);
            if (nt > 3) s3 = fmaf(wv, x3[idx], s3);
        }
        s0 = warp_reduce_sum(s0);
        s1 = warp_reduce_sum(s1);
        if (nt > 2) s2 = warp_reduce_sum(s2);
        if (nt > 3) s3 = warp_reduce_sum(s3);
        if (lane == 0) {
            out[static_cast<size_t>(t0) * rows + row] = s0;
            out[static_cast<size_t>(t0 + 1) * rows + row] = s1;
            if (nt > 2) out[static_cast<size_t>(t0 + 2) * rows + row] = s2;
            if (nt > 3) out[static_cast<size_t>(t0 + 3) * rows + row] = s3;
        }
    }
}

extern "C" __global__ void matvec_q4_0(
    const uint8_t* __restrict__ w,
    const float* __restrict__ x,
    float* __restrict__ out,
    int rows,
    int cols,
    int batch
) {
    int row = blockIdx.x * blockDim.y + threadIdx.y;
    int t0  = blockIdx.y * 4;
    if (row >= rows || t0 >= batch) return;
    int nt = min(4, batch - t0);
    int lane = threadIdx.x;
    int nb = cols >> 5;
    size_t row_bytes = static_cast<size_t>(nb) * 18;
    const uint8_t* w_row = w + static_cast<size_t>(row) * row_bytes;

    if (nt == 1) {
        const float* x0 = x + static_cast<size_t>(t0) * cols;
        float s0 = 0.0f;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = w_row + static_cast<size_t>(b) * 18;
            float d = load_f16_le(blk);
            uint8_t bv = blk[2 + (lane & 15)];
            int q = (lane < 16) ? (bv & 0x0F) : (bv >> 4);
            s0 = fmaf(d * static_cast<float>(q - 8), x0[b * 32 + lane], s0);
        }
        s0 = warp_reduce_sum(s0);
        if (lane == 0) out[static_cast<size_t>(t0) * rows + row] = s0;
    } else {
        const float* x0 = x + static_cast<size_t>(t0) * cols;
        const float* x1 = x + static_cast<size_t>(t0 + 1) * cols;
        const float* x2 = (nt > 2) ? (x + static_cast<size_t>(t0 + 2) * cols) : x0;
        const float* x3 = (nt > 3) ? (x + static_cast<size_t>(t0 + 3) * cols) : x0;
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = w_row + static_cast<size_t>(b) * 18;
            float d = load_f16_le(blk);
            uint8_t bv = blk[2 + (lane & 15)];
            int q = (lane < 16) ? (bv & 0x0F) : (bv >> 4);
            float wv = d * static_cast<float>(q - 8);
            int idx = b * 32 + lane;
            s0 = fmaf(wv, x0[idx], s0);
            s1 = fmaf(wv, x1[idx], s1);
            if (nt > 2) s2 = fmaf(wv, x2[idx], s2);
            if (nt > 3) s3 = fmaf(wv, x3[idx], s3);
        }
        s0 = warp_reduce_sum(s0);
        s1 = warp_reduce_sum(s1);
        if (nt > 2) s2 = warp_reduce_sum(s2);
        if (nt > 3) s3 = warp_reduce_sum(s3);
        if (lane == 0) {
            out[static_cast<size_t>(t0) * rows + row] = s0;
            out[static_cast<size_t>(t0 + 1) * rows + row] = s1;
            if (nt > 2) out[static_cast<size_t>(t0 + 2) * rows + row] = s2;
            if (nt > 3) out[static_cast<size_t>(t0 + 3) * rows + row] = s3;
        }
    }
}

extern "C" __global__ void matvec_q4_k(
    const uint8_t* __restrict__ w,
    const float* __restrict__ x,
    float* __restrict__ out,
    int rows,
    int cols,
    int batch
) {
    int row = blockIdx.x * blockDim.y + threadIdx.y;
    int t0  = blockIdx.y * 4;
    if (row >= rows || t0 >= batch) return;
    int nt = min(4, batch - t0);
    int lane = threadIdx.x;
    int nb = cols >> 8;
    size_t row_bytes = static_cast<size_t>(nb) * 144;
    const uint8_t* w_row = w + static_cast<size_t>(row) * row_bytes;

    if (nt == 1) {
        const float* x0 = x + static_cast<size_t>(t0) * cols;
        float s0 = 0.0f;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = w_row + static_cast<size_t>(b) * 144;
            float d    = load_f16_le(blk);
            float dmin = load_f16_le(blk + 2);
            const uint8_t* scales = blk + 4;
            const uint8_t* qs     = blk + 16;
            const float*   xb0    = x0 + b * 256;

            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                uint8_t sc1, m1, sc2, m2;
                get_scale_min_k4(g * 2,     scales, sc1, m1);
                get_scale_min_k4(g * 2 + 1, scales, sc2, m2);
                uint8_t qbyte = qs[g * 32 + lane];
                float w_lo = (d * static_cast<float>(sc1)) * static_cast<float>(qbyte & 0x0F) - (dmin * static_cast<float>(m1));
                float w_hi = (d * static_cast<float>(sc2)) * static_cast<float>(qbyte >> 4)   - (dmin * static_cast<float>(m2));
                s0 = fmaf(w_lo, xb0[g * 64 + lane],      s0);
                s0 = fmaf(w_hi, xb0[g * 64 + 32 + lane], s0);
            }
        }
        s0 = warp_reduce_sum(s0);
        if (lane == 0) out[static_cast<size_t>(t0) * rows + row] = s0;
    } else {
        const float* x0 = x + static_cast<size_t>(t0) * cols;
        const float* x1 = x + static_cast<size_t>(t0 + 1) * cols;
        const float* x2 = (nt > 2) ? (x + static_cast<size_t>(t0 + 2) * cols) : x0;
        const float* x3 = (nt > 3) ? (x + static_cast<size_t>(t0 + 3) * cols) : x0;
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = w_row + static_cast<size_t>(b) * 144;
            float d    = load_f16_le(blk);
            float dmin = load_f16_le(blk + 2);
            const uint8_t* scales = blk + 4;
            const uint8_t* qs     = blk + 16;
            int base = b * 256;

            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                uint8_t sc1, m1, sc2, m2;
                get_scale_min_k4(g * 2,     scales, sc1, m1);
                get_scale_min_k4(g * 2 + 1, scales, sc2, m2);
                uint8_t qbyte = qs[g * 32 + lane];
                float w_lo = (d * static_cast<float>(sc1)) * static_cast<float>(qbyte & 0x0F) - (dmin * static_cast<float>(m1));
                float w_hi = (d * static_cast<float>(sc2)) * static_cast<float>(qbyte >> 4)   - (dmin * static_cast<float>(m2));
                int i_lo = base + g * 64 + lane;
                int i_hi = i_lo + 32;
                s0 = fmaf(w_lo, x0[i_lo], s0); s0 = fmaf(w_hi, x0[i_hi], s0);
                s1 = fmaf(w_lo, x1[i_lo], s1); s1 = fmaf(w_hi, x1[i_hi], s1);
                if (nt > 2) { s2 = fmaf(w_lo, x2[i_lo], s2); s2 = fmaf(w_hi, x2[i_hi], s2); }
                if (nt > 3) { s3 = fmaf(w_lo, x3[i_lo], s3); s3 = fmaf(w_hi, x3[i_hi], s3); }
            }
        }
        s0 = warp_reduce_sum(s0);
        s1 = warp_reduce_sum(s1);
        if (nt > 2) s2 = warp_reduce_sum(s2);
        if (nt > 3) s3 = warp_reduce_sum(s3);
        if (lane == 0) {
            out[static_cast<size_t>(t0) * rows + row] = s0;
            out[static_cast<size_t>(t0 + 1) * rows + row] = s1;
            if (nt > 2) out[static_cast<size_t>(t0 + 2) * rows + row] = s2;
            if (nt > 3) out[static_cast<size_t>(t0 + 3) * rows + row] = s3;
        }
    }
}

extern "C" __global__ void matvec_q6_k(
    const uint8_t* __restrict__ w,
    const float* __restrict__ x,
    float* __restrict__ out,
    int rows,
    int cols,
    int batch
) {
    int row = blockIdx.x * blockDim.y + threadIdx.y;
    int t0  = blockIdx.y * 4;
    if (row >= rows || t0 >= batch) return;
    int nt = min(4, batch - t0);
    int lane = threadIdx.x;
    int nb = cols >> 8;
    size_t row_bytes = static_cast<size_t>(nb) * 210;
    const uint8_t* w_row = w + static_cast<size_t>(row) * row_bytes;
    int is = lane >> 4;

    if (nt == 1) {
        const float* x0 = x + static_cast<size_t>(t0) * cols;
        float s0 = 0.0f;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = w_row + static_cast<size_t>(b) * 210;
            const uint8_t* ql = blk;
            const uint8_t* qh = blk + 128;
            const int8_t*  sc = reinterpret_cast<const int8_t*>(blk + 192);
            float d = load_f16_le(blk + 208);
            const float* xb0 = x0 + b * 256;

            float blk_acc = 0.0f;
            #pragma unroll
            for (int half = 0; half < 2; ++half) {
                int n = half * 128;
                uint8_t ql0 = ql[half * 64 + lane];
                uint8_t ql1 = ql[half * 64 + 32 + lane];
                uint8_t qhv = qh[half * 32 + lane];
                int sc_off = half * 8;
                int q1 = static_cast<int>((ql0 & 0x0F) | (((qhv >> 0) & 3) << 4)) - 32;
                int q2 = static_cast<int>((ql1 & 0x0F) | (((qhv >> 2) & 3) << 4)) - 32;
                int q3 = static_cast<int>((ql0 >> 4)   | (((qhv >> 4) & 3) << 4)) - 32;
                int q4 = static_cast<int>((ql1 >> 4)   | (((qhv >> 6) & 3) << 4)) - 32;
                blk_acc = fmaf(static_cast<float>(sc[sc_off + is + 0] * q1), xb0[n + lane],      blk_acc);
                blk_acc = fmaf(static_cast<float>(sc[sc_off + is + 2] * q2), xb0[n + lane + 32], blk_acc);
                blk_acc = fmaf(static_cast<float>(sc[sc_off + is + 4] * q3), xb0[n + lane + 64], blk_acc);
                blk_acc = fmaf(static_cast<float>(sc[sc_off + is + 6] * q4), xb0[n + lane + 96], blk_acc);
            }
            s0 = fmaf(d, blk_acc, s0);
        }
        s0 = warp_reduce_sum(s0);
        if (lane == 0) out[static_cast<size_t>(t0) * rows + row] = s0;
    } else {
        const float* x0 = x + static_cast<size_t>(t0) * cols;
        const float* x1 = x + static_cast<size_t>(t0 + 1) * cols;
        const float* x2 = (nt > 2) ? (x + static_cast<size_t>(t0 + 2) * cols) : x0;
        const float* x3 = (nt > 3) ? (x + static_cast<size_t>(t0 + 3) * cols) : x0;
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = w_row + static_cast<size_t>(b) * 210;
            const uint8_t* ql = blk;
            const uint8_t* qh = blk + 128;
            const int8_t*  sc = reinterpret_cast<const int8_t*>(blk + 192);
            float d = load_f16_le(blk + 208);
            int base = b * 256;

            float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
            #pragma unroll
            for (int half = 0; half < 2; ++half) {
                int n = base + half * 128;
                uint8_t ql0 = ql[half * 64 + lane];
                uint8_t ql1 = ql[half * 64 + 32 + lane];
                uint8_t qhv = qh[half * 32 + lane];
                int sc_off = half * 8;
                float w1 = static_cast<float>(sc[sc_off + is + 0] * (static_cast<int>((ql0 & 0x0F) | (((qhv >> 0) & 3) << 4)) - 32));
                float w2 = static_cast<float>(sc[sc_off + is + 2] * (static_cast<int>((ql1 & 0x0F) | (((qhv >> 2) & 3) << 4)) - 32));
                float w3 = static_cast<float>(sc[sc_off + is + 4] * (static_cast<int>((ql0 >> 4)   | (((qhv >> 4) & 3) << 4)) - 32));
                float w4 = static_cast<float>(sc[sc_off + is + 6] * (static_cast<int>((ql1 >> 4)   | (((qhv >> 6) & 3) << 4)) - 32));
                int i1 = n + lane, i2 = i1 + 32, i3 = i1 + 64, i4 = i1 + 96;
                b0 = fmaf(w1, x0[i1], fmaf(w2, x0[i2], fmaf(w3, x0[i3], fmaf(w4, x0[i4], b0))));
                b1 = fmaf(w1, x1[i1], fmaf(w2, x1[i2], fmaf(w3, x1[i3], fmaf(w4, x1[i4], b1))));
                if (nt > 2) b2 = fmaf(w1, x2[i1], fmaf(w2, x2[i2], fmaf(w3, x2[i3], fmaf(w4, x2[i4], b2))));
                if (nt > 3) b3 = fmaf(w1, x3[i1], fmaf(w2, x3[i2], fmaf(w3, x3[i3], fmaf(w4, x3[i4], b3))));
            }
            s0 = fmaf(d, b0, s0);
            s1 = fmaf(d, b1, s1);
            if (nt > 2) s2 = fmaf(d, b2, s2);
            if (nt > 3) s3 = fmaf(d, b3, s3);
        }
        s0 = warp_reduce_sum(s0);
        s1 = warp_reduce_sum(s1);
        if (nt > 2) s2 = warp_reduce_sum(s2);
        if (nt > 3) s3 = warp_reduce_sum(s3);
        if (lane == 0) {
            out[static_cast<size_t>(t0) * rows + row] = s0;
            out[static_cast<size_t>(t0 + 1) * rows + row] = s1;
            if (nt > 2) out[static_cast<size_t>(t0 + 2) * rows + row] = s2;
            if (nt > 3) out[static_cast<size_t>(t0 + 3) * rows + row] = s3;
        }
    }
}

// ============================================================================
// 2. Elementwise, Norm, Activation & RoPE Kernels (Zero CPU Round-Trips!)
// ============================================================================

// Batched RMSNorm: grid = (rows, 1, 1), block = (256, 1, 1)
extern "C" __global__ void rmsnorm_f32(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ out,
    int dim,
    float eps
) {
    int r = blockIdx.x;
    const float* xr = x + static_cast<size_t>(r) * dim;
    float* orow = out + static_cast<size_t>(r) * dim;

    float ss = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        float v = xr[i];
        ss = fmaf(v, v, ss);
    }
    ss = warp_reduce_sum(ss);
    __shared__ float smem[8];
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    if (lane == 0) smem[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) smem[0] = rsqrtf(v / static_cast<float>(dim) + eps);
    }
    __syncthreads();
    float inv = smem[0];
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        orow[i] = xr[i] * inv * w[i];
    }
}

// In-place per-head QK-Norm: grid = (total_heads, 1, 1), block = (128, 1, 1)
extern "C" __global__ void qk_norm_inplace(
    float* __restrict__ x,
    const float* __restrict__ w,
    int head_dim,
    float eps
) {
    int h = blockIdx.x;
    float* xh = x + static_cast<size_t>(h) * head_dim;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < head_dim; i += blockDim.x) {
        float v = xh[i];
        ss = fmaf(v, v, ss);
    }
    ss = warp_reduce_sum(ss);
    __shared__ float smem[4];
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    if (lane == 0) smem[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) smem[0] = rsqrtf(v / static_cast<float>(head_dim) + eps);
    }
    __syncthreads();
    float inv = smem[0];
    for (int i = threadIdx.x; i < head_dim; i += blockDim.x) {
        xh[i] = xh[i] * inv * w[i];
    }
}

extern "C" __global__ void add_inplace_f32(float* __restrict__ a, const float* __restrict__ b, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) a[i] += b[i];
}

extern "C" __global__ void add_bias_f32(float* __restrict__ x, const float* __restrict__ bias, int rows, int dim) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < rows * dim) {
        x[idx] += bias[idx % dim];
    }
}

extern "C" __global__ void silu_mul_f32(float* __restrict__ gate, const float* __restrict__ up, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        gate[i] = d_silu(gate[i]) * up[i];
    }
}

extern "C" __global__ void gelu_mul_f32(float* __restrict__ gate, const float* __restrict__ up, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = gate[i];
        float g = 0.5f * v * (1.0f + tanhf(0.7978846f * (v + 0.044715f * v * v * v)));
        gate[i] = g * up[i];
    }
}

// Interleaved per-head [head_dim q, head_dim gate] -> contiguous q[batch, n_heads*head_dim] & gate[...]
extern "C" __global__ void split_gated_q_f32(
    const float* __restrict__ q_raw,
    float* __restrict__ q_out,
    float* __restrict__ q_gate,
    int batch,
    int n_heads,
    int head_dim
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int q_dim = n_heads * head_dim;
    int total = batch * q_dim;
    if (idx >= total) return;
    int t = idx / q_dim;
    int rem = idx % q_dim;
    int h = rem / head_dim;
    int d = rem % head_dim;
    size_t src = (static_cast<size_t>(t) * n_heads + h) * (head_dim * 2) + d;
    q_out[idx]  = q_raw[src];
    q_gate[idx] = q_raw[src + head_dim];
}

// Batched RoPE: grid = (n_heads, batch, 1), block = (rot_dim/2, 1, 1)
extern "C" __global__ void rope_f32(
    float* __restrict__ vec,
    int n_heads,
    int head_dim,
    int rot_dim,
    int start_pos,
    float freq_base,
    int neox
) {
    int h = blockIdx.x;
    int t = blockIdx.y;
    int i = threadIdx.x;
    int half = rot_dim >> 1;
    if (i >= half) return;

    float pos = static_cast<float>(start_pos + t);
    float freq = 1.0f / powf(freq_base, static_cast<float>(2 * i) / static_cast<float>(rot_dim));
    float angle = pos * freq;
    float sin_a, cos_a;
    sincosf(angle, &sin_a, &cos_a);

    size_t base = (static_cast<size_t>(t) * n_heads + h) * head_dim;
    if (neox != 0) {
        float x0 = vec[base + i];
        float x1 = vec[base + i + half];
        vec[base + i]        = x0 * cos_a - x1 * sin_a;
        vec[base + i + half] = x0 * sin_a + x1 * cos_a;
    } else {
        float x0 = vec[base + 2 * i];
        float x1 = vec[base + 2 * i + 1];
        vec[base + 2 * i]     = x0 * cos_a - x1 * sin_a;
        vec[base + 2 * i + 1] = x0 * sin_a + x1 * cos_a;
    }
}

// ============================================================================
// 3. Fused KV Cache Append + Causal GQA Attention (+ Optional Sigmoid Gate)
// ============================================================================

extern "C" __global__ void kv_cache_append_f32(
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    float* __restrict__ k_cache,
    float* __restrict__ v_cache,
    int start_pos,
    int batch,
    int kv_dim
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = batch * kv_dim;
    if (idx >= total) return;
    int t = idx / kv_dim;
    int d = idx % kv_dim;
    size_t dst = static_cast<size_t>(start_pos + t) * kv_dim + d;
    k_cache[dst] = k_in[idx];
    v_cache[dst] = v_in[idx];
}

// Causal GQA Attention with Tiled Online Softmax (FlashAttention-style):
//   grid = (n_heads, batch, 1), block = (128, 1, 1) (4 warps/block)
//   Uses only ~2 KB shared memory and supports ARBITRARY context length (16k, 32k, 128k+)!
extern "C" __global__ void attn_gqa_f32(
    const float* __restrict__ q,
    const float* __restrict__ k_cache,
    const float* __restrict__ v_cache,
    const float* __restrict__ q_gate, // NULL if not gated
    float* __restrict__ out,
    int n_heads,
    int n_kv_heads,
    int head_dim,
    int start_pos
) {
    int h = blockIdx.x;
    int t = blockIdx.y;
    int pos = start_pos + t;
    int seq_len = pos + 1;
    int kv_dim = n_kv_heads * head_dim;
    int kv_h = h / (n_heads / n_kv_heads);
    int q_dim = n_heads * head_dim;
    float inv_sqrt_hd = rsqrtf(static_cast<float>(head_dim));

    constexpr int TILE_K = 256;
    __shared__ float smem_q[256];
    __shared__ float smem_scores[TILE_K];
    __shared__ float smem_red[4];

    const float* q_head = q + static_cast<size_t>(t) * q_dim + static_cast<size_t>(h) * head_dim;
    for (int i = threadIdx.x; i < head_dim; i += blockDim.x) {
        smem_q[i] = q_head[i];
    }
    __syncthreads();

    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;

    // Each thread holds up to 2 output dims (head_dim <= 256 with blockDim.x = 128)
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    int d0 = threadIdx.x;
    int d1 = threadIdx.x + 128;

    float m_prev = -INFINITY;
    float l_prev = 0.0f;

    for (int base = 0; base < seq_len; base += TILE_K) {
        int tile_len = min(TILE_K, seq_len - base);

        // 1. 4 warps compute Q.K^T / sqrt(d) across tile positions
        for (int k = wid; k < tile_len; k += 4) {
            int tp = base + k;
            const float* k_head = k_cache + static_cast<size_t>(tp) * kv_dim + static_cast<size_t>(kv_h) * head_dim;
            float dot = 0.0f;
            for (int i = lane; i < head_dim; i += 32) {
                dot = fmaf(smem_q[i], k_head[i], dot);
            }
            dot = warp_reduce_sum(dot);
            if (lane == 0) smem_scores[k] = dot * inv_sqrt_hd;
        }
        __syncthreads();

        // 2. Tile max
        float local_max = -INFINITY;
        for (int k = threadIdx.x; k < tile_len; k += blockDim.x) {
            local_max = fmaxf(local_max, smem_scores[k]);
        }
        local_max = warp_reduce_max(local_max);
        if (lane == 0) smem_red[wid] = local_max;
        __syncthreads();
        if (wid == 0) {
            float m = (lane < 4) ? smem_red[lane] : -INFINITY;
            m = warp_reduce_max(m);
            if (lane == 0) smem_red[0] = m;
        }
        __syncthreads();
        float tile_max = smem_red[0];
        float m_new = fmaxf(m_prev, tile_max);
        float rescale = (m_prev == -INFINITY) ? 0.0f : expf(m_prev - m_new);

        // 3. Exponentiate tile scores & sum
        float local_sum = 0.0f;
        for (int k = threadIdx.x; k < tile_len; k += blockDim.x) {
            float p = expf(smem_scores[k] - m_new);
            smem_scores[k] = p;
            local_sum += p;
        }
        local_sum = warp_reduce_sum(local_sum);
        if (lane == 0) smem_red[wid] = local_sum;
        __syncthreads();
        if (wid == 0) {
            float s = (lane < 4) ? smem_red[lane] : 0.0f;
            s = warp_reduce_sum(s);
            if (lane == 0) smem_red[0] = s;
        }
        __syncthreads();
        float tile_sum = smem_red[0];

        // 4. Online accumulate V
        acc0 *= rescale;
        acc1 *= rescale;
        if (d0 < head_dim) {
            for (int k = 0; k < tile_len; ++k) {
                float p = smem_scores[k];
                size_t v_base = static_cast<size_t>(base + k) * kv_dim + static_cast<size_t>(kv_h) * head_dim;
                acc0 = fmaf(p, v_cache[v_base + d0], acc0);
                if (d1 < head_dim) {
                    acc1 = fmaf(p, v_cache[v_base + d1], acc1);
                }
            }
        }
        m_prev = m_new;
        l_prev = l_prev * rescale + tile_sum;
        __syncthreads();
    }

    float inv_l = (l_prev > 0.0f) ? (1.0f / l_prev) : 0.0f;
    float* out_head = out + static_cast<size_t>(t) * q_dim + static_cast<size_t>(h) * head_dim;
    const float* gate_head = q_gate ? (q_gate + static_cast<size_t>(t) * q_dim + static_cast<size_t>(h) * head_dim) : nullptr;
    if (d0 < head_dim) {
        float v0 = acc0 * inv_l;
        if (gate_head != nullptr) v0 *= d_sigmoid(gate_head[d0]);
        out_head[d0] = v0;
    }
    if (d1 < head_dim) {
        float v1 = acc1 * inv_l;
        if (gate_head != nullptr) v1 *= d_sigmoid(gate_head[d1]);
        out_head[d1] = v1;
    }
}

// ============================================================================
// 4. Qwen3.5 Gated DeltaNet SSM Kernels (100% GPU-Resident, Coalesced State!)
//    State layout in VRAM: [n_v_heads][col in 0..d_state][row in 0..d_state]
//    so warp threads `row = 0..31` perform 100% coalesced 128-byte transactions!
// ============================================================================

// Step 4a: Causal Conv1d + SiLU + roll conv_hist over `batch` tokens in ONE GPU launch!
// grid = (ceil(qkv_dim / 256), 1, 1), block = (256, 1, 1)
extern "C" __global__ void deltanet_conv1d_silu(
    const float* __restrict__ qkv_gate, // [batch, qkv_gate_stride]
    const float* __restrict__ conv1d_w, // [qkv_dim * conv_k]
    float* __restrict__ conv_hist,      // [(conv_k - 1) * qkv_dim]
    float* __restrict__ conv_out,       // [batch, qkv_dim]
    int qkv_dim,
    int qkv_gate_stride,
    int conv_k,
    int batch
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= qkv_dim) return;
    int hist_frames = conv_k - 1;
    int w_base = c * conv_k;

    // Load conv weights and rolling history into registers (conv_k <= 4 -> 3 hist floats!)
    float w0 = (conv_k > 0) ? __ldg(conv1d_w + w_base + 0) : 0.0f;
    float w1 = (conv_k > 1) ? __ldg(conv1d_w + w_base + 1) : 0.0f;
    float w2 = (conv_k > 2) ? __ldg(conv1d_w + w_base + 2) : 0.0f;
    float w3 = (conv_k > 3) ? __ldg(conv1d_w + w_base + 3) : 0.0f;

    float h0 = (hist_frames > 0) ? conv_hist[c] : 0.0f;
    float h1 = (hist_frames > 1) ? conv_hist[static_cast<size_t>(qkv_dim) + c] : 0.0f;
    float h2 = (hist_frames > 2) ? conv_hist[static_cast<size_t>(2 * qkv_dim) + c] : 0.0f;

    for (int t = 0; t < batch; ++t) {
        float cur = qkv_gate[static_cast<size_t>(t) * qkv_gate_stride + c];
        float acc = 0.0f;
        if (conv_k == 4) {
            acc = fmaf(h0, w0, fmaf(h1, w1, fmaf(h2, w2, cur * w3)));
            h0 = h1;
            h1 = h2;
            h2 = cur;
        } else {
            // Generic fallback for other conv_k
            for (int f = 0; f < hist_frames; ++f) {
                acc = fmaf(conv_hist[static_cast<size_t>(f) * qkv_dim + c], conv1d_w[w_base + f], acc);
            }
            acc = fmaf(cur, conv1d_w[w_base + hist_frames], acc);
            for (int f = 0; f + 1 < hist_frames; ++f) {
                conv_hist[static_cast<size_t>(f) * qkv_dim + c] =
                    conv_hist[static_cast<size_t>(f + 1) * qkv_dim + c];
            }
            if (hist_frames > 0) {
                conv_hist[static_cast<size_t>(hist_frames - 1) * qkv_dim + c] = cur;
            }
        }
        conv_out[static_cast<size_t>(t) * qkv_dim + c] = d_silu(acc);
    }

    if (conv_k == 4) {
        conv_hist[c] = h0;
        conv_hist[static_cast<size_t>(qkv_dim) + c] = h1;
        conv_hist[static_cast<size_t>(2 * qkv_dim) + c] = h2;
    }
}

// Step 4b: L2-normalize Q (scaled by 1/sqrt(d_state)) and K per K-head across all `batch` tokens
// grid = (2 * n_k_heads, batch, 1), block = (128, 1, 1)
extern "C" __global__ void deltanet_l2norm_qk(
    float* __restrict__ conv_out, // [batch, qkv_dim]
    int qkv_dim,
    int n_k_heads,
    int d_state,
    float eps
) {
    int b = blockIdx.x;
    int t = blockIdx.y;
    bool is_q = (b < n_k_heads);
    int kh = is_q ? b : (b - n_k_heads);
    int qk_dim = n_k_heads * d_state;
    float* ptr = conv_out + static_cast<size_t>(t) * qkv_dim + (is_q ? 0 : qk_dim) + static_cast<size_t>(kh) * d_state;

    float ss = 0.0f;
    for (int i = threadIdx.x; i < d_state; i += blockDim.x) {
        float v = ptr[i];
        ss = fmaf(v, v, ss);
    }
    ss = warp_reduce_sum(ss);
    __shared__ float smem[4];
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    if (lane == 0) smem[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) {
            float scale = is_q ? rsqrtf(static_cast<float>(d_state)) : 1.0f;
            smem[0] = scale * rsqrtf(v + eps);
        }
    }
    __syncthreads();
    float inv = smem[0];
    for (int i = threadIdx.x; i < d_state; i += blockDim.x) {
        ptr[i] *= inv;
    }
}

// Step 4c: Coalesced Gated Delta Rule + Gated RMSNorm over `batch` tokens in ONE GPU launch!
// grid = (n_v_heads, 1, 1), block = (d_state, 1, 1)
extern "C" __global__ void deltanet_recurrence(
    const float* __restrict__ conv_out,   // [batch, qkv_dim]
    const float* __restrict__ qkv_gate,   // [batch, qkv_gate_stride] (z_gate at +qkv_dim)
    const float* __restrict__ ba,         // [batch, 2 * n_v_heads]
    const float* __restrict__ ssm_a,      // [n_v_heads]
    const float* __restrict__ dt_bias,    // [n_v_heads]
    const float* __restrict__ ssm_norm,   // [d_state]
    float* __restrict__ state_colmajor,   // [n_v_heads][d_state col][d_state row]
    float* __restrict__ out,              // [batch, n_v_heads * d_state]
    int qkv_dim,
    int qkv_gate_stride,
    int n_k_heads,
    int n_v_heads,
    int d_state,
    int batch,
    float eps
) {
    int vh = blockIdx.x;
    int row = threadIdx.x;
    if (row >= d_state) return;

    int kh = vh % n_k_heads;
    int qk_dim = n_k_heads * d_state;
    int inner_size = n_v_heads * d_state;
    float a_val = __ldg(ssm_a + vh);
    float dt_b  = __ldg(dt_bias + vh);
    float norm_w = __ldg(ssm_norm + row);

    __shared__ float smem_q[256];
    __shared__ float smem_k[256];
    __shared__ float smem_red[8];

    size_t s_stride = static_cast<size_t>(d_state) * d_state;
    float* s_head = state_colmajor + static_cast<size_t>(vh) * s_stride;
    int wid = row >> 5;
    int lane = row & 31;

    for (int t = 0; t < batch; ++t) {
        const float* co_t = conv_out + static_cast<size_t>(t) * qkv_dim;
        const float* ba_t = ba + static_cast<size_t>(t) * (2 * n_v_heads);
        const float* z_t  = qkv_gate + static_cast<size_t>(t) * qkv_gate_stride + qkv_dim;
        float* out_t      = out + static_cast<size_t>(t) * inner_size;

        smem_q[row] = co_t[static_cast<size_t>(kh) * d_state + row];
        smem_k[row] = co_t[static_cast<size_t>(qk_dim + kh * d_state) + row];
        __syncthreads();

        float beta  = d_sigmoid(ba_t[vh]);
        float alpha = ba_t[n_v_heads + vh];
        float decay = expf(a_val * d_softplus(alpha + dt_b));
        float v_val = co_t[static_cast<size_t>(2 * qk_dim + vh * d_state) + row];

        float v_pred = 0.0f;
        for (int col = 0; col < d_state; ++col) {
            size_t idx = static_cast<size_t>(col) * d_state + row;
            v_pred = fmaf(s_head[idx] * decay, smem_k[col], v_pred);
        }

        float delta = (v_val - v_pred) * beta;

        float out_val = 0.0f;
        for (int col = 0; col < d_state; ++col) {
            size_t idx = static_cast<size_t>(col) * d_state + row;
            float updated = fmaf(delta, smem_k[col], s_head[idx] * decay);
            s_head[idx] = updated;
            out_val = fmaf(updated, smem_q[col], out_val);
        }

        float ss = warp_reduce_sum(out_val * out_val);
        if (lane == 0) smem_red[wid] = ss;
        __syncthreads();
        if (wid == 0) {
            float v = (lane < ((d_state + 31) >> 5)) ? smem_red[lane] : 0.0f;
            v = warp_reduce_sum(v);
            if (lane == 0) smem_red[0] = rsqrtf(v / static_cast<float>(d_state) + eps);
        }
        __syncthreads();
        float inv_rms = smem_red[0];
        float z = z_t[static_cast<size_t>(vh) * d_state + row];
        out_t[static_cast<size_t>(vh) * d_state + row] = out_val * inv_rms * norm_w * d_silu(z);
        __syncthreads();
    }
}
