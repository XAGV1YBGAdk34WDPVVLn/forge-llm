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
#include <mma.h>
#include <math.h>
#include <stdint.h>

__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xFFFFFFFFu, val, offset);
    }
    return val;
}

__device__ __forceinline__ int warp_reduce_sum_i32(int val) {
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

__device__ __forceinline__ float load_f16_aligned2(const uint8_t* p) {
    uint16_t bits = __ldg(reinterpret_cast<const uint16_t*>(p));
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
        if ((cols & 3) == 0) {
            int n4 = cols >> 2;
            const float4* w4 = reinterpret_cast<const float4*>(w_row);
            const float4* x4 = reinterpret_cast<const float4*>(x0);
            for (int i = lane; i < n4; i += 32) {
                float4 wv = __ldg(w4 + i);
                float4 xv = __ldg(x4 + i);
                s0 = fmaf(wv.x, xv.x, fmaf(wv.y, xv.y, fmaf(wv.z, xv.z, fmaf(wv.w, xv.w, s0))));
            }
        } else {
            for (int i = lane; i < cols; i += 32) {
                s0 = fmaf(__ldg(w_row + i), __ldg(x0 + i), s0);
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

// Vectorized 128-byte coalesced Q4_K kernel:
// Maps 32 warp lanes directly to the 32 uint32_t words of each 128-byte `qs` block
// (g = lane >> 3 in 0..4, sub = lane & 7 in 0..8) with float4 (LDG.E.128) input loads!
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
    int g   = lane >> 3; // 0..3
    int sub = lane & 7;  // 0..7 (4 consecutive bytes = 8 nibbles)
    int nb  = cols >> 8;
    size_t row_bytes = static_cast<size_t>(nb) * 144;
    const uint8_t* w_row = w + static_cast<size_t>(row) * row_bytes;
    int x_lo_off = (g * 64 + sub * 4) >> 2;
    int x_hi_off = x_lo_off + 8;

    if (nt == 1) {
        const float4* x0_4 = reinterpret_cast<const float4*>(x + static_cast<size_t>(t0) * cols);
        float s0 = 0.0f;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = w_row + static_cast<size_t>(b) * 144;
            uint32_t d_pair = __ldg(reinterpret_cast<const uint32_t*>(blk));
            float d    = __half2float(__ushort_as_half(static_cast<uint16_t>(d_pair & 0xFFFFu)));
            float dmin = __half2float(__ushort_as_half(static_cast<uint16_t>(d_pair >> 16)));

            uint8_t sc1, m1, sc2, m2;
            get_scale_min_k4(g * 2,     blk + 4, sc1, m1);
            get_scale_min_k4(g * 2 + 1, blk + 4, sc2, m2);
            float d1 = d * static_cast<float>(sc1);
            float min1 = dmin * static_cast<float>(m1);
            float d2 = d * static_cast<float>(sc2);
            float min2 = dmin * static_cast<float>(m2);

            // Single 128-byte coalesced warp transaction across all 32 lanes!
            uint32_t q4 = __ldg(reinterpret_cast<const uint32_t*>(blk + 16) + lane);
            float ql0 = static_cast<float>(q4 & 0x0Fu);
            float ql1 = static_cast<float>((q4 >> 8) & 0x0Fu);
            float ql2 = static_cast<float>((q4 >> 16) & 0x0Fu);
            float ql3 = static_cast<float>((q4 >> 24) & 0x0Fu);
            float qh0 = static_cast<float>((q4 >> 4) & 0x0Fu);
            float qh1 = static_cast<float>((q4 >> 12) & 0x0Fu);
            float qh2 = static_cast<float>((q4 >> 20) & 0x0Fu);
            float qh3 = static_cast<float>((q4 >> 28) & 0x0Fu);

            int b4 = b * 64;
            float4 xlo = __ldg(x0_4 + b4 + x_lo_off);
            float4 xhi = __ldg(x0_4 + b4 + x_hi_off);

            float dot_lo = fmaf(ql0, xlo.x, fmaf(ql1, xlo.y, fmaf(ql2, xlo.z, ql3 * xlo.w)));
            float sum_lo = (xlo.x + xlo.y) + (xlo.z + xlo.w);
            float dot_hi = fmaf(qh0, xhi.x, fmaf(qh1, xhi.y, fmaf(qh2, xhi.z, qh3 * xhi.w)));
            float sum_hi = (xhi.x + xhi.y) + (xhi.z + xhi.w);

            s0 = fmaf(d1, dot_lo, fmaf(-min1, sum_lo, fmaf(d2, dot_hi, fmaf(-min2, sum_hi, s0))));
        }
        s0 = warp_reduce_sum(s0);
        if (lane == 0) out[static_cast<size_t>(t0) * rows + row] = s0;
    } else {
        const float4* x0_4 = reinterpret_cast<const float4*>(x + static_cast<size_t>(t0) * cols);
        const float4* x1_4 = reinterpret_cast<const float4*>(x + static_cast<size_t>(t0 + 1) * cols);
        const float4* x2_4 = (nt > 2) ? reinterpret_cast<const float4*>(x + static_cast<size_t>(t0 + 2) * cols) : x0_4;
        const float4* x3_4 = (nt > 3) ? reinterpret_cast<const float4*>(x + static_cast<size_t>(t0 + 3) * cols) : x0_4;
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = w_row + static_cast<size_t>(b) * 144;
            uint32_t d_pair = __ldg(reinterpret_cast<const uint32_t*>(blk));
            float d    = __half2float(__ushort_as_half(static_cast<uint16_t>(d_pair & 0xFFFFu)));
            float dmin = __half2float(__ushort_as_half(static_cast<uint16_t>(d_pair >> 16)));

            uint8_t sc1, m1, sc2, m2;
            get_scale_min_k4(g * 2,     blk + 4, sc1, m1);
            get_scale_min_k4(g * 2 + 1, blk + 4, sc2, m2);
            float d1 = d * static_cast<float>(sc1);
            float min1 = dmin * static_cast<float>(m1);
            float d2 = d * static_cast<float>(sc2);
            float min2 = dmin * static_cast<float>(m2);

            uint32_t q4 = __ldg(reinterpret_cast<const uint32_t*>(blk + 16) + lane);
            float ql0 = static_cast<float>(q4 & 0x0Fu);
            float ql1 = static_cast<float>((q4 >> 8) & 0x0Fu);
            float ql2 = static_cast<float>((q4 >> 16) & 0x0Fu);
            float ql3 = static_cast<float>((q4 >> 24) & 0x0Fu);
            float qh0 = static_cast<float>((q4 >> 4) & 0x0Fu);
            float qh1 = static_cast<float>((q4 >> 12) & 0x0Fu);
            float qh2 = static_cast<float>((q4 >> 20) & 0x0Fu);
            float qh3 = static_cast<float>((q4 >> 28) & 0x0Fu);

            int b4 = b * 64;
            int idx_lo = b4 + x_lo_off;
            int idx_hi = b4 + x_hi_off;

            #define Q4K_ACC_TOK(S, X4) do { \
                float4 _lo = __ldg((X4) + idx_lo); \
                float4 _hi = __ldg((X4) + idx_hi); \
                float _dl = fmaf(ql0, _lo.x, fmaf(ql1, _lo.y, fmaf(ql2, _lo.z, ql3 * _lo.w))); \
                float _sl = (_lo.x + _lo.y) + (_lo.z + _lo.w); \
                float _dh = fmaf(qh0, _hi.x, fmaf(qh1, _hi.y, fmaf(qh2, _hi.z, qh3 * _hi.w))); \
                float _sh = (_hi.x + _hi.y) + (_hi.z + _hi.w); \
                (S) = fmaf(d1, _dl, fmaf(-min1, _sl, fmaf(d2, _dh, fmaf(-min2, _sh, (S))))); \
            } while (0)

            Q4K_ACC_TOK(s0, x0_4);
            Q4K_ACC_TOK(s1, x1_4);
            if (nt > 2) { Q4K_ACC_TOK(s2, x2_4); }
            if (nt > 3) { Q4K_ACC_TOK(s3, x3_4); }
            #undef Q4K_ACC_TOK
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

// Batched RoPE with YaRN NTK-by-parts scaling + Mistral-3 / Llama-4 dynamic Q temperature scaling:
// grid = (n_heads, batch, 1), block = (rot_dim/2, 1, 1)
extern "C" __global__ void rope_f32(
    float* __restrict__ vec,
    int n_heads,
    int head_dim,
    int rot_dim,
    int start_pos,
    float freq_base,
    int neox,
    float yarn_factor,
    int yarn_orig_ctx,
    float yarn_beta_fast,
    float yarn_beta_slow,
    float attn_temp_scale,
    const int* __restrict__ dev_rope_pos // optional device ptr for CUDA Graph decode (NULL -> use start_pos)
) {
    int h = blockIdx.x;
    int t = blockIdx.y;
    int i = threadIdx.x;
    int half = rot_dim >> 1;
    if (i >= half) return;

    int sp = (dev_rope_pos != nullptr) ? (*dev_rope_pos) : start_pos;
    float pos = static_cast<float>(sp + t);
    float inv_extrap = 1.0f / powf(freq_base, static_cast<float>(2 * i) / static_cast<float>(rot_dim));
    float freq = inv_extrap;
    if (yarn_factor > 1.0f && yarn_orig_ctx > 0) {
        float inv_interp = inv_extrap / yarn_factor;
        float two_pi = 6.28318530717958647692f;
        float denom = 2.0f * logf(freq_base);
        float orig = static_cast<float>(yarn_orig_ctx);
        float rd = static_cast<float>(rot_dim);
        float low = fmaxf(floorf(rd * logf(orig / (yarn_beta_fast * two_pi)) / denom), 0.0f);
        float high = fminf(ceilf(rd * logf(orig / (yarn_beta_slow * two_pi)) / denom), static_cast<float>(half - 1));
        float ramp = (static_cast<float>(i) - low) / fmaxf(high - low, 0.001f);
        ramp = fminf(fmaxf(ramp, 0.0f), 1.0f);
        freq = inv_interp * ramp + inv_extrap * (1.0f - ramp);
    }
    float q_scale = 1.0f;
    if (attn_temp_scale != 0.0f && yarn_orig_ctx > 0) {
        float bucket = floorf(pos / static_cast<float>(yarn_orig_ctx));
        q_scale = 1.0f + attn_temp_scale * logf(1.0f + bucket);
    }
    float angle = pos * freq;
    float sin_a, cos_a;
    sincosf(angle, &sin_a, &cos_a);
    sin_a *= q_scale;
    cos_a *= q_scale;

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
    if (q_scale != 1.0f && rot_dim < head_dim) {
        for (int d = rot_dim + i; d < head_dim; d += half) {
            vec[base + d] *= q_scale;
        }
    }
}

// ============================================================================
// 3. Hadamard-Rotated Q8_0 KV Cache + Tiled FlashAttention (+ Optional Gate)
//    - Orthogonal Walsh-Hadamard rotation spreads activation outliers evenly
//      across channels so int8 KV quantization preserves exact dot products!
//    - 4x smaller KV VRAM vs F32 (2x smaller than FP16) + faster long-context!
// ============================================================================

// In-place normalized Walsh-Hadamard transform over shared memory `buf[0..n]` (power-of-2 n <= 256).
// Uses only additions/subtractions; H is symmetric & self-inverse (H^2 = I).
__device__ __forceinline__ void hadamard_shared(float* smem, int n) {
    if (n <= 1 || (n & (n - 1)) != 0) return;
    int tid = threadIdx.x;
    for (int stride = 1; stride < n; stride <<= 1) {
        for (int idx = tid; idx < (n >> 1); idx += blockDim.x) {
            int group = idx / stride;
            int offset = idx % stride;
            int i0 = group * (stride << 1) + offset;
            int i1 = i0 + stride;
            float a = smem[i0];
            float b = smem[i1];
            smem[i0] = a + b;
            smem[i1] = a - b;
        }
        __syncthreads();
    }
    float inv_sqrt = rsqrtf(static_cast<float>(n));
    for (int i = tid; i < n; i += blockDim.x) {
        smem[i] *= inv_sqrt;
    }
    __syncthreads();
}

// Warp-only normalized Walsh-Hadamard transform over `smem[0..n]` (n <= 256, power of 2, 32 lanes).
__device__ __forceinline__ void hadamard_warp(float* smem, int n, int lane) {
    if (n <= 1 || (n & (n - 1)) != 0) return;
    for (int stride = 1; stride < n; stride <<= 1) {
        for (int idx = lane; idx < (n >> 1); idx += 32) {
            int group = idx / stride;
            int offset = idx % stride;
            int i0 = group * (stride << 1) + offset;
            int i1 = i0 + stride;
            float a = smem[i0];
            float b = smem[i1];
            smem[i0] = a + b;
            smem[i1] = a - b;
        }
        __syncwarp();
    }
    float inv_sqrt = rsqrtf(static_cast<float>(n));
    for (int i = lane; i < n; i += 32) {
        smem[i] *= inv_sqrt;
    }
    __syncwarp();
}

// Tiled Multi-Query Causal FlashAttention over Hadamard-Q8_0 KV Cache (`batch >= 8`):
//   8 warps/block = 8 query tokens share ONE cooperatively-loaded TILE_K=64 K/V tile in SMEM!
//   -> 8x less KV VRAM bandwidth, coalesced int32 KV loads, hardware __dp4a Q.K, SMEM V!
// grid = (n_heads, ceil(batch / 8), 1), block = (32, 8, 1)
extern "C" __global__ void attn_gqa_q8_prefill(
    const float* __restrict__ q,
    const int8_t* __restrict__ k_cache,
    const float* __restrict__ k_scale,
    const int8_t* __restrict__ v_cache,
    const float* __restrict__ v_scale,
    const float* __restrict__ q_gate, // NULL if not gated
    float* __restrict__ out,
    int n_heads,
    int n_kv_heads,
    int head_dim,
    int start_pos,
    int batch
) {
    constexpr int TILE_K = 64;
    int h    = blockIdx.x;
    int t0   = blockIdx.y * 8;
    int lane = threadIdx.x; // 0..31
    int wid  = threadIdx.y; // 0..7 (1 warp = 1 query token)
    int tid  = wid * 32 + lane;
    int t    = t0 + wid;
    bool active = (t < batch);

    int kv_dim = n_kv_heads * head_dim;
    int kv_h   = h / (n_heads / n_kv_heads);
    int q_dim  = n_heads * head_dim;
    float inv_sqrt_hd = rsqrtf(static_cast<float>(head_dim));
    int q_words = head_dim >> 2; // 32 for hd=128, 64 for hd=256

    __shared__ union {
        float q_buf[8][256];
        struct {
            int8_t k[TILE_K][256];
            int8_t v[TILE_K][256];
        } kv;
    } smem;
    __shared__ float smem_ks[TILE_K];
    __shared__ float smem_vs[TILE_K];
    __shared__ float smem_scores[8][TILE_K];

    // Phase 1: Each warp loads, Hadamard-rotates, and Q8-quantizes its query into registers!
    int32_t q_reg0 = 0, q_reg1 = 0;
    float qk_scale = 0.0f;
    if (active) {
        const float* q_head = q + static_cast<size_t>(t) * q_dim + static_cast<size_t>(h) * head_dim;
        for (int i = lane; i < head_dim; i += 32) {
            smem.q_buf[wid][i] = q_head[i];
        }
        __syncwarp();
        hadamard_warp(smem.q_buf[wid], head_dim, lane);

        float qmax = 0.0f;
        for (int i = lane; i < head_dim; i += 32) {
            qmax = fmaxf(qmax, fabsf(smem.q_buf[wid][i]));
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            qmax = fmaxf(qmax, __shfl_xor_sync(0xFFFFFFFFu, qmax, off));
        }
        float qs = qmax / 127.0f;
        float inv_qs = (qs > 0.0f) ? (1.0f / qs) : 0.0f;
        qk_scale = qs * inv_sqrt_hd;

        auto pack4 = [&](int w) -> int32_t {
            int b0 = max(-127, min(127, __float2int_rn(smem.q_buf[wid][w * 4 + 0] * inv_qs)));
            int b1 = max(-127, min(127, __float2int_rn(smem.q_buf[wid][w * 4 + 1] * inv_qs)));
            int b2 = max(-127, min(127, __float2int_rn(smem.q_buf[wid][w * 4 + 2] * inv_qs)));
            int b3 = max(-127, min(127, __float2int_rn(smem.q_buf[wid][w * 4 + 3] * inv_qs)));
            return static_cast<int32_t>(
                (static_cast<uint32_t>(b0) & 0xFFu)
                | ((static_cast<uint32_t>(b1) & 0xFFu) << 8)
                | ((static_cast<uint32_t>(b2) & 0xFFu) << 16)
                | ((static_cast<uint32_t>(b3) & 0xFFu) << 24)
            );
        };
        if (lane < q_words) q_reg0 = pack4(lane);
        if (lane + 32 < q_words) q_reg1 = pack4(lane + 32);
    }
    __syncthreads();

    // Up to 8 output elements per lane (covers head_dim <= 256!)
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    int n_d_iters = (head_dim + 31) >> 5; // 4 for hd=128, 8 for hd=256
    float m_prev = -INFINITY;
    float l_prev = 0.0f;

    int max_t = min(batch - 1, t0 + 7);
    int max_seq_blk = start_pos + max_t + 1;
    int my_seq_len = active ? (start_pos + t + 1) : 0;

    // Phase 2: Stream K/V tiles into SMEM ONCE for all 8 queries!
    for (int base = 0; base < max_seq_blk; base += TILE_K) {
        int tile_len = min(TILE_K, max_seq_blk - base);

        // Coalesced int32_t cooperative load of K and V into SMEM
        int total_words = tile_len * q_words;
        for (int idx = tid; idx < total_words; idx += 256) {
            int k_i = idx / q_words;
            int w_i = idx - k_i * q_words;
            int tp = base + k_i;
            size_t off = static_cast<size_t>(tp) * kv_dim + static_cast<size_t>(kv_h) * head_dim;
            reinterpret_cast<int32_t*>(smem.kv.k[k_i])[w_i] =
                __ldg(reinterpret_cast<const int32_t*>(k_cache + off) + w_i);
            reinterpret_cast<int32_t*>(smem.kv.v[k_i])[w_i] =
                __ldg(reinterpret_cast<const int32_t*>(v_cache + off) + w_i);
        }
        if (tid < tile_len) {
            size_t sc_off = static_cast<size_t>(base + tid) * n_kv_heads + static_cast<size_t>(kv_h);
            smem_ks[tid] = __ldg(k_scale + sc_off);
            smem_vs[tid] = __ldg(v_scale + sc_off);
        }
        __syncthreads();

        int causal_len = min(tile_len, max(0, my_seq_len - base));
        if (causal_len > 0) {
            // 1. Hardware __dp4a Q.K from SMEM (0 VRAM reads!)
            for (int k = 0; k < causal_len; ++k) {
                const int32_t* k4 = reinterpret_cast<const int32_t*>(smem.kv.k[k]);
                int dot_i = 0;
                if (q_words == 32) {
                    dot_i = __dp4a(q_reg0, k4[lane], 0);
                } else if (q_words == 64) {
                    dot_i = __dp4a(q_reg0, k4[lane], 0);
                    dot_i = __dp4a(q_reg1, k4[lane + 32], dot_i);
                } else if (lane < q_words) {
                    dot_i = __dp4a(q_reg0, k4[lane], 0);
                }
                dot_i = warp_reduce_sum_i32(dot_i);
                if (lane == 0) {
                    smem_scores[wid][k] = static_cast<float>(dot_i) * smem_ks[k] * qk_scale;
                }
            }
            __syncwarp();

            // 2. Warp-only online softmax over causal_len <= 64
            float s0 = (lane < causal_len) ? smem_scores[wid][lane] : -INFINITY;
            float s1 = (lane + 32 < causal_len) ? smem_scores[wid][lane + 32] : -INFINITY;
            float tmax = fmaxf(s0, s1);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, off));
            }
            float m_new = fmaxf(m_prev, tmax);
            float rescale = (m_prev == -INFINITY) ? 0.0f : expf(m_prev - m_new);

            float p0 = (lane < causal_len) ? expf(s0 - m_new) : 0.0f;
            float p1 = (lane + 32 < causal_len) ? expf(s1 - m_new) : 0.0f;
            if (lane < causal_len) smem_scores[wid][lane] = p0 * smem_vs[lane];
            if (lane + 32 < causal_len) smem_scores[wid][lane + 32] = p1 * smem_vs[lane + 32];
            float tsum = p0 + p1;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                tsum += __shfl_xor_sync(0xFFFFFFFFu, tsum, off);
            }
            __syncwarp();

            // 3. Accumulate V from SMEM (0 VRAM reads!)
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                if (j < n_d_iters) acc[j] *= rescale;
            }
            if (n_d_iters == 4) {
                float a0 = acc[0], a1 = acc[1], a2 = acc[2], a3 = acc[3];
                for (int k = 0; k < causal_len; ++k) {
                    float pv = smem_scores[wid][k];
                    const int8_t* vk = smem.kv.v[k];
                    a0 = fmaf(pv, static_cast<float>(vk[lane + 0]), a0);
                    a1 = fmaf(pv, static_cast<float>(vk[lane + 32]), a1);
                    a2 = fmaf(pv, static_cast<float>(vk[lane + 64]), a2);
                    a3 = fmaf(pv, static_cast<float>(vk[lane + 96]), a3);
                }
                acc[0] = a0; acc[1] = a1; acc[2] = a2; acc[3] = a3;
            } else {
                for (int k = 0; k < causal_len; ++k) {
                    float pv = smem_scores[wid][k];
                    const int8_t* vk = smem.kv.v[k];
                    for (int j = 0; j < n_d_iters; ++j) {
                        int d = j * 32 + lane;
                        if (d < head_dim) {
                            acc[j] = fmaf(pv, static_cast<float>(vk[d]), acc[j]);
                        }
                    }
                }
            }
            m_prev = m_new;
            l_prev = l_prev * rescale + tsum;
        }
        __syncthreads();
    }

    // Phase 3: Inverse Hadamard + optional gate + write output
    if (active) {
        float inv_l = (l_prev > 0.0f) ? (1.0f / l_prev) : 0.0f;
        for (int j = 0; j < n_d_iters; ++j) {
            int d = j * 32 + lane;
            if (d < head_dim) smem.q_buf[wid][d] = acc[j] * inv_l;
        }
        __syncwarp();
        hadamard_warp(smem.q_buf[wid], head_dim, lane);

        float* out_head = out + static_cast<size_t>(t) * q_dim + static_cast<size_t>(h) * head_dim;
        const float* gate_head = q_gate ? (q_gate + static_cast<size_t>(t) * q_dim + static_cast<size_t>(h) * head_dim) : nullptr;
        for (int i = lane; i < head_dim; i += 32) {
            float v = smem.q_buf[wid][i];
            if (gate_head != nullptr) v *= d_sigmoid(gate_head[i]);
            out_head[i] = v;
        }
    }
}

__device__ __forceinline__ void mma_m16n8k16_f32_f16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

__device__ __forceinline__ uint32_t pack_f32_to_h2(float a, float b) {
    half2 h = __floats2half2_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&h);
}

// FlashAttention-2 Tensor Core Causal GQA over Hadamard-Q8_0 KV Cache (`head_dim == 128`, `batch >= 16`):
//   4 warps/block = 64 query tokens share TILE_K=32 K/V tiles in SMEM!
//   Uses native `mma.sync.aligned.m16n8k16` for BOTH `Q @ K^T` and `P @ V`, with 100% register-resident
//   online softmax (zero SMEM round-trip for S, P, or O!).
// grid = (n_heads, ceil(batch / 64), 1), block = (128, 1, 1)
extern "C" __global__ void attn_gqa_q8_fa2_hd128(
    const float* __restrict__ q,
    const int8_t* __restrict__ k_cache,
    const float* __restrict__ k_scale,
    const int8_t* __restrict__ v_cache,
    const float* __restrict__ v_scale,
    const float* __restrict__ q_gate, // NULL if not gated
    float* __restrict__ out,
    int n_heads,
    int n_kv_heads,
    int start_pos,
    int batch
) {
    constexpr int HD = 128;
    constexpr int BQ = 64;
    constexpr int TK = 32;
    constexpr int Q_PAD = 136; // 128 + 8 halfs -> 272B (16B aligned)
    constexpr int V_PAD = 40;  // 32 + 8 halfs -> 80B (bank-conflict-free)

    int h    = blockIdx.x;
    int t0   = blockIdx.y * BQ;
    int tid  = threadIdx.x; // 0..127
    int wid  = tid >> 5;    // 0..3 (each warp owns 16 queries!)
    int lane = tid & 31;
    int g    = lane >> 2;   // 0..7 (MMA row within 8)
    int t2   = (lane & 3) * 2; // 0, 2, 4, 6 (MMA col pair)

    int kv_dim = n_kv_heads * HD;
    int kv_h   = h / (n_heads / n_kv_heads);
    int q_dim  = n_heads * HD;
    float inv_sqrt_hd = rsqrtf(static_cast<float>(HD));

    __shared__ half smem_q[BQ][Q_PAD];
    __shared__ union {
        half k[TK][Q_PAD];      // [32, 136] = 8704 B
        half vt[HD][V_PAD];     // [128, 40] = 10240 B
        float rot[4][HD];       // [4, 128]  = 2048 B (1 row/warp for Hadamard)
    } smem_kv;
    __shared__ float smem_vs[TK];

    // Phase 1: Hadamard-rotate each warp's 16 queries and store into smem_q as FP16!
    int w_t0 = t0 + wid * 16;
    for (int r = 0; r < 16; ++r) {
        int gt = w_t0 + r;
        if (gt < batch) {
            const float* q_head = q + static_cast<size_t>(gt) * q_dim + static_cast<size_t>(h) * HD;
            #pragma unroll
            for (int i = lane; i < HD; i += 32) {
                smem_kv.rot[wid][i] = q_head[i];
            }
            __syncwarp();
            hadamard_warp(smem_kv.rot[wid], HD, lane);
            #pragma unroll
            for (int i = lane; i < HD; i += 32) {
                smem_q[wid * 16 + r][i] = __float2half(smem_kv.rot[wid][i]);
            }
        } else {
            #pragma unroll
            for (int i = lane; i < HD; i += 32) {
                smem_q[wid * 16 + r][i] = __float2half(0.0f);
            }
        }
        __syncwarp();
    }
    __syncthreads();

    // Register-resident output accumulators: 16 tiles of m16n8 (= 128 dims) x 4 floats/tile
    float o[16][4];
    #pragma unroll
    for (int n = 0; n < 16; ++n) {
        o[n][0] = 0.0f; o[n][1] = 0.0f; o[n][2] = 0.0f; o[n][3] = 0.0f;
    }
    float m_lo = -INFINITY, l_lo = 0.0f;
    float m_hi = -INFINITY, l_hi = 0.0f;

    int pos_lo = start_pos + w_t0 + g;
    int pos_hi = start_pos + w_t0 + g + 8;
    int max_t_blk = min(batch - 1, t0 + BQ - 1);
    int max_seq_blk = start_pos + max_t_blk + 1;
    int warp_max_seq = start_pos + min(batch - 1, w_t0 + 15) + 1;

    // Phase 2: Stream K/V tiles of TK=32 into SMEM & run Tensor Core Q@K^T + P@V!
    for (int base = 0; base < max_seq_blk; base += TK) {
        int tile_len = min(TK, max_seq_blk - base);

        // 2a. Load & dequant K[tile_len, 128] -> smem_kv.k[32][136] (pre-scaled by ks * inv_sqrt_hd!)
        for (int idx = tid; idx < TK * HD; idx += 128) {
            int k_i = idx >> 7;
            int d_i = idx & 127;
            if (k_i < tile_len) {
                int tp = base + k_i;
                float ks = __ldg(k_scale + static_cast<size_t>(tp) * n_kv_heads + static_cast<size_t>(kv_h)) * inv_sqrt_hd;
                int8_t kv = __ldg(k_cache + static_cast<size_t>(tp) * kv_dim + static_cast<size_t>(kv_h) * HD + d_i);
                smem_kv.k[k_i][d_i] = __float2half(static_cast<float>(kv) * ks);
            } else {
                smem_kv.k[k_i][d_i] = __float2half(0.0f);
            }
        }
        if (tid < TK) {
            smem_vs[tid] = (tid < tile_len)
                ? __ldg(v_scale + static_cast<size_t>(base + tid) * n_kv_heads + static_cast<size_t>(kv_h))
                : 0.0f;
        }
        __syncthreads();

        // 2b. Compute S[16, 32] = Q[16, 128] @ K[32, 128]^T via 4x8 = 32 mma_m16n8k16 ops!
        float s[4][4] = {{0}};
        bool warp_active = (w_t0 < batch) && (base < warp_max_seq);
        if (warp_active) {
            #pragma unroll
            for (int kk = 0; kk < HD; kk += 16) {
                uint32_t qa0 = *reinterpret_cast<const uint32_t*>(&smem_q[wid * 16 + g][kk + t2]);
                uint32_t qa1 = *reinterpret_cast<const uint32_t*>(&smem_q[wid * 16 + g + 8][kk + t2]);
                uint32_t qa2 = *reinterpret_cast<const uint32_t*>(&smem_q[wid * 16 + g][kk + t2 + 8]);
                uint32_t qa3 = *reinterpret_cast<const uint32_t*>(&smem_q[wid * 16 + g + 8][kk + t2 + 8]);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    uint32_t kb0 = *reinterpret_cast<const uint32_t*>(&smem_kv.k[j * 8 + g][kk + t2]);
                    uint32_t kb1 = *reinterpret_cast<const uint32_t*>(&smem_kv.k[j * 8 + g][kk + t2 + 8]);
                    mma_m16n8k16_f32_f16(s[j][0], s[j][1], s[j][2], s[j][3], qa0, qa1, qa2, qa3, kb0, kb1);
                }
            }
        }
        __syncthreads();

        // 2c. Load & transpose V[tile_len, 128] -> smem_kv.vt[128][40] (pre-scaled by v_scale!)
        for (int idx = tid; idx < TK * HD; idx += 128) {
            int k_i = idx >> 7;
            int d_i = idx & 127;
            if (k_i < tile_len) {
                int tp = base + k_i;
                int8_t vv = __ldg(v_cache + static_cast<size_t>(tp) * kv_dim + static_cast<size_t>(kv_h) * HD + d_i);
                smem_kv.vt[d_i][k_i] = __float2half(static_cast<float>(vv) * smem_vs[k_i]);
            } else {
                smem_kv.vt[d_i][k_i] = __float2half(0.0f);
            }
        }
        __syncthreads();

        // 2d. Causal mask + register-only online softmax + P @ V Tensor Core accumulate!
        if (warp_active) {
            float tmax_lo = -INFINITY;
            float tmax_hi = -INFINITY;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                int k0 = base + j * 8 + t2;
                int k1 = k0 + 1;
                if (k0 > pos_lo || k0 >= max_seq_blk) s[j][0] = -INFINITY;
                if (k1 > pos_lo || k1 >= max_seq_blk) s[j][1] = -INFINITY;
                if (k0 > pos_hi || k0 >= max_seq_blk) s[j][2] = -INFINITY;
                if (k1 > pos_hi || k1 >= max_seq_blk) s[j][3] = -INFINITY;
                tmax_lo = fmaxf(tmax_lo, fmaxf(s[j][0], s[j][1]));
                tmax_hi = fmaxf(tmax_hi, fmaxf(s[j][2], s[j][3]));
            }
            // Reduce across the 4 lanes sharing row g and row g+8
            tmax_lo = fmaxf(tmax_lo, __shfl_xor_sync(0xFFFFFFFFu, tmax_lo, 1));
            tmax_lo = fmaxf(tmax_lo, __shfl_xor_sync(0xFFFFFFFFu, tmax_lo, 2));
            tmax_hi = fmaxf(tmax_hi, __shfl_xor_sync(0xFFFFFFFFu, tmax_hi, 1));
            tmax_hi = fmaxf(tmax_hi, __shfl_xor_sync(0xFFFFFFFFu, tmax_hi, 2));

            float m_new_lo = fmaxf(m_lo, tmax_lo);
            float m_new_hi = fmaxf(m_hi, tmax_hi);
            float res_lo = (m_lo == -INFINITY) ? 0.0f : expf(m_lo - m_new_lo);
            float res_hi = (m_hi == -INFINITY) ? 0.0f : expf(m_hi - m_new_hi);

            float p[4][4];
            float tsum_lo = 0.0f, tsum_hi = 0.0f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                p[j][0] = (s[j][0] == -INFINITY) ? 0.0f : expf(s[j][0] - m_new_lo);
                p[j][1] = (s[j][1] == -INFINITY) ? 0.0f : expf(s[j][1] - m_new_lo);
                p[j][2] = (s[j][2] == -INFINITY) ? 0.0f : expf(s[j][2] - m_new_hi);
                p[j][3] = (s[j][3] == -INFINITY) ? 0.0f : expf(s[j][3] - m_new_hi);
                tsum_lo += p[j][0] + p[j][1];
                tsum_hi += p[j][2] + p[j][3];
            }
            tsum_lo += __shfl_xor_sync(0xFFFFFFFFu, tsum_lo, 1);
            tsum_lo += __shfl_xor_sync(0xFFFFFFFFu, tsum_lo, 2);
            tsum_hi += __shfl_xor_sync(0xFFFFFFFFu, tsum_hi, 1);
            tsum_hi += __shfl_xor_sync(0xFFFFFFFFu, tsum_hi, 2);

            // Rescale O accumulators directly in registers!
            #pragma unroll
            for (int n = 0; n < 16; ++n) {
                o[n][0] *= res_lo;
                o[n][1] *= res_lo;
                o[n][2] *= res_hi;
                o[n][3] *= res_hi;
            }
            m_lo = m_new_lo;
            l_lo = l_lo * res_lo + tsum_lo;
            m_hi = m_new_hi;
            l_hi = l_hi * res_hi + tsum_hi;

            // Pack P into m16n8k16 A-operand registers (ZERO SMEM, ZERO shuffles!)
            uint32_t pa0_0 = pack_f32_to_h2(p[0][0], p[0][1]);
            uint32_t pa0_1 = pack_f32_to_h2(p[0][2], p[0][3]);
            uint32_t pa0_2 = pack_f32_to_h2(p[1][0], p[1][1]);
            uint32_t pa0_3 = pack_f32_to_h2(p[1][2], p[1][3]);
            uint32_t pa1_0 = pack_f32_to_h2(p[2][0], p[2][1]);
            uint32_t pa1_1 = pack_f32_to_h2(p[2][2], p[2][3]);
            uint32_t pa1_2 = pack_f32_to_h2(p[3][0], p[3][1]);
            uint32_t pa1_3 = pack_f32_to_h2(p[3][2], p[3][3]);

            #pragma unroll
            for (int n = 0; n < 16; ++n) {
                uint32_t vb0_0 = *reinterpret_cast<const uint32_t*>(&smem_kv.vt[n * 8 + g][0 + t2]);
                uint32_t vb0_1 = *reinterpret_cast<const uint32_t*>(&smem_kv.vt[n * 8 + g][0 + t2 + 8]);
                mma_m16n8k16_f32_f16(o[n][0], o[n][1], o[n][2], o[n][3], pa0_0, pa0_1, pa0_2, pa0_3, vb0_0, vb0_1);
                uint32_t vb1_0 = *reinterpret_cast<const uint32_t*>(&smem_kv.vt[n * 8 + g][16 + t2]);
                uint32_t vb1_1 = *reinterpret_cast<const uint32_t*>(&smem_kv.vt[n * 8 + g][16 + t2 + 8]);
                mma_m16n8k16_f32_f16(o[n][0], o[n][1], o[n][2], o[n][3], pa1_0, pa1_1, pa1_2, pa1_3, vb1_0, vb1_1);
            }
        }
        __syncthreads();
    }

    // Phase 3: Normalize, inverse Hadamard per row, optional gate, and store!
    // Reuse smem_q (64 x 136 half = 17 KiB) as float[4][16][HD]? No, reuse smem_kv.rot[wid][HD] row-by-row!
    if (w_t0 >= batch) return;
    float inv_l_lo = (l_lo > 0.0f) ? (1.0f / l_lo) : 0.0f;
    float inv_l_hi = (l_hi > 0.0f) ? (1.0f / l_hi) : 0.0f;

    // Store warp's 16 rows into smem_q as float? Wait: smem_q is [64][136] half = 17408 B;
    // float[4][8][128] = 16384 B fits inside smem_q! Do low 8 rows, then high 8 rows!
    float* smem_o_f32 = reinterpret_cast<float*>(&smem_q[0][0]) + wid * (8 * HD);
    // Low 8 rows (g = 0..7)
    #pragma unroll
    for (int n = 0; n < 16; ++n) {
        smem_o_f32[g * HD + n * 8 + t2]     = o[n][0] * inv_l_lo;
        smem_o_f32[g * HD + n * 8 + t2 + 1] = o[n][1] * inv_l_lo;
    }
    __syncwarp();
    for (int r = 0; r < 8; ++r) {
        int gt = w_t0 + r;
        if (gt < batch) {
            float* row_ptr = smem_o_f32 + r * HD;
            hadamard_warp(row_ptr, HD, lane);
            float* out_head = out + static_cast<size_t>(gt) * q_dim + static_cast<size_t>(h) * HD;
            const float* gate_head = q_gate ? (q_gate + static_cast<size_t>(gt) * q_dim + static_cast<size_t>(h) * HD) : nullptr;
            #pragma unroll
            for (int i = lane; i < HD; i += 32) {
                float v = row_ptr[i];
                if (gate_head != nullptr) v *= d_sigmoid(gate_head[i]);
                out_head[i] = v;
            }
        }
        __syncwarp();
    }
    // High 8 rows (g + 8 = 8..15)
    #pragma unroll
    for (int n = 0; n < 16; ++n) {
        smem_o_f32[g * HD + n * 8 + t2]     = o[n][2] * inv_l_hi;
        smem_o_f32[g * HD + n * 8 + t2 + 1] = o[n][3] * inv_l_hi;
    }
    __syncwarp();
    for (int r = 0; r < 8; ++r) {
        int gt = w_t0 + 8 + r;
        if (gt < batch) {
            float* row_ptr = smem_o_f32 + r * HD;
            hadamard_warp(row_ptr, HD, lane);
            float* out_head = out + static_cast<size_t>(gt) * q_dim + static_cast<size_t>(h) * HD;
            const float* gate_head = q_gate ? (q_gate + static_cast<size_t>(gt) * q_dim + static_cast<size_t>(h) * HD) : nullptr;
            #pragma unroll
            for (int i = lane; i < HD; i += 32) {
                float v = row_ptr[i];
                if (gate_head != nullptr) v *= d_sigmoid(gate_head[i]);
                out_head[i] = v;
            }
        }
        __syncwarp();
    }
}

// Hadamard-rotate and quantize K & V into Q8_0 KV cache (int8 payload + f32 per-head scale).
// grid = (n_kv_heads, batch, 1), block = (128, 1, 1)
extern "C" __global__ void kv_cache_append_q8(
    const float* __restrict__ k_in,     // [batch, n_kv_heads * head_dim]
    const float* __restrict__ v_in,     // [batch, n_kv_heads * head_dim]
    int8_t* __restrict__ k_cache,       // [max_seq, n_kv_heads * head_dim]
    float* __restrict__ k_scale,        // [max_seq, n_kv_heads]
    int8_t* __restrict__ v_cache,       // [max_seq, n_kv_heads * head_dim]
    float* __restrict__ v_scale,        // [max_seq, n_kv_heads]
    int start_pos,
    int n_kv_heads,
    int head_dim,
    const int* __restrict__ dev_kv_pos  // optional device ptr for CUDA Graph decode
) {
    int kv_h = blockIdx.x;
    int t    = blockIdx.y;
    int sp   = (dev_kv_pos != nullptr) ? (*dev_kv_pos) : start_pos;
    int pos  = sp + t;
    int kv_dim = n_kv_heads * head_dim;
    int wid  = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;

    __shared__ float smem_k[256];
    __shared__ float smem_v[256];
    __shared__ float smem_red_k[4];
    __shared__ float smem_red_v[4];

    size_t src_off = static_cast<size_t>(t) * kv_dim + static_cast<size_t>(kv_h) * head_dim;
    for (int i = threadIdx.x; i < head_dim; i += blockDim.x) {
        smem_k[i] = k_in[src_off + i];
        smem_v[i] = v_in[src_off + i];
    }
    __syncthreads();

    // Orthogonal Walsh-Hadamard rotation on both K and V
    hadamard_shared(smem_k, head_dim);
    hadamard_shared(smem_v, head_dim);

    // Per-head absmax for K and V (separate shared arrays -> zero WAR race!)
    float kmax = 0.0f;
    float vmax = 0.0f;
    for (int i = threadIdx.x; i < head_dim; i += blockDim.x) {
        kmax = fmaxf(kmax, fabsf(smem_k[i]));
        vmax = fmaxf(vmax, fabsf(smem_v[i]));
    }
    kmax = warp_reduce_max(kmax);
    vmax = warp_reduce_max(vmax);
    if (lane == 0) {
        smem_red_k[wid] = kmax;
        smem_red_v[wid] = vmax;
    }
    __syncthreads();
    if (wid == 0) {
        float mk = (lane < 4) ? smem_red_k[lane] : 0.0f;
        float mv = (lane < 4) ? smem_red_v[lane] : 0.0f;
        mk = warp_reduce_max(mk);
        mv = warp_reduce_max(mv);
        if (lane == 0) {
            smem_red_k[0] = mk;
            smem_red_v[0] = mv;
        }
    }
    __syncthreads();
    float ks = smem_red_k[0] / 127.0f;
    float inv_ks = (ks > 0.0f) ? (1.0f / ks) : 0.0f;
    float vs = smem_red_v[0] / 127.0f;
    float inv_vs = (vs > 0.0f) ? (1.0f / vs) : 0.0f;

    size_t dst_off = static_cast<size_t>(pos) * kv_dim + static_cast<size_t>(kv_h) * head_dim;
    size_t sc_off  = static_cast<size_t>(pos) * n_kv_heads + static_cast<size_t>(kv_h);
    if (threadIdx.x == 0) {
        k_scale[sc_off] = ks;
        v_scale[sc_off] = vs;
    }
    for (int i = threadIdx.x; i < head_dim; i += blockDim.x) {
        int qk = __float2int_rn(smem_k[i] * inv_ks);
        int qv = __float2int_rn(smem_v[i] * inv_vs);
        k_cache[dst_off + i] = static_cast<int8_t>(max(-127, min(127, qk)));
        v_cache[dst_off + i] = static_cast<int8_t>(max(-127, min(127, qv)));
    }
}

// Causal GQA Attention over Hadamard-Rotated Q8_0 KV Cache with Tiled Online Softmax:
//   grid = (n_heads, batch, 1), block = (128, 1, 1) (4 warps/block)
//   Rotates Q once in shared memory, dots directly in rotated int8 space (zero per-token
//   inverse Hadamard!), then applies ONE inverse Hadamard to the final weighted V output!
extern "C" __global__ void attn_gqa_q8(
    const float* __restrict__ q,
    const int8_t* __restrict__ k_cache,
    const float* __restrict__ k_scale,
    const int8_t* __restrict__ v_cache,
    const float* __restrict__ v_scale,
    const float* __restrict__ q_gate, // NULL if not gated
    float* __restrict__ out,
    int n_heads,
    int n_kv_heads,
    int head_dim,
    int start_pos,
    const int* __restrict__ dev_kv_pos // optional device ptr for CUDA Graph decode
) {
    int h = blockIdx.x;
    int t = blockIdx.y;
    int sp = (dev_kv_pos != nullptr) ? (*dev_kv_pos) : start_pos;
    int pos = sp + t;
    int seq_len = pos + 1;
    int kv_dim = n_kv_heads * head_dim;
    int kv_h = h / (n_heads / n_kv_heads);
    int q_dim = n_heads * head_dim;
    float inv_sqrt_hd = rsqrtf(static_cast<float>(head_dim));

    constexpr int TILE_K = 256;
    __shared__ float smem_q[256];
    __shared__ int32_t smem_q4[64];
    __shared__ float smem_scores[TILE_K];
    __shared__ float smem_red_max[4];
    __shared__ float smem_red_sum[4];

    const float* q_head = q + static_cast<size_t>(t) * q_dim + static_cast<size_t>(h) * head_dim;
    for (int i = threadIdx.x; i < head_dim; i += blockDim.x) {
        smem_q[i] = q_head[i];
    }
    __syncthreads();

    // Rotate Q into Hadamard space ONCE per head, then quantize to packed int8x4 for hardware __dp4a!
    hadamard_shared(smem_q, head_dim);

    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;

    float qmax_l = 0.0f;
    for (int i = threadIdx.x; i < head_dim; i += blockDim.x) {
        qmax_l = fmaxf(qmax_l, fabsf(smem_q[i]));
    }
    qmax_l = warp_reduce_max(qmax_l);
    if (lane == 0) smem_red_max[wid] = qmax_l;
    __syncthreads();
    if (wid == 0) {
        float m = (lane < 4) ? smem_red_max[lane] : 0.0f;
        m = warp_reduce_max(m);
        if (lane == 0) smem_red_max[0] = m;
    }
    __syncthreads();
    float q_scale = smem_red_max[0] / 127.0f;
    float inv_qs = (q_scale > 0.0f) ? (1.0f / q_scale) : 0.0f;
    float qk_scale = q_scale * inv_sqrt_hd;
    int q_words = head_dim >> 2;
    for (int w = threadIdx.x; w < q_words; w += blockDim.x) {
        int b0 = max(-127, min(127, __float2int_rn(smem_q[w * 4 + 0] * inv_qs)));
        int b1 = max(-127, min(127, __float2int_rn(smem_q[w * 4 + 1] * inv_qs)));
        int b2 = max(-127, min(127, __float2int_rn(smem_q[w * 4 + 2] * inv_qs)));
        int b3 = max(-127, min(127, __float2int_rn(smem_q[w * 4 + 3] * inv_qs)));
        smem_q4[w] = static_cast<int32_t>(
            (static_cast<uint32_t>(b0) & 0xFFu)
            | ((static_cast<uint32_t>(b1) & 0xFFu) << 8)
            | ((static_cast<uint32_t>(b2) & 0xFFu) << 16)
            | ((static_cast<uint32_t>(b3) & 0xFFu) << 24)
        );
    }
    __syncthreads();
    int32_t q_reg0 = (lane < q_words) ? smem_q4[lane] : 0;
    int32_t q_reg1 = (lane + 32 < q_words) ? smem_q4[lane + 32] : 0;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    int d0 = threadIdx.x;
    int d1 = threadIdx.x + 128;

    float m_prev = -INFINITY;
    float l_prev = 0.0f;

    for (int base = 0; base < seq_len; base += TILE_K) {
        int tile_len = min(TILE_K, seq_len - base);

        // 1. 4 warps compute (int8(H q) . int8(H k)) via hardware __dp4a (1-2 loads per K token!)
        for (int k = wid; k < tile_len; k += 4) {
            int tp = base + k;
            const int32_t* k4 = reinterpret_cast<const int32_t*>(
                k_cache + static_cast<size_t>(tp) * kv_dim + static_cast<size_t>(kv_h) * head_dim
            );
            int dot_i = 0;
            if (q_words == 32) {
                dot_i = __dp4a(q_reg0, __ldg(k4 + lane), 0);
            } else if (q_words == 64) {
                dot_i = __dp4a(q_reg0, __ldg(k4 + lane), 0);
                dot_i = __dp4a(q_reg1, __ldg(k4 + lane + 32), dot_i);
            } else {
                for (int w = lane; w < q_words; w += 32) {
                    dot_i = __dp4a(smem_q4[w], __ldg(k4 + w), dot_i);
                }
            }
            dot_i = warp_reduce_sum_i32(dot_i);
            if (lane == 0) {
                float ks = k_scale[static_cast<size_t>(tp) * n_kv_heads + static_cast<size_t>(kv_h)];
                smem_scores[k] = static_cast<float>(dot_i) * ks * qk_scale;
            }
        }
        __syncthreads();

        // 2. Tile max (dedicated smem_red_max -> zero WAR race!)
        float local_max = -INFINITY;
        for (int k = threadIdx.x; k < tile_len; k += blockDim.x) {
            local_max = fmaxf(local_max, smem_scores[k]);
        }
        local_max = warp_reduce_max(local_max);
        if (lane == 0) smem_red_max[wid] = local_max;
        __syncthreads();
        if (wid == 0) {
            float m = (lane < 4) ? smem_red_max[lane] : -INFINITY;
            m = warp_reduce_max(m);
            if (lane == 0) smem_red_max[0] = m;
        }
        __syncthreads();
        float tile_max = smem_red_max[0];
        float m_new = fmaxf(m_prev, tile_max);
        float rescale = (m_prev == -INFINITY) ? 0.0f : expf(m_prev - m_new);

        // 3. Exponentiate tile scores & sum (dedicated smem_red_sum -> zero WAR race!)
        float local_sum = 0.0f;
        for (int k = threadIdx.x; k < tile_len; k += blockDim.x) {
            float p = expf(smem_scores[k] - m_new);
            local_sum += p;
            int tp = base + k;
            float vs = v_scale[static_cast<size_t>(tp) * n_kv_heads + static_cast<size_t>(kv_h)];
            smem_scores[k] = p * vs;
        }
        local_sum = warp_reduce_sum(local_sum);
        if (lane == 0) smem_red_sum[wid] = local_sum;
        __syncthreads();
        if (wid == 0) {
            float s = (lane < 4) ? smem_red_sum[lane] : 0.0f;
            s = warp_reduce_sum(s);
            if (lane == 0) smem_red_sum[0] = s;
        }
        __syncthreads();
        float tile_sum = smem_red_sum[0];

        // 4. Online accumulate V in rotated int8 space (1 byte/elem = 4x less VRAM traffic!)
        acc0 *= rescale;
        acc1 *= rescale;
        if (d0 < head_dim) {
            for (int k = 0; k < tile_len; ++k) {
                float pv = smem_scores[k];
                size_t v_base = static_cast<size_t>(base + k) * kv_dim + static_cast<size_t>(kv_h) * head_dim;
                acc0 = fmaf(pv, static_cast<float>(v_cache[v_base + d0]), acc0);
                if (d1 < head_dim) {
                    acc1 = fmaf(pv, static_cast<float>(v_cache[v_base + d1]), acc1);
                }
            }
        }
        m_prev = m_new;
        l_prev = l_prev * rescale + tile_sum;
        __syncthreads();
    }

    // Reuse smem_q to perform ONE inverse Hadamard transform on the final weighted V output!
    float inv_l = (l_prev > 0.0f) ? (1.0f / l_prev) : 0.0f;
    if (d0 < head_dim) smem_q[d0] = acc0 * inv_l;
    if (d1 < head_dim) smem_q[d1] = acc1 * inv_l;
    __syncthreads();
    hadamard_shared(smem_q, head_dim);

    float* out_head = out + static_cast<size_t>(t) * q_dim + static_cast<size_t>(h) * head_dim;
    const float* gate_head = q_gate ? (q_gate + static_cast<size_t>(t) * q_dim + static_cast<size_t>(h) * head_dim) : nullptr;
    if (d0 < head_dim) {
        float v0 = smem_q[d0];
        if (gate_head != nullptr) v0 *= d_sigmoid(gate_head[d0]);
        out_head[d0] = v0;
    }
    if (d1 < head_dim) {
        float v1 = smem_q[d1];
        if (gate_head != nullptr) v1 *= d_sigmoid(gate_head[d1]);
        out_head[d1] = v1;
    }
}

// ============================================================================
// 3b. ForgeStream SnapKV / Attention-Sink KV Importance Scoring & Compaction
//     Zero overhead on normal decode: `kv_score_attn_q8` runs ONLY during the
//     short observation window right before KV eviction, and `kv_compact_gather_q8`
//     compacts Hadamard-Q8_0 KV slots in <0.2ms per attention layer in VRAM!
// ============================================================================

// Two-pass exact normalized attention-mass accumulation into `imp_out[0..seq_len]`.
// grid = (n_heads, batch, 1), block = (128, 1, 1) (4 warps/block)
extern "C" __global__ void kv_score_attn_q8(
    const float* __restrict__ q,
    const int8_t* __restrict__ k_cache,
    const float* __restrict__ k_scale,
    float* __restrict__ imp_out,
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
    __shared__ float smem_red_max[4];
    __shared__ float smem_red_sum[4];

    const float* q_head = q + static_cast<size_t>(t) * q_dim + static_cast<size_t>(h) * head_dim;
    for (int i = threadIdx.x; i < head_dim; i += blockDim.x) {
        smem_q[i] = q_head[i];
    }
    __syncthreads();
    hadamard_shared(smem_q, head_dim);

    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;

    // Pass 1: exact online global max & normalization sum `l_prev`
    float m_prev = -INFINITY;
    float l_prev = 0.0f;
    for (int base = 0; base < seq_len; base += TILE_K) {
        int tile_len = min(TILE_K, seq_len - base);
        for (int k = wid; k < tile_len; k += 4) {
            int tp = base + k;
            const int8_t* k_head = k_cache + static_cast<size_t>(tp) * kv_dim + static_cast<size_t>(kv_h) * head_dim;
            float dot = 0.0f;
            for (int i = lane; i < head_dim; i += 32) {
                dot = fmaf(smem_q[i], static_cast<float>(k_head[i]), dot);
            }
            dot = warp_reduce_sum(dot);
            if (lane == 0) {
                float ks = k_scale[static_cast<size_t>(tp) * n_kv_heads + static_cast<size_t>(kv_h)];
                smem_scores[k] = dot * ks * inv_sqrt_hd;
            }
        }
        __syncthreads();

        float local_max = -INFINITY;
        for (int k = threadIdx.x; k < tile_len; k += blockDim.x) {
            local_max = fmaxf(local_max, smem_scores[k]);
        }
        local_max = warp_reduce_max(local_max);
        if (lane == 0) smem_red_max[wid] = local_max;
        __syncthreads();
        if (wid == 0) {
            float m = (lane < 4) ? smem_red_max[lane] : -INFINITY;
            m = warp_reduce_max(m);
            if (lane == 0) smem_red_max[0] = m;
        }
        __syncthreads();
        float tile_max = smem_red_max[0];
        float m_new = fmaxf(m_prev, tile_max);
        float rescale = (m_prev == -INFINITY) ? 0.0f : expf(m_prev - m_new);

        float local_sum = 0.0f;
        for (int k = threadIdx.x; k < tile_len; k += blockDim.x) {
            local_sum += expf(smem_scores[k] - m_new);
        }
        local_sum = warp_reduce_sum(local_sum);
        if (lane == 0) smem_red_sum[wid] = local_sum;
        __syncthreads();
        if (wid == 0) {
            float s = (lane < 4) ? smem_red_sum[lane] : 0.0f;
            s = warp_reduce_sum(s);
            if (lane == 0) smem_red_sum[0] = s;
        }
        __syncthreads();
        m_prev = m_new;
        l_prev = l_prev * rescale + smem_red_sum[0];
        __syncthreads();
    }

    float inv_l = (l_prev > 0.0f) ? (1.0f / l_prev) : 0.0f;

    // Pass 2: accumulate exact normalized softmax probabilities into `imp_out[tp]`
    if (seq_len <= TILE_K) {
        // Fast-path: `smem_scores[0..seq_len]` still holds exact scores from Pass 1 (zero second KV read!)
        for (int k = threadIdx.x; k < seq_len; k += blockDim.x) {
            float p = expf(smem_scores[k] - m_prev) * inv_l;
            atomicAdd(imp_out + k, p);
        }
    } else {
        for (int base = 0; base < seq_len; base += TILE_K) {
            int tile_len = min(TILE_K, seq_len - base);
            for (int k = wid; k < tile_len; k += 4) {
                int tp = base + k;
                const int8_t* k_head = k_cache + static_cast<size_t>(tp) * kv_dim + static_cast<size_t>(kv_h) * head_dim;
                float dot = 0.0f;
                for (int i = lane; i < head_dim; i += 32) {
                    dot = fmaf(smem_q[i], static_cast<float>(k_head[i]), dot);
                }
                dot = warp_reduce_sum(dot);
                if (lane == 0) {
                    float ks = k_scale[static_cast<size_t>(tp) * n_kv_heads + static_cast<size_t>(kv_h)];
                    float p = expf(dot * ks * inv_sqrt_hd - m_prev) * inv_l;
                    atomicAdd(imp_out + tp, p);
                }
            }
            __syncthreads();
        }
    }
}

// Race-free vectorized GPU gather compaction for Hadamard-Q8_0 KV layers:
// Copies selected `keep_idx[dst_t]` slots from `(k_src, v_src)` into contiguous `(k_dst, v_dst)`
// using 32-bit word transactions (4x fewer memory ops when `head_dim % 4 == 0`).
// grid = (n_kv_heads, new_len, 1), block = (128, 1, 1)
extern "C" __global__ void kv_compact_gather_q8(
    const int8_t* __restrict__ k_src,
    const float* __restrict__ ks_src,
    const int8_t* __restrict__ v_src,
    const float* __restrict__ vs_src,
    int8_t* __restrict__ k_dst,
    float* __restrict__ ks_dst,
    int8_t* __restrict__ v_dst,
    float* __restrict__ vs_dst,
    const int32_t* __restrict__ keep_idx,
    int n_kv_heads,
    int head_dim
) {
    int kv_h  = blockIdx.x;
    int dst_t = blockIdx.y;
    int src_t = keep_idx[dst_t];
    int kv_dim = n_kv_heads * head_dim;

    size_t src_off = static_cast<size_t>(src_t) * kv_dim + static_cast<size_t>(kv_h) * head_dim;
    size_t dst_off = static_cast<size_t>(dst_t) * kv_dim + static_cast<size_t>(kv_h) * head_dim;
    if ((head_dim & 3) == 0) {
        int words = head_dim >> 2;
        const uint32_t* ks4 = reinterpret_cast<const uint32_t*>(k_src + src_off);
        const uint32_t* vs4 = reinterpret_cast<const uint32_t*>(v_src + src_off);
        uint32_t* kd4 = reinterpret_cast<uint32_t*>(k_dst + dst_off);
        uint32_t* vd4 = reinterpret_cast<uint32_t*>(v_dst + dst_off);
        for (int i = threadIdx.x; i < words; i += blockDim.x) {
            kd4[i] = ks4[i];
            vd4[i] = vs4[i];
        }
    } else {
        for (int i = threadIdx.x; i < head_dim; i += blockDim.x) {
            k_dst[dst_off + i] = k_src[src_off + i];
            v_dst[dst_off + i] = v_src[src_off + i];
        }
    }
    if (threadIdx.x == 0) {
        size_t s_sc = static_cast<size_t>(src_t) * n_kv_heads + static_cast<size_t>(kv_h);
        size_t d_sc = static_cast<size_t>(dst_t) * n_kv_heads + static_cast<size_t>(kv_h);
        ks_dst[d_sc] = ks_src[s_sc];
        vs_dst[d_sc] = vs_src[s_sc];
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
// Supports BOTH fused (`qkv_gate`/`ssm_ba`) and split (`attn_qkv`+`attn_gate`, `ssm_beta`+`ssm_alpha`) Qwen3.5 GGUFs!
// grid = (n_v_heads, 1, 1), block = (d_state, 1, 1)
extern "C" __global__ void deltanet_recurrence(
    const float* __restrict__ conv_out,   // [batch, qkv_dim]
    const float* __restrict__ z_gate,     // [batch, z_stride] (first inner_size floats per token)
    const float* __restrict__ beta_buf,   // [batch, ba_stride]
    const float* __restrict__ alpha_buf,  // [batch, ba_stride]
    const float* __restrict__ ssm_a,      // [n_v_heads]
    const float* __restrict__ dt_bias,    // [n_v_heads]
    const float* __restrict__ ssm_norm,   // [d_state]
    float* __restrict__ state_colmajor,   // [n_v_heads][d_state col][d_state row]
    float* __restrict__ out,              // [batch, n_v_heads * d_state]
    int qkv_dim,
    int z_stride,
    int ba_stride,
    int n_k_heads,
    int n_v_heads,
    int d_state,
    int batch,
    float eps
) {
    int vh = blockIdx.x;
    int row = threadIdx.x;
    if (row >= d_state) return;

    // llama.cpp GGUF tiles K/Q across V-heads via `ggml_repeat` (vh % n_k_heads)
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
        const float* co_t    = conv_out  + static_cast<size_t>(t) * qkv_dim;
        const float* beta_t  = beta_buf  + static_cast<size_t>(t) * ba_stride;
        const float* alpha_t = alpha_buf + static_cast<size_t>(t) * ba_stride;
        const float* z_t     = z_gate    + static_cast<size_t>(t) * z_stride;
        float* out_t         = out       + static_cast<size_t>(t) * inner_size;

        smem_q[row] = co_t[static_cast<size_t>(kh) * d_state + row];
        smem_k[row] = co_t[static_cast<size_t>(qk_dim + kh * d_state) + row];
        __syncthreads();

        float beta  = d_sigmoid(beta_t[vh]);
        float alpha = alpha_t[vh];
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

// Fast register-tiled DeltaNet recurrence for `d_state == 128` (Qwen3.5):
// Keeps the entire 128x128 state matrix in registers (`32` floats/thread across 4 col-slices)
// for the entire `batch` loop -> 128x less global VRAM traffic on prefill & 2x less on decode!
// grid = (n_v_heads, 1, 1), block = (128, 4, 1)
extern "C" __global__ void deltanet_recurrence_reg128(
    const float* __restrict__ conv_out,   // [batch, qkv_dim]
    const float* __restrict__ z_gate,     // [batch, z_stride]
    const float* __restrict__ beta_buf,   // [batch, ba_stride]
    const float* __restrict__ alpha_buf,  // [batch, ba_stride]
    const float* __restrict__ ssm_a,      // [n_v_heads]
    const float* __restrict__ dt_bias,    // [n_v_heads]
    const float* __restrict__ ssm_norm,   // [128]
    float* __restrict__ state_colmajor,   // [n_v_heads][128 col][128 row]
    float* __restrict__ out,              // [batch, n_v_heads * 128]
    int qkv_dim,
    int z_stride,
    int ba_stride,
    int n_k_heads,
    int n_v_heads,
    int batch,
    float eps
) {
    constexpr int D = 128;
    constexpr int COLS_PER_SLICE = 32;
    int vh = blockIdx.x;
    int row = threadIdx.x;   // 0..127
    int slice = threadIdx.y; // 0..3
    int col_base = slice * COLS_PER_SLICE;

    int kh = vh % n_k_heads;
    int qk_dim = n_k_heads * D;
    int inner_size = n_v_heads * D;
    float a_val = __ldg(ssm_a + vh);
    float dt_b  = __ldg(dt_bias + vh);
    float norm_w = (slice == 0) ? __ldg(ssm_norm + row) : 0.0f;

    __shared__ float smem_q[D];
    __shared__ float smem_k[D];
    __shared__ float smem_part[4][D];
    __shared__ float smem_rms[4];

    float* s_head = state_colmajor + static_cast<size_t>(vh) * (D * D);
    float s_reg[COLS_PER_SLICE];
    #pragma unroll
    for (int j = 0; j < COLS_PER_SLICE; ++j) {
        s_reg[j] = s_head[static_cast<size_t>(col_base + j) * D + row];
    }

    int wid = row >> 5;
    int lane = row & 31;

    for (int t = 0; t < batch; ++t) {
        const float* co_t    = conv_out  + static_cast<size_t>(t) * qkv_dim;
        const float* beta_t  = beta_buf  + static_cast<size_t>(t) * ba_stride;
        const float* alpha_t = alpha_buf + static_cast<size_t>(t) * ba_stride;
        const float* z_t     = z_gate    + static_cast<size_t>(t) * z_stride;
        float* out_t         = out       + static_cast<size_t>(t) * inner_size;

        if (slice == 0) {
            smem_q[row] = co_t[static_cast<size_t>(kh) * D + row];
        } else if (slice == 1) {
            smem_k[row] = co_t[static_cast<size_t>(qk_dim + kh * D) + row];
        }
        __syncthreads();

        float beta  = d_sigmoid(beta_t[vh]);
        float alpha = alpha_t[vh];
        float decay = expf(a_val * d_softplus(alpha + dt_b));

        float v_pred_p = 0.0f;
        #pragma unroll
        for (int j = 0; j < COLS_PER_SLICE; ++j) {
            s_reg[j] *= decay;
            v_pred_p = fmaf(s_reg[j], smem_k[col_base + j], v_pred_p);
        }
        smem_part[slice][row] = v_pred_p;
        __syncthreads();

        float v_pred = smem_part[0][row] + smem_part[1][row] + smem_part[2][row] + smem_part[3][row];
        float v_val  = co_t[static_cast<size_t>(2 * qk_dim + vh * D) + row];
        float delta  = (v_val - v_pred) * beta;

        float out_p = 0.0f;
        #pragma unroll
        for (int j = 0; j < COLS_PER_SLICE; ++j) {
            float upd = fmaf(delta, smem_k[col_base + j], s_reg[j]);
            s_reg[j] = upd;
            out_p = fmaf(upd, smem_q[col_base + j], out_p);
        }
        __syncthreads();
        smem_part[slice][row] = out_p;
        __syncthreads();

        if (slice == 0) {
            float out_val = smem_part[0][row] + smem_part[1][row] + smem_part[2][row] + smem_part[3][row];
            float ss = warp_reduce_sum(out_val * out_val);
            if (lane == 0) smem_rms[wid] = ss;
            __syncthreads();
            if (wid == 0) {
                float v = (lane < 4) ? smem_rms[lane] : 0.0f;
                v = warp_reduce_sum(v);
                if (lane == 0) smem_rms[0] = rsqrtf(v / static_cast<float>(D) + eps);
            }
            __syncthreads();
            float inv_rms = smem_rms[0];
            float z = z_t[static_cast<size_t>(vh) * D + row];
            out_t[static_cast<size_t>(vh) * D + row] = out_val * inv_rms * norm_w * d_silu(z);
        } else {
            __syncthreads();
            __syncthreads();
        }
        __syncthreads();
    }

    #pragma unroll
    for (int j = 0; j < COLS_PER_SLICE; ++j) {
        s_head[static_cast<size_t>(col_base + j) * D + row] = s_reg[j];
    }
}

// ============================================================================
// 5. Tensor Core FP16 Prefill GEMM Pipeline (Ampere sm_80 -> Blackwell sm_120+)
//    - Strip-mined coalesced dequantization into a 32 MiB reusable FP16 scratch
//    - Universal WMMA 16x16x16 FP16->FP32 Tensor Core GEMM (`BM=32, BN=64, BK=32`)
//    - 6x-15x faster prefill across Q4_K, Q6_K, Q8_0, Q4_0, F16, BF16, F32!
// ============================================================================

extern "C" __global__ void dequant_f32_to_f16(
    const float* __restrict__ src,
    uint16_t* __restrict__ dst,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        dst[i] = __half_as_ushort(__float2half(src[i]));
    }
}

extern "C" __global__ void dequant_bf16_to_f16(
    const uint16_t* __restrict__ src,
    uint16_t* __restrict__ dst,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        uint32_t bits = static_cast<uint32_t>(src[i]) << 16;
        float f = __uint_as_float(bits);
        dst[i] = __half_as_ushort(__float2half(f));
    }
}

// 1 warp (32 lanes) per Q4_0 block (32 elements, 18 bytes)
// grid = (ceil(total_blocks / 4), 1, 1), block = (32, 4, 1)
extern "C" __global__ void dequant_q4_0_to_f16(
    const uint8_t* __restrict__ w,
    uint16_t* __restrict__ out,
    int total_blocks
) {
    int blk_idx = blockIdx.x * blockDim.y + threadIdx.y;
    if (blk_idx >= total_blocks) return;
    int lane = threadIdx.x;
    const uint8_t* blk = w + static_cast<size_t>(blk_idx) * 18;
    float d = load_f16_le(blk);
    uint8_t bv = blk[2 + (lane & 15)];
    int q = (lane < 16) ? (bv & 0x0F) : (bv >> 4);
    out[static_cast<size_t>(blk_idx) * 32 + lane] = __half_as_ushort(__float2half(d * static_cast<float>(q - 8)));
}

// 1 warp (32 lanes) per Q8_0 block (32 elements, 34 bytes)
// grid = (ceil(total_blocks / 4), 1, 1), block = (32, 4, 1)
extern "C" __global__ void dequant_q8_0_to_f16(
    const uint8_t* __restrict__ w,
    uint16_t* __restrict__ out,
    int total_blocks
) {
    int blk_idx = blockIdx.x * blockDim.y + threadIdx.y;
    if (blk_idx >= total_blocks) return;
    int lane = threadIdx.x;
    const uint8_t* blk = w + static_cast<size_t>(blk_idx) * 34;
    float d = load_f16_le(blk);
    int8_t q = reinterpret_cast<const int8_t*>(blk + 2)[lane];
    out[static_cast<size_t>(blk_idx) * 32 + lane] = __half_as_ushort(__float2half(d * static_cast<float>(q)));
}

// 1 warp (32 lanes) per Q4_K block (256 elements, 144 bytes) -> 128B coalesced read + 2x coalesced 8B writes!
// grid = (ceil(total_blocks / 4), 1, 1), block = (32, 4, 1)
extern "C" __global__ void dequant_q4_k_to_f16(
    const uint8_t* __restrict__ w,
    uint16_t* __restrict__ out,
    int total_blocks
) {
    int blk_idx = blockIdx.x * blockDim.y + threadIdx.y;
    if (blk_idx >= total_blocks) return;
    int lane = threadIdx.x;
    int g = lane >> 3;   // 0..3
    int sub = lane & 7;  // 0..7

    const uint8_t* blk = w + static_cast<size_t>(blk_idx) * 144;
    uint32_t d_pair = __ldg(reinterpret_cast<const uint32_t*>(blk));
    float d    = __half2float(__ushort_as_half(static_cast<uint16_t>(d_pair & 0xFFFFu)));
    float dmin = __half2float(__ushort_as_half(static_cast<uint16_t>(d_pair >> 16)));

    uint8_t sc1, m1, sc2, m2;
    get_scale_min_k4(g * 2,     blk + 4, sc1, m1);
    get_scale_min_k4(g * 2 + 1, blk + 4, sc2, m2);
    float d1 = d * static_cast<float>(sc1);
    float min1 = dmin * static_cast<float>(m1);
    float d2 = d * static_cast<float>(sc2);
    float min2 = dmin * static_cast<float>(m2);

    uint32_t q4 = __ldg(reinterpret_cast<const uint32_t*>(blk + 16) + lane);
    uint16_t* dst_base = out + static_cast<size_t>(blk_idx) * 256 + g * 64 + sub * 4;

    uint16_t lo0 = __half_as_ushort(__float2half(fmaf(d1, static_cast<float>(q4 & 0x0Fu), -min1)));
    uint16_t lo1 = __half_as_ushort(__float2half(fmaf(d1, static_cast<float>((q4 >> 8) & 0x0Fu), -min1)));
    uint16_t lo2 = __half_as_ushort(__float2half(fmaf(d1, static_cast<float>((q4 >> 16) & 0x0Fu), -min1)));
    uint16_t lo3 = __half_as_ushort(__float2half(fmaf(d1, static_cast<float>((q4 >> 24) & 0x0Fu), -min1)));
    *reinterpret_cast<uint2*>(dst_base) = make_uint2(
        static_cast<uint32_t>(lo0) | (static_cast<uint32_t>(lo1) << 16),
        static_cast<uint32_t>(lo2) | (static_cast<uint32_t>(lo3) << 16)
    );

    uint16_t hi0 = __half_as_ushort(__float2half(fmaf(d2, static_cast<float>((q4 >> 4) & 0x0Fu), -min2)));
    uint16_t hi1 = __half_as_ushort(__float2half(fmaf(d2, static_cast<float>((q4 >> 12) & 0x0Fu), -min2)));
    uint16_t hi2 = __half_as_ushort(__float2half(fmaf(d2, static_cast<float>((q4 >> 20) & 0x0Fu), -min2)));
    uint16_t hi3 = __half_as_ushort(__float2half(fmaf(d2, static_cast<float>((q4 >> 28) & 0x0Fu), -min2)));
    *reinterpret_cast<uint2*>(dst_base + 32) = make_uint2(
        static_cast<uint32_t>(hi0) | (static_cast<uint32_t>(hi1) << 16),
        static_cast<uint32_t>(hi2) | (static_cast<uint32_t>(hi3) << 16)
    );
}

// 1 warp (32 lanes) per Q6_K block (256 elements, 210 bytes)
// grid = (ceil(total_blocks / 4), 1, 1), block = (32, 4, 1)
extern "C" __global__ void dequant_q6_k_to_f16(
    const uint8_t* __restrict__ w,
    uint16_t* __restrict__ out,
    int total_blocks
) {
    int blk_idx = blockIdx.x * blockDim.y + threadIdx.y;
    if (blk_idx >= total_blocks) return;
    int lane = threadIdx.x;
    int is = lane >> 4;
    const uint8_t* blk = w + static_cast<size_t>(blk_idx) * 210;
    const uint8_t* ql = blk;
    const uint8_t* qh = blk + 128;
    const int8_t*  sc = reinterpret_cast<const int8_t*>(blk + 192);
    float d = load_f16_le(blk + 208);
    uint16_t* dst = out + static_cast<size_t>(blk_idx) * 256;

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
        dst[n + lane]      = __half_as_ushort(__float2half(d * static_cast<float>(sc[sc_off + is + 0] * q1)));
        dst[n + lane + 32] = __half_as_ushort(__float2half(d * static_cast<float>(sc[sc_off + is + 2] * q2)));
        dst[n + lane + 64] = __half_as_ushort(__float2half(d * static_cast<float>(sc[sc_off + is + 4] * q3)));
        dst[n + lane + 96] = __half_as_ushort(__float2half(d * static_cast<float>(sc[sc_off + is + 6] * q4)));
    }
}

// Universal Tensor Core FP16->FP32 GEMM:
//   OUT[batch, rows] (stride `out_stride`) = X[batch, cols] @ W[rows, cols]^T
// Block tile: BM=32 tokens, BN=64 output rows, BK=32 K-step, 4 warps (128 threads).
// grid = (ceil(rows / 64), ceil(batch / 32), 1), block = (128, 1, 1)
extern "C" __global__ void gemm_f16_wmma_nt(
    const uint16_t* __restrict__ x_f16,
    const uint16_t* __restrict__ w_f16,
    float* __restrict__ out,
    int batch,
    int rows,
    int cols,
    int out_stride
) {
    using namespace nvcuda;
    constexpr int BM = 32;
    constexpr int BN = 64;
    constexpr int BK = 32;
    constexpr int PAD = 40; // 32 + 8 padding eliminates SMEM bank conflicts

    int bn_start = blockIdx.x * BN;
    int bm_start = blockIdx.y * BM;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int wy = wid >> 1; // 0..1 -> 16 tokens each
    int wx = wid & 1;  // 0..1 -> 32 output rows each (2 x 16)

    __shared__ half smem_a[BM][PAD];
    __shared__ half smem_b[BN][PAD];
    __shared__ float smem_c[4][256];

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c0, c1;
    wmma::fill_fragment(c0, 0.0f);
    wmma::fill_fragment(c1, 0.0f);

    const half hzero = __float2half(0.0f);

    for (int k0 = 0; k0 < cols; k0 += BK) {
        // Load A tile [32, 32] (1024 halfs across 128 threads -> 8 halfs/thread)
        // Use vectorized uint4 (8 halfs = 16 bytes) when aligned & in-bounds!
        #pragma unroll
        for (int s = 0; s < 1; ++s) {
            int row_a = tid >> 2;         // 0..31
            int col_a = (tid & 3) * 8;    // 0, 8, 16, 24
            int gt = bm_start + row_a;
            int gk = k0 + col_a;
            if (gt < batch && gk + 8 <= cols && ((reinterpret_cast<uintptr_t>(x_f16 + static_cast<size_t>(gt) * cols + gk) & 15u) == 0)) {
                *reinterpret_cast<uint4*>(&smem_a[row_a][col_a]) =
                    __ldg(reinterpret_cast<const uint4*>(x_f16 + static_cast<size_t>(gt) * cols + gk));
            } else {
                #pragma unroll
                for (int e = 0; e < 8; ++e) {
                    smem_a[row_a][col_a + e] = (gt < batch && gk + e < cols)
                        ? __ushort_as_half(x_f16[static_cast<size_t>(gt) * cols + gk + e])
                        : hzero;
                }
            }
        }

        // Load B tile [64, 32] (2048 halfs across 128 threads -> 2 x 8 halfs/thread)
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            int row_b = s * 32 + (tid >> 2); // 0..63
            int col_b = (tid & 3) * 8;       // 0, 8, 16, 24
            int gr = bn_start + row_b;
            int gk = k0 + col_b;
            if (gr < rows && gk + 8 <= cols && ((reinterpret_cast<uintptr_t>(w_f16 + static_cast<size_t>(gr) * cols + gk) & 15u) == 0)) {
                *reinterpret_cast<uint4*>(&smem_b[row_b][col_b]) =
                    __ldg(reinterpret_cast<const uint4*>(w_f16 + static_cast<size_t>(gr) * cols + gk));
            } else {
                #pragma unroll
                for (int e = 0; e < 8; ++e) {
                    smem_b[row_b][col_b + e] = (gr < rows && gk + e < cols)
                        ? __ushort_as_half(w_f16[static_cast<size_t>(gr) * cols + gk + e])
                        : hzero;
                }
            }
        }
        __syncthreads();

        wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a_frag;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> b_frag0, b_frag1;

        #pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            wmma::load_matrix_sync(a_frag,  &smem_a[wy * 16][kk], PAD);
            wmma::load_matrix_sync(b_frag0, &smem_b[wx * 32 + 0][kk], PAD);
            wmma::mma_sync(c0, a_frag, b_frag0, c0);
            wmma::load_matrix_sync(b_frag1, &smem_b[wx * 32 + 16][kk], PAD);
            wmma::mma_sync(c1, a_frag, b_frag1, c1);
        }
        __syncthreads();
    }

    // Store two 16x16 FP32 tiles per warp with exact bounds checking
    wmma::store_matrix_sync(smem_c[wid], c0, 16, wmma::mem_row_major);
    __syncwarp();
    int r_base0 = bn_start + wx * 32;
    int t_base  = bm_start + wy * 16;
    #pragma unroll
    for (int idx = lane; idx < 256; idx += 32) {
        int lt = idx >> 4;
        int lr = idx & 15;
        int gt = t_base + lt;
        int gr = r_base0 + lr;
        if (gt < batch && gr < rows) {
            out[static_cast<size_t>(gt) * out_stride + gr] = smem_c[wid][idx];
        }
    }
    __syncwarp();

    wmma::store_matrix_sync(smem_c[wid], c1, 16, wmma::mem_row_major);
    __syncwarp();
    int r_base1 = r_base0 + 16;
    #pragma unroll
    for (int idx = lane; idx < 256; idx += 32) {
        int lt = idx >> 4;
        int lr = idx & 15;
        int gt = t_base + lt;
        int gr = r_base1 + lr;
        if (gt < batch && gr < rows) {
            out[static_cast<size_t>(gt) * out_stride + gr] = smem_c[wid][idx];
        }
    }
}

// High-throughput Tensor Core FP16->FP32 GEMM for large prefill tiles (`batch > 32`):
//   Block tile: BM=64 tokens, BN=128 output rows, BK=32 K-step, 8 warps (256 threads).
//   Each warp owns a 32x32 output sub-tile (4 WMMA 16x16 accumulators -> 2x register reuse,
//   2x fewer global w_f16 reads, aliased SMEM = only 15.36 KiB/block!).
// grid = (ceil(rows / 128), ceil(batch / 64), 1), block = (256, 1, 1)
extern "C" __global__ void gemm_f16_wmma_nt_64x128(
    const uint16_t* __restrict__ x_f16,
    const uint16_t* __restrict__ w_f16,
    float* __restrict__ out,
    int batch,
    int rows,
    int cols,
    int out_stride
) {
    using namespace nvcuda;
    constexpr int BM = 64;
    constexpr int BN = 128;
    constexpr int BK = 32;
    constexpr int PAD = 40;

    int bn_start = blockIdx.x * BN;
    int bm_start = blockIdx.y * BM;
    int tid = threadIdx.x;
    int wid = tid >> 5;   // 0..7
    int lane = tid & 31;
    int wy = wid >> 2;    // 0..1 -> 32 tokens each (2 x 16)
    int wx = wid & 3;     // 0..3 -> 32 output rows each (2 x 16)

    __shared__ union {
        struct {
            half a[BM][PAD];
            half b[BN][PAD];
        } ab;
        float c[8][256];
    } smem;

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c00, c01, c10, c11;
    wmma::fill_fragment(c00, 0.0f);
    wmma::fill_fragment(c01, 0.0f);
    wmma::fill_fragment(c10, 0.0f);
    wmma::fill_fragment(c11, 0.0f);

    const half hzero = __float2half(0.0f);

    for (int k0 = 0; k0 < cols; k0 += BK) {
        // Load A tile [64, 32] (2048 halfs across 256 threads -> 8 halfs/thread)
        {
            int row_a = tid >> 2;      // 0..63
            int col_a = (tid & 3) * 8; // 0, 8, 16, 24
            int gt = bm_start + row_a;
            int gk = k0 + col_a;
            if (gt < batch && gk + 8 <= cols && ((reinterpret_cast<uintptr_t>(x_f16 + static_cast<size_t>(gt) * cols + gk) & 15u) == 0)) {
                *reinterpret_cast<uint4*>(&smem.ab.a[row_a][col_a]) =
                    __ldg(reinterpret_cast<const uint4*>(x_f16 + static_cast<size_t>(gt) * cols + gk));
            } else {
                #pragma unroll
                for (int e = 0; e < 8; ++e) {
                    smem.ab.a[row_a][col_a + e] = (gt < batch && gk + e < cols)
                        ? __ushort_as_half(x_f16[static_cast<size_t>(gt) * cols + gk + e])
                        : hzero;
                }
            }
        }

        // Load B tile [128, 32] (4096 halfs across 256 threads -> 2 x 8 halfs/thread)
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            int row_b = s * 64 + (tid >> 2); // 0..127
            int col_b = (tid & 3) * 8;       // 0, 8, 16, 24
            int gr = bn_start + row_b;
            int gk = k0 + col_b;
            if (gr < rows && gk + 8 <= cols && ((reinterpret_cast<uintptr_t>(w_f16 + static_cast<size_t>(gr) * cols + gk) & 15u) == 0)) {
                *reinterpret_cast<uint4*>(&smem.ab.b[row_b][col_b]) =
                    __ldg(reinterpret_cast<const uint4*>(w_f16 + static_cast<size_t>(gr) * cols + gk));
            } else {
                #pragma unroll
                for (int e = 0; e < 8; ++e) {
                    smem.ab.b[row_b][col_b + e] = (gr < rows && gk + e < cols)
                        ? __ushort_as_half(w_f16[static_cast<size_t>(gr) * cols + gk + e])
                        : hzero;
                }
            }
        }
        __syncthreads();

        wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a0, a1;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> b0, b1;

        #pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            wmma::load_matrix_sync(a0, &smem.ab.a[wy * 32 + 0][kk], PAD);
            wmma::load_matrix_sync(a1, &smem.ab.a[wy * 32 + 16][kk], PAD);
            wmma::load_matrix_sync(b0, &smem.ab.b[wx * 32 + 0][kk], PAD);
            wmma::load_matrix_sync(b1, &smem.ab.b[wx * 32 + 16][kk], PAD);
            wmma::mma_sync(c00, a0, b0, c00);
            wmma::mma_sync(c01, a0, b1, c01);
            wmma::mma_sync(c10, a1, b0, c10);
            wmma::mma_sync(c11, a1, b1, c11);
        }
        __syncthreads();
    }

    int t_base0 = bm_start + wy * 32;
    int r_base0 = bn_start + wx * 32;

    auto store_tile = [&](const wmma::fragment<wmma::accumulator, 16, 16, 16, float>& frag, int t_off, int r_off) {
        wmma::store_matrix_sync(smem.c[wid], frag, 16, wmma::mem_row_major);
        __syncwarp();
        #pragma unroll
        for (int idx = lane; idx < 256; idx += 32) {
            int gt = t_base0 + t_off + (idx >> 4);
            int gr = r_base0 + r_off + (idx & 15);
            if (gt < batch && gr < rows) {
                out[static_cast<size_t>(gt) * out_stride + gr] = smem.c[wid][idx];
            }
        }
        __syncwarp();
    };

    store_tile(c00, 0,  0);
    store_tile(c01, 0,  16);
    store_tile(c10, 16, 0);
    store_tile(c11, 16, 16);
}

__device__ __forceinline__ void cp_async_cg_16(void* smem_ptr, const void* gmem_ptr) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(gmem_ptr));
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

// High-throughput 2-stage cp.async Double-Buffered Tensor Core FP16->FP32 GEMM (`batch >= 64`):
//   Block tile: BM=128 tokens, BN=128 rows, BK=32 K-step, 8 warps (256 threads).
//   4x2 warp grid: each warp owns a 32x64 output sub-tile (8 WMMA 16x16 accumulators,
//   16 mma_syncs per K-step overlapping async GDDR7->SMEM DMA of the next K-tile!).
//   2-stage aliased SMEM = 40 KiB/block (fits standard 48 KiB static SMEM).
// grid = (ceil(rows / 128), ceil(batch / 128), 1), block = (256, 1, 1)
extern "C" __global__ void gemm_f16_wmma_nt_128x128_db(
    const uint16_t* __restrict__ x_f16,
    const uint16_t* __restrict__ w_f16,
    float* __restrict__ out,
    int batch,
    int rows,
    int cols,
    int out_stride
) {
    using namespace nvcuda;
    constexpr int BM = 128;
    constexpr int BN = 128;
    constexpr int BK = 32;
    constexpr int PAD = 40; // 40 halfs = 80 bytes (16-byte aligned, bank-conflict-free)

    int bn_start = blockIdx.x * BN;
    int bm_start = blockIdx.y * BM;
    int split_k  = gridDim.z;
    int sp_id    = blockIdx.z;
    int total_k_tiles = (cols + BK - 1) / BK;
    int tiles_per_sp  = (total_k_tiles + split_k - 1) / split_k;
    int k_begin       = sp_id * tiles_per_sp * BK;
    int k_end         = min(cols, (sp_id + 1) * tiles_per_sp * BK);
    if (k_begin >= k_end) return;

    int tid = threadIdx.x;
    int wid = tid >> 5;   // 0..7
    int lane = tid & 31;
    int wy = wid >> 1;    // 0..3 -> 32 tokens each (2 x 16)
    int wx = wid & 1;     // 0..1 -> 64 output rows each (4 x 16)

    __shared__ union {
        struct {
            half a[2][BM][PAD];
            half b[2][BN][PAD];
        } ab;
        float c[8][256];
    } smem;

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c00, c01, c02, c03;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c10, c11, c12, c13;
    wmma::fill_fragment(c00, 0.0f); wmma::fill_fragment(c01, 0.0f);
    wmma::fill_fragment(c02, 0.0f); wmma::fill_fragment(c03, 0.0f);
    wmma::fill_fragment(c10, 0.0f); wmma::fill_fragment(c11, 0.0f);
    wmma::fill_fragment(c12, 0.0f); wmma::fill_fragment(c13, 0.0f);

    const half hzero = __float2half(0.0f);
    int col_t = (tid & 3) * 8; // 0, 8, 16, 24
    int row_t = tid >> 2;      // 0..63

    auto load_stage = [&](int stage, int k0) {
        // Load A [128, 32] (2 x 8 halfs/thread)
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            int row_a = s * 64 + row_t;
            int gt = bm_start + row_a;
            int gk = k0 + col_t;
            const uint16_t* gptr = x_f16 + static_cast<size_t>(gt) * cols + gk;
            if (gt < batch && gk + 8 <= k_end && ((reinterpret_cast<uintptr_t>(gptr) & 15u) == 0)) {
                cp_async_cg_16(&smem.ab.a[stage][row_a][col_t], gptr);
            } else {
                #pragma unroll
                for (int e = 0; e < 8; ++e) {
                    smem.ab.a[stage][row_a][col_t + e] = (gt < batch && gk + e < k_end)
                        ? __ushort_as_half(x_f16[static_cast<size_t>(gt) * cols + gk + e])
                        : hzero;
                }
            }
        }
        // Load B [128, 32] (2 x 8 halfs/thread)
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            int row_b = s * 64 + row_t;
            int gr = bn_start + row_b;
            int gk = k0 + col_t;
            const uint16_t* gptr = w_f16 + static_cast<size_t>(gr) * cols + gk;
            if (gr < rows && gk + 8 <= k_end && ((reinterpret_cast<uintptr_t>(gptr) & 15u) == 0)) {
                cp_async_cg_16(&smem.ab.b[stage][row_b][col_t], gptr);
            } else {
                #pragma unroll
                for (int e = 0; e < 8; ++e) {
                    smem.ab.b[stage][row_b][col_t + e] = (gr < rows && gk + e < k_end)
                        ? __ushort_as_half(w_f16[static_cast<size_t>(gr) * cols + gk + e])
                        : hzero;
                }
            }
        }
        cp_async_commit();
    };

    load_stage(0, k_begin);

    int stage = 0;
    for (int k0 = k_begin; k0 < k_end; k0 += BK) {
        int next_k0 = k0 + BK;
        if (next_k0 < k_end) {
            load_stage(stage ^ 1, next_k0);
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a0, a1;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> b0, b1, b2, b3;

        #pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            wmma::load_matrix_sync(a0, &smem.ab.a[stage][wy * 32 + 0][kk], PAD);
            wmma::load_matrix_sync(a1, &smem.ab.a[stage][wy * 32 + 16][kk], PAD);
            wmma::load_matrix_sync(b0, &smem.ab.b[stage][wx * 64 + 0][kk], PAD);
            wmma::load_matrix_sync(b1, &smem.ab.b[stage][wx * 64 + 16][kk], PAD);
            wmma::load_matrix_sync(b2, &smem.ab.b[stage][wx * 64 + 32][kk], PAD);
            wmma::load_matrix_sync(b3, &smem.ab.b[stage][wx * 64 + 48][kk], PAD);
            wmma::mma_sync(c00, a0, b0, c00);
            wmma::mma_sync(c01, a0, b1, c01);
            wmma::mma_sync(c02, a0, b2, c02);
            wmma::mma_sync(c03, a0, b3, c03);
            wmma::mma_sync(c10, a1, b0, c10);
            wmma::mma_sync(c11, a1, b1, c11);
            wmma::mma_sync(c12, a1, b2, c12);
            wmma::mma_sync(c13, a1, b3, c13);
        }
        __syncthreads();
        stage ^= 1;
    }

    int t_base0 = bm_start + wy * 32;
    int r_base0 = bn_start + wx * 64;

    auto store_tile = [&](const wmma::fragment<wmma::accumulator, 16, 16, 16, float>& frag, int t_off, int r_off) {
        wmma::store_matrix_sync(smem.c[wid], frag, 16, wmma::mem_row_major);
        __syncwarp();
        #pragma unroll
        for (int idx = lane; idx < 256; idx += 32) {
            int gt = t_base0 + t_off + (idx >> 4);
            int gr = r_base0 + r_off + (idx & 15);
            if (gt < batch && gr < rows) {
                float val = smem.c[wid][idx];
                if (split_k == 1) {
                    out[static_cast<size_t>(gt) * out_stride + gr] = val;
                } else {
                    atomicAdd(out + static_cast<size_t>(gt) * out_stride + gr, val);
                }
            }
        }
        __syncwarp();
    };

    store_tile(c00, 0,  0);
    store_tile(c01, 0,  16);
    store_tile(c02, 0,  32);
    store_tile(c03, 0,  48);
    store_tile(c10, 16, 0);
    store_tile(c11, 16, 16);
    store_tile(c12, 16, 32);
    store_tile(c13, 16, 48);
}

// ============================================================================
// 6. Hardware __dp4a INT8 Decode Kernels (Q4_K & Q6_K) + Q5_K / Q3_K Support
//    - Quantizes x[cols] once to BlockQ8_1 (40B/32 floats), then runs single-cycle
//      4-way INT8 __dp4a dot products -> ~1.7-2x higher GDDR7 decode bandwidth!
// ============================================================================

struct BlockQ8_1 {
    float d;
    float s;
    int8_t qs[32];
};

// grid = (cols / 32, 1, 1), block = (32, 1, 1)
extern "C" __global__ void quantize_x_q8_1(
    const float* __restrict__ x,
    BlockQ8_1* __restrict__ out,
    int cols
) {
    int blk = blockIdx.x;
    int lane = threadIdx.x;
    int idx = blk * 32 + lane;
    float v = (idx < cols) ? x[idx] : 0.0f;
    float amax = fabsf(v);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    }
    float d = amax / 127.0f;
    float inv_d = (d > 0.0f) ? (1.0f / d) : 0.0f;
    int q = __float2int_rn(v * inv_d);
    q = max(-127, min(127, q));
    out[blk].qs[lane] = static_cast<int8_t>(q);
    int qsum = q;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        qsum += __shfl_down_sync(0xFFFFFFFFu, qsum, off);
    }
    if (lane == 0) {
        out[blk].d = d;
        out[blk].s = d * static_cast<float>(qsum);
    }
}

// Single-token Q8_0 decode using hardware __dp4a (8 blocks/warp = 4 threads/block!)
// grid = (ceil(rows / 4), 1, 1), block = (32, 4, 1)
extern "C" __global__ void matvec_q8_0_dp4a(
    const uint8_t* __restrict__ w,
    const BlockQ8_1* __restrict__ x_q8,
    float* __restrict__ out,
    int rows,
    int cols
) {
    int row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= rows) return;
    int lane = threadIdx.x;
    int blk_in_warp = lane >> 2; // 0..7 (8 Q8_0 blocks per warp iteration!)
    int sub = lane & 3;          // 0..3 (8 bytes = 2x int32 per thread)
    int nb = cols >> 5;          // cols / 32
    const uint8_t* w_row = w + static_cast<size_t>(row) * static_cast<size_t>(nb) * 34;

    float s0 = 0.0f;
    for (int b = blk_in_warp; b < nb; b += 8) {
        const uint8_t* blk = w_row + static_cast<size_t>(b) * 34;
        float d = load_f16_le(blk);
        const uint16_t* q16 = reinterpret_cast<const uint16_t*>(blk + 2 + sub * 8);
        int32_t w0 = static_cast<int32_t>(static_cast<uint32_t>(__ldg(q16 + 0)) | (static_cast<uint32_t>(__ldg(q16 + 1)) << 16));
        int32_t w1 = static_cast<int32_t>(static_cast<uint32_t>(__ldg(q16 + 2)) | (static_cast<uint32_t>(__ldg(q16 + 3)) << 16));
        const BlockQ8_1* xb = x_q8 + b;
        const int32_t* xp = reinterpret_cast<const int32_t*>(xb->qs + sub * 8);
        int dot = __dp4a(w0, __ldg(xp + 0), 0);
        dot = __dp4a(w1, __ldg(xp + 1), dot);
        s0 = fmaf(d * xb->d, static_cast<float>(dot), s0);
    }
    s0 = warp_reduce_sum(s0);
    if (lane == 0) out[row] = s0;
}

// Single-token Q4_K decode using 2 blocks/warp (16 threads/block, 8-byte uint2 loads + __dp4a!)
// grid = (ceil(rows / 4), 1, 1), block = (32, 4, 1)
extern "C" __global__ void matvec_q4_k_dp4a(
    const uint8_t* __restrict__ w,
    const BlockQ8_1* __restrict__ x_q8,
    float* __restrict__ out,
    int rows,
    int cols
) {
    int row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= rows) return;
    int lane = threadIdx.x;
    int blk_in_warp = lane >> 4; // 0..1 (2 Q4_K blocks = 288B per warp iter!)
    int sub16 = lane & 15;
    int g     = sub16 >> 2;      // 0..3
    int sub4  = sub16 & 3;       // 0..3 (8 bytes = uint2!)
    int nb    = cols >> 8;
    const uint8_t* w_row = w + static_cast<size_t>(row) * static_cast<size_t>(nb) * 144;

    float s0 = 0.0f;
    for (int b = blk_in_warp; b < nb; b += 2) {
        const uint8_t* blk = w_row + static_cast<size_t>(b) * 144;
        uint32_t d_pair = __ldg(reinterpret_cast<const uint32_t*>(blk));
        float d    = __half2float(__ushort_as_half(static_cast<uint16_t>(d_pair & 0xFFFFu)));
        float dmin = __half2float(__ushort_as_half(static_cast<uint16_t>(d_pair >> 16)));

        uint8_t sc1, m1, sc2, m2;
        get_scale_min_k4(g * 2,     blk + 4, sc1, m1);
        get_scale_min_k4(g * 2 + 1, blk + 4, sc2, m2);
        float d1 = d * static_cast<float>(sc1);
        float min1 = dmin * static_cast<float>(m1);
        float d2 = d * static_cast<float>(sc2);
        float min2 = dmin * static_cast<float>(m2);

        uint2 q8 = __ldg(reinterpret_cast<const uint2*>(blk + 16) + sub16);
        const BlockQ8_1* xb_lo = x_q8 + b * 8 + g * 2;
        const BlockQ8_1* xb_hi = xb_lo + 1;
        const int32_t* xlo_p = reinterpret_cast<const int32_t*>(xb_lo->qs + sub4 * 8);
        const int32_t* xhi_p = reinterpret_cast<const int32_t*>(xb_hi->qs + sub4 * 8);
        int32_t xlo0 = __ldg(xlo_p + 0), xlo1 = __ldg(xlo_p + 1);
        int32_t xhi0 = __ldg(xhi_p + 0), xhi1 = __ldg(xhi_p + 1);

        int dot_lo = __dp4a(static_cast<int32_t>(q8.x & 0x0F0F0F0Fu), xlo0, 0);
        dot_lo     = __dp4a(static_cast<int32_t>(q8.y & 0x0F0F0F0Fu), xlo1, dot_lo);
        int dot_hi = __dp4a(static_cast<int32_t>((q8.x >> 4) & 0x0F0F0F0Fu), xhi0, 0);
        dot_hi     = __dp4a(static_cast<int32_t>((q8.y >> 4) & 0x0F0F0F0Fu), xhi1, dot_hi);

        s0 = fmaf(d1 * xb_lo->d, static_cast<float>(dot_lo),
                  fmaf(d2 * xb_hi->d, static_cast<float>(dot_hi), s0));
        if (sub4 == 0) {
            s0 = fmaf(-min1, xb_lo->s, fmaf(-min2, xb_hi->s, s0));
        }
    }
    s0 = warp_reduce_sum(s0);
    if (lane == 0) out[row] = s0;
}

// Single-token Q6_K decode using 2 blocks/warp (16 threads/block, 420B/iter + __dp4a!)
// grid = (ceil(rows / 4), 1, 1), block = (32, 4, 1)
extern "C" __global__ void matvec_q6_k_dp4a(
    const uint8_t* __restrict__ w,
    const BlockQ8_1* __restrict__ x_q8,
    float* __restrict__ out,
    int rows,
    int cols
) {
    int row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= rows) return;
    int lane = threadIdx.x;
    int blk_in_warp = lane >> 4;    // 0..1 (2 Q6_K blocks = 420B per warp iter!)
    int sub16 = lane & 15;
    int half  = (sub16 >> 3) & 1;   // 0..1 (128 elems each)
    int is    = (sub16 >> 2) & 1;   // 0..1 (16 elems each)
    int pair  = (sub16 >> 1) & 1;   // 0: q1/q3, 1: q2/q4
    int sub2  = sub16 & 1;          // 0..1 (8 consecutive bytes = 2x int32)
    int l0    = is * 16 + sub2 * 8;
    int nb    = cols >> 8;
    const uint8_t* w_row = w + static_cast<size_t>(row) * static_cast<size_t>(nb) * 210;

    int ql_byte_off = half * 64 + pair * 32 + l0;
    int qh_byte_off = half * 32 + l0;
    int sc_lo_idx   = half * 8 + is + pair * 2;
    int sc_hi_idx   = sc_lo_idx + 4;
    int shift_lo    = pair * 2;
    int shift_hi    = 4 + pair * 2;

    float s0 = 0.0f;
    #pragma unroll 2
    for (int b = blk_in_warp; b < nb; b += 2) {
        const uint8_t* blk = w_row + static_cast<size_t>(b) * 210;
        const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 192);
        float d = load_f16_aligned2(blk + 208);

        const uint16_t* pql16 = reinterpret_cast<const uint16_t*>(blk + ql_byte_off);
        uint32_t ql0 = static_cast<uint32_t>(__ldg(pql16 + 0)) | (static_cast<uint32_t>(__ldg(pql16 + 1)) << 16);
        uint32_t ql1 = static_cast<uint32_t>(__ldg(pql16 + 2)) | (static_cast<uint32_t>(__ldg(pql16 + 3)) << 16);
        const uint16_t* pqh16 = reinterpret_cast<const uint16_t*>(blk + 128 + qh_byte_off);
        uint32_t qh0 = static_cast<uint32_t>(__ldg(pqh16 + 0)) | (static_cast<uint32_t>(__ldg(pqh16 + 1)) << 16);
        uint32_t qh1 = static_cast<uint32_t>(__ldg(pqh16 + 2)) | (static_cast<uint32_t>(__ldg(pqh16 + 3)) << 16);

        const BlockQ8_1* xb_lo = x_q8 + b * 8 + half * 4 + pair;
        const BlockQ8_1* xb_hi = xb_lo + 2;
        const int32_t* xlo_p = reinterpret_cast<const int32_t*>(xb_lo->qs + l0);
        const int32_t* xhi_p = reinterpret_cast<const int32_t*>(xb_hi->qs + l0);
        int32_t xlo0 = __ldg(xlo_p + 0), xlo1 = __ldg(xlo_p + 1);
        int32_t xhi0 = __ldg(xhi_p + 0), xhi1 = __ldg(xhi_p + 1);

        int32_t q_lo0 = static_cast<int32_t>((ql0 & 0x0F0F0F0Fu) | (((qh0 >> shift_lo) & 0x03030303u) << 4));
        int32_t q_lo1 = static_cast<int32_t>((ql1 & 0x0F0F0F0Fu) | (((qh1 >> shift_lo) & 0x03030303u) << 4));
        int32_t q_hi0 = static_cast<int32_t>(((ql0 >> 4) & 0x0F0F0F0Fu) | (((qh0 >> shift_hi) & 0x03030303u) << 4));
        int32_t q_hi1 = static_cast<int32_t>(((ql1 >> 4) & 0x0F0F0F0Fu) | (((qh1 >> shift_hi) & 0x03030303u) << 4));

        int d_lo = __dp4a(q_lo0, xlo0, 0);
        d_lo     = __dp4a(q_lo1, xlo1, d_lo);
        int s_lo = __dp4a(0x01010101, xlo0, 0);
        s_lo     = __dp4a(0x01010101, xlo1, s_lo);
        d_lo    -= 32 * s_lo;

        int d_hi = __dp4a(q_hi0, xhi0, 0);
        d_hi     = __dp4a(q_hi1, xhi1, d_hi);
        int s_hi = __dp4a(0x01010101, xhi0, 0);
        s_hi     = __dp4a(0x01010101, xhi1, s_hi);
        d_hi    -= 32 * s_hi;

        float acc = static_cast<float>(sc[sc_lo_idx]) * xb_lo->d * static_cast<float>(d_lo)
                  + static_cast<float>(sc[sc_hi_idx]) * xb_hi->d * static_cast<float>(d_hi);
        s0 = fmaf(d, acc, s0);
    }
    s0 = warp_reduce_sum(s0);
    if (lane == 0) out[row] = s0;
}

// Q5_K batched matvec (176 bytes / 256 elems)
extern "C" __global__ void matvec_q5_k(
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
    const uint8_t* w_row = w + static_cast<size_t>(row) * static_cast<size_t>(nb) * 176;

    const float* x0 = x + static_cast<size_t>(t0) * cols;
    const float* x1 = (nt > 1) ? (x + static_cast<size_t>(t0 + 1) * cols) : x0;
    const float* x2 = (nt > 2) ? (x + static_cast<size_t>(t0 + 2) * cols) : x0;
    const float* x3 = (nt > 3) ? (x + static_cast<size_t>(t0 + 3) * cols) : x0;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;

    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = w_row + static_cast<size_t>(b) * 176;
        float d    = load_f16_le(blk);
        float dmin = load_f16_le(blk + 2);
        const uint8_t* scales = blk + 4;
        const uint8_t* qh = blk + 16;
        const uint8_t* qs = blk + 48;
        uint8_t qhb = qh[lane];
        uint8_t u1 = 1, u2 = 2;
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            uint8_t sc1, m1, sc2, m2;
            get_scale_min_k4(g * 2,     scales, sc1, m1);
            get_scale_min_k4(g * 2 + 1, scales, sc2, m2);
            float d1 = d * static_cast<float>(sc1), min1 = dmin * static_cast<float>(m1);
            float d2 = d * static_cast<float>(sc2), min2 = dmin * static_cast<float>(m2);
            uint8_t qv = qs[g * 32 + lane];
            float w1 = d1 * static_cast<float>((qv & 0x0F) + ((qhb & u1) ? 16 : 0)) - min1;
            float w2 = d2 * static_cast<float>((qv >> 4)   + ((qhb & u2) ? 16 : 0)) - min2;
            int idx1 = b * 256 + g * 64 + lane;
            int idx2 = idx1 + 32;
            s0 = fmaf(w1, x0[idx1], fmaf(w2, x0[idx2], s0));
            if (nt > 1) s1 = fmaf(w1, x1[idx1], fmaf(w2, x1[idx2], s1));
            if (nt > 2) s2 = fmaf(w1, x2[idx1], fmaf(w2, x2[idx2], s2));
            if (nt > 3) s3 = fmaf(w1, x3[idx1], fmaf(w2, x3[idx2], s3));
            u1 <<= 2;
            u2 <<= 2;
        }
    }
    s0 = warp_reduce_sum(s0);
    if (nt > 1) s1 = warp_reduce_sum(s1);
    if (nt > 2) s2 = warp_reduce_sum(s2);
    if (nt > 3) s3 = warp_reduce_sum(s3);
    if (lane == 0) {
        out[static_cast<size_t>(t0) * rows + row] = s0;
        if (nt > 1) out[static_cast<size_t>(t0 + 1) * rows + row] = s1;
        if (nt > 2) out[static_cast<size_t>(t0 + 2) * rows + row] = s2;
        if (nt > 3) out[static_cast<size_t>(t0 + 3) * rows + row] = s3;
    }
}

extern "C" __global__ void dequant_q5_k_to_f16(
    const uint8_t* __restrict__ w,
    uint16_t* __restrict__ out,
    int total_blocks
) {
    int blk_idx = blockIdx.x * blockDim.y + threadIdx.y;
    if (blk_idx >= total_blocks) return;
    int lane = threadIdx.x;
    const uint8_t* blk = w + static_cast<size_t>(blk_idx) * 176;
    float d    = load_f16_le(blk);
    float dmin = load_f16_le(blk + 2);
    const uint8_t* scales = blk + 4;
    const uint8_t* qh = blk + 16;
    const uint8_t* qs = blk + 48;
    uint8_t qhb = qh[lane];
    uint8_t u1 = 1, u2 = 2;
    uint16_t* dst = out + static_cast<size_t>(blk_idx) * 256;
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        uint8_t sc1, m1, sc2, m2;
        get_scale_min_k4(g * 2,     scales, sc1, m1);
        get_scale_min_k4(g * 2 + 1, scales, sc2, m2);
        float d1 = d * static_cast<float>(sc1), min1 = dmin * static_cast<float>(m1);
        float d2 = d * static_cast<float>(sc2), min2 = dmin * static_cast<float>(m2);
        uint8_t qv = qs[g * 32 + lane];
        float w1 = d1 * static_cast<float>((qv & 0x0F) + ((qhb & u1) ? 16 : 0)) - min1;
        float w2 = d2 * static_cast<float>((qv >> 4)   + ((qhb & u2) ? 16 : 0)) - min2;
        dst[g * 64 + lane]      = __half_as_ushort(__float2half(w1));
        dst[g * 64 + 32 + lane] = __half_as_ushort(__float2half(w2));
        u1 <<= 2;
        u2 <<= 2;
    }
}

__device__ __forceinline__ int8_t get_q3k_scale(const uint8_t* sc_raw, int idx) {
    uint32_t a0 = static_cast<uint32_t>(sc_raw[0]) | (static_cast<uint32_t>(sc_raw[1]) << 8)
                | (static_cast<uint32_t>(sc_raw[2]) << 16) | (static_cast<uint32_t>(sc_raw[3]) << 24);
    uint32_t a1 = static_cast<uint32_t>(sc_raw[4]) | (static_cast<uint32_t>(sc_raw[5]) << 8)
                | (static_cast<uint32_t>(sc_raw[6]) << 16) | (static_cast<uint32_t>(sc_raw[7]) << 24);
    uint32_t tmp = static_cast<uint32_t>(sc_raw[8]) | (static_cast<uint32_t>(sc_raw[9]) << 8)
                 | (static_cast<uint32_t>(sc_raw[10]) << 16) | (static_cast<uint32_t>(sc_raw[11]) << 24);
    constexpr uint32_t KMASK1 = 0x03030303u;
    constexpr uint32_t KMASK2 = 0x0F0F0F0Fu;
    uint32_t aux[4];
    aux[0] = (a0 & KMASK2) | ((tmp & KMASK1) << 4);
    aux[1] = (a1 & KMASK2) | (((tmp >> 2) & KMASK1) << 4);
    aux[2] = ((a0 >> 4) & KMASK2) | (((tmp >> 4) & KMASK1) << 4);
    aux[3] = ((a1 >> 4) & KMASK2) | (((tmp >> 6) & KMASK1) << 4);
    uint8_t b = static_cast<uint8_t>((aux[idx >> 2] >> ((idx & 3) * 8)) & 0xFFu);
    return static_cast<int8_t>(static_cast<int>(b) - 32);
}

// Q3_K batched matvec (110 bytes / 256 elems)
extern "C" __global__ void matvec_q3_k(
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
    int is_hi = lane >> 4; // 0..1
    int nb = cols >> 8;
    const uint8_t* w_row = w + static_cast<size_t>(row) * static_cast<size_t>(nb) * 110;

    const float* x0 = x + static_cast<size_t>(t0) * cols;
    const float* x1 = (nt > 1) ? (x + static_cast<size_t>(t0 + 1) * cols) : x0;
    const float* x2 = (nt > 2) ? (x + static_cast<size_t>(t0 + 2) * cols) : x0;
    const float* x3 = (nt > 3) ? (x + static_cast<size_t>(t0 + 3) * cols) : x0;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;

    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = w_row + static_cast<size_t>(b) * 110;
        const uint8_t* hmask = blk;
        const uint8_t* qs = blk + 32;
        const uint8_t* sc_raw = blk + 96;
        float d_all = load_f16_le(blk + 108);
        uint8_t hm = hmask[lane];
        uint8_t m = 1;
        #pragma unroll
        for (int n = 0; n < 2; ++n) {
            uint8_t qb = qs[n * 32 + lane];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                int sc_idx = n * 8 + j * 2 + is_hi;
                float dl = d_all * static_cast<float>(get_q3k_scale(sc_raw, sc_idx));
                int q3 = static_cast<int>((qb >> (j * 2)) & 3) - ((hm & m) ? 0 : 4);
                float wv = dl * static_cast<float>(q3);
                int idx = b * 256 + n * 128 + j * 32 + lane;
                s0 = fmaf(wv, x0[idx], s0);
                if (nt > 1) s1 = fmaf(wv, x1[idx], s1);
                if (nt > 2) s2 = fmaf(wv, x2[idx], s2);
                if (nt > 3) s3 = fmaf(wv, x3[idx], s3);
                m <<= 1;
            }
        }
    }
    s0 = warp_reduce_sum(s0);
    if (nt > 1) s1 = warp_reduce_sum(s1);
    if (nt > 2) s2 = warp_reduce_sum(s2);
    if (nt > 3) s3 = warp_reduce_sum(s3);
    if (lane == 0) {
        out[static_cast<size_t>(t0) * rows + row] = s0;
        if (nt > 1) out[static_cast<size_t>(t0 + 1) * rows + row] = s1;
        if (nt > 2) out[static_cast<size_t>(t0 + 2) * rows + row] = s2;
        if (nt > 3) out[static_cast<size_t>(t0 + 3) * rows + row] = s3;
    }
}

extern "C" __global__ void dequant_q3_k_to_f16(
    const uint8_t* __restrict__ w,
    uint16_t* __restrict__ out,
    int total_blocks
) {
    int blk_idx = blockIdx.x * blockDim.y + threadIdx.y;
    if (blk_idx >= total_blocks) return;
    int lane = threadIdx.x;
    int is_hi = lane >> 4;
    const uint8_t* blk = w + static_cast<size_t>(blk_idx) * 110;
    const uint8_t* hmask = blk;
    const uint8_t* qs = blk + 32;
    const uint16_t* sc16 = reinterpret_cast<const uint16_t*>(blk + 96);
    uint32_t a0  = static_cast<uint32_t>(__ldg(sc16 + 0)) | (static_cast<uint32_t>(__ldg(sc16 + 1)) << 16);
    uint32_t a1  = static_cast<uint32_t>(__ldg(sc16 + 2)) | (static_cast<uint32_t>(__ldg(sc16 + 3)) << 16);
    uint32_t tmp = static_cast<uint32_t>(__ldg(sc16 + 4)) | (static_cast<uint32_t>(__ldg(sc16 + 5)) << 16);
    constexpr uint32_t KMASK1 = 0x03030303u;
    constexpr uint32_t KMASK2 = 0x0F0F0F0Fu;
    uint32_t aux[4];
    aux[0] = (a0 & KMASK2) | ((tmp & KMASK1) << 4);
    aux[1] = (a1 & KMASK2) | (((tmp >> 2) & KMASK1) << 4);
    aux[2] = ((a0 >> 4) & KMASK2) | (((tmp >> 4) & KMASK1) << 4);
    aux[3] = ((a1 >> 4) & KMASK2) | (((tmp >> 6) & KMASK1) << 4);

    float d_all = load_f16_le(blk + 108);
    uint8_t hm = hmask[lane];
    uint8_t m = 1;
    uint16_t* dst = out + static_cast<size_t>(blk_idx) * 256;
    #pragma unroll
    for (int n = 0; n < 2; ++n) {
        uint8_t qb = qs[n * 32 + lane];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int sc_idx = n * 8 + j * 2 + is_hi;
            int8_t sc_val = static_cast<int8_t>(static_cast<int>((aux[sc_idx >> 2] >> ((sc_idx & 3) * 8)) & 0xFFu) - 32);
            float dl = d_all * static_cast<float>(sc_val);
            int q3 = static_cast<int>((qb >> (j * 2)) & 3) - ((hm & m) ? 0 : 4);
            dst[n * 128 + j * 32 + lane] = __half_as_ushort(__float2half(dl * static_cast<float>(q3)));
            m <<= 1;
        }
    }
}

// Single-token Q3_K decode using 4 blocks/warp (8 threads/block = 440B/iter, ZERO duplicate qs/hm loads!)
// Matches llama.cpp VDR=2, QR=4 geometry (32 elems/thread, 2x fewer float FMAs, 4x higher MLP!).
// grid = (ceil(rows / 4), 1, 1), block = (32, 4, 1)
extern "C" __global__ void matvec_q3_k_dp4a(
    const uint8_t* __restrict__ w,
    const BlockQ8_1* __restrict__ x_q8,
    float* __restrict__ out,
    int rows,
    int cols
) {
    int row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= rows) return;
    int lane        = threadIdx.x;
    int blk_in_warp = lane >> 3;        // 0..3 (4 Q3_K blocks = 440B per warp iter!)
    int sub8        = lane & 7;         // 0..7 (8 threads/block -> 32 elems/thread)
    int n           = (sub8 >> 2) & 1;  // 0..1 (128 elems)
    int is          = (sub8 >> 1) & 1;  // 0..1 (16 elems/scale)
    int pair        = sub8 & 1;         // 0..1 (8 consecutive bytes = 2x int32)
    int l0          = is * 16 + pair * 8;
    int nb          = cols >> 8;
    const uint8_t* w_row = w + static_cast<size_t>(row) * static_cast<size_t>(nb) * 110;

    float s0 = 0.0f;
    #pragma unroll 2
    for (int b = blk_in_warp; b < nb; b += 4) {
        const uint8_t* blk = w_row + static_cast<size_t>(b) * 110;
        const uint16_t* hm16 = reinterpret_cast<const uint16_t*>(blk + l0);
        const uint16_t* qs16 = reinterpret_cast<const uint16_t*>(blk + 32 + n * 32 + l0);
        const uint16_t* sc16 = reinterpret_cast<const uint16_t*>(blk + 96);
        float d_all = load_f16_aligned2(blk + 108);

        uint32_t qs0 = static_cast<uint32_t>(__ldg(qs16 + 0)) | (static_cast<uint32_t>(__ldg(qs16 + 1)) << 16);
        uint32_t qs1 = static_cast<uint32_t>(__ldg(qs16 + 2)) | (static_cast<uint32_t>(__ldg(qs16 + 3)) << 16);
        uint32_t hm0 = static_cast<uint32_t>(__ldg(hm16 + 0)) | (static_cast<uint32_t>(__ldg(hm16 + 1)) << 16);
        uint32_t hm1 = static_cast<uint32_t>(__ldg(hm16 + 2)) | (static_cast<uint32_t>(__ldg(hm16 + 3)) << 16);

        uint32_t a0  = static_cast<uint32_t>(__ldg(sc16 + 0)) | (static_cast<uint32_t>(__ldg(sc16 + 1)) << 16);
        uint32_t a1  = static_cast<uint32_t>(__ldg(sc16 + 2)) | (static_cast<uint32_t>(__ldg(sc16 + 3)) << 16);
        uint32_t tmp = static_cast<uint32_t>(__ldg(sc16 + 4)) | (static_cast<uint32_t>(__ldg(sc16 + 5)) << 16);
        constexpr uint32_t KMASK1 = 0x03030303u;
        constexpr uint32_t KMASK2 = 0x0F0F0F0Fu;
        uint32_t aux_lo = (n == 0)
            ? ((a0 & KMASK2) | ((tmp & KMASK1) << 4))
            : (((a0 >> 4) & KMASK2) | (((tmp >> 4) & KMASK1) << 4));
        uint32_t aux_hi = (n == 0)
            ? ((a1 & KMASK2) | (((tmp >> 2) & KMASK1) << 4))
            : (((a1 >> 4) & KMASK2) | (((tmp >> 6) & KMASK1) << 4));

        float blk_acc = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int shift = j * 2;
            int hbit  = n * 4 + j;
            int32_t ql0 = static_cast<int32_t>((qs0 >> shift) & 0x03030303u);
            int32_t qh0 = static_cast<int32_t>(((hm0 >> hbit) << 2) & 0x04040404u);
            int32_t ql1 = static_cast<int32_t>((qs1 >> shift) & 0x03030303u);
            int32_t qh1 = static_cast<int32_t>(((hm1 >> hbit) << 2) & 0x04040404u);

            const BlockQ8_1* xb = x_q8 + b * 8 + n * 4 + j;
            const int32_t* xp = reinterpret_cast<const int32_t*>(xb->qs + l0);
            int32_t x0 = __ldg(xp + 0);
            int32_t x1 = __ldg(xp + 1);

            int dot = __dp4a(ql0 | qh0, x0, 0);
            dot     = __dp4a(ql1 | qh1, x1, dot);
            dot     = __dp4a(static_cast<int32_t>(0xFCFCFCFCu), x0, dot);
            dot     = __dp4a(static_cast<int32_t>(0xFCFCFCFCu), x1, dot);

            uint32_t aw = (j < 2) ? aux_lo : aux_hi;
            int sc_byte = (j & 1) * 2 + is;
            int8_t sc_val = static_cast<int8_t>(static_cast<int>((aw >> (sc_byte * 8)) & 0xFFu) - 32);
            blk_acc = fmaf(static_cast<float>(sc_val) * xb->d, static_cast<float>(dot), blk_acc);
        }
        s0 = fmaf(d_all, blk_acc, s0);
    }
    s0 = warp_reduce_sum(s0);
    if (lane == 0) out[row] = s0;
}

// ============================================================================
// 7. FlashDecoding Split-K Attention for Long-Context Decode (`batch == 1`)
//    Splits KV across `num_splits` (up to 16) blocks per head to saturate all SMs!
// ============================================================================

// grid = (n_heads, num_splits, 1), block = (128, 1, 1)
extern "C" __global__ void attn_gqa_q8_splitk(
    const float* __restrict__ q,
    const int8_t* __restrict__ k_cache,
    const float* __restrict__ k_scale,
    const int8_t* __restrict__ v_cache,
    const float* __restrict__ v_scale,
    float* __restrict__ partial_m, // [n_heads * num_splits]
    float* __restrict__ partial_l, // [n_heads * num_splits]
    float* __restrict__ partial_o, // [n_heads * num_splits * head_dim] (still Hadamard-rotated)
    int n_heads,
    int n_kv_heads,
    int head_dim,
    int seq_len,
    int num_splits,
    const int* __restrict__ dev_kv_pos // optional device ptr for CUDA Graph decode (seq_len = *dev_kv_pos + 1)
) {
    int h = blockIdx.x;
    int sp = blockIdx.y;
    int actual_seq_len = (dev_kv_pos != nullptr) ? (*dev_kv_pos + 1) : seq_len;
    int chunk = (actual_seq_len + num_splits - 1) / num_splits;
    int k_start = sp * chunk;
    int k_end = min(actual_seq_len, k_start + chunk);
    int slot = h * num_splits + sp;

    if (k_start >= k_end) {
        if (threadIdx.x == 0) {
            partial_m[slot] = -INFINITY;
            partial_l[slot] = 0.0f;
        }
        return;
    }

    int kv_dim = n_kv_heads * head_dim;
    int kv_h = h / (n_heads / n_kv_heads);
    float inv_sqrt_hd = rsqrtf(static_cast<float>(head_dim));

    constexpr int TILE_K = 256;
    __shared__ float smem_q[256];
    __shared__ int32_t smem_q4[64];
    __shared__ float smem_scores[TILE_K];
    __shared__ float smem_red_max[4];
    __shared__ float smem_red_sum[4];

    const float* q_head = q + static_cast<size_t>(h) * head_dim;
    for (int i = threadIdx.x; i < head_dim; i += blockDim.x) {
        smem_q[i] = q_head[i];
    }
    __syncthreads();
    hadamard_shared(smem_q, head_dim);

    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;

    float qmax_l = 0.0f;
    for (int i = threadIdx.x; i < head_dim; i += blockDim.x) {
        qmax_l = fmaxf(qmax_l, fabsf(smem_q[i]));
    }
    qmax_l = warp_reduce_max(qmax_l);
    if (lane == 0) smem_red_max[wid] = qmax_l;
    __syncthreads();
    if (wid == 0) {
        float m = (lane < 4) ? smem_red_max[lane] : 0.0f;
        m = warp_reduce_max(m);
        if (lane == 0) smem_red_max[0] = m;
    }
    __syncthreads();
    float q_scale = smem_red_max[0] / 127.0f;
    float inv_qs = (q_scale > 0.0f) ? (1.0f / q_scale) : 0.0f;
    float qk_scale = q_scale * inv_sqrt_hd;
    int q_words = head_dim >> 2;
    for (int w = threadIdx.x; w < q_words; w += blockDim.x) {
        int b0 = max(-127, min(127, __float2int_rn(smem_q[w * 4 + 0] * inv_qs)));
        int b1 = max(-127, min(127, __float2int_rn(smem_q[w * 4 + 1] * inv_qs)));
        int b2 = max(-127, min(127, __float2int_rn(smem_q[w * 4 + 2] * inv_qs)));
        int b3 = max(-127, min(127, __float2int_rn(smem_q[w * 4 + 3] * inv_qs)));
        smem_q4[w] = static_cast<int32_t>(
            (static_cast<uint32_t>(b0) & 0xFFu)
            | ((static_cast<uint32_t>(b1) & 0xFFu) << 8)
            | ((static_cast<uint32_t>(b2) & 0xFFu) << 16)
            | ((static_cast<uint32_t>(b3) & 0xFFu) << 24)
        );
    }
    __syncthreads();
    int32_t q_reg0 = (lane < q_words) ? smem_q4[lane] : 0;
    int32_t q_reg1 = (lane + 32 < q_words) ? smem_q4[lane + 32] : 0;

    int d0 = threadIdx.x;
    int d1 = threadIdx.x + 128;
    float acc0 = 0.0f, acc1 = 0.0f;
    float m_prev = -INFINITY;
    float l_prev = 0.0f;

    for (int base = k_start; base < k_end; base += TILE_K) {
        int tile_len = min(TILE_K, k_end - base);
        for (int k = wid; k < tile_len; k += 4) {
            int tp = base + k;
            const int32_t* k4 = reinterpret_cast<const int32_t*>(
                k_cache + static_cast<size_t>(tp) * kv_dim + static_cast<size_t>(kv_h) * head_dim
            );
            int dot_i = 0;
            if (q_words == 32) {
                dot_i = __dp4a(q_reg0, __ldg(k4 + lane), 0);
            } else if (q_words == 64) {
                dot_i = __dp4a(q_reg0, __ldg(k4 + lane), 0);
                dot_i = __dp4a(q_reg1, __ldg(k4 + lane + 32), dot_i);
            } else {
                for (int w = lane; w < q_words; w += 32) {
                    dot_i = __dp4a(smem_q4[w], __ldg(k4 + w), dot_i);
                }
            }
            dot_i = warp_reduce_sum_i32(dot_i);
            if (lane == 0) {
                float ks = k_scale[static_cast<size_t>(tp) * n_kv_heads + static_cast<size_t>(kv_h)];
                smem_scores[k] = static_cast<float>(dot_i) * ks * qk_scale;
            }
        }
        __syncthreads();

        float local_max = -INFINITY;
        for (int k = threadIdx.x; k < tile_len; k += blockDim.x) {
            local_max = fmaxf(local_max, smem_scores[k]);
        }
        local_max = warp_reduce_max(local_max);
        if (lane == 0) smem_red_max[wid] = local_max;
        __syncthreads();
        if (wid == 0) {
            float m = (lane < 4) ? smem_red_max[lane] : -INFINITY;
            m = warp_reduce_max(m);
            if (lane == 0) smem_red_max[0] = m;
        }
        __syncthreads();
        float m_new = fmaxf(m_prev, smem_red_max[0]);
        float rescale = (m_prev == -INFINITY) ? 0.0f : expf(m_prev - m_new);

        float local_sum = 0.0f;
        for (int k = threadIdx.x; k < tile_len; k += blockDim.x) {
            float p = expf(smem_scores[k] - m_new);
            local_sum += p;
            int tp = base + k;
            float vs = v_scale[static_cast<size_t>(tp) * n_kv_heads + static_cast<size_t>(kv_h)];
            smem_scores[k] = p * vs;
        }
        local_sum = warp_reduce_sum(local_sum);
        if (lane == 0) smem_red_sum[wid] = local_sum;
        __syncthreads();
        if (wid == 0) {
            float s = (lane < 4) ? smem_red_sum[lane] : 0.0f;
            s = warp_reduce_sum(s);
            if (lane == 0) smem_red_sum[0] = s;
        }
        __syncthreads();

        acc0 *= rescale;
        acc1 *= rescale;
        if (d0 < head_dim) {
            for (int k = 0; k < tile_len; ++k) {
                float pv = smem_scores[k];
                size_t v_base = static_cast<size_t>(base + k) * kv_dim + static_cast<size_t>(kv_h) * head_dim;
                acc0 = fmaf(pv, static_cast<float>(v_cache[v_base + d0]), acc0);
                if (d1 < head_dim) {
                    acc1 = fmaf(pv, static_cast<float>(v_cache[v_base + d1]), acc1);
                }
            }
        }
        m_prev = m_new;
        l_prev = l_prev * rescale + smem_red_sum[0];
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        partial_m[slot] = m_prev;
        partial_l[slot] = l_prev;
    }
    float* po = partial_o + static_cast<size_t>(slot) * head_dim;
    if (d0 < head_dim) po[d0] = acc0;
    if (d1 < head_dim) po[d1] = acc1;
}

// grid = (n_heads, 1, 1), block = (128, 1, 1)
extern "C" __global__ void attn_gqa_q8_reduce(
    const float* __restrict__ partial_m,
    const float* __restrict__ partial_l,
    const float* __restrict__ partial_o,
    const float* __restrict__ q_gate,
    float* __restrict__ out,
    int head_dim,
    int num_splits
) {
    int h = blockIdx.x;
    int d0 = threadIdx.x;
    int d1 = threadIdx.x + 128;
    __shared__ float smem_m[16];
    __shared__ float smem_w[16];
    __shared__ float smem_out[256];

    if (threadIdx.x < num_splits) {
        smem_m[threadIdx.x] = partial_m[h * num_splits + threadIdx.x];
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float gmax = -INFINITY;
        for (int s = 0; s < num_splits; ++s) gmax = fmaxf(gmax, smem_m[s]);
        float l_tot = 0.0f;
        for (int s = 0; s < num_splits; ++s) {
            float l_s = partial_l[h * num_splits + s];
            float w = (l_s > 0.0f && smem_m[s] > -INFINITY) ? expf(smem_m[s] - gmax) : 0.0f;
            smem_w[s] = w;
            l_tot += l_s * w;
        }
        float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
        for (int s = 0; s < num_splits; ++s) smem_w[s] *= inv_l;
    }
    __syncthreads();

    float acc0 = 0.0f, acc1 = 0.0f;
    for (int s = 0; s < num_splits; ++s) {
        float w = smem_w[s];
        if (w == 0.0f) continue;
        const float* po = partial_o + static_cast<size_t>(h * num_splits + s) * head_dim;
        if (d0 < head_dim) acc0 = fmaf(w, po[d0], acc0);
        if (d1 < head_dim) acc1 = fmaf(w, po[d1], acc1);
    }
    if (d0 < head_dim) smem_out[d0] = acc0;
    if (d1 < head_dim) smem_out[d1] = acc1;
    __syncthreads();
    hadamard_shared(smem_out, head_dim);

    float* out_head = out + static_cast<size_t>(h) * head_dim;
    const float* gate_head = q_gate ? (q_gate + static_cast<size_t>(h) * head_dim) : nullptr;
    if (d0 < head_dim) {
        float v = smem_out[d0];
        if (gate_head != nullptr) v *= d_sigmoid(gate_head[d0]);
        out_head[d0] = v;
    }
    if (d1 < head_dim) {
        float v = smem_out[d1];
        if (gate_head != nullptr) v *= d_sigmoid(gate_head[d1]);
        out_head[d1] = v;
    }
}
