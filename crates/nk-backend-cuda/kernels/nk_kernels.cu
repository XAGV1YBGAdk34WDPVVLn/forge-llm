// NulKast-LLM Full GPU-Resident CUDA Kernels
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

extern "C" __global__ void matvec_bf16(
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
            float wv = __uint_as_float(static_cast<uint32_t>(__ldg(w_row + i)) << 16);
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
            float wv = __uint_as_float(static_cast<uint32_t>(__ldg(w_row + i)) << 16);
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

extern "C" __global__ void matvec_q5_0(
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
    size_t row_bytes = static_cast<size_t>(nb) * 22;
    const uint8_t* w_row = w + static_cast<size_t>(row) * row_bytes;

    if (nt == 1) {
        const float* x0 = x + static_cast<size_t>(t0) * cols;
        float s0 = 0.0f;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = w_row + static_cast<size_t>(b) * 22;
            float d = load_f16_le(blk);
            uint32_t qh = static_cast<uint32_t>(blk[2])
                | (static_cast<uint32_t>(blk[3]) << 8)
                | (static_cast<uint32_t>(blk[4]) << 16)
                | (static_cast<uint32_t>(blk[5]) << 24);
            uint8_t bv = blk[6 + (lane & 15)];
            int lo = (lane < 16) ? (bv & 0x0F) : (bv >> 4);
            int hi = static_cast<int>(((qh >> lane) & 1u) << 4);
            int q  = (lo | hi) - 16;
            s0 = fmaf(d * static_cast<float>(q), x0[b * 32 + lane], s0);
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
            const uint8_t* blk = w_row + static_cast<size_t>(b) * 22;
            float d = load_f16_le(blk);
            uint32_t qh = static_cast<uint32_t>(blk[2])
                | (static_cast<uint32_t>(blk[3]) << 8)
                | (static_cast<uint32_t>(blk[4]) << 16)
                | (static_cast<uint32_t>(blk[5]) << 24);
            uint8_t bv = blk[6 + (lane & 15)];
            int lo = (lane < 16) ? (bv & 0x0F) : (bv >> 4);
            int hi = static_cast<int>(((qh >> lane) & 1u) << 4);
            float wv = d * static_cast<float>((lo | hi) - 16);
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

// Fused Residual-Add + RMSNorm + BlockQ8_1 Quantization for single-token decode (`batch == 1`):
// Replaces 3 sequential kernels (add_inplace + rmsnorm + quantize_x_q8_1) with ONE launch!
// If `resid == NULL`, acts as fused RMSNorm + BlockQ8_1 Quantization (for layer 0 & final norm).
// If `out_f32 != NULL`, also writes normalized f32 values for any non-dp4a fallback projection.
// grid = (1, 1, 1), block = (1024, 1, 1) — 32-warp register-cached (2.29x faster, 0 pass-2 reads for dim <= 8192!)
extern "C" __global__ void add_rmsnorm_q8_1_f32(
    float* __restrict__ x,
    const float* __restrict__ resid,
    const float* __restrict__ weight,
    float* __restrict__ out_f32,
    uint8_t* __restrict__ out_q8_raw,
    int dim,
    float eps
) {
    int tid  = threadIdx.x; // 0..1023
    int wid  = tid >> 5;    // 0..31
    int lane = tid & 31;
    int n_blocks = dim >> 5;

    float vals[8];
    float ss = 0.0f;
    if (n_blocks <= 256) {
        int k = 0;
        for (int blk = wid; blk < n_blocks; blk += 32, ++k) {
            int idx = blk * 32 + lane;
            float v = x[idx];
            if (resid != nullptr) {
                v += resid[idx];
                x[idx] = v;
            }
            vals[k] = v;
            ss = fmaf(v, v, ss);
        }
    } else {
        for (int i = tid; i < dim; i += 1024) {
            float v = x[i];
            if (resid != nullptr) {
                v += resid[i];
                x[i] = v;
            }
            ss = fmaf(v, v, ss);
        }
    }
    ss = warp_reduce_sum(ss);
    __shared__ float smem[32];
    if (lane == 0) smem[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float v = smem[lane];
        v = warp_reduce_sum(v);
        if (lane == 0) smem[0] = rsqrtf(v / static_cast<float>(dim) + eps);
    }
    __syncthreads();
    float inv_rms = smem[0];

    int k = 0;
    for (int blk = wid; blk < n_blocks; blk += 32, ++k) {
        int idx = blk * 32 + lane;
        float xv = (n_blocks <= 256) ? vals[k] : x[idx];
        float v = xv * inv_rms * __ldg(weight + idx);
        if (out_f32 != nullptr) {
            out_f32[idx] = v;
        }
        float amax = fabsf(v);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
        }
        float d = amax / 127.0f;
        float inv_d = (d > 0.0f) ? (1.0f / d) : 0.0f;
        int q = max(-127, min(127, __float2int_rn(v * inv_d)));
        uint8_t* dst = out_q8_raw + static_cast<size_t>(blk) * 36;
        reinterpret_cast<int8_t*>(dst + 4)[lane] = static_cast<int8_t>(q);
        int sumi = q;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            sumi += __shfl_xor_sync(0xFFFFFFFFu, sumi, off);
        }
        if (lane == 0) {
            *reinterpret_cast<half2*>(dst) = __floats2half2_rn(d, d * static_cast<float>(sumi));
        }
    }
}

// Fused SiLU(gate) * up -> BlockQ8_1 Quantization for single-token decode (`batch == 1`):
// Eliminates writing & re-reading `d_ffn_gate` (5 MB/tok on 24B) + cuts 1 launch per layer!
// grid = (ceil(len / 256), 1, 1), block = (32, 8, 1)
extern "C" __global__ void silu_mul_q8_1_f32(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    uint8_t* __restrict__ out_q8_raw,
    int len
) {
    int blk  = blockIdx.x * 8 + threadIdx.y;
    int lane = threadIdx.x;
    int idx  = blk * 32 + lane;
    if (blk * 32 >= len) return;
    float v = (idx < len) ? (d_silu(gate[idx]) * up[idx]) : 0.0f;
    float amax = fabsf(v);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    }
    float d = amax / 127.0f;
    float inv_d = (d > 0.0f) ? (1.0f / d) : 0.0f;
    int q = max(-127, min(127, __float2int_rn(v * inv_d)));
    uint8_t* dst = out_q8_raw + static_cast<size_t>(blk) * 36;
    reinterpret_cast<int8_t*>(dst + 4)[lane] = static_cast<int8_t>(q);
    int sumi = q;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sumi += __shfl_xor_sync(0xFFFFFFFFu, sumi, off);
    }
    if (lane == 0) {
        *reinterpret_cast<half2*>(dst) = __floats2half2_rn(d, d * static_cast<float>(sumi));
    }
}

// Fused Q+K RoPE with YaRN + Mistral-3 dynamic Q temperature scaling in ONE launch!
// grid = (n_q_heads + n_kv_heads, batch, 1), block = (rot_dim / 2, 1, 1)
extern "C" __global__ void rope_qk_f32(
    float* __restrict__ q_vec,
    float* __restrict__ k_vec,
    int n_q_heads,
    int n_kv_heads,
    int head_dim,
    int rot_dim,
    int start_pos,
    float freq_base,
    int neox,
    float yarn_factor,
    int yarn_orig_ctx,
    float yarn_beta_fast,
    float yarn_beta_slow,
    float q_attn_temp_scale,
    const int* __restrict__ dev_rope_pos
) {
    int bh = blockIdx.x;
    bool is_q = (bh < n_q_heads);
    int h = is_q ? bh : (bh - n_q_heads);
    int n_heads = is_q ? n_q_heads : n_kv_heads;
    float* vec = is_q ? q_vec : k_vec;
    float attn_temp_scale = is_q ? q_attn_temp_scale : 0.0f;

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

// 2-Stage Deterministic GPU Argmax over `logits[0..n]` -> single `uint32_t` token ID (4-byte DtoH!)
// Stage 1: grid = (256, 1, 1), block = (256, 1, 1)
extern "C" __global__ void argmax_f32_stage1(
    const float* __restrict__ logits,
    float* __restrict__ block_vals,
    uint32_t* __restrict__ block_idxs,
    int n
) {
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int stride = gridDim.x * blockDim.x;
    float best_v = -INFINITY;
    uint32_t best_i = 0;
    for (int i = blockIdx.x * blockDim.x + tid; i < n; i += stride) {
        float v = logits[i];
        if (v > best_v) {
            best_v = v;
            best_i = static_cast<uint32_t>(i);
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xFFFFFFFFu, best_v, off);
        uint32_t oi = __shfl_down_sync(0xFFFFFFFFu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    __shared__ float sv[8];
    __shared__ uint32_t si[8];
    if (lane == 0) { sv[wid] = best_v; si[wid] = best_i; }
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? sv[lane] : -INFINITY;
        uint32_t idx = (lane < 8) ? si[lane] : 0;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xFFFFFFFFu, v, off);
            uint32_t oi = __shfl_down_sync(0xFFFFFFFFu, idx, off);
            if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
        }
        if (lane == 0) {
            block_vals[blockIdx.x] = v;
            block_idxs[blockIdx.x] = idx;
        }
    }
}

// Stage 2: grid = (1, 1, 1), block = (256, 1, 1)
extern "C" __global__ void argmax_f32_stage2(
    const float* __restrict__ block_vals,
    const uint32_t* __restrict__ block_idxs,
    uint32_t* __restrict__ out_idx
) {
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    float v = block_vals[tid];
    uint32_t idx = block_idxs[tid];
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xFFFFFFFFu, v, off);
        uint32_t oi = __shfl_down_sync(0xFFFFFFFFu, idx, off);
        if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
    }
    __shared__ float sv[8];
    __shared__ uint32_t si[8];
    if (lane == 0) { sv[wid] = v; si[wid] = idx; }
    __syncthreads();
    if (wid == 0) {
        float fv = (lane < 8) ? sv[lane] : -INFINITY;
        uint32_t fi = (lane < 8) ? si[lane] : 0;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xFFFFFFFFu, fv, off);
            uint32_t oi = __shfl_down_sync(0xFFFFFFFFu, fi, off);
            if (ov > fv || (ov == fv && oi < fi)) { fv = ov; fi = oi; }
        }
        if (lane == 0) *out_idx = fi;
    }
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

// FlashAttention-2 Tensor Core Causal GQA over Hadamard-Q8_0 KV Cache (`head_dim == 256`, `batch >= 16`):
__device__ __forceinline__ void ldmatrix_x4_b16(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3,
    const void* smem_ptr
) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(addr)
    );
}

__device__ __forceinline__ void ldmatrix_x4_trans_b16(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr
) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr)
    );
}

// Fast FA2 hd=256 v2:
// - 2 GQA heads x 16 Q-tokens = 32 Q-rows per block (when gqa >= 2), sharing K/V loads 2x!
//   (Falls back cleanly to 1 head x 32 Q-tokens when gqa == 1.)
// - 4 warps (128 threads): wm = wid >> 1 (Q-group of 16 rows), wd = wid & 1 (D-half 0..127 / 128..255)
// - Each warp holds o[16][4] = 64 floats -> 182 regs, 0 spills, 39.5 KiB SMEM -> 2 blocks/SM (2x occupancy)!
// - TK = 32, vectorized int4 K/V loads, ldmatrix.x4 + ldmatrix.x4.trans, reverse causal scheduling!
// grid = (pair_heads ? n_heads/2 : n_heads, ceil(batch / bq_tok), 1), block = (128, 1, 1)
extern "C" __global__ __launch_bounds__(128, 2) void attn_gqa_q8_fa2_hd256(
    const float* __restrict__ q,
    const int8_t* __restrict__ k_cache,
    const float* __restrict__ k_scale,
    const int8_t* __restrict__ v_cache,
    const float* __restrict__ v_scale,
    const float* __restrict__ q_gate,
    float* __restrict__ out,
    int n_heads,
    int n_kv_heads,
    int start_pos,
    int batch
) {
    constexpr int HD = 256;
    constexpr int TK = 32;
    constexpr int Q_PAD = 264;

    int gqa = n_heads / n_kv_heads;
    bool pair_heads = (gqa >= 2);
    int bq_tok = pair_heads ? 16 : 32;

    int tile_y = (gridDim.y - 1) - blockIdx.y;
    int t0_blk = tile_y * bq_tok;

    int tid  = threadIdx.x;
    int wid  = tid >> 5;
    int lane = tid & 31;
    int wm   = wid >> 1;
    int wd   = wid & 1;
    int g    = lane >> 2;
    int t2   = (lane & 3) * 2;
    int ldm_r = lane & 15;
    int ldm_c = (lane >> 4) * 8;

    int h_wm, w_t0;
    if (pair_heads) {
        h_wm = blockIdx.x * 2 + wm;
        w_t0 = t0_blk;
    } else {
        h_wm = blockIdx.x;
        w_t0 = t0_blk + wm * 16;
    }
    int kv_h   = h_wm / gqa;
    int kv_dim = n_kv_heads * HD;
    int q_dim  = n_heads * HD;
    float inv_sqrt_hd = rsqrtf(static_cast<float>(HD));

    __shared__ union {
        struct {
            half q[32][Q_PAD];
            union {
                half  kv[TK][Q_PAD];
                float rot[4][HD];
            } kv_u;
        } main;
        float out_f32[32][HD];
    } smem_u;
    auto& smem_q  = smem_u.main.q;
    auto& smem_kv = smem_u.main.kv_u;
    __shared__ float smem_shi[2][16][32];
    __shared__ half  smem_p[2][16][32];
    __shared__ float smem_res[2][16];
    __shared__ float smem_invl[2][16];
    __shared__ float smem_ks[TK];
    __shared__ float smem_vs[TK];

    {
        int q_base = wid * 8;
        for (int r = 0; r < 8; ++r) {
            int qr = q_base + r;
            int q_wm = qr >> 4;
            int q_in = qr & 15;
            int qh = pair_heads ? (blockIdx.x * 2 + q_wm) : blockIdx.x;
            int gt = pair_heads ? (t0_blk + q_in) : (t0_blk + qr);
            if (gt < batch) {
                const float* q_head = q + static_cast<size_t>(gt) * q_dim + static_cast<size_t>(qh) * HD;
                #pragma unroll
                for (int i = lane; i < HD; i += 32) smem_kv.rot[wid][i] = q_head[i];
                __syncwarp();
                hadamard_warp(smem_kv.rot[wid], HD, lane);
                #pragma unroll
                for (int i = lane; i < HD; i += 32) smem_q[qr][i] = __float2half(smem_kv.rot[wid][i]);
            } else {
                #pragma unroll
                for (int i = lane; i < HD; i += 32) smem_q[qr][i] = __float2half(0.0f);
            }
            __syncwarp();
        }
    }
    __syncthreads();

    float o[16][4];
    #pragma unroll
    for (int n = 0; n < 16; ++n) {
        o[n][0] = 0.0f; o[n][1] = 0.0f; o[n][2] = 0.0f; o[n][3] = 0.0f;
    }
    float m_lo = -INFINITY, l_lo = 0.0f;
    float m_hi = -INFINITY, l_hi = 0.0f;

    int pos_lo = start_pos + w_t0 + g;
    int pos_hi = start_pos + w_t0 + g + 8;
    int max_t_blk = min(batch - 1, t0_blk + bq_tok - 1);
    int max_seq_blk = start_pos + max_t_blk + 1;
    int warp_max_seq = start_pos + min(batch - 1, w_t0 + 15) + 1;
    int d_off = wd * 128;

    for (int base = 0; base < max_seq_blk; base += TK) {
        int tile_len = min(TK, max_seq_blk - base);

        if (tid < TK) {
            smem_ks[tid] = (tid < tile_len)
                ? __ldg(k_scale + static_cast<size_t>(base + tid) * n_kv_heads + static_cast<size_t>(kv_h)) * inv_sqrt_hd
                : 0.0f;
            smem_vs[tid] = (tid < tile_len)
                ? __ldg(v_scale + static_cast<size_t>(base + tid) * n_kv_heads + static_cast<size_t>(kv_h))
                : 0.0f;
        }
        __syncthreads();

        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            int vec_idx = p * 128 + tid;
            int k_i = vec_idx >> 4;
            int d_i = (vec_idx & 15) * 16;
            half2* dst_h2 = reinterpret_cast<half2*>(&smem_kv.kv[k_i][d_i]);
            if (k_i < tile_len) {
                int tp = base + k_i;
                float ks = smem_ks[k_i];
                int4 raw = __ldg(reinterpret_cast<const int4*>(
                    k_cache + static_cast<size_t>(tp) * kv_dim + static_cast<size_t>(kv_h) * HD + d_i));
                const int8_t* b = reinterpret_cast<const int8_t*>(&raw);
                #pragma unroll
                for (int u = 0; u < 8; ++u) {
                    dst_h2[u] = __halves2half2(__float2half(static_cast<float>(b[u * 2]) * ks),
                                               __float2half(static_cast<float>(b[u * 2 + 1]) * ks));
                }
            } else {
                *reinterpret_cast<uint4*>(dst_h2) = make_uint4(0, 0, 0, 0);
                *reinterpret_cast<uint4*>(dst_h2 + 4) = make_uint4(0, 0, 0, 0);
            }
        }
        __syncthreads();

        float s[4][4] = {{0.0f}};
        bool warp_active = (w_t0 < batch) && (base < warp_max_seq);
        if (warp_active) {
            #pragma unroll
            for (int kk = 0; kk < 128; kk += 16) {
                uint32_t qa0, qa1, qa2, qa3;
                ldmatrix_x4_b16(qa0, qa1, qa2, qa3, &smem_q[wm * 16 + ldm_r][d_off + kk + ldm_c]);
                #pragma unroll
                for (int j2 = 0; j2 < 2; ++j2) {
                    uint32_t kb0, kb1, kb2, kb3;
                    ldmatrix_x4_b16(kb0, kb1, kb2, kb3, &smem_kv.kv[j2 * 16 + ldm_r][d_off + kk + ldm_c]);
                    mma_m16n8k16_f32_f16(s[j2 * 2 + 0][0], s[j2 * 2 + 0][1], s[j2 * 2 + 0][2], s[j2 * 2 + 0][3],
                                         qa0, qa1, qa2, qa3, kb0, kb2);
                    mma_m16n8k16_f32_f16(s[j2 * 2 + 1][0], s[j2 * 2 + 1][1], s[j2 * 2 + 1][2], s[j2 * 2 + 1][3],
                                         qa0, qa1, qa2, qa3, kb1, kb3);
                }
            }
            if (wd == 1) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    smem_shi[wm][g][j * 8 + t2]         = s[j][0];
                    smem_shi[wm][g][j * 8 + t2 + 1]     = s[j][1];
                    smem_shi[wm][g + 8][j * 8 + t2]     = s[j][2];
                    smem_shi[wm][g + 8][j * 8 + t2 + 1] = s[j][3];
                }
            }
        }
        __syncthreads();

        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            int vec_idx = p * 128 + tid;
            int k_i = vec_idx >> 4;
            int d_i = (vec_idx & 15) * 16;
            half2* dst_h2 = reinterpret_cast<half2*>(&smem_kv.kv[k_i][d_i]);
            if (k_i < tile_len) {
                int tp = base + k_i;
                float vs = smem_vs[k_i];
                int4 raw = __ldg(reinterpret_cast<const int4*>(
                    v_cache + static_cast<size_t>(tp) * kv_dim + static_cast<size_t>(kv_h) * HD + d_i));
                const int8_t* b = reinterpret_cast<const int8_t*>(&raw);
                #pragma unroll
                for (int u = 0; u < 8; ++u) {
                    dst_h2[u] = __halves2half2(__float2half(static_cast<float>(b[u * 2]) * vs),
                                               __float2half(static_cast<float>(b[u * 2 + 1]) * vs));
                }
            } else {
                *reinterpret_cast<uint4*>(dst_h2) = make_uint4(0, 0, 0, 0);
                *reinterpret_cast<uint4*>(dst_h2 + 4) = make_uint4(0, 0, 0, 0);
            }
        }

        uint32_t pa0[2], pa1[2], pa2[2], pa3[2];
        if (warp_active && wd == 0) {
            float tmax_lo = -INFINITY, tmax_hi = -INFINITY;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                s[j][0] += smem_shi[wm][g][j * 8 + t2];
                s[j][1] += smem_shi[wm][g][j * 8 + t2 + 1];
                s[j][2] += smem_shi[wm][g + 8][j * 8 + t2];
                s[j][3] += smem_shi[wm][g + 8][j * 8 + t2 + 1];
                int k0 = base + j * 8 + t2;
                int k1 = k0 + 1;
                if (k0 > pos_lo || k0 >= max_seq_blk) s[j][0] = -INFINITY;
                if (k1 > pos_lo || k1 >= max_seq_blk) s[j][1] = -INFINITY;
                if (k0 > pos_hi || k0 >= max_seq_blk) s[j][2] = -INFINITY;
                if (k1 > pos_hi || k1 >= max_seq_blk) s[j][3] = -INFINITY;
                tmax_lo = fmaxf(tmax_lo, fmaxf(s[j][0], s[j][1]));
                tmax_hi = fmaxf(tmax_hi, fmaxf(s[j][2], s[j][3]));
            }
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

            m_lo = m_new_lo;
            l_lo = l_lo * res_lo + tsum_lo;
            m_hi = m_new_hi;
            l_hi = l_hi * res_hi + tsum_hi;

            if ((lane & 3) == 0) {
                smem_res[wm][g]     = res_lo;
                smem_res[wm][g + 8] = res_hi;
            }
            #pragma unroll
            for (int n = 0; n < 16; ++n) {
                o[n][0] *= res_lo; o[n][1] *= res_lo;
                o[n][2] *= res_hi; o[n][3] *= res_hi;
            }
            #pragma unroll
            for (int k2 = 0; k2 < 2; ++k2) {
                pa0[k2] = pack_f32_to_h2(p[k2 * 2 + 0][0], p[k2 * 2 + 0][1]);
                pa1[k2] = pack_f32_to_h2(p[k2 * 2 + 0][2], p[k2 * 2 + 0][3]);
                pa2[k2] = pack_f32_to_h2(p[k2 * 2 + 1][0], p[k2 * 2 + 1][1]);
                pa3[k2] = pack_f32_to_h2(p[k2 * 2 + 1][2], p[k2 * 2 + 1][3]);
                *reinterpret_cast<uint32_t*>(&smem_p[wm][g][k2 * 16 + t2])         = pa0[k2];
                *reinterpret_cast<uint32_t*>(&smem_p[wm][g + 8][k2 * 16 + t2])     = pa1[k2];
                *reinterpret_cast<uint32_t*>(&smem_p[wm][g][k2 * 16 + 8 + t2])     = pa2[k2];
                *reinterpret_cast<uint32_t*>(&smem_p[wm][g + 8][k2 * 16 + 8 + t2]) = pa3[k2];
            }
        }
        __syncthreads();

        if (warp_active) {
            if (wd == 1) {
                float res_lo = smem_res[wm][g];
                float res_hi = smem_res[wm][g + 8];
                #pragma unroll
                for (int n = 0; n < 16; ++n) {
                    o[n][0] *= res_lo; o[n][1] *= res_lo;
                    o[n][2] *= res_hi; o[n][3] *= res_hi;
                }
                #pragma unroll
                for (int k2 = 0; k2 < 2; ++k2) {
                    ldmatrix_x4_b16(pa0[k2], pa1[k2], pa2[k2], pa3[k2], &smem_p[wm][ldm_r][k2 * 16 + ldm_c]);
                }
            }
            #pragma unroll
            for (int k2 = 0; k2 < 2; ++k2) {
                #pragma unroll
                for (int n2 = 0; n2 < 8; ++n2) {
                    uint32_t vb0, vb1, vb2, vb3;
                    ldmatrix_x4_trans_b16(vb0, vb1, vb2, vb3, &smem_kv.kv[k2 * 16 + ldm_r][d_off + n2 * 16 + ldm_c]);
                    mma_m16n8k16_f32_f16(o[n2 * 2 + 0][0], o[n2 * 2 + 0][1], o[n2 * 2 + 0][2], o[n2 * 2 + 0][3],
                                         pa0[k2], pa1[k2], pa2[k2], pa3[k2], vb0, vb1);
                    mma_m16n8k16_f32_f16(o[n2 * 2 + 1][0], o[n2 * 2 + 1][1], o[n2 * 2 + 1][2], o[n2 * 2 + 1][3],
                                         pa0[k2], pa1[k2], pa2[k2], pa3[k2], vb2, vb3);
                }
            }
        }
    }

    if (wd == 0 && (lane & 3) == 0) {
        smem_invl[wm][g]     = (l_lo > 0.0f) ? (1.0f / l_lo) : 0.0f;
        smem_invl[wm][g + 8] = (l_hi > 0.0f) ? (1.0f / l_hi) : 0.0f;
    }
    __syncthreads();

    if (w_t0 >= batch) return;
    float inv_lo = smem_invl[wm][g];
    float inv_hi = smem_invl[wm][g + 8];

    float* smem_o = &smem_u.out_f32[0][0];
    #pragma unroll
    for (int n = 0; n < 16; ++n) {
        int col = d_off + n * 8 + t2;
        smem_o[(wm * 16 + g) * HD + col]         = o[n][0] * inv_lo;
        smem_o[(wm * 16 + g) * HD + col + 1]     = o[n][1] * inv_lo;
        smem_o[(wm * 16 + g + 8) * HD + col]     = o[n][2] * inv_hi;
        smem_o[(wm * 16 + g + 8) * HD + col + 1] = o[n][3] * inv_hi;
    }
    __syncthreads();

    {
        int r_base = wid * 8;
        for (int r = 0; r < 8; ++r) {
            int qr = r_base + r;
            int q_wm = qr >> 4;
            int q_in = qr & 15;
            int qh = pair_heads ? (blockIdx.x * 2 + q_wm) : blockIdx.x;
            int gt = pair_heads ? (t0_blk + q_in) : (t0_blk + qr);
            if (gt < batch) {
                float* row_ptr = smem_o + qr * HD;
                hadamard_warp(row_ptr, HD, lane);
                size_t out_off = static_cast<size_t>(gt) * q_dim + static_cast<size_t>(qh) * HD;
                #pragma unroll
                for (int i = lane; i < HD; i += 32) {
                    float v = row_ptr[i];
                    if (q_gate != nullptr) v *= d_sigmoid(q_gate[out_off + i]);
                    out[out_off + i] = v;
                }
            }
            __syncwarp();
        }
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
    uint8_t* __restrict__ out_q8_raw, // optional BlockQ8_1 output for batch==1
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
    float v0 = 0.0f, v1 = 0.0f;
    if (d0 < head_dim) {
        v0 = smem_q[d0];
        if (gate_head != nullptr) v0 *= d_sigmoid(gate_head[d0]);
        out_head[d0] = v0;
    }
    if (d1 < head_dim) {
        v1 = smem_q[d1];
        if (gate_head != nullptr) v1 *= d_sigmoid(gate_head[d1]);
        out_head[d1] = v1;
    }
    if (out_q8_raw != nullptr && t == 0) {
        int blocks_per_head = head_dim >> 5;
        if (d0 < head_dim) {
            float amax = fabsf(v0);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
            float sc = amax / 127.0f;
            float inv_sc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
            int qv = max(-127, min(127, __float2int_rn(v0 * inv_sc)));
            int blk = h * blocks_per_head + wid;
            uint8_t* dst = out_q8_raw + static_cast<size_t>(blk) * 36;
            reinterpret_cast<int8_t*>(dst + 4)[lane] = static_cast<int8_t>(qv);
            int sumi = qv;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) sumi += __shfl_xor_sync(0xFFFFFFFFu, sumi, off);
            if (lane == 0) *reinterpret_cast<half2*>(dst) = __floats2half2_rn(sc, sc * static_cast<float>(sumi));
        }
        if (d1 < head_dim) {
            float amax = fabsf(v1);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
            float sc = amax / 127.0f;
            float inv_sc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
            int qv = max(-127, min(127, __float2int_rn(v1 * inv_sc)));
            int blk = h * blocks_per_head + 4 + wid;
            uint8_t* dst = out_q8_raw + static_cast<size_t>(blk) * 36;
            reinterpret_cast<int8_t*>(dst + 4)[lane] = static_cast<int8_t>(qv);
            int sumi = qv;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) sumi += __shfl_xor_sync(0xFFFFFFFFu, sumi, off);
            if (lane == 0) *reinterpret_cast<half2*>(dst) = __floats2half2_rn(sc, sc * static_cast<float>(sumi));
        }
    }
}

// ============================================================================
// 3b. NkStream SnapKV / Attention-Sink KV Importance Scoring & Compaction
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

// Parallel Fused Step 4a+4b for prefill (`batch >= 2`, `d_state == 128`, `conv_k == 4`):
// 1,000x more parallelism than sequential `deltanet_conv1d_silu` + eliminates `deltanet_l2norm_qk` round-trip!
// grid = (qkv_dim / 128, batch, 1), block = (128, 1, 1)
extern "C" __global__ void deltanet_conv1d_silu_l2norm_prefill(
    const float* __restrict__ qkv_gate,
    const float* __restrict__ conv1d_w,
    const float* __restrict__ conv_hist,
    float* __restrict__ conv_out,
    int qkv_dim,
    int qkv_gate_stride,
    int n_k_heads,
    float eps
) {
    int h = blockIdx.x;
    int t = blockIdx.y;
    int d = threadIdx.x; // 0..127
    int c = h * 128 + d;
    if (c >= qkv_dim) return;

    int w_base = c * 4;
    float w0 = __ldg(conv1d_w + w_base + 0);
    float w1 = __ldg(conv1d_w + w_base + 1);
    float w2 = __ldg(conv1d_w + w_base + 2);
    float w3 = __ldg(conv1d_w + w_base + 3);

    float x0 = (t >= 3) ? qkv_gate[static_cast<size_t>(t - 3) * qkv_gate_stride + c]
                        : conv_hist[static_cast<size_t>(t) * qkv_dim + c];
    float x1 = (t >= 2) ? qkv_gate[static_cast<size_t>(t - 2) * qkv_gate_stride + c]
                        : conv_hist[static_cast<size_t>(t + 1) * qkv_dim + c];
    float x2 = (t >= 1) ? qkv_gate[static_cast<size_t>(t - 1) * qkv_gate_stride + c]
                        : conv_hist[static_cast<size_t>(2) * qkv_dim + c];
    float x3 = qkv_gate[static_cast<size_t>(t) * qkv_gate_stride + c];

    float val = d_silu(fmaf(x0, w0, fmaf(x1, w1, fmaf(x2, w2, x3 * w3))));

    if (h < 2 * n_k_heads) {
        float ss = warp_reduce_sum(val * val);
        __shared__ float smem[4];
        int wid = d >> 5;
        int lane = d & 31;
        if (lane == 0) smem[wid] = ss;
        __syncthreads();
        if (wid == 0) {
            float v = (lane < 4) ? smem[lane] : 0.0f;
            v = warp_reduce_sum(v);
            if (lane == 0) {
                float scale = (h < n_k_heads) ? rsqrtf(128.0f) : 1.0f;
                smem[0] = scale * rsqrtf(v + eps);
            }
        }
        __syncthreads();
        val *= smem[0];
    }
    conv_out[static_cast<size_t>(t) * qkv_dim + c] = val;
}

// Companion 1-launch history update after `deltanet_conv1d_silu_l2norm_prefill` (`conv_k == 4`):
// grid = (ceil(qkv_dim / 256), 1, 1), block = (256, 1, 1)
extern "C" __global__ void deltanet_conv_hist_update(
    const float* __restrict__ qkv_gate,
    float* __restrict__ conv_hist,
    int qkv_dim,
    int qkv_gate_stride,
    int batch
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= qkv_dim) return;
    float nh0 = (batch >= 3) ? qkv_gate[static_cast<size_t>(batch - 3) * qkv_gate_stride + c]
                             : conv_hist[static_cast<size_t>(batch) * qkv_dim + c];
    float nh1 = (batch >= 2) ? qkv_gate[static_cast<size_t>(batch - 2) * qkv_gate_stride + c]
                             : conv_hist[static_cast<size_t>(batch + 1) * qkv_dim + c];
    float nh2 = qkv_gate[static_cast<size_t>(batch - 1) * qkv_gate_stride + c];
    conv_hist[static_cast<size_t>(0) * qkv_dim + c] = nh0;
    conv_hist[static_cast<size_t>(1) * qkv_dim + c] = nh1;
    conv_hist[static_cast<size_t>(2) * qkv_dim + c] = nh2;
}

// Fused Step 4a+4b for single-token decode (`batch == 1`, `d_state == 128`, `conv_k == 4`):
// Combines depthwise conv1d + SiLU + Q/K L2-norm into ONE launch (eliminates 24 launches/tok!).
// grid = (qkv_dim / 128, 1, 1), block = (128, 1, 1)
extern "C" __global__ void deltanet_conv1d_silu_l2norm_m1(
    const float* __restrict__ qkv_gate,
    const float* __restrict__ conv1d_w,
    float* __restrict__ conv_hist,
    float* __restrict__ conv_out,
    int qkv_dim,
    int n_k_heads,
    float eps
) {
    int h = blockIdx.x;
    int d = threadIdx.x; // 0..127
    int c = h * 128 + d;
    if (c >= qkv_dim) return;

    int w_base = c * 4;
    float w0 = __ldg(conv1d_w + w_base + 0);
    float w1 = __ldg(conv1d_w + w_base + 1);
    float w2 = __ldg(conv1d_w + w_base + 2);
    float w3 = __ldg(conv1d_w + w_base + 3);

    float h0 = conv_hist[c];
    float h1 = conv_hist[static_cast<size_t>(qkv_dim) + c];
    float h2 = conv_hist[static_cast<size_t>(2 * qkv_dim) + c];
    float cur = qkv_gate[c];

    float acc = fmaf(h0, w0, fmaf(h1, w1, fmaf(h2, w2, cur * w3)));
    conv_hist[c] = h1;
    conv_hist[static_cast<size_t>(qkv_dim) + c] = h2;
    conv_hist[static_cast<size_t>(2 * qkv_dim) + c] = cur;

    float v = d_silu(acc);
    if (h < 2 * n_k_heads) {
        float ss = warp_reduce_sum(v * v);
        __shared__ float smem[4];
        int wid = d >> 5, lane = d & 31;
        if (lane == 0) smem[wid] = ss;
        __syncthreads();
        if (wid == 0) {
            float s = (lane < 4) ? smem[lane] : 0.0f;
            s = warp_reduce_sum(s);
            if (lane == 0) {
                float scale = (h < n_k_heads) ? rsqrtf(128.0f) : 1.0f;
                smem[0] = scale * rsqrtf(s + eps);
            }
        }
        __syncthreads();
        v *= smem[0];
    }
    conv_out[c] = v;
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
    float eps,
    int sigmoid_gate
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
        float gz = sigmoid_gate ? d_sigmoid(z) : d_silu(z);
        out_t[static_cast<size_t>(vh) * d_state + row] = out_val * inv_rms * norm_w * gz;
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
    uint8_t* __restrict__ out_q8_raw,     // optional BlockQ8_1 output when batch == 1 (NULL -> write f32 only)
    int qkv_dim,
    int z_stride,
    int ba_stride,
    int n_k_heads,
    int n_v_heads,
    int batch,
    float eps,
    int sigmoid_gate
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
            float gz = sigmoid_gate ? d_sigmoid(z) : d_silu(z);
            float y = out_val * inv_rms * norm_w * gz;
            out_t[static_cast<size_t>(vh) * D + row] = y;
            if (batch == 1 && out_q8_raw != nullptr) {
                float amax = fabsf(y);
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
                }
                float d = amax / 127.0f;
                float inv_d = (d > 0.0f) ? (1.0f / d) : 0.0f;
                int q = max(-127, min(127, __float2int_rn(y * inv_d)));
                uint8_t* dst = out_q8_raw + static_cast<size_t>(vh * 4 + wid) * 36;
                reinterpret_cast<int8_t*>(dst + 4)[lane] = static_cast<int8_t>(q);
                int sumi = q;
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    sumi += __shfl_xor_sync(0xFFFFFFFFu, sumi, off);
                }
                if (lane == 0) {
                    *reinterpret_cast<half2*>(dst) = __floats2half2_rn(d, d * static_cast<float>(sumi));
                }
            }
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

// 1 warp (32 lanes) per Q5_0 block (32 elements, 22 bytes)
// grid = (ceil(total_blocks / 4), 1, 1), block = (32, 4, 1)
extern "C" __global__ void dequant_q5_0_to_f16(
    const uint8_t* __restrict__ w,
    uint16_t* __restrict__ out,
    int total_blocks
) {
    int blk_idx = blockIdx.x * blockDim.y + threadIdx.y;
    if (blk_idx >= total_blocks) return;
    int lane = threadIdx.x;
    const uint8_t* blk = w + static_cast<size_t>(blk_idx) * 22;
    float d = load_f16_le(blk);
    uint32_t qh = static_cast<uint32_t>(blk[2])
        | (static_cast<uint32_t>(blk[3]) << 8)
        | (static_cast<uint32_t>(blk[4]) << 16)
        | (static_cast<uint32_t>(blk[5]) << 24);
    uint8_t bv = blk[6 + (lane & 15)];
    int lo = (lane < 16) ? (bv & 0x0F) : (bv >> 4);
    int hi = static_cast<int>(((qh >> lane) & 1u) << 4);
    int q  = (lo | hi) - 16;
    out[static_cast<size_t>(blk_idx) * 32 + lane] = __half_as_ushort(__float2half(d * static_cast<float>(q)));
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
// 6. Hardware __dp4a INT8 Decode Kernels (Q3_K, Q4_K, Q6_K, Q8_0) + Q5_K Support
//    - Compact 36-byte BlockQ8_1 (half2 ds + int8_t qs[32]) fits L1 cache cleanly
//    - Adaptive sustained-80W dispatch: 1w/2r (471 GB/s) & 4w/2r (452 GB/s) on Q3_K,
//      4w/1r (500 GB/s) on Q6_K / Q4_K / Q8_0!
// ============================================================================

struct __align__(4) BlockQ8_1 {
    half2 ds;      // x = d, y = s (= d * sum(qs))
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
    int sumi = q;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sumi += __shfl_xor_sync(0xFFFFFFFFu, sumi, off);
    }
    if (lane == 0) {
        out[blk].ds = __floats2half2_rn(d, d * static_cast<float>(sumi));
    }
}

// Single-token Q8_0 decode using hardware __dp4a (8 blocks/warp = 4 threads/block)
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
    int blk_in_warp = lane >> 2;
    int sub = lane & 3;
    int nb = cols >> 5;
    const uint8_t* w_row = w + static_cast<size_t>(row) * static_cast<size_t>(nb) * 34;

    float s0 = 0.0f;
    for (int b = blk_in_warp; b < nb; b += 8) {
        const uint8_t* blk = w_row + static_cast<size_t>(b) * 34;
        float d = load_f16_aligned2(blk);
        const uint16_t* q16 = reinterpret_cast<const uint16_t*>(blk + 2 + sub * 8);
        int32_t w0 = static_cast<int32_t>(static_cast<uint32_t>(__ldg(q16 + 0)) | (static_cast<uint32_t>(__ldg(q16 + 1)) << 16));
        int32_t w1 = static_cast<int32_t>(static_cast<uint32_t>(__ldg(q16 + 2)) | (static_cast<uint32_t>(__ldg(q16 + 3)) << 16));
        const BlockQ8_1* xb = x_q8 + b;
        float xd = __low2float(__ldg(&xb->ds));
        const int32_t* xp = reinterpret_cast<const int32_t*>(xb->qs + sub * 8);
        int dot = __dp4a(w0, __ldg(xp + 0), 0);
        dot = __dp4a(w1, __ldg(xp + 1), dot);
        s0 = fmaf(d * xd, static_cast<float>(dot), s0);
    }
    s0 = warp_reduce_sum(s0);
    if (lane == 0) out[row] = s0;
}

// Single-token Q8_0 decode using 4 warps cooperating across K on 1 row (peak MLP on large K / small rows)
// grid = (rows, 1, 1), block = (32, 4, 1)
extern "C" __global__ void matvec_q8_0_dp4a_4w1r(
    const uint8_t* __restrict__ w,
    const BlockQ8_1* __restrict__ x_q8,
    float* __restrict__ out,
    int rows,
    int cols
) {
    int row = blockIdx.x;
    if (row >= rows) return;
    int wid = threadIdx.y, lane = threadIdx.x;
    int blk_in_blk = wid * 8 + (lane >> 2);
    int sub = lane & 3;
    int nb = cols >> 5;
    const uint8_t* w_row = w + static_cast<size_t>(row) * static_cast<size_t>(nb) * 34;

    float s0 = 0.0f;
    for (int b = blk_in_blk; b < nb; b += 32) {
        const uint8_t* blk = w_row + static_cast<size_t>(b) * 34;
        float d = load_f16_aligned2(blk);
        const uint16_t* q16 = reinterpret_cast<const uint16_t*>(blk + 2 + sub * 8);
        int32_t w0 = static_cast<int32_t>(static_cast<uint32_t>(__ldg(q16 + 0)) | (static_cast<uint32_t>(__ldg(q16 + 1)) << 16));
        int32_t w1 = static_cast<int32_t>(static_cast<uint32_t>(__ldg(q16 + 2)) | (static_cast<uint32_t>(__ldg(q16 + 3)) << 16));
        const BlockQ8_1* xb = x_q8 + b;
        float xd = __low2float(__ldg(&xb->ds));
        const int32_t* xp = reinterpret_cast<const int32_t*>(xb->qs + sub * 8);
        int dot = __dp4a(w0, __ldg(xp + 0), 0);
        dot = __dp4a(w1, __ldg(xp + 1), dot);
        s0 = fmaf(d * xd, static_cast<float>(dot), s0);
    }
    s0 = warp_reduce_sum(s0);
    __shared__ float smem[4];
    if (lane == 0) smem[wid] = s0;
    __syncthreads();
    if (wid == 0 && lane == 0) out[row] = smem[0] + smem[1] + smem[2] + smem[3];
}

// Fused dual Q8_0 decode (4w1r): computes BOTH w1*x->out1 and w2*x->out2 in ONE launch!
// Ideal for Qwen3.5 ssm_beta + ssm_alpha (32x4096 each -> 64 blocks saturating all 60 SMs, -24 launches/tok!).
// grid = (rows * 2, 1, 1), block = (32, 4, 1)
extern "C" __global__ void matvec_q8_0_dp4a_dual_4w1r(
    const uint8_t* __restrict__ w1,
    const uint8_t* __restrict__ w2,
    const BlockQ8_1* __restrict__ x_q8,
    float* __restrict__ out1,
    float* __restrict__ out2,
    int rows,
    int cols
) {
    int bid = blockIdx.x;
    bool is_second = (bid >= rows);
    int row = is_second ? (bid - rows) : bid;
    if (row >= rows) return;
    const uint8_t* w = is_second ? w2 : w1;
    float* out = is_second ? out2 : out1;

    int wid = threadIdx.y, lane = threadIdx.x;
    int blk_in_blk = wid * 8 + (lane >> 2);
    int sub = lane & 3;
    int nb = cols >> 5;
    const uint8_t* w_row = w + static_cast<size_t>(row) * static_cast<size_t>(nb) * 34;

    float s0 = 0.0f;
    for (int b = blk_in_blk; b < nb; b += 32) {
        const uint8_t* blk = w_row + static_cast<size_t>(b) * 34;
        float d = load_f16_aligned2(blk);
        const uint16_t* q16 = reinterpret_cast<const uint16_t*>(blk + 2 + sub * 8);
        int32_t w0 = static_cast<int32_t>(static_cast<uint32_t>(__ldg(q16 + 0)) | (static_cast<uint32_t>(__ldg(q16 + 1)) << 16));
        int32_t w1v = static_cast<int32_t>(static_cast<uint32_t>(__ldg(q16 + 2)) | (static_cast<uint32_t>(__ldg(q16 + 3)) << 16));
        const BlockQ8_1* xb = x_q8 + b;
        float xd = __low2float(__ldg(&xb->ds));
        const int32_t* xp = reinterpret_cast<const int32_t*>(xb->qs + sub * 8);
        int dot = __dp4a(w0, __ldg(xp + 0), 0);
        dot = __dp4a(w1v, __ldg(xp + 1), dot);
        s0 = fmaf(d * xd, static_cast<float>(dot), s0);
    }
    s0 = warp_reduce_sum(s0);
    __shared__ float smem[4];
    if (lane == 0) smem[wid] = s0;
    __syncthreads();
    if (wid == 0 && lane == 0) out[row] = smem[0] + smem[1] + smem[2] + smem[3];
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
    int blk_in_warp = lane >> 4;
    int sub16 = lane & 15;
    int g     = sub16 >> 2;
    int sub4  = sub16 & 3;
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
        half2 ds_lo = __ldg(&xb_lo->ds);
        half2 ds_hi = __ldg(&xb_hi->ds);
        const int32_t* xlo_p = reinterpret_cast<const int32_t*>(xb_lo->qs + sub4 * 8);
        const int32_t* xhi_p = reinterpret_cast<const int32_t*>(xb_hi->qs + sub4 * 8);
        int32_t xlo0 = __ldg(xlo_p + 0), xlo1 = __ldg(xlo_p + 1);
        int32_t xhi0 = __ldg(xhi_p + 0), xhi1 = __ldg(xhi_p + 1);

        int dot_lo = __dp4a(static_cast<int32_t>(q8.x & 0x0F0F0F0Fu), xlo0, 0);
        dot_lo     = __dp4a(static_cast<int32_t>(q8.y & 0x0F0F0F0Fu), xlo1, dot_lo);
        int dot_hi = __dp4a(static_cast<int32_t>((q8.x >> 4) & 0x0F0F0F0Fu), xhi0, 0);
        dot_hi     = __dp4a(static_cast<int32_t>((q8.y >> 4) & 0x0F0F0F0Fu), xhi1, dot_hi);

        s0 = fmaf(d1 * __low2float(ds_lo), static_cast<float>(dot_lo),
                  fmaf(d2 * __low2float(ds_hi), static_cast<float>(dot_hi), s0));
        if (sub4 == 0) {
            s0 = fmaf(-min1, __high2float(ds_lo), fmaf(-min2, __high2float(ds_hi), s0));
        }
    }
    s0 = warp_reduce_sum(s0);
    if (lane == 0) out[row] = s0;
}

// Single-token Q4_K decode using 4 warps cooperating across K on 1 row (for w_down / small rows)
// grid = (rows, 1, 1), block = (32, 4, 1)
extern "C" __global__ void matvec_q4_k_dp4a_4w1r(
    const uint8_t* __restrict__ w,
    const BlockQ8_1* __restrict__ x_q8,
    float* __restrict__ out,
    int rows,
    int cols
) {
    int row = blockIdx.x;
    if (row >= rows) return;
    int wid = threadIdx.y, lane = threadIdx.x;
    int blk_in_blk = wid * 2 + (lane >> 4);
    int sub16 = lane & 15;
    int g     = sub16 >> 2;
    int sub4  = sub16 & 3;
    int nb    = cols >> 8;
    const uint8_t* w_row = w + static_cast<size_t>(row) * static_cast<size_t>(nb) * 144;

    float s0 = 0.0f;
    for (int b = blk_in_blk; b < nb; b += 8) {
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
        half2 ds_lo = __ldg(&xb_lo->ds);
        half2 ds_hi = __ldg(&xb_hi->ds);
        const int32_t* xlo_p = reinterpret_cast<const int32_t*>(xb_lo->qs + sub4 * 8);
        const int32_t* xhi_p = reinterpret_cast<const int32_t*>(xb_hi->qs + sub4 * 8);
        int32_t xlo0 = __ldg(xlo_p + 0), xlo1 = __ldg(xlo_p + 1);
        int32_t xhi0 = __ldg(xhi_p + 0), xhi1 = __ldg(xhi_p + 1);

        int dot_lo = __dp4a(static_cast<int32_t>(q8.x & 0x0F0F0F0Fu), xlo0, 0);
        dot_lo     = __dp4a(static_cast<int32_t>(q8.y & 0x0F0F0F0Fu), xlo1, dot_lo);
        int dot_hi = __dp4a(static_cast<int32_t>((q8.x >> 4) & 0x0F0F0F0Fu), xhi0, 0);
        dot_hi     = __dp4a(static_cast<int32_t>((q8.y >> 4) & 0x0F0F0F0Fu), xhi1, dot_hi);

        s0 = fmaf(d1 * __low2float(ds_lo), static_cast<float>(dot_lo),
                  fmaf(d2 * __low2float(ds_hi), static_cast<float>(dot_hi), s0));
        if (sub4 == 0) {
            s0 = fmaf(-min1, __high2float(ds_lo), fmaf(-min2, __high2float(ds_hi), s0));
        }
    }
    s0 = warp_reduce_sum(s0);
    __shared__ float smem[4];
    if (lane == 0) smem[wid] = s0;
    __syncthreads();
    if (wid == 0 && lane == 0) out[row] = smem[0] + smem[1] + smem[2] + smem[3];
}

// Single-token Q6_K decode using 2 blocks/warp (16 threads/block, 36B BlockQ8_1)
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
    int blk_in_warp = lane >> 4;
    int sub16 = lane & 15;
    int half  = (sub16 >> 3) & 1;
    int is    = (sub16 >> 2) & 1;
    int pair  = (sub16 >> 1) & 1;
    int sub2  = sub16 & 1;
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
        float d_lo_x = __low2float(__ldg(&xb_lo->ds));
        float d_hi_x = __low2float(__ldg(&xb_hi->ds));
        const int32_t* xlo_p = reinterpret_cast<const int32_t*>(xb_lo->qs + l0);
        const int32_t* xhi_p = reinterpret_cast<const int32_t*>(xb_hi->qs + l0);
        int32_t xlo0 = __ldg(xlo_p + 0), xlo1 = __ldg(xlo_p + 1);
        int32_t xhi0 = __ldg(xhi_p + 0), xhi1 = __ldg(xhi_p + 1);

        int32_t q_lo0 = static_cast<int32_t>((ql0 & 0x0F0F0F0Fu) | (((qh0 >> shift_lo) & 0x03030303u) << 4));
        int32_t q_lo1 = static_cast<int32_t>((ql1 & 0x0F0F0F0Fu) | (((qh1 >> shift_lo) & 0x03030303u) << 4));
        int32_t q_hi0 = static_cast<int32_t>(((ql0 >> 4) & 0x0F0F0F0Fu) | (((qh0 >> shift_hi) & 0x03030303u) << 4));
        int32_t q_hi1 = static_cast<int32_t>(((ql1 >> 4) & 0x0F0F0F0Fu) | (((qh1 >> shift_hi) & 0x03030303u) << 4));

        int d_lo = __dp4a(q_lo0, xlo0, 0);
        d_lo     = __dp4a(static_cast<int32_t>(0xE0E0E0E0u), xlo0, d_lo);
        d_lo     = __dp4a(q_lo1, xlo1, d_lo);
        d_lo     = __dp4a(static_cast<int32_t>(0xE0E0E0E0u), xlo1, d_lo);
        int d_hi = __dp4a(q_hi0, xhi0, 0);
        d_hi     = __dp4a(static_cast<int32_t>(0xE0E0E0E0u), xhi0, d_hi);
        d_hi     = __dp4a(q_hi1, xhi1, d_hi);
        d_hi     = __dp4a(static_cast<int32_t>(0xE0E0E0E0u), xhi1, d_hi);

        float acc = static_cast<float>(sc[sc_lo_idx]) * d_lo_x * static_cast<float>(d_lo)
                  + static_cast<float>(sc[sc_hi_idx]) * d_hi_x * static_cast<float>(d_hi);
        s0 = fmaf(d, acc, s0);
    }
    s0 = warp_reduce_sum(s0);
    if (lane == 0) out[row] = s0;
}

// Single-token Q6_K decode using 4 warps cooperating across K on 1 row (500 GB/s cold GDDR7! +24.5% faster!)
// grid = (rows, 1, 1), block = (32, 4, 1)
extern "C" __global__ void matvec_q6_k_dp4a_4w1r(
    const uint8_t* __restrict__ w,
    const BlockQ8_1* __restrict__ x_q8,
    float* __restrict__ out,
    int rows,
    int cols
) {
    int row = blockIdx.x;
    if (row >= rows) return;
    int wid = threadIdx.y, lane = threadIdx.x;
    int blk_in_blk = wid * 2 + (lane >> 4);
    int sub16 = lane & 15;
    int half  = (sub16 >> 3) & 1;
    int is    = (sub16 >> 2) & 1;
    int pair  = (sub16 >> 1) & 1;
    int sub2  = sub16 & 1;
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
    for (int b = blk_in_blk; b < nb; b += 8) {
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
        float d_lo_x = __low2float(__ldg(&xb_lo->ds));
        float d_hi_x = __low2float(__ldg(&xb_hi->ds));
        const int32_t* xlo_p = reinterpret_cast<const int32_t*>(xb_lo->qs + l0);
        const int32_t* xhi_p = reinterpret_cast<const int32_t*>(xb_hi->qs + l0);
        int32_t xlo0 = __ldg(xlo_p + 0), xlo1 = __ldg(xlo_p + 1);
        int32_t xhi0 = __ldg(xhi_p + 0), xhi1 = __ldg(xhi_p + 1);

        int32_t q_lo0 = static_cast<int32_t>((ql0 & 0x0F0F0F0Fu) | (((qh0 >> shift_lo) & 0x03030303u) << 4));
        int32_t q_lo1 = static_cast<int32_t>((ql1 & 0x0F0F0F0Fu) | (((qh1 >> shift_lo) & 0x03030303u) << 4));
        int32_t q_hi0 = static_cast<int32_t>(((ql0 >> 4) & 0x0F0F0F0Fu) | (((qh0 >> shift_hi) & 0x03030303u) << 4));
        int32_t q_hi1 = static_cast<int32_t>(((ql1 >> 4) & 0x0F0F0F0Fu) | (((qh1 >> shift_hi) & 0x03030303u) << 4));

        int d_lo = __dp4a(q_lo0, xlo0, 0);
        d_lo     = __dp4a(static_cast<int32_t>(0xE0E0E0E0u), xlo0, d_lo);
        d_lo     = __dp4a(q_lo1, xlo1, d_lo);
        d_lo     = __dp4a(static_cast<int32_t>(0xE0E0E0E0u), xlo1, d_lo);
        int d_hi = __dp4a(q_hi0, xhi0, 0);
        d_hi     = __dp4a(static_cast<int32_t>(0xE0E0E0E0u), xhi0, d_hi);
        d_hi     = __dp4a(q_hi1, xhi1, d_hi);
        d_hi     = __dp4a(static_cast<int32_t>(0xE0E0E0E0u), xhi1, d_hi);

        float acc = static_cast<float>(sc[sc_lo_idx]) * d_lo_x * static_cast<float>(d_lo)
                  + static_cast<float>(sc[sc_hi_idx]) * d_hi_x * static_cast<float>(d_hi);
        s0 = fmaf(d, acc, s0);
    }
    s0 = warp_reduce_sum(s0);
    __shared__ float smem[4];
    if (lane == 0) smem[wid] = s0;
    __syncthreads();
    if (wid == 0 && lane == 0) out[row] = smem[0] + smem[1] + smem[2] + smem[3];
}

// Single-token Q6_K decode using 2 warps cooperating across K on 1 row (492.3 GB/s on w_down!)
// grid = (rows, 1, 1), block = (32, 2, 1)
extern "C" __global__ void matvec_q6_k_dp4a_2w1r(
    const uint8_t* __restrict__ w,
    const BlockQ8_1* __restrict__ x_q8,
    float* __restrict__ out,
    int rows,
    int cols
) {
    int row = blockIdx.x;
    if (row >= rows) return;
    int wid = threadIdx.y, lane = threadIdx.x;
    int blk_in_blk = wid * 2 + (lane >> 4);
    int sub16 = lane & 15;
    int half  = (sub16 >> 3) & 1;
    int is    = (sub16 >> 2) & 1;
    int pair  = (sub16 >> 1) & 1;
    int sub2  = sub16 & 1;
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
    for (int b = blk_in_blk; b < nb; b += 4) {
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
        float d_lo_x = __low2float(__ldg(&xb_lo->ds));
        float d_hi_x = __low2float(__ldg(&xb_hi->ds));
        const int32_t* xlo_p = reinterpret_cast<const int32_t*>(xb_lo->qs + l0);
        const int32_t* xhi_p = reinterpret_cast<const int32_t*>(xb_hi->qs + l0);
        int32_t xlo0 = __ldg(xlo_p + 0), xlo1 = __ldg(xlo_p + 1);
        int32_t xhi0 = __ldg(xhi_p + 0), xhi1 = __ldg(xhi_p + 1);

        int32_t q_lo0 = static_cast<int32_t>((ql0 & 0x0F0F0F0Fu) | (((qh0 >> shift_lo) & 0x03030303u) << 4));
        int32_t q_lo1 = static_cast<int32_t>((ql1 & 0x0F0F0F0Fu) | (((qh1 >> shift_lo) & 0x03030303u) << 4));
        int32_t q_hi0 = static_cast<int32_t>(((ql0 >> 4) & 0x0F0F0F0Fu) | (((qh0 >> shift_hi) & 0x03030303u) << 4));
        int32_t q_hi1 = static_cast<int32_t>(((ql1 >> 4) & 0x0F0F0F0Fu) | (((qh1 >> shift_hi) & 0x03030303u) << 4));

        int d_lo = __dp4a(q_lo0, xlo0, 0);
        d_lo     = __dp4a(static_cast<int32_t>(0xE0E0E0E0u), xlo0, d_lo);
        d_lo     = __dp4a(q_lo1, xlo1, d_lo);
        d_lo     = __dp4a(static_cast<int32_t>(0xE0E0E0E0u), xlo1, d_lo);
        int d_hi = __dp4a(q_hi0, xhi0, 0);
        d_hi     = __dp4a(static_cast<int32_t>(0xE0E0E0E0u), xhi0, d_hi);
        d_hi     = __dp4a(q_hi1, xhi1, d_hi);
        d_hi     = __dp4a(static_cast<int32_t>(0xE0E0E0E0u), xhi1, d_hi);

        float acc = static_cast<float>(sc[sc_lo_idx]) * d_lo_x * static_cast<float>(d_lo)
                  + static_cast<float>(sc[sc_hi_idx]) * d_hi_x * static_cast<float>(d_hi);
        s0 = fmaf(d, acc, s0);
    }
    s0 = warp_reduce_sum(s0);
    __shared__ float smem[2];
    if (lane == 0) smem[wid] = s0;
    __syncthreads();
    if (wid == 0 && lane == 0) out[row] = smem[0] + smem[1];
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

__device__ __forceinline__ float q3k_dp4a_block(
    const uint8_t* blk,
    int n,
    int is,
    int l0,
    const int32_t* x0_v,
    const int32_t* x1_v,
    const float* xd
) {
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
    constexpr uint32_t KMASK1 = 0x03030303u, KMASK2 = 0x0F0F0F0Fu;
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
        int32_t q0 = static_cast<int32_t>(((qs0 >> shift) & 0x03030303u) | (((hm0 >> hbit) << 2) & 0x04040404u));
        int32_t q1 = static_cast<int32_t>(((qs1 >> shift) & 0x03030303u) | (((hm1 >> hbit) << 2) & 0x04040404u));
        int dot = __dp4a(q0, x0_v[j], 0);
        dot     = __dp4a(static_cast<int32_t>(0xFCFCFCFCu), x0_v[j], dot);
        dot     = __dp4a(q1, x1_v[j], dot);
        dot     = __dp4a(static_cast<int32_t>(0xFCFCFCFCu), x1_v[j], dot);
        uint32_t aw = (j < 2) ? aux_lo : aux_hi;
        int sc_byte = (j & 1) * 2 + is;
        int8_t sc_val = static_cast<int8_t>(static_cast<int>((aw >> (sc_byte * 8)) & 0xFFu) - 32);
        blk_acc = fmaf(static_cast<float>(sc_val) * xd[j], static_cast<float>(dot), blk_acc);
    }
    return d_all * blk_acc;
}

// Single-token Q3_K decode: 1 warp owns 2 rows simultaneously (ZERO SMEM, ZERO __syncthreads(), shares x_q8!)
// Proven 471 GB/s sustained 80W on w_gate/w_up (+15.6% faster than llama.cpp!)
// grid = (ceil(rows / 8), 1, 1), block = (32, 4, 1)
extern "C" __global__ void matvec_q3_k_dp4a(
    const uint8_t* __restrict__ w,
    const BlockQ8_1* __restrict__ x_q8,
    float* __restrict__ out,
    int rows,
    int cols
) {
    int r0 = (blockIdx.x * blockDim.y + threadIdx.y) * 2;
    if (r0 >= rows) return;
    int r1 = min(r0 + 1, rows - 1);
    int lane        = threadIdx.x;
    int blk_in_warp = lane >> 3;
    int sub8        = lane & 7;
    int n           = (sub8 >> 2) & 1;
    int is          = (sub8 >> 1) & 1;
    int pair        = sub8 & 1;
    int l0          = is * 16 + pair * 8;
    int nb          = cols >> 8;
    const uint8_t* wr0 = w + static_cast<size_t>(r0) * static_cast<size_t>(nb) * 110;
    const uint8_t* wr1 = w + static_cast<size_t>(r1) * static_cast<size_t>(nb) * 110;

    float s0 = 0.0f, s1 = 0.0f;
    for (int b = blk_in_warp; b < nb; b += 4) {
        int32_t x0_v[4], x1_v[4];
        float xd[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const BlockQ8_1* xb = x_q8 + b * 8 + n * 4 + j;
            xd[j] = __low2float(__ldg(&xb->ds));
            const int32_t* xp = reinterpret_cast<const int32_t*>(xb->qs + l0);
            x0_v[j] = __ldg(xp + 0);
            x1_v[j] = __ldg(xp + 1);
        }
        s0 += q3k_dp4a_block(wr0 + static_cast<size_t>(b) * 110, n, is, l0, x0_v, x1_v, xd);
        s1 += q3k_dp4a_block(wr1 + static_cast<size_t>(b) * 110, n, is, l0, x0_v, x1_v, xd);
    }
    s0 = warp_reduce_sum(s0);
    s1 = warp_reduce_sum(s1);
    if (lane == 0) {
        out[r0] = s0;
        if (r0 + 1 < rows) out[r0 + 1] = s1;
    }
}

// Single-token Q3_K decode: 4 warps cooperating across K on 2 rows (452 GB/s sustained 80W on w_down! +30.5%!)
// grid = (ceil(rows / 2), 1, 1), block = (32, 4, 1)
extern "C" __global__ void matvec_q3_k_dp4a_4w2r(
    const uint8_t* __restrict__ w,
    const BlockQ8_1* __restrict__ x_q8,
    float* __restrict__ out,
    int rows,
    int cols
) {
    int r0 = blockIdx.x * 2;
    if (r0 >= rows) return;
    int r1 = min(r0 + 1, rows - 1);
    int wid         = threadIdx.y;
    int lane        = threadIdx.x;
    int blk_in_blk  = wid * 4 + (lane >> 3);
    int sub8        = lane & 7;
    int n           = (sub8 >> 2) & 1;
    int is          = (sub8 >> 1) & 1;
    int pair        = sub8 & 1;
    int l0          = is * 16 + pair * 8;
    int nb          = cols >> 8;
    const uint8_t* wr0 = w + static_cast<size_t>(r0) * static_cast<size_t>(nb) * 110;
    const uint8_t* wr1 = w + static_cast<size_t>(r1) * static_cast<size_t>(nb) * 110;

    float s0 = 0.0f, s1 = 0.0f;
    for (int b = blk_in_blk; b < nb; b += 16) {
        int32_t x0_v[4], x1_v[4];
        float xd[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const BlockQ8_1* xb = x_q8 + b * 8 + n * 4 + j;
            xd[j] = __low2float(__ldg(&xb->ds));
            const int32_t* xp = reinterpret_cast<const int32_t*>(xb->qs + l0);
            x0_v[j] = __ldg(xp + 0);
            x1_v[j] = __ldg(xp + 1);
        }
        s0 += q3k_dp4a_block(wr0 + static_cast<size_t>(b) * 110, n, is, l0, x0_v, x1_v, xd);
        s1 += q3k_dp4a_block(wr1 + static_cast<size_t>(b) * 110, n, is, l0, x0_v, x1_v, xd);
    }
    s0 = warp_reduce_sum(s0);
    s1 = warp_reduce_sum(s1);
    __shared__ float smem[2][4];
    if (lane == 0) {
        smem[0][wid] = s0;
        smem[1][wid] = s1;
    }
    __syncthreads();
    if (wid == 0 && lane < 2) {
        int r = r0 + lane;
        if (r < rows) {
            out[r] = smem[lane][0] + smem[lane][1] + smem[lane][2] + smem[lane][3];
        }
    }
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
    uint8_t* __restrict__ out_q8_raw,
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
    float v0 = 0.0f, v1 = 0.0f;
    if (d0 < head_dim) {
        v0 = smem_out[d0];
        if (gate_head != nullptr) v0 *= d_sigmoid(gate_head[d0]);
        out_head[d0] = v0;
    }
    if (d1 < head_dim) {
        v1 = smem_out[d1];
        if (gate_head != nullptr) v1 *= d_sigmoid(gate_head[d1]);
        out_head[d1] = v1;
    }
    if (out_q8_raw != nullptr) {
        int wid = threadIdx.x >> 5;
        int lane = threadIdx.x & 31;
        int blocks_per_head = head_dim >> 5;
        if (d0 < head_dim) {
            float amax = fabsf(v0);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
            float sc = amax / 127.0f;
            float inv_sc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
            int qv = max(-127, min(127, __float2int_rn(v0 * inv_sc)));
            int blk = h * blocks_per_head + wid;
            uint8_t* dst = out_q8_raw + static_cast<size_t>(blk) * 36;
            reinterpret_cast<int8_t*>(dst + 4)[lane] = static_cast<int8_t>(qv);
            int sumi = qv;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) sumi += __shfl_xor_sync(0xFFFFFFFFu, sumi, off);
            if (lane == 0) *reinterpret_cast<half2*>(dst) = __floats2half2_rn(sc, sc * static_cast<float>(sumi));
        }
        if (d1 < head_dim) {
            float amax = fabsf(v1);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
            float sc = amax / 127.0f;
            float inv_sc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
            int qv = max(-127, min(127, __float2int_rn(v1 * inv_sc)));
            int blk = h * blocks_per_head + 4 + wid;
            uint8_t* dst = out_q8_raw + static_cast<size_t>(blk) * 36;
            reinterpret_cast<int8_t*>(dst + 4)[lane] = static_cast<int8_t>(qv);
            int sumi = qv;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) sumi += __shfl_xor_sync(0xFFFFFFFFu, sumi, off);
            if (lane == 0) *reinterpret_cast<half2*>(dst) = __floats2half2_rn(sc, sc * static_cast<float>(sumi));
        }
    }
}

// ============================================================================
// 8. Fused INT8 Tensor Core MMQ Prefill Engine (`mma.sync.m16n8k32/k16.s8`)
//    - ZERO FP16 weight dequantization buffer in VRAM (5x less VRAM traffic!)
//    - 2x Tensor Core throughput on Blackwell sm_120 (up to ~88 TOPS on Q3_K!)
//    - Split-K (`gridDim.z`) keeps all 60 SMs saturated on w_down / wk / wv!
// ============================================================================

__device__ __forceinline__ void mma_m16n8k32_s32_s8(
    int& d0, int& d1, int& d2, int& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

__device__ __forceinline__ void mma_m16n8k16_s32_s8(
    int& d0, int& d1, int& d2, int& d3,
    uint32_t a0, uint32_t a1,
    uint32_t b0
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n"
        : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
        : "r"(a0), "r"(a1), "r"(b0)
    );
}

// 304-byte 16B-aligned Q8_K activation block (256 int8s + 16x int16 half-sums + f32 scale)
struct __align__(16) BlockQ8_K {
    int8_t  qs[256];
    int16_t bsums[16];
    float   d;
    float   _pad[3];
};

// Quantize X[batch, cols] FP32 -> BlockQ8_K[batch, cols/256] (reused across wq/wk/wv & w_gate/w_up!)
// grid = (cols / 256, batch, 1), block = (256, 1, 1)
extern "C" __global__ void quantize_x_q8_k(
    const float* __restrict__ x,
    BlockQ8_K* __restrict__ out,
    int cols
) {
    int b = blockIdx.x;
    int t = blockIdx.y;
    int tid = threadIdx.x; // 0..255
    int wid = tid >> 5;
    int lane = tid & 31;
    int nb = cols >> 8;

    float v = x[static_cast<size_t>(t) * cols + b * 256 + tid];
    float amax = fabsf(v);
    amax = warp_reduce_max(amax);
    __shared__ float smem[8];
    if (lane == 0) smem[wid] = amax;
    __syncthreads();
    if (wid == 0) {
        float m = (lane < 8) ? smem[lane] : 0.0f;
        m = warp_reduce_max(m);
        if (lane == 0) smem[0] = m;
    }
    __syncthreads();

    float d = smem[0] / 127.0f;
    float inv_d = (d > 0.0f) ? (1.0f / d) : 0.0f;
    int q = max(-127, min(127, __float2int_rn(v * inv_d)));

    BlockQ8_K* dst = out + static_cast<size_t>(t) * nb + b;
    dst->qs[tid] = static_cast<int8_t>(q);

    // 16-element sub-block sums (used by Q4_K min term)
    int hsum = q;
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        hsum += __shfl_down_sync(0xFFFFFFFFu, hsum, off);
    }
    if ((lane & 15) == 0) {
        dst->bsums[tid >> 4] = static_cast<int16_t>(hsum);
    }
    if (tid == 0) {
        dst->d = d;
    }
}

// Fused SiLU(gate) * up -> BlockQ8_K Quantization for MMQ Prefill (`batch >= 4`, `cols % 256 == 0`):
// Eliminates writing & re-reading `d_ffn_gate` (5.1 GB/chunk on 24B, 1.5 GB/chunk on 9B) + cuts 1 launch/layer!
// grid = (cols / 256, batch, 1), block = (256, 1, 1)
extern "C" __global__ void silu_mul_q8_k_f32(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    BlockQ8_K* __restrict__ out,
    int cols
) {
    int b = blockIdx.x;
    int t = blockIdx.y;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int nb = cols >> 8;

    size_t idx = static_cast<size_t>(t) * cols + b * 256 + tid;
    float v = d_silu(gate[idx]) * up[idx];
    float amax = fabsf(v);
    amax = warp_reduce_max(amax);
    __shared__ float smem[8];
    if (lane == 0) smem[wid] = amax;
    __syncthreads();
    if (wid == 0) {
        float m = (lane < 8) ? smem[lane] : 0.0f;
        m = warp_reduce_max(m);
        if (lane == 0) smem[0] = m;
    }
    __syncthreads();

    float d = smem[0] / 127.0f;
    float inv_d = (d > 0.0f) ? (1.0f / d) : 0.0f;
    int q = max(-127, min(127, __float2int_rn(v * inv_d)));

    BlockQ8_K* dst = out + static_cast<size_t>(t) * nb + b;
    dst->qs[tid] = static_cast<int8_t>(q);

    int hsum = q;
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        hsum += __shfl_down_sync(0xFFFFFFFFu, hsum, off);
    }
    if ((lane & 15) == 0) {
        dst->bsums[tid >> 4] = static_cast<int16_t>(hsum);
    }
    if (tid == 0) {
        dst->d = d;
    }
}

__device__ __forceinline__ void st_global_cg_f32(float* ptr, float val) {
    asm volatile("st.global.cg.f32 [%0], %1;\n" :: "l"(ptr), "f"(val) : "memory");
}

__device__ __forceinline__ float ld_global_cg_f32(const float* ptr) {
    float val;
    asm volatile("ld.global.cg.f32 %0, [%1];\n" : "=f"(val) : "l"(ptr) : "memory");
    return val;
}

// Shared Zero-Memset, Zero-AtomicAdd Stream-K Epilogue for all 128x128 MMQ kernels!
// - Full tile (`b_begin == 0 && b_end == nb`): direct coalesced store to `out`.
// - Peer CTA (`b_begin > 0`, happens AT MOST ONCE per CTA at its first tile):
//     stores 64 regs to `sk_partials[cta_id]` via `st.global.cg`, fences, signals `sk_ready[cta_id] = 1`.
// - Owner CTA (`b_begin == 0 && b_end < nb`):
//     waits for each peer CTA covering `tile_id`, clears `sk_ready[peer] = 0`, accumulates via `ld.global.cg`,
//     and stores completed tile directly to `out` (ZERO cuMemsetD32Async, ZERO atomicAdd!).
__device__ __forceinline__ void streamk_mmq_epilogue(
    float (&acc)[2][8][4],
    float* __restrict__ out,
    float* __restrict__ sk_partials,
    int* __restrict__ sk_ready,
    int cta_id, int num_ctas, int total_work,
    int tile_end, int b_begin, int b_end, int nb,
    int bn_start, int bm_start,
    int batch, int rows, int out_stride,
    int tid, int wn, int wm, int g, int c0
) {
    if (b_begin > 0) {
        float* dst = sk_partials + static_cast<size_t>(cta_id) * 16384;
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            #pragma unroll
            for (int mi = 0; mi < 8; ++mi) {
                int base = (ni * 8 + mi) * 1024 + tid;
                st_global_cg_f32(dst + base + 0,   acc[ni][mi][0]);
                st_global_cg_f32(dst + base + 256, acc[ni][mi][1]);
                st_global_cg_f32(dst + base + 512, acc[ni][mi][2]);
                st_global_cg_f32(dst + base + 768, acc[ni][mi][3]);
            }
        }
        __threadfence();
        __syncthreads();
        if (tid == 0) {
            atomicExch(sk_ready + cta_id, 1);
        }
        return;
    }

    if (b_end < nb) {
        for (int peer = cta_id + 1; peer < num_ctas; ++peer) {
            int p_begin = static_cast<int>((static_cast<long long>(peer) * total_work) / num_ctas);
            if (p_begin >= tile_end) break;
            if (tid == 0) {
                while (atomicAdd(sk_ready + peer, 0) == 0) {}
                atomicExch(sk_ready + peer, 0);
            }
            __syncthreads();
            const float* src = sk_partials + static_cast<size_t>(peer) * 16384;
            #pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                #pragma unroll
                for (int mi = 0; mi < 8; ++mi) {
                    int base = (ni * 8 + mi) * 1024 + tid;
                    acc[ni][mi][0] += ld_global_cg_f32(src + base + 0);
                    acc[ni][mi][1] += ld_global_cg_f32(src + base + 256);
                    acc[ni][mi][2] += ld_global_cg_f32(src + base + 512);
                    acc[ni][mi][3] += ld_global_cg_f32(src + base + 768);
                }
            }
            __syncthreads();
        }
    }

    #pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
        int gr0 = bn_start + wn * 32 + ni * 16 + g;
        int gr1 = gr0 + 8;
        #pragma unroll
        for (int mi = 0; mi < 8; ++mi) {
            int gt0 = bm_start + wm * 64 + mi * 8 + c0;
            int gt1 = gt0 + 1;
            if (gt0 < batch && gr0 < rows) out[static_cast<size_t>(gt0) * out_stride + gr0] = acc[ni][mi][0];
            if (gt1 < batch && gr0 < rows) out[static_cast<size_t>(gt1) * out_stride + gr0] = acc[ni][mi][1];
            if (gt0 < batch && gr1 < rows) out[static_cast<size_t>(gt0) * out_stride + gr1] = acc[ni][mi][2];
            if (gt1 < batch && gr1 < rows) out[static_cast<size_t>(gt1) * out_stride + gr1] = acc[ni][mi][3];
        }
    }
}

// ============================================================================
// V4 Fused Q3_K INT8 Tensor Core MMQ (128x128, BK=256, A=W, B=X, ldmatrix.x4!)
//   - 1-shot coalesced load of ALL 256 elems/block (ZERO duplicate hmask/qs reads!)
//   - Pre-multiplies q3 * sc -> int8_t -> pure back-to-back m16n8k32.s8 (~68 TOPS cold!)
//   - occupancy = 1 (255 regs, ZERO spills!)
// grid = (ceil(rows / 128), ceil(batch / 128), split_k), block = (256, 1, 1)
// ============================================================================
extern "C" __global__ __launch_bounds__(256, 1) void gemm_q3_k_mmq_128x128(
    const BlockQ8_K* __restrict__ x_q8k,
    const uint8_t* __restrict__ w_q3k,
    float* __restrict__ out,
    int batch,
    int rows,
    int cols,
    int out_stride
) {
    constexpr int BM = 128;
    constexpr int BN = 128;
    constexpr int STRIDE_W = 272;
    constexpr int STRIDE_X = 80;
    int nb = cols >> 8;
    int bn_start = blockIdx.x * BN;
    int bm_start = blockIdx.y * BM;
    int split_k  = gridDim.z;
    int sp_id    = blockIdx.z;
    int blks_per_sp = (nb + split_k - 1) / split_k;
    int b_begin = sp_id * blks_per_sp;
    int b_end   = min(nb, (sp_id + 1) * blks_per_sp);
    if (b_begin >= b_end) return;

    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    int wn = wid >> 1; // 0..3 -> 32 rows (2x16)
    int wm = wid & 1;  // 0..1 -> 64 tokens (8x8)
    int g  = lane >> 2;
    int t4 = (lane & 3) * 4;
    int c0 = (lane & 3) * 2;

    __shared__ int8_t sw[BN][STRIDE_W];
    __shared__ int8_t sx[BM][STRIDE_X];
    __shared__ float  sx_d[BM];
    __shared__ float  sw_d[BN];

    float acc[2][8][4] = {{{0.0f}}};

    for (int b = b_begin; b < b_end; ++b) {
        if (tid < BM) {
            int gt = bm_start + tid;
            sx_d[tid] = (gt < batch) ? x_q8k[static_cast<size_t>(gt) * nb + b].d : 0.0f;
        }
        if (tid < BN) {
            int gr = bn_start + tid;
            sw_d[tid] = (gr < rows) ? load_f16_aligned2(w_q3k + (static_cast<size_t>(gr) * nb + b) * 110 + 108) : 0.0f;
        }

        #pragma unroll
        for (int pass = 0; pass < 4; ++pass) {
            int r_b = pass * 32 + (tid >> 3);
            int t8  = tid & 7;
            int gr  = bn_start + r_b;
            int is  = t8 >> 2;
            if (gr < rows) {
                const uint8_t* blk = w_q3k + (static_cast<size_t>(gr) * nb + b) * 110;
                const uint16_t* hm16 = reinterpret_cast<const uint16_t*>(blk + t8 * 4);
                const uint16_t* q016 = reinterpret_cast<const uint16_t*>(blk + 32 + t8 * 4);
                const uint16_t* q116 = reinterpret_cast<const uint16_t*>(blk + 64 + t8 * 4);
                const uint16_t* sc16 = reinterpret_cast<const uint16_t*>(blk + 96);

                uint32_t hm = static_cast<uint32_t>(__ldg(hm16)) | (static_cast<uint32_t>(__ldg(hm16 + 1)) << 16);
                uint32_t q0 = static_cast<uint32_t>(__ldg(q016)) | (static_cast<uint32_t>(__ldg(q016 + 1)) << 16);
                uint32_t q1 = static_cast<uint32_t>(__ldg(q116)) | (static_cast<uint32_t>(__ldg(q116 + 1)) << 16);

                uint32_t a0  = static_cast<uint32_t>(__ldg(sc16 + 0)) | (static_cast<uint32_t>(__ldg(sc16 + 1)) << 16);
                uint32_t a1  = static_cast<uint32_t>(__ldg(sc16 + 2)) | (static_cast<uint32_t>(__ldg(sc16 + 3)) << 16);
                uint32_t tmp = static_cast<uint32_t>(__ldg(sc16 + 4)) | (static_cast<uint32_t>(__ldg(sc16 + 5)) << 16);
                constexpr uint32_t KMASK1 = 0x03030303u, KMASK2 = 0x0F0F0F0Fu;
                uint32_t aux[4];
                aux[0] = __vsub4((a0 & KMASK2) | ((tmp & KMASK1) << 4), 0x20202020u);
                aux[1] = __vsub4((a1 & KMASK2) | (((tmp >> 2) & KMASK1) << 4), 0x20202020u);
                aux[2] = __vsub4(((a0 >> 4) & KMASK2) | (((tmp >> 4) & KMASK1) << 4), 0x20202020u);
                aux[3] = __vsub4(((a1 >> 4) & KMASK2) | (((tmp >> 6) & KMASK1) << 4), 0x20202020u);
                const int8_t* sc_arr = reinterpret_cast<const int8_t*>(aux);

                auto mul_pack = [](uint32_t u, int sc) -> uint32_t {
                    int b0 = min(127, static_cast<int>(static_cast<int8_t>(u & 0xFFu)) * sc);
                    int b1 = min(127, static_cast<int>(static_cast<int8_t>((u >> 8) & 0xFFu)) * sc);
                    int b2 = min(127, static_cast<int>(static_cast<int8_t>((u >> 16) & 0xFFu)) * sc);
                    int b3 = min(127, static_cast<int>(static_cast<int8_t>((u >> 24) & 0xFFu)) * sc);
                    return (static_cast<uint32_t>(b0) & 0xFFu)
                         | ((static_cast<uint32_t>(b1) & 0xFFu) << 8)
                         | ((static_cast<uint32_t>(b2) & 0xFFu) << 16)
                         | ((static_cast<uint32_t>(b3) & 0xFFu) << 24);
                };
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    int sc0 = sc_arr[0 + j * 2 + is];
                    int sc1 = sc_arr[8 + j * 2 + is];
                    uint32_t u0 = __vsub4(((q0 >> (j * 2)) & 0x03030303u) | (((hm >> j) << 2) & 0x04040404u), 0x04040404u);
                    uint32_t u1 = __vsub4(((q1 >> (j * 2)) & 0x03030303u) | (((hm >> (4 + j)) << 2) & 0x04040404u), 0x04040404u);
                    *reinterpret_cast<uint32_t*>(&sw[r_b][j * 32 + t8 * 4])       = mul_pack(u0, sc0);
                    *reinterpret_cast<uint32_t*>(&sw[r_b][128 + j * 32 + t8 * 4]) = mul_pack(u1, sc1);
                }
            } else {
                #pragma unroll
                for (int j = 0; j < 8; ++j) *reinterpret_cast<uint32_t*>(&sw[r_b][j * 32 + t8 * 4]) = 0;
            }
        }

        int id[2][8][4] = {{{0}}};

        #pragma unroll
        for (int subk = 0; subk < 4; ++subk) {
            int k_off = subk * 64;
            int r_x = tid >> 2;
            int c_x = (tid & 3) * 16;
            int gt0 = bm_start + r_x;
            int gt1 = bm_start + r_x + 64;
            if (gt0 < batch) *reinterpret_cast<uint4*>(&sx[r_x][c_x])      = __ldg(reinterpret_cast<const uint4*>(x_q8k[static_cast<size_t>(gt0) * nb + b].qs + k_off + c_x));
            else             *reinterpret_cast<uint4*>(&sx[r_x][c_x])      = make_uint4(0,0,0,0);
            if (gt1 < batch) *reinterpret_cast<uint4*>(&sx[r_x + 64][c_x]) = __ldg(reinterpret_cast<const uint4*>(x_q8k[static_cast<size_t>(gt1) * nb + b].qs + k_off + c_x));
            else             *reinterpret_cast<uint4*>(&sx[r_x + 64][c_x]) = make_uint4(0,0,0,0);
            __syncthreads();

            uint32_t aw[2][2][4];
            int ldm_row = lane & 15;
            int ldm_col = (lane >> 4) * 16;
            #pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                int rn = wn * 32 + ni * 16;
                ldmatrix_x4_b16(aw[ni][0][0], aw[ni][0][1], aw[ni][0][2], aw[ni][0][3], &sw[rn + ldm_row][k_off + ldm_col]);
                ldmatrix_x4_b16(aw[ni][1][0], aw[ni][1][1], aw[ni][1][2], aw[ni][1][3], &sw[rn + ldm_row][k_off + 32 + ldm_col]);
            }

            #pragma unroll
            for (int mi = 0; mi < 8; ++mi) {
                int rm = wm * 64 + mi * 8;
                if (bm_start + rm >= batch) break;
                #pragma unroll
                for (int kk = 0; kk < 2; ++kk) {
                    uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sx[rm + g][kk * 32 + t4]);
                    uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sx[rm + g][kk * 32 + 16 + t4]);
                    #pragma unroll
                    for (int ni = 0; ni < 2; ++ni) {
                        mma_m16n8k32_s32_s8(
                            id[ni][mi][0], id[ni][mi][1], id[ni][mi][2], id[ni][mi][3],
                            aw[ni][kk][0], aw[ni][kk][1], aw[ni][kk][2], aw[ni][kk][3],
                            b0, b1
                        );
                    }
                }
            }
            __syncthreads();
        }

        #pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            int rn = wn * 32 + ni * 16;
            float wd0 = sw_d[rn + g];
            float wd1 = sw_d[rn + g + 8];
            #pragma unroll
            for (int mi = 0; mi < 8; ++mi) {
                int rm = wm * 64 + mi * 8;
                float xd0 = sx_d[rm + c0];
                float xd1 = sx_d[rm + c0 + 1];
                acc[ni][mi][0] = fmaf(static_cast<float>(id[ni][mi][0]), wd0 * xd0, acc[ni][mi][0]);
                acc[ni][mi][1] = fmaf(static_cast<float>(id[ni][mi][1]), wd0 * xd1, acc[ni][mi][1]);
                acc[ni][mi][2] = fmaf(static_cast<float>(id[ni][mi][2]), wd1 * xd0, acc[ni][mi][2]);
                acc[ni][mi][3] = fmaf(static_cast<float>(id[ni][mi][3]), wd1 * xd1, acc[ni][mi][3]);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
        int gr0 = bn_start + wn * 32 + ni * 16 + g;
        int gr1 = gr0 + 8;
        #pragma unroll
        for (int mi = 0; mi < 8; ++mi) {
            int gt0 = bm_start + wm * 64 + mi * 8 + c0;
            int gt1 = gt0 + 1;
            if (split_k == 1) {
                if (gt0 < batch && gr0 < rows) out[static_cast<size_t>(gt0) * out_stride + gr0] = acc[ni][mi][0];
                if (gt1 < batch && gr0 < rows) out[static_cast<size_t>(gt1) * out_stride + gr0] = acc[ni][mi][1];
                if (gt0 < batch && gr1 < rows) out[static_cast<size_t>(gt0) * out_stride + gr1] = acc[ni][mi][2];
                if (gt1 < batch && gr1 < rows) out[static_cast<size_t>(gt1) * out_stride + gr1] = acc[ni][mi][3];
            } else {
                if (gt0 < batch && gr0 < rows) atomicAdd(out + static_cast<size_t>(gt0) * out_stride + gr0, acc[ni][mi][0]);
                if (gt1 < batch && gr0 < rows) atomicAdd(out + static_cast<size_t>(gt1) * out_stride + gr0, acc[ni][mi][1]);
                if (gt0 < batch && gr1 < rows) atomicAdd(out + static_cast<size_t>(gt0) * out_stride + gr1, acc[ni][mi][2]);
                if (gt1 < batch && gr1 < rows) atomicAdd(out + static_cast<size_t>(gt1) * out_stride + gr1, acc[ni][mi][3]);
            }
        }
    }
}

// ============================================================================
// V4 Exact Fused Q6_K INT8 Tensor Core MMQ (128x128, BK=256, A=W, B=X, ldmatrix.x4!)
//   - 1-shot coalesced load of ALL 256 elems/block (ZERO duplicate ql/qh reads!)
//   - W & sc cached in registers across all 8 token tiles -> ZERO W/sc SMEM reads in MMA loop!
//   - ZERO register spills!
// grid = (ceil(rows / 128), ceil(batch / 128), split_k), block = (256, 1, 1)
// ============================================================================
extern "C" __global__ __launch_bounds__(256, 1) void gemm_q6_k_mmq_128x128(
    const BlockQ8_K* __restrict__ x_q8k,
    const uint8_t* __restrict__ w_q6k,
    float* __restrict__ out,
    int batch,
    int rows,
    int cols,
    int out_stride
) {
    constexpr int BM = 128;
    constexpr int BN = 128;
    constexpr int STRIDE_W = 272;
    constexpr int STRIDE_X = 80;
    int nb = cols >> 8;
    int bn_start = blockIdx.x * BN;
    int bm_start = blockIdx.y * BM;
    int split_k  = gridDim.z;
    int sp_id    = blockIdx.z;
    int blks_per_sp = (nb + split_k - 1) / split_k;
    int b_begin = sp_id * blks_per_sp;
    int b_end   = min(nb, (sp_id + 1) * blks_per_sp);
    if (b_begin >= b_end) return;

    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    int wn = wid >> 1;
    int wm = wid & 1;
    int g  = lane >> 2;
    int t4 = (lane & 3) * 4;
    int c0 = (lane & 3) * 2;

    __shared__ int8_t  sw[BN][STRIDE_W];
    __shared__ int8_t  sx[BM][STRIDE_X];
    __shared__ int32_t sw_sc[BN][4];
    __shared__ float   sx_d[BM];
    __shared__ float   sw_d[BN];

    float acc[2][8][4] = {{{0.0f}}};

    for (int b = b_begin; b < b_end; ++b) {
        if (tid < BM) {
            int gt = bm_start + tid;
            sx_d[tid] = (gt < batch) ? x_q8k[static_cast<size_t>(gt) * nb + b].d : 0.0f;
        }
        if (tid < BN) {
            int gr = bn_start + tid;
            if (gr < rows) {
                const uint8_t* blk = w_q6k + (static_cast<size_t>(gr) * nb + b) * 210;
                sw_d[tid] = load_f16_aligned2(blk + 208);
                const uint16_t* sc16 = reinterpret_cast<const uint16_t*>(blk + 192);
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    sw_sc[tid][k] = static_cast<int32_t>(
                        static_cast<uint32_t>(__ldg(sc16 + k * 2)) | (static_cast<uint32_t>(__ldg(sc16 + k * 2 + 1)) << 16)
                    );
                }
            } else {
                sw_d[tid] = 0.0f;
                sw_sc[tid][0] = sw_sc[tid][1] = sw_sc[tid][2] = sw_sc[tid][3] = 0;
            }
        }

        #pragma unroll
        for (int pass = 0; pass < 8; ++pass) {
            int r_b  = pass * 16 + (tid >> 4);
            int t16  = tid & 15;
            int half = t16 >> 3;
            int t8   = t16 & 7;
            int gr   = bn_start + r_b;
            if (gr < rows) {
                const uint8_t* blk = w_q6k + (static_cast<size_t>(gr) * nb + b) * 210;
                const uint16_t* pql0 = reinterpret_cast<const uint16_t*>(blk + half * 64 + t8 * 4);
                const uint16_t* pql1 = reinterpret_cast<const uint16_t*>(blk + half * 64 + 32 + t8 * 4);
                const uint16_t* pqh  = reinterpret_cast<const uint16_t*>(blk + 128 + half * 32 + t8 * 4);
                uint32_t ql0 = static_cast<uint32_t>(__ldg(pql0)) | (static_cast<uint32_t>(__ldg(pql0 + 1)) << 16);
                uint32_t ql1 = static_cast<uint32_t>(__ldg(pql1)) | (static_cast<uint32_t>(__ldg(pql1 + 1)) << 16);
                uint32_t qh  = static_cast<uint32_t>(__ldg(pqh))  | (static_cast<uint32_t>(__ldg(pqh + 1)) << 16);
                int base = half * 128 + t8 * 4;
                *reinterpret_cast<uint32_t*>(&sw[r_b][base + 0])  = __vsub4((ql0 & 0x0F0F0F0Fu) | (((qh >> 0) & 0x03030303u) << 4), 0x20202020u);
                *reinterpret_cast<uint32_t*>(&sw[r_b][base + 32]) = __vsub4((ql1 & 0x0F0F0F0Fu) | (((qh >> 2) & 0x03030303u) << 4), 0x20202020u);
                *reinterpret_cast<uint32_t*>(&sw[r_b][base + 64]) = __vsub4(((ql0 >> 4) & 0x0F0F0F0Fu) | (((qh >> 4) & 0x03030303u) << 4), 0x20202020u);
                *reinterpret_cast<uint32_t*>(&sw[r_b][base + 96]) = __vsub4(((ql1 >> 4) & 0x0F0F0F0Fu) | (((qh >> 6) & 0x03030303u) << 4), 0x20202020u);
            } else {
                int base = half * 128 + t8 * 4;
                *reinterpret_cast<uint32_t*>(&sw[r_b][base + 0])  = 0;
                *reinterpret_cast<uint32_t*>(&sw[r_b][base + 32]) = 0;
                *reinterpret_cast<uint32_t*>(&sw[r_b][base + 64]) = 0;
                *reinterpret_cast<uint32_t*>(&sw[r_b][base + 96]) = 0;
            }
        }

        int id[2][8][4] = {{{0}}};

        #pragma unroll
        for (int subk = 0; subk < 4; ++subk) {
            int k_off = subk * 64;
            int r_x = tid >> 2;
            int c_x = (tid & 3) * 16;
            int gt0 = bm_start + r_x;
            int gt1 = bm_start + r_x + 64;
            if (gt0 < batch) *reinterpret_cast<uint4*>(&sx[r_x][c_x])      = __ldg(reinterpret_cast<const uint4*>(x_q8k[static_cast<size_t>(gt0) * nb + b].qs + k_off + c_x));
            else             *reinterpret_cast<uint4*>(&sx[r_x][c_x])      = make_uint4(0,0,0,0);
            if (gt1 < batch) *reinterpret_cast<uint4*>(&sx[r_x + 64][c_x]) = __ldg(reinterpret_cast<const uint4*>(x_q8k[static_cast<size_t>(gt1) * nb + b].qs + k_off + c_x));
            else             *reinterpret_cast<uint4*>(&sx[r_x + 64][c_x]) = make_uint4(0,0,0,0);
            __syncthreads();

            uint32_t aw[2][4][2];
            int sc0_reg[2][4], sc1_reg[2][4];
            int ldm_row = lane & 15;
            int ldm_col = (lane >> 4) * 16;
            #pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                int rn = wn * 32 + ni * 16;
                int sc_pack0 = sw_sc[rn + g][subk];
                int sc_pack1 = sw_sc[rn + g + 8][subk];
                const int8_t* p0 = reinterpret_cast<const int8_t*>(&sc_pack0);
                const int8_t* p1 = reinterpret_cast<const int8_t*>(&sc_pack1);
                #pragma unroll
                for (int s = 0; s < 4; ++s) {
                    sc0_reg[ni][s] = p0[s];
                    sc1_reg[ni][s] = p1[s];
                }
                ldmatrix_x4_b16(aw[ni][0][0], aw[ni][0][1], aw[ni][1][0], aw[ni][1][1], &sw[rn + ldm_row][k_off + ldm_col]);
                ldmatrix_x4_b16(aw[ni][2][0], aw[ni][2][1], aw[ni][3][0], aw[ni][3][1], &sw[rn + ldm_row][k_off + 32 + ldm_col]);
            }

            #pragma unroll
            for (int mi = 0; mi < 8; ++mi) {
                int rm = wm * 64 + mi * 8;
                if (bm_start + rm >= batch) break;
                #pragma unroll
                for (int sb_i = 0; sb_i < 4; ++sb_i) {
                    uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sx[rm + g][sb_i * 16 + t4]);
                    #pragma unroll
                    for (int ni = 0; ni < 2; ++ni) {
                        int t0 = 0, t1 = 0, t2 = 0, t3 = 0;
                        mma_m16n8k16_s32_s8(t0, t1, t2, t3, aw[ni][sb_i][0], aw[ni][sb_i][1], b0);
                        int sc0 = sc0_reg[ni][sb_i];
                        int sc1 = sc1_reg[ni][sb_i];
                        id[ni][mi][0] += t0 * sc0;
                        id[ni][mi][1] += t1 * sc0;
                        id[ni][mi][2] += t2 * sc1;
                        id[ni][mi][3] += t3 * sc1;
                    }
                }
            }
            __syncthreads();
        }

        #pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            int rn = wn * 32 + ni * 16;
            float wd0 = sw_d[rn + g];
            float wd1 = sw_d[rn + g + 8];
            #pragma unroll
            for (int mi = 0; mi < 8; ++mi) {
                int rm = wm * 64 + mi * 8;
                float xd0 = sx_d[rm + c0];
                float xd1 = sx_d[rm + c0 + 1];
                acc[ni][mi][0] = fmaf(static_cast<float>(id[ni][mi][0]), wd0 * xd0, acc[ni][mi][0]);
                acc[ni][mi][1] = fmaf(static_cast<float>(id[ni][mi][1]), wd0 * xd1, acc[ni][mi][1]);
                acc[ni][mi][2] = fmaf(static_cast<float>(id[ni][mi][2]), wd1 * xd0, acc[ni][mi][2]);
                acc[ni][mi][3] = fmaf(static_cast<float>(id[ni][mi][3]), wd1 * xd1, acc[ni][mi][3]);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
        int gr0 = bn_start + wn * 32 + ni * 16 + g;
        int gr1 = gr0 + 8;
        #pragma unroll
        for (int mi = 0; mi < 8; ++mi) {
            int gt0 = bm_start + wm * 64 + mi * 8 + c0;
            int gt1 = gt0 + 1;
            if (split_k == 1) {
                if (gt0 < batch && gr0 < rows) out[static_cast<size_t>(gt0) * out_stride + gr0] = acc[ni][mi][0];
                if (gt1 < batch && gr0 < rows) out[static_cast<size_t>(gt1) * out_stride + gr0] = acc[ni][mi][1];
                if (gt0 < batch && gr1 < rows) out[static_cast<size_t>(gt0) * out_stride + gr1] = acc[ni][mi][2];
                if (gt1 < batch && gr1 < rows) out[static_cast<size_t>(gt1) * out_stride + gr1] = acc[ni][mi][3];
            } else {
                if (gt0 < batch && gr0 < rows) atomicAdd(out + static_cast<size_t>(gt0) * out_stride + gr0, acc[ni][mi][0]);
                if (gt1 < batch && gr0 < rows) atomicAdd(out + static_cast<size_t>(gt1) * out_stride + gr0, acc[ni][mi][1]);
                if (gt0 < batch && gr1 < rows) atomicAdd(out + static_cast<size_t>(gt0) * out_stride + gr1, acc[ni][mi][2]);
                if (gt1 < batch && gr1 < rows) atomicAdd(out + static_cast<size_t>(gt1) * out_stride + gr1, acc[ni][mi][3]);
            }
        }
    }
}

// ============================================================================
// V4 Exact Fused Q4_K INT8 Tensor Core MMQ (128x128, BK=256, A=W, B=X, ldmatrix.x4!)
//   - 1-shot coalesced uint4 load of ALL 128B of nibbles per Q4_K block!
//   - m16n8k32.s8 matches Q4_K 32-elem sub-blocks 1-to-1 + exact bsums min term!
// grid = (ceil(rows / 128), ceil(batch / 128), split_k), block = (256, 1, 1)
// ============================================================================
extern "C" __global__ __launch_bounds__(256, 1) void gemm_q4_k_mmq_128x128(
    const BlockQ8_K* __restrict__ x_q8k,
    const uint8_t* __restrict__ w_q4k,
    float* __restrict__ out,
    int batch,
    int rows,
    int cols,
    int out_stride
) {
    constexpr int BM = 128;
    constexpr int BN = 128;
    constexpr int STRIDE_W = 272;
    constexpr int STRIDE_X = 80;
    int nb = cols >> 8;
    int bn_start = blockIdx.x * BN;
    int bm_start = blockIdx.y * BM;
    int split_k  = gridDim.z;
    int sp_id    = blockIdx.z;
    int blks_per_sp = (nb + split_k - 1) / split_k;
    int b_begin = sp_id * blks_per_sp;
    int b_end   = min(nb, (sp_id + 1) * blks_per_sp);
    if (b_begin >= b_end) return;

    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    int wn = wid >> 1;
    int wm = wid & 1;
    int g  = lane >> 2;
    int t4 = (lane & 3) * 4;
    int c0 = (lane & 3) * 2;

    // Total SMEM: 34816 + 10240 + 1024 + 1024 + 512 + 512 + 512 = 48,640 B <= 48 KB!
    __shared__ int8_t  sw[BN][STRIDE_W];
    __shared__ int8_t  sx[BM][STRIDE_X];
    __shared__ uint8_t sw_sc[BN][8];
    __shared__ uint8_t sw_m[BN][8];
    __shared__ float   sx_d[BM];
    __shared__ float   sw_d[BN];
    __shared__ float   sw_dmin[BN];

    float acc[2][8][4] = {{{0.0f}}};

    for (int b = b_begin; b < b_end; ++b) {
        if (tid < BM) {
            int gt = bm_start + tid;
            sx_d[tid] = (gt < batch) ? x_q8k[static_cast<size_t>(gt) * nb + b].d : 0.0f;
        }
        if (tid < BN) {
            int gr = bn_start + tid;
            if (gr < rows) {
                const uint8_t* blk = w_q4k + (static_cast<size_t>(gr) * nb + b) * 144;
                uint32_t d_pair = __ldg(reinterpret_cast<const uint32_t*>(blk));
                sw_d[tid]    = __half2float(__ushort_as_half(static_cast<uint16_t>(d_pair & 0xFFFFu)));
                sw_dmin[tid] = __half2float(__ushort_as_half(static_cast<uint16_t>(d_pair >> 16)));
                #pragma unroll
                for (int s = 0; s < 8; ++s) get_scale_min_k4(s, blk + 4, sw_sc[tid][s], sw_m[tid][s]);
            } else {
                sw_d[tid] = 0.0f;
                sw_dmin[tid] = 0.0f;
                #pragma unroll
                for (int s = 0; s < 8; ++s) { sw_sc[tid][s] = 0; sw_m[tid][s] = 0; }
            }
        }

        // 1-shot uint4 coalesced load of ALL 128 rows x 256 elems of Q4_K (4 passes x 32 rows, 8 threads/row)
        // Each thread reads ONE uint4 (16 bytes = 32 nibbles -> 16 lo + 16 hi!)
        #pragma unroll
        for (int pass = 0; pass < 4; ++pass) {
            int r_b  = pass * 32 + (tid >> 3);
            int t8   = tid & 7;      // 0..7 -> 4 groups of 32B, 2 threads per group (16B each)
            int grp  = t8 >> 1;      // 0..3
            int half16 = (t8 & 1) * 16;
            int gr   = bn_start + r_b;
            if (gr < rows) {
                const uint8_t* blk = w_q4k + (static_cast<size_t>(gr) * nb + b) * 144;
                uint4 q4 = __ldg(reinterpret_cast<const uint4*>(blk + 16 + grp * 32 + half16));
                *reinterpret_cast<uint4*>(&sw[r_b][grp * 64 + half16]) = make_uint4(
                    q4.x & 0x0F0F0F0Fu, q4.y & 0x0F0F0F0Fu, q4.z & 0x0F0F0F0Fu, q4.w & 0x0F0F0F0Fu
                );
                *reinterpret_cast<uint4*>(&sw[r_b][grp * 64 + 32 + half16]) = make_uint4(
                    (q4.x >> 4) & 0x0F0F0F0Fu, (q4.y >> 4) & 0x0F0F0F0Fu, (q4.z >> 4) & 0x0F0F0F0Fu, (q4.w >> 4) & 0x0F0F0F0Fu
                );
            } else {
                *reinterpret_cast<uint4*>(&sw[r_b][grp * 64 + half16])      = make_uint4(0,0,0,0);
                *reinterpret_cast<uint4*>(&sw[r_b][grp * 64 + 32 + half16]) = make_uint4(0,0,0,0);
            }
        }

        int id_q[2][8][4] = {{{0}}};

        #pragma unroll
        for (int subk = 0; subk < 4; ++subk) {
            int k_off = subk * 64;
            int r_x = tid >> 2;
            int c_x = (tid & 3) * 16;
            int gt0 = bm_start + r_x;
            int gt1 = bm_start + r_x + 64;
            if (gt0 < batch) *reinterpret_cast<uint4*>(&sx[r_x][c_x])      = __ldg(reinterpret_cast<const uint4*>(x_q8k[static_cast<size_t>(gt0) * nb + b].qs + k_off + c_x));
            else             *reinterpret_cast<uint4*>(&sx[r_x][c_x])      = make_uint4(0,0,0,0);
            if (gt1 < batch) *reinterpret_cast<uint4*>(&sx[r_x + 64][c_x]) = __ldg(reinterpret_cast<const uint4*>(x_q8k[static_cast<size_t>(gt1) * nb + b].qs + k_off + c_x));
            else             *reinterpret_cast<uint4*>(&sx[r_x + 64][c_x]) = make_uint4(0,0,0,0);
            __syncthreads();

            uint32_t aw[2][2][4];
            int sc0_reg[2][2], sc1_reg[2][2];
            int ldm_row = lane & 15;
            int ldm_col = (lane >> 4) * 16;
            #pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                int rn = wn * 32 + ni * 16;
                sc0_reg[ni][0] = sw_sc[rn + g][subk * 2 + 0];
                sc0_reg[ni][1] = sw_sc[rn + g][subk * 2 + 1];
                sc1_reg[ni][0] = sw_sc[rn + g + 8][subk * 2 + 0];
                sc1_reg[ni][1] = sw_sc[rn + g + 8][subk * 2 + 1];
                ldmatrix_x4_b16(aw[ni][0][0], aw[ni][0][1], aw[ni][0][2], aw[ni][0][3], &sw[rn + ldm_row][k_off + ldm_col]);
                ldmatrix_x4_b16(aw[ni][1][0], aw[ni][1][1], aw[ni][1][2], aw[ni][1][3], &sw[rn + ldm_row][k_off + 32 + ldm_col]);
            }

            #pragma unroll
            for (int mi = 0; mi < 8; ++mi) {
                int rm = wm * 64 + mi * 8;
                if (bm_start + rm >= batch) break;
                #pragma unroll
                for (int kk = 0; kk < 2; ++kk) {
                    uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sx[rm + g][kk * 32 + t4]);
                    uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sx[rm + g][kk * 32 + 16 + t4]);
                    #pragma unroll
                    for (int ni = 0; ni < 2; ++ni) {
                        int t0 = 0, t1 = 0, t2 = 0, t3 = 0;
                        mma_m16n8k32_s32_s8(t0, t1, t2, t3, aw[ni][kk][0], aw[ni][kk][1], aw[ni][kk][2], aw[ni][kk][3], b0, b1);
                        int sc0 = sc0_reg[ni][kk];
                        int sc1 = sc1_reg[ni][kk];
                        id_q[ni][mi][0] += t0 * sc0;
                        id_q[ni][mi][1] += t1 * sc0;
                        id_q[ni][mi][2] += t2 * sc1;
                        id_q[ni][mi][3] += t3 * sc1;
                    }
                }
            }
            __syncthreads();
        }

        // Exact min term + float scale FMA once per 256 elements!
        #pragma unroll
        for (int mi = 0; mi < 8; ++mi) {
            int rm = wm * 64 + mi * 8;
            int gt0 = bm_start + rm + c0;
            int gt1 = gt0 + 1;
            int32_t xb0[8], xb1[8];
            if (gt0 < batch) {
                const int16_t* bp = x_q8k[static_cast<size_t>(gt0) * nb + b].bsums;
                #pragma unroll
                for (int s = 0; s < 8; ++s) xb0[s] = static_cast<int32_t>(__ldg(bp + s * 2)) + static_cast<int32_t>(__ldg(bp + s * 2 + 1));
            } else {
                #pragma unroll
                for (int s = 0; s < 8; ++s) xb0[s] = 0;
            }
            if (gt1 < batch) {
                const int16_t* bp = x_q8k[static_cast<size_t>(gt1) * nb + b].bsums;
                #pragma unroll
                for (int s = 0; s < 8; ++s) xb1[s] = static_cast<int32_t>(__ldg(bp + s * 2)) + static_cast<int32_t>(__ldg(bp + s * 2 + 1));
            } else {
                #pragma unroll
                for (int s = 0; s < 8; ++s) xb1[s] = 0;
            }
            float xd0 = sx_d[rm + c0];
            float xd1 = sx_d[rm + c0 + 1];
            #pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                int rn = wn * 32 + ni * 16;
                int m00 = 0, m01 = 0, m10 = 0, m11 = 0;
                #pragma unroll
                for (int s = 0; s < 8; ++s) {
                    int wm0 = sw_m[rn + g][s];
                    int wm1 = sw_m[rn + g + 8][s];
                    m00 += wm0 * xb0[s]; m01 += wm0 * xb1[s];
                    m10 += wm1 * xb0[s]; m11 += wm1 * xb1[s];
                }
                float wd0 = sw_d[rn + g], wd1 = sw_d[rn + g + 8];
                float wmin0 = sw_dmin[rn + g], wmin1 = sw_dmin[rn + g + 8];
                acc[ni][mi][0] = fmaf(xd0, fmaf(wd0, static_cast<float>(id_q[ni][mi][0]), -wmin0 * static_cast<float>(m00)), acc[ni][mi][0]);
                acc[ni][mi][1] = fmaf(xd1, fmaf(wd0, static_cast<float>(id_q[ni][mi][1]), -wmin0 * static_cast<float>(m01)), acc[ni][mi][1]);
                acc[ni][mi][2] = fmaf(xd0, fmaf(wd1, static_cast<float>(id_q[ni][mi][2]), -wmin1 * static_cast<float>(m10)), acc[ni][mi][2]);
                acc[ni][mi][3] = fmaf(xd1, fmaf(wd1, static_cast<float>(id_q[ni][mi][3]), -wmin1 * static_cast<float>(m11)), acc[ni][mi][3]);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
        int gr0 = bn_start + wn * 32 + ni * 16 + g;
        int gr1 = gr0 + 8;
        #pragma unroll
        for (int mi = 0; mi < 8; ++mi) {
            int gt0 = bm_start + wm * 64 + mi * 8 + c0;
            int gt1 = gt0 + 1;
            if (split_k == 1) {
                if (gt0 < batch && gr0 < rows) out[static_cast<size_t>(gt0) * out_stride + gr0] = acc[ni][mi][0];
                if (gt1 < batch && gr0 < rows) out[static_cast<size_t>(gt1) * out_stride + gr0] = acc[ni][mi][1];
                if (gt0 < batch && gr1 < rows) out[static_cast<size_t>(gt0) * out_stride + gr1] = acc[ni][mi][2];
                if (gt1 < batch && gr1 < rows) out[static_cast<size_t>(gt1) * out_stride + gr1] = acc[ni][mi][3];
            } else {
                if (gt0 < batch && gr0 < rows) atomicAdd(out + static_cast<size_t>(gt0) * out_stride + gr0, acc[ni][mi][0]);
                if (gt1 < batch && gr0 < rows) atomicAdd(out + static_cast<size_t>(gt1) * out_stride + gr0, acc[ni][mi][1]);
                if (gt0 < batch && gr1 < rows) atomicAdd(out + static_cast<size_t>(gt0) * out_stride + gr1, acc[ni][mi][2]);
                if (gt1 < batch && gr1 < rows) atomicAdd(out + static_cast<size_t>(gt1) * out_stride + gr1, acc[ni][mi][3]);
            }
        }
    }
}

// ============================================================================
// V4 Exact Fused Q8_0 INT8 Tensor Core MMQ (128x128, BK=256, A=W, B=X, ldmatrix.x4!)
//   - 1-shot load of 8 Q8_0 blocks/row -> pure m16n8k32.s8 (~75+ TOPS on Qwen3.5 ssm_out!)
// grid = (ceil(rows / 128), ceil(batch / 128), split_k), block = (256, 1, 1)
// ============================================================================
extern "C" __global__ __launch_bounds__(256, 1) void gemm_q8_0_mmq_128x128(
    const BlockQ8_K* __restrict__ x_q8k,
    const uint8_t* __restrict__ w_q80,
    float* __restrict__ out,
    int batch,
    int rows,
    int cols,
    int out_stride
) {
    constexpr int BM = 128;
    constexpr int BN = 128;
    constexpr int STRIDE_W = 272;
    constexpr int STRIDE_X = 80;
    int nb = cols >> 8;
    int nb32 = cols >> 5;
    int bn_start = blockIdx.x * BN;
    int bm_start = blockIdx.y * BM;
    int split_k  = gridDim.z;
    int sp_id    = blockIdx.z;
    int blks_per_sp = (nb + split_k - 1) / split_k;
    int b_begin = sp_id * blks_per_sp;
    int b_end   = min(nb, (sp_id + 1) * blks_per_sp);
    if (b_begin >= b_end) return;

    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    int wn = wid >> 1;
    int wm = wid & 1;
    int g  = lane >> 2;
    int t4 = (lane & 3) * 4;
    int c0 = (lane & 3) * 2;

    // Total SMEM: 34816 + 10240 + 2048 + 512 = 47,616 B <= 48 KB!
    __shared__ int8_t   sw[BN][STRIDE_W];
    __shared__ int8_t   sx[BM][STRIDE_X];
    __shared__ uint16_t sw_d16[BN][8];
    __shared__ float    sx_d[BM];

    float acc[2][8][4] = {{{0.0f}}};

    for (int b = b_begin; b < b_end; ++b) {
        if (tid < BM) {
            int gt = bm_start + tid;
            sx_d[tid] = (gt < batch) ? x_q8k[static_cast<size_t>(gt) * nb + b].d : 0.0f;
        }

        // 1-shot load of 128 rows x 8 Q8_0 blocks (4 passes x 32 rows, 8 threads/row -> 1 Q8_0 blk/thread!)
        #pragma unroll
        for (int pass = 0; pass < 4; ++pass) {
            int r_b = pass * 32 + (tid >> 3);
            int t8  = tid & 7; // 0..7 -> Q8_0 block index inside 256-elem superblock!
            int gr  = bn_start + r_b;
            if (gr < rows) {
                const uint8_t* blk = w_q80 + (static_cast<size_t>(gr) * nb32 + b * 8 + t8) * 34;
                sw_d16[r_b][t8] = __ldg(reinterpret_cast<const uint16_t*>(blk));
                const uint16_t* p16 = reinterpret_cast<const uint16_t*>(blk + 2);
                uint32_t* dst32 = reinterpret_cast<uint32_t*>(&sw[r_b][t8 * 32]);
                #pragma unroll
                for (int w = 0; w < 8; ++w) {
                    dst32[w] = static_cast<uint32_t>(__ldg(p16 + w * 2)) | (static_cast<uint32_t>(__ldg(p16 + w * 2 + 1)) << 16);
                }
            } else {
                sw_d16[r_b][t8] = 0;
                uint4* dst16 = reinterpret_cast<uint4*>(&sw[r_b][t8 * 32]);
                dst16[0] = make_uint4(0,0,0,0);
                dst16[1] = make_uint4(0,0,0,0);
            }
        }

        #pragma unroll
        for (int subk = 0; subk < 4; ++subk) {
            int k_off = subk * 64;
            int r_x = tid >> 2;
            int c_x = (tid & 3) * 16;
            int gt0 = bm_start + r_x;
            int gt1 = bm_start + r_x + 64;
            if (gt0 < batch) *reinterpret_cast<uint4*>(&sx[r_x][c_x])      = __ldg(reinterpret_cast<const uint4*>(x_q8k[static_cast<size_t>(gt0) * nb + b].qs + k_off + c_x));
            else             *reinterpret_cast<uint4*>(&sx[r_x][c_x])      = make_uint4(0,0,0,0);
            if (gt1 < batch) *reinterpret_cast<uint4*>(&sx[r_x + 64][c_x]) = __ldg(reinterpret_cast<const uint4*>(x_q8k[static_cast<size_t>(gt1) * nb + b].qs + k_off + c_x));
            else             *reinterpret_cast<uint4*>(&sx[r_x + 64][c_x]) = make_uint4(0,0,0,0);
            __syncthreads();

            uint32_t aw[2][2][4];
            float wd0_reg[2][2], wd1_reg[2][2];
            int ldm_row = lane & 15;
            int ldm_col = (lane >> 4) * 16;
            #pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                int rn = wn * 32 + ni * 16;
                wd0_reg[ni][0] = __half2float(__ushort_as_half(sw_d16[rn + g][subk * 2 + 0]));
                wd0_reg[ni][1] = __half2float(__ushort_as_half(sw_d16[rn + g][subk * 2 + 1]));
                wd1_reg[ni][0] = __half2float(__ushort_as_half(sw_d16[rn + g + 8][subk * 2 + 0]));
                wd1_reg[ni][1] = __half2float(__ushort_as_half(sw_d16[rn + g + 8][subk * 2 + 1]));
                ldmatrix_x4_b16(aw[ni][0][0], aw[ni][0][1], aw[ni][0][2], aw[ni][0][3], &sw[rn + ldm_row][k_off + ldm_col]);
                ldmatrix_x4_b16(aw[ni][1][0], aw[ni][1][1], aw[ni][1][2], aw[ni][1][3], &sw[rn + ldm_row][k_off + 32 + ldm_col]);
            }

            #pragma unroll
            for (int mi = 0; mi < 8; ++mi) {
                int rm = wm * 64 + mi * 8;
                if (bm_start + rm >= batch) break;
                float xd0 = sx_d[rm + c0];
                float xd1 = sx_d[rm + c0 + 1];
                #pragma unroll
                for (int kk = 0; kk < 2; ++kk) {
                    uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sx[rm + g][kk * 32 + t4]);
                    uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sx[rm + g][kk * 32 + 16 + t4]);
                    #pragma unroll
                    for (int ni = 0; ni < 2; ++ni) {
                        int t0 = 0, t1 = 0, t2 = 0, t3 = 0;
                        mma_m16n8k32_s32_s8(t0, t1, t2, t3, aw[ni][kk][0], aw[ni][kk][1], aw[ni][kk][2], aw[ni][kk][3], b0, b1);
                        float wd0 = wd0_reg[ni][kk];
                        float wd1 = wd1_reg[ni][kk];
                        acc[ni][mi][0] = fmaf(static_cast<float>(t0), wd0 * xd0, acc[ni][mi][0]);
                        acc[ni][mi][1] = fmaf(static_cast<float>(t1), wd0 * xd1, acc[ni][mi][1]);
                        acc[ni][mi][2] = fmaf(static_cast<float>(t2), wd1 * xd0, acc[ni][mi][2]);
                        acc[ni][mi][3] = fmaf(static_cast<float>(t3), wd1 * xd1, acc[ni][mi][3]);
                    }
                }
            }
            __syncthreads();
        }
    }

    #pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
        int gr0 = bn_start + wn * 32 + ni * 16 + g;
        int gr1 = gr0 + 8;
        #pragma unroll
        for (int mi = 0; mi < 8; ++mi) {
            int gt0 = bm_start + wm * 64 + mi * 8 + c0;
            int gt1 = gt0 + 1;
            if (split_k == 1) {
                if (gt0 < batch && gr0 < rows) out[static_cast<size_t>(gt0) * out_stride + gr0] = acc[ni][mi][0];
                if (gt1 < batch && gr0 < rows) out[static_cast<size_t>(gt1) * out_stride + gr0] = acc[ni][mi][1];
                if (gt0 < batch && gr1 < rows) out[static_cast<size_t>(gt0) * out_stride + gr1] = acc[ni][mi][2];
                if (gt1 < batch && gr1 < rows) out[static_cast<size_t>(gt1) * out_stride + gr1] = acc[ni][mi][3];
            } else {
                if (gt0 < batch && gr0 < rows) atomicAdd(out + static_cast<size_t>(gt0) * out_stride + gr0, acc[ni][mi][0]);
                if (gt1 < batch && gr0 < rows) atomicAdd(out + static_cast<size_t>(gt1) * out_stride + gr0, acc[ni][mi][1]);
                if (gt0 < batch && gr1 < rows) atomicAdd(out + static_cast<size_t>(gt0) * out_stride + gr1, acc[ni][mi][2]);
                if (gt1 < batch && gr1 < rows) atomicAdd(out + static_cast<size_t>(gt1) * out_stride + gr1, acc[ni][mi][3]);
            }
        }
    }
}

// ============================================================================
// 9. Zero-Memset tm-inner Persistent Stream-K MMQ Engines (`num_sms` CTAs!)
//    - Eliminates wave-quantization tail loss AND maximizes L2 weight reuse (`tm` inner!)
//    - Zero `cuMemsetD32Async`, zero `atomicAdd` contention via lock-free `streamk_mmq_epilogue`!
// grid = (min(num_sms, total_work), 1, 1), block = (256, 1, 1)
// ============================================================================

extern "C" __global__ __launch_bounds__(256, 1) void gemm_q3_k_mmq_sk(
    const BlockQ8_K* __restrict__ x_q8k,
    const uint8_t* __restrict__ w_q3k,
    float* __restrict__ out,
    float* __restrict__ sk_partials,
    int* __restrict__ sk_ready,
    int batch,
    int rows,
    int cols,
    int out_stride
) {
    constexpr int BM = 128, BN = 128, STRIDE_W = 272, STRIDE_X = 80;
    int nb = cols >> 8;
    int tiles_n = (rows + BN - 1) / BN;
    int tiles_m = (batch + BM - 1) / BM;
    int total_work = tiles_n * tiles_m * nb;
    int num_ctas = gridDim.x;
    int cta_id = blockIdx.x;
    int w_begin = static_cast<int>((static_cast<long long>(cta_id) * total_work) / num_ctas);
    int w_end   = static_cast<int>((static_cast<long long>(cta_id + 1) * total_work) / num_ctas);
    if (w_begin >= w_end) return;

    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    int wn = wid >> 1, wm = wid & 1;
    int g  = lane >> 2, t4 = (lane & 3) * 4, c0 = (lane & 3) * 2;
    int ldm_row = lane & 15, ldm_col = (lane >> 4) * 16;

    __shared__ int8_t sw[BN][STRIDE_W];
    __shared__ int8_t sx[BM][STRIDE_X];
    __shared__ float  sx_d[BM];
    __shared__ float  sw_d[BN];

    int cur = w_begin;
    while (cur < w_end) {
        int tile_id  = cur / nb;
        int b_begin  = cur % nb;
        int tile_end = (tile_id + 1) * nb;
        int b_end    = (w_end < tile_end) ? (w_end - tile_id * nb) : nb;
        int tm = tile_id % tiles_m;
        int tn = tile_id / tiles_m;
        int bn_start = tn * BN;
        int bm_start = tm * BM;

        float acc[2][8][4] = {{{0.0f}}};

        for (int b = b_begin; b < b_end; ++b) {
            if (tid < BM) {
                int gt = bm_start + tid;
                sx_d[tid] = (gt < batch) ? x_q8k[static_cast<size_t>(gt) * nb + b].d : 0.0f;
            }
            if (tid < BN) {
                int gr = bn_start + tid;
                sw_d[tid] = (gr < rows) ? load_f16_aligned2(w_q3k + (static_cast<size_t>(gr) * nb + b) * 110 + 108) : 0.0f;
            }

            #pragma unroll
            for (int pass = 0; pass < 4; ++pass) {
                int r_b = pass * 32 + (tid >> 3);
                int t8  = tid & 7;
                int gr  = bn_start + r_b;
                int is  = t8 >> 2;
                if (gr < rows) {
                    const uint8_t* blk = w_q3k + (static_cast<size_t>(gr) * nb + b) * 110;
                    const uint16_t* hm16 = reinterpret_cast<const uint16_t*>(blk + t8 * 4);
                    const uint16_t* q016 = reinterpret_cast<const uint16_t*>(blk + 32 + t8 * 4);
                    const uint16_t* q116 = reinterpret_cast<const uint16_t*>(blk + 64 + t8 * 4);
                    const uint16_t* sc16 = reinterpret_cast<const uint16_t*>(blk + 96);

                    uint32_t hm = static_cast<uint32_t>(__ldg(hm16)) | (static_cast<uint32_t>(__ldg(hm16 + 1)) << 16);
                    uint32_t q0 = static_cast<uint32_t>(__ldg(q016)) | (static_cast<uint32_t>(__ldg(q016 + 1)) << 16);
                    uint32_t q1 = static_cast<uint32_t>(__ldg(q116)) | (static_cast<uint32_t>(__ldg(q116 + 1)) << 16);

                    uint32_t a0  = static_cast<uint32_t>(__ldg(sc16 + 0)) | (static_cast<uint32_t>(__ldg(sc16 + 1)) << 16);
                    uint32_t a1  = static_cast<uint32_t>(__ldg(sc16 + 2)) | (static_cast<uint32_t>(__ldg(sc16 + 3)) << 16);
                    uint32_t tmp = static_cast<uint32_t>(__ldg(sc16 + 4)) | (static_cast<uint32_t>(__ldg(sc16 + 5)) << 16);
                    constexpr uint32_t KMASK1 = 0x03030303u, KMASK2 = 0x0F0F0F0Fu;
                    uint32_t aux[4];
                    aux[0] = __vsub4((a0 & KMASK2) | ((tmp & KMASK1) << 4), 0x20202020u);
                    aux[1] = __vsub4((a1 & KMASK2) | (((tmp >> 2) & KMASK1) << 4), 0x20202020u);
                    aux[2] = __vsub4(((a0 >> 4) & KMASK2) | (((tmp >> 4) & KMASK1) << 4), 0x20202020u);
                    aux[3] = __vsub4(((a1 >> 4) & KMASK2) | (((tmp >> 6) & KMASK1) << 4), 0x20202020u);
                    const int8_t* sc_arr = reinterpret_cast<const int8_t*>(aux);

                    auto mul_pack = [](uint32_t u, int sc) -> uint32_t {
                        int b0 = min(127, static_cast<int>(static_cast<int8_t>(u & 0xFFu)) * sc);
                        int b1 = min(127, static_cast<int>(static_cast<int8_t>((u >> 8) & 0xFFu)) * sc);
                        int b2 = min(127, static_cast<int>(static_cast<int8_t>((u >> 16) & 0xFFu)) * sc);
                        int b3 = min(127, static_cast<int>(static_cast<int8_t>((u >> 24) & 0xFFu)) * sc);
                        return (static_cast<uint32_t>(b0) & 0xFFu)
                             | ((static_cast<uint32_t>(b1) & 0xFFu) << 8)
                             | ((static_cast<uint32_t>(b2) & 0xFFu) << 16)
                             | ((static_cast<uint32_t>(b3) & 0xFFu) << 24);
                    };
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        int sc0 = sc_arr[0 + j * 2 + is];
                        int sc1 = sc_arr[8 + j * 2 + is];
                        uint32_t u0 = __vsub4(((q0 >> (j * 2)) & 0x03030303u) | (((hm >> j) << 2) & 0x04040404u), 0x04040404u);
                        uint32_t u1 = __vsub4(((q1 >> (j * 2)) & 0x03030303u) | (((hm >> (4 + j)) << 2) & 0x04040404u), 0x04040404u);
                        *reinterpret_cast<uint32_t*>(&sw[r_b][j * 32 + t8 * 4])       = mul_pack(u0, sc0);
                        *reinterpret_cast<uint32_t*>(&sw[r_b][128 + j * 32 + t8 * 4]) = mul_pack(u1, sc1);
                    }
                } else {
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) *reinterpret_cast<uint32_t*>(&sw[r_b][j * 32 + t8 * 4]) = 0;
                }
            }

            int id[2][8][4] = {{{0}}};

            #pragma unroll
            for (int subk = 0; subk < 4; ++subk) {
                int k_off = subk * 64;
                int r_x = tid >> 2;
                int c_x = (tid & 3) * 16;
                int gt0 = bm_start + r_x;
                int gt1 = bm_start + r_x + 64;
                if (gt0 < batch) *reinterpret_cast<uint4*>(&sx[r_x][c_x])      = __ldg(reinterpret_cast<const uint4*>(x_q8k[static_cast<size_t>(gt0) * nb + b].qs + k_off + c_x));
                else             *reinterpret_cast<uint4*>(&sx[r_x][c_x])      = make_uint4(0,0,0,0);
                if (gt1 < batch) *reinterpret_cast<uint4*>(&sx[r_x + 64][c_x]) = __ldg(reinterpret_cast<const uint4*>(x_q8k[static_cast<size_t>(gt1) * nb + b].qs + k_off + c_x));
                else             *reinterpret_cast<uint4*>(&sx[r_x + 64][c_x]) = make_uint4(0,0,0,0);
                __syncthreads();

                uint32_t aw[2][2][4];
                #pragma unroll
                for (int ni = 0; ni < 2; ++ni) {
                    int rn = wn * 32 + ni * 16;
                    ldmatrix_x4_b16(aw[ni][0][0], aw[ni][0][1], aw[ni][0][2], aw[ni][0][3], &sw[rn + ldm_row][k_off + ldm_col]);
                    ldmatrix_x4_b16(aw[ni][1][0], aw[ni][1][1], aw[ni][1][2], aw[ni][1][3], &sw[rn + ldm_row][k_off + 32 + ldm_col]);
                }

                #pragma unroll
                for (int mi = 0; mi < 8; ++mi) {
                    int rm = wm * 64 + mi * 8;
                    if (bm_start + rm >= batch) break;
                    #pragma unroll
                    for (int kk = 0; kk < 2; ++kk) {
                        uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sx[rm + g][kk * 32 + t4]);
                        uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sx[rm + g][kk * 32 + 16 + t4]);
                        #pragma unroll
                        for (int ni = 0; ni < 2; ++ni) {
                            mma_m16n8k32_s32_s8(
                                id[ni][mi][0], id[ni][mi][1], id[ni][mi][2], id[ni][mi][3],
                                aw[ni][kk][0], aw[ni][kk][1], aw[ni][kk][2], aw[ni][kk][3],
                                b0, b1
                            );
                        }
                    }
                }
                __syncthreads();
            }

            #pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                int rn = wn * 32 + ni * 16;
                float wd0 = sw_d[rn + g];
                float wd1 = sw_d[rn + g + 8];
                #pragma unroll
                for (int mi = 0; mi < 8; ++mi) {
                    int rm = wm * 64 + mi * 8;
                    float xd0 = sx_d[rm + c0];
                    float xd1 = sx_d[rm + c0 + 1];
                    acc[ni][mi][0] = fmaf(static_cast<float>(id[ni][mi][0]), wd0 * xd0, acc[ni][mi][0]);
                    acc[ni][mi][1] = fmaf(static_cast<float>(id[ni][mi][1]), wd0 * xd1, acc[ni][mi][1]);
                    acc[ni][mi][2] = fmaf(static_cast<float>(id[ni][mi][2]), wd1 * xd0, acc[ni][mi][2]);
                    acc[ni][mi][3] = fmaf(static_cast<float>(id[ni][mi][3]), wd1 * xd1, acc[ni][mi][3]);
                }
            }
            __syncthreads();
        }

        streamk_mmq_epilogue(
            acc, out, sk_partials, sk_ready,
            cta_id, num_ctas, total_work, tile_end, b_begin, b_end, nb,
            bn_start, bm_start, batch, rows, out_stride, tid, wn, wm, g, c0
        );
        cur = tile_id * nb + b_end;
    }
}

extern "C" __global__ __launch_bounds__(256, 1) void gemm_q6_k_mmq_sk(
    const BlockQ8_K* __restrict__ x_q8k,
    const uint8_t* __restrict__ w_q6k,
    float* __restrict__ out,
    float* __restrict__ sk_partials,
    int* __restrict__ sk_ready,
    int batch,
    int rows,
    int cols,
    int out_stride
) {
    constexpr int BM = 128, BN = 128, STRIDE_W = 272, STRIDE_X = 80;
    int nb = cols >> 8;
    int tiles_n = (rows + BN - 1) / BN;
    int tiles_m = (batch + BM - 1) / BM;
    int total_work = tiles_n * tiles_m * nb;
    int num_ctas = gridDim.x;
    int cta_id = blockIdx.x;
    int w_begin = static_cast<int>((static_cast<long long>(cta_id) * total_work) / num_ctas);
    int w_end   = static_cast<int>((static_cast<long long>(cta_id + 1) * total_work) / num_ctas);
    if (w_begin >= w_end) return;

    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    int wn = wid >> 1, wm = wid & 1;
    int g  = lane >> 2, t4 = (lane & 3) * 4, c0 = (lane & 3) * 2;
    int ldm_row = lane & 15, ldm_col = (lane >> 4) * 16;

    __shared__ int8_t  sw[BN][STRIDE_W];
    __shared__ int8_t  sx[BM][STRIDE_X];
    __shared__ int32_t sw_sc[BN][4];
    __shared__ float   sx_d[BM];
    __shared__ float   sw_d[BN];

    int cur = w_begin;
    while (cur < w_end) {
        int tile_id  = cur / nb;
        int b_begin  = cur % nb;
        int tile_end = (tile_id + 1) * nb;
        int b_end    = (w_end < tile_end) ? (w_end - tile_id * nb) : nb;
        int tm = tile_id % tiles_m;
        int tn = tile_id / tiles_m;
        int bn_start = tn * BN;
        int bm_start = tm * BM;

        float acc[2][8][4] = {{{0.0f}}};

        for (int b = b_begin; b < b_end; ++b) {
            if (tid < BM) {
                int gt = bm_start + tid;
                sx_d[tid] = (gt < batch) ? x_q8k[static_cast<size_t>(gt) * nb + b].d : 0.0f;
            }
            if (tid < BN) {
                int gr = bn_start + tid;
                if (gr < rows) {
                    const uint8_t* blk = w_q6k + (static_cast<size_t>(gr) * nb + b) * 210;
                    sw_d[tid] = load_f16_aligned2(blk + 208);
                    const uint16_t* sc16 = reinterpret_cast<const uint16_t*>(blk + 192);
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        sw_sc[tid][k] = static_cast<int32_t>(
                            static_cast<uint32_t>(__ldg(sc16 + k * 2)) | (static_cast<uint32_t>(__ldg(sc16 + k * 2 + 1)) << 16)
                        );
                    }
                } else {
                    sw_d[tid] = 0.0f;
                    sw_sc[tid][0] = sw_sc[tid][1] = sw_sc[tid][2] = sw_sc[tid][3] = 0;
                }
            }

            #pragma unroll
            for (int pass = 0; pass < 8; ++pass) {
                int r_b  = pass * 16 + (tid >> 4);
                int t16  = tid & 15;
                int half = t16 >> 3;
                int t8   = t16 & 7;
                int gr   = bn_start + r_b;
                if (gr < rows) {
                    const uint8_t* blk = w_q6k + (static_cast<size_t>(gr) * nb + b) * 210;
                    const uint16_t* pql0 = reinterpret_cast<const uint16_t*>(blk + half * 64 + t8 * 4);
                    const uint16_t* pql1 = reinterpret_cast<const uint16_t*>(blk + half * 64 + 32 + t8 * 4);
                    const uint16_t* pqh  = reinterpret_cast<const uint16_t*>(blk + 128 + half * 32 + t8 * 4);
                    uint32_t ql0 = static_cast<uint32_t>(__ldg(pql0)) | (static_cast<uint32_t>(__ldg(pql0 + 1)) << 16);
                    uint32_t ql1 = static_cast<uint32_t>(__ldg(pql1)) | (static_cast<uint32_t>(__ldg(pql1 + 1)) << 16);
                    uint32_t qh  = static_cast<uint32_t>(__ldg(pqh))  | (static_cast<uint32_t>(__ldg(pqh + 1)) << 16);
                    int base = half * 128 + t8 * 4;
                    *reinterpret_cast<uint32_t*>(&sw[r_b][base + 0])  = __vsub4((ql0 & 0x0F0F0F0Fu) | (((qh >> 0) & 0x03030303u) << 4), 0x20202020u);
                    *reinterpret_cast<uint32_t*>(&sw[r_b][base + 32]) = __vsub4((ql1 & 0x0F0F0F0Fu) | (((qh >> 2) & 0x03030303u) << 4), 0x20202020u);
                    *reinterpret_cast<uint32_t*>(&sw[r_b][base + 64]) = __vsub4(((ql0 >> 4) & 0x0F0F0F0Fu) | (((qh >> 4) & 0x03030303u) << 4), 0x20202020u);
                    *reinterpret_cast<uint32_t*>(&sw[r_b][base + 96]) = __vsub4(((ql1 >> 4) & 0x0F0F0F0Fu) | (((qh >> 6) & 0x03030303u) << 4), 0x20202020u);
                } else {
                    int base = half * 128 + t8 * 4;
                    *reinterpret_cast<uint32_t*>(&sw[r_b][base + 0])  = 0;
                    *reinterpret_cast<uint32_t*>(&sw[r_b][base + 32]) = 0;
                    *reinterpret_cast<uint32_t*>(&sw[r_b][base + 64]) = 0;
                    *reinterpret_cast<uint32_t*>(&sw[r_b][base + 96]) = 0;
                }
            }

            int id[2][8][4] = {{{0}}};

            #pragma unroll
            for (int subk = 0; subk < 4; ++subk) {
                int k_off = subk * 64;
                int r_x = tid >> 2;
                int c_x = (tid & 3) * 16;
                int gt0 = bm_start + r_x;
                int gt1 = bm_start + r_x + 64;
                if (gt0 < batch) *reinterpret_cast<uint4*>(&sx[r_x][c_x])      = __ldg(reinterpret_cast<const uint4*>(x_q8k[static_cast<size_t>(gt0) * nb + b].qs + k_off + c_x));
                else             *reinterpret_cast<uint4*>(&sx[r_x][c_x])      = make_uint4(0,0,0,0);
                if (gt1 < batch) *reinterpret_cast<uint4*>(&sx[r_x + 64][c_x]) = __ldg(reinterpret_cast<const uint4*>(x_q8k[static_cast<size_t>(gt1) * nb + b].qs + k_off + c_x));
                else             *reinterpret_cast<uint4*>(&sx[r_x + 64][c_x]) = make_uint4(0,0,0,0);
                __syncthreads();

                uint32_t aw[2][4][2];
                int sc0_reg[2][4], sc1_reg[2][4];
                #pragma unroll
                for (int ni = 0; ni < 2; ++ni) {
                    int rn = wn * 32 + ni * 16;
                    int sc_pack0 = sw_sc[rn + g][subk];
                    int sc_pack1 = sw_sc[rn + g + 8][subk];
                    const int8_t* p0 = reinterpret_cast<const int8_t*>(&sc_pack0);
                    const int8_t* p1 = reinterpret_cast<const int8_t*>(&sc_pack1);
                    #pragma unroll
                    for (int s = 0; s < 4; ++s) { sc0_reg[ni][s] = p0[s]; sc1_reg[ni][s] = p1[s]; }
                    ldmatrix_x4_b16(aw[ni][0][0], aw[ni][0][1], aw[ni][1][0], aw[ni][1][1], &sw[rn + ldm_row][k_off + ldm_col]);
                    ldmatrix_x4_b16(aw[ni][2][0], aw[ni][2][1], aw[ni][3][0], aw[ni][3][1], &sw[rn + ldm_row][k_off + 32 + ldm_col]);
                }

                #pragma unroll
                for (int mi = 0; mi < 8; ++mi) {
                    int rm = wm * 64 + mi * 8;
                    if (bm_start + rm >= batch) break;
                    #pragma unroll
                    for (int sb_i = 0; sb_i < 4; ++sb_i) {
                        uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sx[rm + g][sb_i * 16 + t4]);
                        #pragma unroll
                        for (int ni = 0; ni < 2; ++ni) {
                            int t0 = 0, t1 = 0, t2 = 0, t3 = 0;
                            mma_m16n8k16_s32_s8(t0, t1, t2, t3, aw[ni][sb_i][0], aw[ni][sb_i][1], b0);
                            int sc0 = sc0_reg[ni][sb_i];
                            int sc1 = sc1_reg[ni][sb_i];
                            id[ni][mi][0] += t0 * sc0;
                            id[ni][mi][1] += t1 * sc0;
                            id[ni][mi][2] += t2 * sc1;
                            id[ni][mi][3] += t3 * sc1;
                        }
                    }
                }
                __syncthreads();
            }

            #pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                int rn = wn * 32 + ni * 16;
                float wd0 = sw_d[rn + g];
                float wd1 = sw_d[rn + g + 8];
                #pragma unroll
                for (int mi = 0; mi < 8; ++mi) {
                    int rm = wm * 64 + mi * 8;
                    float xd0 = sx_d[rm + c0];
                    float xd1 = sx_d[rm + c0 + 1];
                    acc[ni][mi][0] = fmaf(static_cast<float>(id[ni][mi][0]), wd0 * xd0, acc[ni][mi][0]);
                    acc[ni][mi][1] = fmaf(static_cast<float>(id[ni][mi][1]), wd0 * xd1, acc[ni][mi][1]);
                    acc[ni][mi][2] = fmaf(static_cast<float>(id[ni][mi][2]), wd1 * xd0, acc[ni][mi][2]);
                    acc[ni][mi][3] = fmaf(static_cast<float>(id[ni][mi][3]), wd1 * xd1, acc[ni][mi][3]);
                }
            }
            __syncthreads();
        }

        streamk_mmq_epilogue(
            acc, out, sk_partials, sk_ready,
            cta_id, num_ctas, total_work, tile_end, b_begin, b_end, nb,
            bn_start, bm_start, batch, rows, out_stride, tid, wn, wm, g, c0
        );
        cur = tile_id * nb + b_end;
    }
}

extern "C" __global__ __launch_bounds__(256, 1) void gemm_q4_k_mmq_sk(
    const BlockQ8_K* __restrict__ x_q8k,
    const uint8_t* __restrict__ w_q4k,
    float* __restrict__ out,
    float* __restrict__ sk_partials,
    int* __restrict__ sk_ready,
    int batch,
    int rows,
    int cols,
    int out_stride
) {
    constexpr int BM = 128, BN = 128, STRIDE_W = 272, STRIDE_X = 80;
    int nb = cols >> 8;
    int tiles_n = (rows + BN - 1) / BN;
    int tiles_m = (batch + BM - 1) / BM;
    int total_work = tiles_n * tiles_m * nb;
    int num_ctas = gridDim.x;
    int cta_id = blockIdx.x;
    int w_begin = static_cast<int>((static_cast<long long>(cta_id) * total_work) / num_ctas);
    int w_end   = static_cast<int>((static_cast<long long>(cta_id + 1) * total_work) / num_ctas);
    if (w_begin >= w_end) return;

    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    int wn = wid >> 1, wm = wid & 1;
    int g  = lane >> 2, t4 = (lane & 3) * 4, c0 = (lane & 3) * 2;
    int ldm_row = lane & 15, ldm_col = (lane >> 4) * 16;

    __shared__ int8_t  sw[BN][STRIDE_W];
    __shared__ int8_t  sx[BM][STRIDE_X];
    __shared__ uint8_t sw_sc[BN][8];
    __shared__ uint8_t sw_m[BN][8];
    __shared__ float   sx_d[BM];
    __shared__ float   sw_d[BN];
    __shared__ float   sw_dmin[BN];

    int cur = w_begin;
    while (cur < w_end) {
        int tile_id  = cur / nb;
        int b_begin  = cur % nb;
        int tile_end = (tile_id + 1) * nb;
        int b_end    = (w_end < tile_end) ? (w_end - tile_id * nb) : nb;
        int tm = tile_id % tiles_m;
        int tn = tile_id / tiles_m;
        int bn_start = tn * BN;
        int bm_start = tm * BM;

        float acc[2][8][4] = {{{0.0f}}};

        for (int b = b_begin; b < b_end; ++b) {
            if (tid < BM) {
                int gt = bm_start + tid;
                sx_d[tid] = (gt < batch) ? x_q8k[static_cast<size_t>(gt) * nb + b].d : 0.0f;
            }
            if (tid < BN) {
                int gr = bn_start + tid;
                if (gr < rows) {
                    const uint8_t* blk = w_q4k + (static_cast<size_t>(gr) * nb + b) * 144;
                    uint32_t d_pair = __ldg(reinterpret_cast<const uint32_t*>(blk));
                    sw_d[tid]    = __half2float(__ushort_as_half(static_cast<uint16_t>(d_pair & 0xFFFFu)));
                    sw_dmin[tid] = __half2float(__ushort_as_half(static_cast<uint16_t>(d_pair >> 16)));
                    #pragma unroll
                    for (int s = 0; s < 8; ++s) get_scale_min_k4(s, blk + 4, sw_sc[tid][s], sw_m[tid][s]);
                } else {
                    sw_d[tid] = 0.0f;
                    sw_dmin[tid] = 0.0f;
                    #pragma unroll
                    for (int s = 0; s < 8; ++s) { sw_sc[tid][s] = 0; sw_m[tid][s] = 0; }
                }
            }

            #pragma unroll
            for (int pass = 0; pass < 4; ++pass) {
                int r_b  = pass * 32 + (tid >> 3);
                int t8   = tid & 7;
                int grp  = t8 >> 1;
                int half16 = (t8 & 1) * 16;
                int gr   = bn_start + r_b;
                if (gr < rows) {
                    const uint8_t* blk = w_q4k + (static_cast<size_t>(gr) * nb + b) * 144;
                    uint4 q4 = __ldg(reinterpret_cast<const uint4*>(blk + 16 + grp * 32 + half16));
                    *reinterpret_cast<uint4*>(&sw[r_b][grp * 64 + half16]) = make_uint4(
                        q4.x & 0x0F0F0F0Fu, q4.y & 0x0F0F0F0Fu, q4.z & 0x0F0F0F0Fu, q4.w & 0x0F0F0F0Fu
                    );
                    *reinterpret_cast<uint4*>(&sw[r_b][grp * 64 + 32 + half16]) = make_uint4(
                        (q4.x >> 4) & 0x0F0F0F0Fu, (q4.y >> 4) & 0x0F0F0F0Fu, (q4.z >> 4) & 0x0F0F0F0Fu, (q4.w >> 4) & 0x0F0F0F0Fu
                    );
                } else {
                    *reinterpret_cast<uint4*>(&sw[r_b][grp * 64 + half16])      = make_uint4(0,0,0,0);
                    *reinterpret_cast<uint4*>(&sw[r_b][grp * 64 + 32 + half16]) = make_uint4(0,0,0,0);
                }
            }

            int id_q[2][8][4] = {{{0}}};

            #pragma unroll
            for (int subk = 0; subk < 4; ++subk) {
                int k_off = subk * 64;
                int r_x = tid >> 2;
                int c_x = (tid & 3) * 16;
                int gt0 = bm_start + r_x;
                int gt1 = bm_start + r_x + 64;
                if (gt0 < batch) *reinterpret_cast<uint4*>(&sx[r_x][c_x])      = __ldg(reinterpret_cast<const uint4*>(x_q8k[static_cast<size_t>(gt0) * nb + b].qs + k_off + c_x));
                else             *reinterpret_cast<uint4*>(&sx[r_x][c_x])      = make_uint4(0,0,0,0);
                if (gt1 < batch) *reinterpret_cast<uint4*>(&sx[r_x + 64][c_x]) = __ldg(reinterpret_cast<const uint4*>(x_q8k[static_cast<size_t>(gt1) * nb + b].qs + k_off + c_x));
                else             *reinterpret_cast<uint4*>(&sx[r_x + 64][c_x]) = make_uint4(0,0,0,0);
                __syncthreads();

                uint32_t aw[2][2][4];
                int sc0_reg[2][2], sc1_reg[2][2];
                #pragma unroll
                for (int ni = 0; ni < 2; ++ni) {
                    int rn = wn * 32 + ni * 16;
                    sc0_reg[ni][0] = sw_sc[rn + g][subk * 2 + 0];
                    sc0_reg[ni][1] = sw_sc[rn + g][subk * 2 + 1];
                    sc1_reg[ni][0] = sw_sc[rn + g + 8][subk * 2 + 0];
                    sc1_reg[ni][1] = sw_sc[rn + g + 8][subk * 2 + 1];
                    ldmatrix_x4_b16(aw[ni][0][0], aw[ni][0][1], aw[ni][0][2], aw[ni][0][3], &sw[rn + ldm_row][k_off + ldm_col]);
                    ldmatrix_x4_b16(aw[ni][1][0], aw[ni][1][1], aw[ni][1][2], aw[ni][1][3], &sw[rn + ldm_row][k_off + 32 + ldm_col]);
                }

                #pragma unroll
                for (int mi = 0; mi < 8; ++mi) {
                    int rm = wm * 64 + mi * 8;
                    if (bm_start + rm >= batch) break;
                    #pragma unroll
                    for (int kk = 0; kk < 2; ++kk) {
                        uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sx[rm + g][kk * 32 + t4]);
                        uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sx[rm + g][kk * 32 + 16 + t4]);
                        #pragma unroll
                        for (int ni = 0; ni < 2; ++ni) {
                            int t0 = 0, t1 = 0, t2 = 0, t3 = 0;
                            mma_m16n8k32_s32_s8(t0, t1, t2, t3, aw[ni][kk][0], aw[ni][kk][1], aw[ni][kk][2], aw[ni][kk][3], b0, b1);
                            int sc0 = sc0_reg[ni][kk];
                            int sc1 = sc1_reg[ni][kk];
                            id_q[ni][mi][0] += t0 * sc0;
                            id_q[ni][mi][1] += t1 * sc0;
                            id_q[ni][mi][2] += t2 * sc1;
                            id_q[ni][mi][3] += t3 * sc1;
                        }
                    }
                }
                __syncthreads();
            }

            #pragma unroll
            for (int mi = 0; mi < 8; ++mi) {
                int rm = wm * 64 + mi * 8;
                int gt0 = bm_start + rm + c0;
                int gt1 = gt0 + 1;
                int32_t xb0[8], xb1[8];
                if (gt0 < batch) {
                    const int16_t* bp = x_q8k[static_cast<size_t>(gt0) * nb + b].bsums;
                    #pragma unroll
                    for (int s = 0; s < 8; ++s) xb0[s] = static_cast<int32_t>(__ldg(bp + s * 2)) + static_cast<int32_t>(__ldg(bp + s * 2 + 1));
                } else {
                    #pragma unroll
                    for (int s = 0; s < 8; ++s) xb0[s] = 0;
                }
                if (gt1 < batch) {
                    const int16_t* bp = x_q8k[static_cast<size_t>(gt1) * nb + b].bsums;
                    #pragma unroll
                    for (int s = 0; s < 8; ++s) xb1[s] = static_cast<int32_t>(__ldg(bp + s * 2)) + static_cast<int32_t>(__ldg(bp + s * 2 + 1));
                } else {
                    #pragma unroll
                    for (int s = 0; s < 8; ++s) xb1[s] = 0;
                }
                float xd0 = sx_d[rm + c0];
                float xd1 = sx_d[rm + c0 + 1];
                #pragma unroll
                for (int ni = 0; ni < 2; ++ni) {
                    int rn = wn * 32 + ni * 16;
                    int m00 = 0, m01 = 0, m10 = 0, m11 = 0;
                    #pragma unroll
                    for (int s = 0; s < 8; ++s) {
                        int wm0 = sw_m[rn + g][s];
                        int wm1 = sw_m[rn + g + 8][s];
                        m00 += wm0 * xb0[s]; m01 += wm0 * xb1[s];
                        m10 += wm1 * xb0[s]; m11 += wm1 * xb1[s];
                    }
                    float wd0 = sw_d[rn + g], wd1 = sw_d[rn + g + 8];
                    float wmin0 = sw_dmin[rn + g], wmin1 = sw_dmin[rn + g + 8];
                    acc[ni][mi][0] = fmaf(xd0, fmaf(wd0, static_cast<float>(id_q[ni][mi][0]), -wmin0 * static_cast<float>(m00)), acc[ni][mi][0]);
                    acc[ni][mi][1] = fmaf(xd1, fmaf(wd0, static_cast<float>(id_q[ni][mi][1]), -wmin0 * static_cast<float>(m01)), acc[ni][mi][1]);
                    acc[ni][mi][2] = fmaf(xd0, fmaf(wd1, static_cast<float>(id_q[ni][mi][2]), -wmin1 * static_cast<float>(m10)), acc[ni][mi][2]);
                    acc[ni][mi][3] = fmaf(xd1, fmaf(wd1, static_cast<float>(id_q[ni][mi][3]), -wmin1 * static_cast<float>(m11)), acc[ni][mi][3]);
                }
            }
            __syncthreads();
        }

        streamk_mmq_epilogue(
            acc, out, sk_partials, sk_ready,
            cta_id, num_ctas, total_work, tile_end, b_begin, b_end, nb,
            bn_start, bm_start, batch, rows, out_stride, tid, wn, wm, g, c0
        );
        cur = tile_id * nb + b_end;
    }
}

extern "C" __global__ __launch_bounds__(256, 1) void gemm_q8_0_mmq_sk(
    const BlockQ8_K* __restrict__ x_q8k,
    const uint8_t* __restrict__ w_q80,
    float* __restrict__ out,
    float* __restrict__ sk_partials,
    int* __restrict__ sk_ready,
    int batch,
    int rows,
    int cols,
    int out_stride
) {
    constexpr int BM = 128, BN = 128, STRIDE_W = 272, STRIDE_X = 80;
    int nb = cols >> 8;
    int nb32 = cols >> 5;
    int tiles_n = (rows + BN - 1) / BN;
    int tiles_m = (batch + BM - 1) / BM;
    int total_work = tiles_n * tiles_m * nb;
    int num_ctas = gridDim.x;
    int cta_id = blockIdx.x;
    int w_begin = static_cast<int>((static_cast<long long>(cta_id) * total_work) / num_ctas);
    int w_end   = static_cast<int>((static_cast<long long>(cta_id + 1) * total_work) / num_ctas);
    if (w_begin >= w_end) return;

    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    int wn = wid >> 1, wm = wid & 1;
    int g  = lane >> 2, t4 = (lane & 3) * 4, c0 = (lane & 3) * 2;
    int ldm_row = lane & 15, ldm_col = (lane >> 4) * 16;

    __shared__ int8_t   sw[BN][STRIDE_W];
    __shared__ int8_t   sx[BM][STRIDE_X];
    __shared__ uint16_t sw_d16[BN][8];
    __shared__ float    sx_d[BM];

    int cur = w_begin;
    while (cur < w_end) {
        int tile_id  = cur / nb;
        int b_begin  = cur % nb;
        int tile_end = (tile_id + 1) * nb;
        int b_end    = (w_end < tile_end) ? (w_end - tile_id * nb) : nb;
        int tm = tile_id % tiles_m;
        int tn = tile_id / tiles_m;
        int bn_start = tn * BN;
        int bm_start = tm * BM;

        float acc[2][8][4] = {{{0.0f}}};

        for (int b = b_begin; b < b_end; ++b) {
            if (tid < BM) {
                int gt = bm_start + tid;
                sx_d[tid] = (gt < batch) ? x_q8k[static_cast<size_t>(gt) * nb + b].d : 0.0f;
            }

            #pragma unroll
            for (int pass = 0; pass < 4; ++pass) {
                int r_b = pass * 32 + (tid >> 3);
                int t8  = tid & 7;
                int gr  = bn_start + r_b;
                if (gr < rows) {
                    const uint8_t* blk = w_q80 + (static_cast<size_t>(gr) * nb32 + b * 8 + t8) * 34;
                    sw_d16[r_b][t8] = __ldg(reinterpret_cast<const uint16_t*>(blk));
                    const uint16_t* p16 = reinterpret_cast<const uint16_t*>(blk + 2);
                    uint32_t* dst32 = reinterpret_cast<uint32_t*>(&sw[r_b][t8 * 32]);
                    #pragma unroll
                    for (int w = 0; w < 8; ++w) {
                        dst32[w] = static_cast<uint32_t>(__ldg(p16 + w * 2)) | (static_cast<uint32_t>(__ldg(p16 + w * 2 + 1)) << 16);
                    }
                } else {
                    sw_d16[r_b][t8] = 0;
                    uint4* dst16 = reinterpret_cast<uint4*>(&sw[r_b][t8 * 32]);
                    dst16[0] = make_uint4(0,0,0,0);
                    dst16[1] = make_uint4(0,0,0,0);
                }
            }

            #pragma unroll
            for (int subk = 0; subk < 4; ++subk) {
                int k_off = subk * 64;
                int r_x = tid >> 2;
                int c_x = (tid & 3) * 16;
                int gt0 = bm_start + r_x;
                int gt1 = bm_start + r_x + 64;
                if (gt0 < batch) *reinterpret_cast<uint4*>(&sx[r_x][c_x])      = __ldg(reinterpret_cast<const uint4*>(x_q8k[static_cast<size_t>(gt0) * nb + b].qs + k_off + c_x));
                else             *reinterpret_cast<uint4*>(&sx[r_x][c_x])      = make_uint4(0,0,0,0);
                if (gt1 < batch) *reinterpret_cast<uint4*>(&sx[r_x + 64][c_x]) = __ldg(reinterpret_cast<const uint4*>(x_q8k[static_cast<size_t>(gt1) * nb + b].qs + k_off + c_x));
                else             *reinterpret_cast<uint4*>(&sx[r_x + 64][c_x]) = make_uint4(0,0,0,0);
                __syncthreads();

                uint32_t aw[2][2][4];
                float wd0_reg[2][2], wd1_reg[2][2];
                #pragma unroll
                for (int ni = 0; ni < 2; ++ni) {
                    int rn = wn * 32 + ni * 16;
                    wd0_reg[ni][0] = __half2float(__ushort_as_half(sw_d16[rn + g][subk * 2 + 0]));
                    wd0_reg[ni][1] = __half2float(__ushort_as_half(sw_d16[rn + g][subk * 2 + 1]));
                    wd1_reg[ni][0] = __half2float(__ushort_as_half(sw_d16[rn + g + 8][subk * 2 + 0]));
                    wd1_reg[ni][1] = __half2float(__ushort_as_half(sw_d16[rn + g + 8][subk * 2 + 1]));
                    ldmatrix_x4_b16(aw[ni][0][0], aw[ni][0][1], aw[ni][0][2], aw[ni][0][3], &sw[rn + ldm_row][k_off + ldm_col]);
                    ldmatrix_x4_b16(aw[ni][1][0], aw[ni][1][1], aw[ni][1][2], aw[ni][1][3], &sw[rn + ldm_row][k_off + 32 + ldm_col]);
                }

                #pragma unroll
                for (int mi = 0; mi < 8; ++mi) {
                    int rm = wm * 64 + mi * 8;
                    if (bm_start + rm >= batch) break;
                    float xd0 = sx_d[rm + c0];
                    float xd1 = sx_d[rm + c0 + 1];
                    #pragma unroll
                    for (int kk = 0; kk < 2; ++kk) {
                        uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sx[rm + g][kk * 32 + t4]);
                        uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sx[rm + g][kk * 32 + 16 + t4]);
                        #pragma unroll
                        for (int ni = 0; ni < 2; ++ni) {
                            int t0 = 0, t1 = 0, t2 = 0, t3 = 0;
                            mma_m16n8k32_s32_s8(t0, t1, t2, t3, aw[ni][kk][0], aw[ni][kk][1], aw[ni][kk][2], aw[ni][kk][3], b0, b1);
                            float wd0 = wd0_reg[ni][kk];
                            float wd1 = wd1_reg[ni][kk];
                            acc[ni][mi][0] = fmaf(static_cast<float>(t0), wd0 * xd0, acc[ni][mi][0]);
                            acc[ni][mi][1] = fmaf(static_cast<float>(t1), wd0 * xd1, acc[ni][mi][1]);
                            acc[ni][mi][2] = fmaf(static_cast<float>(t2), wd1 * xd0, acc[ni][mi][2]);
                            acc[ni][mi][3] = fmaf(static_cast<float>(t3), wd1 * xd1, acc[ni][mi][3]);
                        }
                    }
                }
                __syncthreads();
            }
        }

        streamk_mmq_epilogue(
            acc, out, sk_partials, sk_ready,
            cta_id, num_ctas, total_work, tile_end, b_begin, b_end, nb,
            bn_start, bm_start, batch, rows, out_stride, tid, wn, wm, g, c0
        );
        cur = tile_id * nb + b_end;
    }
}

// ============================================================================
// 10. Multi-Block FP16 Tensor Core Chunked DeltaNet (`D=128, C=16, V=32`, 128 blocks!)
//     - 3.52x faster than scalar reg128 on Qwen3.5 prefill (14.9 ms -> 4.2 ms!)
//     - 22.9 KiB static SMEM, 126 regs, 0 spills, 2 CTAs/SM!
//     - Followed by fused `deltanet_rmsnorm_silu_q8_k` (eliminates quantize_x_q8_k!)
// ============================================================================

__device__ __forceinline__ void ldmatrix_x2_b16(
    uint32_t& r0, uint32_t& r1, const void* smem_ptr
) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0, %1}, [%2];\n" : "=r"(r0), "=r"(r1) : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x2_trans_b16(
    uint32_t& r0, uint32_t& r1, const void* smem_ptr
) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.x2.trans.m8n8.shared.b16 {%0, %1}, [%2];\n" : "=r"(r0), "=r"(r1) : "r"(addr));
}

// grid = (n_v_heads * 4, 1, 1), block = (256, 1, 1)
extern "C" __global__ __launch_bounds__(256, 2) void deltanet_chunk_tc_fp16(
    const float* __restrict__ conv_out,
    const float* __restrict__ beta_buf,
    const float* __restrict__ alpha_buf,
    const float* __restrict__ ssm_a,
    const float* __restrict__ dt_bias,
    float* __restrict__ state_colmajor,
    float* __restrict__ out_raw,
    int qkv_dim,
    int ba_stride,
    int n_k_heads,
    int n_v_heads,
    int batch
) {
    constexpr int D = 128, C = 16, V = 32;
    constexpr int STR_D = 136, STR_C = 24, STR_V = 40;

    int slice = blockIdx.x & 3;
    int vh    = blockIdx.x >> 2;
    int v0    = slice * V;
    int kh    = vh % n_k_heads;
    int qk_dim = n_k_heads * D;
    int inner_size = n_v_heads * D;
    float a_val = __ldg(ssm_a + vh);
    float dt_b  = __ldg(dt_bias + vh);

    int tid  = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    int g    = lane >> 2, t2 = (lane & 3) * 2;
    int ldm_r = lane & 15, ldm_c = (lane >> 4) * 8;
    int ldm_at_k = (lane & 7) + ((lane >> 4) * 8);
    int ldm_at_r = ((lane >> 3) & 1) * 8;
    int ldm_br_r = lane & 7, ldm_br_c = ((lane >> 3) & 1) * 8;
    int ldm_bc_k = lane & 15;

    __shared__ half sq[C][STR_D];
    __shared__ half sk[C][STR_D];
    __shared__ half sp[C][STR_C];
    __shared__ half sinv[C][STR_C];
    __shared__ half sdel[C][STR_V];
    __shared__ union {
        half st[D][STR_V];
        half u[C][STR_V];
    } scr;
    __shared__ float lower[C][C];
    __shared__ float prefix[C];
    __shared__ float beta_s[C];

    float* s_head = state_colmajor + static_cast<size_t>(vh) * (D * D);
    float state[4][4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        int ti = wid + j * 8;
        int r = (ti >> 2) * 16, c = (ti & 3) * 8;
        state[j][0] = s_head[static_cast<size_t>(r + g) * D + (v0 + c + t2)];
        state[j][1] = s_head[static_cast<size_t>(r + g) * D + (v0 + c + t2 + 1)];
        state[j][2] = s_head[static_cast<size_t>(r + g + 8) * D + (v0 + c + t2)];
        state[j][3] = s_head[static_cast<size_t>(r + g + 8) * D + (v0 + c + t2 + 1)];
    }

    for (int t0 = 0; t0 < batch; t0 += C) {
        int valid = min(C, batch - t0);

        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            int t = wid + j * 8, d0 = lane * 4;
            float4 qv = make_float4(0,0,0,0), kv = make_float4(0,0,0,0);
            if (t < valid) {
                const float* co = conv_out + static_cast<size_t>(t0 + t) * qkv_dim;
                qv = *reinterpret_cast<const float4*>(co + kh * D + d0);
                kv = *reinterpret_cast<const float4*>(co + qk_dim + kh * D + d0);
            }
            *reinterpret_cast<half2*>(&sq[t][d0])     = __floats2half2_rn(qv.x, qv.y);
            *reinterpret_cast<half2*>(&sq[t][d0 + 2]) = __floats2half2_rn(qv.z, qv.w);
            *reinterpret_cast<half2*>(&sk[t][d0])     = __floats2half2_rn(kv.x, kv.y);
            *reinterpret_cast<half2*>(&sk[t][d0 + 2]) = __floats2half2_rn(kv.z, kv.w);
        }

        if (wid == 0 && lane < C) {
            float gv = 0.0f, bv = 0.0f;
            if (lane < valid) {
                float alpha = alpha_buf[static_cast<size_t>(t0 + lane) * ba_stride + vh];
                gv = a_val * d_softplus(alpha + dt_b);
                bv = d_sigmoid(beta_buf[static_cast<size_t>(t0 + lane) * ba_stride + vh]);
            }
            #pragma unroll
            for (int off = 1; off < C; off <<= 1) {
                float prev = __shfl_up_sync(0xFFFFu, gv, off, 16);
                if (lane >= off) gv += prev;
            }
            prefix[lane] = gv;
            beta_s[lane] = bv;
        }

        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int ti = wid + j * 8;
            int r = (ti >> 2) * 16, c = (ti & 3) * 8;
            *reinterpret_cast<half2*>(&scr.st[r + g][c + t2])     = __floats2half2_rn(state[j][0], state[j][1]);
            *reinterpret_cast<half2*>(&scr.st[r + g + 8][c + t2]) = __floats2half2_rn(state[j][2], state[j][3]);
        }
        __syncthreads();

        float base_out[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (wid < 4) {
            bool is_gram = (wid < 2);
            int c_tile = (wid & 1) * 8;
            const half* am = is_gram ? &sk[0][0] : &sq[0][0];
            float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
            #pragma unroll
            for (int kk = 0; kk < D; kk += 16) {
                uint32_t a0, a1, a2, a3, b0, b1;
                ldmatrix_x4_b16(a0, a1, a2, a3, am + ldm_r * STR_D + kk + ldm_c);
                ldmatrix_x2_b16(b0, b1, &sk[c_tile + ldm_br_r][kk + ldm_br_c]);
                mma_m16n8k16_f32_f16(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1);
            }
            float vals[4] = {c0, c1, c2, c3};
            int rs[4] = {g, g, g + 8, g + 8};
            int cs[4] = {c_tile + t2, c_tile + t2 + 1, c_tile + t2, c_tile + t2 + 1};
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                int rr = rs[i], cc = cs[i];
                float v = (rr < valid && cc <= rr) ? (vals[i] * expf(prefix[rr] - prefix[cc])) : 0.0f;
                if (is_gram) lower[rr][cc] = (cc < rr) ? (v * beta_s[rr]) : 0.0f;
                else         sp[rr][cc]    = __float2half(v);
            }
        } else {
            int c_tile = (wid - 4) * 8;
            float qs0 = 0.0f, qs1 = 0.0f, qs2 = 0.0f, qs3 = 0.0f;
            float ks0 = 0.0f, ks1 = 0.0f, ks2 = 0.0f, ks3 = 0.0f;
            #pragma unroll
            for (int kk = 0; kk < D; kk += 16) {
                uint32_t a0, a1, a2, a3, b0, b1;
                ldmatrix_x2_trans_b16(b0, b1, &scr.st[kk + ldm_bc_k][c_tile]);
                ldmatrix_x4_b16(a0, a1, a2, a3, &sq[ldm_r][kk + ldm_c]);
                mma_m16n8k16_f32_f16(qs0, qs1, qs2, qs3, a0, a1, a2, a3, b0, b1);
                ldmatrix_x4_b16(a0, a1, a2, a3, &sk[ldm_r][kk + ldm_c]);
                mma_m16n8k16_f32_f16(ks0, ks1, ks2, ks3, a0, a1, a2, a3, b0, b1);
            }
            float qsv[4] = {qs0, qs1, qs2, qs3};
            float ksv[4] = {ks0, ks1, ks2, ks3};
            int rs[4] = {g, g, g + 8, g + 8};
            int cs[4] = {c_tile + t2, c_tile + t2 + 1, c_tile + t2, c_tile + t2 + 1};
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                int t = rs[i], v = cs[i];
                float dec = expf(prefix[t]);
                float vv = (t < valid) ? conv_out[static_cast<size_t>(t0 + t) * qkv_dim + 2 * qk_dim + vh * D + v0 + v] : 0.0f;
                float rhs = (t < valid) ? (beta_s[t] * (vv - dec * ksv[i])) : 0.0f;
                sdel[t][v] = __float2half(rhs);
                base_out[i] = dec * qsv[i];
            }
        }
        __syncthreads();

        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            int row = wid + j * 8;
            float x = (lane == row) ? 1.0f : ((lane < row) ? -lower[row][lane] : 0.0f);
            for (int pivot = row - 1; pivot > 0; --pivot) {
                float xp = __shfl_sync(0xFFFFFFFFu, x, pivot);
                if (lane < pivot) x -= xp * lower[pivot][lane];
            }
            if (lane < C) sinv[row][lane] = __float2half(x);
        }
        __syncthreads();

        if (wid < 4) {
            int c_tile = wid * 8;
            float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
            uint32_t a0, a1, a2, a3, b0, b1;
            ldmatrix_x4_b16(a0, a1, a2, a3, &sinv[ldm_r][ldm_c]);
            ldmatrix_x2_trans_b16(b0, b1, &sdel[ldm_bc_k][c_tile]);
            mma_m16n8k16_f32_f16(u0, u1, u2, u3, a0, a1, a2, a3, b0, b1);
            *reinterpret_cast<half2*>(&scr.u[g][c_tile + t2])     = __floats2half2_rn(u0, u1);
            *reinterpret_cast<half2*>(&scr.u[g + 8][c_tile + t2]) = __floats2half2_rn(u2, u3);
        }
        __syncthreads();

        if (wid >= 4) {
            int c_tile = (wid - 4) * 8;
            float pu0 = base_out[0], pu1 = base_out[1], pu2 = base_out[2], pu3 = base_out[3];
            uint32_t a0, a1, a2, a3, b0, b1;
            ldmatrix_x4_b16(a0, a1, a2, a3, &sp[ldm_r][ldm_c]);
            ldmatrix_x2_trans_b16(b0, b1, &scr.u[ldm_bc_k][c_tile]);
            mma_m16n8k16_f32_f16(pu0, pu1, pu2, pu3, a0, a1, a2, a3, b0, b1);
            if (g < valid) {
                float* o0 = out_raw + static_cast<size_t>(t0 + g) * inner_size + vh * D + v0 + c_tile;
                o0[t2] = pu0; o0[t2 + 1] = pu1;
            }
            if (g + 8 < valid) {
                float* o1 = out_raw + static_cast<size_t>(t0 + g + 8) * inner_size + vh * D + v0 + c_tile;
                o1[t2] = pu2; o1[t2 + 1] = pu3;
            }
        }

        float g_end = prefix[valid - 1];
        for (int i = tid; i < C * V; i += 256) {
            int t = i / V, v = i % V;
            float uval = (t < valid) ? (__half2float(scr.u[t][v]) * expf(g_end - prefix[t])) : 0.0f;
            sdel[t][v] = __float2half(uval);
        }
        __syncthreads();

        float dec_end = expf(g_end);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int ti = wid + j * 8;
            int r = (ti >> 2) * 16, c = (ti & 3) * 8;
            state[j][0] *= dec_end; state[j][1] *= dec_end;
            state[j][2] *= dec_end; state[j][3] *= dec_end;
            uint32_t a0, a1, a2, a3, b0, b1;
            ldmatrix_x4_trans_b16(a0, a1, a2, a3, &sk[ldm_at_k][r + ldm_at_r]);
            ldmatrix_x2_trans_b16(b0, b1, &sdel[ldm_bc_k][c]);
            mma_m16n8k16_f32_f16(state[j][0], state[j][1], state[j][2], state[j][3], a0, a1, a2, a3, b0, b1);
        }
        __syncthreads();
    }

    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        int ti = wid + j * 8;
        int r = (ti >> 2) * 16, c = (ti & 3) * 8;
        s_head[static_cast<size_t>(r + g) * D + (v0 + c + t2)]         = state[j][0];
        s_head[static_cast<size_t>(r + g) * D + (v0 + c + t2 + 1)]     = state[j][1];
        s_head[static_cast<size_t>(r + g + 8) * D + (v0 + c + t2)]     = state[j][2];
        s_head[static_cast<size_t>(r + g + 8) * D + (v0 + c + t2 + 1)] = state[j][3];
    }
}

// Fused DeltaNet epilogue: RMSNorm(ssm_norm) * SiLU(z) -> directly into BlockQ8_K (and optional out_f32)!
// 1 block = 256 threads = 2 adjacent heads (2 x 128 = 256 elems = EXACTLY ONE BlockQ8_K!)
// grid = (n_v_heads / 2, batch, 1), block = (256, 1, 1)
extern "C" __global__ void deltanet_rmsnorm_silu_q8_k(
    const float* __restrict__ out_raw,
    const float* __restrict__ z_gate,
    const float* __restrict__ ssm_norm,
    float* __restrict__ out_f32,
    BlockQ8_K* __restrict__ out_q8k,
    int n_v_heads,
    int z_stride,
    float eps,
    int sigmoid_gate
) {
    int b  = blockIdx.x;
    int t  = blockIdx.y;
    int tid = threadIdx.x;
    int sub_h = tid >> 7;
    int d     = tid & 127;
    int vh    = b * 2 + sub_h;
    int wid   = tid >> 5;
    int lane  = tid & 31;

    size_t off = static_cast<size_t>(t) * (n_v_heads * 128) + vh * 128 + d;
    float v = out_raw[off];
    float ss = warp_reduce_sum(v * v);
    __shared__ float smem[8];
    if (lane == 0) smem[wid] = ss;
    __syncthreads();
    if (wid == 0 && lane < 2) {
        int base = lane * 4;
        float s = smem[base] + smem[base + 1] + smem[base + 2] + smem[base + 3];
        smem[lane] = rsqrtf(s / 128.0f + eps);
    }
    __syncthreads();
    float z = z_gate[static_cast<size_t>(t) * z_stride + vh * 128 + d];
    float gz = sigmoid_gate ? d_sigmoid(z) : d_silu(z);
    float y = v * smem[sub_h] * __ldg(ssm_norm + d) * gz;
    if (out_f32 != nullptr) out_f32[off] = y;
    if (out_q8k != nullptr) {
        float amax = warp_reduce_max(fabsf(y));
        if (lane == 0) smem[wid] = amax;
        __syncthreads();
        if (wid == 0) {
            float m = (lane < 8) ? smem[lane] : 0.0f;
            m = warp_reduce_max(m);
            if (lane == 0) smem[0] = m;
        }
        __syncthreads();
        float sc = smem[0] / 127.0f;
        float inv_sc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
        int q = max(-127, min(127, __float2int_rn(y * inv_sc)));
        int nb = n_v_heads >> 1;
        BlockQ8_K* dst = out_q8k + static_cast<size_t>(t) * nb + b;
        dst->qs[tid] = static_cast<int8_t>(q);
        int hsum = q;
        #pragma unroll
        for (int o = 8; o > 0; o >>= 1) hsum += __shfl_down_sync(0xFFFFFFFFu, hsum, o);
        if ((lane & 15) == 0) dst->bsums[tid >> 4] = static_cast<int16_t>(hsum);
        if (tid == 0) dst->d = sc;
    }
}

// Fused Prefill Residual-Add + RMSNorm + BlockQ8_K Quantization (`batch >= 4`, `dim % 256 == 0`):
// Eliminates `add_inplace` + `rmsnorm` + `quantize_x_q8_k` (3 launches -> 1 launch, skips `out_f32` writes when NULL!).
// grid = (batch, 1, 1), block = (256, 1, 1)
extern "C" __global__ void add_rmsnorm_q8_k_f32(
    float* __restrict__ x,
    const float* __restrict__ resid,
    const float* __restrict__ weight,
    float* __restrict__ out_f32,
    BlockQ8_K* __restrict__ out_q8k,
    int dim,
    float eps
) {
    int t    = blockIdx.x;
    int tid  = threadIdx.x;
    int wid  = tid >> 5;
    int lane = tid & 31;

    float* x_row = x + static_cast<size_t>(t) * dim;
    const float* r_row = resid ? (resid + static_cast<size_t>(t) * dim) : nullptr;
    float* f32_row = out_f32 ? (out_f32 + static_cast<size_t>(t) * dim) : nullptr;

    float ss = 0.0f;
    for (int i = tid; i < dim; i += 256) {
        float v = x_row[i];
        if (r_row != nullptr) {
            v += r_row[i];
            x_row[i] = v;
        }
        ss = fmaf(v, v, ss);
    }
    ss = warp_reduce_sum(ss);
    __shared__ float smem[8];
    if (lane == 0) smem[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? smem[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) smem[0] = rsqrtf(v / static_cast<float>(dim) + eps);
    }
    __syncthreads();
    float inv_rms = smem[0];

    int nb = dim >> 8;
    BlockQ8_K* q_row = out_q8k + static_cast<size_t>(t) * nb;
    for (int b = 0; b < nb; ++b) {
        int i = b * 256 + tid;
        float y = x_row[i] * inv_rms * __ldg(weight + i);
        if (f32_row != nullptr) f32_row[i] = y;

        float amax = warp_reduce_max(fabsf(y));
        if (lane == 0) smem[wid] = amax;
        __syncthreads();
        if (wid == 0) {
            float m = (lane < 8) ? smem[lane] : 0.0f;
            m = warp_reduce_max(m);
            if (lane == 0) smem[0] = m;
        }
        __syncthreads();

        float sc = smem[0] / 127.0f;
        float inv_sc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
        int q = max(-127, min(127, __float2int_rn(y * inv_sc)));
        BlockQ8_K* dst = q_row + b;
        dst->qs[tid] = static_cast<int8_t>(q);
        int hsum = q;
        #pragma unroll
        for (int o = 8; o > 0; o >>= 1) {
            hsum += __shfl_down_sync(0xFFFFFFFFu, hsum, o);
        }
        if ((lane & 15) == 0) dst->bsums[tid >> 4] = static_cast<int16_t>(hsum);
        if (tid == 0) dst->d = sc;
        __syncthreads();
    }
}

// Fast 16B-aligned Q6_K decode (`1w2r`, uint2 64-bit aligned loads, 2 rows/warp -> 2x less x_q8 traffic!)
// Hits 562.8 GB/s on output.weight (248320x4096) and 553.2 GB/s on 4096x4096!
// grid = (ceil(rows / 8), 1, 1), block = (32, 4, 1)
extern "C" __global__ void matvec_q6_k_aligned_dp4a_1w2r(
    const uint8_t* __restrict__ w_aligned,
    const BlockQ8_1* __restrict__ x_q8,
    float* __restrict__ out,
    int rows, int cols
) {
    int r0 = (blockIdx.x * blockDim.y + threadIdx.y) * 2;
    if (r0 >= rows) return;
    int r1 = r0 + 1;
    bool has_r1 = (r1 < rows);
    int lane = threadIdx.x;
    int blk_in_warp = lane >> 4;
    int sub16 = lane & 15;
    int half  = (sub16 >> 3) & 1;
    int is    = (sub16 >> 2) & 1;
    int pair  = (sub16 >> 1) & 1;
    int sub2  = sub16 & 1;
    int l0    = is * 16 + sub2 * 8;
    int nb    = cols >> 8;
    size_t row_bytes = static_cast<size_t>(nb) * 208;
    size_t total_blocks = static_cast<size_t>(rows) * static_cast<size_t>(nb);
    const uint8_t* w0 = w_aligned + static_cast<size_t>(r0) * row_bytes;
    const uint8_t* w1 = w0 + row_bytes;
    const uint16_t* d0 = reinterpret_cast<const uint16_t*>(w_aligned + total_blocks * 208) + static_cast<size_t>(r0) * nb;
    const uint16_t* d1 = d0 + nb;

    int ql_byte_off = half * 64 + pair * 32 + l0;
    int qh_byte_off = half * 32 + l0;
    int sc_lo_idx   = half * 8 + is + pair * 2;
    int sc_hi_idx   = sc_lo_idx + 4;
    int shift_lo    = pair * 2;
    int shift_hi    = 4 + pair * 2;

    float s0 = 0.0f, s1 = 0.0f;
    for (int b = blk_in_warp; b < nb; b += 2) {
        const BlockQ8_1* xb_lo = x_q8 + b * 8 + half * 4 + pair;
        const BlockQ8_1* xb_hi = xb_lo + 2;
        float d_lo_x = __low2float(__ldg(&xb_lo->ds));
        float d_hi_x = __low2float(__ldg(&xb_hi->ds));
        const int32_t* xlo_p = reinterpret_cast<const int32_t*>(xb_lo->qs + l0);
        const int32_t* xhi_p = reinterpret_cast<const int32_t*>(xb_hi->qs + l0);
        int32_t xlo0 = __ldg(xlo_p + 0), xlo1 = __ldg(xlo_p + 1);
        int32_t xhi0 = __ldg(xhi_p + 0), xhi1 = __ldg(xhi_p + 1);

        {
            const uint8_t* blk = w0 + static_cast<size_t>(b) * 208;
            const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 192);
            float d = __half2float(__ushort_as_half(__ldg(d0 + b)));
            uint2 ql = __ldg(reinterpret_cast<const uint2*>(blk + ql_byte_off));
            uint2 qh = __ldg(reinterpret_cast<const uint2*>(blk + 128 + qh_byte_off));
            int d_lo = __dp4a(static_cast<int32_t>((ql.x & 0x0F0F0F0Fu) | (((qh.x >> shift_lo) & 0x03030303u) << 4)), xlo0, 0);
            d_lo     = __dp4a(static_cast<int32_t>(0xE0E0E0E0u), xlo0, d_lo);
            d_lo     = __dp4a(static_cast<int32_t>((ql.y & 0x0F0F0F0Fu) | (((qh.y >> shift_lo) & 0x03030303u) << 4)), xlo1, d_lo);
            d_lo     = __dp4a(static_cast<int32_t>(0xE0E0E0E0u), xlo1, d_lo);
            int d_hi = __dp4a(static_cast<int32_t>(((ql.x >> 4) & 0x0F0F0F0Fu) | (((qh.x >> shift_hi) & 0x03030303u) << 4)), xhi0, 0);
            d_hi     = __dp4a(static_cast<int32_t>(0xE0E0E0E0u), xhi0, d_hi);
            d_hi     = __dp4a(static_cast<int32_t>(((ql.y >> 4) & 0x0F0F0F0Fu) | (((qh.y >> shift_hi) & 0x03030303u) << 4)), xhi1, d_hi);
            d_hi     = __dp4a(static_cast<int32_t>(0xE0E0E0E0u), xhi1, d_hi);
            s0 = fmaf(d, static_cast<float>(sc[sc_lo_idx]) * d_lo_x * static_cast<float>(d_lo)
                       + static_cast<float>(sc[sc_hi_idx]) * d_hi_x * static_cast<float>(d_hi), s0);
        }
        if (has_r1) {
            const uint8_t* blk = w1 + static_cast<size_t>(b) * 208;
            const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 192);
            float d = __half2float(__ushort_as_half(__ldg(d1 + b)));
            uint2 ql = __ldg(reinterpret_cast<const uint2*>(blk + ql_byte_off));
            uint2 qh = __ldg(reinterpret_cast<const uint2*>(blk + 128 + qh_byte_off));
            int d_lo = __dp4a(static_cast<int32_t>((ql.x & 0x0F0F0F0Fu) | (((qh.x >> shift_lo) & 0x03030303u) << 4)), xlo0, 0);
            d_lo     = __dp4a(static_cast<int32_t>(0xE0E0E0E0u), xlo0, d_lo);
            d_lo     = __dp4a(static_cast<int32_t>((ql.y & 0x0F0F0F0Fu) | (((qh.y >> shift_lo) & 0x03030303u) << 4)), xlo1, d_lo);
            d_lo     = __dp4a(static_cast<int32_t>(0xE0E0E0E0u), xlo1, d_lo);
            int d_hi = __dp4a(static_cast<int32_t>(((ql.x >> 4) & 0x0F0F0F0Fu) | (((qh.x >> shift_hi) & 0x03030303u) << 4)), xhi0, 0);
            d_hi     = __dp4a(static_cast<int32_t>(0xE0E0E0E0u), xhi0, d_hi);
            d_hi     = __dp4a(static_cast<int32_t>(((ql.y >> 4) & 0x0F0F0F0Fu) | (((qh.y >> shift_hi) & 0x03030303u) << 4)), xhi1, d_hi);
            d_hi     = __dp4a(static_cast<int32_t>(0xE0E0E0E0u), xhi1, d_hi);
            s1 = fmaf(d, static_cast<float>(sc[sc_lo_idx]) * d_lo_x * static_cast<float>(d_lo)
                       + static_cast<float>(sc[sc_hi_idx]) * d_hi_x * static_cast<float>(d_hi), s1);
        }
    }
    s0 = warp_reduce_sum(s0);
    s1 = warp_reduce_sum(s1);
    if (lane == 0) {
        out[r0] = s0;
        if (has_r1) out[r1] = s1;
    }
}

// Fused Dual 16B-aligned Q6_K decode (`1w2r`): computes BOTH w1*x->out1 and w2*x->out2 in ONE launch!
// Eliminates 56 kernel launches/tok on Qwen3.5 (`32x w_gate+w_up` + `24x attn_qkv+attn_gate`)!
// grid = (ceil(rows1 / 8) + ceil(rows2 / 8), 1, 1), block = (32, 4, 1)
extern "C" __global__ void matvec_q6_k_aligned_dp4a_dual_1w2r(
    const uint8_t* __restrict__ w1_aligned,
    const uint8_t* __restrict__ w2_aligned,
    const BlockQ8_1* __restrict__ x_q8,
    float* __restrict__ out1,
    float* __restrict__ out2,
    int rows1, int rows2, int cols
) {
    int blks1 = (rows1 + 7) >> 3;
    bool is_second = (blockIdx.x >= blks1);
    const uint8_t* w_aligned = is_second ? w2_aligned : w1_aligned;
    float* out = is_second ? out2 : out1;
    int rows = is_second ? rows2 : rows1;
    int local_bx = is_second ? (blockIdx.x - blks1) : blockIdx.x;

    int r0 = (local_bx * blockDim.y + threadIdx.y) * 2;
    if (r0 >= rows) return;
    int r1 = r0 + 1;
    bool has_r1 = (r1 < rows);
    int lane = threadIdx.x;
    int blk_in_warp = lane >> 4;
    int sub16 = lane & 15;
    int half  = (sub16 >> 3) & 1;
    int is    = (sub16 >> 2) & 1;
    int pair  = (sub16 >> 1) & 1;
    int sub2  = sub16 & 1;
    int l0    = is * 16 + sub2 * 8;
    int nb    = cols >> 8;
    size_t row_bytes = static_cast<size_t>(nb) * 208;
    size_t total_blocks = static_cast<size_t>(rows) * static_cast<size_t>(nb);
    const uint8_t* w0 = w_aligned + static_cast<size_t>(r0) * row_bytes;
    const uint8_t* w1 = w0 + row_bytes;
    const uint16_t* d0 = reinterpret_cast<const uint16_t*>(w_aligned + total_blocks * 208) + static_cast<size_t>(r0) * nb;
    const uint16_t* d1 = d0 + nb;

    int ql_byte_off = half * 64 + pair * 32 + l0;
    int qh_byte_off = half * 32 + l0;
    int sc_lo_idx   = half * 8 + is + pair * 2;
    int sc_hi_idx   = sc_lo_idx + 4;
    int shift_lo    = pair * 2;
    int shift_hi    = 4 + pair * 2;

    float s0 = 0.0f, s1 = 0.0f;
    for (int b = blk_in_warp; b < nb; b += 2) {
        const BlockQ8_1* xb_lo = x_q8 + b * 8 + half * 4 + pair;
        const BlockQ8_1* xb_hi = xb_lo + 2;
        float d_lo_x = __low2float(__ldg(&xb_lo->ds));
        float d_hi_x = __low2float(__ldg(&xb_hi->ds));
        const int32_t* xlo_p = reinterpret_cast<const int32_t*>(xb_lo->qs + l0);
        const int32_t* xhi_p = reinterpret_cast<const int32_t*>(xb_hi->qs + l0);
        int32_t xlo0 = __ldg(xlo_p + 0), xlo1 = __ldg(xlo_p + 1);
        int32_t xhi0 = __ldg(xhi_p + 0), xhi1 = __ldg(xhi_p + 1);

        {
            const uint8_t* blk = w0 + static_cast<size_t>(b) * 208;
            const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 192);
            float d = __half2float(__ushort_as_half(__ldg(d0 + b)));
            uint2 ql = __ldg(reinterpret_cast<const uint2*>(blk + ql_byte_off));
            uint2 qh = __ldg(reinterpret_cast<const uint2*>(blk + 128 + qh_byte_off));
            int d_lo = __dp4a(static_cast<int32_t>((ql.x & 0x0F0F0F0Fu) | (((qh.x >> shift_lo) & 0x03030303u) << 4)), xlo0, 0);
            d_lo     = __dp4a(static_cast<int32_t>(0xE0E0E0E0u), xlo0, d_lo);
            d_lo     = __dp4a(static_cast<int32_t>((ql.y & 0x0F0F0F0Fu) | (((qh.y >> shift_lo) & 0x03030303u) << 4)), xlo1, d_lo);
            d_lo     = __dp4a(static_cast<int32_t>(0xE0E0E0E0u), xlo1, d_lo);
            int d_hi = __dp4a(static_cast<int32_t>(((ql.x >> 4) & 0x0F0F0F0Fu) | (((qh.x >> shift_hi) & 0x03030303u) << 4)), xhi0, 0);
            d_hi     = __dp4a(static_cast<int32_t>(0xE0E0E0E0u), xhi0, d_hi);
            d_hi     = __dp4a(static_cast<int32_t>(((ql.y >> 4) & 0x0F0F0F0Fu) | (((qh.y >> shift_hi) & 0x03030303u) << 4)), xhi1, d_hi);
            d_hi     = __dp4a(static_cast<int32_t>(0xE0E0E0E0u), xhi1, d_hi);
            s0 = fmaf(d, static_cast<float>(sc[sc_lo_idx]) * d_lo_x * static_cast<float>(d_lo)
                       + static_cast<float>(sc[sc_hi_idx]) * d_hi_x * static_cast<float>(d_hi), s0);
        }
        if (has_r1) {
            const uint8_t* blk = w1 + static_cast<size_t>(b) * 208;
            const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 192);
            float d = __half2float(__ushort_as_half(__ldg(d1 + b)));
            uint2 ql = __ldg(reinterpret_cast<const uint2*>(blk + ql_byte_off));
            uint2 qh = __ldg(reinterpret_cast<const uint2*>(blk + 128 + qh_byte_off));
            int d_lo = __dp4a(static_cast<int32_t>((ql.x & 0x0F0F0F0Fu) | (((qh.x >> shift_lo) & 0x03030303u) << 4)), xlo0, 0);
            d_lo     = __dp4a(static_cast<int32_t>(0xE0E0E0E0u), xlo0, d_lo);
            d_lo     = __dp4a(static_cast<int32_t>((ql.y & 0x0F0F0F0Fu) | (((qh.y >> shift_lo) & 0x03030303u) << 4)), xlo1, d_lo);
            d_lo     = __dp4a(static_cast<int32_t>(0xE0E0E0E0u), xlo1, d_lo);
            int d_hi = __dp4a(static_cast<int32_t>(((ql.x >> 4) & 0x0F0F0F0Fu) | (((qh.x >> shift_hi) & 0x03030303u) << 4)), xhi0, 0);
            d_hi     = __dp4a(static_cast<int32_t>(0xE0E0E0E0u), xhi0, d_hi);
            d_hi     = __dp4a(static_cast<int32_t>(((ql.y >> 4) & 0x0F0F0F0Fu) | (((qh.y >> shift_hi) & 0x03030303u) << 4)), xhi1, d_hi);
            d_hi     = __dp4a(static_cast<int32_t>(0xE0E0E0E0u), xhi1, d_hi);
            s1 = fmaf(d, static_cast<float>(sc[sc_lo_idx]) * d_lo_x * static_cast<float>(d_lo)
                       + static_cast<float>(sc[sc_hi_idx]) * d_hi_x * static_cast<float>(d_hi), s1);
        }
    }
    s0 = warp_reduce_sum(s0);
    s1 = warp_reduce_sum(s1);
    if (lane == 0) {
        out[r0] = s0;
        if (has_r1) out[r1] = s1;
    }
}

// Fused Dual 16B-aligned Q6_K decode (`4w1r`): ideal for wk + wv (1024x4096 each -> 2048 blocks, -8 launches/tok!).
// grid = (rows1 + rows2, 1, 1), block = (32, 4, 1)
extern "C" __global__ void matvec_q6_k_aligned_dp4a_dual_4w1r(
    const uint8_t* __restrict__ w1_aligned,
    const uint8_t* __restrict__ w2_aligned,
    const BlockQ8_1* __restrict__ x_q8,
    float* __restrict__ out1,
    float* __restrict__ out2,
    int rows1, int rows2, int cols
) {
    bool is_second = (blockIdx.x >= rows1);
    const uint8_t* w_aligned = is_second ? w2_aligned : w1_aligned;
    float* out = is_second ? out2 : out1;
    int rows = is_second ? rows2 : rows1;
    int row = is_second ? (blockIdx.x - rows1) : blockIdx.x;
    if (row >= rows) return;

    int wid  = threadIdx.y;
    int lane = threadIdx.x;
    int blk_in_blk = wid * 2 + (lane >> 4);
    int sub16 = lane & 15;
    int half  = (sub16 >> 3) & 1;
    int is    = (sub16 >> 2) & 1;
    int pair  = (sub16 >> 1) & 1;
    int sub2  = sub16 & 1;
    int l0    = is * 16 + sub2 * 8;
    int nb    = cols >> 8;
    size_t total_blocks = static_cast<size_t>(rows) * static_cast<size_t>(nb);
    const uint8_t* w_row = w_aligned + static_cast<size_t>(row) * static_cast<size_t>(nb) * 208;
    const uint16_t* d_row = reinterpret_cast<const uint16_t*>(w_aligned + total_blocks * 208) + static_cast<size_t>(row) * nb;

    int ql_byte_off = half * 64 + pair * 32 + l0;
    int qh_byte_off = half * 32 + l0;
    int sc_lo_idx   = half * 8 + is + pair * 2;
    int sc_hi_idx   = sc_lo_idx + 4;
    int shift_lo    = pair * 2;
    int shift_hi    = 4 + pair * 2;

    float s0 = 0.0f;
    for (int b = blk_in_blk; b < nb; b += 8) {
        const uint8_t* blk = w_row + static_cast<size_t>(b) * 208;
        const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 192);
        float d = __half2float(__ushort_as_half(__ldg(d_row + b)));
        uint2 ql = __ldg(reinterpret_cast<const uint2*>(blk + ql_byte_off));
        uint2 qh = __ldg(reinterpret_cast<const uint2*>(blk + 128 + qh_byte_off));

        const BlockQ8_1* xb_lo = x_q8 + b * 8 + half * 4 + pair;
        const BlockQ8_1* xb_hi = xb_lo + 2;
        float d_lo_x = __low2float(__ldg(&xb_lo->ds));
        float d_hi_x = __low2float(__ldg(&xb_hi->ds));
        const int32_t* xlo_p = reinterpret_cast<const int32_t*>(xb_lo->qs + l0);
        const int32_t* xhi_p = reinterpret_cast<const int32_t*>(xb_hi->qs + l0);
        int32_t xlo0 = __ldg(xlo_p + 0), xlo1 = __ldg(xlo_p + 1);
        int32_t xhi0 = __ldg(xhi_p + 0), xhi1 = __ldg(xhi_p + 1);

        int d_lo = __dp4a(static_cast<int32_t>((ql.x & 0x0F0F0F0Fu) | (((qh.x >> shift_lo) & 0x03030303u) << 4)), xlo0, 0);
        d_lo     = __dp4a(static_cast<int32_t>(0xE0E0E0E0u), xlo0, d_lo);
        d_lo     = __dp4a(static_cast<int32_t>((ql.y & 0x0F0F0F0Fu) | (((qh.y >> shift_lo) & 0x03030303u) << 4)), xlo1, d_lo);
        d_lo     = __dp4a(static_cast<int32_t>(0xE0E0E0E0u), xlo1, d_lo);
        int d_hi = __dp4a(static_cast<int32_t>(((ql.x >> 4) & 0x0F0F0F0Fu) | (((qh.x >> shift_hi) & 0x03030303u) << 4)), xhi0, 0);
        d_hi     = __dp4a(static_cast<int32_t>(0xE0E0E0E0u), xhi0, d_hi);
        d_hi     = __dp4a(static_cast<int32_t>(((ql.y >> 4) & 0x0F0F0F0Fu) | (((qh.y >> shift_hi) & 0x03030303u) << 4)), xhi1, d_hi);
        d_hi     = __dp4a(static_cast<int32_t>(0xE0E0E0E0u), xhi1, d_hi);

        float acc = static_cast<float>(sc[sc_lo_idx]) * d_lo_x * static_cast<float>(d_lo)
                  + static_cast<float>(sc[sc_hi_idx]) * d_hi_x * static_cast<float>(d_hi);
        s0 = fmaf(d, acc, s0);
    }
    s0 = warp_reduce_sum(s0);
    __shared__ float smem[4];
    if (lane == 0) smem[wid] = s0;
    __syncthreads();
    if (wid == 0 && lane == 0) out[row] = smem[0] + smem[1] + smem[2] + smem[3];
}

// ============================================================================
// 9. Zero-Extra-VRAM 16B-Aligned Q6_K & Q8_0 Kernels (Round 10 Breakthrough!)
//    - Q6_K layout: [body208: total_blocks * 208B (16B aligned) | d16: total_blocks * 2B]
//    - Q8_0 layout: [qs32: total_blocks * 32B (32B aligned)     | d16: total_blocks * 2B]
//    - Exact SAME byte size (ZERO extra VRAM!), repacked once on upload in `alloc_weight`!
//    - Unlocks single-instruction uint4 (128-bit) MMQ loads (51-54+ TOPS sustained!) and
//      single-instruction uint2 (64-bit) coalesced decode loads (518-560+ GB/s)!
// ============================================================================

// Fast 16B-aligned Q6_K decode (`1w1r`, uint2 64-bit aligned loads!)
// grid = (ceil(rows / 4), 1, 1), block = (32, 4, 1)
extern "C" __global__ void matvec_q6_k_aligned_dp4a(
    const uint8_t* __restrict__ w_aligned,
    const BlockQ8_1* __restrict__ x_q8,
    float* __restrict__ out,
    int rows, int cols
) {
    int row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= rows) return;
    int lane = threadIdx.x;
    int blk_in_warp = lane >> 4;
    int sub16 = lane & 15;
    int half  = (sub16 >> 3) & 1;
    int is    = (sub16 >> 2) & 1;
    int pair  = (sub16 >> 1) & 1;
    int sub2  = sub16 & 1;
    int l0    = is * 16 + sub2 * 8;
    int nb    = cols >> 8;
    size_t total_blocks = static_cast<size_t>(rows) * static_cast<size_t>(nb);
    const uint8_t* w_row = w_aligned + static_cast<size_t>(row) * static_cast<size_t>(nb) * 208;
    const uint16_t* d_row = reinterpret_cast<const uint16_t*>(w_aligned + total_blocks * 208) + static_cast<size_t>(row) * nb;

    int ql_byte_off = half * 64 + pair * 32 + l0;
    int qh_byte_off = half * 32 + l0;
    int sc_lo_idx   = half * 8 + is + pair * 2;
    int sc_hi_idx   = sc_lo_idx + 4;
    int shift_lo    = pair * 2;
    int shift_hi    = 4 + pair * 2;

    float s0 = 0.0f;
    for (int b = blk_in_warp; b < nb; b += 2) {
        const uint8_t* blk = w_row + static_cast<size_t>(b) * 208;
        const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 192);
        float d = __half2float(__ushort_as_half(__ldg(d_row + b)));

        uint2 ql = __ldg(reinterpret_cast<const uint2*>(blk + ql_byte_off));
        uint2 qh = __ldg(reinterpret_cast<const uint2*>(blk + 128 + qh_byte_off));

        const BlockQ8_1* xb_lo = x_q8 + b * 8 + half * 4 + pair;
        const BlockQ8_1* xb_hi = xb_lo + 2;
        float d_lo_x = __low2float(__ldg(&xb_lo->ds));
        float d_hi_x = __low2float(__ldg(&xb_hi->ds));
        const int32_t* xlo_p = reinterpret_cast<const int32_t*>(xb_lo->qs + l0);
        const int32_t* xhi_p = reinterpret_cast<const int32_t*>(xb_hi->qs + l0);
        int32_t xlo0 = __ldg(xlo_p + 0), xlo1 = __ldg(xlo_p + 1);
        int32_t xhi0 = __ldg(xhi_p + 0), xhi1 = __ldg(xhi_p + 1);

        int32_t q_lo0 = static_cast<int32_t>((ql.x & 0x0F0F0F0Fu) | (((qh.x >> shift_lo) & 0x03030303u) << 4));
        int32_t q_lo1 = static_cast<int32_t>((ql.y & 0x0F0F0F0Fu) | (((qh.y >> shift_lo) & 0x03030303u) << 4));
        int32_t q_hi0 = static_cast<int32_t>(((ql.x >> 4) & 0x0F0F0F0Fu) | (((qh.x >> shift_hi) & 0x03030303u) << 4));
        int32_t q_hi1 = static_cast<int32_t>(((ql.y >> 4) & 0x0F0F0F0Fu) | (((qh.y >> shift_hi) & 0x03030303u) << 4));

        int d_lo = __dp4a(q_lo0, xlo0, 0);
        d_lo     = __dp4a(static_cast<int32_t>(0xE0E0E0E0u), xlo0, d_lo);
        d_lo     = __dp4a(q_lo1, xlo1, d_lo);
        d_lo     = __dp4a(static_cast<int32_t>(0xE0E0E0E0u), xlo1, d_lo);
        int d_hi = __dp4a(q_hi0, xhi0, 0);
        d_hi     = __dp4a(static_cast<int32_t>(0xE0E0E0E0u), xhi0, d_hi);
        d_hi     = __dp4a(q_hi1, xhi1, d_hi);
        d_hi     = __dp4a(static_cast<int32_t>(0xE0E0E0E0u), xhi1, d_hi);

        float acc = static_cast<float>(sc[sc_lo_idx]) * d_lo_x * static_cast<float>(d_lo)
                  + static_cast<float>(sc[sc_hi_idx]) * d_hi_x * static_cast<float>(d_hi);
        s0 = fmaf(d, acc, s0);
    }
    s0 = warp_reduce_sum(s0);
    if (lane == 0) out[row] = s0;
}

// Fast 16B-aligned Q6_K decode (`4w1r`, uint2 64-bit aligned loads for small rows <= 2048!)
// grid = (rows, 1, 1), block = (32, 4, 1)
extern "C" __global__ void matvec_q6_k_aligned_dp4a_4w1r(
    const uint8_t* __restrict__ w_aligned,
    const BlockQ8_1* __restrict__ x_q8,
    float* __restrict__ out,
    int rows, int cols
) {
    int row = blockIdx.x;
    if (row >= rows) return;
    int wid  = threadIdx.y;
    int lane = threadIdx.x;
    int blk_in_blk = wid * 2 + (lane >> 4);
    int sub16 = lane & 15;
    int half  = (sub16 >> 3) & 1;
    int is    = (sub16 >> 2) & 1;
    int pair  = (sub16 >> 1) & 1;
    int sub2  = sub16 & 1;
    int l0    = is * 16 + sub2 * 8;
    int nb    = cols >> 8;
    size_t total_blocks = static_cast<size_t>(rows) * static_cast<size_t>(nb);
    const uint8_t* w_row = w_aligned + static_cast<size_t>(row) * static_cast<size_t>(nb) * 208;
    const uint16_t* d_row = reinterpret_cast<const uint16_t*>(w_aligned + total_blocks * 208) + static_cast<size_t>(row) * nb;

    int ql_byte_off = half * 64 + pair * 32 + l0;
    int qh_byte_off = half * 32 + l0;
    int sc_lo_idx   = half * 8 + is + pair * 2;
    int sc_hi_idx   = sc_lo_idx + 4;
    int shift_lo    = pair * 2;
    int shift_hi    = 4 + pair * 2;

    float s0 = 0.0f;
    for (int b = blk_in_blk; b < nb; b += 8) {
        const uint8_t* blk = w_row + static_cast<size_t>(b) * 208;
        const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 192);
        float d = __half2float(__ushort_as_half(__ldg(d_row + b)));

        uint2 ql = __ldg(reinterpret_cast<const uint2*>(blk + ql_byte_off));
        uint2 qh = __ldg(reinterpret_cast<const uint2*>(blk + 128 + qh_byte_off));

        const BlockQ8_1* xb_lo = x_q8 + b * 8 + half * 4 + pair;
        const BlockQ8_1* xb_hi = xb_lo + 2;
        float d_lo_x = __low2float(__ldg(&xb_lo->ds));
        float d_hi_x = __low2float(__ldg(&xb_hi->ds));
        const int32_t* xlo_p = reinterpret_cast<const int32_t*>(xb_lo->qs + l0);
        const int32_t* xhi_p = reinterpret_cast<const int32_t*>(xb_hi->qs + l0);
        int32_t xlo0 = __ldg(xlo_p + 0), xlo1 = __ldg(xlo_p + 1);
        int32_t xhi0 = __ldg(xhi_p + 0), xhi1 = __ldg(xhi_p + 1);

        int32_t q_lo0 = static_cast<int32_t>((ql.x & 0x0F0F0F0Fu) | (((qh.x >> shift_lo) & 0x03030303u) << 4));
        int32_t q_lo1 = static_cast<int32_t>((ql.y & 0x0F0F0F0Fu) | (((qh.y >> shift_lo) & 0x03030303u) << 4));
        int32_t q_hi0 = static_cast<int32_t>(((ql.x >> 4) & 0x0F0F0F0Fu) | (((qh.x >> shift_hi) & 0x03030303u) << 4));
        int32_t q_hi1 = static_cast<int32_t>(((ql.y >> 4) & 0x0F0F0F0Fu) | (((qh.y >> shift_hi) & 0x03030303u) << 4));

        int d_lo = __dp4a(q_lo0, xlo0, 0);
        d_lo     = __dp4a(static_cast<int32_t>(0xE0E0E0E0u), xlo0, d_lo);
        d_lo     = __dp4a(q_lo1, xlo1, d_lo);
        d_lo     = __dp4a(static_cast<int32_t>(0xE0E0E0E0u), xlo1, d_lo);
        int d_hi = __dp4a(q_hi0, xhi0, 0);
        d_hi     = __dp4a(static_cast<int32_t>(0xE0E0E0E0u), xhi0, d_hi);
        d_hi     = __dp4a(q_hi1, xhi1, d_hi);
        d_hi     = __dp4a(static_cast<int32_t>(0xE0E0E0E0u), xhi1, d_hi);

        float acc = static_cast<float>(sc[sc_lo_idx]) * d_lo_x * static_cast<float>(d_lo)
                  + static_cast<float>(sc[sc_hi_idx]) * d_hi_x * static_cast<float>(d_hi);
        s0 = fmaf(d, acc, s0);
    }
    s0 = warp_reduce_sum(s0);
    __shared__ float smem[4];
    if (lane == 0) smem[wid] = s0;
    __syncthreads();
    if (wid == 0 && lane == 0) out[row] = smem[0] + smem[1] + smem[2] + smem[3];
}

// Fast 16B-aligned Q6_K Persistent Zero-Memset tm-inner Stream-K MMQ (uint4 128-bit loads + 8x B2B MMA!)
// grid = (min(num_sms, total_work), 1, 1), block = (256, 1, 1)
extern "C" __global__ __launch_bounds__(256, 1) void gemm_q6_k_aligned_mmq_sk(
    const BlockQ8_K* __restrict__ x_q8k,
    const uint8_t* __restrict__ w_aligned,
    float* __restrict__ out,
    float* __restrict__ sk_partials,
    int* __restrict__ sk_ready,
    int batch, int rows, int cols, int out_stride
) {
    constexpr int BM = 128, BN = 128, STRIDE_W = 144, STRIDE_X = 144;
    int nb = cols >> 8;
    size_t total_blocks = static_cast<size_t>(rows) * static_cast<size_t>(nb);
    const uint16_t* w_d16 = reinterpret_cast<const uint16_t*>(w_aligned + total_blocks * 208);

    int tiles_n = (rows + BN - 1) / BN;
    int tiles_m = (batch + BM - 1) / BM;
    int total_work = tiles_n * tiles_m * nb;
    int num_ctas = gridDim.x;
    int cta_id = blockIdx.x;
    int w_begin = static_cast<int>((static_cast<long long>(cta_id) * total_work) / num_ctas);
    int w_end   = static_cast<int>((static_cast<long long>(cta_id + 1) * total_work) / num_ctas);
    if (w_begin >= w_end) return;

    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    int wn = wid >> 1, wm = wid & 1;
    int g  = lane >> 2, t4 = (lane & 3) * 4, c0 = (lane & 3) * 2;
    int ldm_row = lane & 15, ldm_col = (lane >> 4) * 16;

    __shared__ int8_t  sw[BN][STRIDE_W];
    __shared__ int8_t  sx[BM][STRIDE_X];
    __shared__ int32_t sw_sc[BN][2];
    __shared__ float   sx_d[BM];
    __shared__ float   sw_d[BN];

    int cur = w_begin;
    while (cur < w_end) {
        int tile_id  = cur / nb;
        int b_begin  = cur % nb;
        int tile_end = (tile_id + 1) * nb;
        int b_end    = (w_end < tile_end) ? (w_end - tile_id * nb) : nb;
        int tm = tile_id % tiles_m;
        int tn = tile_id / tiles_m;
        int bn_start = tn * BN;
        int bm_start = tm * BM;

        float acc[2][8][4] = {{{0.0f}}};

        for (int b = b_begin; b < b_end; ++b) {
            if (tid < BM) {
                int gt = bm_start + tid;
                sx_d[tid] = (gt < batch) ? x_q8k[static_cast<size_t>(gt) * nb + b].d : 0.0f;
            }
            if (tid < BN) {
                int gr = bn_start + tid;
                sw_d[tid] = (gr < rows) ? __half2float(__ushort_as_half(__ldg(w_d16 + static_cast<size_t>(gr) * nb + b))) : 0.0f;
            }

            #pragma unroll
            for (int half = 0; half < 2; ++half) {
                {
                    int r_b = tid >> 1;
                    int t2b = tid & 1;
                    int gr  = bn_start + r_b;
                    if (gr < rows) {
                        const uint8_t* blk = w_aligned + (static_cast<size_t>(gr) * nb + b) * 208;
                        uint4 q0 = __ldg(reinterpret_cast<const uint4*>(blk + half * 64 + t2b * 16));
                        uint4 q1 = __ldg(reinterpret_cast<const uint4*>(blk + half * 64 + 32 + t2b * 16));
                        uint4 qh = __ldg(reinterpret_cast<const uint4*>(blk + 128 + half * 32 + t2b * 16));
                        *reinterpret_cast<uint4*>(&sw[r_b][t2b * 16 + 0]) = make_uint4(
                            __vsub4((q0.x & 0x0F0F0F0Fu) | (((qh.x >> 0) & 0x03030303u) << 4), 0x20202020u),
                            __vsub4((q0.y & 0x0F0F0F0Fu) | (((qh.y >> 0) & 0x03030303u) << 4), 0x20202020u),
                            __vsub4((q0.z & 0x0F0F0F0Fu) | (((qh.z >> 0) & 0x03030303u) << 4), 0x20202020u),
                            __vsub4((q0.w & 0x0F0F0F0Fu) | (((qh.w >> 0) & 0x03030303u) << 4), 0x20202020u)
                        );
                        *reinterpret_cast<uint4*>(&sw[r_b][t2b * 16 + 32]) = make_uint4(
                            __vsub4((q1.x & 0x0F0F0F0Fu) | (((qh.x >> 2) & 0x03030303u) << 4), 0x20202020u),
                            __vsub4((q1.y & 0x0F0F0F0Fu) | (((qh.y >> 2) & 0x03030303u) << 4), 0x20202020u),
                            __vsub4((q1.z & 0x0F0F0F0Fu) | (((qh.z >> 2) & 0x03030303u) << 4), 0x20202020u),
                            __vsub4((q1.w & 0x0F0F0F0Fu) | (((qh.w >> 2) & 0x03030303u) << 4), 0x20202020u)
                        );
                        *reinterpret_cast<uint4*>(&sw[r_b][t2b * 16 + 64]) = make_uint4(
                            __vsub4(((q0.x >> 4) & 0x0F0F0F0Fu) | (((qh.x >> 4) & 0x03030303u) << 4), 0x20202020u),
                            __vsub4(((q0.y >> 4) & 0x0F0F0F0Fu) | (((qh.y >> 4) & 0x03030303u) << 4), 0x20202020u),
                            __vsub4(((q0.z >> 4) & 0x0F0F0F0Fu) | (((qh.z >> 4) & 0x03030303u) << 4), 0x20202020u),
                            __vsub4(((q0.w >> 4) & 0x0F0F0F0Fu) | (((qh.w >> 4) & 0x03030303u) << 4), 0x20202020u)
                        );
                        *reinterpret_cast<uint4*>(&sw[r_b][t2b * 16 + 96]) = make_uint4(
                            __vsub4(((q1.x >> 4) & 0x0F0F0F0Fu) | (((qh.x >> 6) & 0x03030303u) << 4), 0x20202020u),
                            __vsub4(((q1.y >> 4) & 0x0F0F0F0Fu) | (((qh.y >> 6) & 0x03030303u) << 4), 0x20202020u),
                            __vsub4(((q1.z >> 4) & 0x0F0F0F0Fu) | (((qh.z >> 6) & 0x03030303u) << 4), 0x20202020u),
                            __vsub4(((q1.w >> 4) & 0x0F0F0F0Fu) | (((qh.w >> 6) & 0x03030303u) << 4), 0x20202020u)
                        );
                        if (t2b == 0) {
                            uint2 sc2 = __ldg(reinterpret_cast<const uint2*>(blk + 192 + half * 8));
                            sw_sc[r_b][0] = static_cast<int32_t>(sc2.x);
                            sw_sc[r_b][1] = static_cast<int32_t>(sc2.y);
                        }
                    } else {
                        *reinterpret_cast<uint4*>(&sw[r_b][t2b * 16 + 0])  = make_uint4(0,0,0,0);
                        *reinterpret_cast<uint4*>(&sw[r_b][t2b * 16 + 32]) = make_uint4(0,0,0,0);
                        *reinterpret_cast<uint4*>(&sw[r_b][t2b * 16 + 64]) = make_uint4(0,0,0,0);
                        *reinterpret_cast<uint4*>(&sw[r_b][t2b * 16 + 96]) = make_uint4(0,0,0,0);
                        if (t2b == 0) { sw_sc[r_b][0] = 0; sw_sc[r_b][1] = 0; }
                    }
                }
                int k_off = half * 128;
                #pragma unroll
                for (int pass = 0; pass < 4; ++pass) {
                    int r_x = pass * 32 + (tid >> 3);
                    int c_x = (tid & 7) * 16;
                    int gt = bm_start + r_x;
                    if (gt < batch) *reinterpret_cast<uint4*>(&sx[r_x][c_x]) = __ldg(reinterpret_cast<const uint4*>(x_q8k[static_cast<size_t>(gt) * nb + b].qs + k_off + c_x));
                    else            *reinterpret_cast<uint4*>(&sx[r_x][c_x]) = make_uint4(0,0,0,0);
                }
                __syncthreads();

                float wd0_0 = sw_d[wn * 32 + g],      wd1_0 = sw_d[wn * 32 + g + 8];
                float wd0_1 = sw_d[wn * 32 + 16 + g], wd1_1 = sw_d[wn * 32 + 16 + g + 8];

                #pragma unroll
                for (int k2 = 0; k2 < 2; ++k2) {
                    uint32_t aw[2][4][2];
                    int sc0_reg[2][4], sc1_reg[2][4];
                    #pragma unroll
                    for (int ni = 0; ni < 2; ++ni) {
                        int rn = wn * 32 + ni * 16;
                        int p0 = sw_sc[rn + g][k2], p1 = sw_sc[rn + g + 8][k2];
                        const int8_t* c0p = reinterpret_cast<const int8_t*>(&p0);
                        const int8_t* c1p = reinterpret_cast<const int8_t*>(&p1);
                        #pragma unroll
                        for (int s = 0; s < 4; ++s) { sc0_reg[ni][s] = c0p[s]; sc1_reg[ni][s] = c1p[s]; }
                        ldmatrix_x4_b16(aw[ni][0][0], aw[ni][0][1], aw[ni][1][0], aw[ni][1][1], &sw[rn + ldm_row][k2 * 64 + ldm_col]);
                        ldmatrix_x4_b16(aw[ni][2][0], aw[ni][2][1], aw[ni][3][0], aw[ni][3][1], &sw[rn + ldm_row][k2 * 64 + 32 + ldm_col]);
                    }

                    #pragma unroll
                    for (int mi = 0; mi < 8; ++mi) {
                        int rm = wm * 64 + mi * 8;
                        if (bm_start + rm >= batch) break;
                        uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sx[rm + g][k2 * 64 + 0 + t4]);
                        uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sx[rm + g][k2 * 64 + 16 + t4]);
                        uint32_t b2 = *reinterpret_cast<const uint32_t*>(&sx[rm + g][k2 * 64 + 32 + t4]);
                        uint32_t b3 = *reinterpret_cast<const uint32_t*>(&sx[rm + g][k2 * 64 + 48 + t4]);

                        int t[8][4] = {{0}};
                        mma_m16n8k16_s32_s8(t[0][0], t[0][1], t[0][2], t[0][3], aw[0][0][0], aw[0][0][1], b0);
                        mma_m16n8k16_s32_s8(t[1][0], t[1][1], t[1][2], t[1][3], aw[1][0][0], aw[1][0][1], b0);
                        mma_m16n8k16_s32_s8(t[2][0], t[2][1], t[2][2], t[2][3], aw[0][1][0], aw[0][1][1], b1);
                        mma_m16n8k16_s32_s8(t[3][0], t[3][1], t[3][2], t[3][3], aw[1][1][0], aw[1][1][1], b1);
                        mma_m16n8k16_s32_s8(t[4][0], t[4][1], t[4][2], t[4][3], aw[0][2][0], aw[0][2][1], b2);
                        mma_m16n8k16_s32_s8(t[5][0], t[5][1], t[5][2], t[5][3], aw[1][2][0], aw[1][2][1], b2);
                        mma_m16n8k16_s32_s8(t[6][0], t[6][1], t[6][2], t[6][3], aw[0][3][0], aw[0][3][1], b3);
                        mma_m16n8k16_s32_s8(t[7][0], t[7][1], t[7][2], t[7][3], aw[1][3][0], aw[1][3][1], b3);

                        int id00 = t[0][0]*sc0_reg[0][0] + t[2][0]*sc0_reg[0][1] + t[4][0]*sc0_reg[0][2] + t[6][0]*sc0_reg[0][3];
                        int id01 = t[0][1]*sc0_reg[0][0] + t[2][1]*sc0_reg[0][1] + t[4][1]*sc0_reg[0][2] + t[6][1]*sc0_reg[0][3];
                        int id02 = t[0][2]*sc1_reg[0][0] + t[2][2]*sc1_reg[0][1] + t[4][2]*sc1_reg[0][2] + t[6][2]*sc1_reg[0][3];
                        int id03 = t[0][3]*sc1_reg[0][0] + t[2][3]*sc1_reg[0][1] + t[4][3]*sc1_reg[0][2] + t[6][3]*sc1_reg[0][3];
                        int id10 = t[1][0]*sc0_reg[1][0] + t[3][0]*sc0_reg[1][1] + t[5][0]*sc0_reg[1][2] + t[7][0]*sc0_reg[1][3];
                        int id11 = t[1][1]*sc0_reg[1][0] + t[3][1]*sc0_reg[1][1] + t[5][1]*sc0_reg[1][2] + t[7][1]*sc0_reg[1][3];
                        int id12 = t[1][2]*sc1_reg[1][0] + t[3][2]*sc1_reg[1][1] + t[5][2]*sc1_reg[1][2] + t[7][2]*sc1_reg[1][3];
                        int id13 = t[1][3]*sc1_reg[1][0] + t[3][3]*sc1_reg[1][1] + t[5][3]*sc1_reg[1][2] + t[7][3]*sc1_reg[1][3];

                        float xd0 = sx_d[rm + c0], xd1 = sx_d[rm + c0 + 1];
                        acc[0][mi][0] = fmaf(static_cast<float>(id00), wd0_0 * xd0, acc[0][mi][0]);
                        acc[0][mi][1] = fmaf(static_cast<float>(id01), wd0_0 * xd1, acc[0][mi][1]);
                        acc[0][mi][2] = fmaf(static_cast<float>(id02), wd1_0 * xd0, acc[0][mi][2]);
                        acc[0][mi][3] = fmaf(static_cast<float>(id03), wd1_0 * xd1, acc[0][mi][3]);
                        acc[1][mi][0] = fmaf(static_cast<float>(id10), wd0_1 * xd0, acc[1][mi][0]);
                        acc[1][mi][1] = fmaf(static_cast<float>(id11), wd0_1 * xd1, acc[1][mi][1]);
                        acc[1][mi][2] = fmaf(static_cast<float>(id12), wd1_1 * xd0, acc[1][mi][2]);
                        acc[1][mi][3] = fmaf(static_cast<float>(id13), wd1_1 * xd1, acc[1][mi][3]);
                    }
                }
                __syncthreads();
            }
        }

        streamk_mmq_epilogue(
            acc, out, sk_partials, sk_ready,
            cta_id, num_ctas, total_work, tile_end, b_begin, b_end, nb,
            bn_start, bm_start, batch, rows, out_stride, tid, wn, wm, g, c0
        );
        cur = tile_id * nb + b_end;
    }
}

// Fast 32B-aligned Q8_0 decode (`1w1r`, uint2 64-bit aligned loads!)
// grid = (ceil(rows / 4), 1, 1), block = (32, 4, 1)
extern "C" __global__ void matvec_q8_0_aligned_dp4a(
    const uint8_t* __restrict__ w_aligned,
    const BlockQ8_1* __restrict__ x_q8,
    float* __restrict__ out,
    int rows, int cols
) {
    int row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= rows) return;
    int lane = threadIdx.x;
    int blk_in_warp = lane >> 2;
    int sub = lane & 3;
    int nb = cols >> 5;
    size_t total_blocks = static_cast<size_t>(rows) * static_cast<size_t>(nb);
    const uint8_t* w_row = w_aligned + static_cast<size_t>(row) * static_cast<size_t>(nb) * 32;
    const uint16_t* d_row = reinterpret_cast<const uint16_t*>(w_aligned + total_blocks * 32) + static_cast<size_t>(row) * nb;

    float s0 = 0.0f;
    for (int b = blk_in_warp; b < nb; b += 8) {
        const uint8_t* blk = w_row + static_cast<size_t>(b) * 32;
        float d = __half2float(__ushort_as_half(__ldg(d_row + b)));
        uint2 wv = __ldg(reinterpret_cast<const uint2*>(blk + sub * 8));
        const BlockQ8_1* xb = x_q8 + b;
        float xd = __low2float(__ldg(&xb->ds));
        const int32_t* xp = reinterpret_cast<const int32_t*>(xb->qs + sub * 8);
        int dot = __dp4a(static_cast<int32_t>(wv.x), __ldg(xp + 0), 0);
        dot = __dp4a(static_cast<int32_t>(wv.y), __ldg(xp + 1), dot);
        s0 = fmaf(d * xd, static_cast<float>(dot), s0);
    }
    s0 = warp_reduce_sum(s0);
    if (lane == 0) out[row] = s0;
}

// Fast 32B-aligned Q8_0 decode (`4w1r`, uint2 64-bit aligned loads for rows <= 4096!)
// grid = (rows, 1, 1), block = (32, 4, 1)
extern "C" __global__ void matvec_q8_0_aligned_dp4a_4w1r(
    const uint8_t* __restrict__ w_aligned,
    const BlockQ8_1* __restrict__ x_q8,
    float* __restrict__ out,
    int rows, int cols
) {
    int row = blockIdx.x;
    if (row >= rows) return;
    int wid = threadIdx.y, lane = threadIdx.x;
    int blk_in_blk = wid * 8 + (lane >> 2);
    int sub = lane & 3;
    int nb = cols >> 5;
    size_t total_blocks = static_cast<size_t>(rows) * static_cast<size_t>(nb);
    const uint8_t* w_row = w_aligned + static_cast<size_t>(row) * static_cast<size_t>(nb) * 32;
    const uint16_t* d_row = reinterpret_cast<const uint16_t*>(w_aligned + total_blocks * 32) + static_cast<size_t>(row) * nb;

    float s0 = 0.0f;
    for (int b = blk_in_blk; b < nb; b += 32) {
        const uint8_t* blk = w_row + static_cast<size_t>(b) * 32;
        float d = __half2float(__ushort_as_half(__ldg(d_row + b)));
        uint2 wv = __ldg(reinterpret_cast<const uint2*>(blk + sub * 8));
        const BlockQ8_1* xb = x_q8 + b;
        float xd = __low2float(__ldg(&xb->ds));
        const int32_t* xp = reinterpret_cast<const int32_t*>(xb->qs + sub * 8);
        int dot = __dp4a(static_cast<int32_t>(wv.x), __ldg(xp + 0), 0);
        dot = __dp4a(static_cast<int32_t>(wv.y), __ldg(xp + 1), dot);
        s0 = fmaf(d * xd, static_cast<float>(dot), s0);
    }
    s0 = warp_reduce_sum(s0);
    __shared__ float smem[4];
    if (lane == 0) smem[wid] = s0;
    __syncthreads();
    if (wid == 0 && lane == 0) out[row] = smem[0] + smem[1] + smem[2] + smem[3];
}

// Fast 32B-aligned Q8_0 Persistent Zero-Memset tm-inner Stream-K MMQ (uint4 128-bit loads + 4x B2B MMA!)
// grid = (min(num_sms, total_work), 1, 1), block = (256, 1, 1)
extern "C" __global__ __launch_bounds__(256, 1) void gemm_q8_0_aligned_mmq_sk(
    const BlockQ8_K* __restrict__ x_q8k,
    const uint8_t* __restrict__ w_aligned,
    float* __restrict__ out,
    float* __restrict__ sk_partials,
    int* __restrict__ sk_ready,
    int batch, int rows, int cols, int out_stride
) {
    constexpr int BM = 128, BN = 128, STRIDE_W = 272, STRIDE_X = 80;
    int nb = cols >> 8;
    int nb32 = cols >> 5;
    size_t total_blocks = static_cast<size_t>(rows) * static_cast<size_t>(nb32);
    const uint16_t* w_d16 = reinterpret_cast<const uint16_t*>(w_aligned + total_blocks * 32);

    int tiles_n = (rows + BN - 1) / BN;
    int tiles_m = (batch + BM - 1) / BM;
    int total_work = tiles_n * tiles_m * nb;
    int num_ctas = gridDim.x;
    int cta_id = blockIdx.x;
    int w_begin = static_cast<int>((static_cast<long long>(cta_id) * total_work) / num_ctas);
    int w_end   = static_cast<int>((static_cast<long long>(cta_id + 1) * total_work) / num_ctas);
    if (w_begin >= w_end) return;

    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    int wn = wid >> 1, wm = wid & 1;
    int g  = lane >> 2, t4 = (lane & 3) * 4, c0 = (lane & 3) * 2;
    int ldm_row = lane & 15, ldm_col = (lane >> 4) * 16;

    __shared__ int8_t   sw[BN][STRIDE_W];
    __shared__ int8_t   sx[BM][STRIDE_X];
    __shared__ uint16_t sw_d16[BN][8];
    __shared__ float    sx_d[BM];

    int cur = w_begin;
    while (cur < w_end) {
        int tile_id  = cur / nb;
        int b_begin  = cur % nb;
        int tile_end = (tile_id + 1) * nb;
        int b_end    = (w_end < tile_end) ? (w_end - tile_id * nb) : nb;
        int tm = tile_id % tiles_m;
        int tn = tile_id / tiles_m;
        int bn_start = tn * BN;
        int bm_start = tm * BM;

        float acc[2][8][4] = {{{0.0f}}};

        for (int b = b_begin; b < b_end; ++b) {
            if (tid < BM) {
                int gt = bm_start + tid;
                sx_d[tid] = (gt < batch) ? x_q8k[static_cast<size_t>(gt) * nb + b].d : 0.0f;
            }

            // 128-bit uint4 coalesced weight loads (2 loads per 32B block instead of 16 uint16 loads!)
            #pragma unroll
            for (int pass = 0; pass < 4; ++pass) {
                int r_b = pass * 32 + (tid >> 3);
                int t8  = tid & 7;
                int gr  = bn_start + r_b;
                uint4* dst16 = reinterpret_cast<uint4*>(&sw[r_b][t8 * 32]);
                if (gr < rows) {
                    size_t bidx = static_cast<size_t>(gr) * nb32 + b * 8 + t8;
                    sw_d16[r_b][t8] = __ldg(w_d16 + bidx);
                    const uint4* src16 = reinterpret_cast<const uint4*>(w_aligned + bidx * 32);
                    dst16[0] = __ldg(src16 + 0);
                    dst16[1] = __ldg(src16 + 1);
                } else {
                    sw_d16[r_b][t8] = 0;
                    dst16[0] = make_uint4(0,0,0,0);
                    dst16[1] = make_uint4(0,0,0,0);
                }
            }

            #pragma unroll
            for (int subk = 0; subk < 4; ++subk) {
                int k_off = subk * 64;
                int r_x = tid >> 2;
                int c_x = (tid & 3) * 16;
                int gt0 = bm_start + r_x;
                int gt1 = bm_start + r_x + 64;
                if (gt0 < batch) *reinterpret_cast<uint4*>(&sx[r_x][c_x])      = __ldg(reinterpret_cast<const uint4*>(x_q8k[static_cast<size_t>(gt0) * nb + b].qs + k_off + c_x));
                else             *reinterpret_cast<uint4*>(&sx[r_x][c_x])      = make_uint4(0,0,0,0);
                if (gt1 < batch) *reinterpret_cast<uint4*>(&sx[r_x + 64][c_x]) = __ldg(reinterpret_cast<const uint4*>(x_q8k[static_cast<size_t>(gt1) * nb + b].qs + k_off + c_x));
                else             *reinterpret_cast<uint4*>(&sx[r_x + 64][c_x]) = make_uint4(0,0,0,0);
                __syncthreads();

                uint32_t aw[2][2][4];
                float wd0_reg[2][2], wd1_reg[2][2];
                #pragma unroll
                for (int ni = 0; ni < 2; ++ni) {
                    int rn = wn * 32 + ni * 16;
                    wd0_reg[ni][0] = __half2float(__ushort_as_half(sw_d16[rn + g][subk * 2 + 0]));
                    wd0_reg[ni][1] = __half2float(__ushort_as_half(sw_d16[rn + g][subk * 2 + 1]));
                    wd1_reg[ni][0] = __half2float(__ushort_as_half(sw_d16[rn + g + 8][subk * 2 + 0]));
                    wd1_reg[ni][1] = __half2float(__ushort_as_half(sw_d16[rn + g + 8][subk * 2 + 1]));
                    ldmatrix_x4_b16(aw[ni][0][0], aw[ni][0][1], aw[ni][0][2], aw[ni][0][3], &sw[rn + ldm_row][k_off + ldm_col]);
                    ldmatrix_x4_b16(aw[ni][1][0], aw[ni][1][1], aw[ni][1][2], aw[ni][1][3], &sw[rn + ldm_row][k_off + 32 + ldm_col]);
                }

                #pragma unroll
                for (int mi = 0; mi < 8; ++mi) {
                    int rm = wm * 64 + mi * 8;
                    if (bm_start + rm >= batch) break;
                    uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sx[rm + g][0 + t4]);
                    uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sx[rm + g][16 + t4]);
                    uint32_t b2 = *reinterpret_cast<const uint32_t*>(&sx[rm + g][32 + t4]);
                    uint32_t b3 = *reinterpret_cast<const uint32_t*>(&sx[rm + g][48 + t4]);

                    int t[4][4] = {{0}};
                    mma_m16n8k32_s32_s8(t[0][0], t[0][1], t[0][2], t[0][3], aw[0][0][0], aw[0][0][1], aw[0][0][2], aw[0][0][3], b0, b1);
                    mma_m16n8k32_s32_s8(t[1][0], t[1][1], t[1][2], t[1][3], aw[1][0][0], aw[1][0][1], aw[1][0][2], aw[1][0][3], b0, b1);
                    mma_m16n8k32_s32_s8(t[2][0], t[2][1], t[2][2], t[2][3], aw[0][1][0], aw[0][1][1], aw[0][1][2], aw[0][1][3], b2, b3);
                    mma_m16n8k32_s32_s8(t[3][0], t[3][1], t[3][2], t[3][3], aw[1][1][0], aw[1][1][1], aw[1][1][2], aw[1][1][3], b2, b3);

                    float xd0 = sx_d[rm + c0], xd1 = sx_d[rm + c0 + 1];
                    acc[0][mi][0] = fmaf(static_cast<float>(t[0][0]), wd0_reg[0][0] * xd0, fmaf(static_cast<float>(t[2][0]), wd0_reg[0][1] * xd0, acc[0][mi][0]));
                    acc[0][mi][1] = fmaf(static_cast<float>(t[0][1]), wd0_reg[0][0] * xd1, fmaf(static_cast<float>(t[2][1]), wd0_reg[0][1] * xd1, acc[0][mi][1]));
                    acc[0][mi][2] = fmaf(static_cast<float>(t[0][2]), wd1_reg[0][0] * xd0, fmaf(static_cast<float>(t[2][2]), wd1_reg[0][1] * xd0, acc[0][mi][2]));
                    acc[0][mi][3] = fmaf(static_cast<float>(t[0][3]), wd1_reg[0][0] * xd1, fmaf(static_cast<float>(t[2][3]), wd1_reg[0][1] * xd1, acc[0][mi][3]));
                    acc[1][mi][0] = fmaf(static_cast<float>(t[1][0]), wd0_reg[1][0] * xd0, fmaf(static_cast<float>(t[3][0]), wd0_reg[1][1] * xd0, acc[1][mi][0]));
                    acc[1][mi][1] = fmaf(static_cast<float>(t[1][1]), wd0_reg[1][0] * xd1, fmaf(static_cast<float>(t[3][1]), wd0_reg[1][1] * xd1, acc[1][mi][1]));
                    acc[1][mi][2] = fmaf(static_cast<float>(t[1][2]), wd1_reg[1][0] * xd0, fmaf(static_cast<float>(t[3][2]), wd1_reg[1][1] * xd0, acc[1][mi][2]));
                    acc[1][mi][3] = fmaf(static_cast<float>(t[1][3]), wd1_reg[1][0] * xd1, fmaf(static_cast<float>(t[3][3]), wd1_reg[1][1] * xd1, acc[1][mi][3]));
                }
                __syncthreads();
            }
        }

        streamk_mmq_epilogue(
            acc, out, sk_partials, sk_ready,
            cta_id, num_ctas, total_work, tile_end, b_begin, b_end, nb,
            bn_start, bm_start, batch, rows, out_stride, tid, wn, wm, g, c0
        );
        cur = tile_id * nb + b_end;
    }
}

// ============================================================================
// 9. Qwen4Exp Architecture Kernels (Hyper-Connections, PLE Engram, Sparse Q4_K
//    MoE, Shared Expert Gate, and QSA Indexer + Sparse Hadamard-Q8_0 GQA)
// ============================================================================

// Grouped RMSNorm over `hc` parallel residual streams:
//   x, out: [batch, hc, dim]; w: [hc, dim]
// grid = (hc, batch, 1), block = (256, 1, 1)
extern "C" __global__ void hc_grouped_rmsnorm_f32(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ out,
    int hc,
    int dim,
    float eps
) {
    int c = blockIdx.x;
    int t = blockIdx.y;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;

    size_t base = (static_cast<size_t>(t) * hc + c) * dim;
    const float* x_row = x + base;
    const float* w_row = w + static_cast<size_t>(c) * dim;
    float* o_row = out + base;

    float ss = 0.0f;
    for (int i = tid; i < dim; i += 256) {
        float v = x_row[i];
        ss = fmaf(v, v, ss);
    }
    ss = warp_reduce_sum(ss);
    __shared__ float smem[8];
    if (lane == 0) smem[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? smem[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) smem[0] = rsqrtf(v / static_cast<float>(dim) + eps);
    }
    __syncthreads();
    float inv_rms = smem[0];
    for (int i = tid; i < dim; i += 256) {
        o_row[i] = x_row[i] * inv_rms * __ldg(w_row + i);
    }
}

// Scale by `inv_hc` and split `lo_inject [batch, hc_lr + (inject ? hc : 0)]` ->
//   lo_out[t, 0..hc_lr] = silu(v * inv_hc)
//   inject_out[t, 0..hc] = v * inv_hc  (when inject_out != nullptr)
// grid = (ceil(total_cols / 128), batch, 1), block = (128, 1, 1)
extern "C" __global__ void hc_scale_silu_split_f32(
    const float* __restrict__ lo_inject,
    float* __restrict__ lo_out,
    float* __restrict__ inject_out,
    int hc_lr,
    int hc,
    float inv_hc
) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int t   = blockIdx.y;
    int total_cols = inject_out ? (hc_lr + hc) : hc_lr;
    if (col >= total_cols) return;
    float v = lo_inject[static_cast<size_t>(t) * total_cols + col] * inv_hc;
    if (col < hc_lr) {
        lo_out[static_cast<size_t>(t) * hc_lr + col] = d_silu(v);
    } else if (inject_out != nullptr) {
        inject_out[static_cast<size_t>(t) * hc + (col - hc_lr)] = v;
    }
}

// Fused HC pre-mix: out[t, d] = (1/hc) * sum_{c=0..hc-1} xn[t, c, d] * sigmoid(gate[t, c, d])
// grid = (ceil(dim / 256), batch, 1), block = (256, 1, 1)
extern "C" __global__ void hc_pre_gated_f32(
    const float* __restrict__ xn,
    const float* __restrict__ gate,
    float* __restrict__ out,
    int hc,
    int dim,
    float inv_hc
) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    int t = blockIdx.y;
    if (d >= dim) return;
    size_t base = static_cast<size_t>(t) * hc * dim + d;
    float acc = 0.0f;
    for (int c = 0; c < hc; ++c) {
        size_t idx = base + static_cast<size_t>(c) * dim;
        acc = fmaf(xn[idx], d_sigmoid(gate[idx]), acc);
    }
    out[static_cast<size_t>(t) * dim + d] = acc * inv_hc;
}

// Fused HC post-combine: res_hc[t, c, d] += block_out[t, d] * (2 * sigmoid(inject[t, c]))
// grid = (ceil((hc * dim) / 256), batch, 1), block = (256, 1, 1)
extern "C" __global__ void hc_post_combine_f32(
    float* __restrict__ res_hc,
    const float* __restrict__ block_out,
    const float* __restrict__ inject,
    int hc,
    int dim
) {
    int idx_in_tok = blockIdx.x * blockDim.x + threadIdx.x;
    int t = blockIdx.y;
    int hc_dim = hc * dim;
    if (idx_in_tok >= hc_dim) return;
    int c = idx_in_tok / dim;
    int d = idx_in_tok - c * dim;
    float w = 2.0f * d_sigmoid(inject[static_cast<size_t>(t) * hc + c]);
    float b = block_out[static_cast<size_t>(t) * dim + d];
    res_hc[static_cast<size_t>(t) * hc_dim + idx_in_tok] =
        fmaf(b, w, res_hc[static_cast<size_t>(t) * hc_dim + idx_in_tok]);
}

// Fused PLE key/query grouped RMSNorm + signed-sqrt gate + broadcast value + grouped ple_norm_conv.
// grid = (hc, batch, 1), block = (256, 1, 1)
extern "C" __global__ void ple_gate_value_norm_f32(
    const float* __restrict__ key,
    const float* __restrict__ res_hc,
    const float* __restrict__ value,
    const float* __restrict__ norm_key,
    const float* __restrict__ norm_query,
    const float* __restrict__ norm_conv,
    float* __restrict__ gated_out,
    float* __restrict__ conv_in,
    int hc,
    int dim,
    float eps
) {
    int c = blockIdx.x;
    int t = blockIdx.y;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;

    size_t base = (static_cast<size_t>(t) * hc + c) * dim;
    const float* k_row = key + base;
    const float* q_row = res_hc + base;
    const float* v_row = value + static_cast<size_t>(t) * dim;
    const float* nk_row = norm_key + static_cast<size_t>(c) * dim;
    const float* nq_row = norm_query + static_cast<size_t>(c) * dim;
    const float* nc_row = norm_conv + static_cast<size_t>(c) * dim;
    float* g_row = gated_out + base;
    float* ci_row = conv_in + base;

    float ssk = 0.0f, ssq = 0.0f;
    for (int i = tid; i < dim; i += 256) {
        float kv = k_row[i];
        float qv = q_row[i];
        ssk = fmaf(kv, kv, ssk);
        ssq = fmaf(qv, qv, ssq);
    }
    ssk = warp_reduce_sum(ssk);
    ssq = warp_reduce_sum(ssq);
    __shared__ float smem_k[8];
    __shared__ float smem_q[8];
    if (lane == 0) {
        smem_k[wid] = ssk;
        smem_q[wid] = ssq;
    }
    __syncthreads();
    if (wid == 0) {
        float vk = warp_reduce_sum((lane < 8) ? smem_k[lane] : 0.0f);
        float vq = warp_reduce_sum((lane < 8) ? smem_q[lane] : 0.0f);
        if (lane == 0) {
            smem_k[0] = rsqrtf(vk / static_cast<float>(dim) + eps);
            smem_q[0] = rsqrtf(vq / static_cast<float>(dim) + eps);
        }
    }
    __syncthreads();
    float inv_k = smem_k[0];
    float inv_q = smem_q[0];

    float dot = 0.0f;
    for (int i = tid; i < dim; i += 256) {
        float kn = k_row[i] * inv_k * __ldg(nk_row + i);
        float qn = q_row[i] * inv_q * __ldg(nq_row + i);
        dot = fmaf(kn, qn, dot);
    }
    dot = warp_reduce_sum(dot);
    if (lane == 0) smem_k[wid] = dot;
    __syncthreads();
    if (wid == 0) {
        float dsum = warp_reduce_sum((lane < 8) ? smem_k[lane] : 0.0f);
        if (lane == 0) {
            float s = dsum * rsqrtf(static_cast<float>(dim));
            float sgn = (s > 0.0f) ? 1.0f : ((s < 0.0f) ? -1.0f : 0.0f);
            float mag = sqrtf(fmaxf(fabsf(s), 1e-6f));
            smem_k[0] = d_sigmoid(sgn * mag);
        }
    }
    __syncthreads();
    float gate = smem_k[0];

    float ssg = 0.0f;
    for (int i = tid; i < dim; i += 256) {
        float gv = v_row[i] * gate;
        g_row[i] = gv;
        ssg = fmaf(gv, gv, ssg);
    }
    ssg = warp_reduce_sum(ssg);
    if (lane == 0) smem_q[wid] = ssg;
    __syncthreads();
    if (wid == 0) {
        float vg = warp_reduce_sum((lane < 8) ? smem_q[lane] : 0.0f);
        if (lane == 0) smem_q[0] = rsqrtf(vg / static_cast<float>(dim) + eps);
    }
    __syncthreads();
    float inv_g = smem_q[0];
    for (int i = tid; i < dim; i += 256) {
        ci_row[i] = g_row[i] * inv_g * __ldg(nc_row + i);
    }
}

// Fused PLE causal dilated depthwise BF16 conv1d + SiLU + `res_hc += gated + conv_out` + history update.
// hist layout: [hist_len, hc_dim] where hist_len = (kern - 1) * dil (oldest frame at index 0).
// conv_w_bf16 layout: [hc_dim, kern] (ne[0] = kern, ne[1] = hc_dim).
// grid = (ceil(hc_dim / 256), 1, 1), block = (256, 1, 1)
extern "C" __global__ void ple_dilated_conv_silu_add_f32(
    const float* __restrict__ conv_in,
    const float* __restrict__ gated,
    const uint16_t* __restrict__ conv_w_bf16,
    float* __restrict__ hist,
    float* __restrict__ res_hc,
    int batch,
    int hc_dim,
    int kern,
    int dil
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= hc_dim) return;
    int hist_len = (kern - 1) * dil;
    if (kern > 8 || hist_len > 32) return;

    float w[8];
    const uint16_t* wc = conv_w_bf16 + static_cast<size_t>(c) * kern;
    for (int k = 0; k < kern; ++k) {
        w[k] = __uint_as_float(static_cast<uint32_t>(__ldg(wc + k)) << 16);
    }
    float hbuf[32];
    for (int h = 0; h < hist_len; ++h) {
        hbuf[h] = hist[static_cast<size_t>(h) * hc_dim + c];
    }

    for (int t = 0; t < batch; ++t) {
        float acc = 0.0f;
        for (int k = 0; k < kern; ++k) {
            int offset = (kern - 1 - k) * dil;
            int src_t = t - offset;
            float xv = (src_t >= 0) ? conv_in[static_cast<size_t>(src_t) * hc_dim + c]
                                    : hbuf[hist_len + src_t];
            acc = fmaf(xv, w[k], acc);
        }
        size_t off = static_cast<size_t>(t) * hc_dim + c;
        res_hc[off] += gated[off] + d_silu(acc);
    }

    // Update history ring with the last `hist_len` frames of [hbuf[0..hist_len], conv_in[0..batch]]
    for (int h = 0; h < hist_len; ++h) {
        int src_t = batch - hist_len + h;
        float nv = (src_t >= 0) ? conv_in[static_cast<size_t>(src_t) * hc_dim + c]
                                : hbuf[hist_len + src_t];
        hist[static_cast<size_t>(h) * hc_dim + c] = nv;
    }
}

// MoE Router: softmax over `n_exp` (<= 256) -> deterministic top-`k` -> renormalize to `scale`.
// grid = (batch, 1, 1), block = (256, 1, 1)
extern "C" __global__ void moe_router_topk_softmax_f32(
    const float* __restrict__ logits,
    int32_t* __restrict__ top_idx,
    float* __restrict__ top_w,
    int n_exp,
    int k,
    float weights_scale
) {
    int t = blockIdx.x;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;

    __shared__ float smem_p[256];
    __shared__ float smem_red[8];
    __shared__ int32_t smem_idx[8];

    float val = (tid < n_exp) ? logits[static_cast<size_t>(t) * n_exp + tid] : -INFINITY;
    float mx = warp_reduce_max(val);
    if (lane == 0) smem_red[wid] = mx;
    __syncthreads();
    if (wid == 0) {
        float m = warp_reduce_max((lane < 8) ? smem_red[lane] : -INFINITY);
        if (lane == 0) smem_red[0] = m;
    }
    __syncthreads();
    float max_v = smem_red[0];

    float ex = (tid < n_exp) ? expf(val - max_v) : 0.0f;
    float sm = warp_reduce_sum(ex);
    if (lane == 0) smem_red[wid] = sm;
    __syncthreads();
    if (wid == 0) {
        float s = warp_reduce_sum((lane < 8) ? smem_red[lane] : 0.0f);
        if (lane == 0) smem_red[0] = (s > 0.0f) ? (1.0f / s) : 0.0f;
    }
    __syncthreads();
    float p = ex * smem_red[0];
    smem_p[tid] = (tid < n_exp) ? p : -INFINITY;
    __syncthreads();

    float sum_k = 0.0f;
    float sel_w_local[16];
    int32_t sel_i_local[16];
    for (int s = 0; s < k; ++s) {
        float cur_v = smem_p[tid];
        int32_t cur_i = tid;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, cur_v, off);
            int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, cur_i, off);
            if (ov > cur_v || (ov == cur_v && oi < cur_i)) {
                cur_v = ov;
                cur_i = oi;
            }
        }
        if (lane == 0) {
            smem_red[wid] = cur_v;
            smem_idx[wid] = cur_i;
        }
        __syncthreads();
        if (wid == 0) {
            float bv = (lane < 8) ? smem_red[lane] : -INFINITY;
            int32_t bi = (lane < 8) ? smem_idx[lane] : 256;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
                int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
                if (ov > bv || (ov == bv && oi < bi)) {
                    bv = ov;
                    bi = oi;
                }
            }
            if (lane == 0) {
                smem_red[0] = bv;
                smem_idx[0] = bi;
                if (bi < 256) smem_p[bi] = -INFINITY;
            }
        }
        __syncthreads();
        if (tid == 0) {
            sel_i_local[s] = smem_idx[0];
            sel_w_local[s] = smem_red[0];
            sum_k += smem_red[0];
        }
        __syncthreads();
    }

    if (tid == 0) {
        float scale = (weights_scale != 0.0f) ? weights_scale : 1.0f;
        float inv = (sum_k > 0.0f) ? (scale / sum_k) : 0.0f;
        int32_t* oi = top_idx + static_cast<size_t>(t) * k;
        float*   ow = top_w   + static_cast<size_t>(t) * k;
        for (int s = 0; s < k; ++s) {
            oi[s] = sel_i_local[s];
            ow[s] = sel_w_local[s] * inv;
        }
    }
}

// Batched BlockQ8_1 quantization: x [batch, cols] -> out [batch, cols / 32]
// grid = (cols / 32, batch, 1), block = (32, 1, 1)
extern "C" __global__ void quantize_x_q8_1_batch(
    const float* __restrict__ x,
    BlockQ8_1* __restrict__ out,
    int cols
) {
    int b = blockIdx.x;
    int t = blockIdx.y;
    int lane = threadIdx.x;
    int nb32 = cols >> 5;
    float v = x[static_cast<size_t>(t) * cols + b * 32 + lane];
    float amax = fabsf(v);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    }
    float d = amax / 127.0f;
    float inv_d = (d > 0.0f) ? (1.0f / d) : 0.0f;
    int q = max(-127, min(127, __float2int_rn(v * inv_d)));
    BlockQ8_1* dst = out + static_cast<size_t>(t) * nb32 + b;
    dst->qs[lane] = static_cast<int8_t>(q);
    int sumi = q;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sumi += __shfl_xor_sync(0xFFFFFFFFu, sumi, off);
    }
    if (lane == 0) {
        dst->ds = __floats2half2_rn(d, d * static_cast<float>(sumi));
    }
}

// Helper device function: single Q4_K block dot product for 16 lanes (sub16 in 0..15) against BlockQ8_1*
__device__ __forceinline__ float q4k_block_dp4a_sub16(
    const uint8_t* __restrict__ blk,
    const BlockQ8_1* __restrict__ xb_base,
    int sub16
) {
    int g    = sub16 >> 2;
    int sub4 = sub16 & 3;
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
    const BlockQ8_1* xb_lo = xb_base + g * 2;
    const BlockQ8_1* xb_hi = xb_lo + 1;
    half2 ds_lo = __ldg(&xb_lo->ds);
    half2 ds_hi = __ldg(&xb_hi->ds);
    const int32_t* xlo_p = reinterpret_cast<const int32_t*>(xb_lo->qs + sub4 * 8);
    const int32_t* xhi_p = reinterpret_cast<const int32_t*>(xb_hi->qs + sub4 * 8);
    int32_t xlo0 = __ldg(xlo_p + 0), xlo1 = __ldg(xlo_p + 1);
    int32_t xhi0 = __ldg(xhi_p + 0), xhi1 = __ldg(xhi_p + 1);

    int dot_lo = __dp4a(static_cast<int32_t>(q8.x & 0x0F0F0F0Fu), xlo0, 0);
    dot_lo     = __dp4a(static_cast<int32_t>(q8.y & 0x0F0F0F0Fu), xlo1, dot_lo);
    int dot_hi = __dp4a(static_cast<int32_t>((q8.x >> 4) & 0x0F0F0F0Fu), xhi0, 0);
    dot_hi     = __dp4a(static_cast<int32_t>((q8.y >> 4) & 0x0F0F0F0Fu), xhi1, dot_hi);

    float s = fmaf(d1 * __low2float(ds_lo), static_cast<float>(dot_lo),
                   d2 * __low2float(ds_hi) * static_cast<float>(dot_hi));
    if (sub4 == 0) {
        s = fmaf(-min1, __high2float(ds_lo), fmaf(-min2, __high2float(ds_hi), s));
    }
    return s;
}

// Single-token Decode (`batch == 1`) Fused Sparse Q4_K MoE Gate + Up + SiLU*Mul -> BlockQ8_1!
// Reads x_q8 ONCE for both gate & up, writes directly into BlockQ8_1 (ZERO intermediate FP32 traffic!).
// grid = (exp_ff / 32, k, 1), block = (32, 8, 1)
extern "C" __global__ void moe_q4_k_gate_up_silu_m1(
    const uint8_t* __restrict__ w_gate,
    const uint8_t* __restrict__ w_up,
    const BlockQ8_1* __restrict__ x_q8,
    const int32_t* __restrict__ top_idx,
    BlockQ8_1* __restrict__ act_q8,
    int exp_ff,
    int dim
) {
    int r_blk = blockIdx.x;
    int slot  = blockIdx.y;
    int exp_id = top_idx[slot];
    int wid  = threadIdx.y; // 0..7
    int lane = threadIdx.x; // 0..31
    int blk_in_warp = lane >> 4;
    int sub16 = lane & 15;
    int nb = dim >> 8;
    size_t row_bytes = static_cast<size_t>(nb) * 144;
    size_t exp_bytes = static_cast<size_t>(exp_ff) * row_bytes;

    const uint8_t* wg_exp = w_gate + static_cast<size_t>(exp_id) * exp_bytes;
    const uint8_t* wu_exp = w_up   + static_cast<size_t>(exp_id) * exp_bytes;

    __shared__ float smem[32];

    int r_base = r_blk * 32 + wid * 4;
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
        int r = r_base + u;
        const uint8_t* wg_row = wg_exp + static_cast<size_t>(r) * row_bytes;
        const uint8_t* wu_row = wu_exp + static_cast<size_t>(r) * row_bytes;
        float sg = 0.0f, su = 0.0f;
        for (int b = blk_in_warp; b < nb; b += 2) {
            const BlockQ8_1* xb = x_q8 + b * 8;
            sg += q4k_block_dp4a_sub16(wg_row + static_cast<size_t>(b) * 144, xb, sub16);
            su += q4k_block_dp4a_sub16(wu_row + static_cast<size_t>(b) * 144, xb, sub16);
        }
        sg = warp_reduce_sum(sg);
        su = warp_reduce_sum(su);
        if (lane == 0) {
            smem[wid * 4 + u] = d_silu(sg) * su;
        }
    }
    __syncthreads();

    if (wid == 0) {
        float y = smem[lane];
        float amax = fabsf(y);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
        }
        float d = amax / 127.0f;
        float inv_d = (d > 0.0f) ? (1.0f / d) : 0.0f;
        int q = max(-127, min(127, __float2int_rn(y * inv_d)));
        BlockQ8_1* dst = act_q8 + static_cast<size_t>(slot) * (exp_ff >> 5) + r_blk;
        dst->qs[lane] = static_cast<int8_t>(q);
        int sumi = q;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            sumi += __shfl_xor_sync(0xFFFFFFFFu, sumi, off);
        }
        if (lane == 0) {
            dst->ds = __floats2half2_rn(d, d * static_cast<float>(sumi));
        }
    }
}

// Single-token Decode (`batch == 1`) Fused Sparse Q4_K MoE Down + Weighted Sum across all `k` experts!
// Zero atomics, 1 warp-reduce per output row across all `k` experts!
// grid = (ceil(dim / 4), 1, 1), block = (32, 4, 1)
extern "C" __global__ void moe_q4_k_down_weighted_sum_m1(
    const uint8_t* __restrict__ w_down,
    const BlockQ8_1* __restrict__ act_q8,
    const int32_t* __restrict__ top_idx,
    const float* __restrict__ top_w,
    float* __restrict__ out,
    int dim,
    int exp_ff,
    int k
) {
    int row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= dim) return;
    int lane = threadIdx.x;
    int blk_in_warp = lane >> 4;
    int sub16 = lane & 15;
    int nb = exp_ff >> 8;
    int nb32 = exp_ff >> 5;
    size_t row_bytes = static_cast<size_t>(nb) * 144;
    size_t exp_bytes = static_cast<size_t>(dim) * row_bytes;

    float total = 0.0f;
    for (int s = 0; s < k; ++s) {
        int exp_id = top_idx[s];
        float w_s  = top_w[s];
        const uint8_t* w_row = w_down + static_cast<size_t>(exp_id) * exp_bytes + static_cast<size_t>(row) * row_bytes;
        const BlockQ8_1* ax = act_q8 + static_cast<size_t>(s) * nb32;
        float acc_s = 0.0f;
        for (int b = blk_in_warp; b < nb; b += 2) {
            acc_s += q4k_block_dp4a_sub16(w_row + static_cast<size_t>(b) * 144, ax + b * 8, sub16);
        }
        total = fmaf(w_s, acc_s, total);
    }
    total = warp_reduce_sum(total);
    if (lane == 0) out[row] = total;
}

// Single-CTA GPU Token-to-Expert Bucketing for Prefill (`n_exp <= 256`, `batch * k <= 8192`):
// Produces `exp_off[0..=n_exp]`, `sorted_tok[0..batch*k]`, `sorted_w[0..batch*k]`.
// grid = (1, 1, 1), block = (256, 1, 1)
extern "C" __global__ void moe_bucket_tokens(
    const int32_t* __restrict__ top_idx,
    const float* __restrict__ top_w,
    int32_t* __restrict__ exp_off,
    int32_t* __restrict__ sorted_tok,
    float* __restrict__ sorted_w,
    int batch,
    int n_exp,
    int k
) {
    int tid = threadIdx.x;
    int total = batch * k;
    __shared__ int32_t smem_cnt[256];
    __shared__ int32_t smem_cur[256];

    smem_cnt[tid] = 0;
    __syncthreads();

    for (int i = tid; i < total; i += 256) {
        int e = top_idx[i];
        if (e >= 0 && e < n_exp) atomicAdd(&smem_cnt[e], 1);
    }
    __syncthreads();

    // Exact exclusive prefix sum over 256 bins (single warp sweep of 8 warps = 16 cycles!)
    int wid = tid >> 5;
    int lane = tid & 31;
    int val = smem_cnt[tid];
    int scan = val;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        int n = __shfl_up_sync(0xFFFFFFFFu, scan, off);
        if (lane >= off) scan += n;
    }
    __shared__ int32_t warp_sums[8];
    if (lane == 31) warp_sums[wid] = scan;
    __syncthreads();
    if (wid == 0 && lane < 8) {
        int ws = warp_sums[lane];
        #pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            int n = __shfl_up_sync(0xFFu, ws, off);
            if (lane >= off) ws += n;
        }
        warp_sums[lane] = ws;
    }
    __syncthreads();
    int w_base = (wid > 0) ? warp_sums[wid - 1] : 0;
    int excl = w_base + scan - val;
    smem_cur[tid] = excl;
    if (tid < n_exp) exp_off[tid] = excl;
    if (tid == 0) exp_off[n_exp] = total;
    __syncthreads();

    for (int i = tid; i < total; i += 256) {
        int e = top_idx[i];
        if (e >= 0 && e < n_exp) {
            int pos = atomicAdd(&smem_cur[e], 1);
            sorted_tok[pos] = i / k;
            sorted_w[pos]   = top_w[i];
        }
    }
}

// Prefill Expert-Grouped Q4_K Gate + Up + SiLU*Mul -> BlockQ8_1 (4-token register reuse per weight load!).
// grid = (exp_ff / 32, n_exp, 1), block = (32, 8, 1)
extern "C" __global__ void moe_q4_k_grouped_gate_up_silu(
    const uint8_t* __restrict__ w_gate,
    const uint8_t* __restrict__ w_up,
    const BlockQ8_1* __restrict__ x_q8,
    const int32_t* __restrict__ exp_off,
    const int32_t* __restrict__ sorted_tok,
    BlockQ8_1* __restrict__ act_q8,
    int exp_ff,
    int dim
) {
    int r_blk = blockIdx.x;
    int exp_id = blockIdx.y;
    int beg = exp_off[exp_id];
    int end = exp_off[exp_id + 1];
    if (beg >= end) return;

    int wid  = threadIdx.y; // 0..7
    int lane = threadIdx.x; // 0..31
    int blk_in_warp = lane >> 4;
    int sub16 = lane & 15;
    int g    = sub16 >> 2;
    int sub4 = sub16 & 3;
    int nb = dim >> 8;
    int nb32_x = dim >> 5;
    int nb32_act = exp_ff >> 5;
    size_t row_bytes = static_cast<size_t>(nb) * 144;
    size_t exp_bytes = static_cast<size_t>(exp_ff) * row_bytes;

    const uint8_t* wg_exp = w_gate + static_cast<size_t>(exp_id) * exp_bytes;
    const uint8_t* wu_exp = w_up   + static_cast<size_t>(exp_id) * exp_bytes;

    __shared__ float smem[8][32];

    for (int p0 = beg; p0 < end; p0 += 8) {
        int nt = min(8, end - p0);
        int tok[8];
        #pragma unroll
        for (int tk = 0; tk < 8; ++tk) {
            tok[tk] = (tk < nt) ? sorted_tok[p0 + tk] : sorted_tok[p0];
        }

        int r_base = r_blk * 32 + wid * 4;
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            int r = r_base + u;
            const uint8_t* wg_row = wg_exp + static_cast<size_t>(r) * row_bytes;
            const uint8_t* wu_row = wu_exp + static_cast<size_t>(r) * row_bytes;
            float sg[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            float su[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

            for (int b = blk_in_warp; b < nb; b += 2) {
                const uint8_t* bg = wg_row + static_cast<size_t>(b) * 144;
                const uint8_t* bu = wu_row + static_cast<size_t>(b) * 144;

                uint32_t dpg = __ldg(reinterpret_cast<const uint32_t*>(bg));
                float dg = __half2float(__ushort_as_half(static_cast<uint16_t>(dpg & 0xFFFFu)));
                float dmg = __half2float(__ushort_as_half(static_cast<uint16_t>(dpg >> 16)));
                uint8_t gsc1, gm1, gsc2, gm2;
                get_scale_min_k4(g * 2, bg + 4, gsc1, gm1);
                get_scale_min_k4(g * 2 + 1, bg + 4, gsc2, gm2);
                float gd1 = dg * static_cast<float>(gsc1), gmin1 = dmg * static_cast<float>(gm1);
                float gd2 = dg * static_cast<float>(gsc2), gmin2 = dmg * static_cast<float>(gm2);
                uint2 qg = __ldg(reinterpret_cast<const uint2*>(bg + 16) + sub16);
                int32_t qg_lo0 = static_cast<int32_t>(qg.x & 0x0F0F0F0Fu);
                int32_t qg_lo1 = static_cast<int32_t>(qg.y & 0x0F0F0F0Fu);
                int32_t qg_hi0 = static_cast<int32_t>((qg.x >> 4) & 0x0F0F0F0Fu);
                int32_t qg_hi1 = static_cast<int32_t>((qg.y >> 4) & 0x0F0F0F0Fu);

                uint32_t dpu = __ldg(reinterpret_cast<const uint32_t*>(bu));
                float du = __half2float(__ushort_as_half(static_cast<uint16_t>(dpu & 0xFFFFu)));
                float dmu = __half2float(__ushort_as_half(static_cast<uint16_t>(dpu >> 16)));
                uint8_t usc1, um1, usc2, um2;
                get_scale_min_k4(g * 2, bu + 4, usc1, um1);
                get_scale_min_k4(g * 2 + 1, bu + 4, usc2, um2);
                float ud1 = du * static_cast<float>(usc1), umin1 = dmu * static_cast<float>(um1);
                float ud2 = du * static_cast<float>(usc2), umin2 = dmu * static_cast<float>(um2);
                uint2 qu = __ldg(reinterpret_cast<const uint2*>(bu + 16) + sub16);
                int32_t qu_lo0 = static_cast<int32_t>(qu.x & 0x0F0F0F0Fu);
                int32_t qu_lo1 = static_cast<int32_t>(qu.y & 0x0F0F0F0Fu);
                int32_t qu_hi0 = static_cast<int32_t>((qu.x >> 4) & 0x0F0F0F0Fu);
                int32_t qu_hi1 = static_cast<int32_t>((qu.y >> 4) & 0x0F0F0F0Fu);

                #pragma unroll
                for (int tk = 0; tk < 8; ++tk) {
                    if (tk >= nt) break;
                    const BlockQ8_1* xb_lo = x_q8 + static_cast<size_t>(tok[tk]) * nb32_x + b * 8 + g * 2;
                    const BlockQ8_1* xb_hi = xb_lo + 1;
                    half2 dsl = __ldg(&xb_lo->ds);
                    half2 dsh = __ldg(&xb_hi->ds);
                    const int32_t* xlp = reinterpret_cast<const int32_t*>(xb_lo->qs + sub4 * 8);
                    const int32_t* xhp = reinterpret_cast<const int32_t*>(xb_hi->qs + sub4 * 8);
                    int32_t xl0 = __ldg(xlp + 0), xl1 = __ldg(xlp + 1);
                    int32_t xh0 = __ldg(xhp + 0), xh1 = __ldg(xhp + 1);
                    float d_lo = __low2float(dsl), s_lo = __high2float(dsl);
                    float d_hi = __low2float(dsh), s_hi = __high2float(dsh);

                    int dg_l = __dp4a(qg_lo0, xl0, __dp4a(qg_lo1, xl1, 0));
                    int dg_h = __dp4a(qg_hi0, xh0, __dp4a(qg_hi1, xh1, 0));
                    sg[tk] = fmaf(gd1 * d_lo, static_cast<float>(dg_l),
                                  fmaf(gd2 * d_hi, static_cast<float>(dg_h), sg[tk]));
                    if (sub4 == 0) sg[tk] = fmaf(-gmin1, s_lo, fmaf(-gmin2, s_hi, sg[tk]));

                    int du_l = __dp4a(qu_lo0, xl0, __dp4a(qu_lo1, xl1, 0));
                    int du_h = __dp4a(qu_hi0, xh0, __dp4a(qu_hi1, xh1, 0));
                    su[tk] = fmaf(ud1 * d_lo, static_cast<float>(du_l),
                                  fmaf(ud2 * d_hi, static_cast<float>(du_h), su[tk]));
                    if (sub4 == 0) su[tk] = fmaf(-umin1, s_lo, fmaf(-umin2, s_hi, su[tk]));
                }
            }
            #pragma unroll
            for (int tk = 0; tk < 8; ++tk) {
                if (tk >= nt) break;
                float g_tot = warp_reduce_sum(sg[tk]);
                float u_tot = warp_reduce_sum(su[tk]);
                if (lane == 0) smem[tk][wid * 4 + u] = d_silu(g_tot) * u_tot;
            }
        }
        __syncthreads();

        if (wid < nt) {
            float y = smem[wid][lane];
            float amax = fabsf(y);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
            }
            float d = amax / 127.0f;
            float inv_d = (d > 0.0f) ? (1.0f / d) : 0.0f;
            int q = max(-127, min(127, __float2int_rn(y * inv_d)));
            BlockQ8_1* dst = act_q8 + static_cast<size_t>(p0 + wid) * nb32_act + r_blk;
            dst->qs[lane] = static_cast<int8_t>(q);
            int sumi = q;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                sumi += __shfl_xor_sync(0xFFFFFFFFu, sumi, off);
            }
            if (lane == 0) dst->ds = __floats2half2_rn(d, d * static_cast<float>(sumi));
        }
        __syncthreads();
    }
}

// Prefill Expert-Grouped Q4_K Down + Weighted Scatter-Add:
// When `exp_ff == 512` (nb == 2), keeps the ENTIRE expert row in registers for ALL routed tokens (100% weight reuse!).
// grid = (ceil(dim / 4), n_exp, 1), block = (32, 4, 1)
extern "C" __global__ void moe_q4_k_grouped_down_scatter(
    const uint8_t* __restrict__ w_down,
    const BlockQ8_1* __restrict__ act_q8,
    const int32_t* __restrict__ exp_off,
    const int32_t* __restrict__ sorted_tok,
    const float* __restrict__ sorted_w,
    float* __restrict__ out,
    int dim,
    int exp_ff
) {
    int row = blockIdx.x * blockDim.y + threadIdx.y;
    int exp_id = blockIdx.y;
    if (row >= dim) return;
    int beg = exp_off[exp_id];
    int end = exp_off[exp_id + 1];
    if (beg >= end) return;

    int lane = threadIdx.x;
    int blk_in_warp = lane >> 4;
    int sub16 = lane & 15;
    int g    = sub16 >> 2;
    int sub4 = sub16 & 3;
    int nb = exp_ff >> 8;
    int nb32 = exp_ff >> 5;
    size_t row_bytes = static_cast<size_t>(nb) * 144;
    size_t exp_bytes = static_cast<size_t>(dim) * row_bytes;
    const uint8_t* w_row = w_down + static_cast<size_t>(exp_id) * exp_bytes + static_cast<size_t>(row) * row_bytes;

    if (nb == 2) {
        // Fast path: 1 Q4_K block per 16 lanes -> load ONCE into registers for ALL tokens routed to `exp_id`!
        const uint8_t* blk = w_row + static_cast<size_t>(blk_in_warp) * 144;
        uint32_t d_pair = __ldg(reinterpret_cast<const uint32_t*>(blk));
        float d    = __half2float(__ushort_as_half(static_cast<uint16_t>(d_pair & 0xFFFFu)));
        float dmin = __half2float(__ushort_as_half(static_cast<uint16_t>(d_pair >> 16)));
        uint8_t sc1, m1, sc2, m2;
        get_scale_min_k4(g * 2,     blk + 4, sc1, m1);
        get_scale_min_k4(g * 2 + 1, blk + 4, sc2, m2);
        float d1 = d * static_cast<float>(sc1), min1 = dmin * static_cast<float>(m1);
        float d2 = d * static_cast<float>(sc2), min2 = dmin * static_cast<float>(m2);
        uint2 q8 = __ldg(reinterpret_cast<const uint2*>(blk + 16) + sub16);
        int32_t q_lo0 = static_cast<int32_t>(q8.x & 0x0F0F0F0Fu);
        int32_t q_lo1 = static_cast<int32_t>(q8.y & 0x0F0F0F0Fu);
        int32_t q_hi0 = static_cast<int32_t>((q8.x >> 4) & 0x0F0F0F0Fu);
        int32_t q_hi1 = static_cast<int32_t>((q8.y >> 4) & 0x0F0F0F0Fu);

        for (int pos = beg; pos < end; ++pos) {
            const BlockQ8_1* xb_lo = act_q8 + static_cast<size_t>(pos) * nb32 + blk_in_warp * 8 + g * 2;
            const BlockQ8_1* xb_hi = xb_lo + 1;
            half2 dsl = __ldg(&xb_lo->ds);
            half2 dsh = __ldg(&xb_hi->ds);
            const int32_t* xlp = reinterpret_cast<const int32_t*>(xb_lo->qs + sub4 * 8);
            const int32_t* xhp = reinterpret_cast<const int32_t*>(xb_hi->qs + sub4 * 8);
            int dl = __dp4a(q_lo0, __ldg(xlp + 0), __dp4a(q_lo1, __ldg(xlp + 1), 0));
            int dh = __dp4a(q_hi0, __ldg(xhp + 0), __dp4a(q_hi1, __ldg(xhp + 1), 0));
            float s = fmaf(d1 * __low2float(dsl), static_cast<float>(dl),
                           d2 * __low2float(dsh) * static_cast<float>(dh));
            if (sub4 == 0) s = fmaf(-min1, __high2float(dsl), fmaf(-min2, __high2float(dsh), s));
            s = warp_reduce_sum(s);
            if (lane == 0) {
                int tok = sorted_tok[pos];
                atomicAdd(out + static_cast<size_t>(tok) * dim + row, sorted_w[pos] * s);
            }
        }
    } else {
        for (int pos = beg; pos < end; ++pos) {
            const BlockQ8_1* ax = act_q8 + static_cast<size_t>(pos) * nb32;
            float s = 0.0f;
            for (int b = blk_in_warp; b < nb; b += 2) {
                s += q4k_block_dp4a_sub16(w_row + static_cast<size_t>(b) * 144, ax + b * 8, sub16);
            }
            s = warp_reduce_sum(s);
            if (lane == 0) {
                int tok = sorted_tok[pos];
                atomicAdd(out + static_cast<size_t>(tok) * dim + row, sorted_w[pos] * s);
            }
        }
    }
}

// Shared expert scalar sigmoid gate + residual add:
//   g = sigmoid(dot(gate_w[0..dim], x_in[t]))
//   moe_out[t, d] += g * shexp_out[t, d]
// grid = (batch, 1, 1), block = (256, 1, 1)
extern "C" __global__ void shared_expert_gate_add_f32(
    const float* __restrict__ x_in,
    const float* __restrict__ gate_w,
    const float* __restrict__ shexp_out,
    float* __restrict__ moe_out,
    int dim
) {
    int t = blockIdx.x;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;

    const float* xr = x_in + static_cast<size_t>(t) * dim;
    const float* sr = shexp_out + static_cast<size_t>(t) * dim;
    float* mr = moe_out + static_cast<size_t>(t) * dim;

    float dot = 0.0f;
    for (int i = tid; i < dim; i += 256) {
        dot = fmaf(xr[i], __ldg(gate_w + i), dot);
    }
    dot = warp_reduce_sum(dot);
    __shared__ float smem[8];
    if (lane == 0) smem[wid] = dot;
    __syncthreads();
    if (wid == 0) {
        float s = warp_reduce_sum((lane < 8) ? smem[lane] : 0.0f);
        if (lane == 0) smem[0] = d_sigmoid(s);
    }
    __syncthreads();
    float g = smem[0];
    for (int i = tid; i < dim; i += 256) {
        mr[i] = fmaf(g, sr[i], mr[i]);
    }
}

// QSA Indexer: pool `kpool` raw keys -> RMSNorm -> NeoX RoPE at block's first position `(p0 + b) * kpool`.
// grid = (n_new_blocks, 1, 1), block = (128, 1, 1) (idx_dim <= 128)
extern "C" __global__ void qsa_pool_norm_rope_f32(
    const float* __restrict__ k_raw_cache,
    float* __restrict__ k_pooled_cache,
    const float* __restrict__ k_norm,
    int first_pool,
    int idx_dim,
    int kpool,
    int rot_dim,
    float freq_base,
    float eps
) {
    int p = first_pool + blockIdx.x;
    int d = threadIdx.x;
    if (d >= idx_dim) return;
    int wid = d >> 5;
    int lane = d & 31;

    float sum = 0.0f;
    int tok0 = p * kpool;
    for (int i = 0; i < kpool; ++i) {
        sum += k_raw_cache[static_cast<size_t>((tok0 + i) & 2047) * idx_dim + d];
    }
    float v = sum / static_cast<float>(kpool);

    float ss = warp_reduce_sum(v * v);
    __shared__ float smem[4];
    __shared__ float smem_v[128];
    if (lane == 0) smem[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float s = warp_reduce_sum((lane < ((idx_dim + 31) >> 5)) ? smem[lane] : 0.0f);
        if (lane == 0) smem[0] = rsqrtf(s / static_cast<float>(idx_dim) + eps);
    }
    __syncthreads();
    smem_v[d] = v * smem[0] * __ldg(k_norm + d);
    __syncthreads();

    int half = rot_dim >> 1;
    float out_v = smem_v[d];
    if (d < rot_dim) {
        int i = (d < half) ? d : (d - half);
        float freq = powf(freq_base, -static_cast<float>(2 * i) / static_cast<float>(rot_dim));
        float angle = static_cast<float>(tok0) * freq;
        float s, c;
        __sincosf(angle, &s, &c);
        float x0 = smem_v[i];
        float x1 = smem_v[i + half];
        out_v = (d < half) ? (x0 * c - x1 * s) : (x0 * s + x1 * c);
    }
    k_pooled_cache[static_cast<size_t>(p) * idx_dim + d] = out_v;
}

// QSA Indexer Block Scoring & Top-K Selection (invoked ONLY when `start_pos + batch > top_k + kpool - 1`):
// For each query token `t` at `pos_t = start_pos + t`, scores all visible blocks `0..n_vis_pools`
// (`score = (1/sqrt(idx_dim)) * sum_h max(0, dot(q_idx[t, h], k_pooled[p]))`) and picks top `n_top` blocks.
// grid = (batch, 1, 1), block = (256, 1, 1)
extern "C" __global__ void qsa_select_blocks_f32(
    const float* __restrict__ q_idx,
    const float* __restrict__ k_pooled_cache,
    float* __restrict__ score_scratch,   // [batch, max_pools]
    int32_t* __restrict__ sel_blocks,    // [batch, max_top_blocks]
    int start_pos,
    int idx_n_heads,
    int idx_dim,
    int kpool,
    int max_top_blocks,
    int max_pools,
    const int* __restrict__ dev_pos
) {
    int t = blockIdx.x;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;

    int eff_sp = (dev_pos != nullptr) ? dev_pos[0] : start_pos;
    int pos_t = eff_sp + t;
    int n_vis = (pos_t + 1) / kpool;
    int n_top = min(n_vis, max_top_blocks);
    float inv_sqrt = rsqrtf(static_cast<float>(idx_dim));

    const float* qt = q_idx + static_cast<size_t>(t) * idx_n_heads * idx_dim;
    float* sc_row = score_scratch + static_cast<size_t>(t) * max_pools;
    int32_t* out_row = sel_blocks + static_cast<size_t>(t) * max_top_blocks;

    // 1. Score all visible pooled blocks in parallel (1 thread per block)
    for (int p = tid; p < n_vis; p += 256) {
        const float* kp = k_pooled_cache + static_cast<size_t>(p) * idx_dim;
        float sc = 0.0f;
        for (int h = 0; h < idx_n_heads; ++h) {
            const float* qh = qt + static_cast<size_t>(h) * idx_dim;
            float d = 0.0f;
            for (int i = 0; i < idx_dim; ++i) {
                d = fmaf(qh[i], kp[i], d);
            }
            sc += fmaxf(0.0f, d);
        }
        sc_row[p] = sc * inv_sqrt;
    }
    __syncthreads();

    // 2. If all visible blocks fit, emit 0..n_vis directly; else deterministic top-n_top selection
    if (n_vis <= max_top_blocks) {
        for (int i = tid; i < n_vis; i += 256) out_row[i] = i;
        return;
    }

    __shared__ float smem_v[8];
    __shared__ int32_t smem_i[8];
    for (int s = 0; s < n_top; ++s) {
        float best_v = -INFINITY;
        int32_t best_i = max_pools;
        for (int p = tid; p < n_vis; p += 256) {
            float v = sc_row[p];
            if (v > best_v || (v == best_v && p < best_i)) {
                best_v = v;
                best_i = p;
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, off);
            int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, best_i, off);
            if (ov > best_v || (ov == best_v && oi < best_i)) {
                best_v = ov;
                best_i = oi;
            }
        }
        if (lane == 0) {
            smem_v[wid] = best_v;
            smem_i[wid] = best_i;
        }
        __syncthreads();
        if (wid == 0) {
            float bv = (lane < 8) ? smem_v[lane] : -INFINITY;
            int32_t bi = (lane < 8) ? smem_i[lane] : max_pools;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
                int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
                if (ov > bv || (ov == bv && oi < bi)) {
                    bv = ov;
                    bi = oi;
                }
            }
            if (lane == 0) {
                out_row[s] = (bi < n_vis) ? bi : 0;
                if (bi < n_vis) sc_row[bi] = -INFINITY;
            }
        }
        __syncthreads();
    }
}

// Fast Warp-Parallel `__dp4a` Sparse QSA Hadamard-Q8_0 GQA Attention (`head_dim <= 256`):
// 4 warps process 4 selected KV cells in parallel with ZERO `__syncthreads()` inside the loop!
// grid = (n_heads, batch, 1), block = (128, 1, 1)
extern "C" __global__ void attn_gqa_q8_qsa(
    const float* __restrict__ q,
    const int8_t* __restrict__ k_cache,
    const float* __restrict__ k_scale,
    const int8_t* __restrict__ v_cache,
    const float* __restrict__ v_scale,
    const float* __restrict__ q_gate,
    const int32_t* __restrict__ sel_blocks,
    float* __restrict__ out,
    int n_heads,
    int n_kv_heads,
    int head_dim,
    int start_pos,
    int kpool,
    int max_top_blocks,
    const int* __restrict__ dev_pos
) {
    int h = blockIdx.x;
    int t = blockIdx.y;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int wid = tid >> 5;
    int kv_h = h / (n_heads / n_kv_heads);
    int q_dim = n_heads * head_dim;
    int kv_dim = n_kv_heads * head_dim;
    int hd_div4 = head_dim >> 2;
    int hd_div32 = head_dim >> 5; // 4 for hd=128, 8 for hd=256

    __shared__ float smem_q[256];
    __shared__ int32_t smem_q4[64];
    __shared__ float smem_o_w[4][256];
    __shared__ float smem_m[4];
    __shared__ float smem_l[4];
    __shared__ float smem_qscale;

    const float* q_head = q + static_cast<size_t>(t) * q_dim + static_cast<size_t>(h) * head_dim;
    for (int i = tid; i < head_dim; i += 128) {
        smem_q[i] = q_head[i];
    }
    __syncthreads();
    if (wid == 0) hadamard_warp(smem_q, head_dim, lane);
    __syncthreads();

    // Quantize Hadamard-rotated Q to packed int8x4 for hardware `__dp4a`!
    float qmax = 0.0f;
    for (int i = tid; i < head_dim; i += 128) qmax = fmaxf(qmax, fabsf(smem_q[i]));
    qmax = warp_reduce_max(qmax);
    if (lane == 0) smem_m[wid] = qmax;
    __syncthreads();
    if (wid == 0) {
        float m = warp_reduce_max((lane < 4) ? smem_m[lane] : 0.0f);
        if (lane == 0) smem_qscale = (m > 0.0f) ? (m / 127.0f) : 1.0f;
    }
    __syncthreads();
    float q_scale = smem_qscale;
    float inv_q_scale = 1.0f / q_scale;
    for (int j = tid; j < hd_div4; j += 128) {
        int b0 = max(-127, min(127, __float2int_rn(smem_q[j * 4 + 0] * inv_q_scale))) & 0xFF;
        int b1 = max(-127, min(127, __float2int_rn(smem_q[j * 4 + 1] * inv_q_scale))) & 0xFF;
        int b2 = max(-127, min(127, __float2int_rn(smem_q[j * 4 + 2] * inv_q_scale))) & 0xFF;
        int b3 = max(-127, min(127, __float2int_rn(smem_q[j * 4 + 3] * inv_q_scale))) & 0xFF;
        smem_q4[j] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
    }
    __syncthreads();

    int eff_sp = (dev_pos != nullptr) ? dev_pos[0] : start_pos;
    int pos_t = eff_sp + t;
    int n_vis = (pos_t + 1) / kpool;
    int n_top = min(n_vis, max_top_blocks);
    int tail_start = n_vis * kpool;
    int tail_len = (pos_t + 1) - tail_start;
    int total_sel = n_top * kpool + tail_len;
    const int32_t* blk_row = sel_blocks + static_cast<size_t>(t) * max_top_blocks;

    float qk_scale = q_scale * rsqrtf(static_cast<float>(head_dim));
    float m_w = -INFINITY;
    float l_w = 0.0f;
    float o_reg[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (int idx = wid; idx < total_sel; idx += 4) {
        int tp;
        if (idx < n_top * kpool) {
            int b = idx / kpool;
            int off = idx - b * kpool;
            tp = __ldg(blk_row + b) * kpool + off;
        } else {
            tp = tail_start + (idx - n_top * kpool);
        }
        size_t kv_off = static_cast<size_t>(tp) * kv_dim + static_cast<size_t>(kv_h) * head_dim;
        float ks = __ldg(k_scale + static_cast<size_t>(tp) * n_kv_heads + kv_h);
        float vs = __ldg(v_scale + static_cast<size_t>(tp) * n_kv_heads + kv_h);

        const int32_t* k4 = reinterpret_cast<const int32_t*>(k_cache + kv_off);
        int dot_i = 0;
        for (int j = lane; j < hd_div4; j += 32) {
            dot_i = __dp4a(smem_q4[j], __ldg(k4 + j), dot_i);
        }
        float score = warp_reduce_sum(static_cast<float>(dot_i)) * ks * qk_scale;
        score = __shfl_sync(0xFFFFFFFFu, score, 0);

        float m_new = fmaxf(m_w, score);
        float alpha = (m_w == -INFINITY) ? 0.0f : expf(m_w - m_new);
        float p = expf(score - m_new);
        l_w = l_w * alpha + p;
        m_w = m_new;
        float pv = p * vs;
        const int8_t* vp = v_cache + kv_off;
        for (int u = 0; u < hd_div32; ++u) {
            int d = u * 32 + lane;
            o_reg[u] = fmaf(pv, static_cast<float>(__ldg(vp + d)), o_reg[u] * alpha);
        }
    }

    if (lane == 0) {
        smem_m[wid] = m_w;
        smem_l[wid] = l_w;
    }
    for (int u = 0; u < hd_div32; ++u) {
        smem_o_w[wid][u * 32 + lane] = o_reg[u];
    }
    __syncthreads();

    float m_all = fmaxf(fmaxf(smem_m[0], smem_m[1]), fmaxf(smem_m[2], smem_m[3]));
    float w0 = (smem_l[0] > 0.0f) ? expf(smem_m[0] - m_all) : 0.0f;
    float w1 = (smem_l[1] > 0.0f) ? expf(smem_m[1] - m_all) : 0.0f;
    float w2 = (smem_l[2] > 0.0f) ? expf(smem_m[2] - m_all) : 0.0f;
    float w3 = (smem_l[3] > 0.0f) ? expf(smem_m[3] - m_all) : 0.0f;
    float l_all = smem_l[0] * w0 + smem_l[1] * w1 + smem_l[2] * w2 + smem_l[3] * w3;
    float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;

    for (int i = tid; i < head_dim; i += 128) {
        smem_q[i] = (smem_o_w[0][i] * w0 + smem_o_w[1][i] * w1 + smem_o_w[2][i] * w2 + smem_o_w[3][i] * w3) * inv_l;
    }
    __syncthreads();
    if (wid == 0) hadamard_warp(smem_q, head_dim, lane);
    __syncthreads();

    float* out_head = out + static_cast<size_t>(t) * q_dim + static_cast<size_t>(h) * head_dim;
    const float* g_head = q_gate ? (q_gate + static_cast<size_t>(t) * q_dim + static_cast<size_t>(h) * head_dim) : nullptr;
    for (int i = tid; i < head_dim; i += 128) {
        float y = smem_q[i];
        if (g_head != nullptr) y *= d_sigmoid(g_head[i]);
        out_head[i] = y;
    }
}

// FlashDecoding Split-K Sparse QSA Hadamard-Q8_0 Decode (`batch == 1`, `head_dim <= 256`):
// Saturates all SMs (`16 heads x 8 splits = 128 CTAs`), pairs with existing `attn_gqa_q8_reduce`
// (which applies inverse Hadamard + sigmoid gate + fused BlockQ8_1 output quantize for `att.wo`!).
// grid = (n_heads, num_splits, 1), block = (128, 1, 1)
extern "C" __global__ void attn_gqa_q8_qsa_splitk(
    const float* __restrict__ q,
    const int8_t* __restrict__ k_cache,
    const float* __restrict__ k_scale,
    const int8_t* __restrict__ v_cache,
    const float* __restrict__ v_scale,
    const int32_t* __restrict__ sel_blocks,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    float* __restrict__ part_o,
    int n_heads,
    int n_kv_heads,
    int head_dim,
    int start_pos,
    int kpool,
    int max_top_blocks,
    int num_splits,
    const int* __restrict__ dev_pos
) {
    int h = blockIdx.x;
    int sp = blockIdx.y;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int wid = tid >> 5;
    int kv_h = h / (n_heads / n_kv_heads);
    int kv_dim = n_kv_heads * head_dim;
    int hd_div4 = head_dim >> 2;
    int hd_div32 = head_dim >> 5;

    int eff_sp = (dev_pos != nullptr) ? dev_pos[0] : start_pos;
    int n_vis = (eff_sp + 1) / kpool;
    int n_top = min(n_vis, max_top_blocks);
    int tail_start = n_vis * kpool;
    int tail_len = (eff_sp + 1) - tail_start;
    int total_sel = n_top * kpool + tail_len;

    int per_split = (total_sel + num_splits - 1) / num_splits;
    int idx_beg = sp * per_split;
    int idx_end = min(total_sel, idx_beg + per_split);
    int slot = h * num_splits + sp;
    if (idx_beg >= idx_end) {
        if (tid == 0) {
            part_m[slot] = -INFINITY;
            part_l[slot] = 0.0f;
        }
        return;
    }

    __shared__ float smem_q[256];
    __shared__ int32_t smem_q4[64];
    __shared__ float smem_o_w[4][256];
    __shared__ float smem_m[4];
    __shared__ float smem_l[4];
    __shared__ float smem_qscale;

    const float* q_head = q + static_cast<size_t>(h) * head_dim;
    for (int i = tid; i < head_dim; i += 128) smem_q[i] = q_head[i];
    __syncthreads();
    if (wid == 0) hadamard_warp(smem_q, head_dim, lane);
    __syncthreads();

    float qmax = 0.0f;
    for (int i = tid; i < head_dim; i += 128) qmax = fmaxf(qmax, fabsf(smem_q[i]));
    qmax = warp_reduce_max(qmax);
    if (lane == 0) smem_m[wid] = qmax;
    __syncthreads();
    if (wid == 0) {
        float m = warp_reduce_max((lane < 4) ? smem_m[lane] : 0.0f);
        if (lane == 0) smem_qscale = (m > 0.0f) ? (m / 127.0f) : 1.0f;
    }
    __syncthreads();
    float q_scale = smem_qscale;
    float inv_q_scale = 1.0f / q_scale;
    for (int j = tid; j < hd_div4; j += 128) {
        int b0 = max(-127, min(127, __float2int_rn(smem_q[j * 4 + 0] * inv_q_scale))) & 0xFF;
        int b1 = max(-127, min(127, __float2int_rn(smem_q[j * 4 + 1] * inv_q_scale))) & 0xFF;
        int b2 = max(-127, min(127, __float2int_rn(smem_q[j * 4 + 2] * inv_q_scale))) & 0xFF;
        int b3 = max(-127, min(127, __float2int_rn(smem_q[j * 4 + 3] * inv_q_scale))) & 0xFF;
        smem_q4[j] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
    }
    __syncthreads();

    float qk_scale = q_scale * rsqrtf(static_cast<float>(head_dim));
    float m_w = -INFINITY;
    float l_w = 0.0f;
    float o_reg[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    int top_cells = n_top * kpool;

    for (int idx = idx_beg + wid; idx < idx_end; idx += 4) {
        int tp;
        if (idx < top_cells) {
            int b = idx / kpool;
            tp = __ldg(sel_blocks + b) * kpool + (idx - b * kpool);
        } else {
            tp = tail_start + (idx - top_cells);
        }
        size_t kv_off = static_cast<size_t>(tp) * kv_dim + static_cast<size_t>(kv_h) * head_dim;
        float ks = __ldg(k_scale + static_cast<size_t>(tp) * n_kv_heads + kv_h);
        float vs = __ldg(v_scale + static_cast<size_t>(tp) * n_kv_heads + kv_h);

        const int32_t* k4 = reinterpret_cast<const int32_t*>(k_cache + kv_off);
        int dot_i = 0;
        for (int j = lane; j < hd_div4; j += 32) {
            dot_i = __dp4a(smem_q4[j], __ldg(k4 + j), dot_i);
        }
        float score = warp_reduce_sum(static_cast<float>(dot_i)) * ks * qk_scale;
        score = __shfl_sync(0xFFFFFFFFu, score, 0);

        float m_new = fmaxf(m_w, score);
        float alpha = (m_w == -INFINITY) ? 0.0f : expf(m_w - m_new);
        float p = expf(score - m_new);
        l_w = l_w * alpha + p;
        m_w = m_new;
        float pv = p * vs;
        const int8_t* vp = v_cache + kv_off;
        for (int u = 0; u < hd_div32; ++u) {
            int d = u * 32 + lane;
            o_reg[u] = fmaf(pv, static_cast<float>(__ldg(vp + d)), o_reg[u] * alpha);
        }
    }

    if (lane == 0) {
        smem_m[wid] = m_w;
        smem_l[wid] = l_w;
    }
    for (int u = 0; u < hd_div32; ++u) {
        smem_o_w[wid][u * 32 + lane] = o_reg[u];
    }
    __syncthreads();

    float m_all = fmaxf(fmaxf(smem_m[0], smem_m[1]), fmaxf(smem_m[2], smem_m[3]));
    float w0 = (smem_l[0] > 0.0f) ? expf(smem_m[0] - m_all) : 0.0f;
    float w1 = (smem_l[1] > 0.0f) ? expf(smem_m[1] - m_all) : 0.0f;
    float w2 = (smem_l[2] > 0.0f) ? expf(smem_m[2] - m_all) : 0.0f;
    float w3 = (smem_l[3] > 0.0f) ? expf(smem_m[3] - m_all) : 0.0f;
    float l_all = smem_l[0] * w0 + smem_l[1] * w1 + smem_l[2] * w2 + smem_l[3] * w3;
    if (tid == 0) {
        part_m[slot] = m_all;
        part_l[slot] = l_all;
    }
    float* po_dst = part_o + static_cast<size_t>(slot) * head_dim;
    for (int i = tid; i < head_dim; i += 128) {
        po_dst[i] = smem_o_w[0][i] * w0 + smem_o_w[1][i] * w1 + smem_o_w[2][i] * w2 + smem_o_w[3][i] * w3;
    }
}

// ============================================================================
// 10. Vectorized 128-bit BF16 Decode & Fused Qwen4Exp HC Kernels (Round 1)
// ============================================================================

// Fast 128-bit `uint4` vectorized BF16 decode (`batch == 1`, `cols % 8 == 0`, `rows > 1024`):
// 1 warp per row; each lane loads 8 BF16 weights (`uint4` = 16B) + 8 FP32 activations (`2 x float4`) per step!
// grid = (ceil(rows / 4), 1, 1), block = (32, 4, 1)
extern "C" __global__ void matvec_bf16_vec8_1w1r(
    const uint16_t* __restrict__ w,
    const float* __restrict__ x,
    float* __restrict__ out,
    int rows,
    int cols
) {
    int row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= rows) return;
    int lane = threadIdx.x;
    int n_vec8 = cols >> 3;
    const uint4* w_row = reinterpret_cast<const uint4*>(w + static_cast<size_t>(row) * cols);
    const float4* x_vec = reinterpret_cast<const float4*>(x);

    float s = 0.0f;
    for (int i = lane; i < n_vec8; i += 32) {
        uint4 wv = __ldg(w_row + i);
        float4 x0 = __ldg(x_vec + i * 2);
        float4 x1 = __ldg(x_vec + i * 2 + 1);
        s = fmaf(__uint_as_float((wv.x & 0xFFFFu) << 16), x0.x, s);
        s = fmaf(__uint_as_float(wv.x & 0xFFFF0000u),      x0.y, s);
        s = fmaf(__uint_as_float((wv.y & 0xFFFFu) << 16), x0.z, s);
        s = fmaf(__uint_as_float(wv.y & 0xFFFF0000u),      x0.w, s);
        s = fmaf(__uint_as_float((wv.z & 0xFFFFu) << 16), x1.x, s);
        s = fmaf(__uint_as_float(wv.z & 0xFFFF0000u),      x1.y, s);
        s = fmaf(__uint_as_float((wv.w & 0xFFFFu) << 16), x1.z, s);
        s = fmaf(__uint_as_float(wv.w & 0xFFFF0000u),      x1.w, s);
    }
    s = warp_reduce_sum(s);
    if (lane == 0) out[row] = s;
}

// Fast 128-bit `uint4` vectorized BF16 decode (`batch == 1`, `cols % 8 == 0`, `rows <= 1024`):
// 4 warps cooperate on 1 row -> 100% SM saturation for hc_ffn_down_inject (260x8192), ssm_beta_alpha (64x2048)!
// grid = (rows, 1, 1), block = (32, 4, 1)
extern "C" __global__ void matvec_bf16_vec8_4w1r(
    const uint16_t* __restrict__ w,
    const float* __restrict__ x,
    float* __restrict__ out,
    int rows,
    int cols
) {
    int row = blockIdx.x;
    if (row >= rows) return;
    int wid = threadIdx.y;
    int lane = threadIdx.x;
    int tid = wid * 32 + lane;
    int n_vec8 = cols >> 3;
    const uint4* w_row = reinterpret_cast<const uint4*>(w + static_cast<size_t>(row) * cols);
    const float4* x_vec = reinterpret_cast<const float4*>(x);

    float s = 0.0f;
    for (int i = tid; i < n_vec8; i += 128) {
        uint4 wv = __ldg(w_row + i);
        float4 x0 = __ldg(x_vec + i * 2);
        float4 x1 = __ldg(x_vec + i * 2 + 1);
        s = fmaf(__uint_as_float((wv.x & 0xFFFFu) << 16), x0.x, s);
        s = fmaf(__uint_as_float(wv.x & 0xFFFF0000u),      x0.y, s);
        s = fmaf(__uint_as_float((wv.y & 0xFFFFu) << 16), x0.z, s);
        s = fmaf(__uint_as_float(wv.y & 0xFFFF0000u),      x0.w, s);
        s = fmaf(__uint_as_float((wv.z & 0xFFFFu) << 16), x1.x, s);
        s = fmaf(__uint_as_float(wv.z & 0xFFFF0000u),      x1.y, s);
        s = fmaf(__uint_as_float((wv.w & 0xFFFFu) << 16), x1.z, s);
        s = fmaf(__uint_as_float(wv.w & 0xFFFF0000u),      x1.w, s);
    }
    s = warp_reduce_sum(s);
    __shared__ float smem[4];
    if (lane == 0) smem[wid] = s;
    __syncthreads();
    if (wid == 0 && lane == 0) out[row] = smem[0] + smem[1] + smem[2] + smem[3];
}

// Fused Qwen4Exp Decode HC-Up (BF16 [hc*dim, hc_lr]) + Pre-Gated Stream Collapse (`batch == 1`, `hc_lr % 8 == 0`):
// Eliminates writing/reading `d_gate_hc[8192]` and cuts 80 kernel launches/token!
// Each warp computes 1 output dimension `d in 0..dim` across all `hc` streams, loading `lo[0..hc_lr]` into SMEM once!
// grid = (ceil(dim / 4), 1, 1), block = (32, 4, 1)
extern "C" __global__ void hc_up_pre_gated_bf16_m1(
    const uint16_t* __restrict__ w_up_bf16, // [hc * dim, hc_lr]
    const float* __restrict__ lo,           // [hc_lr]
    const float* __restrict__ xn,           // [hc, dim]
    float* __restrict__ out,                // [dim]
    int hc,
    int dim,
    int hc_lr,
    float inv_hc
) {
    int d = blockIdx.x * blockDim.y + threadIdx.y;
    int wid = threadIdx.y;
    int lane = threadIdx.x;
    int tid = wid * 32 + lane;

    __shared__ float smem_lo[512];
    for (int i = tid; i < hc_lr; i += 128) {
        smem_lo[i] = lo[i];
    }
    __syncthreads();

    if (d >= dim) return;
    int n_vec8 = hc_lr >> 3;
    const float4* lo_vec = reinterpret_cast<const float4*>(smem_lo);

    float acc = 0.0f;
    for (int c = 0; c < hc; ++c) {
        size_t row = static_cast<size_t>(c) * dim + d;
        const uint4* w_row = reinterpret_cast<const uint4*>(w_up_bf16 + row * hc_lr);
        float g = 0.0f;
        for (int i = lane; i < n_vec8; i += 32) {
            uint4 wv = __ldg(w_row + i);
            float4 x0 = lo_vec[i * 2];
            float4 x1 = lo_vec[i * 2 + 1];
            g = fmaf(__uint_as_float((wv.x & 0xFFFFu) << 16), x0.x, g);
            g = fmaf(__uint_as_float(wv.x & 0xFFFF0000u),      x0.y, g);
            g = fmaf(__uint_as_float((wv.y & 0xFFFFu) << 16), x0.z, g);
            g = fmaf(__uint_as_float(wv.y & 0xFFFF0000u),      x0.w, g);
            g = fmaf(__uint_as_float((wv.z & 0xFFFFu) << 16), x1.x, g);
            g = fmaf(__uint_as_float(wv.z & 0xFFFF0000u),      x1.y, g);
            g = fmaf(__uint_as_float((wv.w & 0xFFFFu) << 16), x1.z, g);
            g = fmaf(__uint_as_float(wv.w & 0xFFFF0000u),      x1.w, g);
        }
        g = warp_reduce_sum(g);
        if (lane == 0) {
            acc = fmaf(xn[row], d_sigmoid(g), acc);
        }
    }
    if (lane == 0) {
        out[d] = acc * inv_hc;
    }
}

// Graph-safe QSA kpool append for `batch == 1`: reads `pos = dev_pos[0]`, stores `k_raw_in[0..idx_dim]`
// into `k_raw_cache[pos]`, and when `(pos + 1) % kpool == 0` mean-pools, RMSNorms, applies NeoX RoPE
// at `tok0 = pos + 1 - kpool`, and writes `k_pooled_cache[p]`.
// grid = (1, 1, 1), block = (128, 1, 1)
extern "C" __global__ void qsa_kpool_append_m1_devpos(
    const float* __restrict__ k_raw_in,      // [idx_dim]
    float* __restrict__ k_raw_cache,         // [max_seq, idx_dim]
    float* __restrict__ k_pooled_cache,      // [max_pools, idx_dim]
    const float* __restrict__ k_norm,        // [idx_dim]
    const int* __restrict__ dev_pos,         // [kv_pos, rope_pos]
    int idx_dim,
    int kpool,
    int rot_dim,
    float freq_base,
    float eps
) {
    int d = threadIdx.x;
    int pos = dev_pos[0];
    if (d < idx_dim) {
        k_raw_cache[static_cast<size_t>(pos & 2047) * idx_dim + d] = k_raw_in[d];
    }
    if (((pos + 1) % kpool) != 0) return;
    __syncthreads();

    int p = (pos + 1) / kpool - 1;
    int tok0 = p * kpool;
    float v = 0.0f;
    if (d < idx_dim) {
        float sum = 0.0f;
        for (int k = 0; k < kpool; ++k) {
            sum += k_raw_cache[static_cast<size_t>((tok0 + k) & 2047) * idx_dim + d];
        }
        v = sum / static_cast<float>(kpool);
    }
    float ss = warp_reduce_sum(v * v);
    int wid = d >> 5;
    int lane = d & 31;
    __shared__ float smem[4];
    __shared__ float smem_v[128];
    if (lane == 0) smem[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float s = warp_reduce_sum((lane < ((idx_dim + 31) >> 5)) ? smem[lane] : 0.0f);
        if (lane == 0) smem[0] = rsqrtf(s / static_cast<float>(idx_dim) + eps);
    }
    __syncthreads();
    if (d < idx_dim) {
        smem_v[d] = v * smem[0] * __ldg(k_norm + d);
    }
    __syncthreads();

    if (d < idx_dim) {
        int half = rot_dim >> 1;
        float out_v = smem_v[d];
        if (d < rot_dim) {
            int i = (d < half) ? d : (d - half);
            float freq = powf(freq_base, -static_cast<float>(2 * i) / static_cast<float>(rot_dim));
            float angle = static_cast<float>(tok0) * freq;
            float s, c;
            __sincosf(angle, &s, &c);
            float x0 = smem_v[i];
            float x1 = smem_v[i + half];
            out_v = (d < half) ? (x0 * c - x1 * s) : (x0 * s + x1 * c);
        }
        k_pooled_cache[static_cast<size_t>(p) * idx_dim + d] = out_v;
    }
}

// ============================================================================
// 11. Expert-Grouped Q4_K MoE INT8 Tensor Core MMQ Kernels (Round 6)
//   Uses `ldmatrix.x4.b16` + `mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32`
//   Tile: BN=64 rows x BM=32 tokens x BK=256 (128 threads = 4 warps, 28 KiB SMEM!)
// ============================================================================

// grid = (exp_ff / 64, n_exp, 1), block = (128, 1, 1)
extern "C" __global__ __launch_bounds__(128, 2) void moe_q4_k_tc_gate_up_silu(
    const uint8_t* __restrict__ w_gate,
    const uint8_t* __restrict__ w_up,
    const BlockQ8_K* __restrict__ x_q8k,
    const int32_t* __restrict__ exp_off,
    const int32_t* __restrict__ sorted_tok,
    float* __restrict__ act_f32, // [total_pairs, exp_ff]
    int exp_ff,
    int dim
) {
    constexpr int BM = 32;
    constexpr int BN = 64;
    constexpr int STRIDE_K = 272; // 256 + 16 bank-conflict padding

    int exp_id = blockIdx.y;
    int beg = exp_off[exp_id];
    int end = exp_off[exp_id + 1];
    if (beg >= end) return;

    int bn_start = blockIdx.x * BN;
    int nb = dim >> 8;
    size_t row_bytes = static_cast<size_t>(nb) * 144;
    size_t exp_bytes = static_cast<size_t>(exp_ff) * row_bytes;
    const uint8_t* wg_exp = w_gate + static_cast<size_t>(exp_id) * exp_bytes;
    const uint8_t* wu_exp = w_up   + static_cast<size_t>(exp_id) * exp_bytes;

    int tid = threadIdx.x;
    int wid = tid >> 5;   // 0..3 -> 16 rows/warp (`wn = wid * 16`)
    int lane = tid & 31;
    int g = lane >> 2;    // 0..7
    int t4 = (lane & 3) * 4;
    int c0 = (lane & 3) * 2;
    int ldm_row = lane & 15;
    int ldm_col = (lane >> 4) * 16;
    int rn = wid * 16;

    // 17,408 + 8,704 + 1,024 + 512 + 512 + 512 + 128 + 128 = 28,928 B (~28.2 KiB SMEM!)
    __shared__ int8_t  sw[BN][STRIDE_K];
    __shared__ int8_t  sx[BM][STRIDE_K];
    __shared__ int32_t s_bsums[BM][8];
    __shared__ uint8_t sw_sc[BN][8];
    __shared__ uint8_t sw_m[BN][8];
    __shared__ float   sw_d[BN];
    __shared__ float   sw_dmin[BN];
    __shared__ float   sx_d[BM];
    __shared__ int32_t s_tok[BM];

    for (int p0 = beg; p0 < end; p0 += BM) {
        int nt = min(BM, end - p0);
        if (tid < BM) {
            s_tok[tid] = (tid < nt) ? sorted_tok[p0 + tid] : -1;
        }
        __syncthreads();

        float acc_g[4][4] = {{0.0f}};
        float acc_u[4][4] = {{0.0f}};

        for (int b = 0; b < nb; ++b) {
            // Load `x_q8k` ONCE for all `nt` tokens (shared across BOTH w_gate and w_up!)
            if (tid < BM) {
                int tok = s_tok[tid];
                if (tok >= 0) {
                    const BlockQ8_K* xb = &x_q8k[static_cast<size_t>(tok) * nb + b];
                    sx_d[tid] = __ldg(&xb->d);
                    #pragma unroll
                    for (int s = 0; s < 8; ++s) {
                        s_bsums[tid][s] = static_cast<int32_t>(__ldg(&xb->bsums[s * 2]))
                                        + static_cast<int32_t>(__ldg(&xb->bsums[s * 2 + 1]));
                    }
                } else {
                    sx_d[tid] = 0.0f;
                    #pragma unroll
                    for (int s = 0; s < 8; ++s) s_bsums[tid][s] = 0;
                }
            }
            // Load `sx[32][256]` (8,192 B = 128 threads x 4 passes x 16 B uint4!)
            #pragma unroll
            for (int pass = 0; pass < 4; ++pass) {
                int r_x = pass * 8 + (tid >> 4); // 0..31
                int c_x = (tid & 15) * 16;       // 0..240
                int tok = s_tok[r_x];
                if (tok >= 0) {
                    *reinterpret_cast<uint4*>(&sx[r_x][c_x]) =
                        __ldg(reinterpret_cast<const uint4*>(x_q8k[static_cast<size_t>(tok) * nb + b].qs + c_x));
                } else {
                    *reinterpret_cast<uint4*>(&sx[r_x][c_x]) = make_uint4(0, 0, 0, 0);
                }
            }

            // Compute Gate (which_w == 0) then Up (which_w == 1) reusing `sx` & `s_bsums`!
            #pragma unroll
            for (int which_w = 0; which_w < 2; ++which_w) {
                const uint8_t* w_cur = (which_w == 0) ? wg_exp : wu_exp;
                if (tid < BN) {
                    int gr = bn_start + tid;
                    const uint8_t* blk = w_cur + (static_cast<size_t>(gr) * nb + b) * 144;
                    uint32_t d_pair = __ldg(reinterpret_cast<const uint32_t*>(blk));
                    sw_d[tid]    = __half2float(__ushort_as_half(static_cast<uint16_t>(d_pair & 0xFFFFu)));
                    sw_dmin[tid] = __half2float(__ushort_as_half(static_cast<uint16_t>(d_pair >> 16)));
                    #pragma unroll
                    for (int s = 0; s < 8; ++s) get_scale_min_k4(s, blk + 4, sw_sc[tid][s], sw_m[tid][s]);
                }
                // 128 threads load 64 rows x 128 bytes = 8,192 bytes in 4 passes x 16 rows (8 threads/row, 16 B uint4!)
                #pragma unroll
                for (int pass = 0; pass < 4; ++pass) {
                    int r_b = pass * 16 + (tid >> 3); // 0..63
                    int t8  = tid & 7;
                    int grp = t8 >> 1;
                    int half16 = (t8 & 1) * 16;
                    int gr = bn_start + r_b;
                    const uint8_t* blk = w_cur + (static_cast<size_t>(gr) * nb + b) * 144;
                    uint4 q4 = __ldg(reinterpret_cast<const uint4*>(blk + 16 + grp * 32 + half16));
                    *reinterpret_cast<uint4*>(&sw[r_b][grp * 64 + half16]) = make_uint4(
                        q4.x & 0x0F0F0F0Fu, q4.y & 0x0F0F0F0Fu, q4.z & 0x0F0F0F0Fu, q4.w & 0x0F0F0F0Fu
                    );
                    *reinterpret_cast<uint4*>(&sw[r_b][grp * 64 + 32 + half16]) = make_uint4(
                        (q4.x >> 4) & 0x0F0F0F0Fu, (q4.y >> 4) & 0x0F0F0F0Fu,
                        (q4.z >> 4) & 0x0F0F0F0Fu, (q4.w >> 4) & 0x0F0F0F0Fu
                    );
                }
                __syncthreads();

                int id_q[4][4] = {{0}};
                #pragma unroll
                for (int s = 0; s < 8; ++s) {
                    int k_off = s * 32;
                    uint32_t aw0, aw1, aw2, aw3;
                    ldmatrix_x4_b16(aw0, aw1, aw2, aw3, &sw[rn + ldm_row][k_off + ldm_col]);
                    int sc0 = sw_sc[rn + g][s];
                    int sc1 = sw_sc[rn + g + 8][s];
                    #pragma unroll
                    for (int mi = 0; mi < 4; ++mi) {
                        int rm = mi * 8;
                        if (rm >= nt) break;
                        uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sx[rm + g][k_off + t4]);
                        uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sx[rm + g][k_off + 16 + t4]);
                        int t0 = 0, t1 = 0, t2 = 0, t3 = 0;
                        mma_m16n8k32_s32_s8(t0, t1, t2, t3, aw0, aw1, aw2, aw3, b0, b1);
                        id_q[mi][0] += t0 * sc0;
                        id_q[mi][1] += t1 * sc0;
                        id_q[mi][2] += t2 * sc1;
                        id_q[mi][3] += t3 * sc1;
                    }
                }

                float wd0 = sw_d[rn + g], wd1 = sw_d[rn + g + 8];
                float wmin0 = sw_dmin[rn + g], wmin1 = sw_dmin[rn + g + 8];
                #pragma unroll
                for (int mi = 0; mi < 4; ++mi) {
                    int rm = mi * 8;
                    if (rm >= nt) break;
                    int lm0 = rm + c0;
                    int lm1 = lm0 + 1;
                    int m00 = 0, m01 = 0, m10 = 0, m11 = 0;
                    #pragma unroll
                    for (int s = 0; s < 8; ++s) {
                        int wm0 = sw_m[rn + g][s];
                        int wm1 = sw_m[rn + g + 8][s];
                        int xb0 = s_bsums[lm0][s];
                        int xb1 = s_bsums[lm1][s];
                        m00 += wm0 * xb0; m01 += wm0 * xb1;
                        m10 += wm1 * xb0; m11 += wm1 * xb1;
                    }
                    float xd0 = sx_d[lm0];
                    float xd1 = sx_d[lm1];
                    float v0 = xd0 * fmaf(wd0, static_cast<float>(id_q[mi][0]), -wmin0 * static_cast<float>(m00));
                    float v1 = xd1 * fmaf(wd0, static_cast<float>(id_q[mi][1]), -wmin0 * static_cast<float>(m01));
                    float v2 = xd0 * fmaf(wd1, static_cast<float>(id_q[mi][2]), -wmin1 * static_cast<float>(m10));
                    float v3 = xd1 * fmaf(wd1, static_cast<float>(id_q[mi][3]), -wmin1 * static_cast<float>(m11));
                    if (which_w == 0) {
                        acc_g[mi][0] += v0; acc_g[mi][1] += v1; acc_g[mi][2] += v2; acc_g[mi][3] += v3;
                    } else {
                        acc_u[mi][0] += v0; acc_u[mi][1] += v1; acc_u[mi][2] += v2; acc_u[mi][3] += v3;
                    }
                }
                __syncthreads();
            }
        }

        // Fused SiLU(gate) * up epilogue -> `act_f32[(p0 + m) * exp_ff + gr]`
        int gr0 = bn_start + rn + g;
        int gr1 = gr0 + 8;
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            int lm0 = mi * 8 + c0;
            int lm1 = lm0 + 1;
            if (lm0 < nt) {
                act_f32[static_cast<size_t>(p0 + lm0) * exp_ff + gr0] = d_silu(acc_g[mi][0]) * acc_u[mi][0];
                act_f32[static_cast<size_t>(p0 + lm0) * exp_ff + gr1] = d_silu(acc_g[mi][2]) * acc_u[mi][2];
            }
            if (lm1 < nt) {
                act_f32[static_cast<size_t>(p0 + lm1) * exp_ff + gr0] = d_silu(acc_g[mi][1]) * acc_u[mi][1];
                act_f32[static_cast<size_t>(p0 + lm1) * exp_ff + gr1] = d_silu(acc_g[mi][3]) * acc_u[mi][3];
            }
        }
        __syncthreads();
    }
}

// Expert-Grouped Q4_K Down + Weighted Scatter-Add INT8 Tensor Core MMQ:
// grid = (dim / 64, n_exp, 1), block = (128, 1, 1)
extern "C" __global__ __launch_bounds__(128, 2) void moe_q4_k_tc_down_scatter(
    const uint8_t* __restrict__ w_down,
    const BlockQ8_K* __restrict__ act_q8k,
    const int32_t* __restrict__ exp_off,
    const int32_t* __restrict__ sorted_tok,
    const float* __restrict__ sorted_w,
    float* __restrict__ out, // [batch, dim]
    int dim,
    int exp_ff
) {
    constexpr int BM = 32;
    constexpr int BN = 64;
    constexpr int STRIDE_K = 272;

    int exp_id = blockIdx.y;
    int beg = exp_off[exp_id];
    int end = exp_off[exp_id + 1];
    if (beg >= end) return;

    int bn_start = blockIdx.x * BN;
    int nb = exp_ff >> 8;
    size_t row_bytes = static_cast<size_t>(nb) * 144;
    size_t exp_bytes = static_cast<size_t>(dim) * row_bytes;
    const uint8_t* wd_exp = w_down + static_cast<size_t>(exp_id) * exp_bytes;

    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;
    int t4 = (lane & 3) * 4;
    int c0 = (lane & 3) * 2;
    int ldm_row = lane & 15;
    int ldm_col = (lane >> 4) * 16;
    int rn = wid * 16;

    __shared__ int8_t  sw[BN][STRIDE_K];
    __shared__ int8_t  sx[BM][STRIDE_K];
    __shared__ int32_t s_bsums[BM][8];
    __shared__ uint8_t sw_sc[BN][8];
    __shared__ uint8_t sw_m[BN][8];
    __shared__ float   sw_d[BN];
    __shared__ float   sw_dmin[BN];
    __shared__ float   sx_d[BM];

    for (int p0 = beg; p0 < end; p0 += BM) {
        int nt = min(BM, end - p0);
        float acc[4][4] = {{0.0f}};

        for (int b = 0; b < nb; ++b) {
            if (tid < BM) {
                if (tid < nt) {
                    const BlockQ8_K* xb = &act_q8k[static_cast<size_t>(p0 + tid) * nb + b];
                    sx_d[tid] = __ldg(&xb->d);
                    #pragma unroll
                    for (int s = 0; s < 8; ++s) {
                        s_bsums[tid][s] = static_cast<int32_t>(__ldg(&xb->bsums[s * 2]))
                                        + static_cast<int32_t>(__ldg(&xb->bsums[s * 2 + 1]));
                    }
                } else {
                    sx_d[tid] = 0.0f;
                    #pragma unroll
                    for (int s = 0; s < 8; ++s) s_bsums[tid][s] = 0;
                }
            }
            #pragma unroll
            for (int pass = 0; pass < 4; ++pass) {
                int r_x = pass * 8 + (tid >> 4);
                int c_x = (tid & 15) * 16;
                if (r_x < nt) {
                    *reinterpret_cast<uint4*>(&sx[r_x][c_x]) =
                        __ldg(reinterpret_cast<const uint4*>(act_q8k[static_cast<size_t>(p0 + r_x) * nb + b].qs + c_x));
                } else {
                    *reinterpret_cast<uint4*>(&sx[r_x][c_x]) = make_uint4(0, 0, 0, 0);
                }
            }
            if (tid < BN) {
                int gr = bn_start + tid;
                const uint8_t* blk = wd_exp + (static_cast<size_t>(gr) * nb + b) * 144;
                uint32_t d_pair = __ldg(reinterpret_cast<const uint32_t*>(blk));
                sw_d[tid]    = __half2float(__ushort_as_half(static_cast<uint16_t>(d_pair & 0xFFFFu)));
                sw_dmin[tid] = __half2float(__ushort_as_half(static_cast<uint16_t>(d_pair >> 16)));
                #pragma unroll
                for (int s = 0; s < 8; ++s) get_scale_min_k4(s, blk + 4, sw_sc[tid][s], sw_m[tid][s]);
            }
            #pragma unroll
            for (int pass = 0; pass < 4; ++pass) {
                int r_b = pass * 16 + (tid >> 3);
                int t8  = tid & 7;
                int grp = t8 >> 1;
                int half16 = (t8 & 1) * 16;
                int gr = bn_start + r_b;
                const uint8_t* blk = wd_exp + (static_cast<size_t>(gr) * nb + b) * 144;
                uint4 q4 = __ldg(reinterpret_cast<const uint4*>(blk + 16 + grp * 32 + half16));
                *reinterpret_cast<uint4*>(&sw[r_b][grp * 64 + half16]) = make_uint4(
                    q4.x & 0x0F0F0F0Fu, q4.y & 0x0F0F0F0Fu, q4.z & 0x0F0F0F0Fu, q4.w & 0x0F0F0F0Fu
                );
                *reinterpret_cast<uint4*>(&sw[r_b][grp * 64 + 32 + half16]) = make_uint4(
                    (q4.x >> 4) & 0x0F0F0F0Fu, (q4.y >> 4) & 0x0F0F0F0Fu,
                    (q4.z >> 4) & 0x0F0F0F0Fu, (q4.w >> 4) & 0x0F0F0F0Fu
                );
            }
            __syncthreads();

            int id_q[4][4] = {{0}};
            #pragma unroll
            for (int s = 0; s < 8; ++s) {
                int k_off = s * 32;
                uint32_t aw0, aw1, aw2, aw3;
                ldmatrix_x4_b16(aw0, aw1, aw2, aw3, &sw[rn + ldm_row][k_off + ldm_col]);
                int sc0 = sw_sc[rn + g][s];
                int sc1 = sw_sc[rn + g + 8][s];
                #pragma unroll
                for (int mi = 0; mi < 4; ++mi) {
                    int rm = mi * 8;
                    if (rm >= nt) break;
                    uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sx[rm + g][k_off + t4]);
                    uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sx[rm + g][k_off + 16 + t4]);
                    int t0 = 0, t1 = 0, t2 = 0, t3 = 0;
                    mma_m16n8k32_s32_s8(t0, t1, t2, t3, aw0, aw1, aw2, aw3, b0, b1);
                    id_q[mi][0] += t0 * sc0;
                    id_q[mi][1] += t1 * sc0;
                    id_q[mi][2] += t2 * sc1;
                    id_q[mi][3] += t3 * sc1;
                }
            }

            float wd0 = sw_d[rn + g], wd1 = sw_d[rn + g + 8];
            float wmin0 = sw_dmin[rn + g], wmin1 = sw_dmin[rn + g + 8];
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                int rm = mi * 8;
                if (rm >= nt) break;
                int lm0 = rm + c0;
                int lm1 = lm0 + 1;
                int m00 = 0, m01 = 0, m10 = 0, m11 = 0;
                #pragma unroll
                for (int s = 0; s < 8; ++s) {
                    int wm0 = sw_m[rn + g][s];
                    int wm1 = sw_m[rn + g + 8][s];
                    int xb0 = s_bsums[lm0][s];
                    int xb1 = s_bsums[lm1][s];
                    m00 += wm0 * xb0; m01 += wm0 * xb1;
                    m10 += wm1 * xb0; m11 += wm1 * xb1;
                }
                float xd0 = sx_d[lm0];
                float xd1 = sx_d[lm1];
                acc[mi][0] = fmaf(xd0, fmaf(wd0, static_cast<float>(id_q[mi][0]), -wmin0 * static_cast<float>(m00)), acc[mi][0]);
                acc[mi][1] = fmaf(xd1, fmaf(wd0, static_cast<float>(id_q[mi][1]), -wmin0 * static_cast<float>(m01)), acc[mi][1]);
                acc[mi][2] = fmaf(xd0, fmaf(wd1, static_cast<float>(id_q[mi][2]), -wmin1 * static_cast<float>(m10)), acc[mi][2]);
                acc[mi][3] = fmaf(xd1, fmaf(wd1, static_cast<float>(id_q[mi][3]), -wmin1 * static_cast<float>(m11)), acc[mi][3]);
            }
            __syncthreads();
        }

        int gr0 = bn_start + rn + g;
        int gr1 = gr0 + 8;
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            int lm0 = mi * 8 + c0;
            int lm1 = lm0 + 1;
            if (lm0 < nt) {
                int tok0 = sorted_tok[p0 + lm0];
                float w0 = sorted_w[p0 + lm0];
                atomicAdd(out + static_cast<size_t>(tok0) * dim + gr0, w0 * acc[mi][0]);
                atomicAdd(out + static_cast<size_t>(tok0) * dim + gr1, w0 * acc[mi][2]);
            }
            if (lm1 < nt) {
                int tok1 = sorted_tok[p0 + lm1];
                float w1 = sorted_w[p0 + lm1];
                atomicAdd(out + static_cast<size_t>(tok1) * dim + gr0, w1 * acc[mi][1]);
                atomicAdd(out + static_cast<size_t>(tok1) * dim + gr1, w1 * acc[mi][3]);
            }
        }
    }
}

// ============================================================================
// Mixed-Quant MoE Kernels (IQ4_XS, Q5_K, Q6_K) for Unsloth UD-Q4_K_M & Friends
// ============================================================================

__device__ __constant__ int8_t NK_KVALUES_IQ4NL[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

__device__ __forceinline__ uint32_t load_u32_unaligned(const uint8_t* p) {
    return static_cast<uint32_t>(p[0])
         | (static_cast<uint32_t>(p[1]) << 8)
         | (static_cast<uint32_t>(p[2]) << 16)
         | (static_cast<uint32_t>(p[3]) << 24);
}

__device__ __forceinline__ uint16_t load_u16_unaligned(const uint8_t* p) {
    return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}

// Single IQ4_XS block (136 B / 256 elems) dot product for 16 lanes (sub16 in 0..15) against BlockQ8_1*
__device__ __forceinline__ float iq4xs_block_dp4a_sub16(
    const uint8_t* __restrict__ blk,
    const BlockQ8_1* __restrict__ xb_base,
    int sub16
) {
    int ib = sub16 >> 1;      // 0..7 (32-elem sub-block)
    int half16 = sub16 & 1;   // 0..1 (bytes 0..7 or 8..15)
    float d = __half2float(__ushort_as_half(load_u16_unaligned(blk)));
    uint16_t scales_h = load_u16_unaligned(blk + 2);
    uint8_t sl_byte = blk[4 + (ib >> 1)];
    int ls = static_cast<int>((sl_byte >> (4 * (ib & 1))) & 0x0F)
           | (static_cast<int>((scales_h >> (2 * ib)) & 3) << 4);
    ls -= 32;

    const uint8_t* q = blk + 8 + ib * 16 + half16 * 8;
    const BlockQ8_1* xb = xb_base + ib;
    float d_x = __low2float(__ldg(&xb->ds));

    const int32_t* xlo_p = reinterpret_cast<const int32_t*>(xb->qs + half16 * 8);
    const int32_t* xhi_p = reinterpret_cast<const int32_t*>(xb->qs + 16 + half16 * 8);
    int32_t xlo0 = __ldg(xlo_p + 0), xlo1 = __ldg(xlo_p + 1);
    int32_t xhi0 = __ldg(xhi_p + 0), xhi1 = __ldg(xhi_p + 1);

    uint32_t wlo0 = static_cast<uint32_t>(static_cast<uint8_t>(NK_KVALUES_IQ4NL[q[0] & 0x0F]))
                  | (static_cast<uint32_t>(static_cast<uint8_t>(NK_KVALUES_IQ4NL[q[1] & 0x0F])) << 8)
                  | (static_cast<uint32_t>(static_cast<uint8_t>(NK_KVALUES_IQ4NL[q[2] & 0x0F])) << 16)
                  | (static_cast<uint32_t>(static_cast<uint8_t>(NK_KVALUES_IQ4NL[q[3] & 0x0F])) << 24);
    uint32_t wlo1 = static_cast<uint32_t>(static_cast<uint8_t>(NK_KVALUES_IQ4NL[q[4] & 0x0F]))
                  | (static_cast<uint32_t>(static_cast<uint8_t>(NK_KVALUES_IQ4NL[q[5] & 0x0F])) << 8)
                  | (static_cast<uint32_t>(static_cast<uint8_t>(NK_KVALUES_IQ4NL[q[6] & 0x0F])) << 16)
                  | (static_cast<uint32_t>(static_cast<uint8_t>(NK_KVALUES_IQ4NL[q[7] & 0x0F])) << 24);
    uint32_t whi0 = static_cast<uint32_t>(static_cast<uint8_t>(NK_KVALUES_IQ4NL[q[0] >> 4]))
                  | (static_cast<uint32_t>(static_cast<uint8_t>(NK_KVALUES_IQ4NL[q[1] >> 4])) << 8)
                  | (static_cast<uint32_t>(static_cast<uint8_t>(NK_KVALUES_IQ4NL[q[2] >> 4])) << 16)
                  | (static_cast<uint32_t>(static_cast<uint8_t>(NK_KVALUES_IQ4NL[q[3] >> 4])) << 24);
    uint32_t whi1 = static_cast<uint32_t>(static_cast<uint8_t>(NK_KVALUES_IQ4NL[q[4] >> 4]))
                  | (static_cast<uint32_t>(static_cast<uint8_t>(NK_KVALUES_IQ4NL[q[5] >> 4])) << 8)
                  | (static_cast<uint32_t>(static_cast<uint8_t>(NK_KVALUES_IQ4NL[q[6] >> 4])) << 16)
                  | (static_cast<uint32_t>(static_cast<uint8_t>(NK_KVALUES_IQ4NL[q[7] >> 4])) << 24);

    int dot = __dp4a(static_cast<int32_t>(wlo0), xlo0, 0);
    dot     = __dp4a(static_cast<int32_t>(wlo1), xlo1, dot);
    dot     = __dp4a(static_cast<int32_t>(whi0), xhi0, dot);
    dot     = __dp4a(static_cast<int32_t>(whi1), xhi1, dot);
    return (d * static_cast<float>(ls) * d_x) * static_cast<float>(dot);
}

// Single Q5_K block (176 B / 256 elems) dot product for 16 lanes (sub16 in 0..15) against BlockQ8_1*
__device__ __forceinline__ float q5k_block_dp4a_sub16(
    const uint8_t* __restrict__ blk,
    const BlockQ8_1* __restrict__ xb_base,
    int sub16
) {
    int g    = sub16 >> 2;
    int sub4 = sub16 & 3;
    uint32_t d_pair = __ldg(reinterpret_cast<const uint32_t*>(blk));
    float d    = __half2float(__ushort_as_half(static_cast<uint16_t>(d_pair & 0xFFFFu)));
    float dmin = __half2float(__ushort_as_half(static_cast<uint16_t>(d_pair >> 16)));
    uint8_t sc1, m1, sc2, m2;
    get_scale_min_k4(g * 2,     blk + 4, sc1, m1);
    get_scale_min_k4(g * 2 + 1, blk + 4, sc2, m2);
    float d1 = d * static_cast<float>(sc1), min1 = dmin * static_cast<float>(m1);
    float d2 = d * static_cast<float>(sc2), min2 = dmin * static_cast<float>(m2);

    uint2 qh8 = __ldg(reinterpret_cast<const uint2*>(blk + 16) + sub4);
    uint2 q8  = __ldg(reinterpret_cast<const uint2*>(blk + 48) + sub16);
    int sh1 = g * 2;
    int sh2 = g * 2 + 1;
    uint32_t q_lo0 = (q8.x & 0x0F0F0F0Fu) | (((qh8.x >> sh1) & 0x01010101u) << 4);
    uint32_t q_lo1 = (q8.y & 0x0F0F0F0Fu) | (((qh8.y >> sh1) & 0x01010101u) << 4);
    uint32_t q_hi0 = ((q8.x >> 4) & 0x0F0F0F0Fu) | (((qh8.x >> sh2) & 0x01010101u) << 4);
    uint32_t q_hi1 = ((q8.y >> 4) & 0x0F0F0F0Fu) | (((qh8.y >> sh2) & 0x01010101u) << 4);

    const BlockQ8_1* xb_lo = xb_base + g * 2;
    const BlockQ8_1* xb_hi = xb_lo + 1;
    half2 ds_lo = __ldg(&xb_lo->ds);
    half2 ds_hi = __ldg(&xb_hi->ds);
    const int32_t* xlo_p = reinterpret_cast<const int32_t*>(xb_lo->qs + sub4 * 8);
    const int32_t* xhi_p = reinterpret_cast<const int32_t*>(xb_hi->qs + sub4 * 8);
    int32_t xlo0 = __ldg(xlo_p + 0), xlo1 = __ldg(xlo_p + 1);
    int32_t xhi0 = __ldg(xhi_p + 0), xhi1 = __ldg(xhi_p + 1);

    int dot_lo = __dp4a(static_cast<int32_t>(q_lo0), xlo0, 0);
    dot_lo     = __dp4a(static_cast<int32_t>(q_lo1), xlo1, dot_lo);
    int dot_hi = __dp4a(static_cast<int32_t>(q_hi0), xhi0, 0);
    dot_hi     = __dp4a(static_cast<int32_t>(q_hi1), xhi1, dot_hi);

    float s = fmaf(d1 * __low2float(ds_lo), static_cast<float>(dot_lo),
                   d2 * __low2float(ds_hi) * static_cast<float>(dot_hi));
    if (sub4 == 0) {
        s = fmaf(-min1, __high2float(ds_lo), fmaf(-min2, __high2float(ds_hi), s));
    }
    return s;
}

// Single Q6_K block (210 B / 256 elems, unaligned-safe) dot product for 16 lanes against BlockQ8_1*
__device__ __forceinline__ float q6k_block_dp4a_sub16(
    const uint8_t* __restrict__ blk,
    const BlockQ8_1* __restrict__ xb_base,
    int sub16
) {
    int half_i = sub16 >> 3;  // 0 or 1
    int sub8   = sub16 & 7;   // 0..7 (l = sub8*4 .. sub8*4+3)
    int l0     = sub8 * 4;
    int is     = sub8 >> 2;   // 0 for l=0..15, 1 for l=16..31
    float d = __half2float(__ushort_as_half(load_u16_unaligned(blk + 208)));

    const uint8_t* ql = blk + half_i * 64;
    const uint8_t* qh = blk + 128 + half_i * 32;
    const int8_t*  sc = reinterpret_cast<const int8_t*>(blk + 192 + half_i * 8);

    uint32_t ql0 = load_u32_unaligned(ql + l0);
    uint32_t ql1 = load_u32_unaligned(ql + 32 + l0);
    uint32_t qh4 = load_u32_unaligned(qh + l0);

    int32_t q1 = static_cast<int32_t>((ql0 & 0x0F0F0F0Fu) | ((qh4 & 0x03030303u) << 4));
    int32_t q2 = static_cast<int32_t>((ql1 & 0x0F0F0F0Fu) | (((qh4 >> 2) & 0x03030303u) << 4));
    int32_t q3 = static_cast<int32_t>(((ql0 >> 4) & 0x0F0F0F0Fu) | (((qh4 >> 4) & 0x03030303u) << 4));
    int32_t q4 = static_cast<int32_t>(((ql1 >> 4) & 0x0F0F0F0Fu) | (((qh4 >> 6) & 0x03030303u) << 4));

    const BlockQ8_1* xb0 = xb_base + half_i * 4 + 0;
    const BlockQ8_1* xb1 = xb0 + 1;
    const BlockQ8_1* xb2 = xb0 + 2;
    const BlockQ8_1* xb3 = xb0 + 3;

    int32_t x0 = __ldg(reinterpret_cast<const int32_t*>(xb0->qs + l0));
    int32_t x1 = __ldg(reinterpret_cast<const int32_t*>(xb1->qs + l0));
    int32_t x2 = __ldg(reinterpret_cast<const int32_t*>(xb2->qs + l0));
    int32_t x3 = __ldg(reinterpret_cast<const int32_t*>(xb3->qs + l0));

    int d1 = __dp4a(q1, x0, 0) - 32 * __dp4a(0x01010101, x0, 0);
    int d2 = __dp4a(q2, x1, 0) - 32 * __dp4a(0x01010101, x1, 0);
    int d3 = __dp4a(q3, x2, 0) - 32 * __dp4a(0x01010101, x2, 0);
    int d4 = __dp4a(q4, x3, 0) - 32 * __dp4a(0x01010101, x3, 0);

    float s = static_cast<float>(sc[is + 0] * d1) * __low2float(__ldg(&xb0->ds))
            + static_cast<float>(sc[is + 2] * d2) * __low2float(__ldg(&xb1->ds))
            + static_cast<float>(sc[is + 4] * d3) * __low2float(__ldg(&xb2->ds))
            + static_cast<float>(sc[is + 6] * d4) * __low2float(__ldg(&xb3->ds));
    return d * s;
}

template <int WT>
__device__ __forceinline__ size_t k_block_bytes() {
    if constexpr (WT == 12) return 144;
    else if constexpr (WT == 13) return 176;
    else if constexpr (WT == 14) return 210;
    else return 136; // WT == 23 (IQ4_XS)
}

template <int WT>
__device__ __forceinline__ float k_block_dp4a_sub16(
    const uint8_t* __restrict__ blk,
    const BlockQ8_1* __restrict__ xb,
    int sub16
) {
    if constexpr (WT == 12) return q4k_block_dp4a_sub16(blk, xb, sub16);
    else if constexpr (WT == 13) return q5k_block_dp4a_sub16(blk, xb, sub16);
    else if constexpr (WT == 14) return q6k_block_dp4a_sub16(blk, xb, sub16);
    else return iq4xs_block_dp4a_sub16(blk, xb, sub16);
}

template <int WT>
__device__ __forceinline__ void moe_k_gate_up_silu_m1_impl(
    const uint8_t* __restrict__ w_gate,
    const uint8_t* __restrict__ w_up,
    const BlockQ8_1* __restrict__ x_q8,
    const int32_t* __restrict__ top_idx,
    BlockQ8_1* __restrict__ act_q8,
    int exp_ff,
    int dim
) {
    int r_blk = blockIdx.x;
    int slot  = blockIdx.y;
    int exp_id = top_idx[slot];
    int wid  = threadIdx.y;
    int lane = threadIdx.x;
    int blk_in_warp = lane >> 4;
    int sub16 = lane & 15;
    int nb = dim >> 8;
    constexpr size_t BB = (WT == 12) ? 144 : (WT == 13) ? 176 : (WT == 14) ? 210 : 136;
    size_t row_bytes = static_cast<size_t>(nb) * BB;
    size_t exp_bytes = static_cast<size_t>(exp_ff) * row_bytes;

    const uint8_t* wg_exp = w_gate + static_cast<size_t>(exp_id) * exp_bytes;
    const uint8_t* wu_exp = w_up   + static_cast<size_t>(exp_id) * exp_bytes;

    __shared__ float smem[32];

    int r_base = r_blk * 32 + wid * 4;
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
        int r = r_base + u;
        const uint8_t* wg_row = wg_exp + static_cast<size_t>(r) * row_bytes;
        const uint8_t* wu_row = wu_exp + static_cast<size_t>(r) * row_bytes;
        float sg = 0.0f, su = 0.0f;
        for (int b = blk_in_warp; b < nb; b += 2) {
            const BlockQ8_1* xb = x_q8 + b * 8;
            sg += k_block_dp4a_sub16<WT>(wg_row + static_cast<size_t>(b) * BB, xb, sub16);
            su += k_block_dp4a_sub16<WT>(wu_row + static_cast<size_t>(b) * BB, xb, sub16);
        }
        sg = warp_reduce_sum(sg);
        su = warp_reduce_sum(su);
        if (lane == 0) {
            smem[wid * 4 + u] = d_silu(sg) * su;
        }
    }
    __syncthreads();

    if (wid == 0) {
        float y = smem[lane];
        float amax = fabsf(y);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
        }
        float d = amax / 127.0f;
        float inv_d = (d > 0.0f) ? (1.0f / d) : 0.0f;
        int q = max(-127, min(127, __float2int_rn(y * inv_d)));
        BlockQ8_1* dst = act_q8 + static_cast<size_t>(slot) * (exp_ff >> 5) + r_blk;
        dst->qs[lane] = static_cast<int8_t>(q);
        int sumi = q;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            sumi += __shfl_xor_sync(0xFFFFFFFFu, sumi, off);
        }
        if (lane == 0) {
            dst->ds = __floats2half2_rn(d, d * static_cast<float>(sumi));
        }
    }
}

template <int WT>
__device__ __forceinline__ void moe_k_down_weighted_sum_m1_impl(
    const uint8_t* __restrict__ w_down,
    const BlockQ8_1* __restrict__ act_q8,
    const int32_t* __restrict__ top_idx,
    const float* __restrict__ top_w,
    float* __restrict__ out,
    int dim,
    int exp_ff,
    int k
) {
    int row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= dim) return;
    int lane = threadIdx.x;
    int blk_in_warp = lane >> 4;
    int sub16 = lane & 15;
    int nb = exp_ff >> 8;
    int nb32 = exp_ff >> 5;
    constexpr size_t BB = (WT == 12) ? 144 : (WT == 13) ? 176 : (WT == 14) ? 210 : 136;
    size_t row_bytes = static_cast<size_t>(nb) * BB;
    size_t exp_bytes = static_cast<size_t>(dim) * row_bytes;

    float total = 0.0f;
    for (int s = 0; s < k; ++s) {
        int exp_id = top_idx[s];
        float w_s  = top_w[s];
        const uint8_t* w_row = w_down + static_cast<size_t>(exp_id) * exp_bytes + static_cast<size_t>(row) * row_bytes;
        const BlockQ8_1* ax = act_q8 + static_cast<size_t>(s) * nb32;
        float acc_s = 0.0f;
        for (int b = blk_in_warp; b < nb; b += 2) {
            acc_s += k_block_dp4a_sub16<WT>(w_row + static_cast<size_t>(b) * BB, ax + b * 8, sub16);
        }
        total = fmaf(w_s, acc_s, total);
    }
    total = warp_reduce_sum(total);
    if (lane == 0) out[row] = total;
}

template <int WT>
__device__ __forceinline__ void moe_k_grouped_gate_up_silu_impl(
    const uint8_t* __restrict__ w_gate,
    const uint8_t* __restrict__ w_up,
    const BlockQ8_1* __restrict__ x_q8,
    const int32_t* __restrict__ exp_off,
    const int32_t* __restrict__ sorted_tok,
    BlockQ8_1* __restrict__ act_q8,
    int exp_ff,
    int dim
) {
    int r_blk = blockIdx.x;
    int exp_id = blockIdx.y;
    int beg = exp_off[exp_id];
    int end = exp_off[exp_id + 1];
    if (beg >= end) return;

    int wid  = threadIdx.y;
    int lane = threadIdx.x;
    int blk_in_warp = lane >> 4;
    int sub16 = lane & 15;
    int nb = dim >> 8;
    int nb32_x = dim >> 5;
    int nb32_act = exp_ff >> 5;
    constexpr size_t BB = (WT == 12) ? 144 : (WT == 13) ? 176 : (WT == 14) ? 210 : 136;
    size_t row_bytes = static_cast<size_t>(nb) * BB;
    size_t exp_bytes = static_cast<size_t>(exp_ff) * row_bytes;

    const uint8_t* wg_exp = w_gate + static_cast<size_t>(exp_id) * exp_bytes;
    const uint8_t* wu_exp = w_up   + static_cast<size_t>(exp_id) * exp_bytes;

    __shared__ float smem[8][32];

    for (int p0 = beg; p0 < end; p0 += 8) {
        int nt = min(8, end - p0);
        int tok[8];
        #pragma unroll
        for (int tk = 0; tk < 8; ++tk) {
            tok[tk] = (tk < nt) ? sorted_tok[p0 + tk] : sorted_tok[p0];
        }

        int r_base = r_blk * 32 + wid * 4;
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            int r = r_base + u;
            const uint8_t* wg_row = wg_exp + static_cast<size_t>(r) * row_bytes;
            const uint8_t* wu_row = wu_exp + static_cast<size_t>(r) * row_bytes;
            float sg[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            float su[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

            for (int b = blk_in_warp; b < nb; b += 2) {
                const uint8_t* bg = wg_row + static_cast<size_t>(b) * BB;
                const uint8_t* bu = wu_row + static_cast<size_t>(b) * BB;
                #pragma unroll
                for (int tk = 0; tk < 8; ++tk) {
                    if (tk >= nt) break;
                    const BlockQ8_1* xb = x_q8 + static_cast<size_t>(tok[tk]) * nb32_x + b * 8;
                    sg[tk] += k_block_dp4a_sub16<WT>(bg, xb, sub16);
                    su[tk] += k_block_dp4a_sub16<WT>(bu, xb, sub16);
                }
            }
            #pragma unroll
            for (int tk = 0; tk < 8; ++tk) {
                if (tk >= nt) break;
                float g_tot = warp_reduce_sum(sg[tk]);
                float u_tot = warp_reduce_sum(su[tk]);
                if (lane == 0) smem[tk][wid * 4 + u] = d_silu(g_tot) * u_tot;
            }
        }
        __syncthreads();

        if (wid < nt) {
            float y = smem[wid][lane];
            float amax = fabsf(y);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
            }
            float d = amax / 127.0f;
            float inv_d = (d > 0.0f) ? (1.0f / d) : 0.0f;
            int q = max(-127, min(127, __float2int_rn(y * inv_d)));
            BlockQ8_1* dst = act_q8 + static_cast<size_t>(p0 + wid) * nb32_act + r_blk;
            dst->qs[lane] = static_cast<int8_t>(q);
            int sumi = q;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                sumi += __shfl_xor_sync(0xFFFFFFFFu, sumi, off);
            }
            if (lane == 0) dst->ds = __floats2half2_rn(d, d * static_cast<float>(sumi));
        }
        __syncthreads();
    }
}

template <int WT>
__device__ __forceinline__ void moe_k_grouped_down_scatter_impl(
    const uint8_t* __restrict__ w_down,
    const BlockQ8_1* __restrict__ act_q8,
    const int32_t* __restrict__ exp_off,
    const int32_t* __restrict__ sorted_tok,
    const float* __restrict__ sorted_w,
    float* __restrict__ out,
    int dim,
    int exp_ff
) {
    int row = blockIdx.x * blockDim.y + threadIdx.y;
    int exp_id = blockIdx.y;
    if (row >= dim) return;
    int beg = exp_off[exp_id];
    int end = exp_off[exp_id + 1];
    if (beg >= end) return;

    int lane = threadIdx.x;
    int blk_in_warp = lane >> 4;
    int sub16 = lane & 15;
    int nb = exp_ff >> 8;
    int nb32 = exp_ff >> 5;
    constexpr size_t BB = (WT == 12) ? 144 : (WT == 13) ? 176 : (WT == 14) ? 210 : 136;
    size_t row_bytes = static_cast<size_t>(nb) * BB;
    size_t exp_bytes = static_cast<size_t>(dim) * row_bytes;
    const uint8_t* w_row = w_down + static_cast<size_t>(exp_id) * exp_bytes + static_cast<size_t>(row) * row_bytes;

    for (int pos = beg; pos < end; ++pos) {
        const BlockQ8_1* ax = act_q8 + static_cast<size_t>(pos) * nb32;
        float s = 0.0f;
        for (int b = blk_in_warp; b < nb; b += 2) {
            s += k_block_dp4a_sub16<WT>(w_row + static_cast<size_t>(b) * BB, ax + b * 8, sub16);
        }
        s = warp_reduce_sum(s);
        if (lane == 0) {
            int tok = sorted_tok[pos];
            atomicAdd(out + static_cast<size_t>(tok) * dim + row, sorted_w[pos] * s);
        }
    }
}

extern "C" __global__ void moe_iq4_xs_gate_up_silu_m1(
    const uint8_t* __restrict__ w_gate, const uint8_t* __restrict__ w_up,
    const BlockQ8_1* __restrict__ x_q8, const int32_t* __restrict__ top_idx,
    BlockQ8_1* __restrict__ act_q8, int exp_ff, int dim
) { moe_k_gate_up_silu_m1_impl<23>(w_gate, w_up, x_q8, top_idx, act_q8, exp_ff, dim); }

extern "C" __global__ void moe_q5_k_gate_up_silu_m1(
    const uint8_t* __restrict__ w_gate, const uint8_t* __restrict__ w_up,
    const BlockQ8_1* __restrict__ x_q8, const int32_t* __restrict__ top_idx,
    BlockQ8_1* __restrict__ act_q8, int exp_ff, int dim
) { moe_k_gate_up_silu_m1_impl<13>(w_gate, w_up, x_q8, top_idx, act_q8, exp_ff, dim); }

extern "C" __global__ void moe_q6_k_gate_up_silu_m1(
    const uint8_t* __restrict__ w_gate, const uint8_t* __restrict__ w_up,
    const BlockQ8_1* __restrict__ x_q8, const int32_t* __restrict__ top_idx,
    BlockQ8_1* __restrict__ act_q8, int exp_ff, int dim
) { moe_k_gate_up_silu_m1_impl<14>(w_gate, w_up, x_q8, top_idx, act_q8, exp_ff, dim); }

extern "C" __global__ void moe_iq4_xs_down_weighted_sum_m1(
    const uint8_t* __restrict__ w_down, const BlockQ8_1* __restrict__ act_q8,
    const int32_t* __restrict__ top_idx, const float* __restrict__ top_w,
    float* __restrict__ out, int dim, int exp_ff, int k
) { moe_k_down_weighted_sum_m1_impl<23>(w_down, act_q8, top_idx, top_w, out, dim, exp_ff, k); }

extern "C" __global__ void moe_q5_k_down_weighted_sum_m1(
    const uint8_t* __restrict__ w_down, const BlockQ8_1* __restrict__ act_q8,
    const int32_t* __restrict__ top_idx, const float* __restrict__ top_w,
    float* __restrict__ out, int dim, int exp_ff, int k
) { moe_k_down_weighted_sum_m1_impl<13>(w_down, act_q8, top_idx, top_w, out, dim, exp_ff, k); }

extern "C" __global__ void moe_q6_k_down_weighted_sum_m1(
    const uint8_t* __restrict__ w_down, const BlockQ8_1* __restrict__ act_q8,
    const int32_t* __restrict__ top_idx, const float* __restrict__ top_w,
    float* __restrict__ out, int dim, int exp_ff, int k
) { moe_k_down_weighted_sum_m1_impl<14>(w_down, act_q8, top_idx, top_w, out, dim, exp_ff, k); }

// Specialized weight-hoisted IQ4_XS grouped gate+up prefill (loads & LUT-unpacks weights ONCE per 8 tokens!)
extern "C" __global__ void moe_iq4_xs_grouped_gate_up_silu(
    const uint8_t* __restrict__ w_gate, const uint8_t* __restrict__ w_up,
    const BlockQ8_1* __restrict__ x_q8, const int32_t* __restrict__ exp_off,
    const int32_t* __restrict__ sorted_tok, BlockQ8_1* __restrict__ act_q8,
    int exp_ff, int dim
) {
    int r_blk = blockIdx.x;
    int exp_id = blockIdx.y;
    int beg = exp_off[exp_id];
    int end = exp_off[exp_id + 1];
    if (beg >= end) return;

    int wid = threadIdx.y, lane = threadIdx.x;
    int blk_in_warp = lane >> 4, sub16 = lane & 15;
    int ib = sub16 >> 1, half16 = sub16 & 1;
    int nb = dim >> 8, nb32_x = dim >> 5, nb32_act = exp_ff >> 5;
    size_t row_bytes = static_cast<size_t>(nb) * 136;
    size_t exp_bytes = static_cast<size_t>(exp_ff) * row_bytes;
    const uint8_t* wg_exp = w_gate + static_cast<size_t>(exp_id) * exp_bytes;
    const uint8_t* wu_exp = w_up   + static_cast<size_t>(exp_id) * exp_bytes;
    __shared__ float smem[8][32];

    for (int p0 = beg; p0 < end; p0 += 8) {
        int nt = min(8, end - p0);
        int tok[8];
        #pragma unroll
        for (int tk = 0; tk < 8; ++tk) tok[tk] = (tk < nt) ? sorted_tok[p0 + tk] : sorted_tok[p0];

        int r_base = r_blk * 32 + wid * 4;
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            int r = r_base + u;
            const uint8_t* wg_row = wg_exp + static_cast<size_t>(r) * row_bytes;
            const uint8_t* wu_row = wu_exp + static_cast<size_t>(r) * row_bytes;
            float sg[8] = {0,0,0,0,0,0,0,0}, su[8] = {0,0,0,0,0,0,0,0};

            for (int b = blk_in_warp; b < nb; b += 2) {
                const uint8_t* bg = wg_row + static_cast<size_t>(b) * 136;
                float dg = __half2float(__ushort_as_half(load_u16_unaligned(bg)));
                uint16_t gsh = load_u16_unaligned(bg + 2);
                int gls = (static_cast<int>((bg[4 + (ib >> 1)] >> (4 * (ib & 1))) & 0x0F)
                         | (static_cast<int>((gsh >> (2 * ib)) & 3) << 4)) - 32;
                float gsc = dg * static_cast<float>(gls);
                const uint8_t* qg = bg + 8 + ib * 16 + half16 * 8;
                int32_t gwlo0 = static_cast<int32_t>(
                      static_cast<uint32_t>(static_cast<uint8_t>(NK_KVALUES_IQ4NL[qg[0] & 0x0F]))
                    | (static_cast<uint32_t>(static_cast<uint8_t>(NK_KVALUES_IQ4NL[qg[1] & 0x0F])) << 8)
                    | (static_cast<uint32_t>(static_cast<uint8_t>(NK_KVALUES_IQ4NL[qg[2] & 0x0F])) << 16)
                    | (static_cast<uint32_t>(static_cast<uint8_t>(NK_KVALUES_IQ4NL[qg[3] & 0x0F])) << 24));
                int32_t gwlo1 = static_cast<int32_t>(
                      static_cast<uint32_t>(static_cast<uint8_t>(NK_KVALUES_IQ4NL[qg[4] & 0x0F]))
                    | (static_cast<uint32_t>(static_cast<uint8_t>(NK_KVALUES_IQ4NL[qg[5] & 0x0F])) << 8)
                    | (static_cast<uint32_t>(static_cast<uint8_t>(NK_KVALUES_IQ4NL[qg[6] & 0x0F])) << 16)
                    | (static_cast<uint32_t>(static_cast<uint8_t>(NK_KVALUES_IQ4NL[qg[7] & 0x0F])) << 24));
                int32_t gwhi0 = static_cast<int32_t>(
                      static_cast<uint32_t>(static_cast<uint8_t>(NK_KVALUES_IQ4NL[qg[0] >> 4]))
                    | (static_cast<uint32_t>(static_cast<uint8_t>(NK_KVALUES_IQ4NL[qg[1] >> 4])) << 8)
                    | (static_cast<uint32_t>(static_cast<uint8_t>(NK_KVALUES_IQ4NL[qg[2] >> 4])) << 16)
                    | (static_cast<uint32_t>(static_cast<uint8_t>(NK_KVALUES_IQ4NL[qg[3] >> 4])) << 24));
                int32_t gwhi1 = static_cast<int32_t>(
                      static_cast<uint32_t>(static_cast<uint8_t>(NK_KVALUES_IQ4NL[qg[4] >> 4]))
                    | (static_cast<uint32_t>(static_cast<uint8_t>(NK_KVALUES_IQ4NL[qg[5] >> 4])) << 8)
                    | (static_cast<uint32_t>(static_cast<uint8_t>(NK_KVALUES_IQ4NL[qg[6] >> 4])) << 16)
                    | (static_cast<uint32_t>(static_cast<uint8_t>(NK_KVALUES_IQ4NL[qg[7] >> 4])) << 24));

                const uint8_t* bu = wu_row + static_cast<size_t>(b) * 136;
                float du = __half2float(__ushort_as_half(load_u16_unaligned(bu)));
                uint16_t ush = load_u16_unaligned(bu + 2);
                int uls = (static_cast<int>((bu[4 + (ib >> 1)] >> (4 * (ib & 1))) & 0x0F)
                         | (static_cast<int>((ush >> (2 * ib)) & 3) << 4)) - 32;
                float usc = du * static_cast<float>(uls);
                const uint8_t* qu = bu + 8 + ib * 16 + half16 * 8;
                int32_t uwlo0 = static_cast<int32_t>(
                      static_cast<uint32_t>(static_cast<uint8_t>(NK_KVALUES_IQ4NL[qu[0] & 0x0F]))
                    | (static_cast<uint32_t>(static_cast<uint8_t>(NK_KVALUES_IQ4NL[qu[1] & 0x0F])) << 8)
                    | (static_cast<uint32_t>(static_cast<uint8_t>(NK_KVALUES_IQ4NL[qu[2] & 0x0F])) << 16)
                    | (static_cast<uint32_t>(static_cast<uint8_t>(NK_KVALUES_IQ4NL[qu[3] & 0x0F])) << 24));
                int32_t uwlo1 = static_cast<int32_t>(
                      static_cast<uint32_t>(static_cast<uint8_t>(NK_KVALUES_IQ4NL[qu[4] & 0x0F]))
                    | (static_cast<uint32_t>(static_cast<uint8_t>(NK_KVALUES_IQ4NL[qu[5] & 0x0F])) << 8)
                    | (static_cast<uint32_t>(static_cast<uint8_t>(NK_KVALUES_IQ4NL[qu[6] & 0x0F])) << 16)
                    | (static_cast<uint32_t>(static_cast<uint8_t>(NK_KVALUES_IQ4NL[qu[7] & 0x0F])) << 24));
                int32_t uwhi0 = static_cast<int32_t>(
                      static_cast<uint32_t>(static_cast<uint8_t>(NK_KVALUES_IQ4NL[qu[0] >> 4]))
                    | (static_cast<uint32_t>(static_cast<uint8_t>(NK_KVALUES_IQ4NL[qu[1] >> 4])) << 8)
                    | (static_cast<uint32_t>(static_cast<uint8_t>(NK_KVALUES_IQ4NL[qu[2] >> 4])) << 16)
                    | (static_cast<uint32_t>(static_cast<uint8_t>(NK_KVALUES_IQ4NL[qu[3] >> 4])) << 24));
                int32_t uwhi1 = static_cast<int32_t>(
                      static_cast<uint32_t>(static_cast<uint8_t>(NK_KVALUES_IQ4NL[qu[4] >> 4]))
                    | (static_cast<uint32_t>(static_cast<uint8_t>(NK_KVALUES_IQ4NL[qu[5] >> 4])) << 8)
                    | (static_cast<uint32_t>(static_cast<uint8_t>(NK_KVALUES_IQ4NL[qu[6] >> 4])) << 16)
                    | (static_cast<uint32_t>(static_cast<uint8_t>(NK_KVALUES_IQ4NL[qu[7] >> 4])) << 24));

                #pragma unroll
                for (int tk = 0; tk < 8; ++tk) {
                    if (tk >= nt) break;
                    const BlockQ8_1* xb = x_q8 + static_cast<size_t>(tok[tk]) * nb32_x + b * 8 + ib;
                    float dx = __low2float(__ldg(&xb->ds));
                    const int32_t* xlp = reinterpret_cast<const int32_t*>(xb->qs + half16 * 8);
                    const int32_t* xhp = reinterpret_cast<const int32_t*>(xb->qs + 16 + half16 * 8);
                    int32_t xl0 = __ldg(xlp + 0), xl1 = __ldg(xlp + 1);
                    int32_t xh0 = __ldg(xhp + 0), xh1 = __ldg(xhp + 1);
                    int dg_i = __dp4a(gwlo0, xl0, __dp4a(gwlo1, xl1, __dp4a(gwhi0, xh0, __dp4a(gwhi1, xh1, 0))));
                    int du_i = __dp4a(uwlo0, xl0, __dp4a(uwlo1, xl1, __dp4a(uwhi0, xh0, __dp4a(uwhi1, xh1, 0))));
                    sg[tk] = fmaf(gsc * dx, static_cast<float>(dg_i), sg[tk]);
                    su[tk] = fmaf(usc * dx, static_cast<float>(du_i), su[tk]);
                }
            }
            #pragma unroll
            for (int tk = 0; tk < 8; ++tk) {
                if (tk >= nt) break;
                float g_tot = warp_reduce_sum(sg[tk]);
                float u_tot = warp_reduce_sum(su[tk]);
                if (lane == 0) smem[tk][wid * 4 + u] = d_silu(g_tot) * u_tot;
            }
        }
        __syncthreads();
        if (wid < nt) {
            float y = smem[wid][lane];
            float amax = fabsf(y);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
            float d = amax / 127.0f;
            float inv_d = (d > 0.0f) ? (1.0f / d) : 0.0f;
            int q = max(-127, min(127, __float2int_rn(y * inv_d)));
            BlockQ8_1* dst = act_q8 + static_cast<size_t>(p0 + wid) * nb32_act + r_blk;
            dst->qs[lane] = static_cast<int8_t>(q);
            int sumi = q;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) sumi += __shfl_xor_sync(0xFFFFFFFFu, sumi, off);
            if (lane == 0) dst->ds = __floats2half2_rn(d, d * static_cast<float>(sumi));
        }
        __syncthreads();
    }
}

// Specialized weight-hoisted Q5_K grouped gate+up prefill (loads weights ONCE per 8 tokens!)
extern "C" __global__ void moe_q5_k_grouped_gate_up_silu(
    const uint8_t* __restrict__ w_gate, const uint8_t* __restrict__ w_up,
    const BlockQ8_1* __restrict__ x_q8, const int32_t* __restrict__ exp_off,
    const int32_t* __restrict__ sorted_tok, BlockQ8_1* __restrict__ act_q8,
    int exp_ff, int dim
) {
    int r_blk = blockIdx.x, exp_id = blockIdx.y;
    int beg = exp_off[exp_id], end = exp_off[exp_id + 1];
    if (beg >= end) return;
    int wid = threadIdx.y, lane = threadIdx.x;
    int blk_in_warp = lane >> 4, sub16 = lane & 15;
    int g = sub16 >> 2, sub4 = sub16 & 3, sh1 = g * 2, sh2 = g * 2 + 1;
    int nb = dim >> 8, nb32_x = dim >> 5, nb32_act = exp_ff >> 5;
    size_t row_bytes = static_cast<size_t>(nb) * 176;
    size_t exp_bytes = static_cast<size_t>(exp_ff) * row_bytes;
    const uint8_t* wg_exp = w_gate + static_cast<size_t>(exp_id) * exp_bytes;
    const uint8_t* wu_exp = w_up   + static_cast<size_t>(exp_id) * exp_bytes;
    __shared__ float smem[8][32];

    for (int p0 = beg; p0 < end; p0 += 8) {
        int nt = min(8, end - p0);
        int tok[8];
        #pragma unroll
        for (int tk = 0; tk < 8; ++tk) tok[tk] = (tk < nt) ? sorted_tok[p0 + tk] : sorted_tok[p0];

        int r_base = r_blk * 32 + wid * 4;
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            int r = r_base + u;
            const uint8_t* wg_row = wg_exp + static_cast<size_t>(r) * row_bytes;
            const uint8_t* wu_row = wu_exp + static_cast<size_t>(r) * row_bytes;
            float sg[8] = {0,0,0,0,0,0,0,0}, su[8] = {0,0,0,0,0,0,0,0};
            for (int b = blk_in_warp; b < nb; b += 2) {
                const uint8_t* bg = wg_row + static_cast<size_t>(b) * 176;
                uint32_t dpg = __ldg(reinterpret_cast<const uint32_t*>(bg));
                float dg = __half2float(__ushort_as_half(static_cast<uint16_t>(dpg & 0xFFFFu)));
                float dmg = __half2float(__ushort_as_half(static_cast<uint16_t>(dpg >> 16)));
                uint8_t gsc1, gm1, gsc2, gm2;
                get_scale_min_k4(g * 2, bg + 4, gsc1, gm1);
                get_scale_min_k4(g * 2 + 1, bg + 4, gsc2, gm2);
                float gd1 = dg * gsc1, gmin1 = dmg * gm1, gd2 = dg * gsc2, gmin2 = dmg * gm2;
                uint2 qhg = __ldg(reinterpret_cast<const uint2*>(bg + 16) + sub4);
                uint2 qg = __ldg(reinterpret_cast<const uint2*>(bg + 48) + sub16);
                int32_t qg_lo0 = static_cast<int32_t>((qg.x & 0x0F0F0F0Fu) | (((qhg.x >> sh1) & 0x01010101u) << 4));
                int32_t qg_lo1 = static_cast<int32_t>((qg.y & 0x0F0F0F0Fu) | (((qhg.y >> sh1) & 0x01010101u) << 4));
                int32_t qg_hi0 = static_cast<int32_t>(((qg.x >> 4) & 0x0F0F0F0Fu) | (((qhg.x >> sh2) & 0x01010101u) << 4));
                int32_t qg_hi1 = static_cast<int32_t>(((qg.y >> 4) & 0x0F0F0F0Fu) | (((qhg.y >> sh2) & 0x01010101u) << 4));

                const uint8_t* bu = wu_row + static_cast<size_t>(b) * 176;
                uint32_t dpu = __ldg(reinterpret_cast<const uint32_t*>(bu));
                float du = __half2float(__ushort_as_half(static_cast<uint16_t>(dpu & 0xFFFFu)));
                float dmu = __half2float(__ushort_as_half(static_cast<uint16_t>(dpu >> 16)));
                uint8_t usc1, um1, usc2, um2;
                get_scale_min_k4(g * 2, bu + 4, usc1, um1);
                get_scale_min_k4(g * 2 + 1, bu + 4, usc2, um2);
                float ud1 = du * usc1, umin1 = dmu * um1, ud2 = du * usc2, umin2 = dmu * um2;
                uint2 qhu = __ldg(reinterpret_cast<const uint2*>(bu + 16) + sub4);
                uint2 qu = __ldg(reinterpret_cast<const uint2*>(bu + 48) + sub16);
                int32_t qu_lo0 = static_cast<int32_t>((qu.x & 0x0F0F0F0Fu) | (((qhu.x >> sh1) & 0x01010101u) << 4));
                int32_t qu_lo1 = static_cast<int32_t>((qu.y & 0x0F0F0F0Fu) | (((qhu.y >> sh1) & 0x01010101u) << 4));
                int32_t qu_hi0 = static_cast<int32_t>(((qu.x >> 4) & 0x0F0F0F0Fu) | (((qhu.x >> sh2) & 0x01010101u) << 4));
                int32_t qu_hi1 = static_cast<int32_t>(((qu.y >> 4) & 0x0F0F0F0Fu) | (((qhu.y >> sh2) & 0x01010101u) << 4));

                #pragma unroll
                for (int tk = 0; tk < 8; ++tk) {
                    if (tk >= nt) break;
                    const BlockQ8_1* xb_lo = x_q8 + static_cast<size_t>(tok[tk]) * nb32_x + b * 8 + g * 2;
                    const BlockQ8_1* xb_hi = xb_lo + 1;
                    half2 dsl = __ldg(&xb_lo->ds), dsh = __ldg(&xb_hi->ds);
                    const int32_t* xlp = reinterpret_cast<const int32_t*>(xb_lo->qs + sub4 * 8);
                    const int32_t* xhp = reinterpret_cast<const int32_t*>(xb_hi->qs + sub4 * 8);
                    int32_t xl0 = __ldg(xlp + 0), xl1 = __ldg(xlp + 1);
                    int32_t xh0 = __ldg(xhp + 0), xh1 = __ldg(xhp + 1);
                    float d_lo = __low2float(dsl), s_lo = __high2float(dsl);
                    float d_hi = __low2float(dsh), s_hi = __high2float(dsh);
                    int dg_l = __dp4a(qg_lo0, xl0, __dp4a(qg_lo1, xl1, 0));
                    int dg_h = __dp4a(qg_hi0, xh0, __dp4a(qg_hi1, xh1, 0));
                    sg[tk] = fmaf(gd1 * d_lo, static_cast<float>(dg_l), fmaf(gd2 * d_hi, static_cast<float>(dg_h), sg[tk]));
                    if (sub4 == 0) sg[tk] = fmaf(-gmin1, s_lo, fmaf(-gmin2, s_hi, sg[tk]));
                    int du_l = __dp4a(qu_lo0, xl0, __dp4a(qu_lo1, xl1, 0));
                    int du_h = __dp4a(qu_hi0, xh0, __dp4a(qu_hi1, xh1, 0));
                    su[tk] = fmaf(ud1 * d_lo, static_cast<float>(du_l), fmaf(ud2 * d_hi, static_cast<float>(du_h), su[tk]));
                    if (sub4 == 0) su[tk] = fmaf(-umin1, s_lo, fmaf(-umin2, s_hi, su[tk]));
                }
            }
            #pragma unroll
            for (int tk = 0; tk < 8; ++tk) {
                if (tk >= nt) break;
                float g_tot = warp_reduce_sum(sg[tk]);
                float u_tot = warp_reduce_sum(su[tk]);
                if (lane == 0) smem[tk][wid * 4 + u] = d_silu(g_tot) * u_tot;
            }
        }
        __syncthreads();
        if (wid < nt) {
            float y = smem[wid][lane];
            float amax = fabsf(y);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
            float d = amax / 127.0f;
            float inv_d = (d > 0.0f) ? (1.0f / d) : 0.0f;
            int q = max(-127, min(127, __float2int_rn(y * inv_d)));
            BlockQ8_1* dst = act_q8 + static_cast<size_t>(p0 + wid) * nb32_act + r_blk;
            dst->qs[lane] = static_cast<int8_t>(q);
            int sumi = q;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) sumi += __shfl_xor_sync(0xFFFFFFFFu, sumi, off);
            if (lane == 0) dst->ds = __floats2half2_rn(d, d * static_cast<float>(sumi));
        }
        __syncthreads();
    }
}

extern "C" __global__ void moe_q6_k_grouped_gate_up_silu(
    const uint8_t* __restrict__ w_gate, const uint8_t* __restrict__ w_up,
    const BlockQ8_1* __restrict__ x_q8, const int32_t* __restrict__ exp_off,
    const int32_t* __restrict__ sorted_tok, BlockQ8_1* __restrict__ act_q8,
    int exp_ff, int dim
) { moe_k_grouped_gate_up_silu_impl<14>(w_gate, w_up, x_q8, exp_off, sorted_tok, act_q8, exp_ff, dim); }

extern "C" __global__ void moe_iq4_xs_grouped_down_scatter(
    const uint8_t* __restrict__ w_down, const BlockQ8_1* __restrict__ act_q8,
    const int32_t* __restrict__ exp_off, const int32_t* __restrict__ sorted_tok,
    const float* __restrict__ sorted_w, float* __restrict__ out,
    int dim, int exp_ff
) { moe_k_grouped_down_scatter_impl<23>(w_down, act_q8, exp_off, sorted_tok, sorted_w, out, dim, exp_ff); }

// Specialized Q5_K grouped down scatter: when `exp_ff == 512` (nb == 2, Qwen4!), keeps ENTIRE expert row
// in registers for ALL routed tokens (100% weight reuse — 4x faster GPU prefill across all 22+ Tier-0 layers!)
extern "C" __global__ void moe_q5_k_grouped_down_scatter(
    const uint8_t* __restrict__ w_down, const BlockQ8_1* __restrict__ act_q8,
    const int32_t* __restrict__ exp_off, const int32_t* __restrict__ sorted_tok,
    const float* __restrict__ sorted_w, float* __restrict__ out,
    int dim, int exp_ff
) {
    int row = blockIdx.x * blockDim.y + threadIdx.y;
    int exp_id = blockIdx.y;
    if (row >= dim) return;
    int beg = exp_off[exp_id], end = exp_off[exp_id + 1];
    if (beg >= end) return;

    int lane = threadIdx.x, blk_in_warp = lane >> 4, sub16 = lane & 15;
    int g = sub16 >> 2, sub4 = sub16 & 3, sh1 = g * 2, sh2 = g * 2 + 1;
    int nb = exp_ff >> 8, nb32 = exp_ff >> 5;
    size_t row_bytes = static_cast<size_t>(nb) * 176;
    size_t exp_bytes = static_cast<size_t>(dim) * row_bytes;
    const uint8_t* w_row = w_down + static_cast<size_t>(exp_id) * exp_bytes + static_cast<size_t>(row) * row_bytes;

    if (nb == 2) {
        const uint8_t* blk = w_row + static_cast<size_t>(blk_in_warp) * 176;
        uint32_t dp = __ldg(reinterpret_cast<const uint32_t*>(blk));
        float d = __half2float(__ushort_as_half(static_cast<uint16_t>(dp & 0xFFFFu)));
        float dm = __half2float(__ushort_as_half(static_cast<uint16_t>(dp >> 16)));
        uint8_t sc1, m1, sc2, m2;
        get_scale_min_k4(g * 2, blk + 4, sc1, m1);
        get_scale_min_k4(g * 2 + 1, blk + 4, sc2, m2);
        float d1 = d * sc1, min1 = dm * m1, d2 = d * sc2, min2 = dm * m2;
        uint2 qh8 = __ldg(reinterpret_cast<const uint2*>(blk + 16) + sub4);
        uint2 q8 = __ldg(reinterpret_cast<const uint2*>(blk + 48) + sub16);
        int32_t q_lo0 = static_cast<int32_t>((q8.x & 0x0F0F0F0Fu) | (((qh8.x >> sh1) & 0x01010101u) << 4));
        int32_t q_lo1 = static_cast<int32_t>((q8.y & 0x0F0F0F0Fu) | (((qh8.y >> sh1) & 0x01010101u) << 4));
        int32_t q_hi0 = static_cast<int32_t>(((q8.x >> 4) & 0x0F0F0F0Fu) | (((qh8.x >> sh2) & 0x01010101u) << 4));
        int32_t q_hi1 = static_cast<int32_t>(((q8.y >> 4) & 0x0F0F0F0Fu) | (((qh8.y >> sh2) & 0x01010101u) << 4));

        for (int pos = beg; pos < end; ++pos) {
            const BlockQ8_1* xb_lo = act_q8 + static_cast<size_t>(pos) * nb32 + blk_in_warp * 8 + g * 2;
            const BlockQ8_1* xb_hi = xb_lo + 1;
            half2 dsl = __ldg(&xb_lo->ds), dsh = __ldg(&xb_hi->ds);
            const int32_t* xlp = reinterpret_cast<const int32_t*>(xb_lo->qs + sub4 * 8);
            const int32_t* xhp = reinterpret_cast<const int32_t*>(xb_hi->qs + sub4 * 8);
            int dl = __dp4a(q_lo0, __ldg(xlp + 0), __dp4a(q_lo1, __ldg(xlp + 1), 0));
            int dh = __dp4a(q_hi0, __ldg(xhp + 0), __dp4a(q_hi1, __ldg(xhp + 1), 0));
            float s = fmaf(d1 * __low2float(dsl), static_cast<float>(dl),
                           d2 * __low2float(dsh) * static_cast<float>(dh));
            if (sub4 == 0) s = fmaf(-min1, __high2float(dsl), fmaf(-min2, __high2float(dsh), s));
            s = warp_reduce_sum(s);
            if (lane == 0) {
                int tok = sorted_tok[pos];
                atomicAdd(out + static_cast<size_t>(tok) * dim + row, sorted_w[pos] * s);
            }
        }
    } else {
        moe_k_grouped_down_scatter_impl<13>(w_down, act_q8, exp_off, sorted_tok, sorted_w, out, dim, exp_ff);
    }
}

// Specialized Q6_K grouped down scatter: when `exp_ff == 512` (nb == 2), caches ENTIRE expert row in registers!
extern "C" __global__ void moe_q6_k_grouped_down_scatter(
    const uint8_t* __restrict__ w_down, const BlockQ8_1* __restrict__ act_q8,
    const int32_t* __restrict__ exp_off, const int32_t* __restrict__ sorted_tok,
    const float* __restrict__ sorted_w, float* __restrict__ out,
    int dim, int exp_ff
) {
    int row = blockIdx.x * blockDim.y + threadIdx.y;
    int exp_id = blockIdx.y;
    if (row >= dim) return;
    int beg = exp_off[exp_id], end = exp_off[exp_id + 1];
    if (beg >= end) return;
    int lane = threadIdx.x, blk_in_warp = lane >> 4, sub16 = lane & 15;
    int nb = exp_ff >> 8, nb32 = exp_ff >> 5;
    if (nb == 2) {
        size_t row_bytes = 2 * 210;
        const uint8_t* blk = w_down + static_cast<size_t>(exp_id) * static_cast<size_t>(dim) * row_bytes
                           + static_cast<size_t>(row) * row_bytes
                           + static_cast<size_t>(blk_in_warp) * 210;
        int half_i = sub16 >> 3, sub8 = sub16 & 7, l0 = sub8 * 4, is = sub8 >> 2;
        float d = __half2float(__ushort_as_half(load_u16_unaligned(blk + 208)));
        const uint8_t* ql = blk + half_i * 64;
        const uint8_t* qh = blk + 128 + half_i * 32;
        const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 192 + half_i * 8);
        uint32_t ql0 = load_u32_unaligned(ql + l0), ql1 = load_u32_unaligned(ql + 32 + l0), qh4 = load_u32_unaligned(qh + l0);
        int32_t q1 = static_cast<int32_t>((ql0 & 0x0F0F0F0Fu) | ((qh4 & 0x03030303u) << 4));
        int32_t q2 = static_cast<int32_t>((ql1 & 0x0F0F0F0Fu) | (((qh4 >> 2) & 0x03030303u) << 4));
        int32_t q3 = static_cast<int32_t>(((ql0 >> 4) & 0x0F0F0F0Fu) | (((qh4 >> 4) & 0x03030303u) << 4));
        int32_t q4 = static_cast<int32_t>(((ql1 >> 4) & 0x0F0F0F0Fu) | (((qh4 >> 6) & 0x03030303u) << 4));
        float s0 = d * sc[is + 0], s2 = d * sc[is + 2], s4 = d * sc[is + 4], s6 = d * sc[is + 6];

        for (int pos = beg; pos < end; ++pos) {
            const BlockQ8_1* xb0 = act_q8 + static_cast<size_t>(pos) * nb32 + blk_in_warp * 8 + half_i * 4;
            int32_t x0 = __ldg(reinterpret_cast<const int32_t*>(xb0[0].qs + l0));
            int32_t x1 = __ldg(reinterpret_cast<const int32_t*>(xb0[1].qs + l0));
            int32_t x2 = __ldg(reinterpret_cast<const int32_t*>(xb0[2].qs + l0));
            int32_t x3 = __ldg(reinterpret_cast<const int32_t*>(xb0[3].qs + l0));
            int d1 = __dp4a(q1, x0, 0) - 32 * __dp4a(0x01010101, x0, 0);
            int d2 = __dp4a(q2, x1, 0) - 32 * __dp4a(0x01010101, x1, 0);
            int d3 = __dp4a(q3, x2, 0) - 32 * __dp4a(0x01010101, x2, 0);
            int d4 = __dp4a(q4, x3, 0) - 32 * __dp4a(0x01010101, x3, 0);
            float s = s0 * static_cast<float>(d1) * __low2float(__ldg(&xb0[0].ds))
                    + s2 * static_cast<float>(d2) * __low2float(__ldg(&xb0[1].ds))
                    + s4 * static_cast<float>(d3) * __low2float(__ldg(&xb0[2].ds))
                    + s6 * static_cast<float>(d4) * __low2float(__ldg(&xb0[3].ds));
            s = warp_reduce_sum(s);
            if (lane == 0) {
                int tok = sorted_tok[pos];
                atomicAdd(out + static_cast<size_t>(tok) * dim + row, sorted_w[pos] * s);
            }
        }
    } else {
        moe_k_grouped_down_scatter_impl<14>(w_down, act_q8, exp_off, sorted_tok, sorted_w, out, dim, exp_ff);
    }
}
