// Native AMD RDNA3 (gfx1100, Wave32) HIP NN Kernels for MimicDuo-ROCm
// Zero-spill Wave32 vectorized kernels with 100% hipGraph capture compatibility.

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <math.h>
#include <stdint.h>

static constexpr float kInvSqrt2 = 0.70710678118654752440f;
static constexpr float kSqrt2    = 1.41421356237309504880f;

__device__ __forceinline__ float bf16_to_f32(uint16_t h) {
    return __uint_as_float(static_cast<uint32_t>(h) << 16);
}

__device__ __forceinline__ uint16_t f32_to_bf16(float f) {
    uint32_t u = __float_as_uint(f);
    uint32_t lsb = (u >> 16) & 1U;
    return static_cast<uint16_t>((u + 0x7fffU + lsb) >> 16);
}

__device__ __forceinline__ void ld_bf16x8(const uint16_t* ptr, float out[8]) {
    uint4 v = *reinterpret_cast<const uint4*>(ptr);
    out[0] = bf16_to_f32(static_cast<uint16_t>(v.x & 0xffffU));
    out[1] = bf16_to_f32(static_cast<uint16_t>(v.x >> 16));
    out[2] = bf16_to_f32(static_cast<uint16_t>(v.y & 0xffffU));
    out[3] = bf16_to_f32(static_cast<uint16_t>(v.y >> 16));
    out[4] = bf16_to_f32(static_cast<uint16_t>(v.z & 0xffffU));
    out[5] = bf16_to_f32(static_cast<uint16_t>(v.z >> 16));
    out[6] = bf16_to_f32(static_cast<uint16_t>(v.w & 0xffffU));
    out[7] = bf16_to_f32(static_cast<uint16_t>(v.w >> 16));
}

__device__ __forceinline__ void st_bf16x8(uint16_t* ptr, const float in[8]) {
    uint4 v;
    v.x = static_cast<uint32_t>(f32_to_bf16(in[0])) | (static_cast<uint32_t>(f32_to_bf16(in[1])) << 16);
    v.y = static_cast<uint32_t>(f32_to_bf16(in[2])) | (static_cast<uint32_t>(f32_to_bf16(in[3])) << 16);
    v.z = static_cast<uint32_t>(f32_to_bf16(in[4])) | (static_cast<uint32_t>(f32_to_bf16(in[5])) << 16);
    v.w = static_cast<uint32_t>(f32_to_bf16(in[6])) | (static_cast<uint32_t>(f32_to_bf16(in[7])) << 16);
    *reinterpret_cast<uint4*>(ptr) = v;
}

__device__ __forceinline__ void unpack_u4_bf16(uint4 v, float out[8]) {
    out[0] = bf16_to_f32(static_cast<uint16_t>(v.x & 0xffffU));
    out[1] = bf16_to_f32(static_cast<uint16_t>(v.x >> 16));
    out[2] = bf16_to_f32(static_cast<uint16_t>(v.y & 0xffffU));
    out[3] = bf16_to_f32(static_cast<uint16_t>(v.y >> 16));
    out[4] = bf16_to_f32(static_cast<uint16_t>(v.z & 0xffffU));
    out[5] = bf16_to_f32(static_cast<uint16_t>(v.z >> 16));
    out[6] = bf16_to_f32(static_cast<uint16_t>(v.w & 0xffffU));
    out[7] = bf16_to_f32(static_cast<uint16_t>(v.w >> 16));
}

__device__ __forceinline__ void ld_bf16x4(const uint16_t* ptr, float out[4]) {
    uint2 v = *reinterpret_cast<const uint2*>(ptr);
    out[0] = bf16_to_f32(static_cast<uint16_t>(v.x & 0xffffU));
    out[1] = bf16_to_f32(static_cast<uint16_t>(v.x >> 16));
    out[2] = bf16_to_f32(static_cast<uint16_t>(v.y & 0xffffU));
    out[3] = bf16_to_f32(static_cast<uint16_t>(v.y >> 16));
}

__device__ __forceinline__ void st_bf16x4(uint16_t* ptr, const float in[4]) {
    uint2 v;
    v.x = static_cast<uint32_t>(f32_to_bf16(in[0])) | (static_cast<uint32_t>(f32_to_bf16(in[1])) << 16);
    v.y = static_cast<uint32_t>(f32_to_bf16(in[2])) | (static_cast<uint32_t>(f32_to_bf16(in[3])) << 16);
    *reinterpret_cast<uint2*>(ptr) = v;
}

__device__ __forceinline__ float warp_sum32(float v) {
    v += __shfl_xor(v, 16, 32);
    v += __shfl_xor(v, 8, 32);
    v += __shfl_xor(v, 4, 32);
    v += __shfl_xor(v, 2, 32);
    v += __shfl_xor(v, 1, 32);
    return v;
}

__device__ __forceinline__ float warp_max32(float v) {
    v = fmaxf(v, __shfl_xor(v, 16, 32));
    v = fmaxf(v, __shfl_xor(v, 8, 32));
    v = fmaxf(v, __shfl_xor(v, 4, 32));
    v = fmaxf(v, __shfl_xor(v, 2, 32));
    v = fmaxf(v, __shfl_xor(v, 1, 32));
    return v;
}

template <int NWARPS>
__device__ __forceinline__ float block_sum1_1sync(float v, float* smem) {
    v = warp_sum32(v);
    if constexpr (NWARPS == 1) return v;
    const int wid = threadIdx.x >> 5;
    const int lid = threadIdx.x & 31;
    if (lid == 0) smem[wid] = v;
    __syncthreads();
    float s = 0.0f;
    #pragma unroll
    for (int i = 0; i < NWARPS; ++i) s += smem[i];
    return s;
}

template <int NWARPS>
__device__ __forceinline__ void block_sum2_1sync(float& v0, float& v1, float* smem) {
    v0 = warp_sum32(v0);
    v1 = warp_sum32(v1);
    if constexpr (NWARPS == 1) return;
    const int wid = threadIdx.x >> 5;
    const int lid = threadIdx.x & 31;
    if (lid == 0) {
        smem[wid] = v0;
        smem[NWARPS + wid] = v1;
    }
    __syncthreads();
    float s0 = 0.0f, s1 = 0.0f;
    #pragma unroll
    for (int i = 0; i < NWARPS; ++i) {
        s0 += smem[i];
        s1 += smem[NWARPS + i];
    }
    v0 = s0;
    v1 = s1;
}

// ============================================================================
// 1. UnitLayerNorm Sym-Butterfly Forward (Persistent Wave32, Parseval-exact)
// ============================================================================
template <int THREADS, int ELEMS_PER_THR, bool ACT_SILU, bool ADD_RES, bool SAVE_STATS>
__launch_bounds__(THREADS)
__global__ void k_unit_ln_fwd_sym(
    const uint16_t* __restrict__ ZPM,
    const float* __restrict__ W,
    const float* __restrict__ B,
    const uint16_t* __restrict__ RESPM,
    uint16_t* __restrict__ YPM,
    float* __restrict__ MEAN_out,
    float* __restrict__ RSTD_out,
    int B_rows,
    int M,
    int grid_per_e,
    int64_t sz_e,
    int64_t sz_pm,
    int64_t sy_e,
    int64_t sy_pm,
    int64_t sr_e,
    int64_t sr_pm,
    float eps
) {
    constexpr int NWARPS = THREADS / 32;
    __shared__ float smem[2 * NWARPS];

    const int pid = blockIdx.x;
    const int e = pid / grid_per_e;
    const int local_pid = pid - e * grid_per_e;
    const int tid = threadIdx.x;

    // Cache w, b in registers across persistent rows (ELEMS_PER_THR is 4 or 8)
    float w_reg[ELEMS_PER_THR];
    float b_reg[ELEMS_PER_THR];
    const float* w_base = W + static_cast<int64_t>(e) * (2 * M);
    const float* b_base = B + static_cast<int64_t>(e) * (2 * M);

    #pragma unroll
    for (int g = 0; g < ELEMS_PER_THR / 4; ++g) {
        const int off = (g * THREADS + tid) * 4;
        if (off < M) {
            float4 w4 = *reinterpret_cast<const float4*>(w_base + off);
            float4 b4 = *reinterpret_cast<const float4*>(b_base + off);
            w_reg[g * 4 + 0] = w4.x; w_reg[g * 4 + 1] = w4.y; w_reg[g * 4 + 2] = w4.z; w_reg[g * 4 + 3] = w4.w;
            b_reg[g * 4 + 0] = b4.x; b_reg[g * 4 + 1] = b4.y; b_reg[g * 4 + 2] = b4.z; b_reg[g * 4 + 3] = b4.w;
        } else {
            w_reg[g * 4 + 0] = w_reg[g * 4 + 1] = w_reg[g * 4 + 2] = w_reg[g * 4 + 3] = 0.0f;
            b_reg[g * 4 + 0] = b_reg[g * 4 + 1] = b_reg[g * 4 + 2] = b_reg[g * 4 + 3] = 0.0f;
        }
    }

    const uint16_t* zp_e = ZPM + static_cast<int64_t>(e) * sz_e;
    const uint16_t* zm_e = zp_e + sz_pm;
    uint16_t* yp_e = YPM + static_cast<int64_t>(e) * sy_e;
    uint16_t* ym_e = yp_e + sy_pm;
    const uint16_t* rp_e = ADD_RES ? (RESPM + static_cast<int64_t>(e) * sr_e) : nullptr;
    const uint16_t* rm_e = ADD_RES ? (rp_e + sr_pm) : nullptr;
    const int64_t mr_base = static_cast<int64_t>(e) * B_rows;
    const float inv_d = 0.5f / static_cast<float>(M);
    const float mean_scale = kInvSqrt2 / static_cast<float>(M);

    for (int r = local_pid; r < B_rows; r += grid_per_e) {
        const int64_t row_base = static_cast<int64_t>(r) * M;
        float zp_reg[ELEMS_PER_THR];
        float zm_reg[ELEMS_PER_THR];
        float sum_zp = 0.0f;

        #pragma unroll
        for (int g = 0; g < ELEMS_PER_THR / 4; ++g) {
            const int off = (g * THREADS + tid) * 4;
            if (off < M) {
                ld_bf16x4(zp_e + row_base + off, &zp_reg[g * 4]);
                ld_bf16x4(zm_e + row_base + off, &zm_reg[g * 4]);
                sum_zp += zp_reg[g * 4 + 0] + zp_reg[g * 4 + 1] + zp_reg[g * 4 + 2] + zp_reg[g * 4 + 3];
            }
        }

        // Exact Hadamard identity: sum(x0) + sum(x1) == sqrt(2) * sum(zp)
        const float mean = block_sum1_1sync<NWARPS>(sum_zp, smem) * mean_scale;
        const float mean_s2 = kSqrt2 * mean;

        // Exact Parseval identity: (x0 - mean)^2 + (x1 - mean)^2 == (zp - sqrt(2)*mean)^2 + zm^2
        float sum_sq = 0.0f;
        #pragma unroll
        for (int g = 0; g < ELEMS_PER_THR / 4; ++g) {
            const int off = (g * THREADS + tid) * 4;
            if (off < M) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float zpc = zp_reg[g * 4 + j] - mean_s2;
                    const float zmv = zm_reg[g * 4 + j];
                    sum_sq = fmaf(zpc, zpc, fmaf(zmv, zmv, sum_sq));
                }
            }
        }
        // Separate smem slot (smem + NWARPS) avoids extra barrier before next block_sum1!
        const float var = block_sum1_1sync<NWARPS>(sum_sq, smem + NWARPS) * inv_d;
        const float rstd = rsqrtf(var + eps);

        if constexpr (SAVE_STATS) {
            if (tid == 0) {
                MEAN_out[mr_base + r] = mean;
                RSTD_out[mr_base + r] = rstd;
            }
        }

        #pragma unroll
        for (int g = 0; g < ELEMS_PER_THR / 4; ++g) {
            const int off = (g * THREADS + tid) * 4;
            if (off < M) {
                float yp_out[4], ym_out[4];
                float rp_v[4], rm_v[4];
                if constexpr (ADD_RES) {
                    ld_bf16x4(rp_e + row_base + off, rp_v);
                    ld_bf16x4(rm_e + row_base + off, rm_v);
                }
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float zpc = zp_reg[g * 4 + j] - mean_s2;
                    const float zmv = zm_reg[g * 4 + j];
                    const float xc0 = kInvSqrt2 * (zpc + zmv);
                    const float xc1 = kInvSqrt2 * (zpc - zmv);
                    const float wv = w_reg[g * 4 + j];
                    const float bv = b_reg[g * 4 + j];
                    const float u0 = fmaf(xc0 * rstd, wv, bv);
                    const float u1 = fmaf(xc1 * rstd, wv, bv);
                    float a0, a1;
                    if constexpr (ACT_SILU) {
                        a0 = u0 / (1.0f + expf(-u0));
                        a1 = u1 / (1.0f + expf(-u1));
                    } else {
                        a0 = u0;
                        a1 = u1;
                    }
                    float yp = kInvSqrt2 * (a0 + a1);
                    float ym = kInvSqrt2 * (a0 - a1);
                    if constexpr (ADD_RES) {
                        yp += rp_v[j];
                        ym += rm_v[j];
                    }
                    yp_out[j] = yp;
                    ym_out[j] = ym;
                }
                st_bf16x4(yp_e + row_base + off, yp_out);
                st_bf16x4(ym_e + row_base + off, ym_out);
            }
        }
        if constexpr (NWARPS > 1) {
            __syncthreads(); // ensure smem is safe for next persistent row
        }
    }
}

// ============================================================================
// 2. UnitLayerNorm Sym-Butterfly Backward (Zero-Spill Persistent Wave32)
// ============================================================================
template <int THREADS, int ELEMS_PER_THR, bool ACT_SILU, int MODE>
__launch_bounds__(THREADS)
__global__ void k_unit_ln_bwd_sym(
    const uint16_t* __restrict__ GYPM,
    const uint16_t* __restrict__ ZPM,
    const float* __restrict__ W,
    const float* __restrict__ B,
    const float* __restrict__ MEAN,
    const float* __restrict__ RSTD,
    uint16_t* __restrict__ GZPM,
    float* __restrict__ DW,
    float* __restrict__ DB,
    float* __restrict__ PDW,
    float* __restrict__ PDB,
    int B_rows,
    int M,
    int grid_per_e,
    int64_t sgy_e,
    int64_t sgy_pm,
    int64_t sz_e,
    int64_t sz_pm,
    int64_t sgz_e,
    int64_t sgz_pm
) {
    constexpr int NWARPS = THREADS / 32;
    __shared__ float smem[2 * NWARPS];

    const int pid = blockIdx.x;
    const int e = pid / grid_per_e;
    const int local_pid = pid - e * grid_per_e;
    const int tid = threadIdx.x;

    float w_reg[ELEMS_PER_THR];
    float b_reg[ELEMS_PER_THR];
    float dw_acc[ELEMS_PER_THR];
    float db_acc[ELEMS_PER_THR];

    const float* w_base = W + static_cast<int64_t>(e) * (2 * M);
    const float* b_base = B + static_cast<int64_t>(e) * (2 * M);

    #pragma unroll
    for (int g = 0; g < ELEMS_PER_THR / 4; ++g) {
        const int off = (g * THREADS + tid) * 4;
        if (off < M) {
            float4 w4 = *reinterpret_cast<const float4*>(w_base + off);
            float4 b4 = *reinterpret_cast<const float4*>(b_base + off);
            w_reg[g * 4 + 0] = w4.x; w_reg[g * 4 + 1] = w4.y; w_reg[g * 4 + 2] = w4.z; w_reg[g * 4 + 3] = w4.w;
            b_reg[g * 4 + 0] = b4.x; b_reg[g * 4 + 1] = b4.y; b_reg[g * 4 + 2] = b4.z; b_reg[g * 4 + 3] = b4.w;
        } else {
            w_reg[g * 4 + 0] = w_reg[g * 4 + 1] = w_reg[g * 4 + 2] = w_reg[g * 4 + 3] = 0.0f;
            b_reg[g * 4 + 0] = b_reg[g * 4 + 1] = b_reg[g * 4 + 2] = b_reg[g * 4 + 3] = 0.0f;
        }
        if constexpr (MODE > 0) {
            dw_acc[g * 4 + 0] = dw_acc[g * 4 + 1] = dw_acc[g * 4 + 2] = dw_acc[g * 4 + 3] = 0.0f;
            db_acc[g * 4 + 0] = db_acc[g * 4 + 1] = db_acc[g * 4 + 2] = db_acc[g * 4 + 3] = 0.0f;
        }
    }

    const uint16_t* zp_e = ZPM + static_cast<int64_t>(e) * sz_e;
    const uint16_t* zm_e = zp_e + sz_pm;
    const uint16_t* gyp_e = GYPM + static_cast<int64_t>(e) * sgy_e;
    const uint16_t* gym_e = gyp_e + sgy_pm;
    uint16_t* gzp_e = GZPM + static_cast<int64_t>(e) * sgz_e;
    uint16_t* gzm_e = gzp_e + sgz_pm;
    const int64_t mr_base = static_cast<int64_t>(e) * B_rows;
    const float inv_d = 0.5f / static_cast<float>(M);

    for (int r = local_pid; r < B_rows; r += grid_per_e) {
        const int64_t row_base = static_cast<int64_t>(r) * M;
        const float mean = MEAN[mr_base + r];
        const float rstd = RSTD[mr_base + r];
        const float mean_s2 = kSqrt2 * mean;

        float xh0_r[ELEMS_PER_THR], xh1_r[ELEMS_PER_THR];
        float gxh0_r[ELEMS_PER_THR], gxh1_r[ELEMS_PER_THR];
        float c1_t = 0.0f, c2_t = 0.0f;

        #pragma unroll
        for (int g = 0; g < ELEMS_PER_THR / 4; ++g) {
            const int off = (g * THREADS + tid) * 4;
            if (off < M) {
                float zp[4], zm[4], gyp[4], gym[4];
                ld_bf16x4(zp_e + row_base + off, zp);
                ld_bf16x4(zm_e + row_base + off, zm);
                ld_bf16x4(gyp_e + row_base + off, gyp);
                ld_bf16x4(gym_e + row_base + off, gym);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float zpc = zp[j] - mean_s2;
                    const float xh0 = (kInvSqrt2 * (zpc + zm[j])) * rstd;
                    const float xh1 = (kInvSqrt2 * (zpc - zm[j])) * rstd;
                    const float gy0 = kInvSqrt2 * (gyp[j] + gym[j]);
                    const float gy1 = kInvSqrt2 * (gyp[j] - gym[j]);
                    const float wv = w_reg[g * 4 + j];
                    const float bv = b_reg[g * 4 + j];
                    float gu0, gu1;
                    if constexpr (ACT_SILU) {
                        const float u0 = fmaf(xh0, wv, bv);
                        const float s0 = 1.0f / (1.0f + expf(-u0));
                        gu0 = gy0 * (s0 * fmaf(u0, 1.0f - s0, 1.0f));
                        const float u1 = fmaf(xh1, wv, bv);
                        const float s1 = 1.0f / (1.0f + expf(-u1));
                        gu1 = gy1 * (s1 * fmaf(u1, 1.0f - s1, 1.0f));
                    } else {
                        gu0 = gy0;
                        gu1 = gy1;
                    }
                    if constexpr (MODE > 0) {
                        dw_acc[g * 4 + j] = fmaf(0.5f, fmaf(gu0, xh0, gu1 * xh1), dw_acc[g * 4 + j]);
                        db_acc[g * 4 + j] = fmaf(0.5f, gu0 + gu1, db_acc[g * 4 + j]);
                    }
                    const float gxh0 = gu0 * wv;
                    const float gxh1 = gu1 * wv;
                    xh0_r[g * 4 + j] = xh0;
                    xh1_r[g * 4 + j] = xh1;
                    gxh0_r[g * 4 + j] = gxh0;
                    gxh1_r[g * 4 + j] = gxh1;
                    c1_t += gxh0 + gxh1;
                    c2_t = fmaf(gxh0, xh0, fmaf(gxh1, xh1, c2_t));
                }
            }
        }

        block_sum2_1sync<NWARPS>(c1_t, c2_t, smem);
        const float c1 = c1_t * inv_d;
        const float c2 = c2_t * inv_d;

        #pragma unroll
        for (int g = 0; g < ELEMS_PER_THR / 4; ++g) {
            const int off = (g * THREADS + tid) * 4;
            if (off < M) {
                float gxp[4], gxm[4];
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float gx0 = rstd * (gxh0_r[g * 4 + j] - c1 - xh0_r[g * 4 + j] * c2);
                    const float gx1 = rstd * (gxh1_r[g * 4 + j] - c1 - xh1_r[g * 4 + j] * c2);
                    gxp[j] = kInvSqrt2 * (gx0 + gx1);
                    gxm[j] = kInvSqrt2 * (gx0 - gx1);
                }
                st_bf16x4(gzp_e + row_base + off, gxp);
                st_bf16x4(gzm_e + row_base + off, gxm);
            }
        }
        if constexpr (NWARPS > 1) {
            __syncthreads();
        }
    }

    if constexpr (MODE == 1) {
        float* dw_e = DW + static_cast<int64_t>(e) * (2 * M);
        float* db_e = DB + static_cast<int64_t>(e) * (2 * M);
        #pragma unroll
        for (int g = 0; g < ELEMS_PER_THR / 4; ++g) {
            const int off = (g * THREADS + tid) * 4;
            if (off < M) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float dwv = dw_acc[g * 4 + j];
                    const float dbv = db_acc[g * 4 + j];
                    atomicAdd(dw_e + off + j, dwv);
                    atomicAdd(dw_e + M + off + j, dwv);
                    atomicAdd(db_e + off + j, dbv);
                    atomicAdd(db_e + M + off + j, dbv);
                }
            }
        }
    } else if constexpr (MODE == 2) {
        float* pdw_p = PDW + static_cast<int64_t>(pid) * M;
        float* pdb_p = PDB + static_cast<int64_t>(pid) * M;
        #pragma unroll
        for (int g = 0; g < ELEMS_PER_THR / 4; ++g) {
            const int off = (g * THREADS + tid) * 4;
            if (off < M) {
                float4 dw4 = make_float4(dw_acc[g * 4 + 0], dw_acc[g * 4 + 1], dw_acc[g * 4 + 2], dw_acc[g * 4 + 3]);
                float4 db4 = make_float4(db_acc[g * 4 + 0], db_acc[g * 4 + 1], db_acc[g * 4 + 2], db_acc[g * 4 + 3]);
                *reinterpret_cast<float4*>(pdw_p + off) = dw4;
                *reinterpret_cast<float4*>(pdb_p + off) = db4;
            }
        }
    } else if constexpr (MODE == 3) {
        float* pdw_p = PDW + static_cast<int64_t>(pid) * M;
        float* pdb_p = PDB + static_cast<int64_t>(pid) * M;
        #pragma unroll
        for (int g = 0; g < ELEMS_PER_THR / 4; ++g) {
            const int off = (g * THREADS + tid) * 4;
            if (off < M) {
                float4 dw_old = *reinterpret_cast<const float4*>(pdw_p + off);
                float4 db_old = *reinterpret_cast<const float4*>(pdb_p + off);
                dw_old.x += dw_acc[g * 4 + 0]; dw_old.y += dw_acc[g * 4 + 1]; dw_old.z += dw_acc[g * 4 + 2]; dw_old.w += dw_acc[g * 4 + 3];
                db_old.x += db_acc[g * 4 + 0]; db_old.y += db_acc[g * 4 + 1]; db_old.z += db_acc[g * 4 + 2]; db_old.w += db_acc[g * 4 + 3];
                *reinterpret_cast<float4*>(pdw_p + off) = dw_old;
                *reinterpret_cast<float4*>(pdb_p + off) = db_old;
            }
        }
    }
}

// ============================================================================
// 3. HL-Gauss CE + dLogits (Wave32 1-lane-per-bin, 8 warps/CTA, ~40x faster!)
// ============================================================================
template <bool IN_BF16, bool OUT_BF16, bool HAS_VALID>
__launch_bounds__(256)
__global__ void k_hlg_target_val_ce_dlogits(
    const void* __restrict__ PRED_LOGITS,
    const float* __restrict__ TARGET_VAL,
    const float* __restrict__ VALID,
    const float* __restrict__ SUPPORT,
    void* __restrict__ DLOGITS_OUT,
    float* __restrict__ LOSS_OUT,
    float* __restrict__ QMEAN_OUT,
    int B_rows,
    int K,
    float v_min,
    float v_max,
    float bin_w,
    float inv_sqrt2_sigma,
    float loss_weight
) {
    constexpr int NWARPS = 8;
    __shared__ float smem[2 * NWARPS];

    const int wid = threadIdx.x >> 5;
    const int lid = threadIdx.x & 31;
    const int global_warp = blockIdx.x * NWARPS + wid;
    const int total_warps = gridDim.x * NWARPS;

    const bool active_k = (lid < K);
    const float supp = active_k ? SUPPORT[lid] : 0.0f;
    const float e_lo = v_min + static_cast<float>(lid) * bin_w;
    const float e_hi = e_lo + bin_w;
    const float inv_n = 1.0f / (2.0f * static_cast<float>(B_rows));

    const uint16_t* pred16 = static_cast<const uint16_t*>(PRED_LOGITS);
    const float* pred32 = static_cast<const float*>(PRED_LOGITS);
    uint16_t* out16 = static_cast<uint16_t*>(DLOGITS_OUT);
    float* out32 = static_cast<float*>(DLOGITS_OUT);

    float loss_acc = 0.0f;
    float qmean_acc = 0.0f;

    for (int b = global_warp; b < B_rows; b += total_warps) {
        const float w_v = HAS_VALID ? VALID[b] : 1.0f;
        const float y = fminf(fmaxf(TARGET_VAL[b], v_min), v_max);
        float tp_raw = 0.0f;
        if (active_k) {
            const float cdf_hi = erff((e_hi - y) * inv_sqrt2_sigma);
            const float cdf_lo = erff((e_lo - y) * inv_sqrt2_sigma);
            tp_raw = fmaxf(0.5f * (cdf_hi - cdf_lo), 0.0f);
        }
        const float tp_sum = fmaxf(warp_sum32(tp_raw), 1e-12f);
        const float tp = tp_raw / tp_sum;
        const float grad_s = inv_n * loss_weight * w_v;

        const int64_t off0 = static_cast<int64_t>(b) * K + lid;
        const int64_t off1 = static_cast<int64_t>(B_rows + b) * K + lid;

        // Critic 0
        float z0 = -1e9f;
        if (active_k) z0 = IN_BF16 ? bf16_to_f32(pred16[off0]) : pred32[off0];
        const float zm0 = warp_max32(z0);
        const float ez0 = active_k ? expf(z0 - zm0) : 0.0f;
        const float se0 = warp_sum32(ez0);
        const float p0 = ez0 / se0;
        const float lp0 = z0 - zm0 - logf(se0);
        const float loss0 = -warp_sum32(active_k ? tp * lp0 : 0.0f);
        const float qv0 = warp_sum32(p0 * supp);
        const float dz0 = (p0 - tp) * grad_s;

        // Critic 1
        float z1 = -1e9f;
        if (active_k) z1 = IN_BF16 ? bf16_to_f32(pred16[off1]) : pred32[off1];
        const float zm1 = warp_max32(z1);
        const float ez1 = active_k ? expf(z1 - zm1) : 0.0f;
        const float se1 = warp_sum32(ez1);
        const float p1 = ez1 / se1;
        const float lp1 = z1 - zm1 - logf(se1);
        const float loss1 = -warp_sum32(active_k ? tp * lp1 : 0.0f);
        const float qv1 = warp_sum32(p1 * supp);
        const float dz1 = (p1 - tp) * grad_s;

        if (active_k) {
            if constexpr (OUT_BF16) {
                out16[off0] = f32_to_bf16(dz0);
                out16[off1] = f32_to_bf16(dz1);
            } else {
                out32[off0] = dz0;
                out32[off1] = dz1;
            }
        }
        if (lid == 0) {
            loss_acc += (loss0 + loss1) * inv_n * w_v;
            qmean_acc += (qv0 + qv1) * inv_n;
        }
    }

    if (lid == 0) {
        smem[wid] = loss_acc;
        smem[NWARPS + wid] = qmean_acc;
    }
    __syncthreads();
    if (wid == 0 && lid == 0) {
        float sl = 0.0f, sq = 0.0f;
        #pragma unroll
        for (int i = 0; i < NWARPS; ++i) {
            sl += smem[i];
            sq += smem[NWARPS + i];
        }
        atomicAdd(LOSS_OUT, sl);
        atomicAdd(QMEAN_OUT, sq);
    }
}

// ============================================================================
// 4. Fill Sparse Goal (1 Wave32 warp per (b, g), compute ONCE for A & C!)
// ============================================================================
template <bool REF_FP16, bool OUT_BF16, bool WRITE_A, bool WRITE_C>
__launch_bounds__(128)
__global__ void k_fill_sparse_goal_bones(
    const int32_t* __restrict__ FRAME,
    const int32_t* __restrict__ REF_LAST,
    const void* __restrict__ REF_ptr,
    const int32_t* __restrict__ GOAL_OFFSETS,
    const float* __restrict__ Q0,
    void* __restrict__ AOBS,
    void* __restrict__ COBS,
    int B_rows,
    int G_steps,
    int64_t A_stride,
    int64_t A_gref_off,
    int64_t C_stride,
    int64_t C_gref_off
) {
    const int wid = threadIdx.x >> 5;
    const int lid = threadIdx.x & 31;
    const int pair_idx = blockIdx.x * 4 + wid;
    if (pair_idx >= B_rows * G_steps) return;

    const int b = pair_idx / G_steps;
    const int g = pair_idx - b * G_steps;
    const int32_t f0 = FRAME[b];
    const int32_t flast = REF_LAST[f0];
    const int32_t fg = min(f0 + GOAL_OFFSETS[g], flast);
    const int64_t row = static_cast<int64_t>(fg) * 71;

    const __half* ref16 = static_cast<const __half*>(REF_ptr);
    const float* ref32 = static_cast<const float*>(REF_ptr);
    auto ld_ref = [&](int col) -> float {
        return REF_FP16 ? __half2float(ref16[row + col]) : ref32[row + col];
    };

    uint16_t* a16 = static_cast<uint16_t*>(AOBS);
    float* a32 = static_cast<float*>(AOBS);
    uint16_t* c16 = static_cast<uint16_t*>(COBS);
    float* c32 = static_cast<float*>(COBS);

    const int64_t a_off = static_cast<int64_t>(b) * A_stride + A_gref_off + static_cast<int64_t>(g) * 68;
    const int64_t c_off = static_cast<int64_t>(b) * C_stride + C_gref_off + static_cast<int64_t>(g) * 68;

    auto st_both = [&](int idx, float val) {
        if constexpr (OUT_BF16) {
            uint16_t h = f32_to_bf16(val);
            if constexpr (WRITE_A) a16[a_off + idx] = h;
            if constexpr (WRITE_C) c16[c_off + idx] = h;
        } else {
            if constexpr (WRITE_A) a32[a_off + idx] = val;
            if constexpr (WRITE_C) c32[c_off + idx] = val;
        }
    };

    if (lid < 29) {
        const float qj = ld_ref(7 + lid);
        const float qd = ld_ref(42 + lid);
        st_both(lid, qj - Q0[lid]);
        st_both(29 + lid, qd * 0.2f);
    }
    if (lid == 0) {
        const float pz = ld_ref(2);
        float qw = ld_ref(3), qx = ld_ref(4), qy = ld_ref(5), qz = ld_ref(6);
        const float inv_n = rsqrtf(fmaxf(qw * qw + qx * qx + qy * qy + qz * qz, 1e-12f));
        qw *= inv_n; qx *= inv_n; qy *= inv_n; qz *= inv_n;

        const float gx = -2.0f * (qx * qz - qw * qy);
        const float gy = -2.0f * (qy * qz + qw * qx);
        const float gz =  2.0f * (qx * qx + qy * qy) - 1.0f;

        const float rwx = ld_ref(39), rwy = ld_ref(40), rwz = ld_ref(41);
        const float tx = 2.0f * ((-qy) * rwz - (-qz) * rwy);
        const float ty = 2.0f * ((-qz) * rwx - (-qx) * rwz);
        const float tz = 2.0f * ((-qx) * rwy - (-qy) * rwx);
        const float wbx = 0.5f * (rwx + qw * tx + ((-qy) * tz - (-qz) * ty));
        const float wby = 0.5f * (rwy + qw * ty + ((-qz) * tx - (-qx) * tz));
        const float wbz = 0.5f * (rwz + qw * tz + ((-qx) * ty - (-qy) * tx));

        const float rvx = ld_ref(36), rvy = ld_ref(37), rvz = ld_ref(38);
        const float ya = 2.0f * (qw * qz + qx * qy);
        const float yb = 1.0f - 2.0f * (qy * qy + qz * qz);
        const float yaw = atan2f(ya, yb);
        float sy, cy;
        __sincosf(yaw, &sy, &cy);
        const float lhx =  cy * rvx + sy * rvy;
        const float lhy = -sy * rvx + cy * rvy;
        const float lhz = rvz;

        st_both(58, gx);  st_both(59, gy);  st_both(60, gz);
        st_both(61, wbx); st_both(62, wby); st_both(63, wbz);
        st_both(64, lhx); st_both(65, lhy); st_both(66, lhz);
        st_both(67, pz);
    }
}

// ============================================================================
// 5. NorMuon Prep Sym / SqSum / RMS Accum (Persistent low-atomic Wave32!)
// ============================================================================
template <bool OUT_BF16>
__launch_bounds__(256)
__global__ void k_normuon_prep_sym(
    const float* __restrict__ G,
    float* __restrict__ M_buf,
    void* __restrict__ UV_ptr,
    float* __restrict__ SQ,
    const float* __restrict__ INF_ptr,
    const float* __restrict__ GS_ptr,
    float mom,
    int HM,
    int HK,
    int grid_r
) {
    constexpr int NWARPS = 8;
    __shared__ float smem[NWARPS];

    const int n_idx = blockIdx.x;
    const int r_blk = blockIdx.y;
    const int tid = threadIdx.x;
    const bool ok = (*INF_ptr <= 0.5f);
    const float gs = *GS_ptr;
    const float one_m_mom = 1.0f - mom;
    const int64_t K = 2 * static_cast<int64_t>(HK);
    const int64_t mat_stride = (2 * static_cast<int64_t>(HM)) * K;
    const int64_t uv_stride = static_cast<int64_t>(HM) * HK;

    uint16_t* uv16 = static_cast<uint16_t*>(UV_ptr);
    float* uv32 = static_cast<float*>(UV_ptr);
    float sq_acc = 0.0f;

    for (int row = r_blk; row < HM; row += grid_r) {
        const int64_t base_top = n_idx * mat_stride + static_cast<int64_t>(row) * K;
        const int64_t base_bot = n_idx * mat_stride + static_cast<int64_t>(row + HM) * K;
        const int64_t u_base = static_cast<int64_t>(2 * n_idx) * uv_stride + static_cast<int64_t>(row) * HK;
        const int64_t v_base = static_cast<int64_t>(2 * n_idx + 1) * uv_stride + static_cast<int64_t>(row) * HK;

        if ((HK & 3) == 0) {
            for (int c = tid * 4; c < HK; c += 256 * 4) {
                float4 ga4 = *reinterpret_cast<const float4*>(G + base_top + c);
                float4 gb4 = *reinterpret_cast<const float4*>(G + base_top + HK + c);
                float4 ma4 = *reinterpret_cast<const float4*>(M_buf + base_top + c);
                float4 mb4 = *reinterpret_cast<const float4*>(M_buf + base_top + HK + c);

                float ga[4] = {ga4.x * gs, ga4.y * gs, ga4.z * gs, ga4.w * gs};
                float gb[4] = {gb4.x * gs, gb4.y * gs, gb4.z * gs, gb4.w * gs};
                float ma[4] = {ma4.x, ma4.y, ma4.z, ma4.w};
                float mb[4] = {mb4.x, mb4.y, mb4.z, mb4.w};
                float mn_a[4], mn_b[4], u[4], v[4];
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    mn_a[j] = fmaf(mom, ma[j], one_m_mom * ga[j]);
                    mn_b[j] = fmaf(mom, mb[j], one_m_mom * gb[j]);
                    const float na = fmaf(mom, mn_a[j] - ga[j], ga[j]);
                    const float nb = fmaf(mom, mn_b[j] - gb[j], gb[j]);
                    u[j] = na + nb;
                    v[j] = na - nb;
                    if constexpr (!OUT_BF16) {
                        sq_acc = fmaf(u[j], u[j], fmaf(v[j], v[j], sq_acc));
                    }
                }
                if (ok) {
                    float4 o_a = make_float4(mn_a[0], mn_a[1], mn_a[2], mn_a[3]);
                    float4 o_b = make_float4(mn_b[0], mn_b[1], mn_b[2], mn_b[3]);
                    *reinterpret_cast<float4*>(M_buf + base_top + c) = o_a;
                    *reinterpret_cast<float4*>(M_buf + base_top + HK + c) = o_b;
                    *reinterpret_cast<float4*>(M_buf + base_bot + c) = o_b;
                    *reinterpret_cast<float4*>(M_buf + base_bot + HK + c) = o_a;
                }
                if constexpr (OUT_BF16) {
                    st_bf16x4(uv16 + u_base + c, u);
                    st_bf16x4(uv16 + v_base + c, v);
                } else {
                    *reinterpret_cast<float4*>(uv32 + u_base + c) = make_float4(u[0], u[1], u[2], u[3]);
                    *reinterpret_cast<float4*>(uv32 + v_base + c) = make_float4(v[0], v[1], v[2], v[3]);
                }
            }
        } else {
            for (int c = tid; c < HK; c += 256) {
                const float ga = G[base_top + c] * gs;
                const float gb = G[base_top + HK + c] * gs;
                const float ma = M_buf[base_top + c];
                const float mb = M_buf[base_top + HK + c];
                const float mn_a = fmaf(mom, ma, one_m_mom * ga);
                const float mn_b = fmaf(mom, mb, one_m_mom * gb);
                const float na = fmaf(mom, mn_a - ga, ga);
                const float nb = fmaf(mom, mn_b - gb, gb);
                if (ok) {
                    M_buf[base_top + c] = mn_a;
                    M_buf[base_top + HK + c] = mn_b;
                    M_buf[base_bot + c] = mn_b;
                    M_buf[base_bot + HK + c] = mn_a;
                }
                const float u = na + nb;
                const float v = na - nb;
                if constexpr (OUT_BF16) {
                    uv16[u_base + c] = f32_to_bf16(u);
                    uv16[v_base + c] = f32_to_bf16(v);
                } else {
                    sq_acc = fmaf(u, u, fmaf(v, v, sq_acc));
                    uv32[u_base + c] = u;
                    uv32[v_base + c] = v;
                }
            }
        }
    }

    if constexpr (!OUT_BF16) {
        const float s = block_sum1_1sync<NWARPS>(sq_acc, smem);
        if (tid == 0) atomicAdd(SQ + n_idx, s);
    }
}

__launch_bounds__(256)
__global__ void k_normuon_sq_sum_bf16(
    const uint16_t* __restrict__ X_BF16,
    float* __restrict__ SQ,
    int HM,
    int HK,
    int grid_r
) {
    constexpr int NWARPS = 8;
    __shared__ float smem[NWARPS];
    const int n_idx = blockIdx.x;
    const int r_blk = blockIdx.y;
    const int tid = threadIdx.x;
    const int64_t uv_stride = static_cast<int64_t>(HM) * HK;
    float acc = 0.0f;

    for (int row = r_blk; row < HM; row += grid_r) {
        const int64_t u_base = static_cast<int64_t>(2 * n_idx) * uv_stride + static_cast<int64_t>(row) * HK;
        const int64_t v_base = static_cast<int64_t>(2 * n_idx + 1) * uv_stride + static_cast<int64_t>(row) * HK;
        if ((HK & 3) == 0) {
            for (int c = tid * 4; c < HK; c += 256 * 4) {
                float u[4], v[4];
                ld_bf16x4(X_BF16 + u_base + c, u);
                ld_bf16x4(X_BF16 + v_base + c, v);
                #pragma unroll
                for (int j = 0; j < 4; ++j) acc = fmaf(u[j], u[j], fmaf(v[j], v[j], acc));
            }
        } else {
            for (int c = tid; c < HK; c += 256) {
                const float u = bf16_to_f32(X_BF16[u_base + c]);
                const float v = bf16_to_f32(X_BF16[v_base + c]);
                acc = fmaf(u, u, fmaf(v, v, acc));
            }
        }
    }
    const float s = block_sum1_1sync<NWARPS>(acc, smem);
    if (tid == 0) atomicAdd(SQ + n_idx, s);
}

__launch_bounds__(256)
__global__ void k_normuon_rms_accum(
    const uint16_t* __restrict__ X_BF16,
    float* __restrict__ ROW_SQ,
    float* __restrict__ TOT_SQ,
    int HM,
    int HK,
    float scale_d,
    int grid_r
) {
    constexpr int NWARPS = 8;
    __shared__ float smem[NWARPS];
    const int n_idx = blockIdx.x;
    const int r_blk = blockIdx.y;
    const int tid = threadIdx.x;
    const int64_t uv_stride = static_cast<int64_t>(HM) * HK;
    const float inv_hm = 1.0f / static_cast<float>(HM);
    float tot_acc = 0.0f;

    for (int row = r_blk; row < HM; row += grid_r) {
        const int64_t u_base = static_cast<int64_t>(2 * n_idx) * uv_stride + static_cast<int64_t>(row) * HK;
        const int64_t v_base = static_cast<int64_t>(2 * n_idx + 1) * uv_stride + static_cast<int64_t>(row) * HK;
        float rsq = 0.0f;
        if ((HK & 3) == 0) {
            for (int c = tid * 4; c < HK; c += 256 * 4) {
                float u[4], v[4];
                ld_bf16x4(X_BF16 + u_base + c, u);
                ld_bf16x4(X_BF16 + v_base + c, v);
                #pragma unroll
                for (int j = 0; j < 4; ++j) rsq = fmaf(u[j], u[j], fmaf(v[j], v[j], rsq));
            }
        } else {
            for (int c = tid; c < HK; c += 256) {
                const float u = bf16_to_f32(X_BF16[u_base + c]);
                const float v = bf16_to_f32(X_BF16[v_base + c]);
                rsq = fmaf(u, u, fmaf(v, v, rsq));
            }
        }
        const float row_sum = block_sum1_1sync<NWARPS>(rsq, smem);
        if (tid == 0) {
            const float rmsq = row_sum * scale_d;
            ROW_SQ[n_idx * HM + row] = rmsq;
            tot_acc += rmsq * inv_hm;
        }
        __syncthreads();
    }
    if (tid == 0) atomicAdd(TOT_SQ + n_idx, tot_acc);
}

__launch_bounds__(256)
__global__ void k_normuon_rms_accum_white(
    const uint16_t* __restrict__ U_BF16,
    const uint16_t* __restrict__ B_BF16,
    float* __restrict__ USQ,
    float* __restrict__ BSQ,
    float* __restrict__ ROW_SQ,
    float* __restrict__ TOT_SQ,
    int HM,
    int HK,
    float scale_d,
    int grid_r
) {
    constexpr int NWARPS = 8;
    __shared__ float smem[2 * NWARPS];
    const int n_idx = blockIdx.x;
    const int r_blk = blockIdx.y;
    const int tid = threadIdx.x;
    const int64_t uv_stride = static_cast<int64_t>(HM) * HK;
    const float inv_hm = 1.0f / static_cast<float>(HM);
    float u_acc = 0.0f, b_acc = 0.0f, tot_acc = 0.0f;

    for (int row = r_blk; row < HM; row += grid_r) {
        const int64_t p_base = static_cast<int64_t>(2 * n_idx) * uv_stride + static_cast<int64_t>(row) * HK;
        const int64_t m_base = static_cast<int64_t>(2 * n_idx + 1) * uv_stride + static_cast<int64_t>(row) * HK;
        float usq = 0.0f, bsq = 0.0f;
        if ((HK & 3) == 0) {
            for (int c = tid * 4; c < HK; c += 256 * 4) {
                float up[4], um[4], bp[4], bm[4];
                ld_bf16x4(U_BF16 + p_base + c, up);
                ld_bf16x4(U_BF16 + m_base + c, um);
                ld_bf16x4(B_BF16 + p_base + c, bp);
                ld_bf16x4(B_BF16 + m_base + c, bm);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    usq = fmaf(up[j], up[j], fmaf(um[j], um[j], usq));
                    bsq = fmaf(bp[j], bp[j], fmaf(bm[j], bm[j], bsq));
                }
            }
        } else {
            for (int c = tid; c < HK; c += 256) {
                const float up = bf16_to_f32(U_BF16[p_base + c]);
                const float um = bf16_to_f32(U_BF16[m_base + c]);
                const float bp = bf16_to_f32(B_BF16[p_base + c]);
                const float bm = bf16_to_f32(B_BF16[m_base + c]);
                usq = fmaf(up, up, fmaf(um, um, usq));
                bsq = fmaf(bp, bp, fmaf(bm, bm, bsq));
            }
        }
        block_sum2_1sync<NWARPS>(usq, bsq, smem);
        if (tid == 0) {
            const float rmsq = bsq * scale_d;
            ROW_SQ[n_idx * HM + row] = rmsq;
            tot_acc += rmsq * inv_hm;
            u_acc += usq;
            b_acc += bsq;
        }
        __syncthreads();
    }
    if (tid == 0) {
        atomicAdd(TOT_SQ + n_idx, tot_acc);
        atomicAdd(USQ + n_idx, u_acc);
        atomicAdd(BSQ + n_idx, b_acc);
    }
}

// ============================================================================
// 6. UnitRMS Backward Sym-Gen (D <= 2048, Zero-Spill Persistent Wave32)
// ============================================================================
template <int MAX_ELEMS, int MODE, bool DO_GX, bool SHARED_X, bool FUSE_OBS_BWD, bool HAS_GX_SCALE, bool X_BF16>
__launch_bounds__(256)
__global__ void k_unit_rms_bwd_sym_gen(
    const uint16_t* __restrict__ GYP,
    const uint16_t* __restrict__ GYM,
    const void* __restrict__ X_ptr,
    const float* __restrict__ W,
    const float* __restrict__ RRMS,
    const int32_t* __restrict__ RKP,
    const int32_t* __restrict__ RKM,
    const float* __restrict__ RCP,
    const float* __restrict__ RCM,
    float* __restrict__ GX,
    const float* __restrict__ OBS_ISTD,
    float* __restrict__ DW,
    float* __restrict__ PDW,
    int B_rows,
    int D,
    int Dp_pad,
    int Dm_pad,
    int grid_per_e,
    float obs_clip_lim,
    float gx_scale
) {
    constexpr int NWARPS = 8;
    __shared__ float smem[NWARPS];

    const int pid = blockIdx.x;
    const int e = pid / grid_per_e;
    const int local_pid = pid - e * grid_per_e;
    const int tid = threadIdx.x;

    int32_t kp_r[MAX_ELEMS], km_r[MAX_ELEMS];
    float cp_r[MAX_ELEMS], cm_r[MAX_ELEMS];
    float w_r[MAX_ELEMS], istd_r[MAX_ELEMS], dw_acc[MAX_ELEMS];

    const float* w_e = W + static_cast<int64_t>(e) * D;
    #pragma unroll
    for (int i = 0; i < MAX_ELEMS; ++i) {
        const int idx = i * 256 + tid;
        if (idx < D) {
            kp_r[i] = RKP[idx];
            km_r[i] = RKM[idx];
            cp_r[i] = RCP[idx];
            cm_r[i] = RCM[idx];
            if constexpr (DO_GX) {
                w_r[i] = w_e[idx];
                if constexpr (FUSE_OBS_BWD) istd_r[i] = OBS_ISTD[idx];
            }
        }
        if constexpr (MODE > 0) dw_acc[i] = 0.0f;
    }

    const int64_t ebase = static_cast<int64_t>(e) * B_rows;
    const int64_t x_ebase = SHARED_X ? 0 : ebase;
    const uint16_t* x16 = static_cast<const uint16_t*>(X_ptr);
    const float* x32 = static_cast<const float*>(X_ptr);
    const float inv_d = 1.0f / static_cast<float>(D);

    for (int r = local_pid; r < B_rows; r += grid_per_e) {
        const int64_t p_row = (ebase + r) * Dp_pad;
        const int64_t m_row = (ebase + r) * Dm_pad;
        const int64_t x_row = (x_ebase + r) * D;
        const float rrms = RRMS[ebase + r];

        float x_v[MAX_ELEMS], xh_v[MAX_ELEMS], gxh_v[MAX_ELEMS];
        float c2_t = 0.0f;

        #pragma unroll
        for (int i = 0; i < MAX_ELEMS; ++i) {
            const int idx = i * 256 + tid;
            if (idx < D) {
                const float gyp = bf16_to_f32(GYP[p_row + kp_r[i]]);
                const float gym = bf16_to_f32(GYM[m_row + km_r[i]]);
                const float gy = fmaf(cp_r[i], gyp, cm_r[i] * gym);
                const float xv = X_BF16 ? bf16_to_f32(x16[x_row + idx]) : x32[x_row + idx];
                const float xh = xv * rrms;
                if constexpr (MODE > 0) dw_acc[i] = fmaf(gy, xh, dw_acc[i]);
                if constexpr (DO_GX) {
                    const float gxh = gy * w_r[i];
                    x_v[i] = xv;
                    xh_v[i] = xh;
                    gxh_v[i] = gxh;
                    c2_t = fmaf(gxh, xh, c2_t);
                }
            }
        }

        if constexpr (DO_GX) {
            const float c2 = block_sum1_1sync<NWARPS>(c2_t, smem) * inv_d;
            const int64_t gx_row = (ebase + r) * D;
            #pragma unroll
            for (int i = 0; i < MAX_ELEMS; ++i) {
                const int idx = i * 256 + tid;
                if (idx < D) {
                    float gx = rrms * (gxh_v[i] - xh_v[i] * c2);
                    if constexpr (FUSE_OBS_BWD) {
                        gx = (fabsf(x_v[i]) < obs_clip_lim) ? (gx * istd_r[i]) : 0.0f;
                    }
                    if constexpr (HAS_GX_SCALE) gx *= gx_scale;
                    GX[gx_row + idx] = gx;
                }
            }
            __syncthreads();
        }
    }

    if constexpr (MODE == 1) {
        float* dw_e = DW + static_cast<int64_t>(e) * D;
        #pragma unroll
        for (int i = 0; i < MAX_ELEMS; ++i) {
            const int idx = i * 256 + tid;
            if (idx < D) atomicAdd(dw_e + idx, dw_acc[i]);
        }
    } else if constexpr (MODE == 2) {
        float* pdw_p = PDW + static_cast<int64_t>(pid) * D;
        #pragma unroll
        for (int i = 0; i < MAX_ELEMS; ++i) {
            const int idx = i * 256 + tid;
            if (idx < D) pdw_p[idx] = dw_acc[i];
        }
    } else if constexpr (MODE == 3) {
        float* pdw_p = PDW + static_cast<int64_t>(pid) * D;
        #pragma unroll
        for (int i = 0; i < MAX_ELEMS; ++i) {
            const int idx = i * 256 + tid;
            if (idx < D) pdw_p[idx] += dw_acc[i];
        }
    }
}

// ============================================================================
// 7. Actor Emb-RMS Bwd Sym Hoist (Zero-Spill Persistent Wave32)
// ============================================================================
template <int MAX_ELEMS, int MODE, bool WRITE_D_OBS, bool FUSE_OBS_BWD, bool HAS_INV_SCALE>
__launch_bounds__(256)
__global__ void k_actor_emb_rms_bwd_sym_hoist(
    const uint16_t* __restrict__ GYP,
    const uint16_t* __restrict__ GYM,
    const uint16_t* __restrict__ X_IN,
    const float* __restrict__ W,
    const float* __restrict__ RRMS,
    const int32_t* __restrict__ RKP,
    const int32_t* __restrict__ RKM,
    const float* __restrict__ RCP,
    const float* __restrict__ RCM,
    const float* __restrict__ OBS_ISTD,
    float* __restrict__ D_OBS_OUT,
    float* __restrict__ GZ_POST,
    float* __restrict__ DW,
    float* __restrict__ PDW,
    int B_rows,
    int D,
    int PROP_DIM,
    int DIRECT_DIM,
    int Z_DIM,
    int Dp_pad,
    int Dm_pad,
    int64_t D_OBS_STRIDE,
    int grid_n,
    float obs_clip_lim,
    float inv_g_scale
) {
    constexpr int NWARPS = 8;
    __shared__ float smem[NWARPS];

    const int pid = blockIdx.x;
    const int tid = threadIdx.x;

    int32_t kp_r[MAX_ELEMS], km_r[MAX_ELEMS];
    float cp_r[MAX_ELEMS], cm_r[MAX_ELEMS];
    float w_r[MAX_ELEMS], istd_r[MAX_ELEMS], dw_acc[MAX_ELEMS];

    #pragma unroll
    for (int i = 0; i < MAX_ELEMS; ++i) {
        const int idx = i * 256 + tid;
        if (idx < D) {
            kp_r[i] = RKP[idx];
            km_r[i] = RKM[idx];
            cp_r[i] = RCP[idx];
            cm_r[i] = RCM[idx];
            w_r[i] = W[idx];
            if constexpr (WRITE_D_OBS && FUSE_OBS_BWD) {
                istd_r[i] = (idx < PROP_DIM) ? OBS_ISTD[idx] : 1.0f;
            }
        }
        if constexpr (MODE > 0) dw_acc[i] = 0.0f;
    }

    const float inv_d = 1.0f / static_cast<float>(D);

    for (int r = pid; r < B_rows; r += grid_n) {
        const int64_t p_row = static_cast<int64_t>(r) * Dp_pad;
        const int64_t m_row = static_cast<int64_t>(r) * Dm_pad;
        const int64_t x_row = static_cast<int64_t>(r) * D;
        const float rrms = RRMS[r];

        float x_v[MAX_ELEMS], xh_v[MAX_ELEMS], gxh_v[MAX_ELEMS];
        float c2_t = 0.0f;

        #pragma unroll
        for (int i = 0; i < MAX_ELEMS; ++i) {
            const int idx = i * 256 + tid;
            if (idx < D) {
                const float gyp = bf16_to_f32(GYP[p_row + kp_r[i]]);
                const float gym = bf16_to_f32(GYM[m_row + km_r[i]]);
                const float gy = fmaf(cp_r[i], gyp, cm_r[i] * gym);
                const float xv = bf16_to_f32(X_IN[x_row + idx]);
                const float xh = xv * rrms;
                if constexpr (MODE > 0) dw_acc[i] = fmaf(gy, xh, dw_acc[i]);
                const float gxh = gy * w_r[i];
                x_v[i] = xv;
                xh_v[i] = xh;
                gxh_v[i] = gxh;
                c2_t = fmaf(gxh, xh, c2_t);
            }
        }

        const float c2 = block_sum1_1sync<NWARPS>(c2_t, smem) * inv_d;
        const int64_t gz_row = static_cast<int64_t>(r) * Z_DIM;
        const int64_t do_row = static_cast<int64_t>(r) * D_OBS_STRIDE;

        #pragma unroll
        for (int i = 0; i < MAX_ELEMS; ++i) {
            const int idx = i * 256 + tid;
            if (idx < D) {
                const float gx = rrms * (gxh_v[i] - xh_v[i] * c2);
                if (idx >= DIRECT_DIM) {
                    GZ_POST[gz_row + (idx - DIRECT_DIM)] = gx;
                }
                if constexpr (WRITE_D_OBS) {
                    if (idx < PROP_DIM) {
                        float gp = gx;
                        if constexpr (FUSE_OBS_BWD) {
                            gp = (fabsf(x_v[i]) < obs_clip_lim) ? (gp * istd_r[i]) : 0.0f;
                        }
                        if constexpr (HAS_INV_SCALE) gp *= inv_g_scale;
                        D_OBS_OUT[do_row + idx] = gp;
                    }
                }
            }
        }
        __syncthreads();
    }

    if constexpr (MODE == 1) {
        #pragma unroll
        for (int i = 0; i < MAX_ELEMS; ++i) {
            const int idx = i * 256 + tid;
            if (idx < D) atomicAdd(DW + idx, dw_acc[i]);
        }
    } else if constexpr (MODE == 2) {
        float* pdw_p = PDW + static_cast<int64_t>(pid) * D;
        #pragma unroll
        for (int i = 0; i < MAX_ELEMS; ++i) {
            const int idx = i * 256 + tid;
            if (idx < D) pdw_p[idx] = dw_acc[i];
        }
    } else if constexpr (MODE == 3) {
        float* pdw_p = PDW + static_cast<int64_t>(pid) * D;
        #pragma unroll
        for (int i = 0; i < MAX_ELEMS; ++i) {
            const int idx = i * 256 + tid;
            if (idx < D) pdw_p[idx] += dw_acc[i];
        }
    }
}

// ============================================================================
// 8. Packed Policy Head Backward (4 Wave32 warps/CTA, 1 warp per row!)
// ============================================================================
template <int HEAD_MODE, bool HAS_DLOGP, bool DETERMINISTIC, bool HAS_GSCALE, int MODE>
__launch_bounds__(128)
__global__ void k_packed_policy_head_bwd(
    const float* __restrict__ DACT,
    const float* __restrict__ DLOGP,
    const float* __restrict__ EPS,
    const float* __restrict__ ACT,
    const float* __restrict__ RAW,
    const float* __restrict__ LSTD,
    const float* __restrict__ TH,
    uint16_t* __restrict__ DMSRAW_PAD,
    float* __restrict__ DMB,
    float* __restrict__ DSB,
    float* __restrict__ PDMB,
    float* __restrict__ PDSB,
    int B_rows,
    int A_dim,
    int A_pad,
    float mean_scale,
    float std_scale,
    float log_std_min,
    float log_std_max,
    float beta,
    float grad_scale,
    int grid_g
) {
    constexpr int NWARPS = 4;
    __shared__ float smem_mb[NWARPS][32];
    __shared__ float smem_sb[NWARPS][32];

    const int pid = blockIdx.x;
    const int wid = threadIdx.x >> 5;
    const int lid = threadIdx.x & 31;
    const bool m_a = (lid < A_dim);
    const bool m_pad = (lid < A_pad);
    const float half_span = 0.5f * (log_std_max - log_std_min);

    float dmb_acc = 0.0f;
    float dsb_acc = 0.0f;

    for (int r = pid * NWARPS + wid; r < B_rows; r += grid_g * NWARPS) {
        float d_mean = 0.0f, d_raw_ls = 0.0f;
        if (m_a) {
            const int64_t off = static_cast<int64_t>(r) * A_dim + lid;
            float da = DACT[off];
            if constexpr (HAS_GSCALE) da *= grad_scale;

            if constexpr (HEAD_MODE == 1) {
                if constexpr (DETERMINISTIC) {
                    d_mean = da;
                    d_raw_ls = 0.0f;
                } else {
                    float dlp = HAS_DLOGP ? DLOGP[r] : 0.0f;
                    if constexpr (HAS_GSCALE) dlp *= grad_scale;
                    const float eps = EPS[off];
                    const float std = expf(LSTD[off]);
                    const float th = TH[off];
                    d_mean = da;
                    const float d_lstd = fmaf(da, std * eps, -dlp);
                    d_raw_ls = d_lstd * (half_span * (1.0f - th * th));
                }
            } else if constexpr (HEAD_MODE == 0) {
                const float act = ACT[off];
                if constexpr (DETERMINISTIC) {
                    d_mean = da * (1.0f - act * act);
                    d_raw_ls = 0.0f;
                } else {
                    float dlp = HAS_DLOGP ? DLOGP[r] : 0.0f;
                    if constexpr (HAS_GSCALE) dlp *= grad_scale;
                    const float eps = EPS[off];
                    const float std = expf(LSTD[off]);
                    const float th = TH[off];
                    const float d_raw = fmaf(da, 1.0f - act * act, dlp * (2.0f * act));
                    d_mean = d_raw;
                    const float d_lstd = fmaf(d_raw, std * eps, -dlp);
                    d_raw_ls = d_lstd * (half_span * (1.0f - th * th));
                }
            } else {
                const float one_m_b = 1.0f - beta;
                const float raw_a = RAW[off];
                const float t = tanhf(raw_a);
                const float e = expf(-2.0f * fabsf(raw_a));
                const float sech2 = (4.0f * e) / ((1.0f + e) * (1.0f + e));
                const float f_prime = fmaf(one_m_b, sech2, beta);
                if constexpr (DETERMINISTIC) {
                    d_mean = da * f_prime;
                    d_raw_ls = 0.0f;
                } else {
                    float dlp = HAS_DLOGP ? DLOGP[r] : 0.0f;
                    if constexpr (HAS_GSCALE) dlp *= grad_scale;
                    const float eps = EPS[off];
                    const float std = expf(LSTD[off]);
                    const float th = TH[off];
                    const float d_neg_ldj = (2.0f * one_m_b * t * sech2) / fmaxf(f_prime, 1e-30f);
                    const float d_raw = fmaf(da, f_prime, dlp * d_neg_ldj);
                    d_mean = d_raw;
                    const float d_lstd = fmaf(d_raw, std * eps, -dlp);
                    d_raw_ls = d_lstd * (half_span * (1.0f - th * th));
                }
            }
            if constexpr (MODE > 0) {
                dmb_acc += d_mean;
                dsb_acc += d_raw_ls;
            }
        }
        if (m_pad) {
            const int64_t pad_base = static_cast<int64_t>(r) * (2 * A_pad);
            DMSRAW_PAD[pad_base + lid] = f32_to_bf16(m_a ? (d_mean * mean_scale) : 0.0f);
            DMSRAW_PAD[pad_base + A_pad + lid] = f32_to_bf16(m_a ? (d_raw_ls * std_scale) : 0.0f);
        }
    }

    if constexpr (MODE > 0) {
        smem_mb[wid][lid] = dmb_acc;
        smem_sb[wid][lid] = dsb_acc;
        __syncthreads();
        if (wid == 0 && m_a) {
            const float mb_s = smem_mb[0][lid] + smem_mb[1][lid] + smem_mb[2][lid] + smem_mb[3][lid];
            const float sb_s = smem_sb[0][lid] + smem_sb[1][lid] + smem_sb[2][lid] + smem_sb[3][lid];
            if constexpr (MODE == 1) {
                atomicAdd(DMB + lid, mb_s);
                atomicAdd(DSB + lid, sb_s);
            } else if constexpr (MODE == 2) {
                const int64_t poff = static_cast<int64_t>(pid) * A_dim + lid;
                PDMB[poff] = mb_s;
                PDSB[poff] = sb_s;
            } else if constexpr (MODE == 3) {
                const int64_t poff = static_cast<int64_t>(pid) * A_dim + lid;
                PDMB[poff] += mb_s;
                PDSB[poff] += sb_s;
            }
        }
    }
}

// ============================================================================
// 9. Add Sym dW Swap & Gen (Vectorized float4 / uint2 Wave32!)
// ============================================================================
__launch_bounds__(256)
__global__ void k_add_sym_dw_swap_vec4(
    const uint16_t* __restrict__ GPM,
    float* __restrict__ G32,
    int E_num,
    int M,
    int K
) {
    const int64_t k4 = K >> 2;
    const int64_t total = static_cast<int64_t>(E_num) * M * k4;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (idx >= total) return;

    const int64_t em = idx / k4;
    const int k = static_cast<int>(idx - em * k4) << 2;
    const int e = static_cast<int>(em / M);
    const int m = static_cast<int>(em - static_cast<int64_t>(e) * M);

    const int64_t p_base = (static_cast<int64_t>(e) * 2 * M + m) * K + k;
    const int64_t m_base = ((static_cast<int64_t>(e) * 2 + 1) * M + m) * K + k;
    float gp[4], gm[4];
    ld_bf16x4(GPM + p_base, gp);
    ld_bf16x4(GPM + m_base, gm);
    float4 da = make_float4(0.5f * (gp[0] + gm[0]), 0.5f * (gp[1] + gm[1]), 0.5f * (gp[2] + gm[2]), 0.5f * (gp[3] + gm[3]));
    float4 db = make_float4(0.5f * (gp[0] - gm[0]), 0.5f * (gp[1] - gm[1]), 0.5f * (gp[2] - gm[2]), 0.5f * (gp[3] - gm[3]));

    const int64_t top_base = (static_cast<int64_t>(e) * (2 * M) + m) * (2 * K);
    const int64_t bot_base = (static_cast<int64_t>(e) * (2 * M) + m + M) * (2 * K);

    auto add4 = [](float* p, const float4& d) {
        float4 v = *reinterpret_cast<const float4*>(p);
        v.x += d.x; v.y += d.y; v.z += d.z; v.w += d.w;
        *reinterpret_cast<float4*>(p) = v;
    };
    add4(G32 + top_base + k, da);
    add4(G32 + top_base + K + k, db);
    add4(G32 + bot_base + k, db);
    add4(G32 + bot_base + K + k, da);
}

__launch_bounds__(256)
__global__ void k_add_sym_dw_gen(
    const uint16_t* __restrict__ GP,
    const uint16_t* __restrict__ GM,
    const int32_t* __restrict__ RKP,
    const int32_t* __restrict__ RKM,
    const float* __restrict__ RCP,
    const float* __restrict__ RCM,
    float* __restrict__ G32,
    int E_num,
    int M,
    int D,
    int Dp_pad,
    int Dm_pad
) {
    const int64_t total = static_cast<int64_t>(E_num) * M * D;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (idx >= total) return;

    const int64_t em = idx / D;
    const int d = static_cast<int>(idx - em * D);
    const int e = static_cast<int>(em / M);
    const int m = static_cast<int>(em - static_cast<int64_t>(e) * M);

    const float gp = bf16_to_f32(GP[em * Dp_pad + RKP[d]]);
    const float gm = bf16_to_f32(GM[em * Dm_pad + RKM[d]]);
    const float tp = RCP[d] * gp;
    const float tm = RCM[d] * gm;
    const float d_top = kInvSqrt2 * (tp + tm);
    const float d_bot = kInvSqrt2 * (tp - tm);

    const int64_t top_base = (static_cast<int64_t>(e) * (2 * M) + m) * D + d;
    const int64_t bot_base = (static_cast<int64_t>(e) * (2 * M) + m + M) * D + d;
    G32[top_base] += d_top;
    G32[bot_base] += d_bot;
}


// ============================================================================
// V2.1: Multi-Row Warp-Per-Row UnitLayerNorm Fwd (M=128/256, 0 syncthreads!)
// ============================================================================
template <int EPT, bool ACT_SILU, bool ADD_RES, bool SAVE_STATS>
__launch_bounds__(128)
__global__ void k_unit_ln_fwd_sym_warp(
    const uint16_t* __restrict__ ZPM,
    const float* __restrict__ W,
    const float* __restrict__ B,
    const uint16_t* __restrict__ RESPM,
    uint16_t* __restrict__ YPM,
    float* __restrict__ MEAN_out,
    float* __restrict__ RSTD_out,
    int B_rows,
    int M,
    int grid_per_e,
    int64_t sz_e,
    int64_t sz_pm,
    int64_t sy_e,
    int64_t sy_pm,
    int64_t sr_e,
    int64_t sr_pm,
    float eps
) {
    constexpr int NWARPS = 4;
    const int pid = blockIdx.x;
    const int e = pid / grid_per_e;
    const int local_pid = pid - e * grid_per_e;
    const int wid = threadIdx.x >> 5;
    const int lid = threadIdx.x & 31;
    const int r = local_pid * NWARPS + wid;
    if (r >= B_rows) return;

    const int off = lid * EPT;
    const float* w_base = W + static_cast<int64_t>(e) * (2 * M);
    const float* b_base = B + static_cast<int64_t>(e) * (2 * M);
    float w_reg[EPT], b_reg[EPT];
    if constexpr (EPT == 4) {
        float4 w4 = *reinterpret_cast<const float4*>(w_base + off);
        float4 b4 = *reinterpret_cast<const float4*>(b_base + off);
        w_reg[0] = w4.x; w_reg[1] = w4.y; w_reg[2] = w4.z; w_reg[3] = w4.w;
        b_reg[0] = b4.x; b_reg[1] = b4.y; b_reg[2] = b4.z; b_reg[3] = b4.w;
    } else {
        float4 w4a = *reinterpret_cast<const float4*>(w_base + off);
        float4 w4b = *reinterpret_cast<const float4*>(w_base + off + 4);
        float4 b4a = *reinterpret_cast<const float4*>(b_base + off);
        float4 b4b = *reinterpret_cast<const float4*>(b_base + off + 4);
        w_reg[0] = w4a.x; w_reg[1] = w4a.y; w_reg[2] = w4a.z; w_reg[3] = w4a.w;
        w_reg[4] = w4b.x; w_reg[5] = w4b.y; w_reg[6] = w4b.z; w_reg[7] = w4b.w;
        b_reg[0] = b4a.x; b_reg[1] = b4a.y; b_reg[2] = b4a.z; b_reg[3] = b4a.w;
        b_reg[4] = b4b.x; b_reg[5] = b4b.y; b_reg[6] = b4b.z; b_reg[7] = b4b.w;
    }

    const int64_t row_base = static_cast<int64_t>(r) * M;
    const uint16_t* zp_e = ZPM + static_cast<int64_t>(e) * sz_e + row_base + off;
    const uint16_t* zm_e = zp_e + sz_pm;
    uint16_t* yp_e = YPM + static_cast<int64_t>(e) * sy_e + row_base + off;
    uint16_t* ym_e = yp_e + sy_pm;

    float zp[EPT], zm[EPT];
    if constexpr (EPT == 4) {
        ld_bf16x4(zp_e, zp);
        ld_bf16x4(zm_e, zm);
    } else {
        ld_bf16x8(zp_e, zp);
        ld_bf16x8(zm_e, zm);
    }

    float sum_zp = 0.0f;
    #pragma unroll
    for (int j = 0; j < EPT; ++j) sum_zp += zp[j];
    const float inv_d = 0.5f / static_cast<float>(M);
    const float mean = warp_sum32(sum_zp) * (kInvSqrt2 / static_cast<float>(M));
    const float mean_s2 = kSqrt2 * mean;

    float sum_sq = 0.0f;
    #pragma unroll
    for (int j = 0; j < EPT; ++j) {
        const float zpc = zp[j] - mean_s2;
        const float zmv = zm[j];
        sum_sq = fmaf(zpc, zpc, fmaf(zmv, zmv, sum_sq));
    }
    const float var = warp_sum32(sum_sq) * inv_d;
    const float rstd = rsqrtf(var + eps);

    if constexpr (SAVE_STATS) {
        if (lid == 0) {
            const int64_t idx = static_cast<int64_t>(e) * B_rows + r;
            MEAN_out[idx] = mean;
            RSTD_out[idx] = rstd;
        }
    }

    float rp[EPT], rm[EPT];
    if constexpr (ADD_RES) {
        const uint16_t* rp_e = RESPM + static_cast<int64_t>(e) * sr_e + row_base + off;
        const uint16_t* rm_e = rp_e + sr_pm;
        if constexpr (EPT == 4) {
            ld_bf16x4(rp_e, rp);
            ld_bf16x4(rm_e, rm);
        } else {
            ld_bf16x8(rp_e, rp);
            ld_bf16x8(rm_e, rm);
        }
    }

    float yp[EPT], ym[EPT];
    #pragma unroll
    for (int j = 0; j < EPT; ++j) {
        const float wv = w_reg[j];
        const float bv = b_reg[j];
        const float z0 = kInvSqrt2 * (zp[j] + zm[j]);
        const float z1 = kInvSqrt2 * (zp[j] - zm[j]);
        float y0 = (z0 - mean) * rstd * wv + bv;
        float y1 = (z1 - mean) * rstd * wv + bv;
        if constexpr (ACT_SILU) {
            y0 = y0 / (1.0f + __expf(-y0));
            y1 = y1 / (1.0f + __expf(-y1));
        }
        float oy_p = kInvSqrt2 * (y0 + y1);
        float oy_m = kInvSqrt2 * (y0 - y1);
        if constexpr (ADD_RES) {
            oy_p += rp[j];
            oy_m += rm[j];
        }
        yp[j] = oy_p;
        ym[j] = oy_m;
    }

    if constexpr (EPT == 4) {
        st_bf16x4(yp_e, yp);
        st_bf16x4(ym_e, ym);
    } else {
        st_bf16x8(yp_e, yp);
        st_bf16x8(ym_e, ym);
    }
}

// ============================================================================
// V2.2: 128-bit uint4 Multi-Warp UnitLayerNorm Fwd (M=512 -> 64x8, M=1024 -> 128x8)
// ============================================================================
template <int THREADS, bool ACT_SILU, bool ADD_RES, bool SAVE_STATS>
__launch_bounds__(THREADS)
__global__ void k_unit_ln_fwd_sym_u4(
    const uint16_t* __restrict__ ZPM,
    const float* __restrict__ W,
    const float* __restrict__ B,
    const uint16_t* __restrict__ RESPM,
    uint16_t* __restrict__ YPM,
    float* __restrict__ MEAN_out,
    float* __restrict__ RSTD_out,
    int B_rows,
    int M,
    int grid_per_e,
    int64_t sz_e,
    int64_t sz_pm,
    int64_t sy_e,
    int64_t sy_pm,
    int64_t sr_e,
    int64_t sr_pm,
    float eps
) {
    constexpr int NWARPS = THREADS / 32;
    __shared__ float smem[2 * NWARPS];

    const int pid = blockIdx.x;
    const int e = pid / grid_per_e;
    const int local_pid = pid - e * grid_per_e;
    const int tid = threadIdx.x;
    const int off = tid * 8;

    const float* w_base = W + static_cast<int64_t>(e) * (2 * M);
    const float* b_base = B + static_cast<int64_t>(e) * (2 * M);
    float4 w4a = *reinterpret_cast<const float4*>(w_base + off);
    float4 w4b = *reinterpret_cast<const float4*>(w_base + off + 4);
    float4 b4a = *reinterpret_cast<const float4*>(b_base + off);
    float4 b4b = *reinterpret_cast<const float4*>(b_base + off + 4);
    float w_reg[8] = {w4a.x, w4a.y, w4a.z, w4a.w, w4b.x, w4b.y, w4b.z, w4b.w};
    float b_reg[8] = {b4a.x, b4a.y, b4a.z, b4a.w, b4b.x, b4b.y, b4b.z, b4b.w};

    const uint16_t* zp_e = ZPM + static_cast<int64_t>(e) * sz_e + off;
    const uint16_t* zm_e = zp_e + sz_pm;
    uint16_t* yp_e = YPM + static_cast<int64_t>(e) * sy_e + off;
    uint16_t* ym_e = yp_e + sy_pm;
    const uint16_t* rp_e = ADD_RES ? (RESPM + static_cast<int64_t>(e) * sr_e + off) : nullptr;
    const uint16_t* rm_e = ADD_RES ? (rp_e + sr_pm) : nullptr;
    const int64_t mr_base = static_cast<int64_t>(e) * B_rows;
    const float inv_d = 0.5f / static_cast<float>(M);
    const float mean_scale = kInvSqrt2 / static_cast<float>(M);

    for (int r = local_pid; r < B_rows; r += grid_per_e) {
        const int64_t rb = static_cast<int64_t>(r) * M;
        float zp[8], zm[8];
        ld_bf16x8(zp_e + rb, zp);
        ld_bf16x8(zm_e + rb, zm);

        float sum_zp = zp[0] + zp[1] + zp[2] + zp[3] + zp[4] + zp[5] + zp[6] + zp[7];
        const float mean = block_sum1_1sync<NWARPS>(sum_zp, smem) * mean_scale;
        const float mean_s2 = kSqrt2 * mean;

        float sum_sq = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float zpc = zp[j] - mean_s2;
            const float zmv = zm[j];
            sum_sq = fmaf(zpc, zpc, fmaf(zmv, zmv, sum_sq));
        }
        const float var = block_sum1_1sync<NWARPS>(sum_sq, smem + NWARPS) * inv_d;
        const float rstd = rsqrtf(var + eps);

        if constexpr (SAVE_STATS) {
            if (tid == 0) {
                MEAN_out[mr_base + r] = mean;
                RSTD_out[mr_base + r] = rstd;
            }
        }

        float rp[8], rm[8];
        if constexpr (ADD_RES) {
            ld_bf16x8(rp_e + rb, rp);
            ld_bf16x8(rm_e + rb, rm);
        }

        float yp[8], ym[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float wv = w_reg[j];
            const float bv = b_reg[j];
            const float z0 = kInvSqrt2 * (zp[j] + zm[j]);
            const float z1 = kInvSqrt2 * (zp[j] - zm[j]);
            float y0 = (z0 - mean) * rstd * wv + bv;
            float y1 = (z1 - mean) * rstd * wv + bv;
            if constexpr (ACT_SILU) {
                y0 = y0 / (1.0f + __expf(-y0));
                y1 = y1 / (1.0f + __expf(-y1));
            }
            float oy_p = kInvSqrt2 * (y0 + y1);
            float oy_m = kInvSqrt2 * (y0 - y1);
            if constexpr (ADD_RES) {
                oy_p += rp[j];
                oy_m += rm[j];
            }
            yp[j] = oy_p;
            ym[j] = oy_m;
        }
        st_bf16x8(yp_e + rb, yp);
        st_bf16x8(ym_e + rb, ym);
    }
}

// ============================================================================
// V2.3: Multi-Row Warp-Per-Row UnitLayerNorm Bwd (M=128/256, 4 rows/CTA, 0 intra-row sync!)
// ============================================================================
template <int EPT, bool ACT_SILU, int MODE>
__launch_bounds__(128)
__global__ void k_unit_ln_bwd_sym_warp(
    const uint16_t* __restrict__ GYPM,
    const uint16_t* __restrict__ ZPM,
    const float* __restrict__ W,
    const float* __restrict__ B,
    const float* __restrict__ MEAN,
    const float* __restrict__ RSTD,
    uint16_t* __restrict__ GZPM,
    float* __restrict__ DW,
    float* __restrict__ DB,
    float* __restrict__ PDW,
    float* __restrict__ PDB,
    int B_rows,
    int M,
    int grid_per_e,
    int64_t sgy_e,
    int64_t sgy_pm,
    int64_t sz_e,
    int64_t sz_pm,
    int64_t sgz_e,
    int64_t sgz_pm
) {
    constexpr int NWARPS = 4;
    constexpr int M_CONST = 32 * EPT;
    __shared__ float smem_dw[NWARPS * M_CONST];
    __shared__ float smem_db[NWARPS * M_CONST];

    const int pid = blockIdx.x;
    const int e = pid / grid_per_e;
    const int local_pid = pid - e * grid_per_e;
    const int wid = threadIdx.x >> 5;
    const int lid = threadIdx.x & 31;
    const int off = lid * EPT;

    const float* w_base = W + static_cast<int64_t>(e) * (2 * M);
    const float* b_base = B + static_cast<int64_t>(e) * (2 * M);
    float w_reg[EPT], b_reg[EPT], dw_acc[EPT], db_acc[EPT];
    if constexpr (EPT == 4) {
        float4 w4 = *reinterpret_cast<const float4*>(w_base + off);
        float4 b4 = *reinterpret_cast<const float4*>(b_base + off);
        w_reg[0] = w4.x; w_reg[1] = w4.y; w_reg[2] = w4.z; w_reg[3] = w4.w;
        b_reg[0] = b4.x; b_reg[1] = b4.y; b_reg[2] = b4.z; b_reg[3] = b4.w;
    } else {
        float4 w4a = *reinterpret_cast<const float4*>(w_base + off);
        float4 w4b = *reinterpret_cast<const float4*>(w_base + off + 4);
        float4 b4a = *reinterpret_cast<const float4*>(b_base + off);
        float4 b4b = *reinterpret_cast<const float4*>(b_base + off + 4);
        w_reg[0] = w4a.x; w_reg[1] = w4a.y; w_reg[2] = w4a.z; w_reg[3] = w4a.w;
        w_reg[4] = w4b.x; w_reg[5] = w4b.y; w_reg[6] = w4b.z; w_reg[7] = w4b.w;
        b_reg[0] = b4a.x; b_reg[1] = b4a.y; b_reg[2] = b4a.z; b_reg[3] = b4a.w;
        b_reg[4] = b4b.x; b_reg[5] = b4b.y; b_reg[6] = b4b.z; b_reg[7] = b4b.w;
    }
    if constexpr (MODE > 0) {
        #pragma unroll
        for (int j = 0; j < EPT; ++j) { dw_acc[j] = 0.0f; db_acc[j] = 0.0f; }
    }

    const uint16_t* gyp_e = GYPM + static_cast<int64_t>(e) * sgy_e + off;
    const uint16_t* gym_e = gyp_e + sgy_pm;
    const uint16_t* zp_e  = ZPM  + static_cast<int64_t>(e) * sz_e  + off;
    const uint16_t* zm_e  = zp_e + sz_pm;
    uint16_t* gzp_e       = GZPM + static_cast<int64_t>(e) * sgz_e + off;
    uint16_t* gzm_e       = gzp_e + sgz_pm;
    const int64_t mr_base = static_cast<int64_t>(e) * B_rows;
    const float inv_d = 0.5f / static_cast<float>(M);

    const int stride_r = grid_per_e * NWARPS;
    for (int r = local_pid * NWARPS + wid; r < B_rows; r += stride_r) {
        const int64_t rb = static_cast<int64_t>(r) * M;
        const float mean = MEAN[mr_base + r];
        const float rstd = RSTD[mr_base + r];

        float gyp[EPT], gym[EPT], zp[EPT], zm[EPT];
        if constexpr (EPT == 4) {
            ld_bf16x4(gyp_e + rb, gyp);
            ld_bf16x4(gym_e + rb, gym);
            ld_bf16x4(zp_e + rb, zp);
            ld_bf16x4(zm_e + rb, zm);
        } else {
            ld_bf16x8(gyp_e + rb, gyp);
            ld_bf16x8(gym_e + rb, gym);
            ld_bf16x8(zp_e + rb, zp);
            ld_bf16x8(zm_e + rb, zm);
        }

        float gl0[EPT], gl1[EPT], xh0[EPT], xh1[EPT];
        float s_c1 = 0.0f, s_c2 = 0.0f;
        #pragma unroll
        for (int j = 0; j < EPT; ++j) {
            const float wv = w_reg[j];
            const float bv = b_reg[j];
            const float z0 = kInvSqrt2 * (zp[j] + zm[j]);
            const float z1 = kInvSqrt2 * (zp[j] - zm[j]);
            const float x0 = (z0 - mean) * rstd;
            const float x1 = (z1 - mean) * rstd;
            xh0[j] = x0;
            xh1[j] = x1;
            float gy0 = kInvSqrt2 * (gyp[j] + gym[j]);
            float gy1 = kInvSqrt2 * (gyp[j] - gym[j]);
            if constexpr (ACT_SILU) {
                const float u0 = x0 * wv + bv;
                const float u1 = x1 * wv + bv;
                const float s0 = 1.0f / (1.0f + __expf(-u0));
                const float s1 = 1.0f / (1.0f + __expf(-u1));
                gy0 *= s0 * (1.0f + u0 * (1.0f - s0));
                gy1 *= s1 * (1.0f + u1 * (1.0f - s1));
            }
            if constexpr (MODE > 0) {
                dw_acc[j] = fmaf(0.5f, fmaf(gy0, x0, gy1 * x1), dw_acc[j]);
                db_acc[j] = fmaf(0.5f, gy0 + gy1, db_acc[j]);
            }
            const float gxh0 = gy0 * wv;
            const float gxh1 = gy1 * wv;
            gl0[j] = gxh0;
            gl1[j] = gxh1;
            s_c1 += gxh0 + gxh1;
            s_c2 = fmaf(gxh0, x0, fmaf(gxh1, x1, s_c2));
        }

        const float c1 = warp_sum32(s_c1) * inv_d;
        const float c2 = warp_sum32(s_c2) * inv_d;

        float gzp[EPT], gzm[EPT];
        #pragma unroll
        for (int j = 0; j < EPT; ++j) {
            const float gz0 = rstd * (gl0[j] - c1 - xh0[j] * c2);
            const float gz1 = rstd * (gl1[j] - c1 - xh1[j] * c2);
            gzp[j] = kInvSqrt2 * (gz0 + gz1);
            gzm[j] = kInvSqrt2 * (gz0 - gz1);
        }
        if constexpr (EPT == 4) {
            st_bf16x4(gzp_e + rb, gzp);
            st_bf16x4(gzm_e + rb, gzm);
        } else {
            st_bf16x8(gzp_e + rb, gzp);
            st_bf16x8(gzm_e + rb, gzm);
        }
    }

    if constexpr (MODE > 0) {
        #pragma unroll
        for (int j = 0; j < EPT; ++j) {
            smem_dw[wid * M_CONST + off + j] = dw_acc[j];
            smem_db[wid * M_CONST + off + j] = db_acc[j];
        }
        __syncthreads();
        const int tid = threadIdx.x;
        for (int idx = tid; idx < M; idx += 128) {
            const float dwv = smem_dw[idx] + smem_dw[M_CONST + idx] + smem_dw[2 * M_CONST + idx] + smem_dw[3 * M_CONST + idx];
            const float dbv = smem_db[idx] + smem_db[M_CONST + idx] + smem_db[2 * M_CONST + idx] + smem_db[3 * M_CONST + idx];
            if constexpr (MODE == 1) {
                float* dw_e = DW + static_cast<int64_t>(e) * (2 * M);
                float* db_e = DB + static_cast<int64_t>(e) * (2 * M);
                atomicAdd(dw_e + idx, dwv);
                atomicAdd(dw_e + M + idx, dwv);
                atomicAdd(db_e + idx, dbv);
                atomicAdd(db_e + M + idx, dbv);
            } else if constexpr (MODE == 2) {
                PDW[static_cast<int64_t>(pid) * M + idx] = dwv;
                PDB[static_cast<int64_t>(pid) * M + idx] = dbv;
            } else if constexpr (MODE == 3) {
                PDW[static_cast<int64_t>(pid) * M + idx] += dwv;
                PDB[static_cast<int64_t>(pid) * M + idx] += dbv;
            }
        }
    }
}

// ============================================================================
// V2.4: Compact-VGPR 128-bit uint4 UnitLayerNorm Bwd (M=512 -> 64x8, M=1024 -> 128x8)
// ============================================================================
template <int THREADS, bool ACT_SILU, int MODE>
__launch_bounds__(THREADS)
__global__ void k_unit_ln_bwd_sym_u4(
    const uint16_t* __restrict__ GYPM,
    const uint16_t* __restrict__ ZPM,
    const float* __restrict__ W,
    const float* __restrict__ B,
    const float* __restrict__ MEAN,
    const float* __restrict__ RSTD,
    uint16_t* __restrict__ GZPM,
    float* __restrict__ DW,
    float* __restrict__ DB,
    float* __restrict__ PDW,
    float* __restrict__ PDB,
    int B_rows,
    int M,
    int grid_per_e,
    int64_t sgy_e,
    int64_t sgy_pm,
    int64_t sz_e,
    int64_t sz_pm,
    int64_t sgz_e,
    int64_t sgz_pm
) {
    constexpr int NWARPS = THREADS / 32;
    __shared__ float smem[2 * NWARPS];

    const int pid = blockIdx.x;
    const int e = pid / grid_per_e;
    const int local_pid = pid - e * grid_per_e;
    const int tid = threadIdx.x;
    const int off = tid * 8;

    const float* w_base = W + static_cast<int64_t>(e) * (2 * M);
    const float* b_base = B + static_cast<int64_t>(e) * (2 * M);
    float4 w4a = *reinterpret_cast<const float4*>(w_base + off);
    float4 w4b = *reinterpret_cast<const float4*>(w_base + off + 4);
    float4 b4a = *reinterpret_cast<const float4*>(b_base + off);
    float4 b4b = *reinterpret_cast<const float4*>(b_base + off + 4);
    float w_reg[8] = {w4a.x, w4a.y, w4a.z, w4a.w, w4b.x, w4b.y, w4b.z, w4b.w};
    float b_reg[8] = {b4a.x, b4a.y, b4a.z, b4a.w, b4b.x, b4b.y, b4b.z, b4b.w};
    float dw_acc[8], db_acc[8];
    if constexpr (MODE > 0) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) { dw_acc[j] = 0.0f; db_acc[j] = 0.0f; }
    }

    const uint16_t* gyp_e = GYPM + static_cast<int64_t>(e) * sgy_e + off;
    const uint16_t* gym_e = gyp_e + sgy_pm;
    const uint16_t* zp_e  = ZPM  + static_cast<int64_t>(e) * sz_e  + off;
    const uint16_t* zm_e  = zp_e + sz_pm;
    uint16_t* gzp_e       = GZPM + static_cast<int64_t>(e) * sgz_e + off;
    uint16_t* gzm_e       = gzp_e + sgz_pm;
    const int64_t mr_base = static_cast<int64_t>(e) * B_rows;
    const float inv_d = 0.5f / static_cast<float>(M);

    for (int r = local_pid; r < B_rows; r += grid_per_e) {
        const int64_t rb = static_cast<int64_t>(r) * M;
        const float mean = MEAN[mr_base + r];
        const float rstd = RSTD[mr_base + r];

        const uint4 gyp_pk = *reinterpret_cast<const uint4*>(gyp_e + rb);
        const uint4 gym_pk = *reinterpret_cast<const uint4*>(gym_e + rb);
        const uint4 zp_pk  = *reinterpret_cast<const uint4*>(zp_e + rb);
        const uint4 zm_pk  = *reinterpret_cast<const uint4*>(zm_e + rb);

        float gyp[8], gym[8], zp[8], zm[8];
        unpack_u4_bf16(gyp_pk, gyp);
        unpack_u4_bf16(gym_pk, gym);
        unpack_u4_bf16(zp_pk, zp);
        unpack_u4_bf16(zm_pk, zm);

        float s_c1 = 0.0f, s_c2 = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float wv = w_reg[j];
            const float bv = b_reg[j];
            const float x0 = (kInvSqrt2 * (zp[j] + zm[j]) - mean) * rstd;
            const float x1 = (kInvSqrt2 * (zp[j] - zm[j]) - mean) * rstd;
            float gy0 = kInvSqrt2 * (gyp[j] + gym[j]);
            float gy1 = kInvSqrt2 * (gyp[j] - gym[j]);
            if constexpr (ACT_SILU) {
                const float u0 = x0 * wv + bv;
                const float u1 = x1 * wv + bv;
                const float s0 = 1.0f / (1.0f + __expf(-u0));
                const float s1 = 1.0f / (1.0f + __expf(-u1));
                gy0 *= s0 * (1.0f + u0 * (1.0f - s0));
                gy1 *= s1 * (1.0f + u1 * (1.0f - s1));
            }
            if constexpr (MODE > 0) {
                dw_acc[j] = fmaf(0.5f, fmaf(gy0, x0, gy1 * x1), dw_acc[j]);
                db_acc[j] = fmaf(0.5f, gy0 + gy1, db_acc[j]);
            }
            const float gxh0 = gy0 * wv;
            const float gxh1 = gy1 * wv;
            s_c1 += gxh0 + gxh1;
            s_c2 = fmaf(gxh0, x0, fmaf(gxh1, x1, s_c2));
        }

        block_sum2_1sync<NWARPS>(s_c1, s_c2, smem);
        const float c1 = s_c1 * inv_d;
        const float c2 = s_c2 * inv_d;

        unpack_u4_bf16(gyp_pk, gyp);
        unpack_u4_bf16(gym_pk, gym);
        unpack_u4_bf16(zp_pk, zp);
        unpack_u4_bf16(zm_pk, zm);

        float gzp[8], gzm[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float wv = w_reg[j];
            const float bv = b_reg[j];
            const float x0 = (kInvSqrt2 * (zp[j] + zm[j]) - mean) * rstd;
            const float x1 = (kInvSqrt2 * (zp[j] - zm[j]) - mean) * rstd;
            float gy0 = kInvSqrt2 * (gyp[j] + gym[j]);
            float gy1 = kInvSqrt2 * (gyp[j] - gym[j]);
            if constexpr (ACT_SILU) {
                const float u0 = x0 * wv + bv;
                const float u1 = x1 * wv + bv;
                const float s0 = 1.0f / (1.0f + __expf(-u0));
                const float s1 = 1.0f / (1.0f + __expf(-u1));
                gy0 *= s0 * (1.0f + u0 * (1.0f - s0));
                gy1 *= s1 * (1.0f + u1 * (1.0f - s1));
            }
            const float gz0 = rstd * (gy0 * wv - c1 - x0 * c2);
            const float gz1 = rstd * (gy1 * wv - c1 - x1 * c2);
            gzp[j] = kInvSqrt2 * (gz0 + gz1);
            gzm[j] = kInvSqrt2 * (gz0 - gz1);
        }
        st_bf16x8(gzp_e + rb, gzp);
        st_bf16x8(gzm_e + rb, gzm);
    }

    if constexpr (MODE == 1) {
        float* dw_e = DW + static_cast<int64_t>(e) * (2 * M);
        float* db_e = DB + static_cast<int64_t>(e) * (2 * M);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            atomicAdd(dw_e + off + j, dw_acc[j]);
            atomicAdd(dw_e + M + off + j, dw_acc[j]);
            atomicAdd(db_e + off + j, db_acc[j]);
            atomicAdd(db_e + M + off + j, db_acc[j]);
        }
    } else if constexpr (MODE == 2) {
        float* pdw_p = PDW + static_cast<int64_t>(pid) * M + off;
        float* pdb_p = PDB + static_cast<int64_t>(pid) * M + off;
        *reinterpret_cast<float4*>(pdw_p)     = make_float4(dw_acc[0], dw_acc[1], dw_acc[2], dw_acc[3]);
        *reinterpret_cast<float4*>(pdw_p + 4) = make_float4(dw_acc[4], dw_acc[5], dw_acc[6], dw_acc[7]);
        *reinterpret_cast<float4*>(pdb_p)     = make_float4(db_acc[0], db_acc[1], db_acc[2], db_acc[3]);
        *reinterpret_cast<float4*>(pdb_p + 4) = make_float4(db_acc[4], db_acc[5], db_acc[6], db_acc[7]);
    } else if constexpr (MODE == 3) {
        float* pdw_p = PDW + static_cast<int64_t>(pid) * M + off;
        float* pdb_p = PDB + static_cast<int64_t>(pid) * M + off;
        float4 ow0 = *reinterpret_cast<float4*>(pdw_p);
        float4 ow1 = *reinterpret_cast<float4*>(pdw_p + 4);
        float4 ob0 = *reinterpret_cast<float4*>(pdb_p);
        float4 ob1 = *reinterpret_cast<float4*>(pdb_p + 4);
        ow0.x += dw_acc[0]; ow0.y += dw_acc[1]; ow0.z += dw_acc[2]; ow0.w += dw_acc[3];
        ow1.x += dw_acc[4]; ow1.y += dw_acc[5]; ow1.z += dw_acc[6]; ow1.w += dw_acc[7];
        ob0.x += db_acc[0]; ob0.y += db_acc[1]; ob0.z += db_acc[2]; ob0.w += db_acc[3];
        ob1.x += db_acc[4]; ob1.y += db_acc[5]; ob1.z += db_acc[6]; ob1.w += db_acc[7];
        *reinterpret_cast<float4*>(pdw_p)     = ow0;
        *reinterpret_cast<float4*>(pdw_p + 4) = ow1;
        *reinterpret_cast<float4*>(pdb_p)     = ob0;
        *reinterpret_cast<float4*>(pdb_p + 4) = ob1;
    }
}

// ============================================================================
// V2.5: Multi-Row Warp-Per-Row UnitRMS Bwd Primal-to-Sym (M=128/256, 4 rows/CTA!)
// ============================================================================
template <int EPT, int MODE>
__launch_bounds__(128)
__global__ void k_unit_rms_bwd_primal_to_sym_warp(
    const uint16_t* __restrict__ GY,
    const uint16_t* __restrict__ HPM,
    const float* __restrict__ W,
    const float* __restrict__ RRMS,
    uint16_t* __restrict__ GHPM,
    float* __restrict__ DW,
    float* __restrict__ PDW,
    int B_rows,
    int M,
    int grid_n,
    int64_t stride_h_pm,
    int64_t stride_gh_pm
) {
    constexpr int NWARPS = 4;
    constexpr int M_CONST = 32 * EPT;
    __shared__ float smem_dw[NWARPS * M_CONST];

    const int pid = blockIdx.x;
    const int wid = threadIdx.x >> 5;
    const int lid = threadIdx.x & 31;
    const int off = lid * EPT;

    float w_reg[EPT], dw_acc[EPT];
    if constexpr (EPT == 4) {
        float4 w4 = *reinterpret_cast<const float4*>(W + off);
        w_reg[0] = w4.x; w_reg[1] = w4.y; w_reg[2] = w4.z; w_reg[3] = w4.w;
    } else {
        float4 w4a = *reinterpret_cast<const float4*>(W + off);
        float4 w4b = *reinterpret_cast<const float4*>(W + off + 4);
        w_reg[0] = w4a.x; w_reg[1] = w4a.y; w_reg[2] = w4a.z; w_reg[3] = w4a.w;
        w_reg[4] = w4b.x; w_reg[5] = w4b.y; w_reg[6] = w4b.z; w_reg[7] = w4b.w;
    }
    if constexpr (MODE > 0) {
        #pragma unroll
        for (int j = 0; j < EPT; ++j) dw_acc[j] = 0.0f;
    }

    const float inv_d = 0.5f / static_cast<float>(M);
    const int stride_r = grid_n * NWARPS;
    for (int r = pid * NWARPS + wid; r < B_rows; r += stride_r) {
        const float rrms = RRMS[r];
        const int64_t gy_base = static_cast<int64_t>(r) * (2 * M) + off;
        const int64_t rb = static_cast<int64_t>(r) * M + off;

        float gy0[EPT], gy1[EPT], hp[EPT], hm[EPT];
        if constexpr (EPT == 4) {
            ld_bf16x4(GY + gy_base, gy0);
            ld_bf16x4(GY + gy_base + M, gy1);
            ld_bf16x4(HPM + rb, hp);
            ld_bf16x4(HPM + stride_h_pm + rb, hm);
        } else {
            ld_bf16x8(GY + gy_base, gy0);
            ld_bf16x8(GY + gy_base + M, gy1);
            ld_bf16x8(HPM + rb, hp);
            ld_bf16x8(HPM + stride_h_pm + rb, hm);
        }

        float xh0[EPT], xh1[EPT], gxh0[EPT], gxh1[EPT];
        float s_c2 = 0.0f;
        #pragma unroll
        for (int j = 0; j < EPT; ++j) {
            const float x0 = kInvSqrt2 * (hp[j] + hm[j]) * rrms;
            const float x1 = kInvSqrt2 * (hp[j] - hm[j]) * rrms;
            xh0[j] = x0; xh1[j] = x1;
            if constexpr (MODE > 0) {
                dw_acc[j] = fmaf(0.5f, fmaf(gy0[j], x0, gy1[j] * x1), dw_acc[j]);
            }
            const float g0 = gy0[j] * w_reg[j];
            const float g1 = gy1[j] * w_reg[j];
            gxh0[j] = g0; gxh1[j] = g1;
            s_c2 = fmaf(g0, x0, fmaf(g1, x1, s_c2));
        }
        const float c2 = warp_sum32(s_c2) * inv_d;

        float gxp[EPT], gxm[EPT];
        #pragma unroll
        for (int j = 0; j < EPT; ++j) {
            const float gx0 = rrms * (gxh0[j] - xh0[j] * c2);
            const float gx1 = rrms * (gxh1[j] - xh1[j] * c2);
            gxp[j] = kInvSqrt2 * (gx0 + gx1);
            gxm[j] = kInvSqrt2 * (gx0 - gx1);
        }
        if constexpr (EPT == 4) {
            st_bf16x4(GHPM + rb, gxp);
            st_bf16x4(GHPM + stride_gh_pm + rb, gxm);
        } else {
            st_bf16x8(GHPM + rb, gxp);
            st_bf16x8(GHPM + stride_gh_pm + rb, gxm);
        }
    }

    if constexpr (MODE > 0) {
        #pragma unroll
        for (int j = 0; j < EPT; ++j) smem_dw[wid * M_CONST + off + j] = dw_acc[j];
        __syncthreads();
        const int tid = threadIdx.x;
        for (int idx = tid; idx < M; idx += 128) {
            const float dwv = smem_dw[idx] + smem_dw[M_CONST + idx] + smem_dw[2 * M_CONST + idx] + smem_dw[3 * M_CONST + idx];
            if constexpr (MODE == 1) {
                atomicAdd(DW + idx, dwv);
                atomicAdd(DW + M + idx, dwv);
            } else if constexpr (MODE == 2) {
                PDW[static_cast<int64_t>(pid) * M + idx] = dwv;
            } else if constexpr (MODE == 3) {
                PDW[static_cast<int64_t>(pid) * M + idx] += dwv;
            }
        }
    }
}

// ============================================================================
// V2.6: LDS-Cached Fused Critic ObsNorm + Ens RMS + SymEigenBasis Fwd (1x read!)
// ============================================================================
template <bool IN_BF16, bool HAS_OBS_NORM, bool SAVE_COBS_NORM, bool SAVE_STATS, int E_NUM>
__launch_bounds__(256)
__global__ void k_fused_obs_norm_ens_rms_sym_fwd(
    const void* __restrict__ COBS_ptr,
    const float* __restrict__ OBS_MEAN,
    const float* __restrict__ OBS_ISTD,
    const float* __restrict__ W,
    const int32_t* __restrict__ PA,
    const int32_t* __restrict__ PB,
    const float* __restrict__ XCA,
    const float* __restrict__ XCB,
    const int32_t* __restrict__ MA,
    const int32_t* __restrict__ MB,
    const float* __restrict__ MCA,
    const float* __restrict__ MCB,
    uint16_t* __restrict__ COBS_NORM_OUT,
    uint16_t* __restrict__ XP_OUT,
    uint16_t* __restrict__ XM_OUT,
    float* __restrict__ RSTD_OUT,
    int B_rows,
    int D,
    int Dp,
    int Dm,
    int Dp_pad,
    int Dm_pad,
    float obs_clip,
    float norm_eps
) {
    __shared__ float s_x[2048];
    __shared__ float s_red[8];

    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int64_t row_d = static_cast<int64_t>(row) * D;
    const uint16_t* c16 = static_cast<const uint16_t*>(COBS_ptr);
    const float* c32 = static_cast<const float*>(COBS_ptr);

    float sq = 0.0f;
    for (int i = tid; i < D; i += 256) {
        float x = IN_BF16 ? bf16_to_f32(c16[row_d + i]) : c32[row_d + i];
        if constexpr (HAS_OBS_NORM) {
            x = (x - OBS_MEAN[i]) * OBS_ISTD[i];
            x = fminf(fmaxf(x, -obs_clip), obs_clip);
        }
        uint16_t h = f32_to_bf16(x);
        if constexpr (SAVE_COBS_NORM) {
            COBS_NORM_OUT[row_d + i] = h;
        }
        float xf = bf16_to_f32(h);
        s_x[i] = xf;
        sq = fmaf(xf, xf, sq);
    }

    const float sum_sq = block_sum1_1sync<8>(sq, s_red);
    const float rstd = rsqrtf(sum_sq / static_cast<float>(D) + norm_eps);

    if constexpr (SAVE_STATS) {
        if (tid < E_NUM) {
            RSTD_OUT[static_cast<int64_t>(tid) * B_rows + row] = rstd;
        }
    }

    for (int i = tid; i < Dp_pad; i += 256) {
        if (i < Dp) {
            const int pa = PA[i];
            const int pb = PB[i];
            const float base = (XCA[i] * s_x[pa] + XCB[i] * s_x[pb]) * rstd;
            #pragma unroll
            for (int e = 0; e < E_NUM; ++e) {
                const float wv = W[static_cast<int64_t>(e) * D + pa];
                XP_OUT[(static_cast<int64_t>(e) * B_rows + row) * Dp_pad + i] = f32_to_bf16(base * wv);
            }
        } else {
            #pragma unroll
            for (int e = 0; e < E_NUM; ++e) {
                XP_OUT[(static_cast<int64_t>(e) * B_rows + row) * Dp_pad + i] = 0;
            }
        }
    }

    for (int i = tid; i < Dm_pad; i += 256) {
        if (i < Dm) {
            const int ma = MA[i];
            const int mb = MB[i];
            const float base = (MCA[i] * s_x[ma] + MCB[i] * s_x[mb]) * rstd;
            #pragma unroll
            for (int e = 0; e < E_NUM; ++e) {
                const float wv = W[static_cast<int64_t>(e) * D + ma];
                XM_OUT[(static_cast<int64_t>(e) * B_rows + row) * Dm_pad + i] = f32_to_bf16(base * wv);
            }
        } else {
            #pragma unroll
            for (int e = 0; e < E_NUM; ++e) {
                XM_OUT[(static_cast<int64_t>(e) * B_rows + row) * Dm_pad + i] = 0;
            }
        }
    }
}

// ============================================================================
// V2.7: LDS-Cached Fused Actor ObsNorm + Split + GoalEnc RMS Sym Fwd
// ============================================================================
template <bool IN_BF16, bool HAS_OBS_NORM>
__launch_bounds__(256)
__global__ void k_fused_obs_norm_split_ge_rms_sym_fwd(
    const void* __restrict__ OBS_ptr,
    const float* __restrict__ OBS_MEAN,
    const float* __restrict__ OBS_ISTD,
    const float* __restrict__ GE_W,
    const int32_t* __restrict__ PA,
    const int32_t* __restrict__ PB,
    const float* __restrict__ XCA,
    const float* __restrict__ XCB,
    const int32_t* __restrict__ MA,
    const int32_t* __restrict__ MB,
    const float* __restrict__ MCA,
    const float* __restrict__ MCB,
    uint16_t* __restrict__ X_IN,
    uint16_t* __restrict__ G_X_IN,
    uint16_t* __restrict__ G_IN_P,
    uint16_t* __restrict__ G_IN_M,
    float* __restrict__ G_IN_R,
    int IN_DIM,
    int PROP_DIM,
    int DIRECT_DIM,
    int GOAL_DIM,
    int TRUNK_IN_DIM,
    int Dp,
    int Dm,
    int Dp_pad,
    int Dm_pad,
    float obs_clip,
    float rms_eps
) {
    __shared__ float s_xg[1024];
    __shared__ float s_red[8];

    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int64_t in_base = static_cast<int64_t>(row) * IN_DIM;
    const int64_t xin_base = static_cast<int64_t>(row) * TRUNK_IN_DIM;
    const int64_t g_base = static_cast<int64_t>(row) * GOAL_DIM;
    const uint16_t* o16 = static_cast<const uint16_t*>(OBS_ptr);
    const float* o32 = static_cast<const float*>(OBS_ptr);

    for (int i = tid; i < DIRECT_DIM; i += 256) {
        float x = IN_BF16 ? bf16_to_f32(o16[in_base + i]) : o32[in_base + i];
        if constexpr (HAS_OBS_NORM) {
            x = (x - OBS_MEAN[i]) * OBS_ISTD[i];
            x = fminf(fmaxf(x, -obs_clip), obs_clip);
        }
        X_IN[xin_base + i] = f32_to_bf16(x);
    }

    float sq = 0.0f;
    for (int i = tid; i < GOAL_DIM; i += 256) {
        const int src_i = PROP_DIM + i;
        float x = IN_BF16 ? bf16_to_f32(o16[in_base + src_i]) : o32[in_base + src_i];
        if constexpr (HAS_OBS_NORM) {
            x = (x - OBS_MEAN[src_i]) * OBS_ISTD[src_i];
            x = fminf(fmaxf(x, -obs_clip), obs_clip);
        }
        uint16_t h = f32_to_bf16(x);
        G_X_IN[g_base + i] = h;
        float xf = bf16_to_f32(h);
        s_xg[i] = xf;
        sq = fmaf(xf, xf, sq);
    }

    const float sum_sq = block_sum1_1sync<8>(sq, s_red);
    const float rrms = rsqrtf(sum_sq / static_cast<float>(GOAL_DIM) + rms_eps);
    if (tid == 0) G_IN_R[row] = rrms;

    const int64_t gp_base = static_cast<int64_t>(row) * Dp_pad;
    for (int i = tid; i < Dp_pad; i += 256) {
        if (i < Dp) {
            const int pa = PA[i];
            const int pb = PB[i];
            const float v = (XCA[i] * s_xg[pa] + XCB[i] * s_xg[pb]) * rrms * GE_W[pa];
            G_IN_P[gp_base + i] = f32_to_bf16(v);
        } else {
            G_IN_P[gp_base + i] = 0;
        }
    }

    const int64_t gm_base = static_cast<int64_t>(row) * Dm_pad;
    for (int i = tid; i < Dm_pad; i += 256) {
        if (i < Dm) {
            const int ma = MA[i];
            const int mb = MB[i];
            const float v = (MCA[i] * s_xg[ma] + MCB[i] * s_xg[mb]) * rrms * GE_W[ma];
            G_IN_M[gm_base + i] = f32_to_bf16(v);
        } else {
            G_IN_M[gm_base + i] = 0;
        }
    }
}

// ============================================================================
// V2.8: LDS-Cached Fused Actor Goal Tanh + Trunk Emb RMS + SymEigenBasis Fwd
// ============================================================================
__launch_bounds__(256)
__global__ void k_fused_goal_tanh_emb_rms_sym_fwd(
    const uint16_t* __restrict__ ZRAW_PM,
    const float* __restrict__ ZB,
    const float* __restrict__ EMB_W,
    const int32_t* __restrict__ PA,
    const int32_t* __restrict__ PB,
    const float* __restrict__ XCA,
    const float* __restrict__ XCB,
    const int32_t* __restrict__ MA,
    const int32_t* __restrict__ MB,
    const float* __restrict__ MCA,
    const float* __restrict__ MCB,
    float* __restrict__ Z_FP32,
    uint16_t* __restrict__ X_IN,
    uint16_t* __restrict__ XP_OUT,
    uint16_t* __restrict__ XM_OUT,
    float* __restrict__ EMB_R,
    int B_rows,
    int PROP_DIM,
    int Z_HALF,
    int TRUNK_IN_DIM,
    int Dp,
    int Dm,
    int Dp_pad,
    int Dm_pad,
    float rms_eps
) {
    __shared__ float s_x[2048];
    __shared__ float s_red[8];

    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int64_t x_row = static_cast<int64_t>(row) * TRUNK_IN_DIM;

    float sq = 0.0f;
    for (int i = tid; i < PROP_DIM; i += 256) {
        const float xf = bf16_to_f32(X_IN[x_row + i]);
        s_x[i] = xf;
        sq = fmaf(xf, xf, sq);
    }

    if (tid < Z_HALF) {
        const float zrp = bf16_to_f32(ZRAW_PM[static_cast<int64_t>(row) * Z_HALF + tid]);
        const float zrm = bf16_to_f32(ZRAW_PM[static_cast<int64_t>(B_rows + row) * Z_HALF + tid]);
        const float zb = ZB[tid];
        const float z0 = tanhf(kInvSqrt2 * (zrp + zrm) + zb);
        const float z1 = tanhf(kInvSqrt2 * (zrp - zrm) + zb);
        const int64_t z_base = static_cast<int64_t>(row) * (2 * Z_HALF);
        Z_FP32[z_base + tid] = z0;
        Z_FP32[z_base + Z_HALF + tid] = z1;
        const uint16_t h0 = f32_to_bf16(z0);
        const uint16_t h1 = f32_to_bf16(z1);
        X_IN[x_row + PROP_DIM + tid] = h0;
        X_IN[x_row + PROP_DIM + Z_HALF + tid] = h1;
        const float z0f = bf16_to_f32(h0);
        const float z1f = bf16_to_f32(h1);
        s_x[PROP_DIM + tid] = z0f;
        s_x[PROP_DIM + Z_HALF + tid] = z1f;
        sq = fmaf(z0f, z0f, fmaf(z1f, z1f, sq));
    }

    const float sum_sq = block_sum1_1sync<8>(sq, s_red);
    const float rrms = rsqrtf(sum_sq / static_cast<float>(TRUNK_IN_DIM) + rms_eps);
    if (tid == 0) EMB_R[row] = rrms;

    const int64_t xp_base = static_cast<int64_t>(row) * Dp_pad;
    for (int i = tid; i < Dp_pad; i += 256) {
        if (i < Dp) {
            const int pa = PA[i];
            const int pb = PB[i];
            const float v = (XCA[i] * s_x[pa] + XCB[i] * s_x[pb]) * rrms * EMB_W[pa];
            XP_OUT[xp_base + i] = f32_to_bf16(v);
        } else {
            XP_OUT[xp_base + i] = 0;
        }
    }

    const int64_t xm_base = static_cast<int64_t>(row) * Dm_pad;
    for (int i = tid; i < Dm_pad; i += 256) {
        if (i < Dm) {
            const int ma = MA[i];
            const int mb = MB[i];
            const float v = (MCA[i] * s_x[ma] + MCB[i] * s_x[mb]) * rrms * EMB_W[ma];
            XM_OUT[xm_base + i] = f32_to_bf16(v);
        } else {
            XM_OUT[xm_base + i] = 0;
        }
    }
}


// ============================================================================
// V3.1: Fused Split-K Sym dW Swap Reduction ([2, S, M, K] BF16 -> g32 [2M, 2K] FP32)
// ============================================================================
__launch_bounds__(256)
__global__ void k_add_sym_dw_swap_splitk(
    const uint16_t* __restrict__ GPM_SPLIT,  // [2, S, M, K] BF16 (e_num=1)
    float* __restrict__ G32,                 // [2M, 2K] FP32
    int S,
    int M,
    int K
) {
    const int64_t mk = static_cast<int64_t>(M) * K;
    const int64_t idx4 = (static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x) * 4;
    if (idx4 >= mk) return;
    const int r = static_cast<int>(idx4 / K);
    const int c = static_cast<int>(idx4 - static_cast<int64_t>(r) * K);

    float gp[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float gm[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const uint16_t* base_p = GPM_SPLIT + idx4;
    const uint16_t* base_m = GPM_SPLIT + static_cast<int64_t>(S) * mk + idx4;
    for (int s = 0; s < S; ++s) {
        float tp[4], tm[4];
        ld_bf16x4(base_p + static_cast<int64_t>(s) * mk, tp);
        ld_bf16x4(base_m + static_cast<int64_t>(s) * mk, tm);
        gp[0] += tp[0]; gp[1] += tp[1]; gp[2] += tp[2]; gp[3] += tp[3];
        gm[0] += tm[0]; gm[1] += tm[1]; gm[2] += tm[2]; gm[3] += tm[3];
    }

    float a[4], b[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        a[j] = 0.5f * (gp[j] + gm[j]);
        b[j] = 0.5f * (gp[j] - gm[j]);
    }
    const int64_t K2 = 2 * static_cast<int64_t>(K);
    float* p00 = G32 + static_cast<int64_t>(r) * K2 + c;
    float* p01 = p00 + K;
    float* p10 = G32 + static_cast<int64_t>(r + M) * K2 + c;
    float* p11 = p10 + K;

    float4 v00 = *reinterpret_cast<const float4*>(p00);
    float4 v01 = *reinterpret_cast<const float4*>(p01);
    float4 v10 = *reinterpret_cast<const float4*>(p10);
    float4 v11 = *reinterpret_cast<const float4*>(p11);
    v00.x += a[0]; v00.y += a[1]; v00.z += a[2]; v00.w += a[3];
    v01.x += b[0]; v01.y += b[1]; v01.z += b[2]; v01.w += b[3];
    v10.x += b[0]; v10.y += b[1]; v10.z += b[2]; v10.w += b[3];
    v11.x += a[0]; v11.y += a[1]; v11.z += a[2]; v11.w += a[3];
    *reinterpret_cast<float4*>(p00) = v00;
    *reinterpret_cast<float4*>(p01) = v01;
    *reinterpret_cast<float4*>(p10) = v10;
    *reinterpret_cast<float4*>(p11) = v11;
}

// ============================================================================
// V3.2: Fused Split-K Sym dW Gen Reduction ([S, M, Dp/Dm] BF16 -> g32 [2M, D] FP32)
// ============================================================================
__launch_bounds__(256)
__global__ void k_add_sym_dw_gen_splitk(
    const uint16_t* __restrict__ GP_SPLIT,  // [S, M, Dp_pad] BF16
    const uint16_t* __restrict__ GM_SPLIT,  // [S, M, Dm_pad] BF16
    const int32_t* __restrict__ RKP,
    const int32_t* __restrict__ RKM,
    const float* __restrict__ RCP,
    const float* __restrict__ RCM,
    float* __restrict__ G32,                // [2M, D] FP32
    int S,
    int M,
    int D,
    int Dp_pad,
    int Dm_pad
) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    const int64_t md = static_cast<int64_t>(M) * D;
    if (idx >= md) return;
    const int r = static_cast<int>(idx / D);
    const int j = static_cast<int>(idx - static_cast<int64_t>(r) * D);

    const int kp = RKP[j];
    const int km = RKM[j];
    const float cp = RCP[j];
    const float cm = RCM[j];

    const int64_t stride_p = static_cast<int64_t>(M) * Dp_pad;
    const int64_t stride_m = static_cast<int64_t>(M) * Dm_pad;
    const int64_t off_p = static_cast<int64_t>(r) * Dp_pad + kp;
    const int64_t off_m = static_cast<int64_t>(r) * Dm_pad + km;

    float sp = 0.0f, sm = 0.0f;
    if (cp != 0.0f) {
        for (int s = 0; s < S; ++s) sp += bf16_to_f32(GP_SPLIT[static_cast<int64_t>(s) * stride_p + off_p]);
    }
    if (cm != 0.0f) {
        for (int s = 0; s < S; ++s) sm += bf16_to_f32(GM_SPLIT[static_cast<int64_t>(s) * stride_m + off_m]);
    }
    const float vp = cp * sp;
    const float vm = cm * sm;
    G32[static_cast<int64_t>(r) * D + j]     += (vp + vm);
    G32[static_cast<int64_t>(r + M) * D + j] += (vp - vm);
}

// ============================================================================
// C ABI Export Wrappers (Zero-alloc, hipGraph-safe, ctypes-callable)
// ============================================================================
extern "C" {

int g1nn_unit_ln_fwd_sym(
    const void* z_pm, const void* w, const void* b, const void* res_pm,
    void* y_pm, void* mean_out, void* rstd_out,
    int e_num, int b_rows, int M,
    int64_t sz_e, int64_t sz_pm, int64_t sy_e, int64_t sy_pm, int64_t sr_e, int64_t sr_pm,
    float eps, int act_silu, int add_res, int save_stats,
    void* stream_vp
) {
    if ((M & 3) != 0 || M <= 0 || M > 2048 || (sz_pm & 3) != 0 || (sy_pm & 3) != 0) return 1;
    hipStream_t st = static_cast<hipStream_t>(stream_vp);
    const bool align16 = ((M & 7) == 0) && ((sz_pm & 7) == 0) && ((sy_pm & 7) == 0) && ((sz_e & 7) == 0) && ((sy_e & 7) == 0)
        && ((reinterpret_cast<uintptr_t>(z_pm) & 15) == 0) && ((reinterpret_cast<uintptr_t>(y_pm) & 15) == 0)
        && (!add_res || (((sr_pm & 7) == 0) && ((sr_e & 7) == 0) && ((reinterpret_cast<uintptr_t>(res_pm) & 15) == 0)));
    const int key_f = ((act_silu ? 4 : 0) | (add_res ? 2 : 0) | (save_stats ? 1 : 0));

    if ((M == 128) || (M == 256 && align16)) {
        const int g_per_e_w = (b_rows + 3) / 4;
        const dim3 grid_w(e_num * g_per_e_w);
        #define LAUNCH_LNF_W(EPT, SILU, RES, STATS)             hipLaunchKernelGGL(                 (k_unit_ln_fwd_sym_warp<EPT, SILU, RES, STATS>), grid_w, dim3(128), 0, st,                 static_cast<const uint16_t*>(z_pm), static_cast<const float*>(w), static_cast<const float*>(b),                 static_cast<const uint16_t*>(res_pm), static_cast<uint16_t*>(y_pm),                 static_cast<float*>(mean_out), static_cast<float*>(rstd_out),                 b_rows, M, g_per_e_w, sz_e, sz_pm, sy_e, sy_pm, sr_e, sr_pm, eps)
        #define DISPATCH_LNF_W(EPT)             do { switch (key_f) {                 case 0: LAUNCH_LNF_W(EPT, false, false, false); break;                 case 1: LAUNCH_LNF_W(EPT, false, false, true);  break;                 case 2: LAUNCH_LNF_W(EPT, false, true,  false); break;                 case 3: LAUNCH_LNF_W(EPT, false, true,  true);  break;                 case 4: LAUNCH_LNF_W(EPT, true,  false, false); break;                 case 5: LAUNCH_LNF_W(EPT, true,  false, true);  break;                 case 6: LAUNCH_LNF_W(EPT, true,  true,  false); break;                 case 7: LAUNCH_LNF_W(EPT, true,  true,  true);  break;             } } while (0)
        if (M == 128) DISPATCH_LNF_W(4);
        else          DISPATCH_LNF_W(8);
        #undef DISPATCH_LNF_W
        #undef LAUNCH_LNF_W
        return 0;
    }

    if (align16 && (M == 512 || M == 1024)) {
        const int target_u4 = (M == 512) ? 1024 : 512;
        const int g_per_e_u4 = min(b_rows, max(1, target_u4 / max(e_num, 1)));
        const dim3 grid_u4(e_num * g_per_e_u4);
        #define LAUNCH_LNF_U4(THR, SILU, RES, STATS)             hipLaunchKernelGGL(                 (k_unit_ln_fwd_sym_u4<THR, SILU, RES, STATS>), grid_u4, dim3(THR), 0, st,                 static_cast<const uint16_t*>(z_pm), static_cast<const float*>(w), static_cast<const float*>(b),                 static_cast<const uint16_t*>(res_pm), static_cast<uint16_t*>(y_pm),                 static_cast<float*>(mean_out), static_cast<float*>(rstd_out),                 b_rows, M, g_per_e_u4, sz_e, sz_pm, sy_e, sy_pm, sr_e, sr_pm, eps)
        #define DISPATCH_LNF_U4(THR)             do { switch (key_f) {                 case 0: LAUNCH_LNF_U4(THR, false, false, false); break;                 case 1: LAUNCH_LNF_U4(THR, false, false, true);  break;                 case 2: LAUNCH_LNF_U4(THR, false, true,  false); break;                 case 3: LAUNCH_LNF_U4(THR, false, true,  true);  break;                 case 4: LAUNCH_LNF_U4(THR, true,  false, false); break;                 case 5: LAUNCH_LNF_U4(THR, true,  false, true);  break;                 case 6: LAUNCH_LNF_U4(THR, true,  true,  false); break;                 case 7: LAUNCH_LNF_U4(THR, true,  true,  true);  break;             } } while (0)
        if (M == 512) DISPATCH_LNF_U4(64);
        else          DISPATCH_LNF_U4(128);
        #undef DISPATCH_LNF_U4
        #undef LAUNCH_LNF_U4
        return 0;
    }

    const int target_ctas = (M <= 128) ? 768 : ((M <= 256) ? 512 : 384);
    const int g_per_e = min(b_rows, max(1, target_ctas / max(e_num, 1)));
    const dim3 grid(e_num * g_per_e);

    #define LAUNCH_LN_FWD(THR, EPT, SILU, RES, STATS) \
        hipLaunchKernelGGL( \
            (k_unit_ln_fwd_sym<THR, EPT, SILU, RES, STATS>), grid, dim3(THR), 0, st, \
            static_cast<const uint16_t*>(z_pm), static_cast<const float*>(w), static_cast<const float*>(b), \
            static_cast<const uint16_t*>(res_pm), static_cast<uint16_t*>(y_pm), \
            static_cast<float*>(mean_out), static_cast<float*>(rstd_out), \
            b_rows, M, g_per_e, sz_e, sz_pm, sy_e, sy_pm, sr_e, sr_pm, eps)

    #define DISPATCH_FLAGS(THR, EPT) \
        do { \
            int key = ((act_silu ? 4 : 0) | (add_res ? 2 : 0) | (save_stats ? 1 : 0)); \
            switch (key) { \
                case 0: LAUNCH_LN_FWD(THR, EPT, false, false, false); break; \
                case 1: LAUNCH_LN_FWD(THR, EPT, false, false, true);  break; \
                case 2: LAUNCH_LN_FWD(THR, EPT, false, true,  false); break; \
                case 3: LAUNCH_LN_FWD(THR, EPT, false, true,  true);  break; \
                case 4: LAUNCH_LN_FWD(THR, EPT, true,  false, false); break; \
                case 5: LAUNCH_LN_FWD(THR, EPT, true,  false, true);  break; \
                case 6: LAUNCH_LN_FWD(THR, EPT, true,  true,  false); break; \
                case 7: LAUNCH_LN_FWD(THR, EPT, true,  true,  true);  break; \
            } \
        } while (0)

    if (M <= 128)       DISPATCH_FLAGS(32, 4);
    else if (M <= 256)  DISPATCH_FLAGS(64, 4);
    else if (M <= 512)  DISPATCH_FLAGS(128, 4);
    else if (M <= 1024) DISPATCH_FLAGS(256, 4);
    else                DISPATCH_FLAGS(256, 8);

    #undef DISPATCH_FLAGS
    #undef LAUNCH_LN_FWD
    return 0;
}

int g1nn_unit_ln_bwd_sym(
    const void* gy_pm, const void* z_pm, const void* w, const void* b,
    const void* mean, const void* rstd, void* gz_pm,
    void* dw, void* db, void* pdw, void* pdb,
    int e_num, int b_rows, int M, int grid_per_e,
    int64_t sgy_e, int64_t sgy_pm, int64_t sz_e, int64_t sz_pm, int64_t sgz_e, int64_t sgz_pm,
    int act_silu, int mode,
    void* stream_vp
) {
    if ((M & 3) != 0 || M <= 0 || M > 2048 || (sgy_pm & 3) != 0 || (sz_pm & 3) != 0 || (sgz_pm & 3) != 0) return 1;
    hipStream_t st = static_cast<hipStream_t>(stream_vp);
    const bool align16 = ((M & 7) == 0) && ((sgy_pm & 7) == 0) && ((sz_pm & 7) == 0) && ((sgz_pm & 7) == 0)
        && ((sgy_e & 7) == 0) && ((sz_e & 7) == 0) && ((sgz_e & 7) == 0)
        && ((reinterpret_cast<uintptr_t>(gy_pm) & 15) == 0) && ((reinterpret_cast<uintptr_t>(z_pm) & 15) == 0)
        && ((reinterpret_cast<uintptr_t>(gz_pm) & 15) == 0);
    const int key_b = ((act_silu ? 4 : 0) | (mode & 3));

    if ((M == 128) || (M == 256 && align16)) {
        int g_w = grid_per_e;
        if (mode == 0) {
            g_w = max(1, (b_rows + 3) / 4);
        } else if (mode == 1) {
            g_w = min(max(1, (b_rows + 3) / 4), max(1, 384 / max(e_num, 1)));
        }
        const dim3 grid_w(e_num * g_w);
        #define LAUNCH_LNB_W(EPT, SILU, MD)             hipLaunchKernelGGL(                 (k_unit_ln_bwd_sym_warp<EPT, SILU, MD>), grid_w, dim3(128), 0, st,                 static_cast<const uint16_t*>(gy_pm), static_cast<const uint16_t*>(z_pm),                 static_cast<const float*>(w), static_cast<const float*>(b),                 static_cast<const float*>(mean), static_cast<const float*>(rstd),                 static_cast<uint16_t*>(gz_pm), static_cast<float*>(dw), static_cast<float*>(db),                 static_cast<float*>(pdw), static_cast<float*>(pdb),                 b_rows, M, g_w, sgy_e, sgy_pm, sz_e, sz_pm, sgz_e, sgz_pm)
        #define DISPATCH_LNB_W(EPT)             do { switch (key_b) {                 case 0: LAUNCH_LNB_W(EPT, false, 0); break;                 case 1: LAUNCH_LNB_W(EPT, false, 1); break;                 case 2: LAUNCH_LNB_W(EPT, false, 2); break;                 case 3: LAUNCH_LNB_W(EPT, false, 3); break;                 case 4: LAUNCH_LNB_W(EPT, true,  0); break;                 case 5: LAUNCH_LNB_W(EPT, true,  1); break;                 case 6: LAUNCH_LNB_W(EPT, true,  2); break;                 case 7: LAUNCH_LNB_W(EPT, true,  3); break;             } } while (0)
        if (M == 128) DISPATCH_LNB_W(4);
        else          DISPATCH_LNB_W(8);
        #undef DISPATCH_LNB_W
        #undef LAUNCH_LNB_W
        return 0;
    }

    // For M=512/1024: no-recompute k_unit_ln_bwd_sym<128/256, 4> avoids 2x __expf()
    // while boosting MODE=0/1 grid_per_e from 48 -> 192 (4x occupancy on W7900!)
    int g_eff = grid_per_e;
    if (mode == 0) {
        g_eff = min(b_rows, max(1, ((M <= 512) ? 1024 : 512) / max(e_num, 1)));
    } else if (mode == 1) {
        g_eff = min(b_rows, max(1, 384 / max(e_num, 1)));
    }
    grid_per_e = g_eff;
    const dim3 grid(e_num * grid_per_e);

    #define LAUNCH_LN_BWD(THR, EPT, SILU, MD) \
        hipLaunchKernelGGL( \
            (k_unit_ln_bwd_sym<THR, EPT, SILU, MD>), grid, dim3(THR), 0, st, \
            static_cast<const uint16_t*>(gy_pm), static_cast<const uint16_t*>(z_pm), \
            static_cast<const float*>(w), static_cast<const float*>(b), \
            static_cast<const float*>(mean), static_cast<const float*>(rstd), \
            static_cast<uint16_t*>(gz_pm), static_cast<float*>(dw), static_cast<float*>(db), \
            static_cast<float*>(pdw), static_cast<float*>(pdb), \
            b_rows, M, grid_per_e, sgy_e, sgy_pm, sz_e, sz_pm, sgz_e, sgz_pm)

    #define DISPATCH_BWD(THR, EPT) \
        do { \
            int key = ((act_silu ? 4 : 0) | (mode & 3)); \
            switch (key) { \
                case 0: LAUNCH_LN_BWD(THR, EPT, false, 0); break; \
                case 1: LAUNCH_LN_BWD(THR, EPT, false, 1); break; \
                case 2: LAUNCH_LN_BWD(THR, EPT, false, 2); break; \
                case 3: LAUNCH_LN_BWD(THR, EPT, false, 3); break; \
                case 4: LAUNCH_LN_BWD(THR, EPT, true,  0); break; \
                case 5: LAUNCH_LN_BWD(THR, EPT, true,  1); break; \
                case 6: LAUNCH_LN_BWD(THR, EPT, true,  2); break; \
                case 7: LAUNCH_LN_BWD(THR, EPT, true,  3); break; \
            } \
        } while (0)

    if (M <= 128)       DISPATCH_BWD(32, 4);
    else if (M <= 256)  DISPATCH_BWD(64, 4);
    else if (M <= 512)  DISPATCH_BWD(128, 4);
    else if (M <= 1024) DISPATCH_BWD(256, 4);
    else                DISPATCH_BWD(256, 8);

    #undef DISPATCH_BWD
    #undef LAUNCH_LN_BWD
    return 0;
}

int g1nn_hlg_target_val_ce_dlogits(
    const void* pred_logits, const void* target_val, const void* valid, const void* support,
    void* dlogits_out, void* loss_out, void* qmean_out,
    int b_rows, int K,
    float v_min, float v_max, float bin_w, float inv_s2, float loss_weight,
    int in_bf16, int out_bf16, int has_valid,
    void* stream_vp
) {
    if (K <= 0 || K > 32) return 1;
    hipStream_t st = static_cast<hipStream_t>(stream_vp);
    const int n_ctas = min((b_rows + 7) / 8, 192);
    const dim3 grid(max(n_ctas, 1));
    int key = ((in_bf16 ? 4 : 0) | (out_bf16 ? 2 : 0) | (has_valid ? 1 : 0));

    #define LAUNCH_HLG(IB, OB, HV) \
        hipLaunchKernelGGL( \
            (k_hlg_target_val_ce_dlogits<IB, OB, HV>), grid, dim3(256), 0, st, \
            pred_logits, static_cast<const float*>(target_val), static_cast<const float*>(valid), \
            static_cast<const float*>(support), dlogits_out, \
            static_cast<float*>(loss_out), static_cast<float*>(qmean_out), \
            b_rows, K, v_min, v_max, bin_w, inv_s2, loss_weight)

    switch (key) {
        case 0: LAUNCH_HLG(false, false, false); break;
        case 1: LAUNCH_HLG(false, false, true);  break;
        case 2: LAUNCH_HLG(false, true,  false); break;
        case 3: LAUNCH_HLG(false, true,  true);  break;
        case 4: LAUNCH_HLG(true,  false, false); break;
        case 5: LAUNCH_HLG(true,  false, true);  break;
        case 6: LAUNCH_HLG(true,  true,  false); break;
        case 7: LAUNCH_HLG(true,  true,  true);  break;
    }
    #undef LAUNCH_HLG
    return 0;
}

int g1nn_fill_sparse_goal_bones(
    const void* frame, const void* ref_last, const void* ref_ptr, const void* goal_offs, const void* q0,
    void* aobs, void* cobs,
    int b_rows, int g_steps,
    int64_t a_stride, int64_t a_gref_off, int64_t c_stride, int64_t c_gref_off,
    int ref_fp16, int out_bf16, int write_a, int write_c,
    void* stream_vp
) {
    if (b_rows <= 0 || g_steps <= 0) return 0;
    hipStream_t st = static_cast<hipStream_t>(stream_vp);
    const int n_pairs = b_rows * g_steps;
    const dim3 grid((n_pairs + 3) / 4);
    int key = ((ref_fp16 ? 8 : 0) | (out_bf16 ? 4 : 0) | (write_a ? 2 : 0) | (write_c ? 1 : 0));

    #define LAUNCH_FSG(RF, OB, WA, WC) \
        hipLaunchKernelGGL( \
            (k_fill_sparse_goal_bones<RF, OB, WA, WC>), grid, dim3(128), 0, st, \
            static_cast<const int32_t*>(frame), static_cast<const int32_t*>(ref_last), ref_ptr, \
            static_cast<const int32_t*>(goal_offs), static_cast<const float*>(q0), aobs, cobs, \
            b_rows, g_steps, a_stride, a_gref_off, c_stride, c_gref_off)

    switch (key) {
        case  1: LAUNCH_FSG(false, false, false, true);  break;
        case  2: LAUNCH_FSG(false, false, true,  false); break;
        case  3: LAUNCH_FSG(false, false, true,  true);  break;
        case  5: LAUNCH_FSG(false, true,  false, true);  break;
        case  6: LAUNCH_FSG(false, true,  true,  false); break;
        case  7: LAUNCH_FSG(false, true,  true,  true);  break;
        case  9: LAUNCH_FSG(true,  false, false, true);  break;
        case 10: LAUNCH_FSG(true,  false, true,  false); break;
        case 11: LAUNCH_FSG(true,  false, true,  true);  break;
        case 13: LAUNCH_FSG(true,  true,  false, true);  break;
        case 14: LAUNCH_FSG(true,  true,  true,  false); break;
        case 15: LAUNCH_FSG(true,  true,  true,  true);  break;
        default: return 1;
    }
    #undef LAUNCH_FSG
    return 0;
}

int g1nn_normuon_prep_sym(
    const void* g, void* m_buf, void* uv_ptr, void* sq, const void* inf_ptr, const void* gs_ptr,
    float mom, int cnt, int hm, int hk, int out_bf16, void* stream_vp
) {
    hipStream_t st = static_cast<hipStream_t>(stream_vp);
    const int grid_r = min(hm, 32);
    const dim3 grid(cnt, max(grid_r, 1));
    if (out_bf16) {
        hipLaunchKernelGGL(
            (k_normuon_prep_sym<true>), grid, dim3(256), 0, st,
            static_cast<const float*>(g), static_cast<float*>(m_buf), uv_ptr,
            static_cast<float*>(sq), static_cast<const float*>(inf_ptr), static_cast<const float*>(gs_ptr),
            mom, hm, hk, grid_r);
    } else {
        hipLaunchKernelGGL(
            (k_normuon_prep_sym<false>), grid, dim3(256), 0, st,
            static_cast<const float*>(g), static_cast<float*>(m_buf), uv_ptr,
            static_cast<float*>(sq), static_cast<const float*>(inf_ptr), static_cast<const float*>(gs_ptr),
            mom, hm, hk, grid_r);
    }
    return 0;
}

int g1nn_normuon_sq_sum_bf16(
    const void* x_bf16, void* sq, int n_tot, int hm, int hk, void* stream_vp
) {
    hipStream_t st = static_cast<hipStream_t>(stream_vp);
    const int grid_r = min(hm, 32);
    hipLaunchKernelGGL(
        k_normuon_sq_sum_bf16, dim3(n_tot, max(grid_r, 1)), dim3(256), 0, st,
        static_cast<const uint16_t*>(x_bf16), static_cast<float*>(sq), hm, hk, grid_r);
    return 0;
}

int g1nn_normuon_rms_accum(
    const void* x_bf16, void* row_sq, void* tot_sq, int n_tot, int hm, int hk, float scale_d, void* stream_vp
) {
    hipStream_t st = static_cast<hipStream_t>(stream_vp);
    const int grid_r = min(hm, 64);
    hipLaunchKernelGGL(
        k_normuon_rms_accum, dim3(n_tot, max(grid_r, 1)), dim3(256), 0, st,
        static_cast<const uint16_t*>(x_bf16), static_cast<float*>(row_sq), static_cast<float*>(tot_sq),
        hm, hk, scale_d, grid_r);
    return 0;
}

int g1nn_normuon_rms_accum_white(
    const void* u_bf16, const void* b_bf16, void* usq, void* bsq, void* row_sq, void* tot_sq,
    int n_tot, int hm, int hk, float scale_d, void* stream_vp
) {
    hipStream_t st = static_cast<hipStream_t>(stream_vp);
    const int grid_r = min(hm, 64);
    hipLaunchKernelGGL(
        k_normuon_rms_accum_white, dim3(n_tot, max(grid_r, 1)), dim3(256), 0, st,
        static_cast<const uint16_t*>(u_bf16), static_cast<const uint16_t*>(b_bf16),
        static_cast<float*>(usq), static_cast<float*>(bsq),
        static_cast<float*>(row_sq), static_cast<float*>(tot_sq),
        hm, hk, scale_d, grid_r);
    return 0;
}

int g1nn_unit_rms_bwd_sym_gen(
    const void* gyp, const void* gym, const void* x_ptr, const void* w, const void* rrms,
    const void* rkp, const void* rkm, const void* rcp, const void* rcm,
    void* gx, const void* obs_istd, void* dw, void* pdw,
    int e_num, int b_rows, int D, int dp_pad, int dm_pad, int grid_per_e,
    float obs_clip_lim, float gx_scale,
    int mode, int do_gx, int shared_x, int fuse_obs_bwd, int has_gx_scale, int x_bf16,
    void* stream_vp
) {
    if (D <= 0 || D > 2048) return 1;
    hipStream_t st = static_cast<hipStream_t>(stream_vp);
    const dim3 grid(e_num * grid_per_e);
    const int me = (D <= 512) ? 2 : ((D <= 1024) ? 4 : 8);

    #define LAUNCH_RMS_GEN(ME, MD, DG, SX, FO, HS, XB) \
        hipLaunchKernelGGL( \
            (k_unit_rms_bwd_sym_gen<ME, MD, DG, SX, FO, HS, XB>), grid, dim3(256), 0, st, \
            static_cast<const uint16_t*>(gyp), static_cast<const uint16_t*>(gym), x_ptr, \
            static_cast<const float*>(w), static_cast<const float*>(rrms), \
            static_cast<const int32_t*>(rkp), static_cast<const int32_t*>(rkm), \
            static_cast<const float*>(rcp), static_cast<const float*>(rcm), \
            static_cast<float*>(gx), static_cast<const float*>(obs_istd), \
            static_cast<float*>(dw), static_cast<float*>(pdw), \
            b_rows, D, dp_pad, dm_pad, grid_per_e, obs_clip_lim, gx_scale)

    // Cover exact MimicDuo hot cases (Critic & GoalEnc); fallback to Triton for exotic flags
    if (x_bf16 && !has_gx_scale && me == 4) {
        if (mode == 1 && !do_gx && shared_x && !fuse_obs_bwd) { LAUNCH_RMS_GEN(4, 1, false, true, false, false, true); return 0; }
        if (mode == 1 &&  do_gx && shared_x &&  fuse_obs_bwd) { LAUNCH_RMS_GEN(4, 1, true,  true, true,  false, true); return 0; }
        if (mode == 0 &&  do_gx && shared_x &&  fuse_obs_bwd) { LAUNCH_RMS_GEN(4, 0, true,  true, true,  false, true); return 0; }
        if (mode == 0 &&  do_gx && shared_x && !fuse_obs_bwd) { LAUNCH_RMS_GEN(4, 0, true,  true, false, false, true); return 0; }
        if (mode == 1 &&  do_gx && shared_x && !fuse_obs_bwd) { LAUNCH_RMS_GEN(4, 1, true,  true, false, false, true); return 0; }
    }
    if (x_bf16 && !has_gx_scale && me == 2) {
        if (mode == 1 && !do_gx && !shared_x && !fuse_obs_bwd) { LAUNCH_RMS_GEN(2, 1, false, false, false, false, true); return 0; }
        if (mode == 1 &&  do_gx && !shared_x &&  fuse_obs_bwd) { LAUNCH_RMS_GEN(2, 1, true,  false, true,  false, true); return 0; }
        if (mode == 0 &&  do_gx && !shared_x &&  fuse_obs_bwd) { LAUNCH_RMS_GEN(2, 0, true,  false, true,  false, true); return 0; }
        if (mode == 1 && !do_gx &&  shared_x && !fuse_obs_bwd) { LAUNCH_RMS_GEN(2, 1, false, true,  false, false, true); return 0; }
        if (mode == 2 && !do_gx && !shared_x && !fuse_obs_bwd) { LAUNCH_RMS_GEN(2, 2, false, false, false, false, true); return 0; }
        if (mode == 3 && !do_gx && !shared_x && !fuse_obs_bwd) { LAUNCH_RMS_GEN(2, 3, false, false, false, false, true); return 0; }
    }
    if (x_bf16 && !has_gx_scale && me == 8) {
        if (mode == 1 && !do_gx && shared_x && !fuse_obs_bwd) { LAUNCH_RMS_GEN(8, 1, false, true, false, false, true); return 0; }
        if (mode == 1 &&  do_gx && shared_x &&  fuse_obs_bwd) { LAUNCH_RMS_GEN(8, 1, true,  true, true,  false, true); return 0; }
        if (mode == 0 &&  do_gx && shared_x &&  fuse_obs_bwd) { LAUNCH_RMS_GEN(8, 0, true,  true, true,  false, true); return 0; }
        if (mode == 0 &&  do_gx && shared_x && !fuse_obs_bwd) { LAUNCH_RMS_GEN(8, 0, true,  true, false, false, true); return 0; }
        if (mode == 1 &&  do_gx && shared_x && !fuse_obs_bwd) { LAUNCH_RMS_GEN(8, 1, true,  true, false, false, true); return 0; }
        if (mode == 1 && !do_gx && !shared_x && !fuse_obs_bwd) { LAUNCH_RMS_GEN(8, 1, false, false, false, false, true); return 0; }
        if (mode == 2 && !do_gx && !shared_x && !fuse_obs_bwd) { LAUNCH_RMS_GEN(8, 2, false, false, false, false, true); return 0; }
        if (mode == 3 && !do_gx && !shared_x && !fuse_obs_bwd) { LAUNCH_RMS_GEN(8, 3, false, false, false, false, true); return 0; }
    }
    #undef LAUNCH_RMS_GEN
    return 1;
}

int g1nn_actor_emb_rms_bwd_sym_hoist(
    const void* gyp, const void* gym, const void* x_in, const void* w, const void* rrms,
    const void* rkp, const void* rkm, const void* rcp, const void* rcm,
    const void* obs_istd, void* d_obs_out, void* gz_post, void* dw, void* pdw,
    int b_rows, int D, int prop_dim, int direct_dim, int z_dim, int dp_pad, int dm_pad,
    int64_t d_obs_stride, int grid_n, float obs_clip_lim, float inv_g_scale,
    int mode, int write_d_obs, int fuse_obs_bwd, int has_inv_scale,
    void* stream_vp
) {
    if (D <= 0 || D > 2048) return 1;
    hipStream_t st = static_cast<hipStream_t>(stream_vp);
    const dim3 grid(grid_n);

    #define LAUNCH_HOIST(ME, MD, WD, FO, HS) \
        hipLaunchKernelGGL( \
            (k_actor_emb_rms_bwd_sym_hoist<ME, MD, WD, FO, HS>), grid, dim3(256), 0, st, \
            static_cast<const uint16_t*>(gyp), static_cast<const uint16_t*>(gym), \
            static_cast<const uint16_t*>(x_in), static_cast<const float*>(w), static_cast<const float*>(rrms), \
            static_cast<const int32_t*>(rkp), static_cast<const int32_t*>(rkm), \
            static_cast<const float*>(rcp), static_cast<const float*>(rcm), \
            static_cast<const float*>(obs_istd), static_cast<float*>(d_obs_out), \
            static_cast<float*>(gz_post), static_cast<float*>(dw), static_cast<float*>(pdw), \
            b_rows, D, prop_dim, direct_dim, z_dim, dp_pad, dm_pad, d_obs_stride, grid_n, obs_clip_lim, inv_g_scale)

    if (D > 1024 && D <= 2048) {
        if (write_d_obs && fuse_obs_bwd) {
            if (mode == 2 && has_inv_scale)  { LAUNCH_HOIST(8, 2, true, true, true);  return 0; }
            if (mode == 3 && has_inv_scale)  { LAUNCH_HOIST(8, 3, true, true, true);  return 0; }
            if (mode == 2 && !has_inv_scale) { LAUNCH_HOIST(8, 2, true, true, false); return 0; }
            if (mode == 3 && !has_inv_scale) { LAUNCH_HOIST(8, 3, true, true, false); return 0; }
            if (mode == 1 && !has_inv_scale) { LAUNCH_HOIST(8, 1, true, true, false); return 0; }
            if (mode == 1 && has_inv_scale)  { LAUNCH_HOIST(8, 1, true, true, true);  return 0; }
            if (mode == 0 && !has_inv_scale) { LAUNCH_HOIST(8, 0, true, true, false); return 0; }
            if (mode == 0 && has_inv_scale)  { LAUNCH_HOIST(8, 0, true, true, true);  return 0; }
        }
        if (write_d_obs && !fuse_obs_bwd) {
            if (mode == 2 && has_inv_scale)  { LAUNCH_HOIST(8, 2, true, false, true);  return 0; }
            if (mode == 3 && has_inv_scale)  { LAUNCH_HOIST(8, 3, true, false, true);  return 0; }
            if (mode == 2 && !has_inv_scale) { LAUNCH_HOIST(8, 2, true, false, false); return 0; }
            if (mode == 3 && !has_inv_scale) { LAUNCH_HOIST(8, 3, true, false, false); return 0; }
            if (mode == 1 && !has_inv_scale) { LAUNCH_HOIST(8, 1, true, false, false); return 0; }
        }
        if (!write_d_obs) {
            if (mode == 2) { LAUNCH_HOIST(8, 2, false, false, false); return 0; }
            if (mode == 3) { LAUNCH_HOIST(8, 3, false, false, false); return 0; }
            if (mode == 1) { LAUNCH_HOIST(8, 1, false, false, false); return 0; }
        }
    }
    #undef LAUNCH_HOIST
    return 1;
}

int g1nn_packed_policy_head_bwd(
    const void* dact, const void* dlogp, const void* eps, const void* act, const void* raw,
    const void* lstd, const void* th, void* dmsraw_pad,
    void* dmb, void* dsb, void* pdmb, void* pdsb,
    int b_rows, int a_dim, int a_pad,
    float mean_scale, float std_scale, float log_std_min, float log_std_max, float beta, float grad_scale,
    int head_mode, int has_dlogp, int deterministic, int has_gscale, int mode, int grid_g,
    void* stream_vp
) {
    if (a_dim <= 0 || a_dim > 32 || a_pad > 32) return 1;
    hipStream_t st = static_cast<hipStream_t>(stream_vp);
    const dim3 grid(grid_g);

    #define LAUNCH_PHB(HM, HD, DET, HG, MD) \
        hipLaunchKernelGGL( \
            (k_packed_policy_head_bwd<HM, HD, DET, HG, MD>), grid, dim3(128), 0, st, \
            static_cast<const float*>(dact), static_cast<const float*>(dlogp), static_cast<const float*>(eps), \
            static_cast<const float*>(act), static_cast<const float*>(raw), \
            static_cast<const float*>(lstd), static_cast<const float*>(th), \
            static_cast<uint16_t*>(dmsraw_pad), static_cast<float*>(dmb), static_cast<float*>(dsb), \
            static_cast<float*>(pdmb), static_cast<float*>(pdsb), \
            b_rows, a_dim, a_pad, mean_scale, std_scale, log_std_min, log_std_max, beta, grad_scale, grid_g)

    if (head_mode == 1 && !deterministic && has_dlogp) {
        if (mode == 2 && has_gscale)  { LAUNCH_PHB(1, true, false, true,  2); return 0; }
        if (mode == 3 && has_gscale)  { LAUNCH_PHB(1, true, false, true,  3); return 0; }
        if (mode == 2 && !has_gscale) { LAUNCH_PHB(1, true, false, false, 2); return 0; }
        if (mode == 3 && !has_gscale) { LAUNCH_PHB(1, true, false, false, 3); return 0; }
        if (mode == 1 && !has_gscale) { LAUNCH_PHB(1, true, false, false, 1); return 0; }
        if (mode == 1 && has_gscale)  { LAUNCH_PHB(1, true, false, true,  1); return 0; }
        if (mode == 0 && !has_gscale) { LAUNCH_PHB(1, true, false, false, 0); return 0; }
        if (mode == 0 && has_gscale)  { LAUNCH_PHB(1, true, false, true,  0); return 0; }
    }
    if (head_mode == 0 && !deterministic && has_dlogp) {
        if (mode == 2 && has_gscale)  { LAUNCH_PHB(0, true, false, true,  2); return 0; }
        if (mode == 3 && has_gscale)  { LAUNCH_PHB(0, true, false, true,  3); return 0; }
        if (mode == 1 && !has_gscale) { LAUNCH_PHB(0, true, false, false, 1); return 0; }
    }
    #undef LAUNCH_PHB
    return 1;
}

int g1nn_add_sym_dw_swap(const void* g_pm, void* g32, int e_num, int M, int K, void* stream_vp) {
    if ((K & 3) != 0 || K <= 0 || M <= 0) return 1;
    hipStream_t st = static_cast<hipStream_t>(stream_vp);
    const int64_t total = static_cast<int64_t>(e_num) * M * (K >> 2);
    const dim3 grid(static_cast<unsigned int>((total + 255) / 256));
    hipLaunchKernelGGL(
        k_add_sym_dw_swap_vec4, grid, dim3(256), 0, st,
        static_cast<const uint16_t*>(g_pm), static_cast<float*>(g32), e_num, M, K);
    return 0;
}

int g1nn_add_sym_dw_gen(
    const void* gp, const void* gm,
    const void* rkp, const void* rkm, const void* rcp, const void* rcm,
    void* g32, int e_num, int M, int D, int dp_pad, int dm_pad, void* stream_vp
) {
    if (D <= 0 || M <= 0) return 1;
    hipStream_t st = static_cast<hipStream_t>(stream_vp);
    const int64_t total = static_cast<int64_t>(e_num) * M * D;
    const dim3 grid(static_cast<unsigned int>((total + 255) / 256));
    hipLaunchKernelGGL(
        k_add_sym_dw_gen, grid, dim3(256), 0, st,
        static_cast<const uint16_t*>(gp), static_cast<const uint16_t*>(gm),
        static_cast<const int32_t*>(rkp), static_cast<const int32_t*>(rkm),
        static_cast<const float*>(rcp), static_cast<const float*>(rcm),
        static_cast<float*>(g32), e_num, M, D, dp_pad, dm_pad);
    return 0;
}


int g1nn_unit_rms_bwd_primal_to_sym(
    const void* gy, const void* h_pm, const void* w, const void* rrms,
    void* gh_pm, void* dw, void* pdw,
    int b_rows, int M, int grid_n,
    int64_t stride_h_pm, int64_t stride_gh_pm,
    int mode, void* stream_vp
) {
    const bool align16 = ((M & 7) == 0) && ((stride_h_pm & 7) == 0) && ((stride_gh_pm & 7) == 0)
        && ((reinterpret_cast<uintptr_t>(gy) & 15) == 0) && ((reinterpret_cast<uintptr_t>(h_pm) & 15) == 0)
        && ((reinterpret_cast<uintptr_t>(gh_pm) & 15) == 0);
    if (!((M == 128 && (stride_h_pm & 3) == 0 && (stride_gh_pm & 3) == 0) || (M == 256 && align16))) return 1;
    hipStream_t st = static_cast<hipStream_t>(stream_vp);
    int g_w = grid_n;
    if (mode == 0) g_w = max(1, (b_rows + 3) / 4);
    else if (mode == 1) g_w = min(max(1, (b_rows + 3) / 4), 384);
    const dim3 grid(g_w);
    #define LAUNCH_RMSP(EPT, MD) \
        hipLaunchKernelGGL( \
            (k_unit_rms_bwd_primal_to_sym_warp<EPT, MD>), grid, dim3(128), 0, st, \
            static_cast<const uint16_t*>(gy), static_cast<const uint16_t*>(h_pm), \
            static_cast<const float*>(w), static_cast<const float*>(rrms), \
            static_cast<uint16_t*>(gh_pm), static_cast<float*>(dw), static_cast<float*>(pdw), \
            b_rows, M, g_w, stride_h_pm, stride_gh_pm)
    if (M == 128) {
        switch (mode & 3) {
            case 0: LAUNCH_RMSP(4, 0); break;
            case 1: LAUNCH_RMSP(4, 1); break;
            case 2: LAUNCH_RMSP(4, 2); break;
            case 3: LAUNCH_RMSP(4, 3); break;
        }
    } else {
        switch (mode & 3) {
            case 0: LAUNCH_RMSP(8, 0); break;
            case 1: LAUNCH_RMSP(8, 1); break;
            case 2: LAUNCH_RMSP(8, 2); break;
            case 3: LAUNCH_RMSP(8, 3); break;
        }
    }
    #undef LAUNCH_RMSP
    return 0;
}

int g1nn_fused_obs_norm_ens_rms_sym_fwd(
    const void* cobs, const void* obs_mean, const void* obs_istd, const void* w,
    const void* pa, const void* pb, const void* xca, const void* xcb,
    const void* ma, const void* mb, const void* mca, const void* mcb,
    void* cobs_norm_out, void* xp_out, void* xm_out, void* rstd_out,
    int b_rows, int D, int Dp, int Dm, int Dp_pad, int Dm_pad,
    float obs_clip, float norm_eps,
    int e_num, int in_bf16, int has_obs_norm, int save_cobs_norm, int save_stats,
    void* stream_vp
) {
    if (D <= 0 || D > 2048 || e_num != 2) return 1;
    hipStream_t st = static_cast<hipStream_t>(stream_vp);
    const dim3 grid(b_rows);
    const int key = ((in_bf16 ? 8 : 0) | (has_obs_norm ? 4 : 0) | (save_cobs_norm ? 2 : 0) | (save_stats ? 1 : 0));
    #define LAUNCH_FENS(IB, HON, SCN, SS) \
        hipLaunchKernelGGL( \
            (k_fused_obs_norm_ens_rms_sym_fwd<IB, HON, SCN, SS, 2>), grid, dim3(256), 0, st, \
            cobs, static_cast<const float*>(obs_mean), static_cast<const float*>(obs_istd), static_cast<const float*>(w), \
            static_cast<const int32_t*>(pa), static_cast<const int32_t*>(pb), static_cast<const float*>(xca), static_cast<const float*>(xcb), \
            static_cast<const int32_t*>(ma), static_cast<const int32_t*>(mb), static_cast<const float*>(mca), static_cast<const float*>(mcb), \
            static_cast<uint16_t*>(cobs_norm_out), static_cast<uint16_t*>(xp_out), static_cast<uint16_t*>(xm_out), static_cast<float*>(rstd_out), \
            b_rows, D, Dp, Dm, Dp_pad, Dm_pad, obs_clip, norm_eps)
    switch (key) {
        case  0: LAUNCH_FENS(false, false, false, false); break;
        case  1: LAUNCH_FENS(false, false, false, true);  break;
        case  2: LAUNCH_FENS(false, false, true,  false); break;
        case  3: LAUNCH_FENS(false, false, true,  true);  break;
        case  4: LAUNCH_FENS(false, true,  false, false); break;
        case  5: LAUNCH_FENS(false, true,  false, true);  break;
        case  6: LAUNCH_FENS(false, true,  true,  false); break;
        case  7: LAUNCH_FENS(false, true,  true,  true);  break;
        case  8: LAUNCH_FENS(true,  false, false, false); break;
        case  9: LAUNCH_FENS(true,  false, false, true);  break;
        case 10: LAUNCH_FENS(true,  false, true,  false); break;
        case 11: LAUNCH_FENS(true,  false, true,  true);  break;
        case 12: LAUNCH_FENS(true,  true,  false, false); break;
        case 13: LAUNCH_FENS(true,  true,  false, true);  break;
        case 14: LAUNCH_FENS(true,  true,  true,  false); break;
        case 15: LAUNCH_FENS(true,  true,  true,  true);  break;
    }
    #undef LAUNCH_FENS
    return 0;
}

int g1nn_fused_obs_norm_split_ge_rms_sym_fwd(
    const void* obs, const void* obs_mean, const void* obs_istd, const void* ge_w,
    const void* pa, const void* pb, const void* xca, const void* xcb,
    const void* ma, const void* mb, const void* mca, const void* mcb,
    void* x_in, void* g_x_in, void* g_in_p, void* g_in_m, void* g_in_r,
    int b_rows, int in_dim, int prop_dim, int direct_dim, int goal_dim, int trunk_in_dim,
    int Dp, int Dm, int Dp_pad, int Dm_pad,
    float obs_clip, float rms_eps, int in_bf16, int has_obs_norm,
    void* stream_vp
) {
    if (goal_dim <= 0 || goal_dim > 1024) return 1;
    hipStream_t st = static_cast<hipStream_t>(stream_vp);
    const dim3 grid(b_rows);
    const int key = ((in_bf16 ? 2 : 0) | (has_obs_norm ? 1 : 0));
    #define LAUNCH_FSPL(IB, HON) \
        hipLaunchKernelGGL( \
            (k_fused_obs_norm_split_ge_rms_sym_fwd<IB, HON>), grid, dim3(256), 0, st, \
            obs, static_cast<const float*>(obs_mean), static_cast<const float*>(obs_istd), static_cast<const float*>(ge_w), \
            static_cast<const int32_t*>(pa), static_cast<const int32_t*>(pb), static_cast<const float*>(xca), static_cast<const float*>(xcb), \
            static_cast<const int32_t*>(ma), static_cast<const int32_t*>(mb), static_cast<const float*>(mca), static_cast<const float*>(mcb), \
            static_cast<uint16_t*>(x_in), static_cast<uint16_t*>(g_x_in), static_cast<uint16_t*>(g_in_p), static_cast<uint16_t*>(g_in_m), static_cast<float*>(g_in_r), \
            in_dim, prop_dim, direct_dim, goal_dim, trunk_in_dim, Dp, Dm, Dp_pad, Dm_pad, obs_clip, rms_eps)
    switch (key) {
        case 0: LAUNCH_FSPL(false, false); break;
        case 1: LAUNCH_FSPL(false, true);  break;
        case 2: LAUNCH_FSPL(true,  false); break;
        case 3: LAUNCH_FSPL(true,  true);  break;
    }
    #undef LAUNCH_FSPL
    return 0;
}

int g1nn_fused_goal_tanh_emb_rms_sym_fwd(
    const void* zraw_pm, const void* zb, const void* emb_w,
    const void* pa, const void* pb, const void* xca, const void* xcb,
    const void* ma, const void* mb, const void* mca, const void* mcb,
    void* z_fp32, void* x_in, void* xp_out, void* xm_out, void* emb_r,
    int b_rows, int prop_dim, int z_half, int trunk_in_dim,
    int Dp, int Dm, int Dp_pad, int Dm_pad,
    float rms_eps, void* stream_vp
) {
    if (trunk_in_dim <= 0 || trunk_in_dim > 2048 || z_half > 256) return 1;
    hipStream_t st = static_cast<hipStream_t>(stream_vp);
    const dim3 grid(b_rows);
    hipLaunchKernelGGL(
        k_fused_goal_tanh_emb_rms_sym_fwd, grid, dim3(256), 0, st,
        static_cast<const uint16_t*>(zraw_pm), static_cast<const float*>(zb), static_cast<const float*>(emb_w),
        static_cast<const int32_t*>(pa), static_cast<const int32_t*>(pb), static_cast<const float*>(xca), static_cast<const float*>(xcb),
        static_cast<const int32_t*>(ma), static_cast<const int32_t*>(mb), static_cast<const float*>(mca), static_cast<const float*>(mcb),
        static_cast<float*>(z_fp32), static_cast<uint16_t*>(x_in), static_cast<uint16_t*>(xp_out), static_cast<uint16_t*>(xm_out), static_cast<float*>(emb_r),
        b_rows, prop_dim, z_half, trunk_in_dim, Dp, Dm, Dp_pad, Dm_pad, rms_eps);
    return 0;
}


int g1nn_add_sym_dw_swap_splitk(
    const void* g_pm_split, void* g32, int S, int M, int K, void* stream_vp
) {
    if ((K & 3) != 0 || S <= 0 || M <= 0 || K <= 0) return 1;
    hipStream_t st = static_cast<hipStream_t>(stream_vp);
    const int64_t mk4 = (static_cast<int64_t>(M) * K) / 4;
    const dim3 grid(static_cast<unsigned int>((mk4 + 255) / 256));
    hipLaunchKernelGGL(
        k_add_sym_dw_swap_splitk, grid, dim3(256), 0, st,
        static_cast<const uint16_t*>(g_pm_split), static_cast<float*>(g32), S, M, K);
    return 0;
}

int g1nn_add_sym_dw_gen_splitk(
    const void* gp_split, const void* gm_split,
    const void* rkp, const void* rkm, const void* rcp, const void* rcm,
    void* g32, int S, int M, int D, int dp_pad, int dm_pad, void* stream_vp
) {
    if (S <= 0 || M <= 0 || D <= 0) return 1;
    hipStream_t st = static_cast<hipStream_t>(stream_vp);
    const int64_t md = static_cast<int64_t>(M) * D;
    const dim3 grid(static_cast<unsigned int>((md + 255) / 256));
    hipLaunchKernelGGL(
        k_add_sym_dw_gen_splitk, grid, dim3(256), 0, st,
        static_cast<const uint16_t*>(gp_split), static_cast<const uint16_t*>(gm_split),
        static_cast<const int32_t*>(rkp), static_cast<const int32_t*>(rkm),
        static_cast<const float*>(rcp), static_cast<const float*>(rcm),
        static_cast<float*>(g32), S, M, D, dp_pad, dm_pad);
    return 0;
}

}  // extern "C"
