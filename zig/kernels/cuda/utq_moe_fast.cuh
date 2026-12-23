// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "utq_common.cuh"
#include "utq_decode_fast.cuh"
#include "utq_prefill.cuh"

namespace utq {

// Dynamic runtime LUT lookup from a 2-slot shared-memory table (avoids separate-symbol SMEM ternary aliasing).
__device__ __forceinline__ void utq_load_dyn_lut(uint8_t (&slot)[512], const int8_t* __restrict__ lut_blob, uint32_t cb_id, uint32_t tid) {
    const uint32_t off = (cb_id == 0u) ? 0u : ((cb_id == 1u) ? 128u : 640u);
    const uint32_t nvec = (cb_id == 0u) ? 8u : ((cb_id == 1u) ? 16u : 32u);
    if (tid < nvec) {
        reinterpret_cast<uint4*>(slot)[tid] = __ldg(reinterpret_cast<const uint4*>(lut_blob + off) + tid);
    }
}

__device__ __forceinline__ float utq_dyn_lut_lookup(const uint8_t (&slot)[512], uint32_t st16, uint32_t cb_id) {
    const uint32_t h = st16 * MUL_CONST;
    if (cb_id == 0u) return static_cast<float>(static_cast<int8_t>(slot[h >> 25u]));
    const uint32_t idx = (cb_id == 1u) ? ((h >> 23u) & 255u) : ((h >> 22u) & 511u);
    const float mag = static_cast<float>(slot[idx]);
    return __uint_as_float(__float_as_uint(mag) | (h & 0x80000000u));
}

// High-occupancy Split-K M=1 fused gate+up MoE decode for uniform rate (4 warps, PIPE=2, 2 KiB SMEM slice <= 1024).
template <uint32_t CB_ID, uint32_t BPW_X2>
__device__ __forceinline__ void utq_moe_gu_sk_b1_impl(
    const uint32_t* __restrict__ gate_words,
    const float* __restrict__ gate_scales,
    const uint32_t* __restrict__ up_words,
    const float* __restrict__ up_scales,
    const uint16_t* __restrict__ X_bf16,
    const uint32_t* __restrict__ signs_all,
    const uint32_t* __restrict__ expert_ids,
    float* __restrict__ gate_part,
    float* __restrict__ up_part,
    __nv_bfloat16* __restrict__ inter_out,
    const int8_t* __restrict__ d_lut_i8,
    uint32_t N,
    uint32_t K,
    uint32_t topk,
    int split_k,
    int signs_shared) {
    constexpr uint32_t nwords = 4u * BPW_X2;
    constexpr int NWARPS = 4;

    const uint32_t rt = static_cast<uint32_t>(blockIdx.x);
    const uint32_t g = static_cast<uint32_t>(blockIdx.y);
    const uint32_t slots = static_cast<uint32_t>(gridDim.y);
    const uint32_t sk = static_cast<uint32_t>(blockIdx.z);
    const uint32_t n_rt = N >> 5;
    if (rt >= n_rt || g >= slots) return;
    const uint32_t e = expert_ids[g];
    const uint32_t tok = g / topk;

    __shared__ UtqLutSmem<CB_ID> s_lut;
    alignas(16) __shared__ uint16_t s_x[1024];
    alignas(16) __shared__ float s_acc[NWARPS][2][32];

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;

    s_lut.load(d_lut_i8, tid);

    const uint32_t n_b128 = K >> 7;
    const uint32_t sk_tot = (split_k > 1) ? static_cast<uint32_t>(split_k) : 1u;
    const uint32_t b_per = (n_b128 + sk_tot - 1u) / sk_tot;
    const uint32_t b128_0 = sk * b_per;
    const uint32_t b128_1 = (b128_0 + b_per < n_b128) ? (b128_0 + b_per) : n_b128;
    const uint32_t b128_cnt = (b128_1 > b128_0) ? (b128_1 - b128_0) : 0u;

    const uint32_t* signs_e = signs_shared ? signs_all : (signs_all + static_cast<size_t>(e) * (K >> 5));
    utq_rot_slice_to_smem(X_bf16 + static_cast<size_t>(tok) * K, signs_e, s_x, b128_0, b128_cnt, warp, static_cast<uint32_t>(NWARPS), lane);
    __syncthreads();

    const int n_cb = static_cast<int>(K >> 3);
    const int cb0 = static_cast<int>(b128_0 << 4);
    const int cb1 = static_cast<int>(b128_1 << 4);
    const int cb_per_w = ((cb1 - cb0) + NWARPS - 1) / NWARPS;
    const int w_cb0 = cb0 + static_cast<int>(warp) * cb_per_w;
    const int w_cb1 = (w_cb0 + cb_per_w < cb1) ? (w_cb0 + cb_per_w) : cb1;

    float ag0 = 0.0f, ag1 = 0.0f, au0 = 0.0f, au1 = 0.0f;
    if (w_cb0 < w_cb1) {
        const UtqTileLoader<BPW_X2> loader(lane);
        const size_t tile_off = (static_cast<size_t>(e) * n_rt + rt) * static_cast<size_t>(n_cb) * nwords;
        const uint32_t* wg = gate_words + tile_off;
        const uint32_t* wu = up_words + tile_off;

        auto step_cb = [&](int cb_idx, const typename UtqTileLoader<BPW_X2>::Raw& rg,
            const typename UtqTileLoader<BPW_X2>::Raw& ru) {
            const uint4 xp = *reinterpret_cast<const uint4*>(s_x + static_cast<uint32_t>((cb_idx - cb0) << 3));
            const float x0 = __uint_as_float(xp.x << 16);
            const float x1 = __uint_as_float(xp.x & 0xFFFF0000u);
            const float x2 = __uint_as_float(xp.y << 16);
            const float x3 = __uint_as_float(xp.y & 0xFFFF0000u);
            const float x4 = __uint_as_float(xp.z << 16);
            const float x5 = __uint_as_float(xp.z & 0xFFFF0000u);
            const float x6 = __uint_as_float(xp.w << 16);
            const float x7 = __uint_as_float(xp.w & 0xFFFF0000u);
            uint32_t stg[8], stu[8];
            loader.unpack(rg, stg);
            loader.unpack(ru, stu);
            ag0 = fmaf(s_lut.lookup_i8_f32(stg[0]), x0, ag0);
            ag1 = fmaf(s_lut.lookup_i8_f32(stg[1]), x1, ag1);
            ag0 = fmaf(s_lut.lookup_i8_f32(stg[2]), x2, ag0);
            ag1 = fmaf(s_lut.lookup_i8_f32(stg[3]), x3, ag1);
            ag0 = fmaf(s_lut.lookup_i8_f32(stg[4]), x4, ag0);
            ag1 = fmaf(s_lut.lookup_i8_f32(stg[5]), x5, ag1);
            ag0 = fmaf(s_lut.lookup_i8_f32(stg[6]), x6, ag0);
            ag1 = fmaf(s_lut.lookup_i8_f32(stg[7]), x7, ag1);
            au0 = fmaf(s_lut.lookup_i8_f32(stu[0]), x0, au0);
            au1 = fmaf(s_lut.lookup_i8_f32(stu[1]), x1, au1);
            au0 = fmaf(s_lut.lookup_i8_f32(stu[2]), x2, au0);
            au1 = fmaf(s_lut.lookup_i8_f32(stu[3]), x3, au1);
            au0 = fmaf(s_lut.lookup_i8_f32(stu[4]), x4, au0);
            au1 = fmaf(s_lut.lookup_i8_f32(stu[5]), x5, au1);
            au0 = fmaf(s_lut.lookup_i8_f32(stu[6]), x6, au0);
            au1 = fmaf(s_lut.lookup_i8_f32(stu[7]), x7, au1);
        };

        typename UtqTileLoader<BPW_X2>::Raw pg[2], pu[2];
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            if (w_cb0 + p < w_cb1) {
                pg[p] = loader.prefetch(wg + static_cast<size_t>(w_cb0 + p) * nwords);
                pu[p] = loader.prefetch(wu + static_cast<size_t>(w_cb0 + p) * nwords);
            } else {
                pg[p] = UtqTileLoader<BPW_X2>::zero_raw();
                pu[p] = UtqTileLoader<BPW_X2>::zero_raw();
            }
        }
        int cb = w_cb0;
        for (; cb + 2 < w_cb1; cb += 2) {
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                const auto cg = pg[p], cu = pu[p];
                pg[p] = loader.prefetch(wg + static_cast<size_t>(cb + p + 2) * nwords);
                pu[p] = loader.prefetch(wu + static_cast<size_t>(cb + p + 2) * nwords);
                step_cb(cb + p, cg, cu);
            }
        }
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            if (cb + p < w_cb1) step_cb(cb + p, pg[p], pu[p]);
        }
    }

    s_acc[warp][0][lane] = ag0 + ag1;
    s_acc[warp][1][lane] = au0 + au1;
    __syncthreads();

    if (warp == 0u) {
        const uint32_t row = rt * 32u + lane;
        const float sg = ((s_acc[0][0][lane] + s_acc[1][0][lane]) + (s_acc[2][0][lane] + s_acc[3][0][lane])) * LUT_UNIT_SCALE;
        const float su = ((s_acc[0][1][lane] + s_acc[1][1][lane]) + (s_acc[2][1][lane] + s_acc[3][1][lane])) * LUT_UNIT_SCALE;
        if (sk_tot == 1u) {
            const float gv = sg * __ldg(gate_scales + static_cast<size_t>(e) * N + row);
            const float uv = su * __ldg(up_scales + static_cast<size_t>(e) * N + row);
            inter_out[static_cast<size_t>(g) * N + row] = __float2bfloat16_rn(utq_swiglu_act(gv, uv, 1u, 0.0f, 0.0f));
        } else {
            const size_t plane = static_cast<size_t>(slots) * N;
            const size_t idx = static_cast<size_t>(sk) * plane + static_cast<size_t>(g) * N + row;
            gate_part[idx] = sg;
            up_part[idx] = su;
        }
    }
}

// High-occupancy Split-K M=1 fused gate+up MoE decode for mixed per-expert rates (s47, c30, c47).
__device__ __forceinline__ void utq_moe_gu_sk_mixed_b1_impl(
    const uint32_t* __restrict__ gate_words,
    const float* __restrict__ gate_scales,
    const uint8_t* __restrict__ g_rate_cb,
    const uint64_t* __restrict__ g_word_off,
    const uint32_t* __restrict__ up_words,
    const float* __restrict__ up_scales,
    const uint8_t* __restrict__ u_rate_cb,
    const uint64_t* __restrict__ u_word_off,
    const uint16_t* __restrict__ X_bf16,
    const uint32_t* __restrict__ signs_all,
    const uint32_t* __restrict__ expert_ids,
    float* __restrict__ gate_part,
    float* __restrict__ up_part,
    __nv_bfloat16* __restrict__ inter_out,
    const int8_t* __restrict__ lut_blob,
    uint32_t N,
    uint32_t K,
    uint32_t topk,
    int split_k,
    int signs_shared) {
    constexpr int NWARPS = 4;
    const uint32_t rt = static_cast<uint32_t>(blockIdx.x);
    const uint32_t g = static_cast<uint32_t>(blockIdx.y);
    const uint32_t slots = static_cast<uint32_t>(gridDim.y);
    const uint32_t sk = static_cast<uint32_t>(blockIdx.z);
    const uint32_t n_rt = N >> 5;
    if (rt >= n_rt || g >= slots) return;
    const uint32_t e = expert_ids[g];
    const uint32_t tok = g / topk;

    const uint8_t rcg = g_rate_cb[e];
    const uint8_t rcu = u_rate_cb[e];
    const uint32_t cbg = static_cast<uint32_t>(rcg >> 4), bpwg = static_cast<uint32_t>(rcg & 0xFu);
    const uint32_t cbu = static_cast<uint32_t>(rcu >> 4), bpwu = static_cast<uint32_t>(rcu & 0xFu);
    const uint32_t u_slot = (cbu == cbg) ? 0u : 1u;

    alignas(16) __shared__ uint8_t s_lut[2][512];
    alignas(16) __shared__ uint16_t s_x[1024];
    alignas(16) __shared__ float s_acc[NWARPS][2][32];

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;

    utq_load_dyn_lut(s_lut[0], lut_blob, cbg, tid);
    if (u_slot != 0u) utq_load_dyn_lut(s_lut[1], lut_blob, cbu, tid);

    const uint32_t n_b128 = K >> 7;
    const uint32_t sk_tot = (split_k > 1) ? static_cast<uint32_t>(split_k) : 1u;
    const uint32_t b_per = (n_b128 + sk_tot - 1u) / sk_tot;
    const uint32_t b128_0 = sk * b_per;
    const uint32_t b128_1 = (b128_0 + b_per < n_b128) ? (b128_0 + b_per) : n_b128;
    const uint32_t b128_cnt = (b128_1 > b128_0) ? (b128_1 - b128_0) : 0u;

    const uint32_t* signs_e = signs_shared ? signs_all : (signs_all + static_cast<size_t>(e) * (K >> 5));
    utq_rot_slice_to_smem(X_bf16 + static_cast<size_t>(tok) * K, signs_e, s_x, b128_0, b128_cnt, warp, static_cast<uint32_t>(NWARPS), lane);
    __syncthreads();

    const int n_cb = static_cast<int>(K >> 3);
    const int cb0 = static_cast<int>(b128_0 << 4);
    const int cb1 = static_cast<int>(b128_1 << 4);
    const int cb_per_w = ((cb1 - cb0) + NWARPS - 1) / NWARPS;
    const int w_cb0 = cb0 + static_cast<int>(warp) * cb_per_w;
    const int w_cb1 = (w_cb0 + cb_per_w < cb1) ? (w_cb0 + cb_per_w) : cb1;

    float ag0 = 0.0f, ag1 = 0.0f, au0 = 0.0f, au1 = 0.0f;
    if (w_cb0 < w_cb1) {
        const UtqRuntimeTileLoader load_g(bpwg, lane);
        const UtqRuntimeTileLoader load_u(bpwu, lane);
        const uint32_t nwg = 4u * bpwg, nwu = 4u * bpwu;
        const uint32_t* wg = gate_words + g_word_off[e] + static_cast<size_t>(rt) * n_cb * nwg;
        const uint32_t* wu = up_words + u_word_off[e] + static_cast<size_t>(rt) * n_cb * nwu;

        if (cbg == 0u && cbu == 0u) {
            const int8_t* lg = reinterpret_cast<const int8_t*>(s_lut[0]);
            const bool ldg_g = (lane < nwg), ldg_u = (lane < nwu);
            uint32_t rg = ldg_g ? __ldg(wg + static_cast<size_t>(w_cb0) * nwg + lane) : 0u;
            uint32_t ru = ldg_u ? __ldg(wu + static_cast<size_t>(w_cb0) * nwu + lane) : 0u;
            for (int cb = w_cb0; cb < w_cb1; ++cb) {
                uint32_t nrg = 0u, nru = 0u;
                if (cb + 1 < w_cb1) {
                    nrg = ldg_g ? __ldg(wg + static_cast<size_t>(cb + 1) * nwg + lane) : 0u;
                    nru = ldg_u ? __ldg(wu + static_cast<size_t>(cb + 1) * nwu + lane) : 0u;
                }
                const uint4 xp = *reinterpret_cast<const uint4*>(s_x + static_cast<uint32_t>((cb - cb0) << 3));
                const float x0 = __uint_as_float(xp.x << 16), x1 = __uint_as_float(xp.x & 0xFFFF0000u);
                const float x2 = __uint_as_float(xp.y << 16), x3 = __uint_as_float(xp.y & 0xFFFF0000u);
                const float x4 = __uint_as_float(xp.z << 16), x5 = __uint_as_float(xp.z & 0xFFFF0000u);
                const float x6 = __uint_as_float(xp.w << 16), x7 = __uint_as_float(xp.w & 0xFFFF0000u);
                uint32_t stg[8], stu[8];
                load_g.unpack_low(rg, stg);
                load_u.unpack_low(ru, stu);
                ag0 = fmaf(float(lg[(stg[0] * MUL_CONST) >> 25u]), x0, ag0);
                ag1 = fmaf(float(lg[(stg[1] * MUL_CONST) >> 25u]), x1, ag1);
                ag0 = fmaf(float(lg[(stg[2] * MUL_CONST) >> 25u]), x2, ag0);
                ag1 = fmaf(float(lg[(stg[3] * MUL_CONST) >> 25u]), x3, ag1);
                ag0 = fmaf(float(lg[(stg[4] * MUL_CONST) >> 25u]), x4, ag0);
                ag1 = fmaf(float(lg[(stg[5] * MUL_CONST) >> 25u]), x5, ag1);
                ag0 = fmaf(float(lg[(stg[6] * MUL_CONST) >> 25u]), x6, ag0);
                ag1 = fmaf(float(lg[(stg[7] * MUL_CONST) >> 25u]), x7, ag1);
                au0 = fmaf(float(lg[(stu[0] * MUL_CONST) >> 25u]), x0, au0);
                au1 = fmaf(float(lg[(stu[1] * MUL_CONST) >> 25u]), x1, au1);
                au0 = fmaf(float(lg[(stu[2] * MUL_CONST) >> 25u]), x2, au0);
                au1 = fmaf(float(lg[(stu[3] * MUL_CONST) >> 25u]), x3, au1);
                au0 = fmaf(float(lg[(stu[4] * MUL_CONST) >> 25u]), x4, au0);
                au1 = fmaf(float(lg[(stu[5] * MUL_CONST) >> 25u]), x5, au1);
                au0 = fmaf(float(lg[(stu[6] * MUL_CONST) >> 25u]), x6, au0);
                au1 = fmaf(float(lg[(stu[7] * MUL_CONST) >> 25u]), x7, au1);
                rg = nrg; ru = nru;
            }
        } else {
            auto rg = load_g.prefetch_any(wg + static_cast<size_t>(w_cb0) * nwg, lane);
            auto ru = load_u.prefetch_any(wu + static_cast<size_t>(w_cb0) * nwu, lane);
            for (int cb = w_cb0; cb < w_cb1; ++cb) {
                UtqRuntimeTileLoader::RawAny nrg{ 0u, 0u, 0u }, nru{ 0u, 0u, 0u };
                if (cb + 1 < w_cb1) {
                    nrg = load_g.prefetch_any(wg + static_cast<size_t>(cb + 1) * nwg, lane);
                    nru = load_u.prefetch_any(wu + static_cast<size_t>(cb + 1) * nwu, lane);
                }
                const uint4 xp = *reinterpret_cast<const uint4*>(s_x + static_cast<uint32_t>((cb - cb0) << 3));
                const float x0 = __uint_as_float(xp.x << 16), x1 = __uint_as_float(xp.x & 0xFFFF0000u);
                const float x2 = __uint_as_float(xp.y << 16), x3 = __uint_as_float(xp.y & 0xFFFF0000u);
                const float x4 = __uint_as_float(xp.z << 16), x5 = __uint_as_float(xp.z & 0xFFFF0000u);
                const float x6 = __uint_as_float(xp.w << 16), x7 = __uint_as_float(xp.w & 0xFFFF0000u);
                uint32_t stg[8], stu[8];
                load_g.unpack_any(rg, lane, stg);
                load_u.unpack_any(ru, lane, stu);
                ag0 = fmaf(utq_dyn_lut_lookup(s_lut[0], stg[0], cbg), x0, ag0);
                ag1 = fmaf(utq_dyn_lut_lookup(s_lut[0], stg[1], cbg), x1, ag1);
                ag0 = fmaf(utq_dyn_lut_lookup(s_lut[0], stg[2], cbg), x2, ag0);
                ag1 = fmaf(utq_dyn_lut_lookup(s_lut[0], stg[3], cbg), x3, ag1);
                ag0 = fmaf(utq_dyn_lut_lookup(s_lut[0], stg[4], cbg), x4, ag0);
                ag1 = fmaf(utq_dyn_lut_lookup(s_lut[0], stg[5], cbg), x5, ag1);
                ag0 = fmaf(utq_dyn_lut_lookup(s_lut[0], stg[6], cbg), x6, ag0);
                ag1 = fmaf(utq_dyn_lut_lookup(s_lut[0], stg[7], cbg), x7, ag1);
                au0 = fmaf(utq_dyn_lut_lookup(s_lut[u_slot], stu[0], cbu), x0, au0);
                au1 = fmaf(utq_dyn_lut_lookup(s_lut[u_slot], stu[1], cbu), x1, au1);
                au0 = fmaf(utq_dyn_lut_lookup(s_lut[u_slot], stu[2], cbu), x2, au0);
                au1 = fmaf(utq_dyn_lut_lookup(s_lut[u_slot], stu[3], cbu), x3, au1);
                au0 = fmaf(utq_dyn_lut_lookup(s_lut[u_slot], stu[4], cbu), x4, au0);
                au1 = fmaf(utq_dyn_lut_lookup(s_lut[u_slot], stu[5], cbu), x5, au1);
                au0 = fmaf(utq_dyn_lut_lookup(s_lut[u_slot], stu[6], cbu), x6, au0);
                au1 = fmaf(utq_dyn_lut_lookup(s_lut[u_slot], stu[7], cbu), x7, au1);
                rg = nrg; ru = nru;
            }
        }
    }

    s_acc[warp][0][lane] = ag0 + ag1;
    s_acc[warp][1][lane] = au0 + au1;
    __syncthreads();

    if (warp == 0u) {
        const uint32_t row = rt * 32u + lane;
        const float sg = ((s_acc[0][0][lane] + s_acc[1][0][lane]) + (s_acc[2][0][lane] + s_acc[3][0][lane])) * LUT_UNIT_SCALE;
        const float su = ((s_acc[0][1][lane] + s_acc[1][1][lane]) + (s_acc[2][1][lane] + s_acc[3][1][lane])) * LUT_UNIT_SCALE;
        if (sk_tot == 1u) {
            const float gv = sg * __ldg(gate_scales + static_cast<size_t>(e) * N + row);
            const float uv = su * __ldg(up_scales + static_cast<size_t>(e) * N + row);
            inter_out[static_cast<size_t>(g) * N + row] = __float2bfloat16_rn(utq_swiglu_act(gv, uv, 1u, 0.0f, 0.0f));
        } else {
            const size_t plane = static_cast<size_t>(slots) * N;
            const size_t idx = static_cast<size_t>(sk) * plane + static_cast<size_t>(g) * N + row;
            gate_part[idx] = sg;
            up_part[idx] = su;
        }
    }
}

// Inline-rotated M=1 MoE down_proj (uniform rate, K <= 512, 1 KiB SMEM, PIPE=2 prefetch).
template <uint32_t CB_ID, uint32_t BPW_X2>
__device__ __forceinline__ void utq_moe_down_rot_b1_impl(
    const uint32_t* __restrict__ words_all,
    const float* __restrict__ scales_all,
    const uint16_t* __restrict__ inter_bf16,
    const uint32_t* __restrict__ signs_all,
    const uint32_t* __restrict__ expert_ids,
    float* __restrict__ Y_f32,
    const int8_t* __restrict__ d_lut_i8,
    uint32_t N,
    uint32_t K,
    uint32_t topk,
    int signs_shared) {
    constexpr uint32_t nwords = 4u * BPW_X2;
    const uint32_t rt = static_cast<uint32_t>(blockIdx.x);
    const uint32_t g = static_cast<uint32_t>(blockIdx.y);
    const uint32_t n_rt = N >> 5;
    if (rt >= n_rt || g >= topk) return;
    const uint32_t e = expert_ids[g];

    __shared__ UtqLutSmem<CB_ID> s_lut;
    alignas(16) __shared__ uint16_t s_x[512];
    alignas(16) __shared__ float s_acc[4][32];

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;

    s_lut.load(d_lut_i8, tid);
    const uint32_t* signs_e = signs_shared ? signs_all : (signs_all + static_cast<size_t>(e) * (K >> 5));
    utq_rot_slice_to_smem(inter_bf16 + static_cast<size_t>(g) * K, signs_e, s_x, 0u, K >> 7, warp, 4u, lane);
    __syncthreads();

    const int n_cb = static_cast<int>(K >> 3);
    const int cb_per_w = (n_cb + 3) >> 2;
    const int w_cb0 = static_cast<int>(warp) * cb_per_w;
    const int w_cb1 = (w_cb0 + cb_per_w < n_cb) ? (w_cb0 + cb_per_w) : n_cb;

    float acc0 = 0.0f, acc1 = 0.0f;
    if (w_cb0 < w_cb1) {
        const UtqTileLoader<BPW_X2> loader(lane);
        const uint32_t* w_base = words_all + (static_cast<size_t>(e) * n_rt + rt) * static_cast<size_t>(n_cb) * nwords;
        auto step_cb = [&](int cb_idx, const typename UtqTileLoader<BPW_X2>::Raw& raw) {
            const uint4 xp = *reinterpret_cast<const uint4*>(s_x + static_cast<uint32_t>(cb_idx << 3));
            uint32_t st[8];
            loader.unpack(raw, st);
            acc0 = fmaf(s_lut.lookup_i8_f32(st[0]), __uint_as_float(xp.x << 16), acc0);
            acc1 = fmaf(s_lut.lookup_i8_f32(st[1]), __uint_as_float(xp.x & 0xFFFF0000u), acc1);
            acc0 = fmaf(s_lut.lookup_i8_f32(st[2]), __uint_as_float(xp.y << 16), acc0);
            acc1 = fmaf(s_lut.lookup_i8_f32(st[3]), __uint_as_float(xp.y & 0xFFFF0000u), acc1);
            acc0 = fmaf(s_lut.lookup_i8_f32(st[4]), __uint_as_float(xp.z << 16), acc0);
            acc1 = fmaf(s_lut.lookup_i8_f32(st[5]), __uint_as_float(xp.z & 0xFFFF0000u), acc1);
            acc0 = fmaf(s_lut.lookup_i8_f32(st[6]), __uint_as_float(xp.w << 16), acc0);
            acc1 = fmaf(s_lut.lookup_i8_f32(st[7]), __uint_as_float(xp.w & 0xFFFF0000u), acc1);
        };
        typename UtqTileLoader<BPW_X2>::Raw pr[2];
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            pr[p] = (w_cb0 + p < w_cb1) ? loader.prefetch(w_base + static_cast<size_t>(w_cb0 + p) * nwords)
                : UtqTileLoader<BPW_X2>::zero_raw();
        }
        int cb = w_cb0;
        for (; cb + 2 < w_cb1; cb += 2) {
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                const auto cur = pr[p];
                pr[p] = loader.prefetch(w_base + static_cast<size_t>(cb + p + 2) * nwords);
                step_cb(cb + p, cur);
            }
        }
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            if (cb + p < w_cb1) step_cb(cb + p, pr[p]);
        }
    }

    s_acc[warp][lane] = acc0 + acc1;
    __syncthreads();
    if (warp == 0u) {
        const uint32_t row = rt * 32u + lane;
        const float sum = (s_acc[0][lane] + s_acc[1][lane]) + (s_acc[2][lane] + s_acc[3][lane]);
        Y_f32[static_cast<size_t>(g) * N + row] = (sum * LUT_UNIT_SCALE) * __ldg(scales_all + static_cast<size_t>(e) * N + row);
    }
}

// Single-launch inline-rotated M=1 MoE down_proj for mixed per-expert rates (K <= 512, 1 KiB SMEM).
__device__ __forceinline__ void utq_moe_down_rot_mixed_b1_impl(
    const uint32_t* __restrict__ words_all,
    const float* __restrict__ scales_all,
    const uint8_t* __restrict__ e_rate_cb,
    const uint64_t* __restrict__ e_word_off,
    const uint16_t* __restrict__ inter_bf16,
    const uint32_t* __restrict__ signs_all,
    const uint32_t* __restrict__ expert_ids,
    float* __restrict__ Y_f32,
    const int8_t* __restrict__ lut_blob,
    uint32_t N,
    uint32_t K,
    uint32_t topk,
    int signs_shared) {
    const uint32_t rt = static_cast<uint32_t>(blockIdx.x);
    const uint32_t g = static_cast<uint32_t>(blockIdx.y);
    const uint32_t n_rt = N >> 5;
    if (rt >= n_rt || g >= topk) return;
    const uint32_t e = expert_ids[g];
    const uint8_t rc = e_rate_cb[e];
    const uint32_t cb_id = static_cast<uint32_t>(rc >> 4);
    const uint32_t bpw_x2 = static_cast<uint32_t>(rc & 0xFu);

    alignas(16) __shared__ uint8_t s_lut[512];
    alignas(16) __shared__ uint16_t s_x[512];
    alignas(16) __shared__ float s_acc[4][32];

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;

    utq_load_dyn_lut(s_lut, lut_blob, cb_id, tid);
    const uint32_t* signs_e = signs_shared ? signs_all : (signs_all + static_cast<size_t>(e) * (K >> 5));
    utq_rot_slice_to_smem(inter_bf16 + static_cast<size_t>(g) * K, signs_e, s_x, 0u, K >> 7, warp, 4u, lane);
    __syncthreads();

    const int n_cb = static_cast<int>(K >> 3);
    const int cb_per_w = (n_cb + 3) >> 2;
    const int w_cb0 = static_cast<int>(warp) * cb_per_w;
    const int w_cb1 = (w_cb0 + cb_per_w < n_cb) ? (w_cb0 + cb_per_w) : n_cb;

    float acc0 = 0.0f, acc1 = 0.0f;
    if (w_cb0 < w_cb1) {
        const UtqRuntimeTileLoader loader(bpw_x2, lane);
        const uint32_t nwords = 4u * bpw_x2;
        const uint32_t* w_base = words_all + e_word_off[e] + static_cast<size_t>(rt) * n_cb * nwords;
        if (cb_id == 0u) {
            const int8_t* lg = reinterpret_cast<const int8_t*>(s_lut);
            const bool ldg = (lane < nwords);
            uint32_t raw = ldg ? __ldg(w_base + static_cast<size_t>(w_cb0) * nwords + lane) : 0u;
            for (int cb = w_cb0; cb < w_cb1; ++cb) {
                uint32_t nraw = 0u;
                if (cb + 1 < w_cb1) nraw = ldg ? __ldg(w_base + static_cast<size_t>(cb + 1) * nwords + lane) : 0u;
                const uint4 xp = *reinterpret_cast<const uint4*>(s_x + static_cast<uint32_t>(cb << 3));
                uint32_t st[8];
                loader.unpack_low(raw, st);
                acc0 = fmaf(float(lg[(st[0] * MUL_CONST) >> 25u]), __uint_as_float(xp.x << 16), acc0);
                acc1 = fmaf(float(lg[(st[1] * MUL_CONST) >> 25u]), __uint_as_float(xp.x & 0xFFFF0000u), acc1);
                acc0 = fmaf(float(lg[(st[2] * MUL_CONST) >> 25u]), __uint_as_float(xp.y << 16), acc0);
                acc1 = fmaf(float(lg[(st[3] * MUL_CONST) >> 25u]), __uint_as_float(xp.y & 0xFFFF0000u), acc1);
                acc0 = fmaf(float(lg[(st[4] * MUL_CONST) >> 25u]), __uint_as_float(xp.z << 16), acc0);
                acc1 = fmaf(float(lg[(st[5] * MUL_CONST) >> 25u]), __uint_as_float(xp.z & 0xFFFF0000u), acc1);
                acc0 = fmaf(float(lg[(st[6] * MUL_CONST) >> 25u]), __uint_as_float(xp.w << 16), acc0);
                acc1 = fmaf(float(lg[(st[7] * MUL_CONST) >> 25u]), __uint_as_float(xp.w & 0xFFFF0000u), acc1);
                raw = nraw;
            }
        } else {
            auto raw = loader.prefetch_any(w_base + static_cast<size_t>(w_cb0) * nwords, lane);
            for (int cb = w_cb0; cb < w_cb1; ++cb) {
                UtqRuntimeTileLoader::RawAny nraw{ 0u, 0u, 0u };
                if (cb + 1 < w_cb1) nraw = loader.prefetch_any(w_base + static_cast<size_t>(cb + 1) * nwords, lane);
                const uint4 xp = *reinterpret_cast<const uint4*>(s_x + static_cast<uint32_t>(cb << 3));
                uint32_t st[8];
                loader.unpack_any(raw, lane, st);
                acc0 = fmaf(utq_dyn_lut_lookup(s_lut, st[0], cb_id), __uint_as_float(xp.x << 16), acc0);
                acc1 = fmaf(utq_dyn_lut_lookup(s_lut, st[1], cb_id), __uint_as_float(xp.x & 0xFFFF0000u), acc1);
                acc0 = fmaf(utq_dyn_lut_lookup(s_lut, st[2], cb_id), __uint_as_float(xp.y << 16), acc0);
                acc1 = fmaf(utq_dyn_lut_lookup(s_lut, st[3], cb_id), __uint_as_float(xp.y & 0xFFFF0000u), acc1);
                acc0 = fmaf(utq_dyn_lut_lookup(s_lut, st[4], cb_id), __uint_as_float(xp.z << 16), acc0);
                acc1 = fmaf(utq_dyn_lut_lookup(s_lut, st[5], cb_id), __uint_as_float(xp.z & 0xFFFF0000u), acc1);
                acc0 = fmaf(utq_dyn_lut_lookup(s_lut, st[6], cb_id), __uint_as_float(xp.w << 16), acc0);
                acc1 = fmaf(utq_dyn_lut_lookup(s_lut, st[7], cb_id), __uint_as_float(xp.w & 0xFFFF0000u), acc1);
                raw = nraw;
            }
        }
    }

    s_acc[warp][lane] = acc0 + acc1;
    __syncthreads();
    if (warp == 0u) {
        const uint32_t row = rt * 32u + lane;
        const float sum = (s_acc[0][lane] + s_acc[1][lane]) + (s_acc[2][lane] + s_acc[3][lane]);
        Y_f32[static_cast<size_t>(g) * N + row] = (sum * LUT_UNIT_SCALE) * __ldg(scales_all + static_cast<size_t>(e) * N + row);
    }
}

} // namespace utq
