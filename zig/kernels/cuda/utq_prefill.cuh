// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "common/utq_mma.cuh"
#include "utq_common.cuh"

namespace utq {

// BF16 Tensor Core prefill (mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32, sm_80..sm_121).
template <uint32_t CB_ID, uint32_t BPW_X2>
__device__ __forceinline__ void utq_prefill_bf16_tc_impl(
    const uint32_t* __restrict__ words_all,
    const float* __restrict__ scales_all,
    const __nv_bfloat16* __restrict__ X_rot_bf16,
    const UtqExpertTile* __restrict__ tiles,
    float* __restrict__ Y_f32,
    const int8_t* __restrict__ lut,
    int N,
    int K,
    __nv_bfloat16* __restrict__ dense,
    unsigned rows,
    const uint8_t* __restrict__ e_rate_cb,
    const uint64_t* __restrict__ e_word_off) {
    constexpr uint32_t nwords = 4u * BPW_X2;
    constexpr int LD_BF16 = 136;

    alignas(16) __shared__ uint16_t s_A[32][LD_BF16];
    alignas(16) __shared__ uint16_t s_W[32][LD_BF16];
    __shared__ UtqLutBf16Smem<CB_ID> s_lut;

    const unsigned start = blockIdx.y * 32u;
    const UtqExpertTile et = tiles ? tiles[blockIdx.y]
        : UtqExpertTile{0, start, rows - start < 32 ? rows - start : 32, 0};
    if (et.m_cnt == 0u) return;
    constexpr uint8_t expected = static_cast<uint8_t>((CB_ID << 4) | BPW_X2);
    if (e_rate_cb && e_rate_cb[et.expert] != expected) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tg = lane & 3;

    s_lut.load(lut, tid);
    __syncthreads();

    const int rt = blockIdx.x;
    const int n_rt = N >> 5;
    const int n_cb = K >> 3;
    const int n_b128 = K >> 7;
    const uint32_t* w_base = e_rate_cb
        ? words_all + e_word_off[et.expert] + static_cast<size_t>(rt) * n_cb * nwords
        : words_all + (static_cast<size_t>(et.expert) * n_rt + rt) * static_cast<size_t>(n_cb) * nwords;

    const int wm = warp >> 1;
    const int wn = warp & 1;
    const UtqLaneRingPlan<BPW_X2> plan(static_cast<uint32_t>(lane));
    const bool load_lo = (static_cast<uint32_t>(lane) < nwords);
    const bool load_hi = (nwords > 32u) && (static_cast<uint32_t>(lane) + 32u < nwords);

    float acc[2][4] = { { 0.0f, 0.0f, 0.0f, 0.0f }, { 0.0f, 0.0f, 0.0f, 0.0f } };

    for (int blk = 0; blk < n_b128; ++blk) {
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int idx16 = tid + p * 128;
            const int mr = idx16 >> 4;
            const int mc = (idx16 & 15) << 3;
            if (mr < static_cast<int>(et.m_cnt)) {
                *reinterpret_cast<uint4*>(&s_A[mr][mc]) = __ldg(reinterpret_cast<const uint4*>(
                    X_rot_bf16 + static_cast<size_t>(et.m_start + mr) * K + blk * 128 + mc));
            } else {
                *reinterpret_cast<uint4*>(&s_A[mr][mc]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }

        uint32_t tw_lo[4];
        uint32_t tw_hi[4];
        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            const int k8 = warp * 4 + t;
            const uint32_t* tw_g = w_base + static_cast<size_t>(blk * 16 + k8) * nwords;
            tw_lo[t] = load_lo ? __ldg(tw_g + lane) : 0u;
            if constexpr (nwords > 32u) {
                tw_hi[t] = load_hi ? __ldg(tw_g + lane + 32u) : 0u;
            } else {
                (void)load_hi;
                tw_hi[t] = 0u;
            }
        }
        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            const int k8 = warp * 4 + t;
            uint32_t st[8];
            plan.unpack(tw_lo[t], tw_hi[t], st);
            const uint32_t p0 = static_cast<uint32_t>(s_lut.lookup_bf16(st[0])) |
                (static_cast<uint32_t>(s_lut.lookup_bf16(st[1])) << 16);
            const uint32_t p1 = static_cast<uint32_t>(s_lut.lookup_bf16(st[2])) |
                (static_cast<uint32_t>(s_lut.lookup_bf16(st[3])) << 16);
            const uint32_t p2 = static_cast<uint32_t>(s_lut.lookup_bf16(st[4])) |
                (static_cast<uint32_t>(s_lut.lookup_bf16(st[5])) << 16);
            const uint32_t p3 = static_cast<uint32_t>(s_lut.lookup_bf16(st[6])) |
                (static_cast<uint32_t>(s_lut.lookup_bf16(st[7])) << 16);
            *reinterpret_cast<uint4*>(&s_W[lane][k8 * 8]) = make_uint4(p0, p1, p2, p3);
        }
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 128; ks += 16) {
            const int mr0 = wm * 16 + g;
            const int mr1 = mr0 + 8;
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_A[mr0][ks + tg * 2]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_A[mr1][ks + tg * 2]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_A[mr0][ks + 8 + tg * 2]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_A[mr1][ks + 8 + tg * 2]);
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int nr = wn * 16 + j * 8 + g;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_W[nr][ks + tg * 2]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_W[nr][ks + 8 + tg * 2]);
                qmm_frag::mma(acc[j], a0, a1, a2, a3, b0, b1);
            }
        }
        __syncthreads();
    }

    const int mr0 = wm * 16 + g;
    const int mr1 = mr0 + 8;
    const float* sr_e = scales_all + static_cast<size_t>(et.expert) * N + rt * 32;
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int nc0 = wn * 16 + j * 8 + tg * 2;
        const float sc0 = sr_e[nc0];
        const float sc1 = sr_e[nc0 + 1];
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int mr = i ? mr1 : mr0;
            if (mr >= static_cast<int>(et.m_cnt)) continue;
            const size_t pos = static_cast<size_t>(et.m_start + mr) * N + rt * 32 + nc0;
            const float a = acc[j][2 * i] * sc0;
            const float b = acc[j][2 * i + 1] * sc1;
            if (dense) {
                dense[pos] = __float2bfloat16_rn(a);
                dense[pos + 1] = __float2bfloat16_rn(b);
            } else {
                Y_f32[pos] = a;
                Y_f32[pos + 1] = b;
            }
        }
    }
}

// Row-major BF16 dense weight dequantization via 128-bit vector stores.
template <uint32_t CB_ID, uint32_t BPW_X2>
__device__ __forceinline__ void utq_dequant_dense_bf16_impl(
    const uint32_t* __restrict__ words_all,
    const float* __restrict__ scales_or_null,
    const int8_t* __restrict__ d_lut_i8,
    uint16_t* __restrict__ W_bf16,
    uint32_t rt_start,
    uint32_t row_count,
    uint32_t K) {
    constexpr uint32_t nwords = 4u * BPW_X2;
    constexpr int LD_BF16 = 136;

    __shared__ UtqLutSmem<CB_ID> s_lut;
    alignas(16) __shared__ uint16_t s_W[32][LD_BF16];

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t blk = static_cast<uint32_t>(blockIdx.x);
    const uint32_t rt_l = static_cast<uint32_t>(blockIdx.y);
    const uint32_t rt = rt_start + rt_l;
    const uint32_t n_cb = K >> 3;

    s_lut.load(d_lut_i8, tid);
    __syncthreads();

    const uint32_t global_row = rt * 32u + lane;
    const float sc_eff = (scales_or_null ? __ldg(scales_or_null + global_row) : 1.0f) * LUT_UNIT_SCALE;

    const UtqTileLoader<BPW_X2> loader(lane);
    const uint32_t* w_base = words_all + (static_cast<size_t>(rt) * n_cb + static_cast<size_t>(blk) * 16u) * nwords;

    typename UtqTileLoader<BPW_X2>::Raw raw[4];
    #pragma unroll
    for (uint32_t t = 0u; t < 4u; ++t) {
        const uint32_t k8 = warp * 4u + t;
        raw[t] = loader.prefetch(w_base + static_cast<size_t>(k8) * nwords);
    }
    #pragma unroll
    for (uint32_t t = 0u; t < 4u; ++t) {
        const uint32_t k8 = warp * 4u + t;
        uint32_t st[8];
        loader.unpack(raw[t], st);
        const __nv_bfloat162 b0 = __floats2bfloat162_rn(s_lut.lookup_i8_f32(st[0]) * sc_eff, s_lut.lookup_i8_f32(st[1]) * sc_eff);
        const __nv_bfloat162 b1 = __floats2bfloat162_rn(s_lut.lookup_i8_f32(st[2]) * sc_eff, s_lut.lookup_i8_f32(st[3]) * sc_eff);
        const __nv_bfloat162 b2 = __floats2bfloat162_rn(s_lut.lookup_i8_f32(st[4]) * sc_eff, s_lut.lookup_i8_f32(st[5]) * sc_eff);
        const __nv_bfloat162 b3 = __floats2bfloat162_rn(s_lut.lookup_i8_f32(st[6]) * sc_eff, s_lut.lookup_i8_f32(st[7]) * sc_eff);
        uint32_t p0;
        uint32_t p1;
        uint32_t p2;
        uint32_t p3;
        p0 = __bfloat16_as_ushort(b0.x) | (uint32_t(__bfloat16_as_ushort(b0.y)) << 16);
        p1 = __bfloat16_as_ushort(b1.x) | (uint32_t(__bfloat16_as_ushort(b1.y)) << 16);
        p2 = __bfloat16_as_ushort(b2.x) | (uint32_t(__bfloat16_as_ushort(b2.y)) << 16);
        p3 = __bfloat16_as_ushort(b3.x) | (uint32_t(__bfloat16_as_ushort(b3.y)) << 16);
        *reinterpret_cast<uint4*>(&s_W[lane][k8 * 8u]) = make_uint4(p0, p1, p2, p3);
    }
    __syncthreads();

    #pragma unroll
    for (uint32_t p = 0u; p < 4u; ++p) {
        const uint32_t idx16 = tid + p * 128u;
        const uint32_t lr = idx16 >> 4;
        const uint32_t lc = (idx16 & 15u) << 3;
        const uint32_t out_row = rt_l * 32u + lr;
        if (out_row < row_count) {
            *reinterpret_cast<uint4*>(W_bf16 + static_cast<size_t>(out_row) * K + blk * 128u + lc) =
                *reinterpret_cast<const uint4*>(&s_W[lr][lc]);
        }
    }
}

}
