// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "utq_common.cuh"

namespace utq {

// CUDA-Graph-safe UTQ embedding lookup (BF16 output with warp-uniform OOB qNaN guard).
template <uint32_t CB_ID, uint32_t BPW_X2>
__device__ __forceinline__ void utq_embed_lookup_bf16_impl(
    const uint32_t* __restrict__ words_all,
    const float* __restrict__ scales_all,
    const uint32_t* __restrict__ signs_bits,
    const int8_t* __restrict__ d_lut_i8,
    const void* __restrict__ d_ids,
    uint16_t* __restrict__ out_bf16,
    uint32_t orig_v,
    uint32_t pad_k,
    uint32_t orig_k,
    uint32_t n_tokens,
    uint32_t id_is_i64) {
    constexpr uint32_t nwords = 4u * BPW_X2;
    constexpr uint32_t k_even = BPW_X2 >> 1;
    constexpr uint32_t k_odd = (BPW_X2 + 1u) >> 1;

    __shared__ UtqLutSmem<CB_ID> s_lut;
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    s_lut.load(d_lut_i8, tid);
    __syncthreads();

    const uint32_t n_b128 = pad_k >> 7;
    const uint32_t total_warps = n_tokens * n_b128;
    const uint32_t global_warp = static_cast<uint32_t>(blockIdx.x) * 4u + (tid >> 5);
    if (global_warp >= total_warps) return;

    const uint32_t lane = tid & 31u;
    const uint32_t tok = global_warp / n_b128;
    const uint32_t blk = global_warp - tok * n_b128;
    const uint32_t col0 = (blk << 7) + (lane << 2);

    const int64_t raw_id = id_is_i64
        ? __ldg(reinterpret_cast<const int64_t*>(d_ids) + tok)
        : static_cast<int64_t>(__ldg(reinterpret_cast<const int32_t*>(d_ids) + tok));

    uint16_t* dst_row = out_bf16 + static_cast<size_t>(tok) * orig_k;
    if (raw_id < 0 || raw_id >= static_cast<int64_t>(orig_v)) {
        constexpr uint16_t BF16_QNAN = 0x7FC0u;
        if (col0 + 4u <= orig_k && (reinterpret_cast<uintptr_t>(dst_row) & 7u) == 0u) {
            constexpr uint32_t QNAN2 = (static_cast<uint32_t>(BF16_QNAN) << 16) | BF16_QNAN;
            *reinterpret_cast<uint2*>(dst_row + col0) = make_uint2(QNAN2, QNAN2);
        } else {
            if (col0 + 0u < orig_k) dst_row[col0 + 0u] = BF16_QNAN;
            if (col0 + 1u < orig_k) dst_row[col0 + 1u] = BF16_QNAN;
            if (col0 + 2u < orig_k) dst_row[col0 + 2u] = BF16_QNAN;
            if (col0 + 3u < orig_k) dst_row[col0 + 3u] = BF16_QNAN;
        }
        return;
    }

    const uint32_t uid = static_cast<uint32_t>(raw_id);
    const uint32_t rt = uid >> 5;
    const uint32_t local_r = uid & 31u;
    const uint32_t n_cb = pad_k >> 3;
    const uint32_t c_in_b = lane >> 1;
    const uint32_t half_c = lane & 1u;
    const uint32_t cb = (blk << 4) + c_in_b;
    const uint32_t* tw = words_all + (static_cast<size_t>(rt) * n_cb + cb) * nwords;

    const uint32_t b0 = 16u + 4u * local_r * BPW_X2 + k_even;
    const uint32_t widx = b0 >> 5;
    const uint32_t off = b0 & 31u;
    auto read_ring = [&](uint32_t idx) -> uint32_t {
        if (idx == 0u) return __ldg(tw + (nwords - 1u));
        return (idx <= nwords) ? __ldg(tw + (idx - 1u)) : 0u;
    };
    const uint32_t t0 = read_ring(widx);
    const uint32_t t1 = read_ring(widx + 1u);
    const uint32_t t2 = read_ring(widx + 2u);
    const uint32_t lo32 = __funnelshift_r(t0, t1, off);
    const uint32_t hi32 = __funnelshift_r(t1, t2, off);

    uint32_t s0;
    uint32_t s1;
    uint32_t s2;
    uint32_t s3;
    if (half_c == 0u) {
        s0 = utq_ext16<0u>(lo32, hi32);
        s1 = utq_ext16<k_odd>(lo32, hi32);
        s2 = utq_ext16<BPW_X2>(lo32, hi32);
        s3 = utq_ext16<BPW_X2 + k_odd>(lo32, hi32);
    } else {
        s0 = utq_ext16<2u * BPW_X2>(lo32, hi32);
        s1 = utq_ext16<2u * BPW_X2 + k_odd>(lo32, hi32);
        s2 = utq_ext16<3u * BPW_X2>(lo32, hi32);
        s3 = utq_ext16<3u * BPW_X2 + k_odd>(lo32, hi32);
    }

    const float sc = __ldg(scales_all + uid) * LUT_UNIT_SCALE;
    float4 v;
    v.x = s_lut.lookup_i8_f32(s0) * sc;
    v.y = s_lut.lookup_i8_f32(s1) * sc;
    v.z = s_lut.lookup_i8_f32(s2) * sc;
    v.w = s_lut.lookup_i8_f32(s3) * sc;

    utq_fwht128_warp(v, static_cast<int>(lane));
    utq_apply_su4(v, signs_bits, static_cast<int>(blk), static_cast<int>(lane));

    const __nv_bfloat162 b01 = __floats2bfloat162_rn(v.x, v.y);
    const __nv_bfloat162 b23 = __floats2bfloat162_rn(v.z, v.w);
    uint32_t u0;
    uint32_t u1;
    u0 = __bfloat16_as_ushort(b01.x) | (uint32_t(__bfloat16_as_ushort(b01.y)) << 16);
    u1 = __bfloat16_as_ushort(b23.x) | (uint32_t(__bfloat16_as_ushort(b23.y)) << 16);
    if (col0 + 4u <= orig_k && (reinterpret_cast<uintptr_t>(dst_row) & 7u) == 0u) {
        *reinterpret_cast<uint2*>(dst_row + col0) = make_uint2(u0, u1);
    } else {
        if (col0 + 0u < orig_k) dst_row[col0 + 0u] = static_cast<uint16_t>(u0 & 0xFFFFu);
        if (col0 + 1u < orig_k) dst_row[col0 + 1u] = static_cast<uint16_t>(u0 >> 16);
        if (col0 + 2u < orig_k) dst_row[col0 + 2u] = static_cast<uint16_t>(u1 & 0xFFFFu);
        if (col0 + 3u < orig_k) dst_row[col0 + 3u] = static_cast<uint16_t>(u1 >> 16);
    }
}

// Device-side deterministic expert grouping and 32-row tile builder.
__device__ __forceinline__ void utq_build_expert_tiles_impl(
    const uint32_t* __restrict__ d_eids,
    uint32_t slots,
    uint32_t topk,
    uint32_t E,
    uint32_t max_tiles,
    uint32_t* __restrict__ d_counts,
    uint32_t* __restrict__ d_offsets,
    uint32_t* __restrict__ d_tile_offsets,
    uint32_t* __restrict__ d_write_pos,
    UtqExpertTile* __restrict__ d_tiles,
    uint32_t* __restrict__ d_src_tok,
    uint32_t* __restrict__ d_grp_eid,
    uint32_t* __restrict__ d_slot_map) {
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;

    __shared__ uint32_t s_row_w[8];
    __shared__ uint32_t s_tile_w[8];

    for (uint32_t e = tid; e < E; e += 256u) d_counts[e] = 0u;
    __syncthreads();

    for (uint32_t s = tid; s < slots; s += 256u) {
        const uint32_t e = d_eids[s];
        if (e < E) atomicAdd(&d_counts[e], 1u);
    }
    __syncthreads();

    uint32_t row_carry = 0u;
    uint32_t tile_carry = 0u;
    for (uint32_t base = 0u; base < E; base += 256u) {
        const uint32_t e = base + tid;
        const uint32_t c = (e < E) ? d_counts[e] : 0u;
        const uint32_t nt = (c + 31u) >> 5;

        uint32_t ir = c;
        uint32_t it = nt;
        #pragma unroll
        for (uint32_t d = 1u; d <= 16u; d <<= 1) {
            const uint32_t pr = __shfl_up_sync(0xFFFFFFFFu, ir, d);
            const uint32_t pt = __shfl_up_sync(0xFFFFFFFFu, it, d);
            if (lane >= d) {
                ir += pr;
                it += pt;
            }
        }
        if (lane == 31u) {
            s_row_w[warp] = ir;
            s_tile_w[warp] = it;
        }
        __syncthreads();

        if (warp == 0u) {
            uint32_t wr = (lane < 8u) ? s_row_w[lane] : 0u;
            uint32_t wt = (lane < 8u) ? s_tile_w[lane] : 0u;
            #pragma unroll
            for (uint32_t d = 1u; d <= 4u; d <<= 1) {
                const uint32_t pwr = __shfl_up_sync(0xFFFFFFFFu, wr, d);
                const uint32_t pwt = __shfl_up_sync(0xFFFFFFFFu, wt, d);
                if (lane >= d) {
                    wr += pwr;
                    wt += pwt;
                }
            }
            if (lane < 8u) {
                s_row_w[lane] = wr;
                s_tile_w[lane] = wt;
            }
        }
        __syncthreads();

        const uint32_t wb_r = (warp > 0u) ? s_row_w[warp - 1u] : 0u;
        const uint32_t wb_t = (warp > 0u) ? s_tile_w[warp - 1u] : 0u;
        if (e < E) {
            const uint32_t off_r = row_carry + wb_r + ir - c;
            const uint32_t off_t = tile_carry + wb_t + it - nt;
            d_offsets[e] = off_r;
            d_tile_offsets[e] = off_t;
            d_write_pos[e] = off_r;
        }
        row_carry += s_row_w[7];
        tile_carry += s_tile_w[7];
        __syncthreads();
    }

    for (uint32_t e = tid; e < E; e += 256u) {
        const uint32_t cnt = d_counts[e];
        if (cnt == 0u) continue;
        const uint32_t base_row = d_offsets[e];
        const uint32_t base_tile = d_tile_offsets[e];
        const uint32_t nt = (cnt + 31u) >> 5;
        for (uint32_t t = 0u; t < nt; ++t) {
            if (base_tile + t >= max_tiles) break;
            const uint32_t m_off = t * 32u;
            const uint32_t m_cnt = (cnt - m_off < 32u) ? (cnt - m_off) : 32u;
            d_tiles[base_tile + t] = UtqExpertTile{ e, base_row + m_off, m_cnt, 0u };
        }
    }
    for (uint32_t t = tile_carry + tid; t < max_tiles; t += 256u) {
        d_tiles[t] = UtqExpertTile{ 0u, 0u, 0u, 0u };
    }
    for (uint32_t r = row_carry + tid; r < slots; r += 256u) {
        d_src_tok[r] = 0u;
        d_grp_eid[r] = 0u;
    }
    __syncthreads();

    for (uint32_t s = tid; s < slots; s += 256u) {
        const uint32_t e = d_eids[s];
        if (e < E) {
            const uint32_t dst = atomicAdd(&d_write_pos[e], 1u);
            d_src_tok[dst] = s / topk;
            d_grp_eid[dst] = e;
            d_slot_map[s] = dst;
        } else {
            d_slot_map[s] = 0xFFFFFFFFu;
        }
    }
}

}
