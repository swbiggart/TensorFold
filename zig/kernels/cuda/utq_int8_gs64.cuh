// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "common/reduce.cuh"
#include "utq_common.cuh"

namespace utq {

// One warp computes one output column for Rows tokens, reusing each 16-byte weight vector.
template <unsigned Rows>
__device__ __forceinline__ void project_gs64(
    const int8_t* weights, const __half* scales, const __nv_bfloat16* x, __nv_bfloat16* y,
    unsigned M, unsigned N, unsigned K) {
    const unsigned lane = threadIdx.x & 31;
    const size_t n = size_t(blockIdx.x) * 4 + (threadIdx.x >> 5);
    if (n >= N) return;
    for (size_t m = size_t(blockIdx.y) * Rows; m < M; m += size_t(gridDim.y) * Rows) {
        float sum[Rows] = {};
        for (size_t k = lane * 16; k < K; k += 32 * 16) {
            const int8_t* src = weights + n * K + k;
            const float scale = __half2float(scales[(n * K + k) >> 6]);
            float w[16];
            if ((reinterpret_cast<uintptr_t>(src) & 15) == 0) {
                const uint4 packed = __ldg(reinterpret_cast<const uint4*>(src));
                const unsigned char* bytes = reinterpret_cast<const unsigned char*>(&packed);
                #pragma unroll
                for (unsigned j = 0; j < 16; ++j) w[j] = float(int(bytes[j] ^ 128) - 128) * scale;
            } else {
                #pragma unroll
                for (unsigned j = 0; j < 16; ++j) w[j] = float(src[j]) * scale;
            }
            #pragma unroll
            for (unsigned r = 0; r < Rows; ++r) {
                if (m + r >= M) continue;
                const __nv_bfloat16* in = x + (m + r) * K + k;
                #pragma unroll
                for (unsigned j = 0; j < 16; ++j)
                    sum[r] = fmaf(__bfloat162float(in[j]), w[j], sum[r]);
            }
        }
        #pragma unroll
        for (unsigned r = 0; r < Rows; ++r) {
            const float value = tf_common::warp_sum(sum[r]);
            if (lane == 0 && m + r < M) y[(m + r) * N + n] = __float2bfloat16_rn(value);
        }
    }
}

} // namespace utq

extern "C" __global__ void __launch_bounds__(128) utq_int8_gs64_bf16(
    const int8_t* w, const __half* scales, const __nv_bfloat16* x, __nv_bfloat16* y,
    unsigned M, unsigned N, unsigned K) {
    if (M <= 16) utq::project_gs64<1>(w, scales, x, y, M, N, K);
    else utq::project_gs64<4>(w, scales, x, y, M, N, K);
}
