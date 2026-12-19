#include "muse_glimmer/attn.cu"
#include "muse_glimmer/ops.cu"
#include "window_attention.cu"
#include <cstdio>
#include <random>
#include <cstdlib>
#define CUDA(x)                                                                                                \
    do {                                                                                                       \
        auto rc = (x);                                                                                         \
        if (rc != cudaSuccess) {                                                                               \
            printf("line %d: %s\n", __LINE__, cudaGetErrorString(rc));                                         \
            exit(2);                                                                                           \
        }                                                                                                      \
    } while (0)
using bf = __nv_bfloat16;
template <class T> T *alloc(size_t n) {
    T *p;
    CUDA(cudaMallocManaged(&p, n * sizeof(T)));
    return p;
}
int main() {
    std::mt19937 gen(18);
    std::normal_distribution<float> rnd(0.f, 1.f);
    constexpr int qdim = 4096, kvdim = 256, cap = 512, maxpos = 16000;
    const float scale = 1.f / sqrtf(128.f);
    auto q = alloc<bf>(qdim * cap), gate = alloc<bf>(qdim * cap), k = alloc<bf>(maxpos * kvdim),
         v = alloc<bf>(maxpos * kvdim);
    auto tmp = alloc<bf>(qdim * cap), y = alloc<bf>(qdim * cap), ref = alloc<bf>(qdim * cap);
    auto pos = alloc<int64_t>(cap);
    auto pos32 = alloc<int32_t>(cap);
    for (int i = 0; i < cap * qdim; ++i) {
        q[i] = rnd(gen);
        gate[i] = rnd(gen);
    }
    for (int i = 0; i < maxpos * kvdim; ++i) {
        k[i] = rnd(gen);
        v[i] = rnd(gen);
    }
    CUDA(cudaFuncSetAttribute(tf_window_prompt::tf_window_decode_tc,
                              cudaFuncAttributeMaxDynamicSharedMemorySize, 65536));
    CUDA(cudaFuncSetAttribute(tf_window_prompt::wattn_kernel<128, 8, 8, 8>,
                              cudaFuncAttributeMaxDynamicSharedMemorySize, 65536));
    for (int win : {0, 2048})
        for (auto span : {std::pair<int, int>{0, 1},
                          {1, 16},
                          {400, 1},
                          {2046, 27},
                          {2460, 512},
                          {3685, 1},
                          {14595, 1},
                          {14595, 9}}) {
            const int rows = span.second, p0 = span.first, ring = win ? 2560 : 1048576;
            for (int i = 0; i < rows; ++i)
                pos[i] = pos32[i] = p0 + i;
            tf_mg_gqa_decode_gated<<<dim3(8, rows), 128>>>((uint16_t *)q, (uint16_t *)k, (uint16_t *)v,
                                                           (uint16_t *)gate, (uint16_t *)ref, pos, 32, 2, ring,
                                                           win, scale, 0);
            CUDA(cudaGetLastError());
            if (rows <= 32)
                tf_window_prompt::tf_window_decode_tc<<<dim3(rows, 2), 128, 65536>>>(
                    q, k, v, tmp, pos32, nullptr, 32, 2, win ? win : ring, ring, scale);
            else
                tf_window_prompt::wattn_kernel<128, 8, 8, 8><<<dim3((rows + 15) / 16, 4), 256, 65536>>>(
                    q, k, v, tmp, p0, rows, 32, 2, 16, scale, win ? win : ring, ring);
            CUDA(cudaGetLastError());
            tf_mg_attn_gate_sigmoid<<<rows * 16, 256>>>((uint16_t *)tmp, (uint16_t *)gate, (uint16_t *)y,
                                                        rows * qdim, 0);
            CUDA(cudaDeviceSynchronize());
            double delta = 0., norm = 0.;
            for (int i = 0; i < rows * qdim; ++i) {
                double a = float(y[i]), b = float(ref[i]);
                delta += (a - b) * (a - b);
                norm += b * b;
            }
            double err = sqrt(delta / norm);
            printf("window=%d p0=%d rows=%d relative_L2=%.6f\n", win, p0, rows, err);
            if (!(err < 0.01))
                return 1;
        }
}
