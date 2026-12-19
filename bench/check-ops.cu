#include <cassert>
#include <cstdio>
#include <random>
#include "muse_glimmer/ops.cu"

#define CHECK(x)                                                                                                       \
    do {                                                                                                               \
        int err = (x);                                                                                                 \
        if (err) {                                                                                                     \
            printf("%d: %s\n", __LINE__, cudaGetErrorString(cudaError_t(err)));                                        \
            exit(1);                                                                                                   \
        }                                                                                                              \
    } while (0)
template <class T> T *alloc(int n) {
    T *p;
    CHECK(cudaMallocManaged(&p, n * sizeof(T)));
    return p;
}
int main() {
    constexpr int H = 6656, Max = 512;
    std::mt19937 seed(228);
    std::normal_distribution<float> normal;
    auto x = alloc<uint16_t>(Max * H), pw = alloc<uint16_t>(H), nw = alloc<uint16_t>(H);
    auto residual = alloc<float>(Max * H);
    auto out = alloc<uint16_t>(Max * H);
    auto q = alloc<uint16_t>(Max * 4096), k = alloc<uint16_t>(Max * 256), v = alloc<uint16_t>(Max * 256);
    auto kc = alloc<uint16_t>(4096 * 256), vc = alloc<uint16_t>(4096 * 256);
    auto pos = alloc<int64_t>(Max);
    for (int i = 0; i < Max * H; ++i) {
        x[i] = __bfloat16_as_ushort(__float2bfloat16(normal(seed)));
        residual[i] = normal(seed);
    }
    for (int i = 0; i < H; ++i) {
        pw[i] = x[3 * i];
        nw[i] = x[2 * i + 1];
    }
    for (int rows : {1, 2, 16, 512})
        for (int j : {0, 1}) {
            for (int i = 0; i < rows; ++i)
                pos[i] = (j ? 1048064 : 19) + i;
            memcpy(q, x, rows * 4096 * 2);
            memcpy(k, x, rows * 256 * 2);
            memcpy(v, x + 256, rows * 256 * 2);
            memset(kc, 0, 4096 * 256 * 2);
            memset(vc, 0, 4096 * 256 * 2);
            tf_mg_rope_neox_kv_write<<<rows, 256>>>(q, k, v, kc, vc, pos, 32, 2, 128, 4096, j ? 2048 : 0,
                                                    j ? 500000. : 0., 3.87f, 1.e-5f, 0);
            tf_mg_post_norm_residual<<<rows, 256>>>(residual, x, pw, nw, out, H, 1.e-8f, 1.e-5f, j, 0);
            CHECK(cudaDeviceSynchronize());
            fwrite(q, 2, rows * 4096, stdout);
            fwrite(kc, 2, 4096 * 256, stdout);
            fwrite(vc, 2, 4096 * 256, stdout);
            fwrite(residual, 4, rows * H, stdout);
            fwrite(out, 2, rows * H, stdout);
        }
}
