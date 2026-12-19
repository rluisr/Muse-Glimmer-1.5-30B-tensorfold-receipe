#include "muse_glimmer/fp4.cu"
#include "glm_quant.cu"
#include <cmath>
#include <vector>

int main() {
    constexpr size_t max_elements = 6656 * 19968;
    Bf *src;
    uint8_t *dst;
    float *scale;
    TRY(cudaMalloc(&src, max_elements * sizeof(Bf)));
    TRY(cudaMalloc(&dst, max_elements / 16 * 9));
    TRY(cudaMalloc(&scale, sizeof(float)));
    std::vector<Bf> buf(max_elements);
    uint32_t shape[2];
    while (fread(shape, 1, sizeof(shape), stdin) == sizeof(shape)) {
        size_t n = shape[0], k = shape[1];
        if (!n || !k || n > 19968 || k > 19968 || n % 128 || k % 64 || n * k > max_elements)
            return 2;
        size_t len = n * k * sizeof(Bf), packed = n * k / 16 * 9;
        if (fread(buf.data(), 1, len, stdin) != len)
            return 3;
        TRY(cudaMemcpy(src, buf.data(), len, cudaMemcpyHostToDevice));
        tf_glm_nvfp4_amax<<<1, 1024>>>(src, n * k, scale);
        TRY(cudaGetLastError());
        TRY(muse_pack_mse(nullptr, src, dst, n, k, scale));
        float global;
        TRY(cudaMemcpy(&global, scale, sizeof(float), cudaMemcpyDeviceToHost));
        if (!std::isfinite(global) || global <= 0)
            return 4;
        TRY(cudaMemcpy(buf.data(), dst, packed, cudaMemcpyDeviceToHost));
        if (fwrite(buf.data(), 1, packed, stdout) != packed || fwrite(&global, sizeof(float), 1, stdout) != 1 || fflush(stdout))
            return 5;
    }
    return ferror(stdin) ? 6 : 0;
}
