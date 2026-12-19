#include <cuda_bf16.h>
#include <cublasLt.h>
#include <algorithm>
#include <cstdio>
#include <random>
#include <vector>
#define TRY(x)                                                                                                         \
    do {                                                                                                               \
        int r = (x);                                                                                                   \
        if (r) {                                                                                                       \
            printf("line %d, code %d\n", __LINE__, r);                                                                 \
            return 1;                                                                                                  \
        }                                                                                                              \
    } while (0)
int main() {
    using bf = __nv_bfloat16;
    constexpr int V = 202048, K = 6656;
    cublasLtHandle_t h;
    TRY(cublasLtCreate(&h));
    cublasLtMatmulDesc_t d;
    TRY(cublasLtMatmulDescCreate(&d, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    auto op = CUBLAS_OP_T;
    TRY(cublasLtMatmulDescSetAttribute(d, CUBLASLT_MATMUL_DESC_TRANSA, &op, sizeof(op)));
    cublasLtMatrixLayout_t w;
    TRY(cublasLtMatrixLayoutCreate(&w, CUDA_R_16BF, K, V, K));
    cublasLtMatmulPreference_t pref;
    TRY(cublasLtMatmulPreferenceCreate(&pref));
    size_t ws = 32 << 20;
    TRY(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws)));
    void *scratch;
    bf *a, *x;
    float *y;
    TRY(cudaMalloc(&scratch, ws));
    TRY(cudaMalloc(&a, size_t(K) * V * 2));
    TRY(cudaMalloc(&x, K * 32 * 2));
    TRY(cudaMalloc(&y, V * 32 * 4));
    std::mt19937 rng(171);
    std::normal_distribution<float> n;
    std::vector<bf> data(K * 256);
    for (auto &v : data)
        v = n(rng);
    for (int i = 0; i < V; i += 256) {
        TRY(cudaMemcpy(a + i * K, data.data(), std::min(256, V - i) * K * 2, cudaMemcpyHostToDevice));
    }
    for (int i = 0; i < 32; ++i) {
        TRY(cudaMemcpy(x + i * K, data.data() + 17, K * 2, cudaMemcpyHostToDevice));
    }
    std::vector<float> ref(V), test(V * 32);
    for (int m = 1; m <= 32; ++m) {
        cublasLtMatrixLayout_t b, c;
        TRY(cublasLtMatrixLayoutCreate(&b, CUDA_R_16BF, K, m, K));
        TRY(cublasLtMatrixLayoutCreate(&c, CUDA_R_32F, V, m, V));
        int count;
        cublasLtMatmulHeuristicResult_t result;
        TRY(cublasLtMatmulAlgoGetHeuristic(h, d, w, b, c, c, pref, 1, &result, &count));
        if (!count)
            return 2;
        const float alpha = 1, beta = 0;
        cudaEvent_t start, end;
        TRY(cudaEventCreate(&start));
        TRY(cudaEventCreate(&end));
        for (int i = -2; i < 15; ++i) {
            if (i == 0) {
                TRY(cudaEventRecord(start));
            }
            TRY(cublasLtMatmul(h, d, &alpha, a, w, x, b, &beta, y, c, y, c, &result.algo, scratch, ws, 0));
        }
        TRY(cudaEventRecord(end));
        TRY(cudaEventSynchronize(end));
        float ms;
        TRY(cudaEventElapsedTime(&ms, start, end));
        TRY(cudaMemcpy(test.data(), y, V * m * 4, cudaMemcpyDeviceToHost));
        if (m == 1)
            std::copy_n(test.begin(), V, ref.begin());
        int diff = 0, rowdiff = 0;
        float err = 0;
        for (int i = 0; i < m * V; ++i) {
            diff += ref[i % V] != test[i];
            rowdiff += test[i % V] != test[i];
            err = std::max(err, fabsf(ref[i % V] - test[i]));
        }
        printf("%d %.3f %d %d %g\n", m, ms / 15, diff, rowdiff, err);
        if (diff || rowdiff)
            return 3;
        TRY(cublasLtMatrixLayoutDestroy(b));
        TRY(cublasLtMatrixLayoutDestroy(c));
    }
}
