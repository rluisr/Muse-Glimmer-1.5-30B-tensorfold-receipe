#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cstdio>
#include <cstdlib>
#include <algorithm>
#define CHECK(x)                                                                                                       \
    do {                                                                                                               \
        int r = (x);                                                                                                   \
        if (r) {                                                                                                       \
            printf("failure %d: %d\n", __LINE__, r);                                                                   \
            exit(1);                                                                                                   \
        }                                                                                                              \
    } while (0)
template <class F> float measure(F fn, int reps) {
    cudaEvent_t start, end;
    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&end));
    for (int i = 0; i < 4; ++i)
        fn();
    CHECK(cudaEventRecord(start));
    for (int i = 0; i < reps; ++i)
        fn();
    CHECK(cudaEventRecord(end));
    CHECK(cudaEventSynchronize(end));
    float ms;
    CHECK(cudaEventElapsedTime(&ms, start, end));
    CHECK(cudaEventDestroy(start));
    CHECK(cudaEventDestroy(end));
    return ms / reps;
}
int main() {
    const size_t size = 1ull << 30;
    void *a, *b, *c;
    CHECK(cudaMalloc(&a, size));
    CHECK(cudaMalloc(&b, size));
    CHECK(cudaMalloc(&c, size / 4));
    CHECK(cudaMemset(a, 0x38, size));
    CHECK(cudaMemset(b, 0x37, size));
    cublasHandle_t h;
    CHECK(cublasCreate(&h));
    float alpha = 1, beta = 0;
    for (int i = 0; i < 7; ++i) {
        auto ms = measure([&] { CHECK(cudaMemcpyAsync(b, a, size, cudaMemcpyDeviceToDevice)); }, 150);
        printf("%.3f", 2. * size / ms / 1e6);
        for (int n : {4096, 8192}) {
            auto t = measure(
                [&] {
                    CHECK(cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, n, n, n, &alpha, a, CUDA_R_16BF, n, b, CUDA_R_16BF,
                                       n, &beta, c, CUDA_R_16BF, n, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
                },
                40);
            printf(" %.3f", 2. * n * n * n / t / 1e9);
        }
        puts("");
    }
}
