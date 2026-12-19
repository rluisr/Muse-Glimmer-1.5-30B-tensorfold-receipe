#include "muse_glimmer/fp4.cu"
#include <vector>
#include <random>
#include <cassert>
#include <algorithm>

int main() {
    uint8_t *scratch;
    TRY(cudaMalloc(&scratch, 64 << 20));
    Muse *p = muse_open(scratch);
    if (!p)
        return 1;
    cudaStream_t s;
    TRY(cudaStreamCreate(&s));
    uint8_t *buf, *w, *src;
    Bf *x, *y;
    TRY(cudaMalloc(&buf, 32 << 20));
    TRY(cudaMalloc(&w, 90 << 20));
    TRY(cudaMalloc(&src, 270 << 20));
    TRY(cudaMalloc(&x, 24 << 20));
    TRY(cudaMalloc(&y, 24 << 20));
    std::mt19937 rng(123);
    std::normal_distribution<float> normal;
    std::vector<Bf> input(512 * 19968);
    for (auto &v : input)
        v = normal(rng);
    TRY(cudaMemcpy(x, input.data(), input.size() * 2, cudaMemcpyHostToDevice));
    for (auto [n, k] : {std::pair(4096, 6656), {256, 6656}, {6656, 4096}, {19968, 6656}, {6656, 19968}}) {
        int bytes = n * k / 2;
        std::vector<uint8_t> codes(bytes + bytes / 8);
        float *am;
        TRY(cudaMalloc(&am, 4));
        const float alpha = .125f;
        TRY(cudaMemcpy(am, &alpha, 4, cudaMemcpyHostToDevice));
        for (size_t off = 0; off < n * k; off += input.size()) {
            size_t len = std::min(input.size(), n * k - off);
            TRY(cudaMemcpy((Bf *)src + off, input.data(), len * 2, cudaMemcpyHostToDevice));
        }
        TRY(muse_pack_mse(s, (Bf *)src, w, n, k, am));
        TRY(cudaStreamSynchronize(s));
        TRY(cudaMemcpy(codes.data(), w, codes.size(), cudaMemcpyDeviceToHost));
        TRY(cudaFree(am));
        double error = 0, base = 0;
        for (int i = 0; i < n * k / 16; i += 787) {
            int row = i / (k / 16), g = i % (k / 16);
            int idx = (row / 128 * (k / 64) + g / 4) * 512 + (row % 32) * 16 + (row % 128 / 32) * 4 + g % 4;
            __nv_fp8_e4m3 sc;
            sc.__x = codes[bytes + idx];
            float mx = 0;
            for (int d = 0; d < 16; d++)
                mx = fmaxf(mx, fabsf(float(input[(i * 16 + d) % input.size()])));
            float step = float(__nv_fp8_e4m3(mx / (6 * alpha))) * alpha;
            for (int d = 0; d < 16; d++) {
                float orig = float(input[(i * 16 + d) % input.size()]);
                __nv_fp4_e2m1 v;
                v.__x = (codes[i * 8 + d / 2] >> (4 * (d & 1))) & 15;
                error += pow(orig - float(v) * float(sc) * alpha, 2);
                base += pow(orig - float(__nv_fp4_e2m1(orig / step)) * step, 2);
            }
        }
        assert(error < base);
        fprintf(stderr, "weight SSE ratio %d x %d: %.4f\n", n, k, error / base);
        for (int m : {1, 2, 8, 15, 16, 17, 31, 32, 33, 64, 400, 512}) {
            auto run = [&] { return muse_project(p, s, x, w, y, .125f, m, n, k, buf, 32 << 20); };
            TRY(run());
            TRY(cudaStreamSynchronize(s));
            std::vector<Bf> out(n * m);
            TRY(cudaMemcpy(out.data(), y, n * m * 2, cudaMemcpyDeviceToHost));
            double err = 0, ss = 0;
            for (int r : {0, m - 1, m / 2})
                for (int j : {0, 1, 7, 8, 31, 32, 63, 127, 128, n - 1}) {
                    double sum = 0;
                    for (int b = 0; b < k; b += 16) {
                        float mx = 0;
                        for (int d = 0; d < 16; d++)
                            mx = fmaxf(mx, fabsf(float(input[r * k + b + d])));
                        float step = float(__nv_fp8_e4m3(mx / 6));
                        float alt = float(__nv_fp8_e4m3(mx / 4)), diff = 0;
                        for (int d = 0; d < 16; ++d) {
                            float orig = float(input[r * k + b + d]);
                            float d1 = orig - float(__nv_fp4_e2m1(orig * (1.f / step))) * step;
                            float d2 = orig - float(__nv_fp4_e2m1(orig * (1.f / alt))) * alt;
                            diff += d1 * d1 - d2 * d2;
                        }
                        if (diff > 0)
                            step = alt;
                        __nv_fp8_e4m3 sc;
                        const int g = b / 16;
                        sc.__x = codes[bytes + (j / 128 * (k / 64) + g / 4) * 512 + (j % 32) * 16 + (j % 128 / 32) * 4 +
                                       g % 4];
                        for (int d = 0; d < 16; d++) {
                            __nv_fp4_e2m1 v;
                            v.__x = (codes[(j * k + b + d) / 2] >> (4 * (d & 1))) & 15;
                            float u = float(__nv_fp4_e2m1(float(input[r * k + b + d]) * (1.f / step)));
                            sum += float(v) * float(sc) * u * step * .125f;
                        }
                    }
                    err += pow(sum - float(out[r * n + j]), 2);
                    ss += sum * sum;
                }
            double l2 = sqrt(err / ss);
            assert(l2 < .005);
            cudaEvent_t a, b;
            TRY(cudaEventCreate(&a));
            TRY(cudaEventCreate(&b));
            int reps = m > 32 ? 30 : 100;
            TRY(cudaEventRecord(a, s));
            for (int i = 0; i < reps; i++) {
                TRY(run());
            }
            TRY(cudaEventRecord(b, s));
            TRY(cudaEventSynchronize(b));
            float ms;
            TRY(cudaEventElapsedTime(&ms, a, b));
            ms /= reps;
            printf("%d %d %d %.6f %.2f %.1f %.2f\n", n, k, m, l2, ms * 1e3, 1.125 * bytes / ms / 1e6,
                   2. * m * n * k / ms / 1e9);
            fflush(stdout);
            TRY(cudaEventDestroy(a));
            TRY(cudaEventDestroy(b));
        }
    }
    muse_close(p);
    cudaFree(scratch);
}
