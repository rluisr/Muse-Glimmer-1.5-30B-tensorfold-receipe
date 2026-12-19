#include "muse_glimmer/fp4.cu"
#include <random>
#include <vector>
#include <cassert>
int main() {
    constexpr U n = 30;
    std::vector<Bf> cpu(n * V);
    std::mt19937 rng(301);
    std::normal_distribution<float> dist;
    for (auto &v : cpu)
        v = dist(rng);
    for (int i = 0; i < 100; ++i)
        cpu[i] = 100.f;
    Scratch *d;
    TRY(cudaMalloc(&d, sizeof(Scratch)));
    TRY(cudaMemcpy(d->logits, cpu.data(), n * V * 2, cudaMemcpyHostToDevice));
    for (int j = 0; j < 2; ++j) {
        if (j) {
            Bf bad = NAN;
            TRY(cudaMemcpy(d->logits + 3 * V + 23, &bad, 2, cudaMemcpyHostToDevice));
        }
        std::vector<U> previous(n * 16), now(n * 16);
        std::vector<float> pv(n * 16), nv(n * 16);
        tf_fn_df2_topk16<<<n, 256>>>(d->logits, {n, V, 16, V}, d->vals, d->ids);
        TRY(cudaMemcpy(previous.data(), d->ids, n * 16 * sizeof(U), cudaMemcpyDeviceToHost));
        TRY(cudaMemcpy(pv.data(), d->vals, n * 16 * sizeof(float), cudaMemcpyDeviceToHost));
        tf_fn_df2_topk16<<<n * 64, 256>>>(d->logits, {n * 64, V / 64, 16, V / 64}, d->scores, d->indexes);
        merge_candidates<<<n, 64>>>(d->scores, d->indexes, d->vals, d->ids);
        TRY(cudaMemcpy(now.data(), d->ids, n * 16 * sizeof(U), cudaMemcpyDeviceToHost));
        TRY(cudaMemcpy(nv.data(), d->vals, n * 16 * sizeof(float), cudaMemcpyDeviceToHost));
        assert(previous == now && pv == nv);
        printf("top-16 match: %u rows, nonfinite=%d\n", n, j);
    }
    TRY(cudaFree(d));
}
