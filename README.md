# Muse Glimmer 1.5 30B — TensorFold CUDA / NVFP4 W4A4

**English** | [日本語](README_ja.md)

![Muse Glimmer 1.5 30B with TensorFold NVFP4 W4A4 and DFlash-2: 145.86 tok/s median across six prompts, 1.93× the llama.cpp Q4_K baseline](assets/og-en.png)

[Download the model](https://huggingface.co/rariruluis/Muse-Glimmer-1.5-30B-abliterated-TensorFold-NVFP4) · [CUDA patch](muse-quant.patch) · [Benchmark results](results/) · [Benchmark scripts](bench/)

Run Muse Glimmer 1.5 30B on a single NVIDIA Blackwell GPU with NVFP4 weights and activations (W4A4) and DFlash-2 speculative decoding. This recipe supports **text only** and targets **SM 120**. The prepacked checkpoint requires the patched TensorFold loader.

On one RTX PRO 6000 Blackwell Max-Q 96 GB, median decode speed across six general-purpose prompts rose from **75.73 to 145.86 tok/s (1.93×)**. The 24-request English-to-Japanese translation benchmark took **22.942 seconds**, down from 33.976 seconds with llama.cpp Q4_K. Gains vary by workload. The two deployments also use different source weights, so these numbers measure the full change in serving configuration.

The patch targets [TensorFold `c1b50a18`](https://github.com/ashhart/TensorFold/tree/c1b50a18c86cddec26664f6607b8b61b9de65dfd). The NVFP4 weights come from [mrfakename’s BF16 checkpoint](https://huggingface.co/mrfakename/Muse-Glimmer-1.5-30B-abliterated/tree/ab706eaaf09371da243405ac1c270a35347b28ca). Download the official [DFlash-2 assistant](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-assistant/tree/f8417c127ef82fd30337acd210ea2a89c9f9f65c) separately using the commands below.

<a name="起動"></a>

## Quick start

- **Tested system:** Ubuntu 24.04.5 x86-64, NVIDIA driver 620.70.06, 300 W GPU power limit, 78 GiB of system RAM.
- **Prerequisites:** `git`, `bash`, `g++`, `patch`, `curl`, `tar`, `xz-utils`, `openssl`, Python 3.11 or later, and the [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli).
- **Storage:** Allow about 25.1 GB for the prepacked model and assistant, plus space for the toolchain and build files.

### Build and start the server

`build.sh` downloads Zig 0.17.0, the CUDA 13.1.1 build packages, and TensorFold. It verifies the SHA-256 checksums, applies the patch, runs the host tests, and builds the server and converter. NVIDIA’s license terms apply to the CUDA libraries.

```bash
git clone https://github.com/rluisr/Muse-Glimmer-1.5-30B-tensorfold-receipe.git
cd Muse-Glimmer-1.5-30B-tensorfold-receipe
./build.sh
hf download rariruluis/Muse-Glimmer-1.5-30B-abliterated-TensorFold-NVFP4 \
  --revision 7a97fda9cf91cfef3b23f401ad74d880f9e9fc29 --local-dir model
hf download meta-models/Muse-Glimmer-1.5-30B-assistant \
  --revision f8417c127ef82fd30337acd210ea2a89c9f9f65c --local-dir assistant \
  --include config.json --include model.safetensors --include LICENSE --include USAGE_POLICY.md
(cd model && sha256sum -c ../model.sha256)
(cd assistant && sha256sum -c ../assistant.sha256)
(umask 077; test -s .key || openssl rand -hex 32 > .key)
./serve.sh
```

`serve.sh` listens on `127.0.0.1:8080` and requires an API key. It defaults to two concurrent requests, a 1,048,576-token context per request, a BF16 KV cache, a 16,384-token output limit, and `reasoning_effort=low`. Reserve 16 tokens beyond the prompt and requested output. With the default output limit, the maximum prompt length is 1,032,176 tokens.

For shorter prompts, run `CONTEXT=65536 ./serve.sh` to reduce the KV cache allocation. To use an existing key, set `API_KEY_FILE` to its path and use the same key in the client.

### Send a request and run the benchmarks

Open a second shell in the repository root. The first command reads the key created above. The example request should return `391`.

```bash
export OPENAI_API_KEY="$(< .key)"
base=http://127.0.0.1:8080
model=muse-glimmer-1.5-30b-abliterated-nvfp4
curl -fsS "$base/v1/chat/completions" -H "Authorization: Bearer $OPENAI_API_KEY" \
  -H 'Content-Type: application/json' \
  -d '{"model":"muse-glimmer-1.5-30b-abliterated-nvfp4","messages":[{"role":"user","content":"What is 17 times 23? Reply with just the number."}],"temperature":0,"max_tokens":256}'
python3 bench/quality.py "$base" /tmp/quality.json --mixed
python3 bench/varied.py "$base" /tmp/varied.json
python3 bench/compare.py --base "$base" --model "$model" --label w4a4 --draft-off --out /tmp/plain.json
python3 bench/compare.py --base "$base" --model "$model" --label dflash2 --out /tmp/draft.json
```

For a timing comparison, keep the server idle apart from the benchmark and repeat the `--draft-off` run after the DFlash-2 run. The following check compares the prompt hashes and generated token IDs across all 24 requests. It also checks that the server used the requested speculation mode.

```bash
python3 - <<'PY'
import json
from pathlib import Path

def outputs(label, draft):
    report = json.loads(Path(f"/tmp/{label}.json").read_text())
    runs = [s for batch in report["performance"] for s in batch["runs"]]
    assert len(runs) == 24
    assert all(s["tokens"] == 96 and s["cached_tokens"] == 0 for s in runs)
    assert all(s["runtime"]["drafts"] == draft == bool(s["speculative"]["drafted"]) for s in runs)
    return [(s["prompt_sha256"], s["runtime"]["token_sha256"]) for s in runs]

assert outputs("plain", False) == outputs("draft", True)
print("24/24 matched")
PY
```

Set `"draft": false` in a request to disable speculation for that request. To skip loading the assistant entirely, remove the `MUSE_DRAFT` assignment from `serve.sh` and add `--no-drafts` to the server arguments. In that configuration, replace `--mixed` with `--plain` for `quality.py` and add `--plain` to `varied.py`.

## Translation benchmark

All configurations ran on the same GPU. The client called the HTTP API directly on the server host. The production configuration was **1.48× as fast** as the llama.cpp baseline over the full workload, with speedups of 1.41× to 1.56× across six rounds.

| Configuration | Short TTFT (ms) | Short tok/s | Pair TTFT (ms) | Pair tok/s per request | Pair tok/s total | Long TTFT (ms) | Long tok/s | Total for 24 (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| llama.cpp Q4_K (baseline) | 292.9 | 78.99 | 373.2 | 72.21 | 113.88 | 1,251.5 | 76.39 | 33.976 |
| TensorFold EXL3 | 275.7 | 43.69 | 491.8 | 37.50 | 63.45 | 1,916.4 | 41.33 | 58.136 |
| TensorFold W4A16 | 230.5 | 48.63 | 413.6 | 41.08 | 70.41 | 1,551.5 | 45.71 | 51.238 |
| W4A4 without speculation (control) | 87.1 | 71.60 | 139.2 | 67.63 | 124.33 | 436.6 | 66.24 | 28.980 |
| W4A4 + DFlash-2 (production) | 75.7 | 86.79 | 131.8 | 78.28 | 140.49 | 427.5 | 105.61 | 22.942 |

The baseline used llama.cpp b13494, [Q4_K weights](https://huggingface.co/joaoalvarenga/Muse-Glimmer-1.5-30B-GGUF-uncensored/tree/6f336a8c48a080c430df90e3987da1d4f4e41495), Flash Attention, and an FP16 KV cache. The EXL3 results use [SharkQuant 5.0 bpw](https://huggingface.co/SharkQuant/Muse-Glimmer-1.5-30B-Abliterated-EXL3-5.0bpw/tree/7dccb7fcce94cf4d7b64cbbbc7febeac9a2c7ff8) with TensorFold. W4A16 was an earlier version of this implementation.

Each round included one short request (398–403 input tokens), two simultaneous short requests, and one long request (3,683–3,688 input tokens). Each generated 96 tokens at temperature 0 with `reasoning_effort=low` and no prompt cache reuse. The table reports medians after warm-up, except for the total time.

- **Time to first token (TTFT):** Time from sending a request to the first nonempty server-sent event (SSE), including reasoning. For a pair, the table shows the slower request’s TTFT.
- **Decode speed:** 95 divided by the time in seconds between the first and last nonempty events. This is an estimate because speculative decoding can deliver several tokens in one event.
- **Pair throughput:** 192 tokens divided by the elapsed time from the first send to the last data event across both requests, including prompt processing and queueing.
- **Total time:** Sum of the elapsed times of all 18 batches (24 requests), excluding startup and warm-up.

## General generation benchmark (tok/s)

| Task | Q4_K baseline | EXL3 | W4A16 | W4A4 | W4A4 + DFlash-2 |
|---|---:|---:|---:|---:|---:|
| Python | 75.71 | 42.39 | 47.29 | 69.39 | 117.53 |
| Travel itinerary | 75.75 | 42.62 | 47.34 | 69.26 | 102.59 |
| SQL | 75.90 | 42.64 | 47.34 | 69.35 | 174.20 |
| Creative writing | 75.88 | 42.62 | 47.33 | 69.20 | 115.21 |
| Math | 75.24 | 42.65 | 47.34 | 69.20 | 178.59 |
| Uptime | 75.15 | 42.64 | 47.33 | 69.14 | 175.93 |
| Median decode speed | 75.73 | 42.63 | 47.33 | 69.23 | 145.86 |
| End-to-end throughput | 72.55 | 42.03 | 46.73 | 68.94 | 134.63 |

Each task used one prompt and a limit of 256 generated tokens. The per-task rates come from the server. The end-to-end rate divides the total number of generated tokens by the total elapsed time for all six prompts, including prompt processing.

The speedup depends on how many proposed tokens the target accepts. For example, the model advanced by 2.28 tokens per verification round on the itinerary prompt and 4.18 on the math prompt. These figures exclude the first token and use `spec.rounds` as the denominator.

Some runs hit the token limit during reasoning. To check answer accuracy separately, we ran 12 questions twice with greedy decoding, followed by four requests in pairs at temperature 0.6, for 28 checks in total.

### Reproducibility and validation

With the prepacked weights, the translation benchmark took **28.980 s → 23.337 s → 29.202 s** with speculation off, on, then off again in the same process. The clean rebuild (`draft-recipe`) took 23.269 s. The production server running alone took 22.942 s, a 32.5% reduction from llama.cpp, and finished faster in all six rounds.

Across the 2,280 generated tokens after the first token of each request, the production server ran 1,127 verification rounds and accepted 1,153 of 6,902 proposals. These counts include candidates copied from the token history.

- **Token agreement:** Quantizing BF16 at startup, loading the prepacked weights, rebuilding from this recipe, and running the production deployment all produced identical token sequences on the 24 translation requests and six general prompts. Enabling speculation preserved the W4A4 outputs. Both control runs produced zero draft candidates. We did not test token equality against unquantized BF16.
- **Regression checks:** The production server passed 28/28 answer checks. The 18 requests that mixed speculation settings across two slots and the three fixed-seed prompts at temperature 0.6 matched their single-request, non-speculative outputs. On those three prompts, median decode rates were 75.46 tok/s for Q4_K, 66.00 for W4A4, and 162.49 for W4A4 with DFlash-2. These small tests cover specific regressions and cannot establish overall model quality.
- **VRAM:** After startup, the GPU process used 42,878 MiB with Q4_K, 46,530 MiB with W4A16, and 52,104 MiB with W4A4 and DFlash-2. The assistant and two BF16 KV caches bring the final total above the baseline despite the 4-bit weights and activations.
- **Sustained generation:** With `deadline_s=30.1` on a technical writing prompt, the server reported 4,729 tokens in 30.12 s (156.99 tok/s), ending with `finish_reason=deadline`. During the separate 24-request translation benchmark, the median SM clock was 1,980 MHz, median power was 300.0 W, and minimum free VRAM was 45,200 MiB.

## CUDA profiling and optimizations

Nsight Systems 2025.5.2 showed that a short-prompt W4A16 decode step took 21.11 ms of GPU time. Matrix multiplication accounted for 12.42 ms, RoPE and KV writes for 3.38 ms, and residual normalization for 2.83 ms. Device-to-device copies reached 1,470.83 GB/s. Reading about 16.85 GB of weights per step gives a rough bandwidth estimate of 87 steps per second without speculation.

The patch uses block-scaled FP4 MMA on SM 120a for 1–32 rows and cuBLASLt for 33–512 rows. Attention heads share trigonometric values for each position, and residual normalization reuses values held in registers. After these optimizations, an early W4A4 build took 14.13 ms per step, including 10.19 ms for FP4 matrix multiplication.

DFlash-2 lets the target verify several proposals in a single pass over its weights. The assistant batches matrix multiplications across two slots while keeping attention and acceptance decisions separate for each slot. Both regular decoding and verification use `win.decode` to keep the order of floating-point operations consistent.

The profiler used two 8,192-token slots. The non-speculative controls and side-by-side DFlash-2 tests used two 65,536-token slots. Production and the original llama.cpp deployment each reserved 1,048,576 tokens per slot. All 76 host tests passed with patch `67ec6530a08b` (the first 12 hexadecimal digits of its SHA-1).

### GPU time with the released checkpoint

A step is one pass of the target model for decoding or verification. The decode interval includes the assistant’s initial pass when speculation is enabled. Each single-request trace covers 63 tokens after the first token; the paired trace covers 126. BF16 matrix multiplication includes the target’s output layer and the assistant.

| Configuration | Target passes | FP4 matmul (ms/step) | BF16 matmul (ms/step) | Activation quantization (ms/step) | Target attention (ms/step) | All kernels (ms/step) | GPU ms/token |
|---|---:|---:|---:|---:|---:|---:|---:|
| W4A4, short | 63 | 10.19 | 1.67 | 0.71 | 0.51 | 14.23 | 14.23 |
| W4A4, long | 63 | 10.13 | 1.67 | 0.69 | 1.87 | 15.48 | 15.48 |
| W4A4 + DFlash-2, short | 30 | 10.91 | 7.25 | 0.72 | 0.52 | 21.42 | 10.20 |
| W4A4 + DFlash-2, long | 28 | 10.69 | 7.26 | 0.70 | 1.90 | 22.59 | 10.04 |
| W4A4 + DFlash-2, two short requests | 30 | 12.14 | 7.83 | 0.71 | 1.00 | 24.61 | 5.86 |

On the short prompt, DFlash-2 reduced the target’s pass count from 63 to 30. Each pass took longer, but GPU time per generated token fell from 14.23 to 10.20 ms. FP4 and BF16 matrix multiplications accounted for 50.9% and 33.8% of GPU time, respectively. Selecting the top 16 candidates took 0.105 ms per step.

## Long-context retrieval

We inserted a reference code 18% or 57% of the way through a synthetic weather log. The two concurrent requests used different logs and codes. Elapsed time includes prompt processing, waiting, and answer generation. These are production results. The separate `recall-recipe` entry in `checks.json` covers a single request on the clean rebuild with two 65,536-token slots.

| Input tokens | Concurrent requests | Expected | Returned | Elapsed (s) |
|---:|---:|---|---|---:|
| 34,895 | 2 | AMBER-5436 | AMBER-5436 | 9.725 |
| 34,895 | 2 | PEACH-9728 | PEACH-9728 | 5.747 |
| 130,095 | 2 | AMBER-5436 | AMBER-5436 | 56.020 |
| 130,095 | 2 | PEACH-9728 | PEACH-9728 | 30.233 |
| 526,195 | 1 | AMBER-5436 | AMBER-5436 | 288.032 |
| 1,030,925 | 2 | AMBER-5436 | AMBER-5436 | 1030.736 |
| 1,030,925 | 2 | PEACH-9728 | PEACH-9728 | 2005.411 |

With two simultaneous 1,030,925-token prompts, the first answer arrived after 17 minutes 11 seconds and both were complete after 33 minutes 25 seconds. Both answers were correct, and the server never restarted. Each input occupied about 98.3% of the configured 1,048,576-token context, and each request generated 41 tokens.

To reproduce the first pair, run `python3 bench/recall.py "$base" 2100 2 /tmp/recall.json`. The second argument sets the number of weather records: 2,100, 7,700, 31,000, or 60,690 for the four input sizes above. Set the third argument to `1` for 31,000 records and `2` for the other sizes. Run these long tests on a dedicated server.

## Reading the results

- [Experiment notes](results/PLAN.md) and [bandwidth and compute estimates](results/THEORY.md) are in Japanese. The [run summaries](results/ledger.jsonl) and [selected configuration](results/best-config.json) are machine-readable. In `best-config.json`, `max_tokens` and `temperature` describe the translation benchmark and `serve_max_tokens` is the server setting.
- [runs.json](results/runs.json) records per-request timing and token hashes. Under `batches[].streams[]`, `sent`, `first`, and `last` are seconds relative to the first request in the batch. `token_sha` is TensorFold’s SHA-256 of the generated token sequence; `server_ttft_s` is the server’s internal TTFT. `drafted` and `accepted` include history copies, so they cannot isolate the assistant’s acceptance rate.
- [varied.json](results/varied.json) contains the six general generation tasks. [profiles.json](results/profiles.json) summarizes the CUDA traces.
- [checks.json](results/checks.json) contains regression and CUDA checks. `measurements.production` records GPU clocks, power, temperature, and free VRAM at roughly 200 ms intervals during warm-up and the translation benchmark. `deployment.sha256` and `deployment.recipe_binaries` record the deployed and rebuilt binaries, whose hashes can vary with build paths and build IDs.

Experiment notes use Japan Standard Time. JSON timestamps use UTC. The `end` timestamp for `draft-production` comes from the result file’s modification time on the worker. All rates use a monotonic clock for each request.

### Run labels

| Label in `runs.json` | Configuration |
|---|---|
| `NVFP4`, `exl3` | Initial implementations using upstream attention. |
| `-window`, `-verified`, `production-w4a16` | The first two use windowed attention. The last is the standalone W4A16 deployment. |
| `a4-lt`, `a4-small`, `a4-fast` | cuBLASLt for all sizes, then a custom kernel for up to 32 rows, then optimized RoPE and residual normalization. |
| `draft-ship`, `draft-ship-raw` | Rejected prototypes: generated tokens changed when speculation was enabled. |
| `draft-qualified-raw`, `draft-duo` | Matched the arithmetic order of regular decoding during verification, then batched the assistant’s matrix multiplications across both slots. |
| `-top`, `-mse`, `-actfast`, `draft-winner-compare` | Split top-16 selection into 64 partitions, tested nine weight scales and two activation scales, then combined the changes. |
| `draft-early-compare` | Quantized BF16 weights at startup and emitted the first token before the first assistant pass. |
| `draft-recipe` | Clean rebuild using `build.sh` and weights downloaded from Hugging Face. |
| `a4-control`, `draft-pact-ab`, `a4-control2` | Speculation off, on, then off again in the same process with prepacked weights. |
| `draft-production` | Production deployment running alone. |

## Reproducing the profiles

In `serve.sh`, insert `nsys profile --sample=none --cpuctxsw=none --trace=cuda --cuda-graph-trace=node --export=sqlite -o trace` between `exec` and the executable. Change `--max-tokens 16384` to `--max-tokens 4096` and start the server with `CONTEXT=8192 ./serve.sh`. In a second shell, set `OPENAI_API_KEY` as shown in the quick start, then run the following Python code from `bench/`:

```python
import os, types, compare
args = types.SimpleNamespace(base="http://127.0.0.1:8080", model="muse-glimmer-1.5-30b-abliterated-nvfp4", draft_off=False, timeout=180)
headers = {"Authorization": "Bearer " + os.environ["OPENAI_API_KEY"], "Content-Type": "application/json"}
for blocks, limit in [(0, 12), (16, 12), (0, 64), (16, 64)]:
    prompt = compare.workload(blocks, f"perf:{blocks}:1:0:0")
    print(compare.cohort(args, [prompt], limit, headers)["wall_s"])
```

Stop the server after the requests finish. For a separate two-request trace, change `-o trace` to `-o trace-pair`, restart the server, and replace the loop above with:

```python
for limit in (12, 64):
    prompts = [compare.workload(0, f"perf:0:2:0:{i}") for i in range(2)]
    print(compare.cohort(args, prompts, limit, headers)["wall_s"])
```

Stop the server again. From the repository root, run `python3 bench/profile.py trace.sqlite trace-pair.sqlite` to create `profiles.json`. The `-pair.sqlite` suffix identifies the concurrent trace. `kernel_ms` records total time per kernel, `rows` records the row count per forward pass, and `memcpy` lists direction, count, bytes, and time. In the published results, `draft-pact-profile` and `draft-pact-pair` used the released model with speculation. `a4-pact-profile` used the same weights without speculation. The speed benchmarks ran separately with profiling disabled.

## Checkpoint format and conversion

The checkpoint uses `quantization_config.quant_method = tensorfold_nvfp4_v1` in `config.json`. The standard Transformers and ModelOpt loaders cannot read this format. The export keeps 627 text tensors under the original `model.language_model.*` and `lm_head.weight` names and omits the vision encoder and adapter. It quantizes 416 attention and MLP projection matrices across 52 layers. Embeddings, the output layer, and normalization weights remain in BF16.

Each projection matrix with N output rows and K input columns is a one-dimensional `U8` tensor with three consecutive sections:

| Length | Contents |
|---|---|
| N × K / 2 bytes | Two E2M1 values per byte, low nibble first. |
| N × K / 16 bytes | Block scales in the cuBLASLt `VEC16_UE4M3` layout. |
| 4 bytes | Little-endian FP32 scale for the matrix. |

For each 16-element block, the quantizer minimizes squared error over nine E4M3 scale candidates for weights and two candidates (`amax/6` and `amax/4`) for activations. Matrix multiplications accumulate in FP32 and produce BF16 outputs. The KV cache uses BF16 and residuals use FP32.

### Optional: convert the BF16 source yourself

Skip this step if you downloaded the prepacked weights. To repeat the conversion, allow about 80 GB of additional disk space for the source and output. The output directory must not already exist.

```bash
hf download mrfakename/Muse-Glimmer-1.5-30B-abliterated \
  --revision ab706eaaf09371da243405ac1c270a35347b28ca --local-dir bf16 \
  --include '*.safetensors' --include '*.json' --include chat_template.jinja \
  --include LICENSE --include USAGE_POLICY.md
LD_LIBRARY_PATH="$PWD/bin${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" python3 export.py bf16 exported
(cd exported && sha256sum -c ../model.sha256)
MODEL_DIR="$PWD/exported" ./serve.sh
```

## Running the GPU microbenchmarks

Set `CUDA_HOME` to your CUDA 13.1.1 installation, `TENSORFOLD_SRC` to a patched source tree, and `ORIGINAL_SRC` to an unmodified copy of the same pinned commit. Prepare these trees separately because `build.sh` removes its temporary build directory on exit. Run the following from `bench/` with `nvcc` on your `PATH`:

```bash
export LD_LIBRARY_PATH="$CUDA_HOME/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
nvcc -std=c++17 -O3 --fmad=false -arch=sm_120 -I"$TENSORFOLD_SRC/zig/kernels/cuda" \
  -L"$CUDA_HOME/lib" check-attention.cu -o /tmp/check-attention
/tmp/check-attention
flags=(-std=c++20 -O3 -arch=sm_120a -L"$CUDA_HOME/lib")
nvcc "${flags[@]}" -lcublas ceiling.cu -o /tmp/muse-ceiling
/tmp/muse-ceiling
nvcc "${flags[@]}" -I"$TENSORFOLD_SRC/zig/kernels/cuda" -lcublasLt check-fp4.cu -o /tmp/check-fp4
/tmp/check-fp4
nvcc "${flags[@]}" -I"$TENSORFOLD_SRC/zig/kernels/cuda" -lcublasLt check-top.cu -o /tmp/check-top
/tmp/check-top
nvcc "${flags[@]}" -lcublasLt check-head.cu -o /tmp/check-head
/tmp/check-head
for src in "$ORIGINAL_SRC" "$TENSORFOLD_SRC"; do
  nvcc "${flags[@]}" --fmad=false -I"$src/zig/kernels/cuda" check-ops.cu -o /tmp/check-ops
  /tmp/check-ops | sha256sum
done
```

- `ceiling.cu` reports device copy bandwidth in GB/s, then BF16 throughput in TFLOP/s for square matrices of size 4,096 and 8,192.
- `check-fp4.cu` reports output dimension, input dimension, row count, relative error, time in microseconds, weight bytes divided by elapsed time (GB/s), and throughput (TFLOP/s).
- `check-ops.cu` compares the original and patched implementations. Compare the two hashes produced on the same host with the same compiler.
- `check-top.cu` partitions a vocabulary of 202,048 tokens into 64 groups for top-16 selection. Across 30 rows from two slots, token IDs and scores matched the original selection, including ties and NaNs.
- `check-head.cu` repeats an identical BF16 input row of width 6,656 in batches of 1–32 and compares FP32 outputs for all 202,048 vocabulary entries. The last three columns count differences from a single-row run, differences from the first row of the batch, and the maximum absolute error. All three were zero in all 32 cases.

## License and usage

TensorFold and this patch use the [Apache License 2.0](LICENSE). See [NOTICE](NOTICE) for attribution. The model’s [license](https://huggingface.co/rariruluis/Muse-Glimmer-1.5-30B-abliterated-TensorFold-NVFP4/blob/main/LICENSE) and [Muse Glimmer Usage Policy](https://huggingface.co/rariruluis/Muse-Glimmer-1.5-30B-abliterated-TensorFold-NVFP4/blob/main/USAGE_POLICY.md) ship with the weights on Hugging Face.

The source checkpoint has modified refusal behavior and may generate harmful or inaccurate content. Before exposing the server to users or connecting it to external tools, restrict access, validate outputs, and require approval for sensitive actions.
