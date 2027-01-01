<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="media/hypr-logo-dark.svg">
    <img alt="hypr" src="media/hypr-logo-light.svg" width="480">
  </picture>
</p>

<p align="center"><b><i>i am speed.</i></b></p>

# hypr-cpp

A speed-focused fork of llama.cpp for small NVIDIA GPUs. Built on PrismML's `prism` branch, with TurboQuant KV,
MTP drafting and looped-transformer work on top. The target is a single 8 GB laptop GPU running models that should
not fit on it.

On an Android phone? See its sibling, [hypr-mobile](https://github.com/IronManRox228228/hypr-mobile), a speed-focused fork of LiteRT-LM.

Not affiliated with upstream llama.cpp or PrismML.

## How fast

llama-bench only, same laptop (RTX 4060 Laptop, 8 GB), same model files, same settings per row.

| Model | Test | Baseline | **hypr** | Gain |
|---|---|---|---|---|
| Ternary Bonsai 2.5 27B (PTQ1_0) | pp512 | 646 tok/s (Prism) | **1103 tok/s** | **1.71x** |
| Ternary Bonsai 2.5 27B (PTQ1_0) | tg128 | 35.8 tok/s (Prism) | 36.1 tok/s | 1.01x |
| Inkling 2 Mini (looped MoE, partial offload) | pp512 | 55.5 tok/s (stock) | **83.2 tok/s** | **1.50x** |
| Inkling 2 Mini (looped MoE, partial offload) | tg64 | 16.1 tok/s (stock) | **20.2 tok/s** | **1.26x** |
| Qwen 3.5 4B Q4_K_M | pp512 | 2420 tok/s (TurboQuant fork) | **2976 tok/s** | **1.23x** |
| Qwen 3.5 4B Q4_K_M | tg128 at 16k depth | 49.6 tok/s (TurboQuant fork) | **60.6 tok/s** | **1.22x** |
| Gemma 3 4B Q4 | pp512 | 3556 tok/s (TurboQuant fork) | **4057 tok/s** | **1.14x** |
| Llama 3.2 3B Instruct | pp512 | 3906 tok/s (TurboQuant fork) | **4289 tok/s** | **1.10x** |

Stock llama.cpp does not run Bonsai (no PTQ1_0 type), so its baseline is Prism. Details under [Numbers](#numbers).

## What hypr adds

- **TurboQuant KV cache:** `turbo2`, `turbo3`, `turbo4` cache types with flash attention on CUDA. About 3-4x smaller
  than f16 KV, so long contexts fit.
- **MTP drafting on Bonsai** (`--spec-type draft-mtp`) with turbo KV on the draft context too. The draft context
  inherits the target's cache types by default.
- **Prefill kernels for ternary models:** the J128 PTQ1_0 kernel (sm_80+) and one activation scale per 128 values, so
  4 tensor-core mma ops run per scale. Fused FWHT + quantize, with its scratch freed right after its last reader.
- **Chunked MMA prefill for gated delta net** layers (qwen35-style hybrid models).
- **Looped transformers** (Inkling 2): loop-aware `-fit` placement puts looped MoE layers on the GPU first; indexed-bias
  flash attention; per-split expert copies.
- **Sane defaults:** the fast prefill paths are on by default on Ampere, Ada, Hopper and Blackwell. Every path has an
  env switch to turn it off.
- Everything from Prism: PTQ1_0 / PQ2_0 ternary formats, Bonsai support.

## Quick start

### Build

Needs CMake, a C++ compiler (Visual Studio 2022 Build Tools on Windows) and the CUDA Toolkit (12.x or 13.x).

```
git clone https://github.com/IronManRox228228/hypr-cpp
cd hypr-cpp
cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89
cmake --build build --config Release -j
```

Set `CMAKE_CUDA_ARCHITECTURES` to your GPU: `75` Turing, `86` Ampere, `89` Ada, `120` Blackwell (RTX 50).
Binaries land in `build/bin/Release` (Windows) or `build/bin` (Linux).

Prebuilt Windows CUDA builds are on the [Releases](https://github.com/IronManRox228228/hypr-cpp/releases) page.

### Ternary Bonsai 2.5 27B with MTP, long context, 8 GB

Use the MTP GGUF of Ternary Bonsai 2.5 27B (PTQ1_0) from PrismML on Hugging Face.

```
llama-server -m Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf -ngl 999 -fa on -c 122880 -np 1 \
  -ctk turbo3 -ctv turbo2 --spec-type draft-mtp --spec-draft-n-max 2 --cache-ram 6144
```

- `-ctk turbo3 -ctv turbo2`: compressed KV cache. This is what lets 122k context fit next to the model.
- `--spec-type draft-mtp --spec-draft-n-max 2`: draft 2 tokens per step with the model's own MTP layer.
- `-np 1`: one slot. More slots multiply the KV cache and spill out of VRAM.
- `--cache-ram 6144`: caps the prompt cache in system RAM.

On a smaller card, lower `-c` first.

### Looped models (Inkling 2) with partial offload

```
llama-server -m <inkling-2-mini.gguf> -fit on -fa on -c 180000 -ctk q4_0 -ctv q4_0 -ub 512
```

`-fit on` measures free VRAM and places layers itself; looped layers go to the GPU first because they run several
times per token. On Windows, `--fit-budget physical` lets it use the VRAM that WDDM holds back (see Known issues).

### Plain chat in the terminal

```
llama-cli -m <model.gguf> -ngl 999 -fa on -ctk turbo3 -ctv turbo2
```

All other llama.cpp flags work as usual: see the [server docs](tools/server/README.md) and
[cli docs](tools/cli/README.md).

## Env switches

| Variable | Meaning |
|---|---|
| `GGML_CUDA_PREFILL_OPT` | Master switch for prefill paths that measured faster with identical output. Unset: on for Ampere, Ada, Hopper, Blackwell, off elsewhere. `0` all off, `1` all on where supported. A per-path switch overrides it. |
| `GGML_CUDA_GDN_MMA` | Chunked MMA prefill for gated delta net (qwen35-style) models. `1` on, `0` off, unset follows `PREFILL_OPT`. |
| `GGML_CUDA_PTQ1_J128` | J=128 PTQ1_0 prefill kernel, NVIDIA sm_80+. `1` on, `0` off, unset follows `PREFILL_OPT`. |
| `GGML_CUDA_PTQ1_A128` | PTQ1_0 prefill: one activation scale per 128 values (default on). `0` keeps one per 32. |
| `GGML_CUDA_NO_PINNED` | Set to disable pinned (page-locked) host memory. |
| `GGML_CUDA_PINNED_CHUNK_MB` | Size of each pinned host chunk for CPU-side weights, default 1024. Hand layouts within a few MiB of full VRAM may need `4096` (each chunk costs a little VRAM on Windows). |

## Numbers

All llama-bench, RTX 4060 Laptop (8 GB), Windows 11, CUDA 13.5, `-fa 1`. Higher is better.

**Bonsai 2.5 27B PTQ1_0, pp512, q4_0 KV, how hypr got there** (rows from 2026-12-11 on at a 115 W limit)

| Build / setting | pp512 |
|---|---|
| Prism release build (CUDA 12), 2026-12-01, `-r 3` | 646 tok/s |
| hypr on the Prism base, same day | 690 tok/s |
| hypr after upstream ports, 2026-12-10 | 733 tok/s |
| hypr, prefill defaults (`PREFILL_OPT` + `GDN_MMA`) | 859 tok/s (+17%) |
| plus J128 kernel (3 interleaved rounds, mean) | about 908 tok/s (865 without) |
| plus A128 activation scales (3 interleaved rounds, mean) | about 1103 tok/s (913 without, +21%) |

tg128, q4_0 KV: hypr 36.1, Prism 35.8 tok/s. Generation on this model is memory-bound; the prefill kernels do not
change it.

**Inkling 2 Mini, pp512 / tg64, q4_0 KV, `-ub/-b 64`, `-r 3`**, each build in its best expert layout for 8 GB:

| Build | Layout | pp512 | tg64 | VRAM |
|---|---|---|---|---|
| stock llama.cpp b12631 | experts of loop layers 6-12 on GPU, op offload on | 55.50 | 16.07 | 7947 MiB |
| hypr | experts of loop layers 6-16 on GPU, op offload off | 83.18 | 20.20 | 7949 MiB |

**hypr vs the TurboQuant fork (AtomicBot-ai), q4_0 KV, `-r 2`**: pp512 / tg128 / tg128 at 16k depth

| Model | TurboQuant fork | hypr |
|---|---|---|
| Qwen 3.5 4B Q4_K_M | 2420 / 66.0 / 49.6 | 2976 / 73.1 / 60.6 |
| Gemma 3 4B Q4 | 3556 / 70.6 / 61.1 | 4057 / 74.9 / 70.3 |
| Llama 3.2 3B Instruct | 3906 / 82.5 / 37.5 | 4289 / 86.7 / 48.8 |

Quality checks:

- PTQ1_0 prefill kernels: PPL 9.8988 -> 9.9032 with J128 (wikitext, 8 chunks at c2048); A128 vs per-32 scales:
  PPL 9.8874 -> 9.8889, mean KLD 0.00054, same top token 99.1%.
- MTP greedy output matches no-spec output token for token.
- Numbers come from the maintainer's own runs on one machine, not a benchmark suite.

## Roadmap

Done:

1. Prism base: PTQ1_0 / PQ2_0 ternary formats, Bonsai support.
2. TurboQuant KV cache (turbo2/3/4) with CUDA flash attention.
3. MTP drafting on Bonsai with turbo KV on both contexts.

In progress:

4. Looped transformers (Inkling 2): loop-aware placement, expert offload, per-pass kernels. Plus a real-server
   prefill target for Bonsai: 1000 tok/s on a fresh 512-token prompt at 122k context on 8 GB.

Next:

5. MoE, prefill and extreme quants: fused MoE kernels, faster prefill for every model type (not only PTQ1_0), and
   support for sub-2-bit formats from model labs (ternary, five-value, codebook), each with its own kernels and a
   shared regression gate.
6. Diffusion: accelerated image and video diffusion on the same engine, aiming to match or beat ComfyUI on small GPUs.

## Tested on

RTX 4060 Laptop (Ada, sm_89), Windows 11, CUDA 13.5. Turing, Ampere and Blackwell builds compile but are untested.
The J128 kernel needs sm_80+.

## Known issues

- Server prefill on a nearly full 8 GB card varies by about 10% between server starts (Bonsai at 122k: about 800 or
  about 888 tok/s). Some buffers land in shared system memory depending on placement at startup.
- `--fit-budget physical` (Windows): by default `-fit` plans against the WDDM VRAM budget, about 90% of the card. This
  flag lets it use the VRAM Windows holds back. Inkling 2 Mini at 180k with `-fitt 256`: prefill 206 -> 248 tok/s,
  generation 18.4 -> 21.5 tok/s. If another app needs VRAM at the same time, Windows may move buffers to system RAM,
  which is slow. Best when the desktop runs on another GPU.
- `--load-mode mlock` on Windows with VRAM use above the WDDM budget could fail at warmup with 4 GiB pinned chunks.
  Chunks are now 1 GiB (see `GGML_CUDA_PINNED_CHUNK_MB`).
- `test-backend-ops` MUL_MAT `pq2_0` m=1 n=2 k=1024 failed once. It looks flaky. Under investigation.

## Credits

hypr-cpp stands on other people's work. All code below is MIT unless noted.

| Component | Source | License |
|---|---|---|
| llama.cpp / ggml | [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) | MIT, see `LICENSE` |
| Base fork, PTQ1_0 / PQ2_0 ternary formats, Bonsai support, MTP and DFlash drafting | [PrismML-Eng/llama.cpp](https://github.com/PrismML-Eng/llama.cpp), branch `prism` | MIT (same text as `LICENSE`) |
| TurboQuant KV types turbo2/3/4 (hand port) | [AtomicBot-ai/atomic-llama-cpp-turboquant](https://github.com/AtomicBot-ai/atomic-llama-cpp-turboquant), see `licenses/LICENSE-atomic-llama-cpp-turboquant` | MIT |
| TurboQuant design and reference kernels (upstream of Atomic's work) | [TheTom/llama-cpp-turboquant](https://github.com/TheTom/llama-cpp-turboquant) | MIT |
| J128 PTQ1_0 prefill kernel, adapted from the Yukon cuda.fast Bonsai engine | [Layr-Labs/cudafast-bonsai2-9b-engine](https://github.com/Layr-Labs/cudafast-bonsai2-9b-engine), see `licenses/yukon-cudafast` | MIT (copyright GumbiiDigital) |
| Upstream llama.cpp PRs ported by hand: #32740, #32901, #33063, #33053, #32777 (draft), #34150, #31584 | [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) | MIT |
| nlohmann json | bundled in `vendor/` | MIT, see `licenses/LICENSE-jsonhpp` |
| cpp-httplib (llama-server HTTP) | [yhirose/cpp-httplib](https://github.com/yhirose/cpp-httplib), bundled in `vendor/` | MIT |
| stb image, miniaudio, subprocess.h | [nothings/stb](https://github.com/nothings/stb), [mackron/miniaudio](https://github.com/mackron/miniaudio), [sheredom/subprocess.h](https://github.com/sheredom/subprocess.h), bundled in `vendor/` | Public domain |

Other community PRs merged through the Prism branch keep their original authors in the git history.

## License

MIT, see `LICENSE`. Third-party licenses are in `licenses/`.
