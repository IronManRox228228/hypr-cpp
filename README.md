# ***i am speed.***

# hypr-cpp

A speed-focused fork of llama.cpp for small NVIDIA GPUs. Built on PrismML's `prism` branch.
Not affiliated with upstream llama.cpp or PrismML.

## What hypr adds

Over stock llama.cpp and over Prism:

- PTQ1_0 ternary (Bonsai) support, from Prism.
- TurboQuant KV cache types `turbo2`, `turbo3`, `turbo4`, with flash attention on CUDA (CPU path too).
- MTP drafting for Bonsai (`--spec-type draft-mtp`), checked with turbo KV on the draft context.
- Loop-aware fit placement for looped models such as Inkling 2 (hand port of upstream draft #32777). `-fit` puts looped MoE layers on the GPU first.
- Ada prefill defaults: `GGML_CUDA_PREFILL_OPT` and `GGML_CUDA_GDN_MMA` are on by default on Ada.
- J128 PTQ1_0 prefill kernel (sm_80+).
- PTQ1_0 activations quantized with one scale per 128 values, so J128 chains 4 tensor-core mma per scale.
- Indexed-bias flash attention for Inkling 2 (upstream #33063, #33053).

## Numbers

All on RTX 4060 Laptop (8 GB), Windows 11, CUDA 13.5. Higher is better.

| Test | Setting | Result |
|---|---|---|
| Bonsai 2.5 27B PTQ1_0, pp512 | 115 W, llama-bench, stock Prism build | 733 tok/s |
| same, Ada defaults | 115 W, `PREFILL_OPT` + `GDN_MMA` | 859 tok/s (+17%) |
| same, plus J128 kernel | 115 W, 3 interleaved rounds, mean | about 908 tok/s (865 without) |
| same, plus A128 activation scales | 115 W, 3 interleaved rounds, mean | about 1103 tok/s (913 without, +21%) |
| Bonsai 2.5 27B MTP | `draft-mtp`, turbo3 K / turbo2 V draft KV | 64.5 tok/s, 72% draft acceptance |
| Inkling 2 Mini, 180k ctx | `-fit` with loop-aware placement, q4_0 KV, ub 512, op offload, 8.7k prompt | 188-206 pp tok/s, 19.7-20.5 tg tok/s |

The J128 and A128 numbers are PTQ1_0 prefill only. PPL is unchanged within rounding (9.8988 -> 9.9032 on wikitext, 8 chunks at c2048 base). A128 vs per-32 scales: PPL 9.8874 -> 9.8889, mean KLD 0.00054, same top token 99.1%.
Numbers come from the maintainer's own runs. They are one machine, not a benchmark suite.

## Tested on

RTX 4060 Laptop (Ada, sm_89), Windows 11, CUDA 13.5. Turing, Ampere and Blackwell builds compile but are untested. The J128 kernel needs sm_80+.

## Build (Windows, CUDA)

```
cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89
cmake --build build --config Release -j
```

A prebuilt Windows CUDA zip is coming with the first release.

## Env switches

| Variable | Meaning |
|---|---|
| `GGML_CUDA_PREFILL_OPT` | Master switch for prefill paths that measured faster with identical output. Unset: on for Ampere, Ada, Hopper, Blackwell, off elsewhere. `0` all off, `1` all on where supported. A per-path switch overrides it. |
| `GGML_CUDA_GDN_MMA` | Chunked MMA prefill for gated delta net (qwen35-style) models. `1` on, `0` off, unset follows `PREFILL_OPT`. |
| `GGML_CUDA_PTQ1_J128` | J=128 PTQ1_0 prefill kernel, NVIDIA sm_80+. `1` on, `0` off, unset follows `PREFILL_OPT`. |
| `GGML_CUDA_PTQ1_A128` | PTQ1_0 prefill: one activation scale per 128 values (default on). `0` keeps one per 32. |
| `GGML_CUDA_NO_PINNED` | Set to disable pinned (page-locked) host memory. |
| `GGML_CUDA_PINNED_CHUNK_MB` | Size of each pinned host chunk for CPU-side weights, default 1024. Hand layouts within a few MiB of full VRAM may need `4096` (each chunk costs a little VRAM on Windows). |

## Known issues

- `--fit-budget physical` (Windows): by default `-fit` plans against the WDDM VRAM budget, about 90% of the card. This flag lets it use the VRAM Windows holds back. Inkling 2 Mini at 180k with `-fitt 256`: prefill 206 -> 248 tok/s, generation 18.4 -> 21.5 tok/s. If another app needs VRAM at the same time, Windows may move buffers to system RAM, which is slow. Best when the desktop runs on another GPU.
- `--load-mode mlock` on Windows with VRAM use above the WDDM budget could fail at warmup with 4 GiB pinned chunks. Chunks are now 1 GiB (see `GGML_CUDA_PINNED_CHUNK_MB`).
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

Other community PRs merged through the Prism branch keep their original authors in the git history.

---

# llama.cpp (upstream README follows)

![llama](https://raw.githubusercontent.com/ggml-org/llama.brand/refs/heads/master/cover/llama-cpp/cover-llama-cpp-dark.svg)

<div align="center">

<b>LLM inference in C/C++</b>

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](https://opensource.org/licenses/MIT)
[![Release](https://img.shields.io/github/v/release/ggml-org/llama.cpp?filter=v*&color=brightgreen)](https://github.com/ggml-org/llama.cpp/releases?q=tag:v0)
[![Nightly](https://img.shields.io/github/v/release/ggml-org/llama.cpp?label=nightly&filter=b*&color=orange)](https://github.com/ggml-org/llama.cpp/releases?q=b)
[![Server](https://img.shields.io/github/actions/workflow/status/ggml-org/llama.cpp/server.yml?label=Server)](https://github.com/ggml-org/llama.cpp/actions/workflows/server.yml)
[![Docker](https://img.shields.io/github/actions/workflow/status/ggml-org/llama.cpp/docker.yml?label=Docker)](https://github.com/ggml-org/llama.cpp/actions/workflows/docker.yml)
[![Winget](https://img.shields.io/github/actions/workflow/status/ggml-org/llama.cpp/winget.yml?label=Winget)](https://github.com/ggml-org/llama.cpp/actions/workflows/winget.yml)

[ggml](https://github.com/ggml-org/ggml) / [ops](https://github.com/ggml-org/llama.cpp/blob/master/docs/ops.md) / [maintainer PRs](https://github.com/ggml-org/llama.cpp/issues?q=is%3Apr%20is%3Aopen%20draft%3AFalse%20(author%3Argerganov%20OR%20author%3AKitaitiMakoto%20OR%20author%3Adanbev%20OR%20author%3Aaldehir%20OR%20author%3Amax-krasnyansky%20OR%20author%3ACISC%20OR%20author%3Aggerganov%20OR%20author%3Aam17an%20OR%20author%3Ajhen0409%20OR%20author%3Abartowski1182%20OR%20author%3Anikwen%20OR%20author%3Ahipudding%20OR%20author%3Aravi9%20OR%20author%3AServeurpersoCom%20OR%20author%3Apwilkin%20OR%20author%3Areeselevine%20OR%20author%3Angxson%20OR%20author%3Ajeffbolznv%20OR%20author%3Amarty1885%20OR%20author%3A0cc4m%20OR%20author%3ATitaniumtown%20OR%20author%3Aangt%20OR%20author%3AIMbackK%20OR%20author%3Aarthw%20OR%20author%3AJohannesGaessler%20OR%20author%3AORippler%20OR%20author%3Aruixiang63%20OR%20author%3Axctan%20OR%20author%3Aallozaur%20OR%20author%3Ayomaytk%20OR%20author%3Aaendk%20OR%20author%3Awine99%20OR%20author%3Agaugarg-nv%20OR%20author%3Ataronaeo%20OR%20author%3Aforforever73%20OR%20author%3Alhez%20OR%20author%3Anetrunnereve%20OR%20author%3Afairydreaming)%20sort%3Aupdated-desc) / [dev stats](https://github.com/ggml-org/llama.cpp-dev) / [lib llama API](https://github.com/ggml-org/llama.cpp/issues/9289) / [llama-server REST API](https://github.com/ggml-org/llama.cpp/issues/9291)

</div>

## Quick start

A few options to get `llama.cpp` installed on your machine:

```bash
# curl
curl -LsSf https://llama.app/install.sh | sh

# powershell
irm https://llama.app/install.ps1 | iex
```

- Visit https://llama.app and follow the instructions
- Run with Docker - see our [Docker documentation](docs/docker.md)
- Download pre-built binaries from the [releases page](https://github.com/ggml-org/llama.cpp/releases)
- Build from source by cloning this repository - check out [our build guide](docs/build.md)

Once installed:

```sh
# Download and run a model directly from Hugging Face
llama cli -hf ggml-org/Qwen3.5-0.8B-GGUF

# Launch OpenAI-compatible API server
llama serve -hf ggml-org/Qwen3.5-0.8B-GGUF
```

<table align="center">
    <tr>
        <td align="center" width=50%>
            <img width="1310" height="888" alt="VLM session with `llama cli`" src="https://github.com/user-attachments/assets/88726b48-1713-48aa-a525-95a02e78afc4" />
            <i>VLM session with <b>llama cli</b></i>
        </td>
        <td align="center">
            <img width="1392" height="958" alt="Built-in web UI against `llama serve` running Qwen 3.6" src="https://github.com/user-attachments/assets/b402f972-2e32-4def-8771-8d849f08cf2e" />
            <i>Built-in web UI against <b>llama serve</b></i>
        </td>
    </tr>
<table>

## Description

The main goal of `llama.cpp` is to enable LLM (and VLM) inference with minimal setup and state-of-the-art performance on
a wide range of hardware - locally and in the cloud.

- Plain C/C++ implementation without any dependencies
- Apple silicon is a first-class citizen - optimized via ARM NEON, Accelerate and Metal frameworks
- AVX, AVX2, AVX512 and AMX support for x86 architectures
- RVV, ZVFH, ZFH, ZICBOP and ZIHINTPAUSE support for RISC-V architectures
- 1.5-bit, 2-bit, 3-bit, 4-bit, 5-bit, 6-bit, and 8-bit integer quantization for faster inference and reduced memory use
- Custom CUDA kernels for running LLMs on NVIDIA GPUs (support for AMD GPUs via HIP and Moore Threads GPUs via MUSA)
- Vulkan and SYCL backend support
- CPU+GPU hybrid inference to partially accelerate models larger than the total VRAM capacity

The `llama.cpp` project is build on top of the [ggml](https://github.com/ggml-org/ggml) library.

## Supported backends

| Backend | Target devices |
| --- | --- |
| [BLAS](docs/build.md#blas-build) | All |
| [BLIS](docs/backend/BLIS.md) | All |
| [CANN](docs/build.md#cann) | Ascend NPU |
| [CUDA](docs/build.md#cuda) | Nvidia GPU |
| [HIP](docs/build.md#hip) | AMD GPU |
| [Hexagon](docs/backend/snapdragon/README.md) | Snapdragon |
| [IBM zDNN](docs/backend/zDNN.md) | IBM Z & LinuxONE |
| [MUSA](docs/build.md#musa) | Moore Threads GPU |
| [Metal](docs/build.md#metal-build) | Apple Silicon |
| [OpenCL](docs/backend/OPENCL.md) | Adreno GPU |
| [OpenVINO [In Progress]](docs/backend/OPENVINO.md) | Intel CPUs, GPUs, and NPUs |
| [RPC](https://github.com/ggml-org/llama.cpp/tree/master/tools/rpc) | All |
| [SYCL](docs/backend/SYCL.md) | Intel GPU |
| [VirtGPU](docs/backend/VirtGPU.md) | VirtGPU APIR |
| [Vulkan](docs/build.md#vulkan) | GPU |
| [WebGPU](docs/build.md#webgpu) | All |
| [ZenDNN](docs/build.md#zendnn) | AMD CPU |

## Documentation

#### Tools

- [cli](tools/cli/README.md)
- [completion](tools/completion/README.md)
- [server](tools/server/README.md)
- [GBNF grammars](grammars/README.md)

#### Development

- [How to build](docs/build.md)
- [Running on Docker](docs/docker.md)
- [Build on Android](docs/android.md)
- [Multi-GPU usage](docs/multi-gpu.md)
- [Performance troubleshooting](docs/development/token_generation_performance_tips.md)
- [GGML tips & tricks](https://github.com/ggml-org/llama.cpp/wiki/GGML-Tips-&-Tricks)
- [XCFramework](docs/xcframework.md)
- [Completions](docs/completions.md)
- [Models](docs/models.md)
- [Release process](docs/release.md)

## Contributing

- Contributors can open PRs
- Collaborators will be invited based on contributions
- Maintainers can push to branches in the `llama.cpp` repo and merge PRs into the `master` branch
- Any help with managing issues, PRs and projects is very appreciated!
- Read the [CONTRIBUTING.md](CONTRIBUTING.md) for more information

## Acknowledgements

- [yhirose/cpp-httplib](https://github.com/yhirose/cpp-httplib) - Single-header HTTP server, used by `llama-server` - MIT license
- [nothings/stb](https://github.com/nothings/stb) - Single-header image format decoder, used by multimodal subsystem - Public domain
- [nlohmann/json](https://github.com/nlohmann/json) - Single-header JSON library, used by various tools/examples - MIT License
- [mackron/miniaudio](https://github.com/mackron/miniaudio) - Single-header audio format decoder, used by multimodal subsystem - Public domain
- [sheredom/subprocess.h](https://github.com/sheredom/subprocess.h) - Single-header process launching solution for C and C++ - Public domain
