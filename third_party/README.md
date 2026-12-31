# From others

This repository contains no code or binaries of others, except for the patches below. What TriDrake uses at run time:

| What | Version | How it is used | Terms |
|---|---|---|---|
| [llama.cpp and ggml](https://github.com/ggml-org/llama.cpp) | commit `56354d960f6da37d0de1d52f3cc5254b24298423` | Headers and DLLs: tokenizer, ggml's CPU multiplication, and the program that drives the NPU | MIT |
| cpp-httplib 0.69.0 and nlohmann/json 3.12.0 | from the `vendor` folder of that commit | Compiled into the server: HTTP and JSON | MIT, both |
| [PDF.js](https://github.com/mozilla/pdf.js) | 6.5.438, the `legacy` build from npm's `pdfjs-dist` | Compiled into the server, unchanged: the chat page reads PDF files with it. Not in this repository | Apache 2.0. It contains core-js (MIT), and its character tables are made from Adobe's CMap resources (BSD 3-Clause) |
| GenieX | v0.14.0 | The Microsoft-signed Hexagon library and the ggml DLLs that belong to it. Only code signed this way runs on the NPU of an ordinary Windows machine | BSD 3-Clause; its README adds [Qualcomm's terms of use](https://www.qualcomm.com/site/terms-of-use). Its NOTICE file names MIT for llama.cpp and ggml, from which these files are built, and nothing further for them. Not in this repository. Ready-made packages will contain the NPU files, unchanged, with the licence text and a [note to Qualcomm](../README.md#a-note-to-qualcomm) |
| Microsoft's C++ runtime | from the Visual Studio that builds a package | `msvcp140.dll`, `msvcp140_atomic_wait.dll` and `vcruntime140.dll`, unchanged. Not in this repository, but in ready-made packages | [Microsoft's list of files that may be passed on](https://learn.microsoft.com/en-us/visualstudio/releases/2022/redistribution) covers the folder they come from |
| Qwen4-35B-A3B | [Tiiny Q4_0-QAT](https://huggingface.co/Tiiny/Qwen4-35B-A3B-Q4_0-QAT-GGUF) recommended, tested with Unsloth UD-Q4_K_XL too | The model. Not in our packages: `get-models.ps1` downloads it | Apache 2.0, say Tiiny's page and Unsloth's file |
| [Qwen4-35B-A3B-DFlash2](https://huggingface.co/gufo-org/Qwen4-35B-A3B-DFlash2-GGUF) | Q4_K_M | The draft model: made by [RadixArk](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2), converted to GGUF by Gufo | Apache 2.0, say both pages |

The licence texts are in the folder `licenses` next to this file; in a package that folder lies at the top.

The picture encoder's network and the sizes of pictures follow llama.cpp's `tools/mtmd`, and scaling gives the same pixels as Pillow's bicubic filter; the code is our own.

## patches/llama-tridrake.patch

A change to llama.cpp, so llama.cpp's MIT licence and copyright notice ("Copyright (c) 2023-2026 The ggml authors") apply to the lines it quotes.

Changes one file of that llama.cpp commit, `src/models/qwen4exp.cpp`:

- The convolutions of the n-gram and DeltaNet layers are written so that the NPU runs them quickly. Unpatched, they took over 40% of the time or moved to the CPU.
- Three exported functions for TriDrake: the loaded tensors by name, the cache tensors of the sparse-attention layers, and a check that token i lies in row i of the cache.

`scripts/build_llama_dll.py` applies it to the original file and stops if that fails.

## patches/llama-gpu-long.patch

Reading on the GPU, alone or together with the NPU, fast on long texts too, for the Adreno X2-90. Without this patch TriDrake does not use the GPU. It is a change to a newer llama.cpp, commit `e251ff1fd` of 22 December 2026, folder `ggml/src/ggml-opencl`, and the same licence and notice apply.

| Change | Switch |
|---|---|
| Attention computes only the blocks that a group of 32 tokens picked. It builds on llama.cpp's attention in on-chip memory, which is off by default | `GGML_OPENCL_FA_GMEM=1` turns both on, `GGML_OPENCL_FA_PICKS=0` turns the picks off |
| Scoring of the blocks: eight tokens share every key that is read. llama.cpp's own fast version needs 32 or more scoring heads, Qwen4 has 4 | `GGML_OPENCL_INDEXER_TILE=0` turns it off |
| 8-bit weights with few rows, such as the 260 rows of the hyper-connections, are multiplied with 8-bit activations | `GGML_OPENCL_Q8_0_ROWS=0` turns it off |
| Weights in the NPU's 32x32 tiles, for Q2_K, Q3_K, Q4_0, Q4_K, Q5_K, Q6_K and Q8_0, with GPU programs that compute from them. The CPU engine computes from the same copy | `GGML_OPENCL_TILES=1` turns it on |
| Memory that the CPU sees too, for weights and cache | TriDrake asks the library for it (`ggml_backend_opencl_shared_buffer_type`) |
| Attention straight from an 8-bit cache | on with `GGML_OPENCL_FA_GMEM=1` |
| Tiles of Q4_0 in pairs, for weights that the NPU does not read | TriDrake tells the library which (`ggml_backend_opencl_tiles_in_pairs`) and refuses one that lacks this |
| Its OpenCL context, device and queue, for our own GPU programs that write | TriDrake asks the library for them (`ggml_backend_opencl_handles`) |

TriDrake sets the first and the tile switch itself. Results are in [docs/GPU.md](../docs/GPU.md).
