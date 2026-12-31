# Building

TriDrake is built with clang-cl from Visual Studio. It links against ggml's CPU library and llama.cpp, which are not in this repository.

## 1. Get the parts

| Part | Used for | Needed |
|---|---|---|
| llama.cpp at commit `56354d960f6da37d0de1d52f3cc5254b24298423`, source and a build with shared libraries | Headers, import libraries, tokenizer, ggml's CPU multiplication | always |
| TriDrake's own `llama.dll`: the same commit with [llama-tridrake.patch](../third_party/patches/llama-tridrake.patch) | Reading on the NPU and sharing the cache | for the NPU |
| Microsoft-signed Hexagon libraries: `libggml-htp-v81.so` with its `.cat`, `ggml-hexagon.dll` and the ggml DLLs built with them (GenieX v0.14.0; v0.13.0 works too) | The NPU | for the NPU |
| ggml's OpenCL library from a newer llama.cpp, commit `e251ff1fd`, with [llama-gpu-long.patch](../third_party/patches/llama-gpu-long.patch) | The GPU's share of the reading. Without it the NPU reads alone, slower on long texts | recommended |
| Qwen4-35B-A3B as GGUF: we recommend [Tiiny's `Qwen4-35B-A3B-Q4_0-QAT-Pure-Q4_0.gguf`](https://huggingface.co/Tiiny/Qwen4-35B-A3B-Q4_0-QAT-GGUF); [MODELS.md](MODELS.md) says which others fit | The model | always |
| [Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf](https://huggingface.co/gufo-org/Qwen4-35B-A3B-DFlash2-GGUF) | Drafts | recommended |
| PDF.js 6.5.438: `scripts\get-pdfjs.ps1` downloads it from npm (9 MB) into `data\pdfjs` and compares its checksum | PDF files on the chat page. It becomes a part of `tridrake.exe` | always |
| The picture encoder ("mmproj"), see [MODELS.md](MODELS.md#pictures) | Pictures | for pictures |

All DLLs must come from the same llama.cpp commit: they share structures in memory. The one exception is the GPU library. It uses only functions that the older `ggml-base.dll` has too, and `test.ps1 -Gpu -Both` checks its results. See [third_party/README.md](../third_party/README.md) for the terms.

## 2. Build the patched llama.dll

The plain way: apply the patch to a checkout of the commit and build the target `llama` as a shared library.

The quick way, for a machine that already has a unity build of that commit made with Ninja: `scripts/build_llama_dll.py` compiles the one patched file and links it with the objects of that build. Run it in a Visual Studio developer shell for Arm64, with `clang++` on the path:

```powershell
python scripts\build_llama_dll.py <llama.cpp git repository> <llama.cpp source folder> <its build folder> out\llama-dll
```

Then copy `out\llama-dll\llama.dll` to a folder of its own, such as `data\llama-dll`.

## 3. Build the GPU library

Without it everything works, but the NPU reads alone. Apply `llama-gpu-long.patch` to a checkout of llama.cpp commit `e251ff1fd` and build the target `ggml-opencl` with clang for Arm64 and these options:

```powershell
cmake -S <checkout> -B <build> -G "Ninja Multi-Config" -DCMAKE_TOOLCHAIN_FILE=<checkout>\cmake\arm64-windows-llvm.cmake -DGGML_BACKEND_DL=ON -DGGML_NATIVE=OFF -DGGML_OPENCL=ON -DGGML_OPENCL_USE_ADRENO_KERNELS=ON -DGGML_OPENCL_USE_ADRENO_BIN_KERNELS=OFF -DGGML_OPENCL_EMBED_KERNELS=ON -DGGML_OPENCL_TARGET_VERSION=300
```

Put `ggml-opencl.dll` into a folder of its own, such as `data\gpu-dll`. Qualcomm's library of ready-made GPU programs, `adreno-opencl-kernels.dll`, is not needed: our changes do the work it is for, and with it the results are the same and the speed too.

## 4. Say where things are

Two files describe your machine. Both are ignored by git.

`CMakeUserPresets.json`:

```json
{
    "version": 6,
    "configurePresets": [
        {
            "name": "local",
            "inherits": "base",
            "cacheVariables": {
                "TRIDRAKE_LLAMA_SOURCE": "C:/path/to/llama.cpp",
                "TRIDRAKE_LLAMA_BUILD": "C:/path/to/llama.cpp/build"
            }
        }
    ],
    "buildPresets": [{ "name": "local", "configurePreset": "local" }]
}
```

`tridrake.local.json`; relative paths start at the repository:

```json
{
    "model": "C:/models/Qwen4-35B-A3B-Q4_0-QAT-Pure-Q4_0.gguf",
    "draft": "C:/models/Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf",
    "mmproj": "C:/models/mmproj-Qwen4-35B-A3B-Q4_0-QAT-Q8_0.gguf",
    "ref": "data/ref",
    "cpuDlls": ["C:/path/to/llama.cpp/build/bin/Release"],
    "npuDlls": ["data/llama-dll", "C:/path/to/geniex/lib/llama_cpp", "C:/path/to/geniex/lib"],
    "gpuDlls": ["data/gpu-dll", "C:/path/to/llama.cpp/build/bin/Release"]
}
```

`mmproj` may be left out; then there are no pictures. The DLL folders are searched in this order. The patched `llama.dll` must come first in `npuDlls`. `gpuDlls` is `cpuDlls` with the GPU library in front, and may be left out if you do not have that library. When NPU and GPU read together, the scripts put the first folder of `gpuDlls`, which must be the GPU library's, before those of `npuDlls`.

## 5. Build

```powershell
scripts\build.ps1            # everything, then the unit tests
scripts\build.ps1 -Clean     # from scratch
```

The programs end up in `build\`: `tridrake` (for people), `tridrake-lab` (measurements), `tridrake-tests`, and `ref-*`, which record reference values with llama.cpp.

Start TriDrake with `scripts\tridrake.ps1`, for example `scripts\tridrake.ps1 --serve`; it takes the same options as `tridrake.exe`. Started directly, `build\tridrake.exe` stops with "ggml-cpu.dll was not found", because the DLLs are not in `build\`: the script finds them, and the model, through `tridrake.local.json`.

## 6. Make a package

```powershell
scripts\release.ps1
```

builds everything again from pinned sources, in a folder of its own (`out\release`), runs the unit tests with exactly the libraries that are shipped, and packs `tridrake-<version>-windows-arm64.zip`: the program, GenieX's NPU files, our two libraries with the patches they are built with, Microsoft's runtime, the documents and the licences. It downloads about 410 MB: from GitHub the sources of llama.cpp in two versions, those of OpenCL's headers and loader, and GenieX's package, from which it takes the signed NPU files and the ggml DLLs that belong to them, and from npm PDF.js. All are pinned, the sources to a commit, GenieX's package and PDF.js to their checksums. `-Llama`, `-Newer`, `-OpenClHeaders`, `-OpenClLoader`, `-Geniex` and `-PdfJs` take local copies instead. The same script runs on GitHub ([release.yml](../.github/workflows/release.yml)): a tag such as `v0.1.0` makes a draft of a release. Those machines have no NPU, no GPU and no model. So before a draft is published, that very package has to pass its test on a real laptop. Download the ZIP file and its `.sha256` file into one folder, then:

```powershell
scripts\test.ps1 -Package <the ZIP file>
```

It uses nothing from `build\` and none of the DLL folders in `tridrake.local.json`, only the models named there. [TESTING.md](TESTING.md#the-package) says what it checks. The other tests are about the build from source, not about the package.

## When something goes wrong

| What you see | Reason |
|---|---|
| `this llama.dll lacks TriDrake's additions` | Another `llama.dll` comes first in `npuDlls` |
| `these folders in cpuDlls do not exist` | Wrong paths in `tridrake.local.json`. Relative paths start at the repository |
| `PDF.js is not in ...` | Run `scripts\get-pdfjs.ps1` |
| `no HTP device` | The signed libraries were not found, or the NPU driver is missing |
| `ggml-opencl.dll was not found, or something it needs` | It is missing from `gpuDlls`, or `ggml-base.dll` is |
| `this ggml-opencl.dll lacks TriDrake's changes`, then `trying the NPU alone` | The folder of our GPU library is missing, or not the first one in `gpuDlls` |
| `dspqueue_read failed: 0x72` | The NPU stopped. It often stays unusable until Windows restarts |
| `the context is too long for the NPU's address window` | Use a smaller `--ctx`. The CPU reads instead |
| `... has weights in nvfp4, a format that TriDrake does not support` | See [MODELS.md](MODELS.md) for those it does |
| `weights and cache would take ... GB, more than NPU and GPU can use here` | The model file is too large for them, or `--ctx` is. The CPU reads instead |
| `this server cannot see pictures` | No `mmproj` in `tridrake.local.json`, or no `--mmproj` |
| `... is not the picture encoder of Qwen4-35B-A3B` | The encoder of another model |
| `... GiB of memory are free, ... are needed` | Close other programs or use a smaller `--ctx` |
