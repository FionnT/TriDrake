# Model files

TriDrake runs one model, Qwen4-35B-A3B, but not only from one file. It takes GGUF files in any of ggml's number formats, whole or in several parts. Give it the first part (`...-00001-of-0000N.gguf`); the others must lie next to it. `tridrake --model <file>` or `model` in `tridrake.local.json` chooses the file.

## Which one to take

**We recommend [Tiiny's Q4_0-QAT version](https://huggingface.co/Tiiny/Qwen4-35B-A3B-Q4_0-QAT-GGUF),** the file `Qwen4-35B-A3B-Q4_0-QAT-Pure-Q4_0.gguf`. It is 42 GB to download: 20 GB for the memory, and a table that is read from the SSD. It takes about 6 GB less memory than the version that TriDrake was built with, writes about a third faster, and in the quiet mode it leaves room for twice as many layers on the NPU. What it loses is small: it predicts ordinary text a little worse, and in the tests below it is level. With thinking switched on it is not faster in the end, because it thinks a little longer. Whoever has Unsloth's version already need not change.

## Two files compared

Measured on one laptop on 24 and 25 December, NPU and GPU reading, the CPU writing, by turns:

| | [Unsloth UD-Q4_K_XL](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) | [Tiiny Q4_0-QAT](https://huggingface.co/Tiiny/Qwen4-35B-A3B-Q4_0-QAT-GGUF) |
|---|---:|---:|
| Writing without drafts, four short prompts | 35 tokens/s | 46 tokens/s |
| Writing with drafts, the same prompts | 44–69, on average 55 tokens/s | 59–85, on average 74 tokens/s |
| Reading 3,300 / 32,900 tokens | 3.7 / 28 s | 3.5 / 27–30 s |
| Memory for the weights | 24 GiB | 18.4 GiB |
| Perplexity over 126,000 tokens (llama.cpp) | 2.833 | 2.924, 3.2% higher |
| Hidden codes in 33,000 and 130,000 tokens (llama.cpp) | all found | all found |
| Tool calls / longer programs traced by hand (llama.cpp) | 46 of 48 / 69 of 120 | 45 of 48 / 67 of 120 |
| 64 questions with exact answers, thinking switched on | 63 right, 590 s, 37,237 tokens | 62 right, 576 s, 41,246 tokens |
| Perplexity after NPU and GPU have read 12,000 tokens, against the CPU | -0.73 ± 0.74%, 1,152 tokens | -0.11 ± 0.73%, 1,024 tokens |

**A third one, in 3 bits, for less memory:** [ISTA's `GSQ-RCO-Q3_K`](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF), measured on 25 December. Its first file is 16.6 GB; the second, the table of embeddings, is 41 GB there, and Unsloth's of 11.5 GB works in its place under the same name.

| | Tiiny, 4 bits | ISTA, 3 bits |
|---|---:|---:|
| Memory for the weights | 19.7 GB | 16.7 GB |
| Reading 32,900 tokens when the GPU writes | 850 tokens/s, 19 layers on the NPU | 1,075 tokens/s, 27 layers |
| Writing after that, on the GPU | 58 tokens/s | 57 tokens/s |
| 64 questions with exact answers, thinking switched on | 62 right, 576 s | 62 right, 618 s |
| Tool calls / small tasks (llama.cpp) | 45 of 48 / 36 of 36 | 44 of 48 / 36 of 36 |
| Perplexity over 126,000 tokens (llama.cpp) | 2.924 | 2.960, 1.2% higher; 4.5% above Unsloth's |

So for `--mode quiet` it is the better choice on 48 GB: all layers that the NPU reads best fit next to the GPU's.

Tiiny trained the model for 4 bits, attention and output head included; most other versions keep those in 8 bits, which is nearly half of what is read for each token. The draft model was made for the original and fits both.

## Pictures

The model sees pictures through an encoder, which has a file of its own ("mmproj"). Without it TriDrake works as before, only for text. `--mmproj <file>` or `mmproj` in `tridrake.local.json` names it. Tested with `mmproj-Qwen4-35B-A3B-Q4_0-QAT-Q8_0.gguf` (586 MiB) from [Tiiny's page](https://huggingface.co/Tiiny/Qwen4-35B-A3B-Q4_0-QAT-GGUF), which goes with Unsloth's model file too. Files in F16, BF16 or F32 should also work, but have not been tried.

It is loaded with the first picture, takes 0.6 GB, and up to 0.3 GB more while it works. The GPU computes it, with `--npu` the NPU, with `--cpu` the CPU. Until they are ready, and with contexts so long that their memory has no room for it, the CPU does.

| Encoding, on the same laptop | GPU | NPU | CPU |
|---|---:|---:|---:|
| 640 x 480 pixels, 300 tokens | 0.5 s | 1.2 s | 1.4 s |
| 900 x 600 pixels, 532 tokens | 1.2 s | 2.1 s | 3.0 s |
| 1920 x 1080 pixels, 2,040 tokens | 4.1 s | 9.8 s | 23 s |

**Accuracy.** Compared with llama.cpp on five pictures: the pixels that reach the encoder are the same (JPEG files are unpacked by Windows and differ a little), and the vectors differ by 1 to 3% on the CPU and 4 to 8% on GPU and NPU, a few of them by much more. So does our encoder from itself, when the pixels change by a hundred-thousandth: this is rounding. The model's answers about these pictures were right on every processor.

Videos do not work yet.

## Formats

The processors compute with a few formats only. What a file has in another one is converted when it is loaded ([formats.h](../src/model/formats.h)), and nothing is written to the disk. `scripts\lab.ps1 formats -MinRam 4 -Model <file>` lists what a file holds and what becomes of it.

| Weights | Formats the processors use | Others become |
|---|---|---|
| Experts | Tiles of 2, 3, 4, 5, 6 or 8 bits, one copy for CPU, NPU and GPU | See the next table |
| Attention, DeltaNet, shared expert, output head | Q8_0; Q4_0 and Q4_1 (tiles of 4 bits on NPU and GPU, for Q4_0 without a minimum); the head also Q6_K | Q4_K exactly Q4_1; Q5_0 and MXFP4 exactly Q8_0; all others Q8_0, with an error of at most 0.6% |
| Hyper-connections | Q8_0 | Q8_0 |
| Index of the attention, n-gram layer | BF16 | BF16 |
| Tables of token and n-gram embeddings | Any | They are read row by row |

| Experts in the file | Tiles | Exact |
|---|---|---|
| Q2_K | 2 bits, 10.6 GB for the whole model | yes |
| Q3_K, Q2_0, Q1_0, TQ1_0, TQ2_0 | 3 bits, 16.1 GB | yes |
| Q4_0 | 4 bits without a minimum, 18.1 GB | yes |
| Q4_1, Q4_K, IQ3_S | 4 bits, 20.1 GB | yes |
| Q5_0, Q5_1, Q5_K, MXFP4 | 5 bits, 24.2 GB | yes |
| Q6_K | 6 bits, 28.2 GB | yes |
| Q8_0 | 8 bits, 34.2 GB | yes |
| IQ4_NL, IQ4_XS | 6 bits | rounded a little |
| IQ3_XXS | 4 bits | all but the largest values, which become 3% smaller |
| IQ2, IQ1 | 4 bits | rounded a little |
| F16, BF16, F32 | 8 bits | rounded a little |

**Which small files save memory.** Not the name of a file counts but what its experts are in, and the IQ formats, which most small files use, have no small tiles: IQ2 and IQ3 take 4 bits, IQ4_NL and IQ4_XS 6, MXFP4 5. Read from the files' headers on 25 December: ISTA's `GSQ-RCO-Q3_K` and `GSQ-RCO-Q3_K_XXS` are almost entirely Q3_K and Q2_K and fit as they are. Unsloth's `UD-Q3_K_XL` and `UD-Q2_K_XL` hold IQ3 and IQ4_XS, so with TriDrake they need as much memory as a file of 4 bits. `scripts\lab.ps1 formats` tells it for any file.

**Not supported:** NVFP4 and FP8 files. These formats do not suit these processors, and there are no plans for them. TriDrake refuses such files.

**Size.** NPU and GPU together can use about 29 GB for weights and cache, the NPU alone about 32 GB. With a file that needs more, or on a computer with less memory, the NPU still reads but [the CPU computes the experts](NPU.md#the-experts-on-the-cpu-for-computers-with-32-gb-m); TriDrake says so when it starts. If all experts are in Q4_K, Q5_K and Q6_K, `--cpu` uses the file as it lies on the disk, otherwise it makes the tiles in memory first.

**Speed of loading.** A file whose formats all fit is used directly. Converting takes about a second otherwise; the experts are copied to NPU and GPU memory in any case.
