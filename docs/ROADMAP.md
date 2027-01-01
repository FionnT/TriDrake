# Roadmap

The goal: Qwen4-35B-A3B on this family of chips with contexts up to 512K tokens, using CPU, GPU and NPU where each helps. This page says what works, what is known to be missing, and what may come next. There are no dates. [DESIGN.md](../DESIGN.md) has the reasons and measurements. As there, [M] is measured and [E] estimated.

## Works today

- **Reading** on NPU and GPU together, or on one of them alone ([NPU.md](NPU.md), [GPU.md](GPU.md))
- **Writing** on the GPU (`--mode quiet`) or on the CPU (`--mode long-context`), with a draft model and with guesses copied from the text. The [README](../README.md#speed) has the speeds
- **Contexts up to 512K.** After reading, no loss of accuracy was found up to 261,000 tokens ([NPU.md](NPU.md#accuracy-up-to-261000-tokens-m))
- **A local server** for the OpenAI and Anthropic APIs, with tool calls, pictures and prescribed JSON. It keeps several conversations in memory ([SERVER.md](SERVER.md))
- **A chat page** in the browser, with web search if you turn it on
- **Pictures** in the server, the chat page and the terminal ([MODELS.md](MODELS.md#pictures))
- **Saved conversations,** which the CPU, the NPU and the GPU can go on with
- **Several versions of the model,** from 2 to 8 bits ([MODELS.md](MODELS.md))
- **A self-test,** `tridrake --check`
- **Models that do not fit in what NPU and GPU may use,** on a 32 GB laptop: `--stream` reads the first two layers on the CPU and the other 38 on the NPU, shifting the layers between them into the NPU's memory as it goes, at 4.5 to 5 times the CPU alone and +1 to +3 % perplexity ([STREAM.md](STREAM.md))

## Known problems

- **Tested on two laptops of the same model only,** with a Snapdragon X2 Elite Extreme X2E-94-100 and 48 GB. On battery it is slower; how much has not been measured.
- **Memory that NPU and GPU share counts twice** towards Windows' limit. In the quiet mode the NPU therefore usually gets 19 instead of 27 layers, and reading is slower. A limit of 38 GiB would be enough for all 27 [E].
- **A stuck NPU needs a restart of Windows.** It can happen if TriDrake's second process is ended by force ([ARCHITECTURE.md](ARCHITECTURE.md#two-processes)). TriDrake then goes on without the NPU.
- **Windows crashed once during development,** ten seconds after a start, with stop code 0x4E. The crash report shows a Windows call that brings pages of a file into memory ahead of time. TriDrake no longer uses it. In 60 starts in a row after that, and in all tests since, it has not happened again. That makes it likely, not certain, that this call was involved.
- **The split (`--npu-cpu`) gives wrong numbers on some Q4_0 files.** On Huihui's Q4_0, whose `hc_*` weights are Q4_0 and whose `per_layer_token_embd` is small, perplexity comes out 46.7 % above the CPU's, and the first mixin of layer 0 is already 31.47 against 23.86. On Tiiny's file, which has those weights as BF16, the same code gives -0.10 %. Not yet understood; the streaming reader does not have the problem because it never builds a one-layer graph that starts from the embedding ([STREAM.md](STREAM.md))
- **Little free graphics memory makes pictures slow.** If other programs take a little more of it than usual, the CPU encodes the picture: 27 instead of 4.5 s for a screenshot [M].
- **Windows may warn about the program,** because it has no paid signature.

## Next

- **Snapdragon X2 Elite with 64 GB.** The code adapts to the cores and the memory that Windows reports, but nobody has tried it there. Reports from `tridrake --check` will show what has to change; the best share of the layers may be another one on the smaller GPU (`--npu-layers`).
- **Faster writing,** 80 to 90 tokens/s, without the laptop slowing down from heat.
- **More layers for the NPU in the quiet mode,** if Windows or the driver stops counting shared memory twice.
- **A faster start.** Most of the wait is the driver taking over the memory.
- **Pictures:** faster encoding, and room for the encoder when graphics memory is short.
- **Measurements on battery.**

## Ideas for later

- **Less memory on laptops with 32 GB,** for contexts above 128K: some matrices are still there twice, about 1 GB. 16 and 24 GB are too little for this model.
- **Laptops with 32 GB.** With 3 bits the model would take about 16 GB [E], and NPU and GPU may use about as much there. It would be tight, and its accuracy has to be tested first. 16 and 24 GB are too little for this model. The Q4_0 model already runs there now, at 610 to 688 tokens/s for reading, by shifting layers in ([STREAM.md](STREAM.md)).
- **NPU and GPU together above 262,144 tokens** in the long-context mode, and accuracy checks beyond 261,000.
- **The cache on the SSD** after reading, for contexts up to 1M tokens or to free memory ([DESIGN §4.8](../DESIGN.md)).
- **CPU and GPU sharing each step of writing,** and efficiency cores that help the CPU.
- **More formats without extra memory:** IQ4_NL, IQ4_XS and MXFP4.
- **Other systems,** such as Linux. [ARCHITECTURE.md](ARCHITECTURE.md#porting-to-another-system) says what a port has to replace.

## Not planned

- **NVFP4 and FP8:** they do not suit these processors.
- **Other models and other kinds of chips.** The dimensions of this model are fixed in the code.
- **Sound.**
