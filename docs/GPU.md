# Reading on the GPU

The GPU reads prompts [together with the NPU](#together-with-the-npu); that is how TriDrake starts. It can also [write](#writing), alone or [with the NPU helping to read](#reading-with-the-npu-writing-on-the-gpu), or read alone, `scripts\tridrake.ps1 --gpu`, also with `--serve`: at about half the NPU's speed, but ready sooner and without signed libraries. [M] = measured on one laptop on 23 December 2026, driver 32.0.187.1; [E] = estimate.

## Results [M]

Measured before [one core stayed awake](#the-memorys-clock). Since then both read 16 to 28% faster; the GPU now takes 32,900 tokens at 410 to 431 tokens/s.

| | GPU | NPU |
|---|---:|---:|
| Ready to read after the start | 17 s | 60 s |
| Reading 1,537 tokens | 360 tokens/s | 803 |
| 4,096 tokens | 402 | – |
| 32,500 tokens | 374 on average, 359 in the last half | 590–660 |
| 65,000 tokens | 337 on average, 309 at the end | about 700 |
| 130,500 tokens | 317 on average, 276 at the end | 679 |
| Message of 100 / 400 tokens after 16,000 | 0.63 / 1.28 s | 0.53 / 1.11 s |
| Working memory at 32K / 128K of text | 0.11 / 0.22 GiB | about 0.5 GiB |

**Accuracy: no loss found.** The next 384 tokens were scored after a GPU read and after a CPU read, at nine lengths from 36,864 to 130,500 tokens and at four up to 32,500:

| Change of perplexity against the CPU read | 4K to 32.5K, 1,536 tokens | 36K to 130K, 3,456 tokens |
|---|---:|---:|
| GPU reads, CPU scores | -0.35 ± 0.82% | -0.71 ± 0.61% |
| GPU reads and scores | +0.05 ± 0.87% | -0.72 ± 0.54% |

- **Limits:** three texts of one kind (documentation). Contexts above 128K are not tested on the GPU.
- **Single layers** are closer to the CPU engine's result than on the NPU: the attention output of layer 3 is off by 1.1% instead of 4.2%.
- **Hand-over, saved conversations, a failing reader, clients that leave:** the same checks as for the NPU pass (`test.ps1 -Gpu`, and with `-Server` the server as well).

## Together with the NPU

The NPU computes layers 0 to 26 and the GPU layers 27 to 39 and the output. While the GPU works on one batch, the NPU is already at the next. Each has only its own layers in memory.

| Reading [M] | NPU and GPU | NPU alone, same day | |
|---|---:|---:|---:|
| 3,300 tokens | 908 tokens/s | 852 | 1.07 times |
| 32,900 | 1,205 | 886 | 1.36 times |
| 65,500 | 1,106 | – | |
| 130,100 | 997 | – | |
| *Before the [awake core](#the-memorys-clock):* 65,000 | 933 | 663 | 1.41 times |
| 130,500 | 840 and 857 | 624 and 605 | 1.35 and 1.42 times |
| 4,500 | 5.2 s | 5.7 s | |
| 3,000 | 3.9 s | 3.7 s | |
| 1,537 | 2.5 s | 1.9 s | |
| 300 | 0.73 s | 0.69 s | |

- **Short texts read slower,** because a text of one batch passes through both in turn. Smaller batches would let them overlap, but gain at most 5%, and only around 2,000 tokens. It costs up to 0.6 s, against 10 s saved at 32,900 tokens and about a minute at 130,500, so the pair is the default. `--npu` leaves the GPU out.
- **Without the GPU** the NPU reads alone: if our library is missing, if it finds no Adreno GPU, or if there is no room for its layers. TriDrake says so when it starts.
- **The split.** A layer takes the GPU 1.9 to 2.2 times as long as the NPU, at every length. With 27 layers on the NPU both need the same time within 7%. 28 layers were 2% slower over 30,720 tokens and 12% faster over 130,048, but in that run the GPU was faster per layer as well, so it may be chance. `TRIDRAKE_SPLIT` changes it.
- **They hold each other up little.** Over 6,144 tokens the NPU needed 5% more time side by side than taking turns, the GPU 13% more. The logits were the same to the bit.
- **Accuracy: no loss found.** The next 384 tokens after 32,500, 65,000 and 130,500 tokens, 1,152 in all: perplexity -0.73 ± 0.74% against a CPU read, and -0.56 ± 0.86% when NPU and GPU also do the scoring. At eight lengths from 147,456 to 261,000 tokens, 3,072 in all: -0.05 ± 0.41% and -0.23 ± 0.49% ([NPU.md](NPU.md#accuracy-up-to-261000-tokens-m)).
- **Ready after 55 s,** like the NPU alone.
- **Limits:** contexts up to 262,144 tokens, because of the [memory limit below](#memory-shared-with-the-npu). Longer ones are read by the NPU alone if the CPU writes; if the GPU writes, [both read](#reading-with-the-npu-writing-on-the-gpu). 261,000 tokens were read in a context of that size.

## How it works

- **The same layers as on the NPU.** `LayerGraph` in `src/accel` builds them for both. The GPU needs none of the NPU's extra steps: every batch of 512 tokens is one graph, at any length.
- **One copy of experts and cache.** The weights lie in memory that GPU and CPU both see (OpenCL shared virtual memory). The experts are stored as the NPU's 32x32 tiles, from which the CPU engine and the GPU both compute. It made no measurable difference to the GPU whether weights lie in shared or in its own memory.
- **The 8-bit cache is read directly.** 512 queries over 131,072 cached tokens take 33.2 ms per layer, against 31.3 from a 16-bit cache, with the same error.
- **Working memory is taken at the start,** for the largest batch that can come. The mask grows with the text, and growing the memory with it cost 50 to 90 ms in almost every batch.
- **Qualcomm's ready-made GPU programs** (`adreno-opencl-kernels.dll`) are not used. llama.cpp loads them for products with quantized weights and for attention, and both are done by our own programs. With and without that file the results were the same in every digit, and the speed too: 384 to 407 tokens/s against 387 to 407 on the GPU, 1,068 against 1,035 together with the NPU [M].
- **Batches of 1,024** read 0 to 6% faster and need twice the working memory. So 512 stays; `TRIDRAKE_GPU_BATCH` changes it.
- **ggml's OpenCL library with our changes** does the work ([llama-gpu-long.patch](../third_party/patches/llama-gpu-long.patch)). TriDrake loads `ggml-opencl.dll` itself and stops with a clear message if the changes are missing.

## Long texts

Unchanged, llama.cpp's GPU code read 288 tokens/s in the first 8K tokens and 106 in the fourth [M]. The reasons and what we changed:

- **Attention over picked blocks.** A query of the 10 sparse layers needs about 2,050 earlier tokens, but the GPU computed all and masked the rest. llama.cpp has an attention for this GPU that works in on-chip memory, off by default. Ours builds on it and visits only the blocks that a group of 32 queries picked. One layer, 512 queries, 128K in the cache: 714 ms by default, 136 in on-chip memory, 32 with picks.
- **Scoring of the blocks.** llama.cpp's fast version needs 32 or more scoring heads, Qwen4 has 4 and got a slow fallback. In ours, eight tokens share every key that is read: 327 to 33 ms at 128K.
- **8-bit weights with few rows,** such as the 260 of the hyper-connections, missed the fast path. They are now multiplied with 8-bit activations.

## Weights as tiles

The GPU programs for Q4_K, Q5_K, Q6_K and Q8_0 tiles read at least as fast as from llama.cpp's own layout, 362 against 333 tokens/s over 65,000 tokens. Every token of two texts was scored, 33,792 in all: +0.17 ± 0.15% perplexity against llama.cpp's layout [M]. The usual samples of a few hundred tokens are too small to judge a change of 1 or 2%.

**4 bits without a minimum.** A tile of Q4_K has a scale and a minimum for every row, 640 bytes for 1,024 weights. Files in Q4_0, such as Tiiny's, have no minimum: it is always -8 times the scale. Since 27 December their tiles leave it out, as the NPU's library does for this format, and take 576 bytes. That is exact, and it saves a tenth of the memory and of the reading, for all three processors. The whole of Tiiny's model takes 18.4 instead of 20.4 GiB.

- **Pairs.** The GPU fetches lines of 128 bytes, and every second tile of 576 bytes begins in the middle of one. So weights that only the GPU and the CPU read lie in pairs of tiles: the numbers of both, then the scales of both (`pair_up` in `src/math/tiles.h`). The NPU knows only the plain form, so layers that it may borrow keep that.
- **If a file mixes Q4_0 and Q4_1** outside the experts, all of those matrices keep a minimum, because the GPU's programs take one form.
- **If a file mixes 4 and 8 bits** outside the experts, matrices that one of the writer's programs takes together all get 8 bits. The small `ssm_beta_alpha` is an exception since 31 December: it has a program of its own if it has 8 bits and `attn_qkv_gate`, 200 times larger, has 4. With HexaDragon RSI-80 a pass of four tokens takes 41.0 instead of 43.4 ms and a pass of one 28.9 instead of 31.2, with the same accuracy, and `--check` reads 748 instead of 678 tokens/s, because the NPU has room for 15 layers instead of 13 [M]. Files with only one of the two formats run the same programs as before.
- **For whoever changes `gemm_tiles.cl`:** choosing a row's scale with `?:` instead of `select()` made the product 1.4 times as long, with the same result.

| Tiiny's model, former tiles and new ones by turns [M] | Former | New |
|---|---:|---:|
| Reading 32,900 tokens, NPU 27 layers and GPU 13 | 1,246 tokens/s | **1,297** |
| The same when the GPU writes too | 718, 13 layers on the NPU | **822, 19 layers** |
| Writing on the GPU: a pass of 1 / 4 / 7 tokens, median | 24.5 / 35.1 / 46.0 ms | **23.2 / 33.1 / 43.7** |
| Writing on the GPU, 12 questions, mean of each run | 73.7, 74.5 tokens/s | **75.1, 75.3, 76.1, 76.0** |
| Writing on the CPU, time per pass, one text | 38.1 ms | **36.3** |

Accuracy over 16,384 tokens of four texts, GPU writing in passes of seven: +0.00 ± 0.17% perplexity against llama.cpp, +0.11 ± 0.19% against the CPU engine [M]. A token's scores are still the same to the bit in passes of one to seven.

## Writing

`--mode quiet`, or `--write-gpu`, its older name, lets the GPU write. With drafts it is faster than the CPU engine on average (78 against 69 tokens/s over 12 questions with greedy choice on 27 December, 75 against 65 at the default temperature on 29 December [M]), for less than half the power. It is an option because the GPU then needs all layers for itself, which leaves room for [only some on the NPU](#reading-with-the-npu-writing-on-the-gpu), and long texts take longer to read.

| Writing 256 tokens with drafts, each side in a run of its own [M] | CPU | GPU | Time per pass: CPU | GPU |
|---|---:|---:|---:|---:|
| A shell script | 57.9 tokens/s | 63.6 | 55 ms | 50 ms |
| An email | 46.7 | 45.1 | 46 | 44 |
| A plan | 40.9 | 42.0 | 47 | 46 |
| A database query | 59.4 | 72.1 | 59 | 53 |
| After 32,900 tokens of documentation | 47.7 | 56.1 | 53 | 53 |

One token at a time the CPU stays ahead: 31 to 33 tokens/s against 26 to 30. Part of the difference with drafts is chance: tokens per second also depend on how many guesses happen to be right, and the two write slightly different texts. The time per pass does not, and there they are level within a few percent. An extra token costs the GPU about 4 ms and the CPU about 6, which is why the GPU catches up only with drafts.

| The same runs [M] | CPU | GPU |
|---|---:|---:|
| Whole laptop | 93 to 103 W | 43 to 47 W |
| Its CPU | 50 to 58 W | 4 to 5 W |
| Hottest sensor | 82 to 88 °C | 60 to 61 °C |
| Energy per token, whole laptop | 1.7 to 2.3 J | 0.7 to 1.2 J |

- **Compare in separate runs.** The first comparisons let the CPU write first and the GPU right after it, in one process. The GPU then looked 15 to 25% faster than it was on its own, because [the memory's clock](#the-memorys-clock) was still high. The numbers above do not have this error.
- **Memory is the limit for both.** A step reads 3.1 GB of weights for one token. Further tokens need further experts, but they share many: four tokens use 20 different experts per layer on average, not 32. Each is read once for all of them.
- **Why a graph of ggml operators is slow here.** The one that reads prompts needs 3,400 GPU programs per step, and its matrix products are made for hundreds of tokens: 54 ms for one token, 160 for four. Ours needs about 650 programs, each a whole piece of a layer: 35 and 47 ms.
- **Wrong guesses cost nothing extra.** The recurrent layers keep one state, so a step leaves it alone and keeps its updates apart. A later step applies those of the tokens that were right, eight tokens at a time, while it reads the state anyway.
- **The draft model runs on the GPU too:** 4 ms, with the same guesses as on the CPU.
- **Rows of the n-gram table** come from the SSD. Those of the next token are fetched while the GPU drafts, those of the guesses while it computes layer 0.
- **Drafts do not change the text.** A token's scores are the same to the bit however many tokens share its step, since 26 December ([how](#the-same-result-at-every-width)). The CPU may still choose another word where two are almost equally likely, because the two round differently. That makes the text different, not worse: [no difference in perplexity](#profiling-the-4-bit-writer-on-26-december) over 16,384 tokens.
- **Back to the CPU after every answer.** The engine gets the state, so short messages, saving and other conversations work as always. State to the CPU and back again gives the same bits. If the GPU fails in the middle of an answer, the engine reads the answer so far by itself and goes on.
- **How many guesses:** up to six, and none once their joint probability falls below 30%. The CPU stays at four and 40%: there a further guess costs 6 to 7 ms, here 3 to 4. Replayed on 4,198 recorded positions with the GPU's times, this gives 70.5 tokens/s against 68.8 with the CPU's rule [E]; measured, 74.1 against 69.4 [M].
- **What did not help:** recording a whole step and starting it with one call (`cl_qcom_recordable_queues`), and asking the driver for high clocks (`cl_qcom_perf_hint`; it accepts and nothing changes).
- **Limits:** tested up to 63,000 tokens of text. The first start after an update of the driver or of TriDrake takes 9 to 10 s longer, because the programs are [compiled then](#passes-of-up-to-seven-tokens).

**For whoever changes the GPU programs.** The compiler's choices matter more than the number of operations. A program that needs more registers than there are gets slower by leaps, so:

- keep loops over tiles as loops, and load 8-bit inputs where they are used;
- compute two words of a row at a time, not all eight;
- use groups of 128 lanes where only 64 groups are needed, so that enough of them run side by side to hide how long memory takes;
- add up results over the lanes through local memory, not with one reduction per number;
- keep running sums for several tokens in local memory too, not in registers, at the latest from six tokens on. The four-bit shared expert is the one exception found;
- in a small test, keep a core awake as the engine does. Otherwise the memory drops to half its speed at times, and the times mean nothing;
- let a program that is the same for every step size exist once: one of the compiler's variants was three times slower.

`Programs::watch()` records the GPU's own time for every program.

The code is `src/gpu/writer.cl` (the GPU programs), `steps` (the model), `drafts` (the draft model) and `writer` (the connection to the engine).

### Profiling the 4-bit writer on 26 December

On the X2E-94-100 with 48 GB, Tiiny Q4_0-QAT and DFlash2, the first three rows of a verification pass cost about the same in the DeltaNet input projection. The fourth almost doubled its time. The multiplication reads the same weights at every width. The change tested here assigns eight lanes to each token for the final sum. For the causal convolution each group uses the three preceding rows and its own row. The old rows come from the ring and the new ones from local memory. This keeps the summation order for each token. The attention input projection can also distribute its final sums across tokens.

| GPU time in ms per pass [M] | Original | DeltaNet change | Both projections |
|---|---:|---:|---:|
| DeltaNet input, four rows | 7.97 | 4.05 | 3.99 |
| DeltaNet input, five rows | 8.94 | 4.11 | 4.07 |
| Attention input, five rows | 2.86 | 2.88 | 1.56 |
| All GPU kernels, five rows | 49.11 | 44.21 | 42.29 |

Each column comes from a separate OpenCL event trace of 96 generated tokens each on bash, plan and SQL. Of 109 passes, 10 had four rows and 47 had five. The last row sums event durations including drafting. Profiling changes queue timing, so only separate runs with event recording off count toward decode speed. In the last trace, the routed expert projections together still took 16.11 ms of the 42.29 ms for five rows [M].

**Five guesses.** A separate build allowed the anchor plus five guesses at the usual 40% cutoff. The expert down projection jumped from 5.72 ms at five rows to 24.32 ms at six. Distributing the last sum across tokens took 24.53 ms. Loading the expert slot and scale closer to their use took 24.77 ms. Each trace included 35 six-row passes [M]. The six-row path was dropped after profiling. It has no validated end-to-end speed or accuracy result.

The cause is known since: too many registers. The loop over the experts keeps a running sum per token, and with six tokens the compiler moves part of them into slow memory. With the sums in local memory the program takes 5.8 ms at six rows and 6.4 at seven, with the same bits, measured on random weights without the model [M]. In the engine since the night of 26 December, for all formats, together with [passes of up to seven tokens](#passes-of-up-to-seven-tokens).

**In the engine** since the evening of 26 December, without an option. It concerns four-bit DeltaNet inputs at four and five rows and four-bit attention inputs at five rows. Other widths and the prefill graph keep their original algorithm. The measurements below switched it on by itself, with `TRIDRAKE_GPU_PARALLEL_SUMS=1`, which no longer exists. Independently, the one-row recurrent kernel got 96 floats of local scratch because its output stage uses slots 64 through 95. It had allocated 64.

The first series used the GPU reader and writer, a 36,864-token context, and the 12 README questions with 256 generated tokens each. The means below weight each question equally. Pooled speed divides 3,072 tokens by total generation time. CPU cores are process CPU time divided by wall time during GPU writing. The CPU and laptop power columns are averages of the 12 system counter readings during generation, including other processes.

| First series [M] | Mean t/s | Pooled t/s | Verification ms/pass | CPU cores | CPU W | Laptop W |
|---|---:|---:|---:|---:|---:|---:|
| Original, instrumented | 60.1 | 58.5 | 37.60 | 1.11 | 3.75 | 41.67 |
| DeltaNet only | 64.0 | 61.7 | 35.54 | 1.12 | 3.77 | 41.74 |
| Both projections | 64.5 | 61.8 | 35.06 | 1.11 | 3.61 | 41.79 |
| Both with the scratch fix | 64.8 | 62.0 | 35.19 | 1.11 | 3.88 | 42.91 |
| Both with the fix and `TRIDRAKE_AWAKE=0` | 51.5 | 49.9 | 42.64 | 0.30 | 0.92 | 34.33 |

The first uninstrumented control averaged 60.0 t/s [M]. The order was control, DeltaNet, instrumented control, both, both with the scratch fix, then the spin wait disabled. The differences between 64.0 and 64.8 are too small to attribute separately from clock variation. The prompt scheduler used the CPU for 586 of 854 prompt tokens. Decode measurements exclude that work. There was no NPU in this test.

**Repeat with the final switch.** A second pair with the scratch fix in both runs measured 60.35 → 64.55 t/s on average (+6.95%), or 58.53 → 62.34 t/s pooled [M]. Verification took 37.93 → 34.94 ms per pass. Process CPU use was 1.10 → 1.15 core equivalents. Eleven questions improved. C++, JSON and SQL reached 84.5, 88.1 and 81.8 t/s, while translation reached 50.3 [M]. Whole-laptop power differed substantially between these runs, so use the first series for the power comparison. Going from 64.55 to 75–80 t/s on average would require another 16–24% [E].

**Accuracy.** Against the unmodified GPU, the combined change reproduced 3,072 of 3,072 generated IDs in 1,259 passes, and all five checksums over logits when scoring the same 255 tokens after 2,048 tokens of documentation. The first 25 of 40 generated tokens there agreed with the CPU. The state round trip and simulated failure recovery both had zero logit difference [M].

| Documentation, 255 scores [M] | CPU | GPU one row | Two | Three | Four | Five |
|---|---:|---:|---:|---:|---:|---:|
| Perplexity | 2.8638 | 2.9400 | 2.9828 | 2.9054 | 2.9187 | 2.9001 |

These differences are chance. Any change of rounding moves the score of a single token by about 0.2, so 255 tokens leave an error bar of 1 to 2%. Over 16,384 tokens of four texts, in passes of four, nothing is left of them:

| Change of perplexity, 16,384 tokens [M] | GPU writes | GPU writes, [independent of the width](#the-same-result-at-every-width) |
|---|---:|---:|
| Against the CPU engine | -0.07 ± 0.19% | +0.12 ± 0.18% |
| Against llama.cpp | -0.18 ± 0.18% | +0.02 ± 0.18% |
| For comparison: the CPU engine against llama.cpp | -0.11 ± 0.19% | |

Of the 64 pieces of 255 tokens in this text, 25 were off by more than 1% and 11 by more than 2%, in both directions. Judge accuracy by thousands of tokens. Layer by layer, with the CPU's own input for each half of each layer, the GPU's contribution differs by 0.5% in the mixers and 1.7% in the experts (medians), no more than the CPU engine's from llama.cpp's. The first difference appears in layer 0, and none of the layers stands out [M].

### Passes of up to seven tokens

In the engine since the night of 26 December. The 12 questions of the README, 256 tokens each, GPU reading and writing, the version before and this one by turns, two runs each [M]:

| | Tiiny Q4_0-QAT before | now | UD-Q4_K_XL before | now |
|---|---:|---:|---:|---:|
| Mean tokens/s | 64.6 | **74.1** | 53.4 | **59.2** |
| All tokens in all the time | 62.0 | **70.1** | 51.3 | **55.6** |
| Tokens per pass | 2.44 | 2.72 | 2.44 | 2.67 |
| Drafting, ms per pass | 4.3 | 3.4 | 4.4 | 3.6 |
| Whole laptop | 41.5 W, 0.68 J per token | 43.6 W, 0.64 J | 40.2 W, 0.80 J | 42.1 W, 0.77 J |

Accuracy over 16,384 tokens in passes of seven: the GPU's perplexity differs from the CPU engine's by +0.03 ± 0.19% (Tiiny) and +0.04 ± 0.18% (UD-Q4_K_XL), from llama.cpp's by -0.08 ± 0.18% (Tiiny) [M]. With the new programs and the former rule of four guesses at 40% Tiiny wrote 69.4 tokens/s, with the same 12 texts to the word [M]; in that run the SSD held up one question.

**Compiled once.** The driver compiles one program at a time, 8.8 s for all seven widths with Tiiny's formats and 9.8 s with UD-Q4_K_XL's, however many threads ask [M]. So the compiled programs are kept in a file of 4 MB, `%LOCALAPPDATA%\TriDrake\gpu-programs`, and the next start reads them in 0.01 to 0.03 s [M]. With Tiiny's model the GPU was ready 8.3 s after the program started, against 20.1 s when it had to compile, and wrote the same words [M]. A file belongs to one driver version, one text of the programs and one set of options, and carries a checksum. After an update, or if it is damaged, the programs are simply compiled again. The folder may be deleted at any time; `TRIDRAKE_PROGRAMS` names another one, and `0` keeps nothing. (`src/gpu/compiled.h`)

What the single changes save, measured with small programs on random weights:

| Change | Less per pass at 1 / 3 / 5 tokens [M] |
|---|---:|
| The gates of the hyper-connections share their work by rows, not by tokens | 0.6 / 0.6 / 0.5 ms |
| The shared expert's first half moved into the big program of the experts | 0.6 / 0.5 / 0.7 ms |
| The recurrence reads each row of its matrices once, not twice, and finds what it needs of earlier tokens side by side in memory | 0 / 0.3 / 0.9 ms |
| Drafting: 79 programs instead of 103 | 0.2 ms |
| The vectors of all words are read into Windows' file cache at the start (540 MB, 0.2 s) | 1.3 ms, while words are new |

- **Seven tokens in a pass** need programs that keep their sums in local memory (see above). With them no program jumps at six or seven tokens, in any of the formats of the three models that were tried here.
- **Results:** for four-bit weights the experts, gates and routing give the same bits as before. The recurrence, and experts in other formats, differ from before by rounding (2e-7). None of them depends on the width.
- **The vectors of words** were the surprise. They come from the model file one at a time, and one that had to come from the SSD took about 1 ms, while the GPU waited. The first time through six questions drafting spent 1.04 ms per pass on them, the second time 0.001 [M].
- **More than expected:** the replay of recorded guesses had promised 70.5 tokens/s for Tiiny.

### Where a pass spends its time, 27 December

12 questions of 256 tokens, GPU reading and writing, one efficiency core awake; 1,128 passes, former tiles [M]:

| Tokens in the pass | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Different experts per layer | 8.0 | 12.1 | 15.7 | 19.1 | 22.8 | 25.3 | 29.5 |
| Median, ms | 24.7 | 28.8 | 31.8 | 35.2 | 38.8 | 42.2 | 46.5 |
| Slowest tenth begins at, ms | 26.1 | 30.0 | 33.2 | 37.4 | 41.0 | 45.1 | 50.4 |

No width stands out, and there are no unusually slow passes. By the programs' own clocks the GPU works 97% of the span between the first and the last program. The big programs read their weights at 90 to 125 GB/s. So memory is the limit, and fewer bytes are what helps. That is why the tiles became smaller.

Two smaller changes came with them:

- **The router in 16 bits.** Tiiny's file stores it in 32, but all 21 million numbers are BF16. If that is so, the writer keeps its own copy with half the bytes: 0.6 ms less per pass, the same scores.
- **A GPU that is awake.** The CPU reads short prompts, and the GPU fell asleep meanwhile: the first draft of every answer took 28 to 40 ms. Now it gets a tiny job before each of the CPU's batches, and the first draft takes 4 to 6 ms [M].

### What did not make writing faster, 27 December

- **Splitting a layer between CPU and GPU with flags in shared memory.** There is room for it: while one fast core reads 46 GB/s, the GPU's pass takes only 8% longer. But a GPU program that is running never sees what the CPU writes meanwhile, in 600 of 640 waits, with atomic loads or exchanges and with `CL_MEM_SVM_ATOMICS`, although the driver reports support for shared atomics. In the other direction the flag arrives, but not all of the numbers written before it, until the driver ends a batch. Waiting through the driver's events costs 130 µs per layer. Do not build on undocumented behaviour of the caches here: a mistake would be wrong text without an error.
- **More cores awake.** One fast core beside the efficiency core made a test without the model 2.5% faster. In the engine it brought nothing (76.2 and 73.9 against 76.1 and 76.0 tokens/s) and took 6 W more.
- **More threads for the rows of the n-gram table.** Three sleeping threads on fast cores: 1.00 instead of 1.03 ms at four tokens. Windows' IoRing is no faster either, and going past the file cache takes 2 to 4 times as long.
- **What such rows cost** depends on whether they were read before: 1 ms per pass when a text is written again, 2 to 3 ms when it is new, sometimes 10. So compare versions by the GPU's waiting time, or let each write its text once before measuring.

### How many tokens a pass can bring

DFlash2's six guesses were recorded at every position of the 12 answers, 3,060 in all, and other rules replayed on them with the times per width from above [E, from M]. The replay gives 77.8 tokens/s for the present rule; measured were 75 to 78.

| Rule | Tokens per pass | Mean of the questions | Rows checked | Speed |
|---|---:|---:|---:|---:|
| Now: up to six, while their joint probability is above 30% | 2.69 | 3.03 | 4.0 | |
| Always all six | 2.80 | 3.13 | 7.0 | -16% |
| The right length known in advance | 2.81 | 3.17 | 2.8 | +17% |
| The same, and always the better of the draft and the longest match in the text so far | 2.82 | 3.17 | 2.8 | +17% |

- **So about 2.8 is the end with this draft model on such texts.** More tokens per pass need better guesses, not more of them.
- **Matches in the text** (suffix matching) help when a file is changed, and TriDrake copies then. In ordinary answers they nearly always say the same as the draft, or are wrong.
- **Adaptive lengths:** the draft model is too sure of itself: guesses it calls 40 to 70% likely are right in 35 to 50% of cases. Corrected for that, with what each row costs, the replay promised 1.5 ± 0.9% more speed. In the engine, by turns and with the same text, it was -1.1 ± 1.7% [M]. Not built in. The place in the draft, agreement with a match and the last passes' success added nothing to the replay.

### The same result at every width

In the engine since the evening of 26 December. Two things made a token's result depend on how many tokens share its pass:

- **The experts' results were added up in the order in which the pass first used them.** Now in the order of their numbers, as on the CPU.
- **The updates of the DeltaNet matrices were combined differently.** Now the matrices in memory always stand at a multiple of eight tokens (`GRID`). Every token is computed from the one before its own boundary, 0 to 15 tokens back, and from what those tokens added, always in the same order. Memory is then written about every eighth token instead of in every pass.

With both, the logits of 255 tokens were the same to the bit in passes of one to five, with boundaries at every fifth token [M]. With every eighth, they are the same to the bit in passes of one to seven, with both models [M]. So drafts can no longer change a word, and a difference between widths is a mistake, as on the CPU. It costs no speed: 63.8 and 63.9 tokens/s on the 12 questions against 63.7 and 65.0 without it, alternating, and 35.4 ms per pass against 35.5 [M].

The count of eight begins where the GPU begins to write. When it stops, all updates go into the state, and the next answer starts a new count.

For whoever changes these programs: `fma()` made one of them take more than three times as long, `a * b + c` was just as exact. And `scripts\lab.ps1 recurrence -MinRam 6` tests the recurrence alone on random numbers in 11 seconds, without a model. That found a mistake that would have spoilt conversations silently.

## The memory's clock

The GPU and NPU read memory more slowly when the CPU can sleep. A lower memory clock is one explanation [E]. In the earlier tests below, programs that only read weights took twice as long, while programs that only calculated took the same time.

| [M] | All cores asleep | One efficiency core awake | |
|---|---:|---:|---:|
| GPU, only reading memory | 85 to 99 GB/s | 127 | |
| Reading 1,289 tokens, GPU | 346 tokens/s | 431 | +25% |
| 3,300 tokens, GPU | 364 | 421 to 459 | +16 to 26% |
| 3,300 tokens, NPU | 681 | 852 | +25% |
| 32,900 tokens, NPU | 691 | 886 | +28% |
| 3,300 tokens, NPU and GPU | 738 | 908 | +23% |
| 32,900 tokens, NPU and GPU | 988 | 1,205 | +22% |
| 65,500 tokens, NPU and GPU | 887 | 1,106 | +25% |
| 130,100 tokens, NPU and GPU | 793 | 997 | +26% |
| 64 random rows of the n-gram table from the SSD | 2.5 to 8 ms | 2.5 ms | |
| Writing with drafts, GPU | 47.6 | 56.9 | +20% |

- **The remedy** is `Awake` in `src/base/awake.h`: while the NPU or the GPU works for TriDrake, one efficiency core stays busy with waiting. It ends with the work.
- **It is a spin wait.** The instruction used (`wfet`) should let the core rest for 50 microseconds, but returns at once, 13 million times a second. It still takes less than an ordinary spin loop: 1.2 W more on the efficiency cores than sleeping, against 1.8 W. The whole laptop, otherwise idle, takes 3.7 W more.
- **Energy:** the laptop draws about 10 W more while reading, but for a shorter time. Per token it stays the same: 0.04 J on the NPU, 0.05 to 0.06 J together.
- **A core that merely ticks,** once or four times per millisecond, does not help. Neither do priorities or Windows' setting for important threads.
- **Which core sleeps matters too:** with the waiting thread tied to one of the fast cores, the memory was slower still and writing took 1.5 times as long.
- `TRIDRAKE_AWAKE=0` switches it off, to compare.

### CPU activity during GPU decode

Three separate runs with parallel sums, the same 12 questions and 1,259 verification passes per run [M]. The submitting thread normally runs on an efficiency core. The middle row kept it on its original fast core for the experiment. No Windows power settings changed.

| Placement and wait policy | Mean t/s | Process cores | CPU W | Submit ms/pass | Final wait ms/pass | Fast cores GHz |
|---|---:|---:|---:|---:|---:|---:|
| Efficiency, one efficiency core kept awake | 64.5 | 1.15 | 3.54 | 3.66 | 30.14 | 1.69 |
| Fast, awake helper disabled | 36.9 | 0.38 | 0.80 | 13.89 | 42.63 | 0.93 |
| Efficiency, awake helper disabled | 51.6 | 0.29 | 0.61 | 7.84 | 31.61 | 0.77 |

With the helper disabled, staying on the fast core cost time in both submission and the final wait. Keep submission on the efficiency cores. Disabling the helper saved CPU time and cut throughput by about 20% in both series. All three runs produced the same 3,072 IDs.

The GHz column averages end-of-answer samples from the fast cluster counters. It does not measure the efficiency core submitting work or the memory clock. Submission includes time inside OpenCL and overlaps GPU execution. The final wait covers only the remaining work. These counters are consistent with idle downclocking but cannot identify which clock or driver behavior caused the slowdown.

### Blocking submission and hybrid experts

**Bandwidth.** A separate guarded OpenCL test read a 1 GiB image in 16 MiB commands. Each lane wrote its checksum and the host checked samples throughout the buffer. Each run warmed up on 24 GiB and timed 176 GiB. The table reports medians of three runs per mode with the order rotated [M]. These figures count input bytes and include queue overhead. They measure a different access pattern from the earlier large reads.

| GPU memory test [M] | GB/s | Submit µs/command | Process cores |
|---|---:|---:|---:|
| Ordinary queue with the awake helper | 112.66 | 3.15 | 1.015 |
| Ordinary queue without the helper | 105.09 | 8.38 | 0.052 |
| Without helper, block on the previous group every 32 commands | 102.62 | 9.76 | 0.051 |

Ordinary submission without the helper retained 93% of the measured throughput. Keeping up to two groups of 32 commands in flight and blocking on the older event did not improve it. An initial 113 GB/s result with that queue depth failed to repeat.

**Expert split.** In the lab the GPU first routed the tokens in each layer. It then started the selected experts except for a specified number of rows of the first distinct expert. The submitting thread blocked on the routing event, then computed those gate and up rows with NEON while the remaining GPU work was in flight. A GPU kernel merged the two paths before the down projection. The times include the handoffs. No measurement of simultaneous engine occupancy was made.

| Four questions, 128 tokens each [M] | Mean t/s | Pooled t/s | CPU work on experts, ms/pass | Matching GPU IDs |
|---|---:|---:|---:|---:|
| GPU, awake helper | 62.9 | 58.9 | — | 512/512 |
| GPU, helper off | 57.5 | 53.6 | — | reference |
| GPU, blocking every 32 commands | 56.7 | 51.1 | — | 512/512 |
| GPU, recorded verification after layer zero | 48.7 | 44.5 | — | 512/512 |
| GPU, one routing event per layer, no CPU expert work | 44.4 | 41.6 | 0 | 512/512 |
| CPU floating-point accumulation, 32 rows | 45.7 | 41.8 | 1.44 | 217/512 |
| CPU floating-point accumulation, 512 rows | 37.3 | 34.3 | 11.12 | 192/512 |
| CPU integer dot products, 32 rows | 47.0 | 43.3 | 0.96 | 512/512 |
| CPU integer dot products, 512 rows | 37.6 | 34.8 | 8.70 | 512/512 |

These are single screening runs on bash, plan, JSON and translation. They use four-bit parallel sums and DFlash2, with the awake helper off except in the first row. The count compares IDs at corresponding positions. One different prediction can change the rest of an answer. The floating-point trials are rejected. The integer trials passed signed 16-bit dot products back to the GPU for scaling, accumulation and activation. Eight products fit because 8 × 15 × 128 is 15,360 [E]. Even the synchronization-only control lost substantial time. Forty host dependencies per pass make this split unattractive.

**Full check.** The 32-row integer split without the awake helper averaged 46.1 t/s (44.4 pooled) using 0.16 process cores on the 12-question suite [M]. It reproduced all 3,072 GPU IDs, the documentation checksums at widths 1–5 and the source checksums at widths 1, 4 and 5. The CPU discrepancy above remains. No hybrid or queue prototype is enabled in the engine.

## Reading with the NPU, writing on the GPU

`--mode quiet` (or `--write-gpu`, its older name) is the default for contexts of up to 262,144 tokens, and for longer ones if NPU and GPU may use at least 37.5 GiB and 33 GiB of RAM are free (`quiet_suits` in `src/run/settings.h`): NPU and GPU read together, and the GPU writes, for about half the power that the CPU takes (45 against 92 W for the whole laptop, the median of 72 answers each; single answers took 38 to 63 and 84 to 117 W [M]). By default the GPU holds all 40 layers, and the NPU reads the first ones in the GPU's memory.

| Tiiny's model in 4 bits, 32,900 tokens [M] | Reading | Whole laptop, per token |
|---|---:|---:|
| The GPU reads alone and writes (`--gpu --mode quiet`) | 458 tokens/s | 0.12 J |
| **NPU and GPU read, the GPU writes** (`--mode quiet`), 13 layers on the NPU | **726** | **0.07 J** |
| The same with 16 layers (`--npu-layers 16`) | 813 | 0.07 J |
| NPU and GPU read, the CPU writes (`--mode long-context`), 27 layers | 1,254 | 0.05 J |

Since the [smaller tiles](#weights-as-tiles) of 27 December the NPU gets 19 layers here instead of 13 and reads these 32,900 tokens at 857 tokens/s, 0.07 J per token, against 1,258 in the long-context mode (medians of three runs) [M]. The table above is from before.

- **Other lengths [M, 1 January],** with the change of layers there and back, see below. Medians of three runs up to 32,900 tokens, one run each above. In the three longest all three hidden codes were found, with either limit.

  | Tokens | Limit raised to 38.1 GiB | Usual limit, 31.6 GiB | The CPU writes |
  |---:|---:|---:|---:|
  | 3,300 | 1,048 tokens/s | 840 | 1,067 |
  | 32,900 | 1,246 | 911 | 1,311 |
  | 65,536 | 1,209 | 962 | 1,220 |
  | 130,106 | 1,113 | 991 | 1,110 |
  | 261,000 | 873 | 857 | 964 |
  | 502,892 | 736 | 544 | 626, the NPU alone |

  The least RAM that stayed free with 502,892 tokens: 9 GiB, 10 and 12. So with the raised limit the quiet mode is the default there too. Until the cache grew with the reading, 261,000 tokens took 563 s and 502,892 took 1,772, with the usual limit.
- **From before the smaller tiles:** 261,000 tokens at 393 tokens/s, with 13 and then 7 layers. 131,072 tokens at 576 tokens/s; the NPU had 14 layers at first and 11 while they were read. 63,000 tokens at 601, with 10 layers; three codes hidden in them were found, as in 130,100 tokens read at 534 in a context of 262,144 (13 layers, then 10). UD-Q4_K_XL is larger, so it gets 6 layers: 531 tokens/s for 17,100 tokens and 520 for 32,900, against 410 to 431 on the GPU alone. Unless said otherwise in the 131,072 tokens of context that `--serve` takes by default.
- **How many layers the NPU gets** is computed at the start (`src/accel/room.h`): Windows says how much graphics memory there is and how much is in use. From that go the weights, a cache for 32,768 tokens, 1 GiB of working memory and programs, 1 GiB for the picture encoder if there is one, and 1 GiB for windows that are opened later. Below 4 layers the GPU reads alone. 27 are the best split; with 64 GB of RAM there should be room for them with either model [E].
- **The cache grows with the conversation** (`GraphReader::make_room`). It begins with 32,768 tokens and grows by as many when a text needs more, up to `--ctx`. While a long text is read, it grows along with the reading, so that the NPU has many layers at the beginning and gives them back one after the other: 19 layers at 32,768 tokens, 15 at 131,072, 11 at 262,144 [M]. Until 27 December the cache was made for the whole text first, and with 502,892 tokens the NPU then had nothing to do from the start. Before that TriDrake asks Windows again how much is free, and only if it is not enough the NPU gives back layers, the last ones first. With the cache for 131,072 tokens reserved from the start, UD-Q4_K_XL left no room for the NPU at all.
  - Growing takes 0.1 to 0.4 s, and 1.1 s more for every layer that the NPU gives back [M]. It happens between two batches of a text, or after an answer when fewer than 2,048 tokens are left, so an answer is interrupted only if it is longer than that.
  - What has been read stays, and the results are the same to the bit as with a cache that was long enough from the start (`tridrake-lab`'s `grow` job).
  - When a new long text begins that needs only a short cache, the cache becomes short again and the NPU gets its layers back. The driver takes 1.2 s per layer for that [M], so TriDrake does it only if the text is long enough to make up for half of it.
  - Without graphics memory for more, the CPU goes on with a cache of its own. As soon as there is room, NPU and GPU take over again.
- **For a long text, layers change hands** (`GraphReader::spread` and `gather`). The GPU needs all 40 layers only while it writes, and what both hold counts twice against Windows' limit. So before a long text the GPU gives up the layers that do not fit twice, and the NPU loads them for itself: it then reads up to 27 layers instead of 19 or fewer, and the GPU the other 13. Before the GPU writes, it loads them again and its programs get the new addresses.
  - 9 layers change with a cache for 65,536 tokens, 12 with 131,072, 18 with 262,144. A layer takes about 1.15 s on the way there and 0.83 s back, because the NPU's driver has to map its memory or let go of it [M]. TriDrake calculates whether that pays; the shortest text for which it does is about 60,000 tokens.
  - UD-Q4_K_XL, of whose larger layers the NPU has only 5 otherwise, gains more [M, one run each]: 63,068 tokens in 118 instead of 134 s, 65,536 in 124 instead of 143, and 130,106 in 202 instead of 339 s. Changing back takes 27 to 37 s of that.
  - The results do not depend on it: after a change there and back the GPU's numbers are the same to the bit (`tridrake-lab`'s `spread` job). The CPU engine goes on reading the experts wherever they are at the moment.
- **One copy.** The NPU library always allocates its memory itself. So that it works in the GPU's, its call to the driver's `rpcmem_alloc2` is answered by us with memory that the GPU has allocated, registered with the driver as imported (`src/npu/borrow.h`). RAM in use is the same as when the GPU works alone: 13 GiB stay free. Matrices that the two need in different forms, those of 8 bits outside the experts, exist twice.
- **One state.** Cache, DeltaNet matrices and the rest lie in that memory too. The GPU begins to write where the reading ended, nothing is copied.
- **Accuracy [M],** Tiiny's model: after reading together +0.63 ± 0.93% perplexity against a CPU read, 1,152 tokens of three texts. Scored by the GPU -0.29 ± 1.09% one token at a time and +0.60 ± 1.14% by fours, 512 tokens of two texts. The state goes to the CPU and back bit for bit.

## Memory shared with the NPU

- **NPU and GPU memory together must stay below about 31.6 GiB,** the shared graphics memory that Windows reports. [Its rule](https://learn.microsoft.com/en-us/windows-hardware/drivers/display/calculating-graphics-memory): the RAM less 16 GB, but at least half of it and at most 80%. It limits what devices have pinned at any one moment, all of them together. A page that both use counts twice, because each device pins it for itself. NPU and GPU share one limit [M]: Windows names 31.62 GiB for each, but with 17.4 GiB open on the GPU the NPU got 14.2 and no more.
- **The limit can be raised [M].** It is a limit of counting, not of memory: what NPU and GPU share lies in RAM once and counts twice, so it is reached while much RAM is free. Raising it reserves nothing. With the same model and context, 11 to 12 GiB of 48 stayed free before and after. Windows reads two values when it starts, [documented by Microsoft](https://learn.microsoft.com/en-us/windows-hardware/drivers/display/dxgkrnl-configuration) with a warning that changing them can make the system unstable. `graphics-memory.ps1` sets both to 80% after asking, and takes them back with `-Undo`. On the laptop with 48 GB Windows then named 38.09 GiB, and every result was right with 38.08 in use; beyond that the errors were the same as before at 31.6. Long texts are read faster there, because the NPU keeps its 27 layers beside a GPU that writes (two runs each, by turns): 65,536 tokens at 1,238 and 1,181 instead of 1,062 and 1,056 tokens/s, 130,106 at 1,092 and 1,132 instead of 1,039 and 1,010. Writing is as fast as before. What it means for 32 GB: [NPU.md](NPU.md#the-experts-on-the-cpu-for-computers-with-32-gb-m).
- **At the limit, errors are silent [M].** If the GPU's share grows beyond it, 98.7% of the GPU's results are wrong and OpenCL reports success. That does not end when memory is given back: the program's GPU stays unusable, and it cannot open another OpenCL context either. If the NPU's share grows beyond it, every later call to the NPU fails (0x200), also until the program ends. Two small programs without TriDrake or a model show this, three and two times out of as many. Any test that uses both must compare the GPU's results.
- **What it means.** Each reader alone takes about 26 GiB, so TriDrake opens only one. Together, each gets its own layers, and nothing has to be shared between those two: about 26.5 GiB with contexts up to 128K, 28 with 256K. If the GPU writes alone, it holds them all, and the NPU gets what is left.
- **While it runs,** TriDrake asks Windows before every batch and after every step of writing on the GPU, in 0.1 ms. If other programs have taken so much that less than 0.5 GiB is left, the CPU reads or writes instead. Afterwards the GPU has to add 1,024 numbers correctly before TriDrake uses it again; if it cannot, TriDrake has to be restarted. Impossible results of the GPU (no such token, not a number) end its work too. Tested with a simulated shortage, not yet with a real one.
- **Others who found the same:** with two NVIDIA cards, memory that both use is also [counted on each](https://github.com/Niko1221/Strata/issues/3725).

### Hybrid decode feasibility, 26 December

A blocking OpenCL event per layer added 130–134 µs per layer [M] in a synthetic 40-layer stream, above the 50 µs target [E]. Moving one tenth of reads to a CPU helper increased the best median pass time from 30.84 to 41.81 ms [M]. This led to testing one boundary after 14 CPU layers to free GPU mappings for the 27/13 reader.

Tiiny CPU replay after about 27 ms of synthetic GPU traffic with the existing awake helper took 18.87 ms for the first 14 layers at width five and 22.90 ms at seven [M]. Continuous controls took 14.43 and 18.10 ms [M]. A sleep-only proxy exaggerated the delay (35.10 and 40.70 ms [M]). These are short-context prefix timings inside full CPU passes. The following section reports the full writer measurements.
### Experimental 14 CPU / 26 GPU decode

Use this mode for a long prompt with a short answer when prompt latency matters. For quiet sustained writing, keep GPU-only decode. Set `TRIDRAKE_HYBRID=1` in the launching process and use `--both --mode quiet`. Leave the variable unset for the usual writer. The tests set `TRIDRAKE_ROWS=36864` with a 36,864-token context, enough for the long prompt without resizing.

**Measurements on AC [M]** with Tiiny Q4_0-QAT and DFlash2 Q4_K_M, up to six guesses at 0.30. One guarded run per mode, in order hybrid, GPU alone, usual combined reader. Decode columns cover the 12 README questions at 256 generated tokens each. Mean is the arithmetic mean of question speeds. Pooled divides 3,072 by total decode seconds. Power, energy per token and process cores are per-question averages. Prefill is a separate 32,900-token prompt, including handover to the writer.

| Reader NPU/GPU | Writer CPU/GPU | Prefill t/s | Mean / pooled decode t/s | Process cores | CPU W | Laptop W | Laptop J/token |
|---|---|---:|---:|---:|---:|---:|---:|
| 0/40 | 0/40 | 480 | 72.18 / 68.20 | 1.13 | 3.6 | 43.6 | 0.65 |
| 14/26 automatic | 0/40 | 753 | 72.58 / 68.63 | 1.14 | 3.7 | 44.5 | 0.66 |
| 27/13 | 14/26 | 1,198 | 59.88 / 56.81 | 5.85 | 17.4 | 57.8 | 1.04 |

The CPU and GPU execute in sequence for each verification pass. Compared with GPU alone, GPU submission plus wait fell from 34.40 to 24.61 ms [M]. Preparing input including the CPU prefix rose from 2.17 to 17.24 ms. Verification averaged 41.97 versus 36.62 ms, drafting 4.77 versus 3.33 ms, and accepted tokens per pass 2.66 versus 2.72 [M]. The runs generate their own continuations, so these are workload averages, not timings of identical passes. Hybrid lost on all 12 questions.

**After the 32,900-token prompt [M]**, hybrid wrote 128 tokens at 42.3 t/s and 56.1 W, the usual combined reader with GPU writing at 56.0 t/s and 43.7 W, and GPU alone at 54.1 t/s and 45.2 W. Adding prefill and decode gives about 30.5, 46.0 and 70.9 seconds respectively [E], excluding model startup and writer setup/teardown. The hybrid advantage here comes from saving 16.22 seconds of prefill versus the combined reader. Startup matters for one-shot requests. The readers became ready in 38.1, 27.2 and 9.0 seconds respectively [M].

**Implementation.** The NPU owns weights 0–13 and the CPU uses its expert tiles. Layers 14–26 have mappings on both devices. The GPU owns the remaining weights and the shared cache. With the 27/13 reader the measured combined graphics usage was 28.98 of 31.62 GiB [M] at startup. The initial budget check requires room for all 27 NPU layers. Cache growth can reduce that count, but must never release the first 14 layers. Larger contexts and other quantizations still need validation.

The CPU handles embeddings, n-grams and layers 0–13. Once per pass it copies four FP32 residual streams per token (32 KiB) to shared GPU memory. `resume_streams` prepares the input to layer 14. All five draft feature taps, DFlash2 and the head remain on the GPU. Both sides commit the same accepted count. At the end, the CPU settles only its own pending DeltaNet updates and returns its prefix state before the engine takes the combined state. A snapshot at the start of the answer allows replay on CPU after GPU failure.

**Correctness [M].** Across 16,384 scores on four texts at width seven, hybrid perplexity differed by +0.08 ± 0.12% from CPU and −0.03 ± 0.19% from llama.cpp. On the shorter 256-score check after 2,048 prompt tokens it was 2.9058 versus CPU 2.8277 (+2.76%, outside 1%). The first 25 of 40 generated tokens matched CPU. Within hybrid, all 256 rows had identical full-logit checksums at widths 1–7 and with rejected guesses. The state round trip and deliberate fourth-pass failure both gave zero score difference against their controls.

**Could decode overlap?** Only prefill is pipelined here. For a single conversation the next pass depends on tokens accepted by the GPU. A possible pipeline within one pass sends a first chunk of guesses to the GPU while the CPU begins the second. Let C and G be CPU input time and GPU submission plus wait. For a fully accepted pair of chunks a and b, the estimate is C(a) + max(G(a), C(b)) + G(b). The best split of seven rows took 60.8 and 60.2 ms [E] in two timing models based on the two width checks, compared with 57.0 and 56.9 ms [M] summed from the single-batch traces. Each chunk rereads weights. This estimate assumes unchanged stage times and excludes contention, rollback and savings from early rejection. That estimate concerns splitting one batch. The next section tests overlap across passes.

### Cross-pass speculative pipeline, 27 December

Use the experimental settings below with `--both --mode quiet` for a text-only request. Start a new process to pick them up. Leave both variables unset for normal operation. For the measurements the context and initial allocation were both 36,864 rows.

```powershell
$env:TRIDRAKE_HYBRID = '1'
$env:TRIDRAKE_PIPELINE = '1'
```

The reader starts with 27 NPU and 13 GPU layers subject to the hybrid memory check. The CPU runs layers 0–13 and the GPU runs layers 14–39, the head and DFlash2. The pipeline setting disables the awake helper and sets team spin to zero from thread creation. The worker barriers, completion and n-gram waits use Windows address waits. OpenCL waits use the existing driver completion call. For reference runs without the pipeline, set `TRIDRAKE_AWAKE=0` and `TRIDRAKE_SPIN=0` explicitly.

**Where the work overlaps.** The normal draft policy stops when cumulative confidence falls below 0.30. If two or more predictions remain and the first unused token has probability at least 0.35, the CPU tries the next two or three rows. These policy choices are experimental. After flushing the GPU queue for the current verification, the host runs the next CPU prefix before waiting for GPU completion. There is no extra polling thread. The trace's wait interval includes that CPU work. The CPU can finish after the GPU, and both devices share memory bandwidth.

**What can be reused.** The CPU assumes full acceptance, computes against a private copy of its 11 DeltaNet matrices (22 MiB), and writes speculative updates on the alternate side. The shared KV, index and convolution tails are beyond the committed position and are overwritten before reuse on a miss. Partial acceptance discards the whole preview. On a matching position and next token the draft cache absorbs the previous features and the GPU verifies the proposed rows. The CPU skips its forward pass only for matching inputs. Sampling and acceptance always use target logits. No preview extends the allocated cache. Pictures and calibration skip this path.

**Single-run results [M]** on AC with Tiiny Q4_0-QAT and DFlash2 Q4_K_M. Each run used blocking waits. Reading covers 32,900 tokens. Decode columns average the 12 README questions at 256 tokens each. Pooled throughput divides total tokens by total decode seconds. The last column is a separate 128-token answer after the long prompt.

| Reader NPU/GPU | Decode | Read t/s | Mean / pooled t/s | Process cores | CPU W | Laptop W | J/token | Long decode t/s |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 27/13 | 14/26 pipeline | 984 | 40.09 / 38.98 | 5.30 | 9.2 | 40.7 | 1.08 | 30.2 |
| 0/40 | GPU alone | 391 | 58.59 / 55.35 | 0.28 | 0.7 | 36.4 | 0.66 | 43.8 |
| 27/13 | 14/26 sequential | 967 | 32.62 / 30.63 | 4.70 | 3.7 | 27.7 | 0.91 | 23.0 |

The pipeline reused 39 of 469 attempts (8.3%), covering 112 input rows. CPU lookahead totaled 9.22 seconds of elapsed time inside GPU verification, including misses [M]. These runs tested one mode at a time, in table order. The first two followed correctness checks and the last started directly with generation. Use the paired results below to judge the effect within hybrid mode. GPU-only decode led on throughput and energy per token. The faster hybrid reader saved 50.70 seconds of prefill compared with a GPU-only reader [M]. Mapping all 40 layers for GPU-only decode leaves insufficient room for the 27/13 reader on this machine.

**Paired hybrid comparison [M].** The final build alternated `ask` (pipeline) and `plain` (same model, reader and waits, preview disabled) for each question, reversing order on successive questions. All 3,072 target token IDs matched across the two modes. The change helped 11 of 12 questions. It still missed the 75–80 t/s goal.

| 27/13 reader, 14/26 writer | Mean / pooled t/s | Verify / draft ms per pass | Fast cores GHz | CPU W | Laptop W | J/token |
|---|---:|---:|---:|---:|---:|---:|
| Sequential | 33.91 / 31.51 | 77.79 / 6.46 | 1.02 | 4.7 | 29.9 | 0.94 |
| Pipeline | 40.43 / 39.30 | 61.95 / 5.21 | 1.74 | 9.1 | 39.6 | 1.04 |

Mean speed rose 19.2%, with about 10.5% more energy per token. The pipeline again hit 39 times in 469 attempts. Even the translation prompt, with zero hits in 54 attempts, went from 23.9 to 32.0 t/s as reported fast-core frequency rose from 0.81 to 1.84 GHz. Frequency and scheduling are plausible contributors. This experiment cannot attribute the gain solely to reuse or isolate the effect of frequency.

**Correctness [M].** Both writers passed state return, injected failure recovery, rejected guesses and width checks on 256 positions after 2,048 prompt tokens. The pipeline test injected matches and misses at widths 2–7, with 270 reused batches against the width-one reference. Hybrid matched the first 25 of 40 CPU continuation tokens. Perplexity was 2.9058 versus CPU 2.8277 (+2.76%, outside 1%). With the GPU-only reader and writer the first 27 tokens matched, and perplexity was 2.8568 versus CPU 2.8527 (+0.14%). The readers produce different prompt states. Use the same-reader paired output check to isolate the pipeline.

The four-text accuracy test deliberately supplied correct and incorrect future batches at width seven. Of 2,336 attempts, 1,560 matched and 776 missed. Across 16,384 scores the pipeline differed by +0.08 ± 0.12% perplexity from CPU and −0.03 ± 0.19% from llama.cpp [M], the same rounded changes as sequential hybrid. The earlier GPU-only result was +0.03 ± 0.19% against CPU [M]. Forced hits exercise state handling. Their timings and hit rates do not predict real generation. Longer contexts, cache resizing, server sessions, other quantizations and sampling remain untested for the pipeline.

### Discarding lookahead results

**Running the CPU preview was enough to reproduce the speedup.** Reusing its output gave no clear additional gain. Keep the pipeline experimental. Spending CPU cycles just to keep clocks high costs more energy per token.

Two guarded AC runs on 27 December used Tiiny Q4_0-QAT, DFlash2 Q4_K_M, 14 CPU / 26 GPU decode, blocking waits and no awake helper. Each of the 12 README questions ran in all four modes for 256 output tokens each. We balanced the order within questions and reversed it on the second run. All modes used a 4,096-row context and cache. The larger allocation exceeded the budget for the 27/13 reader. Four prompts used that reader and eight took the existing short-prompt CPU path. These are decode measurements only.

| Mode [M] | Mean / pooled t/s | Fast cores GHz | CPU W | Laptop W | Laptop J/token |
|---|---:|---:|---:|---:|---:|
| No preview (`plain`) | 35.08 / 33.11 | 1.01 | 4.7 | 33.3 | 1.016 |
| Preview and discard everything (`discard`) | 43.30 / 41.86 | 2.10 | 12.3 | 48.6 | 1.185 |
| Keep predicted IDs, recompute CPU layers (`redo`) | 43.75 / 41.76 | 2.13 | 12.6 | 48.9 | 1.183 |
| Reuse matching CPU work (`ask`) | 42.33 / 41.04 | 1.95 | 11.0 | 46.1 | 1.153 |

Means weight each answer equally. Pooled speed uses total decode time. The approximate 95% paired intervals below use the 12 question differences after averaging both runs per question. Absolute power varied between runs. Compare modes within this test separately from the larger-cache measurements above.

**Effect of extra CPU work.** Full discard computed 970 previews during GPU verification and used none of them. Its 2,314 verification batches matched the no-preview schedule. It gained 8.32 and 8.13 t/s in the two runs, winning on all 12 questions both times. The combined gain was 8.22 t/s (+23.4%, paired interval +6.18 to +10.26) at +15.3 W and +16.7% energy per token [M]. Row preparation, including the CPU prefix, fell from 42.29 to 28.83 ms per pass. GPU wait time changed only from 28.60 to 27.57 ms [M]. Faster CPU clocks are consistent with this result. Clocks varied freely, so the experiment also includes changes in scheduling, wake latency and memory contention.

**Effect of reuse at the same preview workload.** Discarding all predictions changes the next draft. To hold that schedule constant, `redo` kept the predicted token IDs and recomputed layers 0–13 even on a match. Both `redo` and `ask` ran the same 938 previews (2,684 rows) and 2,328 verification batches. Position, width and token ID fingerprints matched per question. Reuse saved 78 CPU batches (8.3% of attempts, 224 rows). The GPU still verified them. Reuse minus recomputation was −1.42 t/s (paired interval −4.80 to +1.96), −2.71 W (−7.34 to +1.91) and −0.030 J/token (−0.069 to +0.009) [M].

One reverse-order SQL answer with recomputation reached 79.5 t/s at 4.45 GHz and 80.1 W [M]. The table includes it. Omitting SQL from both runs leaves the speed difference under 0.01 t/s. In the 13 of 24 pairs within 0.10 GHz of each other, reuse averaged 44.23 versus 43.28 t/s at 46.5 versus 46.6 W [M]. That subset was selected after measurement and clocks can themselves depend on reuse. A small benefit remains possible.

**Output check [M].** All 3,072 output positions matched across the four modes and both runs. This checks equivalence to sequential hybrid on these prompts. The CPU perplexity results and limitations above still apply. Only the private lab build contains the discard controls.

### Blocking worker and submission tests

**Six active CPU threads reduced wake and submission times in both sessions. Hybrid decode gained 13.1% in the first session and 0.3% in the repeat [M]. GPU-only decode remained faster and used less energy per token.** All tests used Tiiny Q4_0-QAT with DFlash2 Q4_K_M, blocking waits, no awake helper, no speculative lookahead across passes and no dummy work. The hybrid reader kept 27 NPU / 13 GPU layers. Its writer ran 14 CPU / 26 GPU layers. The separate GPU-only reference mapped all 40 layers on the GPU for both phases, as the memory budget prevents keeping that mapping alongside 27 NPU layers.

**Guarded measurements, 27 December [M].** On AC, with 4,096 cache rows, each mode answered the 12 README questions with 256 tokens each. The first hybrid session rotated four modes through all four positions. A second compared just 12 and six active threads, reversing their relative order for each question. Two GPU-only sessions alternated modes and reversed order per question on the second run. Each change was tested against the baseline for its own writer. The rates exclude prefill. Short prompts still use the CPU shortcut.

**Combined results [M].** Six active threads improved mean speed by 2.50 t/s (+7.1%, approximate 95% paired interval +0.77 to +4.23 across the 12 two-run question averages). They cost 3.76 W more, with a change of +0.021 ± 0.034 J/token. Keep the current defaults. The interval describes variation across questions and does not capture the full variation between sessions.

| Two sessions per writer | Mean / pooled t/s | Process cores | CPU W | Laptop W | J/token | Dispatch / resume µs | Submit / wait ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| 12 active CPU threads | 35.17 / 32.89 | 4.81 | 5.14 | 33.3 | 1.012 | 427 / 87 | 2.85 / 28.72 |
| Six active CPU threads | 37.67 / 35.02 | 2.95 | 7.69 | 37.0 | 1.032 | 150 / 36 | 1.88 / 27.85 |
| GPU only | 62.69 / 59.10 | 0.25 | 0.86 | 39.3 | 0.670 | — | 6.73 / 32.81 |

**Individual changes [M].** The next two tables use the first hybrid session so each change has the same baseline. GPU-only results combine both orders.

| Writer and change | Mean / pooled t/s | Process cores | CPU W | Laptop W | J/token |
|---|---:|---:|---:|---:|---:|
| Hybrid, 12 threads | 37.21 / 35.09 | 4.77 | 6.68 | 39.2 | 1.133 |
| Hybrid, direct address waits | 37.04 / 34.80 | 4.71 | 6.74 | 39.5 | 1.126 |
| Hybrid, fewer flushes | 36.83 / 34.61 | 4.88 | 6.15 | 38.7 | 1.116 |
| Hybrid, six active threads | **42.10 / 39.67** | 2.91 | 10.33 | 45.0 | 1.136 |
| GPU only | **62.69 / 59.10** | 0.25 | 0.86 | 39.3 | 0.670 |
| GPU only, fewer flushes | 61.55 / 57.43 | 0.24 | 1.12 | 39.4 | 0.684 |

Means give each answer equal weight. Pooled throughput divides tokens by total time. Timings below weight each verification pass equally. Dispatch measures the time from publishing the job to an active worker entering it. Resume measures the time from publishing a new stage to a non-publishing worker leaving the previous stage, including late arrivals. Release measures time on the publishing thread through the wake call. These intervals overlap. Submission excludes input preparation and overlaps GPU processing.

| Mode [M] | Dispatch µs | Resume µs | Release µs | Input incl. CPU prefix ms | Submit ms | Final wait ms |
|---|---:|---:|---:|---:|---:|---:|
| Hybrid, 12 threads | 283 | 93 | 39.4 | 39.85 | 2.72 | 27.20 |
| Direct address waits | 306 | 97 | 39.9 | 40.61 | 2.80 | 26.89 |
| Fewer flushes | 289 | 88 | 39.1 | 40.92 | 2.71 | 27.06 |
| Six active threads | 142 | 41 | 5.8 | 36.19 | 1.65 | 24.59 |
| GPU only | — | — | — | 2.04 | 6.73 | 32.81 |
| GPU only, fewer flushes | — | — | — | 3.26 | 6.48 | 33.09 |

**Fewer workers per stage, first session.** In the lab patch the first six threads handled all 143 stages of each CPU prefix. The other six still received one job notification per pass and skipped the stages. Prefill kept the full team. All 12 questions saw shorter dispatch, release and submission times. Nine ran faster overall. The paired gain was 4.89 t/s (approximate 95% interval +1.98 to +7.80 across questions). Laptop power rose 5.8 W while energy changed by +0.003 J/token (±0.056). Fast-cluster samples rose from 1.26 to 2.17 GHz [M]. Fewer wake-ups, cluster placement and frequency all changed together. The timing differences cannot be attributed solely to wake latency.

**Reverse-order repeat [M].** Mean speed went from 33.13 to 33.23 t/s and laptop power from 27.3 to 29.1 W. Stage release fell from 42.1 to 9.4 µs and submission from 2.98 to 2.10 ms, but the final wait increased from 30.23 to 31.12 ms. Input preparation took 45.63 versus 45.26 ms. Fast-cluster samples averaged 0.89 and 1.35 GHz. The lower overhead persisted across both sessions and the throughput gain varied considerably.

**Direct waits.** We tested blocking on the stage address without incrementing and decrementing the shared sleeper counter. The publishing thread always called `WakeByAddressAll`. The change was −0.17 ± 0.92 t/s [M]. Keep the existing barrier.

**Queue submission.** We kept the first flush at command 32 and all dependency flushes, then flushed every 128 verification commands. Periodic flushes fell from 12 to 4 on hybrid and 19 to 5 on GPU alone. GPU-only submission plus final wait stayed at 39.54 versus 39.57 ms. Speed changed by −1.14 ± 1.41 t/s on GPU alone and −0.38 ± 1.14 on hybrid [M]. Keep the 32-command cadence. GPU-only baseline speed ranged from 57.75 to 67.63 t/s between runs. Input time averaged 4.50 ms per pass for the first answer to a question and 0.92 ms for its repeat [M]. See the [n-gram overlap test](#gpu-ngram-read-overlap) below.

**Output comparison.** All 3,072 token positions per writer matched across settings, including the previous larger-cache answers for that writer [M]. The two writers produced different continuations on all 12 questions, with common prefixes of 1–238 tokens. Cross-writer rates cover the same questions and lengths but different generated workloads.

**Existing six-core setting [M].** A separate run with the uninstrumented build used `TRIDRAKE_CORES=6-11`, `TRIDRAKE_HYBRID=1`, `TRIDRAKE_WRITE=gpu`, `TRIDRAKE_PIPELINE=0`, `TRIDRAKE_SPIN=0` and `TRIDRAKE_AWAKE=0`. This limits the whole engine team, including CPU prompt work. It averaged 34.22 t/s (31.94 pooled), 3.02 process cores, 5.56 W CPU, 30.7 W laptop and 0.958 J/token. That session had no paired 12-thread baseline. All 3,072 IDs matched the lab six-thread variant.

After a 2,048-token prompt, width 1–7, rejected guesses, state return and injected failure checks passed. The first 25 of 40 continuation tokens matched CPU. The short 256-position perplexity check still missed the 1% threshold at 2.9058 versus CPU 2.8277 (+2.76%). The four-text, 16,384-token check at width seven measured +0.08 ± 0.12% versus CPU and −0.03 ± 0.19% versus llama.cpp [M]. Both results reproduce the earlier hybrid measurements.

### GPU ngram read overlap

**Keep the existing reader.** It already reads the known token's 16 rows during DFlash2 drafting. After the GPU receives layer 0, the submitting thread flushes the queue and reads the other tokens' rows while that layer can execute. Windows can already have up to 64 reads outstanding per thread. Layer 1 needs the results.

The lab build launched the remaining reads as soon as the verification tokens were available, before embedding lookup and layer 0 submission. One version used a dedicated worker. Another split the same token range among up to three workers. Each worker wrote disjoint rows with the same two-token history available. They blocked on semaphores between requests. The submitting thread waited for completion at the original layer 1 boundary. No extra predictions or file reads were requested.

**Three guarded sessions on AC, 27 December [M].** Tiiny Q4_0-QAT, DFlash2 Q4_K_M, GPU-only reader and writer, 4,096 rows, 12 questions × 256 tokens per variant per session. Both spin and the awake helper were off. Each version occupied each position once per question across sessions. Rates exclude prefill. Each version ran 3,384 verification passes with 10,002 remaining token lookups.

| Version | Mean / pooled t/s | Process cores | Laptop W | J/token | Layer 1 callback ms/pass | Verify ms/pass |
|---|---:|---:|---:|---:|---:|---:|
| Existing | **69.95 / 66.30** | 0.168 | 48.46 | 0.737 | 0.902 | 37.64 |
| Early, one worker | 69.17 / 65.54 | 0.180 | 47.38 | 0.729 | 1.118 | 37.99 |
| Early, up to three workers | 69.85 / 66.05 | 0.176 | 48.34 | 0.741 | 0.943 | 37.73 |

Paired changes were −0.78 ± 1.11 and −0.10 ± 0.56 t/s respectively [M]. These are approximate 95% intervals over 12 question differences after averaging the three sessions. All 27,648 generated IDs matched the previous GPU-only answers. This checks equivalence on these prompts. No new CPU perplexity test was run.

**Where time went [M].** The baseline known-token lookup took 0.996 ms per pass with only 0.008 ms of residual wait after the other reads. Remaining lookups took 0.893 ms. Starting them early moved just 0.091 ms (one worker) or 0.083 ms (three) before the callback. These host timings include row selection, Windows reads and conversion. They do not directly measure disk misses or GPU idle time. The baseline callback averaged 1.857 ms on first answers versus 0.425 and 0.423 on repeats. This is consistent with cache warming. The file cache was left alone.

Even subtracting the full baseline callback from each answer's decode time gives only **71.59 mean / 67.79 pooled t/s [E]** with other costs fixed. Some of that time already overlaps GPU execution. The final GPU wait averaged 32.72 ms per pass [M]. Profile verification kernels and bandwidth next, with particular attention to high-latency passes.
