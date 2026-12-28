# TriDrake: Qwen4-35B-A3B on Snapdragon X2 Elite Extreme

Design for an inference engine that uses the CPU, GPU and NPU of one X2E94100 laptop, with contexts up to 512K tokens.

Every number is tagged: **[M]** measured on the test laptop, **[P]** published by someone else, **[E]** my estimate.
The small programs and logs behind them are not part of this repository (section 10).

## 1. The short version

**Split the work by phase, keep the cache small, and pick from it on the CPU.**

| Work | Limited by | Runs on |
|---|---|---|
| Prefill (reading the prompt) | Compute | **Built: NPU and GPU as a pipeline,** 997–1,205 t/s on 32,900 to 130,100 tokens, 1.3 to 1.4 times the NPU alone [M]. The NPU alone (`--npu`) is faster below 3,000 tokens: 604–759 t/s including hand-over on 1,289 to 33,489 tokens [M]. Under about 100 tokens: the CPU |
| Decode (writing the answer) | Memory bandwidth and verification width | CPU or GPU with DFlash2. On Tiiny Q4_0-QAT the README measured 67 and 62 t/s respectively on 26 December, 69 and 78 a day later [M]. Since the night of 26 December the GPU averages [74.1 t/s](docs/GPU.md#passes-of-up-to-seven-tokens) with up to six guesses [M]. Over 16,384 tokens its perplexity is within 0.2% of the CPU's, +0.03 ± 0.19% [M]. With [tiles that leave out Q4_0's minimum](docs/GPU.md#weights-as-tiles) a pass is 2 ms shorter: 75.1 to 76.1 t/s against 73.7 to 74.5 by turns, and 2 GiB less memory [M] |
| [Splitting a layer between CPU and GPU](docs/GPU.md#what-did-not-make-writing-faster-27-december) | Signals between the two | Memory has room for both, but a running GPU program does not see what the CPU writes, and the driver's events take 130 µs [M]. Not possible safely |
| [Experimental hybrid decode](docs/GPU.md#experimental-14-cpu--26-gpu-decode) | CPU wake-up and serial verification | 14 CPU then 26 GPU layers allow 27 NPU / 13 GPU prefill at 1,198 t/s on 32,900 tokens [M]. Across 12 questions, hybrid wrote at 59.9 t/s and 57.8 W versus 72.2 t/s and 43.6 W with GPU alone [M]. |
| [Cross-pass pipeline](docs/GPU.md#cross-pass-speculative-pipeline-27-december) | Prediction accuracy and CPU wake-up | With blocking waits, CPU lookahead during GPU verification increased paired hybrid decode from 33.9 to 40.4 t/s at 29.9 to 39.6 W [M]. GPU alone with blocking waits achieved 58.6 t/s at 36.4 W [M]. Both hybrid cases kept the 27/13 reader. The preceding row used the awake helper. |
| [Lookahead controls](docs/GPU.md#discarding-lookahead-results) | CPU activity and power | At 4,096 rows, discarding all previews still raised hybrid decode from 35.08 to 43.30 t/s and laptop power from 33.3 to 48.6 W [M]. With identical preview and verification inputs, reuse averaged 42.33 t/s versus 43.75 for recomputation [M]. No clear gain from reuse. |
| [Blocking worker and submission tests](docs/GPU.md#blocking-worker-and-submission-tests) | Worker wake latency and CPU frequency | With 27/13 prefill and 14/26 decode, six active threads cut stage resume from 87 to 36 µs and submission from 2.85 to 1.88 ms per pass [M]. Hybrid averaged 35.17 → 37.67 t/s at 33.3 → 37.0 W across two runs, with little speedup on the repeat. GPU only averaged 62.69 t/s at 39.3 W and 0.670 J/token [M]. No spin, awake helper or extra previews. |
| [GPU n-gram reads](docs/GPU.md#gpu-ngram-read-overlap) | Layer 1 needs the draft tokens’ rows | With blocking waits GPU-only decode averaged 69.95 t/s versus 69.17 and 69.85 with one or up to three early readers [M]. Removing all 0.902 ms/pass of callback time gives 71.59 t/s [E]. Keep the existing overlap. |
| Sparse attention in decode | Memory bandwidth, then core count | CPU: index scan split by block range, attention split by KV group and block range |
| KV cache | Capacity | RAM up to about 512K tokens, stored in 8 bits (5.5 GiB), attention computed in 16 [M at 32K]. **Built: one copy,** in memory that the NPU has mapped, used by NPU and CPU in place [M up to 128K]. Planned beyond that: 4 KiB pages on the SSD with a pool in RAM, as MFlashKV does |
| n-gram table | SSD latency | One efficiency core, read ahead of need |
| Drafting | Latency | DFlash2 on the CPU, inside the engine: 36.8 to 55.2 t/s on average [M]. With `--mode quiet` the GPU writes and drafts, about as fast for less than half the power ([docs/GPU.md](docs/GPU.md#writing)) [M] |

Five measurements force this shape:

1. **All engines share one bandwidth ceiling, well below the 228.6 GB/s rating.** The memory runs at its rated 9,523 MT/s, but the CPU reads at most 174 GB/s and all three engines together 184, which is 81%. No load instruction, prefetch distance or stream count got closer. Adding engines to decode can gain at most about 6%. [M]
2. **Splitting each layer between engines does not pay.** GPU dense work plus CPU experts ran at 14.3 t/s, against 32.9 on the CPU alone. [M, Qwen3.6] Strata overlaps the two, which would do better, but CPU + GPU together read only 170 GB/s.
3. **Only the CPU can reach all the weights without copying them.** It shares memory with the GPU and, separately, with the NPU. Since 23 December GPU and NPU can share memory too, without a copy, but not all of it: what the two hold must stay below 31.6 GiB together, and shared pages count twice. Beside the whole model on the NPU that leaves room for 10 shared layers of 40 ([docs/GPU.md](docs/GPU.md#memory-shared-with-the-npu)). [M]
4. **The NPU leads short prefill.** One fixed SSM build passed the CPU prefix and perplexity gates at both 2K and 4K, reaching 793.3 and 781.0 t/s [M]. The experimental NPU + GPU pipeline reached 648.1 t/s in four 512-token micro-batches [M]. The CPU remains a throughput research target. For low host demand see [accelerator decode](#accelerator-decode-with-limited-cpu-work-m). See [the length sweep](#prompt-lengths-and-decode-tests-m) for the 3,072-token exception.

5. **At 512K the cache decides what is possible, not the weights.** llama.cpp would hold 13.4 GB of cache and build a 2.1 GB mask per layer for every 2048-token chunk. [E, from the code] The NPU's attention stops skipping unpicked tokens past 65,536 [E, from the code], and a 128K prompt did not finish in 15 minutes. [M]

**The catches:**

- **Reading a 512K prompt takes about 18 minutes, even with sparse attention.** [E, from the 22 December measurements in §4.8] So every finished context is saved to the SSD, from which it reloads in about a second, and long prompts resume from checkpoints.
- **Keep greedy decode for short generations.** At 4K on external power, adaptive DFlash2 improved decode from 25.38 to 26.25 t/s but added 1.63 seconds to prefill. For 64 generated tokens that made the full run slower by 1.55 seconds [M]. See [the CPU decode follow-up](#cpu-decode-follow-up-m).

## 2. NPU, CPU and GPU compared

| | CPU (18 Oryon cores) | GPU (Adreno X2-90) | NPU (Hexagon v81) |
|---|---|---|---|
| DRAM read, alone | **174 GB/s** on all 18 cores; 140 on the 12 prime cores [M] | 100 GB/s [M] | 87 GB/s [M] |
| Matrix throughput, effective in prefill | 1.2 TFLOP/s [M] | 2.9 TFLOP/s [M] | 4.8 TFLOP/s on Qwen3.6, 3.0 on patched Qwen4; 18.8 in a pure fp16 test, 31 TOPS on one Q4_K product with 8-bit activations [M] |
| **Qwen4 prefill** | 121 to 153 t/s [M] | **396 to 430 t/s** with Qualcomm's x2 branch; 321 to 344 with upstream [M] | **818.5 t/s** at 2K with PLE + split SSM, 538.2 at 512 with PLE, 394 in GenieX [M] |
| **Qwen4 decode**, short context | **25 to 30 t/s** [M] | 20 to 23 t/s [M] | 24.4 t/s with our patch; 21.7 in GenieX [M] |
| **Qwen4 4-token pass** | **70 ms**, 2.1x one token [M] | – | 102 ms, 2.2x [M] |
| Qwen4 decode with MTP drafts, code prompt | 29.9 t/s, against 30.6 without [M] | – | 21.3 t/s, against 21.7 [M] |
| Qwen3.6 prefill / decode | 237 / 32.9 t/s [M] | 587 / 28.2 t/s, 590 / 29.5 with the driver of 22 December [M] | 975 / 29.6 t/s [M] |
| Smallest round trip | none | 62 us by driver, **0.8 us** by shared flag [M] | 41 us through ONNX Runtime [M] |
| SoC power over a whole run | 33 to 42 W [P] | – | **11 W**, mostly prefill [P] |
| Main limit | Small operations and synchronization, about 14 of 40 ms per token; big products already run at 123 to 136 GB/s [M] | Attention weak at long context; 23.8 GiB visible | 3.5 GB window; skips unpicked tokens only up to 64K; signed kernels only |

The Qwen4 rows use Unsloth UD-Q4_K_XL in GenieX v0.13.0 on all three engines; the patched NPU figures come from our own program (§7). CPU decode was 29.7 t/s in GenieX at 512 tokens and 24.9 t/s in your own llama.cpp build at 2K and 8K. [M] On the NPU every weight except 273 MiB sat in NPU memory, and the 11.5 GB n-gram table stayed mapped from the SSD. [M] With upstream llama.cpp, Qwen4 on the GPU runs about the same in GenieX and from our own code, patched or not; Qualcomm's precompiled Adreno kernels, which made Qwen3.6 35% faster in your build (587 against 436 t/s prefill), add only 0 to 7%, and perplexity is 7.04 to 7.21 against 6.86 to 6.93 on the CPU and NPU. Qualcomm's `opencl/x2-unified-everything` branch (§7) reads prompts 21 to 33% faster, 396 to 430 t/s, and matches the CPU's accuracy: perplexity 6.95. The Qwen3.6 rows use MXFP4: NPU from GenieX, CPU and GPU from your build.

The NPU is the fastest single-engine prompt reader and weak at small batches, so the CPU does decode and checks drafts.

| Cost of a pass, against a 1-token pass [M] | 4 tokens | 8 tokens |
|---|---|---|
| Qwen3.6 MXFP4, CPU, repacked kernels | 1.5x | 2.2x |
| Qwen3.6 MXFP4, CPU, repacked kernels off | 1.7x | 2.5x |
| Qwen4 Q6_K, CPU, repacked kernels off | 2.7 to 3.4x | 3.6 to 6.5x |
| **Qwen4 UD-Q4_K_XL, CPU, repacked kernels off** | **2.1x** | – |
| Qwen4 UD-Q4_K_XL, NPU | 2.2x | – |

**Where a one-token CPU pass goes** (your build, 2K context, each operation timed on its own) [M]: routed experts 7.8 ms, DeltaNet input projections 5.9, output head 3.2, DeltaNet output 2.2, hyper-connection gates 2.2, attention 2.8 for the 10 sparse layers. At 8K only attention (+0.6 ms) and the block top-k (+0.3 ms) grew. The output head alone is 8% of a token; a short-list head for drafting avoids most of it.

### Long context today [M]

GenieX, a prompt of random tokens, then 32 tokens written at that depth, one pass each (the GPU's 2K figures are from three passes). Prefill / decode in t/s:

| Context | NPU | GPU | CPU |
|---|---|---|---|
| 2K | 340 / 20.8 | 321 / 19.3 | 121 / 25.1 |
| 8K | 360 / 17.2 | 273 / 17.8 | 123 / 18.8 |
| 32K | 353 / 15.4 | 159 / 12.8 | 83 / 19.4 |
| 64K | 322 / 13.0 | not run | stopped after 15 min |
| 128K | stopped after 15 min | not run | not run |

- **CPU decode holds steady as context grows.** Its attention skips every unpicked token. The step from 25 to 19 t/s between 2K and 8K is specific to GenieX: your own build ran 24.9 t/s at both after a 45-second pause. Timed straight after the prompt, it ran 6 to 10% slower; heat and first-pass setup could both explain that, and these runs do not separate them. [M]
- **NPU decode slows as context grows, because its attention reads the whole cache.** It lost 18.4 ms per token between 8K and 64K. One attention operation over a 66K cache took 1.81 ms whether every token or only 2,048 were visible: the whole cache at 75 GB/s, or 18 ms over 10 layers. At 32K, 2,048 visible tokens took 0.99 ms against 1.02 for all. It skips 64-token tiles only when nothing in them is picked, and only up to 1,024 tiles (65,536 tokens). [M]
- **The 128K NPU prompt probably hit the same limit.** Past it every tile is computed, so attention grows with the square of the length. At the 64K rate it would have needed about 7 minutes. [M; cause E]
- **GPU prefill halves by 32K.** Its attention is the weak part at long context. [M] Mostly solved on 23 December ([docs/GPU.md](docs/GPU.md#long-texts)).

Even below the limit, tile skipping reads far more than the 2,048 picked tokens: in the real Qwen4 traces used in §4.8, 37% of 64-token tiles hold a pick at 32K. [M]

### How close to the rated 228.6 GB/s [M]

The memory runs at its rated 9,523 MT/s on a 192-bit bus, which is where 228.6 GB/s comes from. What the CPU reads depends on how many of its three clusters are reading, not on how it loads:

| Cores reading | GB/s | Share of 228.6 |
|---|---|---|
| One prime cluster (6 cores) | 81 | 35% |
| Both prime clusters (12 cores) | 140 | 61% |
| All three clusters (18 cores) | **174** | 76% |
| CPU, GPU and NPU together | 184 | 81% |

- **Each cluster has its own path to memory:** about 70 to 80 GB/s for a prime cluster and about 34 for the efficiency cluster. [M, by difference]
- **Load style does not matter.** Plain, paired, non-temporal and 4-register loads came within 3% of each other. Software prefetch and four streams per thread were slower. [M]
- **Past about 184 GB/s the memory itself is the limit.** The CPU alone reads 174 and the NPU alone 87, yet together they read 182. [M]
- **Not tried:** 2 MB large pages. They need the "lock pages in memory" right, which this account does not have; granting it is a Windows policy change.

### Reading memory at the same time [M]

| Engines | CPU | GPU | NPU | Total GB/s |
|---|---|---|---|---|
| CPU (12 threads, not pinned) | 168 | | | 168 |
| CPU + GPU | 96 | 74 | | 170 |
| CPU + NPU | 95 | | 87 | **182** |
| GPU + NPU | | 88 | 81 | 169 |
| All three | 74 | 37 | 74 | 184 |

These CPU threads were not pinned, so Windows spread them over all three clusters. GPU + NPU nearly matches the whole CPU while leaving it idle, which makes that pair the natural low-power decode option.

## 3. What the model needs

Qwen4-35B-A3B has 40 layers: 30 Gated DeltaNet and 10 sparse attention. Each routes 8 of 256 experts plus one shared, and four residual streams are mixed twice per layer.

| Part | Q6_K file | Target format | Read per token |
|---|---|---|---|
| Routed experts | 26.4 GB | 18.1 GB, Q4_K | 0.57 GB |
| Dense: mixers, hyper-connections, head, router | 2.4 GB | 2.0 GB | **2.0 GB, every pass** |
| n-gram table | 21.8 GB | 11.5 GB, IQ4_NL | 16 small rows, from SSD |

**78% of decode traffic is the dense part, not the experts.** [E, from tensor sizes] That decides the decode strategy:

- Checking 4 tokens in one pass reads the dense part once instead of four times.
- Shrinking the dense part saves more than shrinking the experts. The hyper-connections alone are 0.68 GB in BF16.

On Qwen3.6, decode time follows bytes closely: across passes of 1, 2, 4, 8 and 16 tokens the CPU held 84 to 92 GB/s. [M, with expert overlap modelled as random] Qwen4 should behave the same once its kernels are no longer the limit. [E]

### Long-context state

For each query, a small indexer scores one pooled key per 4-token block and picks 512 blocks (2,048 tokens), plus the most recent tokens. The 30 DeltaNet layers keep a fixed-size state instead of a cache.

| Layout | Per token | 128K | 512K | 1M |
|---|---|---|---|---|
| llama.cpp today: f16 K and V, raw and pooled f16 index keys | 25.6 KB | 3.4 GB | 13.4 GB | 26.8 GB |
| Basalt, int8 [P] | 11.8 KB | 1.5 GB | 6.2 GB | 12.4 GB |
| **TriDrake: int8 K and V in 4 KiB pages, pooled int8 index** | **10.6 KB** | 1.4 GB | **5.5 GB** | 11.1 GB |
| DeltaNet and convolution state | fixed | 63 MiB [M] | 63 MiB | 63 MiB |

**One page holds one block of one layer:** 4 tokens × 2 KV heads × K and V × 256 values × 1 byte = 4,096 bytes. That is the SSD's page size, and the unit MFlashKV's Qwen4 port uses. Raw index keys are needed only until their block is full. [E]

## 4. Architecture

```mermaid
flowchart LR
  subgraph IO["I/O and scheduling, one efficiency core"]
    T[Tokenize, hash n-grams] --> R[Read n-gram rows ahead]
    PG[KV page writer and reader]
    S[Sampler and scheduler]
  end
  subgraph PRE["Prefill pipeline, 2048-token chunks"]
    N["NPU: 10 sparse-attention layers and early layers"] <-->|residuals, 34 MB per chunk| G["GPU: remaining DeltaNet layers"]
  end
  subgraph DEC["Decode: 12 prime and 5 efficiency cores"]
    C["CPU: all 40 layers"] --- X["Sparse attention: index scan, top-k, grouped attention"]
  end
  D["CPU drafter: DFlash 2, same threads"]
  subgraph MEM["RAM: one copy of everything"]
    H1["NPU home, rpcmem: its layers"]
    H2["GPU home, SVM: its layers"]
    KV["KV pages, int8, 4 KiB; pooled index"]
  end
  SSD[("SSD: n-gram table, saved contexts, overflow pages")]
  SSD --> R --> N
  G -->|first token| S
  S --> D -->|drafts| C -->|accepted tokens| S
  H1 -.-> N
  H2 -.-> G
  H1 -.-> C
  H2 -.-> C
  KV -.-> X
  N -->|new pages| KV
  KV <--> PG <--> SSD
```

### 4.1 One copy of the weights, two homes

- The NPU's layers live in **rpcmem**, which the NPU maps natively and the CPU reads at 162 GB/s. [M]
- The GPU's layers live in **fine-grained SVM**, which the GPU reads at 100 GB/s and the CPU at 164 GB/s, with no stale data in either direction. [M]
- The split is a load-time setting, found by calibration: 27 of the 40 layers go to the NPU. [M]
- The price: the NPU can no longer read the whole model alone. A short prompt, one batch long, passes through both engines in turn: 1,537 tokens take 2.5 s instead of 1.9. [M] Keeping all 40 layers on the NPU and sharing 10 with the GPU avoids that, but then the pipeline is at most 1.33 times as fast as the NPU alone. [E]
- KV pages and DeltaNet state live beside their layer, so chunk-to-chunk state never crosses engines. The CPU reads both homes during decode.

**Use the NPU's tile format everywhere.** Hexagon stores weights as 32x32 tiles in groups of four columns. Arm's dot-product instructions consume the same four-byte grouping, so one layout can serve both. **Built on 22 December:** the experts exist once, in NPU memory, and the CPU engine decodes from the same tiles. One token at a time is about 10% slower than from the file's layout; with drafts it is equal. [M] **The GPU program for it exists since 23 December** and reads at least as fast as from llama.cpp's own layout, with the same accuracy ([docs/GPU.md](docs/GPU.md#weights-as-tiles)). [M]

This matters because llama.cpp keeps a differently packed copy per backend. Loading Qwen4 for the NPU while also mapping the file counted the weights twice and dropped free RAM to 2 GiB; loading them straight into NPU memory fixed that. [M]

Memory at 512K context: 33.4 GB of 51.5 GB installed (§4.8). [E]

### 4.2 Prefill: a two-engine pipeline

**Built so far: the NPU half, 22 December.** The NPU reads the whole prompt and hands its state to the CPU engine in 50–160 ms. 1,537 tokens take 2.1–2.4 s in all, against about 9 s on the CPU, with no measurable loss of accuracy. [M] **Since 23 December the GPU takes the last 13 layers,** unless told otherwise: 1.32 to 1.42 times the NPU alone on 32,500 to 130,500 tokens, the bar was 1.3 ([docs/GPU.md](docs/GPU.md#together-with-the-npu)). [M] The rest of this section is the plan as it was before.

Chunk 1 runs its NPU layers, moves to the GPU, and the NPU starts chunk 2. Order is preserved within each layer, so results are unchanged.

- **Measured overlap experiment.** The existing 23/17 contiguous split, with four 512-token micro-batches, improved from 466.0 to 648.1 t/s when the pipeline was enabled [M]. The NPU alone with split SSM convolutions reached 818.5 t/s with one 2,048-token batch [M]. Prefer that configuration at 2K. Keeping all sparse layers on HTP and combining the two changes remain untested.
- **Estimate scope.** The original 927 t/s balanced ceiling and 740–830 t/s projection [E] assume 533 and 410 t/s sustained on the two engines and many chunks. They describe the earlier configuration. Recalibrate the split before projecting from the new NPU rate.

- **Outdated since 23 December:** with our GPU code the GPU reads 65,000 tokens at 362 t/s and hardly slows down, so it can take sparse layers too, in one block with one crossing per chunk ([docs/GPU.md](docs/GPU.md#long-texts)). [M] The earlier plan was: **keep all 10 sparse-attention layers on the NPU.** GPU prefill halves by 32K; the NPU's barely moves. [M] The two stages then interleave, so a chunk crosses engines up to 20 times instead of once. Each crossing copies 34 MB of residuals through the CPU, under 1 ms, against seconds of work per chunk. [E]
- **Chunks of 2048 for the NPU.** In GenieX it went from 354 to 394 t/s between 512 and 2048 tokens. [M] With PLE alone, 2,048-token chunks pushed the 30 SSM convolutions to CPU. Tiling those convolutions restored two graph splits (§7).
- **Sub-chunks of 512 on the GPU.** Larger batches did not help it on Qwen3.6: 583 t/s at 512, 530 at 2048. [M]
- **Group rows by expert** and run each expert once per chunk, as both reference engines do.
- **Read n-gram rows one chunk ahead.** The whole prompt is known, so all hashes are too. Unqueued, 2048 tokens need about 0.58 s of SSD reads. [E, from M]
- Prompts under about 256 tokens skip the pipeline and go to one engine: the CPU up to about 80 tokens, then the NPU. **Built:** the reader estimates both and picks the faster, also for follow-up messages. [M]
- **During start-up the CPU answers alone,** from 18–21 s on. The NPU joins at 44–56 s and reads the rest of a long text if that is quicker. [M]

Long prompts also need sparse attention in tiles: see §4.8.

### 4.3 Decode: check many tokens per pass, on the CPU

**Original throughput hypothesis, deferred due to thermal limits.** Stream weights on all three clusters, with rows shared out by bandwidth: about 40% to each prime cluster and 20% to the efficiency cluster. Pinned to the 12 prime cores, the CPU reads at most 140 GB/s; with all 18 it reads 174. [M] llama.cpp's equal split made 18 threads slower than 12 (30.6 against 32.9 t/s on Qwen3.6) [M], most likely because the efficiency cores finish last. [E] One efficiency core stays free for the SSD readers and the sampler.

In the order to build them:

1. **Write fused Qwen4 kernels.** A whole token averages 70 to 94 GB/s today; a fused skeleton with the same kernels reached 101 to 112 (§6), and a plain read loop on all 18 cores 174. [M] The profile in §2 shows where the time goes: experts, DeltaNet projections and the output head. Fuse each layer into a few large steps, and compute all rows of a pass together.
2. **Draft and check.** MTP or DFlash 2 proposes 3 to 7 tokens and the CPU checks them in one pass. This pays only if a 4-token pass costs less than the 2.4 to 3.2 tokens it keeps. Qwen3.6 is at 1.5x; Qwen4 UD-Q4_K_XL is at 2.1x today. [M]
3. **Shrink the dense part.** 8-bit hyper-connections, as Basalt does, and a short-list output head for drafting.

### 4.4 Drafting on the CPU

**Decided by measurement on 21 December: DFlash2 runs on the same CPU threads as the main model.** [M] An earlier version of this section put the drafter on the NPU. The numbers do not support that:

- A draft takes about 4 ms of a 50 ms pass. If it cost nothing, decode would gain 9%.
- The GPU needs 4.0 ms for the draft layers alone. The NPU needs 7.6 ms, and its guesses are worse (1.88 tokens per pass against 3.04 in the same test).
- Drafting ahead during the check pays only when every guess survives and the next token was guessed too: 32% of passes, 3% faster at best.
- Two drafters at once do not help. Replayed on 23 December, see below.

Settings: up to 4 guesses, stop below 0.4 running probability, and choose from the 32,768 lowest token ids plus every token seen in the text. Output is unchanged, since the main model decides every token.

**Two draft models at once, 23 December.** Our DFlash2 and Inco AI's version of it guessed at each of 4,198 positions, 200 after each of 16 prompts of different kinds and at six places in longer texts, 1,537 to 64,000 tokens in. The guesses are real [M]; the speeds are replayed from measured times per pass [E], and the errors come from resampling the texts.

| Rule | Second draft costs nothing | GPU at best, 5.9 ms | GPU as measured, 13.3 ms | Both on the CPU |
|---|---:|---:|---:|---:|
| Pick the draft that is more certain | -0.4 ± 0.6% | -3.7% | -16.2% | -8.3% |
| Agreement decides how many guesses to check | +2.2 ± 0.4% | -0.3% | -13.4% | -7.0% |
| Check both drafts in one pass | +1.8 ± 0.7% | -0.7% | -13.4% | -7.1% |
| Always know which draft is better | +5.1 ± 0.6% | +1.4% | -12.1% | -3.6% |

- The two are too much alike: the same first guess in 93% of positions. Only the other model is right in 2.1%, only ours in 1.4%, neither in 21%.
- Part of the +2.2% needs no second model: choosing the number of guesses from learned chances gives +0.9 ± 0.4% with ours alone.
- One model per text, the better one known in advance: +1.1%. Neither model wins on long texts: ours 61.0, 57.4 and 54.1 t/s at 16K, 32K and 64K, Inco's 60.2, 57.1 and 55.0. Ours stays.
- With 4 or 9 ms per further guess instead of the measured 6–7 the picture is the same: no rule that could be built gains more than 3%, even with a free second draft.
- Knowing in advance how many guesses of our own draft survive would give 18%. That is where drafting could still improve.
- Not covered: a drafter of another kind. The model's own MTP head took about 19 ms for three guesses through llama.cpp [M].

`tridrake-lab versus` records the guesses and `scripts/replay.py` plays the rules.

The NPU and GPU are better used for reading prompts (§4.2). Revisit the GPU as drafter only for the quiet mode, where a CPU draft takes 9 ms.

### 4.5 Running prefill and decode together

This is where the three engines add up. Prefill is compute-bound and needs about 16 GB/s of weight traffic at 2048-token chunks and 1,600 t/s. [E] Decode is bandwidth-bound and uses almost no accelerator time.

- A second request can be read by NPU + GPU while the CPU writes the first.
- Concurrent streams share one CPU pass. Qwen3.6 reached 156 t/s at 16 tokens per pass. [M, as one 16-token prompt, not 16 streams]
- A governor should shrink prefill chunks if decode latency rises.

### 4.6 Signalling

- **CPU and GPU:** flags in SVM atomics, 0.8 us. [M] Keep GPU kernels short: one that waits too long trips the Windows GPU watchdog.
- **CPU and NPU:** llama.cpp's `dspqueue` with polling. 41 us through ONNX Runtime is the upper bound. [M]
- Cross engines per chunk or per pass, never per operation.
- **Never leave the NPU idle for more than a few seconds.** Its driver then puts it to sleep, and the next job waited up to 23 s. One tiny operation every 2 s prevents it, at 1.5 ms each. [M]

### 4.7 Power modes

**Measured on 21 December.** Decode is memory-bound, so the fast cores can run at 1.4 GHz instead of 4.45: 40 ms instead of 28 per token of weight work, for 8.5 W instead of 46 [M, skeleton]. llama.cpp spends about 48% of its thread time spinning at barriers and draws 43 W [M]. TriDrake should use few hand-offs, request the efficient clock for one-token passes, and use full speed only in bursts.

| Mode | Prefill | Decode |
|---|---|---|
| Performance | NPU + GPU | CPU with drafts |
| Balanced | NPU + GPU | GPU + NPU by layer, CPU idle |
| Battery | NPU | NPU |

### 4.8 Long context, up to 512K tokens

#### Memory at 512K [E]

| Part | GB |
|---|---|
| Weights, one copy (UD-Q4_K_XL) | 24.7 |
| KV, 8-bit blocks of 32 (Q8_0) | 5.7 |
| Pooled index, int8 | 0.2 |
| DeltaNet state, live plus one snapshot | 0.1 |
| Compute and staging buffers | 1.0 |
| n-gram rows cached by Windows (can shrink) | 2.0 |
| **Total** | **33.7 of 51.5 installed** |

With your usual apps open and nothing heavy running, 39.3 GB of 51.1 GB visible was available [M], so one 512K context fits with about 6 GB to spare on paper. In practice 7.3 to 8 GiB was free with both engines loaded [M], so 5.5 GiB of cache leaves about 2 to 2.5: tight, close other large programs.

**Built so far:** two 16-bit or 8-bit copies, one per engine, plus a third during the hand-over. That stops between 64K and 128K. One shared copy is the next step.

- **Index lists instead of masks.** llama.cpp builds a dense mask over every cached token for every query: 2.1 GB per layer for one 2048-token chunk at 512K. A list of 512 block numbers per query is 4 MB. [E, from the code]
- **Paging to the SSD is optional at 512K.** It is for 1M tokens (11.1 GB of cache), several long contexts at once, or freeing RAM for other work.

#### Decode: picking blocks with 12 cores

All 10 sparse layers at 512K, per token, on made-up data [M, kvprobe]:

| Step | How it is split | 1 core | 12 cores |
|---|---|---|---|
| Index scan, 168 MB | By index head | 11.4 ms | 3.1 ms at 4 cores, the most it can use |
| | **By block range**, each key read once for all 4 index heads | 8.8 ms | **1.26 ms** (133 GB/s) |
| Top-k, 512 of 131,072 blocks | Per block range, then merge 12 short lists | – | about 0.3 ms [E] |
| | One list, as llama.cpp does today | 0.25 ms at 2K, 0.58 at 8K [M] | 28.6 ms at 512K [E, extrapolated] |
| Attention, 2,048 tokens × 16 heads | By query head | 9.6 ms | 2.59 ms |
| | **By KV group and block range** | 7.3 ms | **1.06 ms** |

The 12-core scan runs at 133 GB/s, close to the 140 GB/s the two prime clusters can read. Spreading it over all three clusters should bring it near 1.0 ms. [E]

**Why the grouped split wins:** each KV head serves 8 query heads. Split by query head, 8 cores read the same K and V rows, and 16 heads do not divide evenly over 12 cores. Grouped, each core reads its rows once for all 8 heads; 2 groups × 6 block ranges make 12 equal jobs, and the partial results merge by log-sum-exp, as flash decoding does. Both splits gave the same output to within 4e-6. [M]

**Result:** sparse attention costs about 2.6 ms per token at 512K. With today's cost for the rest of a token, decode would run at 23 to 28 t/s, against 25 to 30 at short context. [E] Handing this to the NPU or GPU is not worth it: the whole step takes 2.6 ms, and their attention kernels read most of the cache.

#### Prefill: sparse attention in query tiles

| 512K-token prompt | Work | Time on the NPU [E] |
|---|---|---|
| Dense attention, as today | 22,518 TFLOP | 20 to 80 min |
| Attention over the union of each 16-query tile's picks | 774 TFLOP | 1 to 4 min, with index scoring |
| Index scoring against every pooled key | 352 TFLOP | (included above) |
| The layers themselves | – | 16 min on the patched NPU alone; 10.5 to 12 with the GPU pipeline |

The time ranges assume the NPU sustains 4.7 to 18.8 TFLOP/s on this work. Total: 12 to 20 minutes. [E]

**Measured on 22 December,** per 2,048 tokens and 10 layers, with the signed operators and real picks:

| Step | 32K [M] | 512K [M, on a cache of that size with spread-out 120K picks] |
|---|---:|---:|
| Gather and attend, 8-bit cache, 16-bit math, groups of 64 queries | 0.41–0.55 s | 0.75 s |
| Score and pick blocks, 64 queries at a time | 0.23 s | 2.1 s |
| The layers themselves | 2.2–2.5 s [E] | the same |

- **New total for 512K: about 18 minutes; 128K about 3.5.** [E] Not run end to end.
- **Groups of 64 queries beat 16,** although they gather 5.8 to 8.1 times one query's blocks: fewer copies outweigh the extra arithmetic.
- **8-bit storage costs nothing in speed** when the operator computes in 16 bits (`GGML_HEXAGON_FA_SELECT=2`), and 0.2–0.3% error against 0.05–0.09% for a 16-bit cache. The NPU's 8-bit math is slower and less exact (1.2–1.5%).
- **Picks are merged on the CPU,** one round trip per layer. The operator that would take row lists directly is refused by the NPU.
- **Scoring and picking is now the largest growing cost.**

- **Pack heads into tiles.** The 8 heads that share a KV head, times 16 queries, make 128 rows: a full tile for the NPU's matrix unit. On real picks, 16 consecutive queries need 3.6x (32K) to 4.4x (120K) the blocks of one query, and 64 queries need 6.7x to 8.6x. [M] Small tiles do less arithmetic but more gathering, so tile size is a calibration setting.
- **Use the stock, signed attention operator.** Gather a tile's picked pages into one compact buffer, far below the 64K limit, with a small mask, and run the NPU's existing attention on it. Nothing new needs signing. At 120K one tile gathers about 9 MB per layer. [E] The NPU's DMA can gather when the cache sits in NPU-visible memory; when the 3.5 GB window is full, the efficiency cores copy pages into a staging buffer instead.
- **Write pages as they are made.** At 600 t/s, prefill produces 6.3 MB/s of pages, nothing for an SSD that writes 3 GB/s. [E, from M]
- **Checkpoint every 16K tokens**, as Strata does: the DeltaNet state plus the page count. A pause or crash loses about 30 seconds of work. [E]
- **Save finished contexts.** A 512K context is 5.5 GB: written in 2 s and reloaded in 1 s. Asking again about the same document skips the 18 minutes; a follow-up turn reads only its new tokens. [E, from M]

#### KV beyond RAM: MFlashKV-style paging

[MFlashKV](https://arxiv.org/abs/2612.09588) keeps the KV cache on the SSD and reads back only the blocks sparse attention picks, starting the reads a few layers early. A [Qwen4 port](https://github.com/SaladDay/qwen4-mflashkv) exists, with one 4-token block per 4 KiB page. Neither runs here: they need Linux, CUDA or Ascend, and exclusive control of the SSD.

**Basalt has its own version for this model, which also runs on Windows** (MIT; pull requests [2705](https://github.com/jesdga95/basalt/pull/2705), [3355](https://github.com/jesdga95/basalt/pull/3355) and, merged on 22 December, [4043](https://github.com/jesdga95/basalt/pull/4043)). It needs an NVIDIA GPU. The picks come first, from the pooled index in fast memory; then only the picked blocks are read, and gaps of up to 2 blocks are read along to join requests. That is exact, with no lookahead. [P]

- It pays for follow-ups: 512 new tokens after 258K went from 582 to 266 ms, after 430K from 908 to 361 ms.
- It does nothing for a first read: a long chunk picks nearly every block, so below 3 history blocks per new token Basalt reads everything. For us this means that a whole batch of 1,024 or 2,048 tokens is the wrong unit for sparse reading; the groups of 64 queries in the table above are what makes it sparse.
- Writing with the cache on the SSD stays about half as fast as from RAM at 430K. So RAM comes first here, up to 512K.
- What it saves and costs, measured by its authors on Windows with an RTX 5070 Ti: at 512K the cache takes 0.2 instead of 5.2 GiB of RAM, at 1M 0.4 instead of 10.3. Reading a prompt is 1.5 to 4% slower. Writing was 7 to 12% slower even without any SSD read, which [3592](https://github.com/jesdga95/basalt/pull/3592) has since reduced, and 13.5% slower with SSD reads at 49K.
- Worth taking over when the time comes: blocks of exactly 4,096 bytes with the scales kept in RAM (ours have the scales inside, 4,352 bytes, so they would not fit one SSD page), the newest 512 blocks per layer in RAM, a scratch file that Windows deletes even if the program is killed, and stopping the answer when a read fails instead of going on with wrong data.

| MFlashKV | TriDrake on Windows |
|---|---|
| FP8 K and V, one 4 KiB page per block | int8: Oryon has int8 dot products, not FP8 |
| Index in fast memory | Pooled int8 index in RAM, 168 MB at 512K |
| GPU-driven NVMe queues, with the whole SSD | Unbuffered overlapped reads or Windows I/O rings from the efficiency cores; the file system stays |
| One exact LRU pool for all layers and requests, warmed from prefill | Same |
| Layer L's picks predicted at layer L−3 | Same, untrained first; the port's post-trained indexer rows (65 MiB) if recall is low |

**Measured inputs [M]:**

- SSD: about 124,000 random 4 KiB reads per second with 64 to 1,024 in flight, 145,000 with 16; 76 us for a single read.
- Real Qwen4 picks while answering about 32K and 120K tokens of llama.cpp source: 61% and 56% of blocks had also been picked for the previous token.

| Pool in RAM | Reads per token, 32K | 120K | 512K [E, extrapolated] |
|---|---|---|---|
| 21 MB | 3,349 | 3,546 | – |
| 84 MB | 439 | 859 | – |
| 168 MB | 209 | 424 | about 930 |
| 336 MB | 202 | 349 | about 640 |

- **Merging reads gains little.** At 120K the 424 misses fell in 383 runs of adjacent blocks.
- **Cheap prediction hides little.** Only 26 to 30% of misses had also been picked by the previous sparse layer for the same token, and 7 to 8% for the previous token. Adjacent sparse layers agree on 50 to 55% of their picks. A real lookahead is needed.

**Estimate at 512K:** 640 to 930 reads per token add 3.7 to 5.4 ms of SSD wait with only the cheap prediction, so decode drops from 23–28 t/s to 21–25. [E] The Qwen4 port cut exposed I/O from 6.71 to 1.88 ms per step by submitting early [P]; at that ratio the wait here would be 1 to 2 ms. [E]

#### Parallel heads: where it helps

| Work | Split | Result |
|---|---|---|
| Decode index scan | Block ranges; all 4 index heads per key | 1.26 ms at 12 cores; by head it is 30% slower at 4 cores and cannot use more [M] |
| Decode attention | 2 KV groups × 6 block ranges; 8 query heads together | 1.06 ms against 2.59 by query head [M] |
| Decode top-k | Block ranges, then merge 12 short lists | about 0.3 ms, against 28.6 for one list [E] |
| Prefill attention | Tiles of 16 queries × the 8 heads of one KV group | 128-row tiles that gather 4.4x one query's blocks [M] |
| Prefill index scoring | One matrix product per chunk on the NPU | 352 TFLOP at 512K, 0.3 to 1.3 min [E] |
| Across engines | Do not split heads between engines | One shared bus, and a hand-off per layer costs more than the 0.1 to 0.3 ms of work |

## 5. What to take from Strata and Basalt

| Idea | Verdict | Why |
|---|---|---|
| Guess, then check (MTP, DFlash 2) | **Take, after the kernels** | The dense part dominates, so it should pay well, but not with today's Qwen4 code |
| n-gram table on SSD | **Take** | Frees 11.5 to 21.8 GB |
| Large prompt chunks, rows grouped by expert | **Take, for the NPU** | Fills its tiles |
| 8-bit hyper-connections, short-list draft head | **Take** | Fewer bytes per pass |
| int8 KV (Strata `--kv int8`, Basalt) | **Take, in 4 KiB pages** | 10.6 KB per token; 5.5 GB at 512K |
| Checkpoints every 16K tokens (Strata) | **Take** | A 512K prompt takes 12 to 20 min; resume instead of restarting |
| KV streamed from pinned RAM (`--kv-resident`) | **Adapt** | There is no PCIe here; the slow tier is the SSD, so page from there |
| Calibrate placement on the machine | **Take** | The layer split and window size depend on drivers |
| Flags instead of driver calls | **Take** | 0.8 us against 62 us |
| Hot-expert cache in VRAM | **Drop** | There is no separate VRAM to cache in |
| Streaming experts over PCIe | **Drop** | There is no PCIe link in the path |
| CPU computes missed experts beside the GPU in each layer | **Drop** | Both engines draw on one bus: 170 GB/s together, 174 for the CPU alone |

## 6. Expected speed

**Decode, measured on 21 December.** The CPU engine now exists ([src/cpu](src/cpu)). It writes real text at **37–38 t/s**, 1.44 times GenieX in the same session, and checks 4 tokens in 43–45 ms. At the efficient clock it does 24.8 t/s on 8 W of CPU power. [M] With DFlash2 drafts it writes **55 t/s on average** over five texts, 47–74 by text, with identical output. [M] The projection it replaces follows.

**Decode, revised on 21 December.** A skeleton that multiplies every real weight a token needs, with ggml's kernels and light synchronization, takes 28.7–30.7 ms on 12 cores [M]. With attention and overhead that is **30–33 t/s** [E], against 24.0 for GenieX and 22.8 for stock llama.cpp in the same session [M]. With DFlash2 it projects to **33–41 t/s on average**, 28–35 on prose and 36–46 on new code [E]. The higher decode figures below, including 34–51, are bandwidth scenarios that this test did not support for the chosen model file. llama.cpp with DFlash2 alone projects to 28–31 t/s [E].

See the [matched CPU comparison](#matched-cpu-decode-comparison-m) for the decision on a separate engine.

| Workload | Measured examples [M] | Conditional projection [E] | Bandwidth limit or caveat [E] |
|---|---|---|---|
| CPU greedy, UD-Q4_K_XL | 29.7 t/s GenieX at 512. Stock llama.cpp 16.84 at 2K with 256 outputs (§7) | 27.8–41.5 t/s at 88–131 GB/s effective | 55.1 t/s if all 174 GB/s go to weights |
| Adaptive DFlash2, up to 4 tokens per target pass | 20.88 t/s at 2K with 256 outputs, +24.0% over stock (§7) | 51 t/s requires 39.2 ms/pass at 2 emitted tokens/pass | 100 t/s requires 20 ms/pass at the same yield |
| Decode at 512K | No end-to-end run | 23–28 t/s from earlier short runs plus sparse attention. 26.0–37.4 t/s at 88–131 GB/s plus 2.6 ms/token | Assumes cache in RAM |
| Prefill, 2K prompt | 818.5 t/s [M, NPU with both patches] | 648.1 t/s [M, experimental pipeline] | 927 t/s [E, original 533/410 assumptions only] |
| Prefill, 32K tokens | 690 t/s, 48.6 s with hand-over [M] | – | – |
| Prefill, 512K tokens | not possible here today [M] | **about 18 min** | – |
| Reload a saved 512K context | – | about 1 s | – |

**What the decode targets require.** The original 34–51 t/s and 67 t/s ceiling [E] correspond to about 2.6 GB per token, the hypothetical custom pack in §8. The selected UD-Q4_K_XL instead has 3.16 GB of active weights per token from the file headers. Dividing sustained effective weight bandwidth by 3.16 gives the revised scenarios above. The 174 GB/s read microbenchmark [M] is an optimistic limit under that traffic assumption. Actual timing includes compute, state, sampling and synchronization. No model or quantization change was made.

- **34 t/s** needs 107.4 GB/s effective [E], above earlier Qwen4 measurements of 70–94 GB/s [M]. Step 1's 120 GB/s would give 38.0 t/s [E]. **51 greedy** needs 161.2 GB/s [E], 93% of all-core streaming bandwidth and above the measured 140 GB/s of the 12 prime cores.
- **51–100 t/s speculative** and the former 100–133 ceiling [E] relied on the smaller traffic assumption, 2.4–3.2 emitted tokens per pass from a different model, fast verification and hidden draft work. In the matched 2K run (§7) the median-throughput trial emitted 2.00 tokens/pass in 95.8 ms [M]. Verification alone took 80.4 ms/pass. Hiding all other work at that verification cost gives just 24.9 t/s [E]. A conditional route to 51 would be 38 greedy × 2.4 emitted / 1.7 verification cost = 53.6 t/s before draft overhead [E]. Those ingredients have yet to be demonstrated together. Treat 100 as unsupported on this setup.

- **512K decode** adds about 2.6 ms per token for sparse attention, and 1 to 5 ms more if the cache is paged from the SSD.
- **Long-prompt projections** still use the original PLE throughput assumptions. The short pipeline result does not establish a speedup over the new NPU configuration.

Section 7 covers 512K.

## 7. Running on the NPU without weakening Windows

Windows only loads signed Hexagon code. The usual advice is to enable test-signing, which may also need Secure Boot turned off. Neither is necessary:

1. **Already installed:** Microsoft's Windows ML package includes Qualcomm's signed QNN runtime for v81. The bandwidth and matrix tests used it.
2. **GenieX v0.13.0:** Qualcomm's runtime ships a Microsoft-signed build of llama.cpp's Hexagon kernels. It loaded and ran Qwen4-35B-A3B here, up to a 64K prompt, with no system changes. [M] **Our own code drives it too.**

### Our own code on the signed NPU library [M]

GenieX's `llama-common.dll` records the llama.cpp commit it was built from: `56354d9`, 6 December 2026, on upstream master. A test program built against that commit's headers (npuhost.cpp) loaded GenieX's ggml libraries, its NPU host library `ggml-hexagon.dll`, and the signed NPU library, with no system changes.

- **Single operations match the CPU.** A Q4_K matrix product: cosine similarity 0.9999, largest error 1.3%, from the NPU's 8-bit activations. Attention up to a 66K cache: cosine 0.99999, error 0.2%. Attention over a row list (`ggml_flash_attn_ext_rows`) is refused by the NPU.
- **At 512 tokens the whole model runs on the NPU from our code.** Each graph splits once: the CPU does three table lookups (token embeddings and the n-gram table), and the NPU runs the other 5,387 operations.
- **One operation took 42% of prefill.** The per-layer-embedding convolution (4 taps, dilated, over 8,192 channels) is written as 8,192 tiny matrix products, which the NPU runs on its flat vector path. It took 685 of 1,631 ms for 512 tokens, and 7 of 45 ms per decoded token. After it, the routed experts take most of the time.
- **Rewritten as 4 shifted multiply-adds** in our own `llama.dll` (20-line patch), with GenieX's NPU libraries unchanged:

| On the NPU | Prefill, 512 tokens | Decode | Perplexity, 255 tokens of code |
|---|---|---|---|
| GenieX's `llama.dll` | 299 t/s | 20.6 t/s | 6.86 |
| Our `llama.dll`, unpatched | 307 t/s | 18.4 t/s | 6.86 |
| **Our `llama.dll`, patched** | **533 t/s** | **24.4 t/s** | 6.93 |
| Patched, on the CPU, for comparison | 77 t/s | 21.6 t/s | 6.90 |

At 512 tokens the patched NPU and CPU wrote the same first 12 tokens. The review below checks other lengths separately. At 24.4 t/s the NPU already reads 77 of its 87 GB/s, so decode stays on the CPU, which has room to grow.

**Code base:** a thin fork of llama.cpp at `56354d9`. TriDrake uses GenieX's ggml and NPU libraries as shipped, the GPU library from Qualcomm's x2 branch (below), our own `llama.dll` with patches like this one, and new code for the TriDrake runtime: scheduler, weight store, KV page store and CPU kernels. Building the NPU host library ourselves would need Qualcomm's Hexagon SDK, which is not installed. Moving to a newer llama.cpp waits for a newer signed GenieX build.

**Qualcomm's own fork** ([qualcomm/llama.cpp](https://github.com/qualcomm/llama.cpp)) keeps its Snapdragon X2 GPU work on the branch `opencl/x2-unified-everything`: 1,225 commits ahead of upstream as of 20 December, branched on 18 December, with almost 300 GPU and NPU files changed. It is **not a superset of the precompiled Adreno kernels**: it downloads the same library (0.0.15, same checksum) and asks it for the same 34 programs as upstream. Those programs (`_ila` variants of the expert, dense and attention kernels) exist only in Qualcomm's binary, in neither tree. Both trees carry readable fallbacks for the same operations. **Its GPU code is the faster one for Qwen4:** built from your clone (updated to `63bba011e`) with the precompiled kernels, it read 430 t/s at 512 tokens and 396 at 2048, against 323 to 344 and 325 to 328 with upstream, at perplexity 6.95 against 7.04 to 7.21. [M] **On 22 December, with driver 32.0.187.1,** the branch read 397–430 and 385–420 t/s, and upstream `e251ff1fd` with kernels 0.0.16 read 336–352 and 345. At 8,192 tokens upstream was twice as fast (287 against 141), but it fell to 166 t/s over 32,000 tokens, against the NPU's 690. [M] The branch leaves Qwen4's slow convolution as it is (harmless on the GPU), and is based on a newer upstream (18 December) than GenieX's NPU libraries (6 December). **Its GPU library still runs in one process with them, unported:** the operation numbering, tensor layout and backend interface match, and all 37 functions it imports exist in GenieX's version. GenieX's `ggml.dll` links its GPU library by name, so the branch's `ggml-opencl.dll`, placed first on the search path, takes its place. Qwen4 with layers 0 to 22 on the NPU and 23 to 39 on the GPU, in one process: prefill 480 t/s (512 tokens) and 484 t/s (2048), decode 21 to 23 t/s, perplexity 6.91. [M] A separate NPU branch (`zack/x2-unified-everything-npu-optimization`, 6 commits) changes NPU-side kernels, which would need signing. [M, from the repository]

The sparse prefill in §4.8 reuses the stock attention operator, so it needs no new signature. New NPU kernels of our own would still need signing: develop those on a separate test-signed machine, and only if step 8 below proves worthwhile.

### Guarded review, 20 December 2026 [M]

The fastest 2,048-token run used the NPU alone with the SSM convolution patch. The pipeline improved prefill on a 2,048-token code prompt by **39.1%** with the same two experimental DLLs. Changing only `TRIDRAKE_HTP_EVENTS` from 0 to 1 cut prefill time from 4,395 to 3,160 ms. Decode changed by +1.6% in this pair and varied across runs. There is no established decode win.

All rates are tokens/s from raw runs with one model and prompt, 12 CPU threads and 64 greedy decode steps. Each row is one run, in isolation. The prefix column counts consecutive matching IDs from the start of the 12 printed by npuhost, relative to the CPU at that prompt length. Perplexity scores the same 255 transitions in a separate pass. It does not validate the full pipeline history.

| Stack [M] | Prompt / micro-batch | Prefill | Decode | PPL | CPU prefix |
|---|---:|---:|---:|---:|---:|
| PLE CPU, extra buffers off | 512 / 512 | 75.6 | 21.24 | 6.897 | reference |
| PLE NPU | 512 / 512 | 538.2 | 23.89 | 6.928 | 12 |
| PLE x2 GPU | 512 / 512 | 415.9 | 18.94 | 6.952 | 1 |
| PLE serial split | 512 / 512 | 487.9 | 22.32 | 6.908 | 6 |
| PLE CPU, extra buffers off | 2048 / 512 | 106.2 | 24.77 | 6.897 | reference |
| PLE serial split | 2048 / 512 | 480.4 | 20.76 | 6.908 | 12 |
| OpenCL events only, serial | 2048 / 512 | 446.3 | 20.45 | 6.908 | 12 |
| First pipeline | 2048 / 512 | 640.6 | 19.59 | 6.908 | 12 |
| Matched control, switch off | 2048 / 512 | 466.0 | 20.39 | 6.908 | 12 |
| **Same DLLs, switch on** | 2048 / 512 | **648.1** | 20.72 | 6.908 | 12 |
| Pipeline, 256 output rows reserved | 2048 / 512 | 575.4 | 19.89 | 6.908 | 12 |
| PLE NPU | 2048 / 512 | 461.0 | 23.69 | 6.928 | 4 |
| PLE NPU | 2048 / 1024 | 588.1 | 23.27 | 6.928 | 4 |
| PLE NPU | 2048 / 2048 | 471.3 | 23.57 | 6.928 | 12 |
| **PLE + split SSM convolution on NPU** | 2048 / 2048 | **818.5** | 22.10 | 6.928 | 12 |
| Same, 256 output rows reserved | 2048 / 2048 | 778.1 | 23.97 | 6.928 | 12 |
| PLE + SSM NPU, repeat without cap | 2048 / 2048 | 771.6 | 23.47 | 6.928 | 12 |
| CPU, 256 output cap | 4096 / 2048 | 105.1 | 22.63 | 6.897 | ref |
| PLE NPU, 256 output cap | 4096 / 2048 | 461.6 | 21.81 | 6.928 | 2 |
| PLE + SSM NPU, 256 output cap | 4096 / 2048 | 756.0 | 23.53 | 6.928 | 2 |

**What enabled it.** The hypothesis was that OpenCL events alone would unlock overlap. The x2 patch adds markers, flush, waits and event lifetime management to the already queued graph dispatch in `ggml-opencl.cpp`. Tensor transfers retain their synchronous fallback. That build alone still reserved one scheduler copy. The runtime probe found GPUOpenCL async/events 1/1 but GenieX HTP0 1/0, despite 1/1 in the exported Hexagon source. HTP0 returned a real event and completed idle record/wait/reuse. The host patch opts into that unadvertised HTP0 interface in `llama-context.cpp`. Keep it experimental and retest after runtime changes. The signed library is unchanged.

The enabled log confirms four copies and three graph splits. OpenCL compute reservation grew from 521.01 to 652.53 MiB, HTP0 host from 20.79 to 47.17 MiB, and HTP0 stayed at 98.58 MiB [M]. Two retries hit the 1 GiB commit floor and are excluded. The subsequent matched pair each had 8 GiB minimum free commit. To reduce reservation for this workload, npuhost-cap.cpp sets `cp.n_outputs_max = 256`, enough for all scoring rows. It saved 260.51 MiB in the OpenCL buffer but ran 11.2% slower in one trial. Keep the original host for speed.

**Patched NPU profile.** Operation totals from the trace show 317.21 ms gate/up plus 271.85 ms down, 70.9% of 830.4 ms of 512-token prefill operation time. In 16 single-token graphs including four warm-ups, the DeltaNet input projection took 7.24 of 37.9 ms (19.1%) and the two expert groups 8.73 ms [M]. Profiling adds substantial logging cost. Only unprofiled runs enter the rate table. Larger batches should give each expert more rows per weight read. Increasing the micro-batch from 512 to 1,024 improved prefill by 27.6%, but both diverged from CPU at token 5. At 2,048 the CPU prefix matched, yet prefill fell to 471.3 t/s.

**Why the NPU slowed at 2,048.** The original log records 62 prefill splits and two decode splits. A separate placement trace with the 256-row cap still had 62 splits. Each of the 30 DeltaNet SSM convolutions went to the CPU, with a 64 MiB input and output. That implies about 3.75 GiB of activation traffic per batch [E]. This diagnostic ran at 339.2 / 15.67 t/s, 6.928 PPL and 12/12 IDs [M] with scheduler debug enabled. Exclude it from timing comparisons.

The SSM patch in `src/models/qwen4exp.cpp` keeps the experts at 2,048 rows and computes two 1,024-output convolutions from views of the same padded input. Each view includes the preceding kernel width minus one samples. It concatenates the SiLU results in token order. The change applies only to 2,048 tokens in one sequence and leaves recurrent state updates alone. Prefill splits fell to two and time fell from 4,346 to 2,502 and 2,654 ms (+63.7–73.7% throughput) [M]. The 256-row cap reduced the patched HTP0 compute reservation from 2,318.67 to 378.67 MiB, saving 1,940 MiB [M]. The cap applies to output rows, not context length. Only use it for workloads that request at most 256 logits rows per micro-batch.

**Quality limits.** All 512-token baselines meet the 1% perplexity tolerance, but the GPU and serial split diverge at IDs 2 and 7. Use the NPU alone for this short case. At 4K both NPU runs fail the CPU prefix check at token 3. CPU chose 348, PLE 5945 and PLE + SSM 2797 [M]. The 4K rate is diagnostic only. The follow-up below resolves the 4K prefix for a separate packed build. npuhost-long.cpp raises the logical batch to the prompt length with the same 256-row cap on all three 4K runs.

### 4K boundary investigation [M]

Use ple-packed.patch on top of PLE **instead of** ple-ssm.patch for the tested 4K prompt with 2,048-token micro-batches. In `src/models/qwen4exp.cpp` the two views still overlap by three input samples. Each passes through `ggml_cont` before SSM_CONV. The earlier views retained a 2,051-element stride for 1,027-element rows. The CPU kernel asserts on this layout. A guarded CPU trial of the old SSM patch exited with an assertion at ops.cpp:10099. Packing fixed the assertion and restored the 4K CPU prefix on HTP0. The NPU still used two graph splits.

**Is the 2K handoff corrupting state?** The probe runs the ordinary warm-up, timed greedy generation and fresh 255-transition score first. Diagnostics then replay identical input IDs. They sample after 2,048 tokens, after consuming one more prompt token, and after two full 2,048-token chunks. The 2,049 check is a separate one-token extension. The 4K comparison uses a fresh replay. For the third-token logit comparison only, each run consumes CPU IDs 90448 and 70338. These never enter the greedy benchmark.

- For CPU PLE, CPU packed, NPU PLE, NPU split and NPU packed, one automatic 4K call and two explicit 2K calls gave zero maximum difference in all 61 recurrent tensors at 4K and the full logits at 4,096, 4,097 and 4,098. Both routes use the same internal 2K micro-batch size. This tests call boundaries, not an unsplit 4K kernel.
- On CPU the packed and original graphs matched exactly at all five logit checkpoints and all three state checkpoints. State covers 30 convolution histories (R), one PLE history (P) and 30 DeltaNet matrices (S). At 2,049 the retained R and P entries shifted exactly on CPU and on both split NPU graphs. On unsplit NPU PLE, 490,497 of 491,520 retained R entries changed, all exactly reproduced by FP16 rounding (max 0.00759, relative L2 0.000207). P shifted exactly.
- CPU and NPU already differ at 2,048. The two NPU split variants agree on R and S in layers 0 and 1 and diverge by layer 2 at that checkpoint. No evidence of a state reset emerged. Numerical differences can change close greedy decisions. The NPU cause is not isolated to a particular kernel.

| NPU vs CPU PLE [M] | Median S cosine at 2048 / 2049 / 4096 | Full-logit cosine at 2048 / 2049 / 4096 / 4098 | Token 3 logits for IDs 348 / 2797 / 5945 |
|---|---|---|---|
| CPU reference | 1 / 1 / 1 | 1 / 1 / 1 / 1 | **17.934** / 17.637 / 17.454 |
| PLE | .99413 / .99458 / .99454 | .98735 / .98132 / .98756 / .98936 | 17.792 / 17.382 / **17.815** |
| PLE + split views | .99424 / .99477 / .99477 | .98739 / .98538 / .98782 / .99149 | 17.728 / **18.090** / 17.876 |
| PLE + packed views | .99410 / .99454 / .99458 | .98811 / .98787 / .98920 / .98922 | **17.880** / 17.718 / 17.676 |

Packing restored the greedy prefix on this prompt without improving all logit similarities. Its first-token margin was only 0.0325. Treat the result as specific to this input and runtime. The PPL pass is too short to exercise either 2K window rewrite.

**Guarded trials.** Same model, source prompt, 256 output cap, 64 greedy tokens, one process at a time. All 4K unless marked. Prefix counts consecutive matches to the CPU out of 12. The two-sided 1% PPL test uses 6.897. Each timing is a single observation. The conventional host repeats exclude the post-benchmark snapshots.

| 4K unless marked [M] | Prefill t/s | Decode t/s | PPL | CPU prefix /12 |
|---|---:|---:|---:|---:|
| CPU PLE | 102.8 | 24.98 | 6.897 | ref |
| CPU packed | 114.0 | 25.27 | 6.897 | 12 |
| NPU PLE | 590.8 | 21.04 | 6.928 | 2 |
| NPU split views | 839.6 | 23.41 | 6.928 | 2 |
| **NPU packed** | **660.8** | 21.07 | 6.928 | 12 |
| **NPU packed, ordinary host repeat** | **779.4** | 22.52 | 6.928 | 12 |
| CPU PLE, 2K | 95.1 | 21.86 | 6.897 | ref |
| NPU packed, 2K | 722.9 | 20.65 | 6.928 | 7 |
| NPU split views, 2K | 775.7 | 21.45 | 6.928 | 12 |
| NPU packed, SiLU after concat, 2K | 753.1 | 20.85 | 6.928 | 7 |
| NPU packed, SiLU after concat | 728.7 | 20.32 | 6.928 | 12 |
| NPU split, MM_SELECT=2 | 756.4 | 23.05 | 7.123 | 2 |
| NPU split, GDN_SELECT=1 | 487.3 | 23.43 | 6.959 | 2 |
| NPU split, OPLOWER=0 | 489.2 | 22.76 | 6.760 | 12 |
| NPU split, MM_FWHT=2 | 353.0 | 21.79 | 6.837 | 2 |
| NPU split, MM_SELECT=2 and OPLOWER=0 | 434.4 | 21.28 | 7.096 | 2 |
| NPU split, FP32 QKV accumulation request | 667.8 | 21.88 | 6.949 | 0 |
| NPU split, FP32 QKV input request | 399.0 | 5.34 | 6.757 | 12 |
| NPU, 1,024 micro-batch | 90.2 | 20.96 | 6.928 | 0 |

**Regression check.** Packed windows matched 12/12 IDs twice at 4K, but only 7/12 at 2K. The original NPU split views passed at 2K. Moving SiLU after concatenation reproduced the same prefix lengths and matched the packed states and logits at the sampled checkpoints. These two builds required separate configurations. The later fixed SSM experiment below supersedes this workaround. The comparison at 4K with the same diagnostic host was 590.8 → 660.8 t/s versus PLE (+11.8%) and 839.6 → 660.8 t/s versus split views (−21.3%). Neither faster timing nor a correct greedy prefix alone establishes long-context quality.

The settings test whether changing arithmetic alone restores the prefix. MM_SELECT=2 prefers FP16 HMX, GDN_SELECT=1 selects the vector DeltaNet path, OPLOWER=0 disables internal FP16 lowering, and MM_FWHT=2 requests the online transform on more integer products. The combined run changes OPLOWER relative to MM_SELECT=2. The accumulator and input experiments request FP32 just on the recurrent projection, separately on top of ple-ssm.patch. The input variant caused 62 splits even in decode. Disabling lowering and requesting FP32 inputs both reproduced the prefix but missed PPL on the low side. The 1,024 micro-batch run was a single slow outlier and bypasses the 2,048-only rewrite. None of these settings is needed for packed windows.

Raw output · Baseline analysis · CPU equivalence · Packed comparisons · Shift check · Precision · Other variants · Layer tables and snapshots

### Prompt lengths and decode tests [M]

All measurements by run and layout · Guard output · Prefix and DLL checks

The runner uses the same UD-Q4_K_XL weights, prefixes of `longtext.txt`, 2,048-row micro-batches, 256 output rows and 12 CPU threads. Each process loads once, warms up, then clears memory between cases. It synchronizes both timers. CPU is the first ordinary greedy run at each length. Pass requires the **first 12 consecutive IDs** and a fresh score within 1% of 6.897 on 255 transitions. The separate score never reaches a large convolution. The first five lengths test one chunk, two chunks, and tails of 1, 1,024 and 17. Two more exercise unequal windows within a chunk. They share source text, so these are correlated tests. Screens generate 12 IDs. Confirmation runs generate 64, and the table shows how far matching continues.

#### SSM experiments

All graph patches below are alternatives against the same PLE source in `src/models/qwen4exp.cpp`. Build with `build-NAME.cmd` in probe. The sweep host changes one graph setting between cases. Each new layout can include a graph allocation cost on first use. Use the 64-step runs to compare throughput.

- Tiles folds two equal packed windows into the sequence dimension to avoid concatenating results. Left packs only the first window. Both retain the original three preceding samples per window. Tiles passed 4K only of the main pair, left passed 2K only.
- Window sweep tests copy cost and strides. Layout 0 packs the right 1,024. Layouts 1–3 use 512 rows with all, none or only the final window packed. Layouts 4–5 use 768 rows with all or none packed. Layouts 6–7 pack in the first or second half of the network. None passed both.
- Fusion exposes state concatenation, transpose, convolution and SiLU together to the signed backend. Modes 0–2 use 1,024, 512 and 768 rows. Modes 3–4 do this on the first or last recurrent layer of each group. Modes 5–7 pack both windows only on the first, last or interior recurrent layers. The 512-row fusion reached 857.5/866.1 t/s at 2K/4K but matched only 4/0 IDs. Reject it.
- Precision tests packing when the chunk has no requested logits or has logits (0–1), skipping the first, last or interior layers of each recurrent group (2–4), and FP16 staging of both windows, left only or right only (5–7). All changes are host-side. No quantized weights change.

**Use ple-edges for the tested 2K and 4K NPU prompts.** The fixed build removes the screen's mode switch. For single-sequence HTP batches of 1,025–2,048 rows, it splits after row 1,024. At the first and last recurrent layers between attention layers it packs both windows. Interior layers keep views. This saves one third of window copies versus packing every recurrent layer. Both paths preserve the three-sample halo and the original single state write. CPU and smaller batches retain the original convolution. The rule depends on model structure and micro-batch shape, never on prompt contents or total length.

| Prompt [M] | CPU prefill / decode | NPU split prefill / decode | NPU edges prefill / decode | Edges prefix /64 | Gate |
|---:|---:|---:|---:|---:|---|
| 1,537 | 84.2 / 23.36 | — | 774.2 / 22.46 | 64 | Pass |
| 2,048 | 104.4 / 23.65 | 763.6 / 23.02 | **793.3 / 21.83** | 24 | Pass |
| 2,049 | 133.2 / 27.06 | 788.7 / 24.36 | 843.8 / 23.81 | 23 | Pass |
| 3,072 | 130.8 / 22.74 | 749.2 / 21.72 | 776.6 / 22.57 | 0 | **Fail** |
| 4,095 | 109.5 / 22.76 | — | 861.3 / 21.72 | 16 | Pass |
| 4,096 | 112.6 / 26.00 | 773.7 / 19.83 | **781.0 / 21.64** | 29 | Pass |
| 4,113 | 124.8 / 23.91 | 796.4 / 16.31 | 777.1 / 21.75 | 18 | Pass |

CPU PPL 6.897 and NPU PPL 6.928 (+0.45%) throughout [M]. At 2K and 4K the fixed build measured +3.9% and +0.9% prefill relative to the original split in this series. The latter missed the 4K prefix. Against the previous passing 4K packed repeat of 779.4 t/s, the difference was +0.2%. These small timing differences are within observed run variation. The gain is one build passing both checks at comparable throughput. Layout 4 in the precision screen also passed at 820.7 and 833.9 t/s [M]. A cancelled Windows memory query left one run without a guard exit record. The table excludes it and uses the clean repeat.

The 3,072-token prompt begins generation with 7350 on edges versus CPU 26 [M]. Full-window performance and the separate short PPL score cannot certify this tail. The other tails include two unequal SSM windows at 1,537 and 4,095. These are still prefixes of one code file and provide no evidence about 512K quality.

Medium-tail experiment also split batches of 513–1,024 after 512 rows. At 3,072 the final 1,024 became two 512-row windows. The first ID remained 7350. Prefill / decode went from 776.6 / 22.57 to 745.5 / 23.40 t/s at unchanged PPL 6.928 [M]. Keep the simpler edges build. The six other shapes execute the same graph in both builds, with the same prefix lengths. They include repeat observations of 853.1 / 22.43 at 2K and 833.0 / 21.47 at 4K [M]. Case order and machine state differed, so the speed changes on identical graphs are evidence of timing variation.

#### CPU decode experiments

Lookup matches at least three tokens in committed history plus the target anchor, then proposes up to four following tokens. MTP uses the single embedded head. Reuse keeps the MTP anchor KV entry, which already used the correct target hidden state. The DFlash2 host uses [Gufo’s approved drafter](https://huggingface.co/gufo-org/Qwen4-35B-A3B-DFlash2-GGUF), 240,356,608 bytes, SHA-256 `a03cca1d7211e663fd032689fe8c128c7d7e8cb47f19632747875fa75cee0cac`. The isolated target patch exports the attention input mix at layers 20, 24, 28, 32 and 36. Use it only with an `hc_mixed` head. The drafter shares the CPU target's weights for embedding and output and selects from 16 candidates causally. Block counts the accepted prefix at each position.

All speculative runs charge draft cache initialization to prefill. Decode includes proposals, target verification, rollback and draft cache updates. A target call emits its own anchor plus a verified prefix. Wrong guesses are removed from memory before continuing. Batch arithmetic can differ from single-token greedy even when verification is correct. Count the prefix and avoid claiming full-output equivalence. Timings below are isolated observations, with no adjustment for clock or thermal variation.

| CPU [M] | 2K prefill / decode | 4K prefill / decode | PPL 2K / 4K | Prefix /64 at 2K / 4K | Accepted / proposed at 2K and 4K |
|---|---:|---:|---:|---:|---|
| Greedy | 104.4 / 23.65 | 112.6 / 26.00 | 6.897 / 6.897 | 64 / 64 | — |
| Lookup 4 | 100.2 / 22.38 | 122.6 / 22.66 | 6.897 / 6.897 | 20 / 29 | 10/20 and 8/21 |
| MTP 3 | 100.3 / 22.56 | 116.6 / 20.95 | 6.897 / 6.897 | 23 / 29 | 34/88 and 32/90 |
| DFlash2 3 | 97.7 / 15.76 | 124.3 / 19.85 | 6.897 / 6.897 | 23 / 29 | 24/117 and 29/99 |
| DFlash2 7 | 91.8 / 8.59 | 116.8 / 10.62 | 6.897 / 6.897 | 23 / 29 | 25/252 and 31/207 |
| MTP 3 reuse | 91.1 / 19.42 | 92.9 / 17.03 | 6.897 / 6.897 | 23 / 29 | 34/88 and 32/90 |
| Greedy repeat | 107.3 / 24.64 | 106.2 / 23.22 | 6.897 / 6.897 | 64 / 64 | — |
| Direct load | 117.9 / 23.68 | 59.9 / 15.35 | 6.897 / 6.897 | 64 / 64 | — |
| Direct + CPU repack, **reject** | 144.9 / 25.73 | 89.7 / 17.66 | 7.124 / 7.124 | 7 / 29 | — |

MTP 3 emitted 64 tokens in 30 and 32 target calls. Draft work cost 574 and 611 ms, verification 2,263 and 2,443 ms [M]. Reusing the anchor preserved acceptance but did not reduce measured decode time. DFlash2 3 needed 40 and 35 calls. Its full eight-token block saved only one and two additional calls. Verification grew from 3,443 to 6,533 ms and 2,798 to 5,380 ms [M]. Of 39 first guesses at 2K, 16 survived. The remaining six slots kept 5/38, 1/37, 1/36, 1/35, 1/34 and 0/33. At 4K the seven counts were 12/32, 9/31, 4/30, 2/30, 2/29, 1/28 and 1/27 [M]. Each denominator counts all guesses in that slot, including those discarded after an earlier miss. Increasing block length made the CPU read and verify many unused candidates. The tests cover a CPU drafter and CPU verifier only.

**CPU layout.** Repacking could speed up quantized matrix products without changing the GGUF. The mmap attempt stopped before the module report and timing when available RAM hit 2.0 GiB. Loader output shows a 22,572.49 MiB CPU_REPACK buffer (22.04 GiB) alongside file mappings. Leave the guard unchanged. Direct load uses `LLAMA_LOAD_MODE_NONE` with lazy mode still on to avoid mapping and repacking the same dense weights. Compare direct off and on separately. The laptop was on battery during the later tests. Use the nearby greedy repeat to assess timing variation.

**Keep ordinary CPU greedy decode with extra buffer types off.** No tested drafting setting beat the two ordinary CPU runs at both lengths. CPU repacking raised PPL by 3.29% and missed token 8 at 2K. The direct 4K control at 15.35 t/s was unusually slow compared with 23.22–26.00 t/s in the mapped controls [M]. Do not attribute the entire direct-load timing difference to repacking. Both direct runs retained at least 10 GiB each of free RAM and commit [M]. The direct loader log confirms repacking and the lazy table mapping. The next section isolates the score regression and tests shorter drafts.

### CPU decode follow-up [M]

Guard output · Full runs and gates · Per-width profile · Reproduction groups

All runs use the same UD-Q4_K_XL target, 2,048-row micro-batches, 256 output slots, 64 greedy outputs, and the existing source prompt. The runner checks for competing processes, runs guard.ps1 and checks module paths. The checker rechecks those paths and uses the fresh ordinary CPU control for each length. Gates require the first 12 IDs and a 255-transition PPL within 1% of 6.897. PPL is a separate fresh pass. The initial series ran on battery. The follow-up 4K pair and fresh-process placement trials ran on external power. Timings varied substantially, including within one process. Interpret small rate differences cautiously.

#### What verification costs

Replay starts after greedy generation and before scoring. It uses three recurrent rollback slots. Rotate 1, 2 and 4 input rows through the same context, produce logits for every row, synchronize, scan for the best tokens, then remove all but one input from memory. Inputs come from the prompt and are independent of draft quality. Each call advances one position, so widths see adjacent positions. Two warm-up rounds precede 18 timed rounds. The pool variant uses the same 12 workers throughout. A second process measures 4K first.

| Median milliseconds per call [M] | 1 row | 2 rows | 4 rows | 2 / 1 | 4 / 1 |
|---|---:|---:|---:|---:|---:|
| 2K regular | 39.35 | 54.03 | 76.91 | 1.37× | 1.95× |
| 2K persistent pool | 38.20 | 54.34 | 77.78 | 1.42× | 2.04× |
| 4K regular, second | 86.37 | 102.36 | 149.84 | 1.19× | 1.73× |
| 4K persistent pool, second | 104.25 | 107.48 | 170.28 | 1.03× | 1.63× |
| 4K persistent pool, first | 46.41 | 63.61 | 98.87 | 1.37× | 2.13× |

Four-row verification has to deliver more than about two tokens per call [E] to cover target time at the two fresh pool measurements, before paying for drafting. At 2K and 4K first, scanning four output rows took 0.16 and 0.21 ms. Rollback itself took 0.015 and 0.020 ms [M]. Recurrent replay on the next graph is charged to graph time. The slower second cases show why one cannot infer the cost of doubling context by comparing these two rows in order.

Separate three-trial traces dispatched each node individually. The regular trace reached 1.79 seconds for a two-row graph at 2K [M]. Reusing the pool reduced this to 138 ms, still well above the 54 ms normal graph. Use traces for relative priorities only. At 2K, expert products grew from 17.35 to 28.05 ms, DeltaNet QKV from 7.62 to 8.97 ms, and the output head from 3.88 to 5.52 ms going from two to four rows [M]. The fresh 4K trace showed the same pattern, with experts rising from 16.15 to 28.89 ms [M]. Prioritize the routed expert products.

#### Isolating the repacking regression

The kernel test compares CPU and CPU_REPACK on the same generated quantized bytes and floating inputs. It covers Q4_K, Q5_K, Q6_K and Q8_0, a dense product and two routed products, each at 1, 2, 4, 32 and 256 rows. The routed cases use eight of twelve experts, with shared activations for up and per-expert activations for down. The largest relative L2 difference across 60 products was 2.51×10⁻⁷ [M]. This rules out a large standalone error for these inputs only.

The real-model probe holds direct loading and lazy table mapping fixed, then selects supported buffers through the llama model parameters. The dense list has 413 tensors and the expert list has 120. Together they cover full repacking. The target weights on disk never change.

| Direct CPU [M] | Prompt | Prefill t/s | Decode t/s | PPL | Consecutive CPU matches /64 | Gate |
|---|---:|---:|---:|---:|---:|---|
| Plain | 2,048 | 102.9 | 15.76 | 6.897 | 64 | Pass |
| All eligible | 2,048 | 145.0 | 22.47 | 7.124 | 7 | Fail |
| Routed experts only | 2,048 | 112.0 | 22.94 | 7.124 | 22 | Fail |
| Dense only | 2,048 | 133.1 | 23.85 | 6.897 | 23 | Pass |
| Dense only | 4,096 | 118.1 | 22.13 | 6.897 | 34 | Pass |

**Keep routed experts in their original CPU layout.** After scoring, another fresh 256-token pass sampled 1,024 floats per contiguous matrix output and selected hidden states. All 797 records matched byte for byte between plain and dense-only, and between experts-only and fully packed [M]. Activation comparison first detects a difference at the layer 0 Q4_K expert gate (relative L2 1.94×10⁻⁷). At the layer 2 gate and up products the sampled differences reached 0.0455 and 0.1121. Sampled output logits reached 0.1528. These measurements isolate the score regression to enabling expert repacking. They are consistent with small arithmetic differences amplified through the network. They do not identify a faulty kernel or establish which routing decisions changed. The dense-only fix applies to the score and 12-token gate. It still changes later IDs in single-token generation.

The plain 15.76 t/s result is unusually slow compared with the 24.19 t/s mapped control. Dense-only is a guarded option for this exact model. Its 23.85 / 22.13 t/s does not establish an overall decode advantage over ordinary CPU across both lengths.

#### Adaptive DFlash2

The adaptive host uses the same verified Q4_K_M drafter, `ple-flash` target features, three rollback slots, 12 threads and a cap of three guesses. Every target pass also contains one guaranteed anchor. All modes include cache initialization in prefill and charge draft feature updates to decode.

1. **Fixed** asks for three guesses when space permits.
2. **Confidence** still drafts three but stops sending candidates to the target at the first selector probability below 0.55. This is the top probability within the 16-way selector. Its calibration against actual acceptance is unknown. The threshold is a test choice.
3. **Adaptive** keeps that cutoff and also changes the number of draft rows computed. A pass with no accepted guesses sets the next cap to one. Two consecutive such misses skip drafting for three target calls. A hit restores the cap to three. During skipped calls it still feeds the accepted target features into the draft cache.

| CPU [M] | 2K prefill / decode | 4K prefill / decode | PPL | CPU prefix /64 at 2K / 4K | Accepted / verified guesses at 2K and 4K |
|---|---:|---:|---:|---:|---|
| Ordinary greedy | 96.3 / 24.19 | 118.5 / 20.54 | 6.897 | 64 / 64 | — |
| DFlash2 fixed 3 | 83.5 / 11.39 | 95.8 / 13.04 | 6.897 | 23 / 29 | 24/117 and 29/99 |
| Confidence cutoff | 83.3 / 15.44 | 95.9 / 17.26 | 6.897 | 22 / 29 | 19/42 and 23/66 |
| Adaptive | 86.7 / 19.08 | 93.7 / 21.64 | 6.897 | 24 / 64 | 20/34 and 29/41 |

Adaptive improved on fixed by 67.5% and 66.0% and on confidence alone by 23.6% and 25.4% [M]. It skipped draft computation on 16 of 44 and 11 of 35 calls, including any last anchor without room for guesses. Target verification took 2,920 and 2,558 ms versus 4,657 and 4,388 ms fixed. Even with the same number of accepted guesses at 4K, it cut rejected proposals from 70 to 12. The fixed run diverged earlier, so it followed different text. Against ordinary greedy, adaptive was 21.1% slower at 2K and 5.4% faster at 4K in this pair. At 4K the prefill overhead alone was 9.15 s, much larger than the 0.16 s saved over 64 output tokens [M].

**4K first, repeated [M].** A separate adaptive run on battery reached 91.0 / 25.08 t/s with 29/41 accepted guesses, 64 CPU matches and PPL 6.897. Windows cancelled the next idle check before the planned greedy control started. After the machine resumed on external power, a fresh 4K pair gave greedy 111.6 / 25.38 and adaptive 106.9 / 26.25 t/s. Both matched all 64 IDs at PPL 6.897. Adaptive again kept 29/41. The measured decode advantage was 3.4%, or 83 ms over 64 outputs, with 1,629 ms extra prefill. End to end, the timed work took 39.218 s greedy and 40.764 s adaptive. The small decode margin is within run variation. These results support shortening drafts on this input and keeping the feature path optional.

#### CPU placement

Worker probe saves one CPU prompt checkpoint, then restores the same memory and first greedy ID for every 64-token trial. The shared prefill used 12 unpinned workers. Pool setup, checkpoint restore and first-token selection are outside this comparison. Each trial decodes all 64 tokens, then scores independently using its own pool. Run unpinned 12, pinned 12, pinned 10 and pinned 8, then reverse the order. The pinned sets split evenly across the two prime clusters. After timing, the host verifies single-core affinity masks on its own threads. Their observed unions were 0x3ffc0, 0x1f7c0 and 0xf3c0 for 12, 10 and 8 workers, respectively. No system setting changes.

| 2K placements [M] | First t/s | Reverse t/s | Pooled t/s | CPU prefix /64 | PPL |
|---|---:|---:|---:|---:|---:|
| Unpinned 12 | 21.61 | 23.22 | 22.39 | 64 | 6.897 |
| Prime 12 | 23.33 | 25.81 | 24.51 | 64 | 6.897 |
| Prime 10 | 22.51 | 24.25 | 23.34 | 23 | 6.897 |
| Prime 8 | 21.71 | 24.81 | 23.15 | 23 | 6.897 |

At 2K, 12 pinned workers improved both comparisons (+8.0% and +11.1%) at the same 92.7 t/s shared prefill. Combining both trials by elapsed time gives +9.5% [M]. Eight and ten workers passed the short gate but diverged earlier.

| Persistent 12 workers, external power [M] | 2K prefill / decode | 4K prefill / decode | PPL | Prefix /64 at 2K / 4K |
|---|---:|---:|---:|---:|
| Unpinned | 107.8 / 26.45 | 92.6 / 17.94 | 6.897 | 64 / 64 |
| Prime clusters | 67.1 / 25.13 | 133.4 / 25.76 | 6.897 | 64 / 64 |

The 4K checkpoint process stalled during the switch to pinned workers. All threads were waiting with no CPU progress. Only that test was stopped. Exclude its partial results. The fresh-process host uses one pool throughout, including prefill, with observed masks 0 and 0x3ffc0. Pinning improved 4K over the slow unpinned run but lost at 2K. The unpinned 4K greedy control in the separate DFlash2 comparison reached 25.38 t/s. Keep pinning optional until repeated trials establish a consistent gain.

### Matched CPU decode comparison [M]

**Thermal limitation.** The owner reports throttling under sustained CPU load. The tests below did not log temperature or effective frequency. Their fixed order, back-to-back trials and six-second gaps between engines may have skewed the relative speeds. Treat the 24% gain as provisional. The revised matched runner uses six requested CPU threads in both phases, 512 input tokens and 64 outputs, one trial per engine and 90 s between engines by default. These are load precautions, not proof of thermal recovery. This shorter test cannot validate the 256-output result. Favor NPU prefill and evaluate accelerator-assisted decode against cooled CPU controls. Report shorter and longer tests separately.

**Decision.** Keep testing inside the current llama.cpp probes. A standalone engine needs a substantial repeatable decode advantage over both baselines. A proposed test is at least 25% over the faster correct median on multiple independent code and prose prompts, with reversed run order and no prompt-plus-generation regression. This one workload falls just short. Small differences around that threshold need replication.

**Hypothesis.** Longer generations may amortize DFlash2 setup and capture more predictable continuations. Runner and checker use raw output. No new llama.cpp changes. Compare the stock 56354d9 DLL with its own CPU build, GenieX v0.13.0 shipped llama.cpp libraries, TriDrake pleconv, then ple-flash with adaptive DFlash2 (cap 3, cutoff 0.55). All ran through guard.ps1 on external power in that fixed order. The first three use npuhost-series and the last uses npuhost-adapt. This compares backend stacks through the same timing protocol, independent of CLI defaults. Each gets a fresh process, three repetitions after warmup with memory cleared between cases, 12 CPU threads, mmap without repacking, the same 2,048 source tokens, 2,048-row micro-batch and 256 outputs. DLLs and thread counts checked. Exclude two preliminary stock launches, one missing the OpenMP runtime on PATH and one stopped for reporting zero requested threads.

| CPU stack, run order [M] | Median prefill t/s | Decode t/s in order | Median decode t/s | Median prefill + decode s | PPL / CPU prefix of 64 |
|---|---:|---|---:|---:|---:|
| Stock llama.cpp | 69.4 | 16.47, 16.84, 17.01 | 16.84 | 44.563 | 6.927 / 64 |
| GenieX | 67.4 | 15.49, 17.49, 16.20 | 16.20 | 46.183 | 6.927 / 64 |
| TriDrake greedy | 68.1 | 15.93, 16.22, 16.38 | 16.22 | 45.872 | 6.897 / 22 |
| TriDrake adaptive DFlash2 | 72.1 | 19.09, 21.00, 20.88 | 20.88 | 40.582 | 6.897 / 22 |

Adaptive led stock by 24.0% and GenieX by 28.9% on decode. Combined median time fell 8.9% vs stock. All trials passed the first-12 and 255-transition perplexity gates. TriDrake diverged at ID 23 from stock, so the models did different work later in generation. Each adaptive run kept 128 of 166 proposals in 128 calls. In the 20.88 t/s trial verification cost 10.292 s and draft work 1.967 s. These absolute rates were much lower than in the earlier 64-output sessions. The data do not separate order, power, thermal, text and output-length effects. Avoid extrapolating the percentage to earlier peak rates.

### Accelerator decode with limited CPU work [M]

**Prefer NPU greedy with blocking waits for low host demand on this input.** With the default operation batch size, three separate 256-output sampler cases gave 22.77, 22.26 and 22.09 t/s. The process used 0.028–0.058 CPU cores on average during decode. These are short runs. Sustained thermal behavior over hours, power draw, fan noise and a substantial throughput lead over both CPU baselines remain unproved.

Raw guard output · all trials and CPU comparisons · host generator · runner

Use Qwen4-35B-A3B UD-Q4_K_XL with lazy table loading, 2,048-row micro-batches, three host threads in both phases and 1,537 tokens of the same source prompt unless noted. The combined patch on top of PLE uses the HTP-only SSM windows and exposes the mixed features at five layers when requested. The driver and signed DSP code stay unchanged. No CPU model prefill is needed for the accelerator tests. Timings exclude model load, warmup and scoring. Process CPU ms/token counts kernel and user time across application threads using GetProcessTimes. It excludes other processes and is not an energy measurement.

| AC, 1,537 inputs [M] | Outputs | Prefill t/s | Decode t/s | CPU ms/token | PPL | CPU prefix /64 |
|---|---:|---:|---:|---:|---:|---:|
| NPU defaults | 64 | 788.1 | 23.29 | 40.527 | 6.928 | 64 |
| NPU blocking | 64 | 826.3 | 21.78 | 2.930 | 6.928 | 64 |
| NPU blocking, fresh repeat | 256 | 733.1 | 22.09 | 1.282 | 6.928 | 64 |
| GPU, x2 default | 256 | 414.9 | 19.42 | 26.733 | 6.952 | 17 |
| GPU, recordable queue enabled | 256 | 410.7 | 17.85 | 5.615 | 6.952 | 17 |
| NPU blocking, CPU draft weights | 64 | 328.9 | 20.52 | 26.367 | **6.771 fail** | 64 |
| Same with long-batch GDN change | 64 | 329.7 | 18.44 | 30.762 | **6.771 fail** | 13 |

- **Waiting for the NPU.** On supported drivers the host can poll for up to 50 ms by default. With `GGML_HEXAGON_OPPOLL=0` the process used 92.8% less CPU time per output in the 64-token pair. Decode fell 6.5%. The 256-output repeat took 2.96, 2.87, 2.79 and 2.96 seconds per 64 outputs, with no progressive slowdown in those four blocks.
- **Removing sampler work.** Run 5 orders four separate 256-output cases as sampler, direct ARM64 argmax, argmax, sampler, clearing memory between cases. The direct path finds the maximum with NEON then the first equal ID. It applies only to ordinary greedy sampling. Time in selection including pending waits fell from 419.3 to 37.2 ms across 512 outputs per method. Pooled decode barely moved from 22.51 to 22.57 t/s. Keep the general sampler.
- **Reducing NPU submissions.** The earlier profile split a 2,145-op decode into 2,048 and 97. Setting `GGML_HEXAGON_OPBATCH=2304` aimed to fit both. Run 6 repeated the same selection order, falling to 18.63–18.64 t/s with the sampler and 19.14–19.55 with argmax. Leave batching at default. Batch counts were not re-profiled in timed runs.
- **Reducing GPU submissions.** The x2 backend reported the recordable queue enabled with a limit of 4,096 commands under `GGML_OPENCL_RECORDABLE_QUEUE=1`. CPU time per token fell 79.0%, while decode fell 8.1%. The log confirms enablement only. The separate battery control gave 398.2 / 18.51 t/s, PPL 6.952 and 17 matching IDs. Run 7 hit the guard time limit during loading before printing module paths and is excluded.
- **Correctness limits.** The initial 512-token NPU control used ple-flash, 548.0 / 24.29 t/s and PPL 6.928 but matched only one token of the fresh six-thread CPU run at 65.1 / 21.30 t/s and PPL 6.927. Exclude it. At 1,537 use the existing CPU trace at 84.2 / 23.36 t/s and PPL 6.897 for IDs and perplexity only. Its 12-worker timings are historical. The first 64 matches do not establish equivalence of all 256 outputs.

**DFlash2 on an NPU target.** With CPU-resident draft weights and the target's shared head, the adaptive cap of three and threshold 0.55 accepted 39/48 proposals. Verification took 2,151.6 ms over 25 calls, draft work took 965.6 ms. Even perfect overlap at that cost would yield at most 29.7 t/s [E] on that trace, which failed perplexity. The first attempt to avoid GDN replay work in long single-sequence HTP batches with no pending tokens omitted an input needed by the setter. It hit a buffer assertion in warmup. The second attempt retains that input and leaves verification batches unchanged. It accepted 34/45 proposals in 30 calls. Both completed versions missed the PPL gate, so keep these variants experimental.

#### Why the draft failed the gate

Target-only controls vary the five feature exports and three rollback slots independently while using greedy decoding throughout. The same resident model served four fresh contexts. Each generated 64 tokens with the blocking NPU setting. The PPL change follows feature export even without a drafter or any rollback operation. The graph also reserves memory again on first use after enabling exports. That setup is charged to prefill here.

| Features | Rollback slots | Prefill / decode t/s [M] | CPU ms/token | PPL | CPU prefix /64 |
|---|---:|---:|---:|---:|---:|
| Off | 0 | 763.1 / 22.47 | 2.197 | 6.928 | 64 |
| Live tensor | 0 | 359.6 / 21.09 | 3.906 | **6.771 fail** | 64 |
| Live tensor | 3 | 362.9 / 21.54 | 1.953 | **6.771 fail** | 64 |
| Off | 3 | 779.9 / 21.68 | 2.441 | 6.928 | 64 |

**Fix on this input.** ple-tapcopy on top of ple-dispatch changes the feature output from the live activation to `ggml_dup(ctx0, cur)` in `src/models/qwen4exp.cpp`. This preserves the original activation's name, consumers and output flag. These measurements do not distinguish storage lifetime, fusion, naming or rounding as the underlying mechanism. With the same CPU draft configuration as run 4, PPL returned to 6.928 and all 64 IDs matched. The target accepted 44/52 proposals across 20 calls. Draft work took 1,105.0 ms and verification 2,056.9 ms. At unchanged acceptance, hiding draft work entirely would give a verification-only upper bound of 31.1 t/s [E] on this short trace.


#### Reducing draft overhead [M]

The NPU verified the same 1,537-token source prompt and generated 64 outputs on AC. The first pair isolates the process-local OpenMP setting. The next change moves the draft weights onto the NPU, then the row-based host passes feature row numbers to the draft context through a 75.04 MiB HTP0 buffer. The last case repeats the CPU drafter with more workers and the same zero block time. The verifier waits with OPPOLL=0 throughout. All use the private feature copy.

| Draft placement and wait | Host threads | Prefill / decode t/s | CPU ms/token | Kept / proposed | Calls | Draft / verify ms | PPL | Prefix /64 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| CPU, default OpenMP wait | 3 | 385.0 / 20.23 | 34.912 | 44/52 | 20 | 1105 / 2057 | 6.928 | 64 |
| CPU, KMP_BLOCKTIME=0 | 3 | 395.0 / 21.05 | 27.100 | 44/52 | 20 | 1031 / 2009 | 6.928 | 64 |
| NPU, same wait setting | 3 | 383.4 / 14.95 | 12.451 | 22/53 | 42 | 550 / 3728 | 6.928 | 13 |
| NPU, device feature rows | 3 | 286.6 / 15.57 | 13.184 | 22/53 | 42 | 539 / 3571 | 6.928 | 13 |
| CPU, KMP_BLOCKTIME=0 | 6 | 412.5 / 20.95 | 48.828 | 44/52 | 20 | 1060 / 1990 | 6.928 | 64 |

Zero block time requests that idle OpenMP workers sleep immediately. At three threads process CPU time per token fell 22.4% and throughput rose 4.1% in one pair. Six workers used 80.2% more CPU per token than three at similar speed. These timings do not count spin cycles directly. The NPU drafter reduced draft latency but more than doubled target calls. Both device variants matched just 13 IDs. Comparing CPU and NPU proposal logits on identical committed histories is a better next diagnostic than increasing the draft length.

**Next pipeline test.** Keep the three-worker CPU drafter with blocking NPU verification. Test batching deferred feature updates across no-draft steps, then isolate the cost of reusing the target output projection. The 21.05 t/s trace spent 2.009 s in verification and 1.031 s in draft work. To beat the 21.78 t/s blocking control by 25% on those 64 outputs requires reducing total time to 2.351 s, leaving roughly 0.34 s for all non-verifier work [E] at the same acceptance and verifier cost. This is a local engineering budget. A standalone engine still needs matched gains over stock llama.cpp and GenieX on independent prompts.


## 8. Build order

Each step has a number to hit before the next one starts.

| Step | Work | Continue if |
|---|---|---|
| 0 | Baseline the NPU with a 4-bit Qwen4, from our own code | **Done:** our code drives the signed library; 818.5 t/s at 2K with both patches, above the 600 target (§7) [M] |
| 1 | Fused Qwen4 CPU kernels (built on the GGUF's own format, not NPU tiles) | **Done, passed:** 37.4–38.3 t/s, 1.44 times GenieX, 4-token pass 43–45 ms [M]. The bar was: At least 30 t/s in real text generation and 1.25 times GenieX in the same session, **and a 4-token pass under 55 ms** (skeleton: 51 to 62; llama.cpp: 78). The earlier 120 GB/s target was not reached by the skeleton (101 to 112) |
| 2 | Sparse attention on the CPU: int8 pages, pooled index, index lists, ranged top-k, grouped attention | Partly there: exact parallel top-k and the 8-bit cache are in the engine [M]; a one-token pass takes 33.0 ms at a simulated 128K against 30.6 at 30K, and 37.0 ms with a full 512K cache (random contents, 10 GB of RAM left free). Bar: Decode at 128K within 10% of 8K; cache under 6 GB at 512K |
| 3 | Two-home weight store and SSD row reader | **NPU home done:** one copy of the experts, read by NPU and CPU, 8 GiB RAM left free [M]. GPU home done too: the CPU engine and the GPU compute from the same tiles in its memory [M]. Bar: One copy of the weights; under 34 GB in all at 512K |
| 4 | NPU and GPU prefill pipeline, tiled sparse attention | **Done, passed:** 1.32 to 1.42 times the NPU alone at 32K to 128K; 130,500 tokens in 2 min 32 s [M]. The bar was: at least 1.3 times the NPU alone; a 128K prompt in under 5 min |
| 5 | Checkpoints and saved contexts | A saved 512K context gives its first new token within 5 s |
| 6 | Drafting on the CPU; draft-ahead dropped (3% at best) | **Done, at the bar:** 1.50 times in the second full round (36.8 to 55.2 t/s), 1.43 in the first, which had one slow run [M]. The bar was at least 1.5 times decode without drafts |
| 7 | SSD paging with lookahead, only for 1M or several long contexts | Under 2 ms of SSD wait per token at 512K |
| 8 | Optional: split dense rows across CPU + NPU | Beats step 1 by 5% or more; the ceiling is 6% |

Steps 1 and 2 come first because they depend on no driver. Step 1 decides whether drafting can ever pay; step 2 unlocks every long-context number.

**Model file:** Unsloth `UD-Q4_K_XL`, 24.7 GB plus an 11.5 GB n-gram table. The formats inside a file matter more than its name, because neither the NPU nor the GPU can run experts stored as IQ4_XS. Read from the file headers [M]:

| File | Size, without table | Experts the NPU and GPU cannot run | Read per token |
|---|---|---|---|
| **Unsloth UD-Q4_K_XL** | 24.7 GB | **none** | 3.16 GB |
| QUASAR Q4_K_XL | 23.6 GB | **none** | 3.06 GB |
| AtomicChat AD-Q4-Quality | 24.3 GB | **none** | 3.01 GB |
| Unsloth UD-Q4_K_M | 23.7 GB | 2.3 GB | 3.25 GB |
| Unsloth UD-IQ4_NL | 21.6 GB | 6.9 GB | 3.07 GB |
| QUASAR Q4_K_M | 21.5 GB | 9.6 GB | 2.92 GB |
| ISTA GSQ-RCO Q4_K_S | 20.9 GB | 13 to 14 GB | 3.04 GB |

On one third-party test, divergence from the original was 0.0427 for QUASAR Q4_K_XL and 0.0439 for Unsloth UD-Q4_K_M. UD-Q4_K_XL was not in that test. [P] A 6-bit file does not fit on the NPU here: loading your Q6_K ran Windows out of commit space. [M]

For the engine itself, a custom pack with every expert in Q4_K and 8-bit hyper-connections would read about 2.6 GB per token. [E] Basalt measured 0.072 divergence for its own 4-bit pack (NVFP4), against 0.035 for 8-bit, with code much less affected than chat. [P]

## 9. Risks and what was not tested

- **512K was not run end to end.** llama.cpp's f16 cache and masks do not fit here, and its NPU attention stops skipping past 64K. Every 512K figure is an estimate built from kernels on made-up data, real picks at 32K and 120K, and SSD and engine measurements.
- **Quality beyond 32K is unmeasured.** Up to 32K an 8-bit cache changed perplexity by +0.01% ± 0.59% [M, 3,072 tokens of code and documentation]. The Qwen4 port reports +0.12% at 256K and +0.76% at 1M for its untrained lookahead [P]; that is not the same setup.
- **Lookahead recall on this file is untested.** Cheap predictors catch 26 to 30% of misses [M]. The port's untrained lookahead reached 98% core recall at 256K [P]; testing it here needs a hook in the model graph.
- **The SSD's 124,000 reads per second** may be a limit of one submitting thread. Several threads or I/O rings are untested.
- **Prefill at 512K takes about 18 minutes of full load.** Every run here was minutes long at most, on mains power. A thin laptop slows down on long jobs, and the estimate does not include that.
- **The NPU's mapping.** All 26 GB of weights stay mapped at once, so the earlier 3.5 GB limit does not apply to them. Mapping takes 24 s at start on one fast core, in the background while the CPU answers, and unmapping about 20 s at exit. [M] **The NPU can use a 512K-size cache, without the model loaded.** 5.32 GiB (513K tokens) mapped as "extended", like the weights: 60 reads of 178 MB took 8.3 ms each from 20 buffers and 7.8 ms from 2, while the CPU rewrote a third of the blocks before every read. No wrong value in 2,674 million (npugather `extended:5.32:60`). **It also works next to the loaded model.** A 4 GiB cache in 5 or in 2 buffers: 178 MB read in 8–10 ms, no wrong value, and a 1,537-token prompt took 1.8–2.0 s, as without it [M]. Earlier crashes came from two threads using the NPU library at once (the engine's heartbeat and the test) [E]. A second limit is the signed code's table of 64 mappings, of which the model takes 47–51. **Results after a crash do not count until Windows restarts.** Both times small jobs still worked, larger ones crashed, and a 32K attention test that had passed before failed. 15 quiet minutes did not help, a restart did. **Qualcomm's SDK headers** (6.7.0.0, from the trimmed archive that llama.cpp's guide links) describe extended mappings beyond the 4 GB range, state no size limit, and leave cache upkeep to the caller. llama.cpp's NPU code flushes the NPU's caches around every batch. That code also asks for read-only access; the header allows write access, but the code is signed and cannot be changed.
- **The NPU driver's sleep** (§4.6) returns after the laptop itself sleeps. The heartbeat relies on observed behaviour, and a driver update may change it.
- **GenieX and your build disagree.** GenieX's CPU decode dropped 25 → 19 t/s from 2K to 8K and your build's did not; GenieX's GPU was 25% slower on Qwen3.6. GenieX figures may not carry over to our own host code.
- **TriDrake depends on Qualcomm's binaries.** The NPU host library and the signed NPU library come from GenieX v0.13.0, and the precompiled Adreno kernels from Qualcomm under their own license. That license allows shipping the kernels in object code inside an application, not on their own, and forbids taking them apart; GenieX is under BSD 3-Clause plus a reference to Qualcomm's website terms; ready-made packages will contain its NPU files ([README](README.md#a-note-to-qualcomm)). And a newer llama.cpp needs a newer GenieX build or our own signing.
- **Pipeline stability and placement.** HTP0 events work in short trials but are unadvertised. The 2K pipeline exercises only four prompt micro-batches. Test longer runs with slot reuse. The SSM rewrite handles one sequence at 2,048 rows. The separate 255-token score does not exercise that rewrite.

- **Qwen4's multi-token pass is not profiled.** The profile in §2 covers one token. Step 1 should start with a 4-token profile.
- **Upstream's GPU code drifts slightly.** Its perplexity on 255 tokens of code was 2 to 4% above the CPU's and NPU's; Qualcomm's x2 branch matched them (6.95). Use the x2 branch's GPU code, and check quality on longer text before the GPU takes layers in the pipeline.
- **Mixing library versions works today but can break silently.** The x2 branch's GPU library (18 December) runs beside GenieX's libraries (6 December) only because their shared interfaces match. Recheck the operation numbering, tensor layout and imported functions whenever either side changes.
- **NPU + GPU in one process leaves little commit space.** With your usual apps open, free commit fell to 1.0 GiB; the page file is managed automatically, but a guard floor of 2 GiB stopped the run.
- **Draft acceptance** depends on the text. The CPU observations in §7 cover two prefixes of one code file.
- **NPU and GPU memory share one limit,** 31.6 GiB, two thirds of the RAM. Above it the GPU can return wrong values without any error, and the NPU slows down or stops. Every program that uses the GPU counts, not only ours. [E, fits all runs in [docs/GPU.md](docs/GPU.md#memory-shared-with-the-npu)]
- The GPU read rate is the best of two access patterns, so its true peak may be higher.
- **Large pages are untested.** They could shave TLB misses off weight streaming, but need a Windows policy change to try.

## 10. Where the numbers come from

The measurements in this document were made with small programs and logs from the work on TriDrake. They are not in this repository: they depend on one machine's paths and were never meant to be used again. What is meant to be repeated is in `tridrake-lab` ([docs/TESTING.md](docs/TESTING.md)): accuracy against llama.cpp, speed of reading and writing, single layers on NPU and GPU, long texts.

## Sources

- Model: [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B), [Unsloth GGUFs](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF), [QUASAR GGUFs](https://huggingface.co/QUASAR-QAT/Qwen4-35B-A3B-GGUF), [third-party quality test of 61 files](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-GGUF)
- Strata: [how it works](https://github.com/Niko1221/Strata/blob/main/docs/HOW_IT_WORKS.md), [Qwen4 page](https://github.com/Niko1221/Strata/blob/main/docs/QWEN4_35B.md), [Snapdragon request #6917](https://github.com/Niko1221/Strata/issues/6917)
- Basalt: [Qwen4 page](https://github.com/jesdga95/basalt/blob/main/docs/models/qwen4-35b-a3b.md), [precision](https://github.com/jesdga95/basalt/blob/main/docs/precision/qwen4-35b-a3b.md)
- MFlashKV: [paper](https://arxiv.org/abs/2612.09588), [code](https://github.com/MiniMax-AI/MFlashKV), [MiniMax announcement](https://www.minimax.io/blog/mflashkv-open), [Qwen4 port](https://github.com/SaladDay/qwen4-mflashkv), [training-free lookahead on a Mac](https://github.com/LusmicSam/mflashkv-mac-findings); coverage by [StorageReview](https://www.storagereview.com/news/minimax-mflashkv-open-source-kv-cache-nvme-ssd) and [Pandaily](https://pandaily.com/minimax-mflashkv-opensource-ssd-kv-cache)
- Related KV offloading: [KVSwap](https://arxiv.org/html/2511.11907v2), [SolidAttention](https://www.cs.fsu.edu/~awang/courses/cop5611_f2026/fast26-solidattention.pdf), [LMCache](https://arxiv.org/html/2510.09665v2), [InstInfer](https://arxiv.org/html/2409.04992v1), [KVNAND](https://arxiv.org/html/2512.03608v1), [Tutti](https://arxiv.org/pdf/2605.03375), [FlashOffloading](https://arxiv.org/pdf/2611.07542), [KV cache survey](https://arxiv.org/html/2412.19442v3)
- Qualcomm's fork: [qualcomm/llama.cpp](https://github.com/qualcomm/llama.cpp), branch `opencl/x2-unified-everything`; [IWOCL 2026 talk on the llama.cpp OpenCL backend](https://www.iwocl.org/wp-content/uploads/IWOCL-2026-Wang-Llamacpp.pdf); [Adreno OpenCL backend announcement](https://www.qualcomm.com/developer/blog/2024/11/introducing-new-opn-cl-gpu-backend-llama-cpp-for-qualcomm-adreno-gpu)
- NPU: [GenieX v0.13.0](https://github.com/qualcomm/GenieX/releases/tag/v0.13.0), [llama.cpp Hexagon internals](https://github.com/ggml-org/llama.cpp/blob/master/docs/backend/snapdragon/developer.md)
- Published runs on this chip, including power: [Snapdragon-X2E94100](https://github.com/mastroiannim/Snapdragon-X2E94100/blob/HEAD/docs/COMPATIBILITY.md)
- Bandwidth rating: [Tom's Hardware](https://www.tomshardware.com/pc-components/cpus/qualcomms-new-snapdragon-x2-elite-extreme-and-elite-chips-for-pcs-stretch-up-to-a-record-5-ghz-3nm-arm-chips-sport-new-oryon-prime-cores)
