# The reader for a model that does not fit

When the weights and the cache do not fit in what NPU and GPU may use, TriDrake has three ways to read a text. `--stream` is this one, and it is the only one that both fits and gives the CPU's numbers on every file tested.

| | how | measured here |
|---|---|---|
| the CPU alone | every layer on the CPU | 111 to 145 tokens/s, the reference |
| `--npu-cpu` | the experts of every layer in RAM, the CPU computes them, the NPU does the rest | 599 to 773 tokens/s, but **+46.7 %** on some Q4_0 files ([NPU.md](NPU.md#the-experts-on-the-cpu-for-computers-with-32-gb-m)) |
| `--stream` | the CPU reads the first two layers, the NPU the other 38, shifting the ones between them into its own memory | **610 to 688 tokens/s, +1.2 to +2.7 %** |

All numbers: X2E-88100 with 32 GB, Huihui's Q4_0 file (19.9 GB, experts q4_0), `--check --npu --ctx 4608`, 4,096 tokens. The CPU-only read of the same text in the same process is the baseline, because this machine drifts by 30 % between runs and the ratio does not.

## The three ranges of layers

Decided at open time from the room the NPU has (`src/accel/room.h`, `layers_for_cpu()`):

```
layer   0        2                     16                              40
        |--------|----------------------|-------------------------------|
        |  CPU   |  streamed in slots   |  resident in the NPU's memory |
        | 2 lay. |      14 layers       |          24 layers            |
        |--------|----------------------|-------------------------------|
           |              |                            |
     the engine   2 slots for each kind of       one graph, all 24
     (tiles in    layer, refilled as the         layers, built once
      RAM)        batch goes down the stack      per batch
```

- **`cpu_layers`** comes from `layers_for_cpu()`: how many layers the CPU must read so that the rest fits in what NPU and GPU may use.
- **`stream_from = 2`**: the n-gram layer and the one before it stay on the CPU, so the reader never builds a one-layer graph that starts from the embedding. That graph is where `--npu-cpu` goes wrong (below).
- **`resident_from = cpu_layers + SLOTS`**: each slot costs one layer of the NPU's memory, so the NPU holds as many layers as before, fewer by the number of slots.
- **The experts are shared, not copied.** A weight's NPU layout (`math/tiles.h`) is also the layout the CPU reads experts in, so `Model::share(at, from, to)` gives the engine the NPU's own tiles for the resident layers and its own for the CPU's. No weight lies in memory twice.

## How the NPU reads the shifted-in layers

The 13 layers the CPU would read cost it 0.21 ms a token each, the NPU's 0.013. So it pays to let the NPU read them too, out of a **slot**: one layer's worth of the NPU's memory, refilled with the next layer's weights as the batch goes down the stack (`src/npu/part.cpp`, `make_slots`).

```
batch of 1,568 tokens, layer by layer through the streamed range:

  copy(l+1)  ......... (another thread, memcpy, no library call)
  graph(l)   ..... (the device reads the slot of l, writes the streams for l+1)
  ...
```

- **Two slots for each kind of layer** (DeltaNet and sparse), taking turns, so the next layer of a kind goes into the slot the running graph is not reading.
- **The copy calls into no library.** `Session::Use` is the lock that keeps two threads out of the library, and a copy that took it would wait for the graph; `stream_copy()` is the same refill without it. That is why the images had to come first.
- **An image of each shifted-in layer** is taken the one time the library reads that layer and kept (0.45 GiB each, once per process): a refill is then a 59 ms copy instead of a 250 ms repack. Those images are also what the CPU writes with (`share_images`, `Model::share(..., verify = false)`), so they cost no more RAM than the tiles they replace — which is what made the mode fit on 32 GB at all: 6.8 GiB of images against the 7.4 GiB of tiles they stand in for.
- **A batch as large as one graph of the NPU takes** (1,568 tokens), because a copy and a graph build are paid once per batch and do not grow with the tokens in it.

## How the CPU keeps up

```
batch j:    [ the CPU's pass for j+1 ]  (a thread, Engine::save() taken before it)
            [ the NPU: 14 streamed layers + 24 resident ]  (main thread)
batch j+1:  join, consume, repeat
```

The CPU's layers of batch *j+1* need nothing the NPU produces, only the CPU's own state, so they run while the NPU takes batch *j*, into the other half of `flow`. `Engine::save()` before the pass and `Engine::load()` if it is not consumed — a full cache, a stop, or a batch of a different size all leave the engine where it was — and `Reader::read_finished()` does that at the end of a read, however it ends. The output is bit for bit what the serial path gives.

## What each step was worth [M]

Measured on the same file and context, 4,096 tokens, two runs each:

| | read | perplexity |
|---|---:|---:|
| CPU alone | 111 to 145 tokens/s | the reference, 4.278 |
| the CPU's prefix read whole, no slots | 257 to 334 | -0.8 ± 2.7 % |
| slots, repacking every refill out of the file | 129 to 139 | +4.0 to +4.9 % |
| + an image of each layer, so a refill is a copy | 351 | +2.2 ± 3.0 % |
| + the copy overlapped with the graph | 407 | +2.2 ± 3.0 % |
| + batches of 1,568 tokens instead of 512 | 471 to 481 | +1.2 ± 2.9 % |
| + the CPU's next pass overlapped with the NPU | **610 to 688** | **+1.2 to +2.7 %** |

### At a longer context, against the split [M]

The same check, with its text read to 12,288 tokens instead of 4,096 (`READ` in `apps/tridrake/check.cpp`), `--ctx 16384`:

| | read | vs CPU alone | perplexity |
|---|---:|---:|---:|
| CPU alone | 103 to 121 tokens/s | 1.0× | the reference, 2.502 |
| `--npu-cpu` (the split) | 569 | 5.5× | +1.5 ± 1.5 % |
| `--stream` | **784** | **6.5×** | +1.4 ± 2.9 % |

At 4,096 tokens the two are the same speed (5.3× and 5.4× the CPU read of the same process); at 12,288 the streamed read is about a fifth ahead. The likely reason [E] is the split's 17.8 GiB of expert tiles no longer sitting comfortably beside the cache of a longer text, while the streamed read keeps 24 layers in the NPU's memory and 15 images in RAM (9.0 GiB in all). One run each, so treat the fifth as an indication rather than a measurement.

## How long a context it takes [M]

The NPU sees its cache and working memory through one address window of 3,000 MiB (`NPU_WINDOW`, `src/npu/device.h`); the weights are mapped outside it. A longer context moves layers from the resident range into slots, which costs no window space at all — so the window holds the same state and the mode goes on. `--check --stream --npu`, 4,096 tokens read:

| `--ctx` | the NPU's plan | read | perplexity |
|---:|---|---:|---:|
| 16,384 | 23 resident, 15 streamed | 631 tokens/s | +3.8 ± 3.1 % |
| 32,768 | 22 resident, 16 streamed | 657 | +3.4 ± 3.1 % |
| 65,536 | 21 resident, 17 streamed | 576 | +3.9 ± 3.3 % |
| 131,072 | 18 resident, 20 streamed | 555 | +6.1 ± 4.6 % |

- **The slots must not be counted against that window.** They are weights, allocated from the same buffer type as the resident ones, and mapped outside it; counting them (`state + working + slots`) refused every context above 32,768 with "the context is too long for the NPU's address window" while the split, which has no slots, took 131,072 without trouble.
- **The accuracy drifts up with the number of streamed layers**, from +1.2 % at 4,096 tokens and 15 of them to +6.1 % at 131,072 and 20. Every streamed layer is a one-layer graph, and a chain of them does not give quite what one graph over all of them gives. This is the cost to watch if the mode is used at long contexts.

## Why the NPU cannot simply be given more memory [M]

The DSP reads nothing that the fastrpc driver has not mapped into its domain, and those mappings come out of the aperture Windows reserves for NPU and GPU: `SharedSystemMemory` from DXGI, 15.81 GiB on this 31.6 GiB machine, the same number TriDrake reads as its limit (`src/accel/room.cpp`).

- **Lending memory does not get round it.** The driver does lend its own heap (`rpcmem_alloc2`), and Windows does not count it, but `fastrpc_mmap` refuses the fifteenth GiB with `0x200` all the same: 14.7 GiB of mappings work, 15.7 do not.
- **The DSP's working memory comes out of the same aperture:** `HTP_OP_MAX_VMEM_DEFAULT` is 3.125 GiB, which is why one graph reports `vmem 3347095552`.
- **So the aperture holds about 32 layers' worth:** 24 resident, 4 slots and the DSP's working memory. Spending it on one slot for each shifted-in layer would mean no copies at all, but 8 layers left for the CPU, and at 0.21 ms a token against 0.013 that comes to about 476 tokens/s — worse than the 610 the present balance gives.

## What is known to be wrong

- **`--npu-cpu` gives +46.7 % perplexity on files like Huihui's Q4_0**, where `hc_*` are Q4_0 and `per_layer_token_embd` is small. On Tiiny's file, whose `hc_*` are BF16, the same code gives -0.10 %. The first mixin of layer 0 comes out 31.47 against the CPU's 23.86, before any expert runs and with nothing but the embedding as input. This reader never builds that graph, which is why it is unaffected.
- **The streamed read is 1 to 3 % above the CPU's perplexity**, where the plain partial mode is 0.8 % below. It moves with the configuration rather than with the number of streamed layers, so it looks like noise around 1 to 2 %, but it is not zero.
- **A cold first read repacks the shifted-in layers out of the file** (about 3.7 s) because no images exist yet; the numbers above are after a warm-up, as `--check` does it.
- **The GPU is not used** in either mode, on purpose: it shares its memory with the NPU, and with the GPU on, 7 more layers would move to the CPU.

## The decision tree

```
The model does not fit in what NPU and GPU may use (14.9 of 19.9 GB)
│
├─ Let the CPU read some layers whole ──────────────────────────────── 2.2–2.6× CPU, −0.8 %
│   └─ which ones?  the first ones: the NPU takes one graph over the rest,
│      and the CPU's tiles are the NPU's layout, so nothing is duplicated
│
├─ Also let the NPU read those layers, out of slots ─────────────────── 4.5–5.3× CPU, +1.2…+2.7 %
│   ├─ how many slots?  two for each kind of layer — one would mean writing
│   │   into the memory the running graph reads
│   ├─ what refills a slot?
│   │   ├─ repack from the file ............ correct, 129 tok/s
│   │   └─ copy an image taken once ........ 351 tok/s, and it serves as the
│   │       CPU's tiles too, so it costs no more RAM than they did
│   ├─ when does the copy run?  on another thread, while the device computes
│   │   the layer before it (a copy is 59 ms, a graph 20 ms)
│   └─ how many copies in flight?  one.  Two and three measured the same:
│       the copies and the device's own weight reads share one bandwidth
│
├─ One slot for every streamed layer, so no copies at all?  ─────────── no
│   the aperture holds ~32 layers' worth; 40 do not fit, so 8 would fall back
│   to the CPU, and a CPU layer costs 0.21 ms a token against 0.013:
│   about 476 tok/s, worse than 610
│
├─ Slots in memory the driver lends, which Windows does not count?  ─── no
│   the driver does lend it and the counter does not move, but the device
│   cannot map past its aperture (14.7 GiB work, 15.7 fail)
│
└─ Reuse a streamed layer's graph between batches?  ────────────────── no
    a graph's build is 3 ms of a 2,450 ms batch, and the mask makes it
    depend on the batch's position
```

## With the GPU's attention (--gpu-attn)

`--stream --gpu-attn` (or `--gpu-attn-q4`) puts the sparse layers' attention on the GPU, with its cache in the
GPU's memory, which the CPU sees too: the stream reader hands that cache to the engine and copies no keys or
values at hand-over. The NPU's window then holds no cache, and at a raised graphics limit `--gpu-attn-q4` reads at
262,144 tokens where `--stream` alone runs out of RAM. Measured numbers are in [NPU.md](NPU.md#reading-a-streamed-model-with-the-gpus-attention---stream---gpu-attn).
Asked for, `--stream` is used even where the model fits, keeping as many layers resident as the room allows.

A slot holds one kind of layer: its list of tensors and their types. A file whose layers differ in type (the
Uncensored Q4_0: experts q4_1 and q4_0, `attn_q` q6_K and q4_0) has a kind per such layer, and a kind that occurs
once in the shifted range gets one slot. More kinds than slots is refused ("too many kinds of layers for the
memory that is left").
