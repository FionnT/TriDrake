# Architecture

TriDrake runs Qwen4-35B-A3B on a Snapdragon X2 Elite Extreme. It gives each processor the work it does best, on one copy of the weights and one copy of the conversation's keys and values.

This page says what the parts are, who owns what, and which rules hold everywhere. Measurements and the reasons behind them are in [DESIGN.md](../DESIGN.md), [NPU.md](NPU.md) and [GPU.md](GPU.md).

## Who does what

| Processor | Work | Why |
|---|---|---|
| NPU | Reads prompts alone with `--npu`, without our GPU library, and with contexts above 262,144 tokens if the CPU writes: batches of up to 2,048 tokens | 600–930 tokens/s, quiet. A single token costs almost as much as a small batch |
| CPU, 12 fast cores | Writes: one to eight tokens per pass. Also reads messages of up to about 90 tokens | Lowest delay per pass, and it can skip what sparse attention does not pick |
| CPU, efficiency cores | Reads n-gram rows from the SSD, copies state | Never waits on the fast cores |
| NPU and GPU together | Read prompts: the NPU computes layers 0 to 26 of a batch, the GPU the other 13 while the NPU is at the next batch ([GPU.md](GPU.md#together-with-the-npu)) | 1.3 to 1.4 times the NPU alone on long texts, slower than it below about 3,000 tokens |
| GPU | Reads prompts alone with `--gpu` ([GPU.md](GPU.md)) | About half the NPU's speed, nearly the same at every length, and ready after 17 instead of 60 seconds |
| GPU | Writes in the quiet mode, the default for contexts of up to 262,144 tokens and, with [enough memory](GPU.md#memory-shared-with-the-npu), for longer ones, draft model included ([GPU.md](GPU.md#writing)) | About as fast as the CPU with drafts, 10% slower without, for less than half the power. The GPU then holds all layers, and the NPU reads as many of them as there is room for, [in the GPU's memory](GPU.md#reading-with-the-npu-writing-on-the-gpu). The cache begins small then and grows |

## Layers

A module may use the modules above it in this list, never those below. Everything is in the namespace `tridrake`.

| Folder | Holds | Knows nothing about |
|---|---|---|
| `src/base` | Clock, large buffers, thread team, leaving in good order, whole UTF-8 characters, command-line and environment options | models |
| `src/math` | NEON functions, block formats, matrix products, NPU tile layout, rotary positions | layers, threads |
| `src/model` | Dimensions, GGUF files, the weights of every layer, token text. `formats.h` brings every number format to the few that the processors use ([MODELS.md](MODELS.md)) | how a pass is computed |
| `src/cache` | Keys and values of the conversation, 8-bit storage | who writes them |
| `src/cpu` | One pass over 1 to 32 tokens: hyper-connections, DeltaNet, attention, experts, n-gram layer, output head | the NPU |
| `src/draft` | DFlash2 drafter on the engine's threads | the NPU |
| `src/accel` | What NPU and GPU share: the model's layers as ggml operators (`LayerGraph`), weights and state in the device's memory, the lock on its library, one device with its range of layers (`Part`), memory that one device lends the other (`lend.h`), how much of it there is (`room.h`), reading in batches with one part or two, the hand-over (`Reader`, `GraphReader`) | which device it is |
| `src/picture` | Pictures: unpacking files with Windows, scaling, the encoder as ggml operators on any of the three processors, and `Eyes`, which encodes a picture just before its pieces are read | how the text is read |
| `src/npu` | GenieX's library: its settings, heartbeat, address window, and a graph cut into pieces for long texts ([NPU.md](NPU.md)). Also the reader that runs llama.cpp's graph | the GPU, who decides |
| `src/gpu` | ggml's OpenCL library with our changes: loading it, its settings. And our own GPU programs for writing, which work in its memory ([GPU.md](GPU.md)). `compiled` keeps them in the user's profile between starts, the only file that TriDrake writes unasked | the NPU, who decides |
| `src/run` | Opening everything in the right order (`Host`), choosing the reader, writing with drafts, tokenizer, chat format, sampling | kernels |
| `src/serve` | The local server: OpenAI and Anthropic formats, tool calls, the queue ([SERVER.md](SERVER.md)). Only `serve.cpp` touches the engine | how the model is run |
| `apps` | `tridrake` (for people), with its window in a process of its own (`front.h`) and its self-test (`check.h`), and `tridrake-lab` (measurements and accuracy checks) | |
| `tests` | Unit tests (no model needed) and scripts for the model tests | |

## State of a conversation

| Part | Size | Owner |
|---|---|---|
| Keys and values, 10 layers | 10,880 bytes per token in 8 bits | The reader (NPU or GPU) when there is one, else the engine. `KvCache` hides which |
| Index keys (which blocks to attend to) | 640 bytes per token, pooled by four | CPU engine; made from the NPU's own index at the hand-over |
| DeltaNet matrices, 30 layers | 63 MB, fixed | each processor its own, copied at the hand-over |
| Short convolution histories | 11 MB, fixed | same |
| Draft model cache, last 4,096 tokens | 10 MB, fixed | drafter |

A saved conversation (`src/run/saved.h`) is this table plus the tokens, written as it lies in memory. It also holds a fingerprint of the weights, made from samples of every tensor, and is refused with any others. Before that, `Engine::settle` applies the updates of accepted guesses that otherwise wait for the next pass.

**Keys and values only ever grow.** Row i belongs to token i. A pass writes rows at or behind the committed length and never changes an earlier row. So wrong guesses need no clean-up, and a snapshot does not copy the cache.

**One cache, two writers.** The reader's cache tensors lie in memory that its device has mapped and the CPU sees like any other. What follows says NPU, but holds for the GPU as well. At the first hand-over the engine switches from its own memory to these tensors (`KvCache::attach`). From then on:

- Only one of the two works on a conversation at a time. `PromptReader` decides which.
- The engine writes the answer behind the prompt. Before the NPU reads on, it takes over the rest of the engine's state (`Reader::take`, 2 ms).
- When another conversation starts on the CPU, it overwrites rows that the NPU still counts as its own. `Engine::wrote_from` remembers the first row written, and `Reader::known` then tells the NPU to start again. Without this check it would go on from another text's keys, without any error message.

**Pictures are tokens too.** Every piece of 32 x 32 pixels gets a number above the vocabulary (`FIRST_PIECE` in `src/model/pictures.h`), and no two pieces of different pictures share one. So everything that compares texts works without knowing about pictures: what has been read already, waiting conversations, remembered places. The numbers hold for one run of the program; a saved conversation also contains a list of its pictures. Three places treat pieces differently:

- Instead of a row of the embedding table, a piece brings its vector from the encoder. The n-gram layer sees the placeholder word instead.
- A piece has a position in three directions: time, row and column. The text after a picture goes on behind its longer side. A piece's row in the cache is still its place in the text. Texts without pictures take exactly the way they took before.
- The vectors may be forgotten (`Eyes::rest`), the numbers never are. When a conversation has to be read again, its pictures are encoded again, because clients send them with every request.

## Rules that hold everywhere

1. **One thread at a time in the NPU library.** It has one unlocked queue per device, also across separate backends. Every call holds a `Session::Use`. Breaking this rule crashed the NPU four times. The GPU library follows the same rule.
2. **At most 64 mapped NPU buffers,** or the signed NPU code aborts and the NPU can stay unusable until Windows restarts. The model takes about 50, so new data goes into a few large buffers.
3. **Never leave while the driver is mapping.** Ending the process then can jam the NPU until Windows restarts. So `tridrake` runs as [two processes](#two-processes), and nothing may end the second one by force. Code that has to give up calls `leave()` (`src/base/leave.h`), never `exit()`: it waits for the start-up, takes the processors from the other threads and gives the memory back first. And whatever can be wrong with the files is checked before the driver begins.
4. **Results do not depend on the pass width.** A token's logits are bit-identical whether it is computed alone, in a group or behind wrong guesses. This is what makes drafting exact. It holds for the CPU engine, `tridrake-lab widths` checks it, and since 26 December for writing on the GPU, checked by the lab's `write` and `recurrence` jobs ([how](GPU.md#the-same-result-at-every-width)). The two do not agree with each other to the bit, because they round differently.
5. **Threads wait, they do not spin for long.** A waiting thread of the team stays awake for up to about 1 ms and then sleeps. A pass has hundreds of hand-overs, and waking a thread takes longer than most of these waits: with 5 microseconds instead, writing was typically 4 to 8% slower on five texts, at the same CPU energy per token [M]. The other exception is `Awake`: one efficiency core stays busy while NPU or GPU work, because the memory is slower otherwise ([GPU.md](GPU.md#the-memorys-clock)).
6. **Store in 8 bits, calculate in 16.** The cache is Q8_0, but queries keep 16 bits. With 8-bit queries the attention error grows from 0.3% to 1.3%.
7. **Stay inside the NPU's address window.** The index, the working memory and, up to 128K of context, the cache share about 3.2 GB; weights and longer caches are mapped outside it, where the NPU can only read. Working memory grows with context times batch. Before any work, `LlamaReader::fits` or `NpuGraph::measure` checks the real sizes, because what does not fit crashes it. Between batches it also stops when free memory falls below `min_free`. That is no failure: the CPU goes on from what has been read, and the reader takes over again as soon as there is enough memory (`Reader::shortage`). The same holds when other programs use up the graphics memory for a while.
8. **No silent fallback in tests.** A failed NPU read makes a measurement fail. Only the `tridrake` app may go on with less, the NPU without the GPU or the CPU alone, and it says so.
9. **NPU and GPU memory together stay below Windows' limit,** 31.6 GiB on a laptop with 48 or 38.1 if it [has been raised](GPU.md#memory-shared-with-the-npu), and a page that both use counts twice. Above that, the GPU has returned wrong values without an error, and the NPU has slowed down or stopped ([GPU.md](GPU.md#memory-shared-with-the-npu)). A reader for the whole model takes about 26 GiB, so TriDrake never opens two of them. Reading together, each device holds only its own layers, 26 to 28 GiB in all, and the context is limited to 262,144 tokens.

## Updates

`src/run/update.*` and `apps/tridrake/offer.*`. The first process asks before the second one starts, so nothing is loaded yet and the NPU is not touched.

- **Who is asked:** only somebody at a window. Without one, with a single question, with `--check` and in a build from source, TriDrake does not go to the internet.
- **The question to GitHub** is one `HEAD` request to the page of the latest release, whose answer names the version. The start waits for it for 1.5 seconds at most.
- **`package-files.txt`** lists a package's files with their checksums (`Write-PackageList` in `tests/package/package.ps1`). The new version is unpacked beside the old one, compared with its list and started with `--help` before anything is moved.
- **The exchange** moves what the old list names to `previous-version` and then what the new one names into its place. If one file cannot be moved, all go back. Files that no list names are the user's. After the model has loaded, `previous-version` is deleted, except what the user has changed in it.
- **What it does not protect from:** the checksum comes from the same place as the package. Whoever could publish a release could publish a bad one, so TriDrake never updates without a yes.

## Flow of one answer

1. `Chat` turns the message into tokens that only extend the conversation, pictures included. `Eyes` encodes those that are about to be read. `PromptReader` compares the new text with what each processor already holds, estimates both times and picks one.
2. If the NPU reads (`Reader::read`): it first takes over the engine's state if the engine is further than itself (`Reader::take`), then reads the new tokens in batches of up to 1,568 (GPU: 512; both: 1,536, which the GPU takes in halves). Then the hand-over (`Reader::give`): 66 MB of fixed-size state, the index keys and the drafter's features are copied, keys and values stay where they are.
3. `generate` writes: the drafter proposes up to 4 tokens (up to 6 when the GPU writes), one pass checks them, the right ones are kept. With random sampling a guess is right if it is the very token that was drawn, so drafts change neither the text nor its probabilities.
4. The next message continues from the CPU's state, on either processor. Nobody reads anything twice.

Other conversations wait on the `Shelf`, but part of their rows stays in the cache until somebody overwrites it. So whoever moves the engine into another cache calls `Engine::cache_moves` first, which puts these rows aside. And a place that is remembered without the scores for the next word (`Place::scored`) is never the end of a read.

## Two processes

Windows ends a program five seconds after its window was closed, and at once in Task Manager. The driver of the NPU needs longer to take the model's memory or to give it back, and being ended in the middle can leave the NPU stuck. So when the NPU is used, `tridrake.exe` starts itself a second time, without a window (`apps/tridrake/front.cpp`).

- **The first process** owns the window. It passes on what is typed and written, and Ctrl+C. It never touches a processor, so it can be ended at any time.
- **The second one** does all the work. When the first is gone, for whatever reason, it stops as after Ctrl+C and gives everything back in peace. It asks Windows to wait before signing out or shutting down.
- **Marks in the text** keep the order: a byte 5 means "now a line may be typed", a byte 4 "everything is said". Then the user can go on, while the second process needs up to a minute more. If TriDrake is started again in that time, it waits for the memory.
- **Files and pipes** go to the second process directly. If no window is involved, the first process stays until the second has ended, because programs that start it may rely on the memory being free then.
- **If Windows does not start the second process,** the first one does the work without the NPU and says so.
- **A stuck NPU** makes its library end the process. If that happens before anything was said, the first process starts the second once more, without the NPU.

`TRIDRAKE_FRONT=0` keeps everything in one process, `1` uses two even without the NPU. `tridrake-lab` always is one process and runs under the guard.

## Going back

The engine can go on from its last token, but not from an earlier one: the DeltaNet layers keep one state, not one per token. A chat program that asks for another answer, or whose user changes the last message, would make it read everything again. So with `PromptReader::marks` set, as the server does, the ends of the last two prompts are kept (`Place`): the fixed-size state, the scores for the next token and the drafter's cache, 85 MB each. Keys and values need no copy, because rows behind the mark are simply written again. `take` then copies all index keys, since the NPU's own belong to the other text.

A read can also be stopped between two batches (`PromptReader::stop`), when nobody waits for the answer any more. The NPU remembers how far it got.

## Guesses copied from the text

When the model changes a file or corrects a text, most of the answer already stands in the prompt. So before the draft model is asked, `Copies` (`src/draft/copies.h`) looks for the place where the last eight tokens stood before, and what followed them then becomes the guess: four tokens, or up to seven if at least twelve are the same. After a wrong copy twice as many tokens must be the same, up to 32, until one is right again. The guesses are checked like all others, so the text stays the same; only the speed changes.

Measured on 25 December with Tiiny's version, the CPU writing with drafts, the same program with and without copies [M]: a Python file with two names changed 119 instead of 102 tokens/s, the same file with one more parameter 110 instead of 94, a corrected text 107 instead of 93, a new story 58 with and without. If the GPU writes, a pass has room for four guesses. `--no-drafts` switches copies off too; without a draft model they still work.

## Several conversations

The engine works on one conversation at a time. The others wait on a shelf (`Shelf` in `src/run`), so that nobody has to read them again when their next message comes. The server uses this; in the terminal there is one conversation.

- **Everybody uses the cache from row 0 on.** A conversation that is put aside leaves its rows where they are. Before the next one writes to them, `make_room` copies away just the rows it needs, 2,048 at a time. A short question beside a long text moves 24 MB, not the whole text.
- **What waits:** the tokens, one `Place` for the end and those for the last prompts, and the rows that were moved, 11.5 KB per token.
- **`PromptReader` decides.** It takes the conversation of which most can be used again. The old one is put aside if at least 1,000 of its tokens would otherwise be lost.
- **When memory is short,** the conversations go first that are quickest to read again and have waited longest. The shelf takes 4 GiB at most (`--keep`) and always leaves 3 GiB free.
- **It is quick:** 0.02 to 0.28 s with conversations of 61,300 and 107,800 tokens [M].
- **After a return** the reader takes over the engine's state like after any answer. The result is the same to the bit as without the detour; `tridrake-lab`'s `talk` job checks it.
- **Not kept:** a text of which the reader has read only a part when its client left, once another conversation starts.

## Porting to another system

TriDrake runs only under Windows so far. Nobody has built or tried it on Linux; this list comes from the code.

**What can stay.** The engine's arithmetic, the drafter, choosing the reader, the shelf, the prompt format, both APIs and the chat page are plain C++20 with NEON, and JavaScript. Two interfaces decide who computes, and a new processor is one more version of each: `Reader` (`src/accel/reader.h`) reads prompts and hands its state to the engine, `Writer` (`src/cpu/writer.h`) computes the passes of an answer.

**What is tied to Windows:**

| What | Where |
|---|---|
| Memory for large buffers, sleeping and waking of the engine's threads, fast and efficient cores, clock wishes | `src/base/buffer.h`, `team.h`, `cores.cpp`, `awake.h`, `src/cpu/engine.cpp` |
| Mapping the model file, reading many pieces of the n-gram table from the SSD at once | `src/model/weights.cpp`, `src/base/file_pieces.cpp` |
| How much memory is free, and how much of it NPU and GPU may take | `src/accel/room.cpp`, `reader.cpp`, `src/run/host.cpp`, `shelf.cpp`. The limits and the double counting are Windows' own, so the rules in `room.cpp` have to be measured anew |
| Two processes, leaving in good order | `apps/tridrake/front.cpp`, `src/base/leave.cpp`. First find out whether the NPU's driver needs them there |
| Loading libraries at run time | `src/gpu/cl.cpp`, `src/gpu/device.cpp`, `src/npu/borrow.cpp`, and `/DELAYLOAD` in `CMakeLists.txt` |
| Unpacking pictures | `src/picture/image.cpp`, with Windows' own decoders |
| Saved conversations, kept GPU programs, network addresses, the report of `--check`, the console | `src/run/saved.cpp`, `src/gpu/compiled.cpp`, `src/serve/addresses.cpp`, `apps/tridrake` |
| The build, the memory guard, the package | `CMakeLists.txt` asks for clang-cl; the scripts are PowerShell |

**An order that gives something to test at every step:**

1. **The CPU alone.** `tridrake --cpu` needs neither the NPU nor the GPU. The unit tests, then `tridrake-lab` with `check`, `widths` and `draft`, say whether it computes the same as before ([TESTING.md](TESTING.md)).
2. **One more processor, alone,** with weights in any form it likes. As a `Reader` and a `Writer` it can read and write without sharing anything but the state at the hand-over.
3. **Several processors on one copy of the weights.** Only now does their form matter. NPU, GPU and CPU all compute from the experts' tiles of 32 x 32 weights (`src/math/tiles.h`, [GPU.md](GPU.md#weights-as-tiles)), which are those of Qualcomm's NPU library. Another form means changes in the CPU's products, in `src/gpu/writer.cl` and in our patch for ggml's GPU library. Keys and values are shared too: 8 bits, laid out as in `src/cache/kv_cache.h`.

Under Windows the NPU runs only code with Microsoft's signature, hence GenieX's library. A system without that rule can use NPU code of its own, also for writing.

Changes that both systems need are best made as one small function in `src/base` with a version for each, so that the parts above it stay the same.

## Limits and open ends

- **Who makes room in the cache.** In the quiet mode it can be shorter than the context (`KvCache::rows`). Whoever writes rows calls `Engine::reach` first: the engine before a pass, the GPU's writer, the shelf and a loaded conversation. It asks the reader, who owns the memory, and if he has none, the engine moves into memory of its own.
- **Shared cache.** Beyond 131,072 tokens of context, keys and values lie where the NPU can only read, and the CPU puts the new rows of every batch in their place ([NPU.md](NPU.md)). Only our own graph can do this; llama.cpp's reader stops at 128K.
- **One answer at a time.** Neither the engine nor the reader works on several texts at once.
- **One model, one chip.** Dimensions are constants in `src/model/spec.h`, and the thread layout assumes twelve fast cores in two groups.
