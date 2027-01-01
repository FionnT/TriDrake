# Testing and measuring

From quick to slow:

| Command | Time | Needs | Shows |
|---|---|---|---|
| `scripts\test.ps1 -Unit` | about a minute | the DLL folders in `tridrake.local.json`, no model | Block formats, products, rotary positions, cache layout, sampling, thread team; picture files, sizes and positions; the server's formats, tool calls and connections. With stand-ins: the memory guard, `get-models.ps1`, and the checks for a package |
| `scripts\test.ps1 -Model` | about 2 minutes | 27 GB of free memory, reference folder | CPU engine against llama.cpp, pass widths, drafting, saved conversations |
| `scripts\test.ps1 -Npu` | about 3 minutes | the same and the NPU | The hand-over, conversations that change between NPU and CPU, an NPU failure |
| `scripts\test.ps1 -Gpu` | about 3 minutes | the same and our GPU library ([BUILDING.md](BUILDING.md)) | The same as `-Npu`, with the GPU as reader |
| `scripts\test.ps1 -Both` | about 3 minutes | the same as for `-Npu` and `-Gpu` | The same again, with NPU and GPU sharing the layers |
| `scripts\test.ps1 -Split` | about 3 minutes | the same as for `-Npu` | The same again, with the experts on the CPU (`--npu-cpu`). With `-Server` too: the server in this mode |
| `scripts\test.ps1 -Write` | about 30 minutes | the same as for `-Gpu` | Writing on the GPU: speed against the CPU, the same scores in passes of every width, the state to the CPU and back bit for bit, a failure in the middle of an answer, after which the engine must be back on its own core, and a GPU that does not say whether it has stopped. Then the same with the NPU reading its share in the GPU's memory, and with a cache that begins small, grows and shrinks again, or finds no room for the answer when a text has been read |
| `scripts\test.ps1 -Server` | about 3 minutes | the same and Python | The server with the real model: all APIs, streams, tools, pictures, going back, clients that leave, several conversations by turns. On the CPU alone, and with NPU and GPU reading and the CPU writing |
| `scripts\test.ps1 -Server -Npu -Gpu -Write` | about 20 minutes | the same | Both sets above, and the server as on a computer without our GPU library, on the GPU alone, and with the GPU writing, as TriDrake starts without options |
| `scripts\test.ps1 -Long` | about 9 minutes | the same as for `-Server` | The server as TriDrake starts without options, with texts of 60,000 tokens and more: the GPU hands layers to the NPU and takes them back between waiting conversations, pictures, clients that leave during the change or the read, two questions at once, and an end in the middle of a change |
| `scripts\test.ps1 -Page` | 15 seconds | Python and Edge | The chat page with a stand-in for the model: Markdown, sending, stopping, editing, attachments, PDF and Word files, web search with a stand-in for the search service, compacting long chats, keeping and deleting them. Once as on this computer, and once as from another machine, where browsers allow less and the page asks for the key |
| `scripts\test.ps1 -Sdk` | half a minute | the same and two packages, see below | The server through the official packages of OpenAI and Anthropic, on the CPU, with a key as from another machine |
| `scripts\test.ps1 -Package <ZIP file or folder>` | about 35 minutes | the model, NPU and GPU, Python; no build | The finished package, see [below](#the-package) |

`scripts\build.ps1` runs the unit tests after every build.

`-Sdk` looks for the packages in `out\sdk`, which is not in git. This command puts them there without touching the rest of Python (10 MB to download, about 50 MB on disk):

```powershell
python -m pip install --target out\sdk --only-binary :all: openai==3.76.1 anthropic==2.25.0
```

To work on the chat page, start `python tests\page\server.py` and open the address it prints. It answers without the model and reads the page's files again with every request.

## The package

People download a ZIP file that GitHub's machines have built, and those have no NPU, no GPU and no model. All the tests above run the programs in `build\` with the DLLs from `tridrake.local.json`. Most of them use `tridrake-lab`, which is not in the package. They are evidence about a build from source, not about the ZIP file: that can have a wrong or missing DLL while they all pass. The test of the ZIP file is

```powershell
scripts\test.ps1 -Package <folder>\tridrake-<version>-windows-arm64.zip
```

- **It uses exactly that file.** It compares it with the `.sha256` file next to it and unpacks it into a new folder `out\package-<name>-<checksum>`, which stays there afterwards. The path holds that folder and Windows' own, nothing else, so a DLL that is missing in the package is missing in the test too. A folder with an unpacked package works as well, but without a `tridrake.json`, whose options would change the tests.
- **What runs:** `--help`, `--check`, and `tests/server/check.py` with the server in five modes, first as TriDrake starts without options, there also with very long texts. Each run with the model goes through the memory guard. Take the scripts of the same version as the package.
- **It proves what was tested.** For every server it prints the path and checksum of `tridrake.exe` and the files that its two processes have really loaded, Windows' own only by name. It fails if a DLL of the package, one of ggml or Microsoft's runtime comes from elsewhere, or if `ggml-opencl.dll` or `ggml-hexagon.dll` is not loaded although GPU or NPU should work (`tests/package/loaded.ps1`).
- **Only the models come from `tridrake.local.json`.** For a release they have to be those that the README recommends. If `model` there is another one, because the reference folder belongs to it, `packageModel` names the model for this test.
- **A part of it:** `-Package <file> -Gpu` starts only the server that uses the GPU alone; `-Both`, `-Write`, `-Long` and `-Server` work in the same way. A release needs the whole test.

To see that it notices a fault: unpack the package, take `ggml-opencl.dll` out, and test that folder with `-Gpu`. It has to fail: the server says that a file is missing, and does not start.

`tests/package/check.ps1` checks all this with made-up packages, and that the links in our README lead to something in the package; `test.ps1 -Unit` runs it, and `tests/installer/check.ps1` for `get-models.ps1` and `tests/memory/check.ps1` for `graphics-memory.ps1`, which never touches the real registry in there.

**Updates:** `tests/update/check.py` lets the real program update itself from made-up releases on a server of its own, in a folder of its own, and breaks them in every way that came to mind. `test.ps1 -Unit` runs it with the build from source, `-Package` with the package's program. In both cases it must leave exactly the new version or exactly the old one.

## What must hold

- **Pass widths and drafts change nothing.** `widths` compares logits bit by bit, `draft` compares the text. The `write` job does both for the GPU. A single difference is a bug, not noise.
- **Accuracy against llama.cpp is a matter of size.** The two round differently, and at near ties they choose different words. `check` reports perplexity over recorded texts and how often the next token agrees. Compare with a run of the version before (`scripts\compare.py`) before believing that a change is harmless.
- **A few hundred tokens say nothing about accuracy.** Any change of rounding moves the score of a token by about 0.2, so 255 tokens leave an error bar of 1 to 2%, and 16,384 one of 0.2%. For the GPU's writer: `scripts\lab.ps1 gpu, 'given=<texts>/4' -MaxSec 540` with `TRIDRAKE_WRITE=gpu`, against the CPU engine and llama.cpp.
- **An NPU error fails the test.** It never turns into a slow CPU run.

## Single jobs

`tridrake-lab` holds all checks and measurements; without arguments it lists them. Always start it through `lab.ps1`, which sets the paths and runs it under the memory guard:

```powershell
scripts\lab.ps1 check
scripts\lab.ps1 npu, 'state=prose', 'run=edit/128/1'      # several NPU jobs share one start (about 50 s)
```

The guard starts a program only if there is enough free RAM and commit space, stops it when either runs low or its time is up, and lets only one such program run at a time. Do not lower its floors: they keep Windows itself working. It never ends `tridrake-lab` or the process that holds the NPU by force. It asks them with an event (`listen_for_stop` in `src/base/leave.h`) and waits until they have given the memory back, up to a minute if the NPU is just starting. `tests/guard/check.ps1` checks that with stand-ins; `test.ps1 -Unit` runs it. Output is also appended to `out\lab.txt` (`-Log` for another file).

**Without the second process:** `TRIDRAKE_TEST_NO_SECOND=1` acts as if Windows did not start it. TriDrake then works without the NPU.

**Leaving in the middle:** `TRIDRAKE_TEST_LEAVE=opening`, `mapping` or `reading` makes the program give up at that place. It must end by itself with exit code 3 and without the line "did not give back its memory in time". Never test this by killing the program.

## Our own NPU graph

Every `npu` job and the `tridrake` app read with our own graph ([NPU.md](NPU.md)); `TRIDRAKE_NPU=llama` makes them use llama.cpp's. `TRIDRAKE_GATHER=0` turns on the attention to picked blocks for short texts too, `TRIDRAKE_OUTSIDE=1` the layout for contexts above 128K, with keys and values outside the NPU's address window. With `TRIDRAKE_WRITE=gpu`, `TRIDRAKE_ROWS=512` lets the cache begin with 512 tokens, so that it soon has to grow; `TRIDRAKE_TRACE=1` shows when it does. Single layers can be checked without the rest of the model, in about 25 seconds. The CPU engine writes the reference once per text; it is large and stays out of git:

```powershell
scripts\lab.ps1 layerref, longtext3300, 4
scripts\lab.ps1 layers, longtext3300, 4 -Npu -MinRam 8
```

**Another model file:** `-Model <file>` runs any job with it, `-Ref <folder>` with reference values of its own (`ref-refdump` makes them). `scripts\lab.ps1 formats -MinRam 4 -Model <file>` lists its number formats and what they become.

The same for the GPU: `scripts\lab.ps1 gpulayers, longtext3300, 4 -MinRam 8`. And every `npu` job except `room` also runs with the GPU as reader: `scripts\lab.ps1 gpu, 'state=prose'`, or with NPU and GPU together: `scripts\lab.ps1 both, 'state=prose'`.

- **Look at single tokens.** `state` prints the spread of the errors over the tokens. An average hid a wrong input for the drafter while the next token was still right.
- **Where the time goes:** set `GGML_HEXAGON_PROFILE=1` and `TRIDRAKE_LOG=<file>`, then `python scripts\npuprofile.py <file>` adds up the time by operator. It also shows which operators the library joined into one step.

- **A batch took far longer than its neighbours:** probably Windows Hello looking for a face, see "Batches that stall" in [NPU.md](NPU.md) for the events to look up. Otherwise set `TRIDRAKE_TRACE=1` and start `scripts\npuwatch.ps1 -Out <file>` beside the run. It writes down every second which programs compute on the NPU.

**The GPU's programs for the DeltaNet layers alone,** without a model, in 11 seconds, or 2 if the compiled programs are still there from the last time. Run it first after every change to them. `TRIDRAKE_PROGRAMS=0` always compiles:

```powershell
scripts\lab.ps1 recurrence -MinRam 6
```

## Pictures

Two things can go wrong separately, so they are checked separately, with a few pictures and llama.cpp's values for them (`ref-image` records them; it is built with `cmake --build --preset local --target ref-image`, because it needs llama.cpp's picture library in source form):

```powershell
scripts\lab.ps1 encode, gpu, <folder>, 'a.png;b.jpg' -Gpu -Ref <reference folder> -MinRam 6      # the encoder alone; also npu -Npu, cpu
scripts\lab.ps1 both, 'pictures=a;b' -Ref <reference folder>                                     # the model with llama.cpp's vectors; also npu, gpu
scripts\lab.ps1 pictures, 'a;b' -Ref <reference folder>                                          # the same on the CPU
```

A few of the encoder's vectors change a lot with the smallest change of its input. Look at the median, and at whether the answers are right.

## Comparing runs

`scripts\compare.py` compares two runs in such logs and ignores times and speeds. Use it after a change that should not change results:

```powershell
python scripts\compare.py <old log> <old run> <new log> <new run>
```

To try another draft model, let both write from the same states. The texts must come out equal; what counts is tokens per pass and speed:

```powershell
scripts\lab.ps1 versus, <other.gguf>, 'newcode;edit;code33k:1500,3000' -MaxSec 300
```

`npu, 'versus=<other.gguf>@<texts>'` does the same after texts read by the NPU. Take that for long ones.

Would two draft models together do better, on two processors for example? With a file as last argument the job writes both models' guesses at every position instead, and `scripts\replay.py` plays rules on them: pick the more certain draft, check both, take one model per text. The prompts in `tests/prompts` cover different kinds of answers; `ref-tok` turns them into token ids.

```powershell
scripts\lab.ps1 npu, 'versus=<other.gguf>@<texts>@out\guesses.txt' -MaxSec 900
python scripts\replay.py out\guesses.txt
```

## Rules for measurements

1. One at a time, and nothing else heavy on the machine. Do not compile meanwhile.
2. Compare within a session, old and new program alternating. The same build can differ by 10 to 20% between sessions.
3. Leave pauses. The machine gets slower when it is hot; `TRIDRAKE_POWER=1` prints power, clock and temperature.
4. Write down failed attempts too.

## Reference values

The reference folder (`ref` in `tridrake.local.json`) holds texts as token ids and what llama.cpp makes of them. It is not in the repository because it is large and depends on the model file. `ref-tok` turns a text into token ids, `ref-refdump` records inner tensors, logits and probabilities, `ref-draftref` the draft model's guesses, and `ref-image` everything about pictures. `scripts\longtexts.py` builds the long texts.
