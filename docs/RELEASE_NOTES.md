**TriDrake can now update itself.** And since v0.3.0 it runs on laptops with 32 GB of memory, which only one person has tried so far. TriDrake is still experimental, and how it does on other laptops is what we want to find out. Once the models are there (step 2 below), please start `.\tridrake.exe --check` and post its report as an issue: [Report from another laptop](https://github.com/kylezhu88/TriDrake/issues/new?template=laptop-report.yml). It contains no personal data.

**Download** `tridrake-<version>-windows-arm64.zip` below, not "Source code", which contains no program.

TriDrake runs Qwen4-35B-A3B on Windows laptops with a Snapdragon X2: NPU and GPU read the prompt together, and the GPU writes the answer. With `--mode long-context` the CPU writes, for about twice the power, and long texts are read faster; this is the default for contexts of more than 262,144 tokens, except on processors with 6 fast cores. There is a chat page in the browser, where you can turn on web search, and a local server for coding tools (OpenAI and Anthropic APIs).

**What you need:** a laptop with a Snapdragon X2 Elite Extreme and 48 GB of memory, or an X2 Elite with 32 GB (new) or 64 GB (not tried yet), Windows 11 on Arm, and 46 GB of free disk space for the models.

**How to start**

1. Unpack all of the ZIP file into a folder of its own. Nothing is installed, and all libraries are in it.
2. Open PowerShell in its folder and start `powershell -ExecutionPolicy Bypass -File get-models.ps1`. It downloads the recommended models from Hugging Face (three files, 43 GB; no programs or libraries), checks them and writes `tridrake.json`. Or name your own GGUF file of this model there, see `docs/MODELS.md`.
3. `.\tridrake.exe` starts a conversation, `.\tridrake.exe --serve` the chat page and the server. `.\tridrake.exe --help` lists all options.

Windows may warn about the program, because it has no paid signature. The checksum of the ZIP file is next to it.

**Tested on** two laptops with a Snapdragon X2 Elite Extreme X2E-94-100 and 48 GB (the second one ran v0.1.0-beta.1), and a development version on one with an X2 Elite X2E-88-100 and 32 GB.

**New since v0.3.0: updates.** When you start it in a window, TriDrake looks for a newer version on GitHub and asks whether you want it. `.\tridrake.exe --update` does the same at any time. An update downloads about 8 MB and replaces only TriDrake's own files; your models and `tridrake.json` stay as they are. Nothing about you or your computer is sent, but GitHub sees your internet address. `"no-update-check": true` in `tridrake.json` turns the question off. Everything else is as in v0.3.0.

**New since v0.2.1**

- **Laptops with 32 GB:** NPU and CPU read together, and the CPU writes. TriDrake chooses this by itself when the model is too large for the NPU and GPU. On the 32 GB laptop it read 779 tokens/s and wrote 62. Close other programs first: Task Manager should show about 23 GB of available memory, or 24 GB for a context of 131,072 tokens. With less, the CPU reads alone, slowly, or TriDrake does not start; a smaller context helps a little, for example `--ctx 32768`. `docs/NPU.md` says how it works.
- **Q4_0 files of other makers were read wrongly by the NPU,** in all versions so far, and the answers suffered. That is fixed. The recommended model was not affected.
- **When memory runs short, the NPU comes back.** Until now one such moment turned it off until the next start. Now the CPU goes on from what has been read, and NPU and GPU take over again as soon as there is enough memory.
- **0.7 GB less memory** in every mode.
- Files in which only one small matrix has 8 bits write about 6% faster.

Thank you, [FionnT](https://github.com/FionnT), for the work on 32 GB, for the tests, and for finding two of these problems. The idea of letting the CPU compute the experts comes from [ToRc](https://github.com/Rendeverance/ToRc).

**Updating from v0.3.0 or older** has to be done by hand this one time, because these versions cannot do it yet. The models are the same, so you do not have to download them again: copy `tridrake.json` from the old folder into the new one, and leave the models where they are.

**On the chat page** you can attach PDF and Word (.docx) files. Your browser takes the text out of them, and they are not sent anywhere else. Chinese, Japanese and Korean files work too. The model gets the text only: scanned pages have none, and tables or columns in PDF files can come out mixed up.

**Testers wanted: Snapdragon X2 Elite with 32 or 64 GB of memory.** The program adapts to the cores and the memory that Windows reports, but only one person has run it with 32 GB, and nobody with 64. After step 2, please start

```powershell
.\tridrake.exe --check
```

It takes two to four minutes, tests whether NPU and GPU compute correctly, measures the speed and prints a report without personal data. Post the report as an [issue](https://github.com/kylezhu88/TriDrake/issues/new?template=laptop-report.yml), whether it says "Everything works" or not.

What works and what does not is in the README.
