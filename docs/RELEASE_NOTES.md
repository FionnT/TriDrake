**The chat page has a new look, and it reads PDF and Word files since v0.2.0.** TriDrake is still experimental: so far it has run on two laptops of the same model. How it does on others is what we want to find out. Once the models are there (step 2 below), please start `.\tridrake.exe --check` and post its report as an issue: [Report from another laptop](https://github.com/kylezhu88/TriDrake/issues/new?template=laptop-report.yml). It contains no personal data.

**Download** `tridrake-<version>-windows-arm64.zip` below, not "Source code", which contains no program.

TriDrake runs Qwen4-35B-A3B on Windows laptops with a Snapdragon X2: NPU and GPU read the prompt together, and the GPU writes the answer. With `--mode long-context` the CPU writes, for about twice the power, and long texts are read faster; this is the default for contexts of more than 262,144 tokens, except on processors with 6 fast cores. There is a chat page in the browser, where you can turn on web search, and a local server for coding tools (OpenAI and Anthropic APIs).

**What you need:** a laptop with a Snapdragon X2 Elite Extreme and 48 GB of memory, or an X2 Elite with 64 GB (not tried yet), Windows 11 on Arm, and 46 GB of free disk space for the models.

**How to start**

1. Unpack all of the ZIP file into a folder of its own. Nothing is installed, and all libraries are in it.
2. Open PowerShell in its folder and start `powershell -ExecutionPolicy Bypass -File get-models.ps1`. It downloads the recommended models from Hugging Face (three files, 43 GB; no programs or libraries), checks them and writes `tridrake.json`. Or name your own GGUF file of this model there, see `docs/MODELS.md`.
3. `.\tridrake.exe` starts a conversation, `.\tridrake.exe --serve` the chat page and the server. `.\tridrake.exe --help` lists all options.

Windows may warn about the program, because it has no paid signature. The checksum of the ZIP file is next to it.

**Tested on** two laptops of the same model, with a Snapdragon X2 Elite Extreme X2E-94-100 and 48 GB; the second one ran v0.1.0-beta.1.

**New since v0.2.0:** the chat page has TriDrake's logo and its colors, and less stands below the message. The context counter is at the top right now, and the globe turns web search on. *Style* is in the settings, which open with the gear at the bottom left. Model files that mix 4-bit and 8-bit matrices could get too little graphics memory: they were read slowly, and the GPU stopped writing. That is fixed. With the recommended models, the engine works as before.

**Updating:** the models are the same, so you do not have to download them again. Copy `tridrake.json` from the old folder into the new one, and leave the models where they are.

**New since v0.1.0:** you can attach PDF and Word (.docx) files on the chat page. Your browser takes the text out of them, and they are not sent anywhere else. Chinese, Japanese and Korean files work too. The model gets the text only: scanned pages have none, and tables or columns in PDF files can come out mixed up.

**Testers wanted: Snapdragon X2 Elite with 64 GB of memory.** The program adapts to the cores and the memory that Windows reports, but nobody has run it there yet. After step 2, please start

```powershell
.\tridrake.exe --check
```

It takes two to four minutes, tests whether NPU and GPU compute correctly, measures the speed and prints a report without personal data. Post the report as an [issue](https://github.com/kylezhu88/TriDrake/issues/new?template=laptop-report.yml), whether it says "Everything works" or not. Laptops with 32 GB do not have enough memory for this model yet.

What works and what does not is in the README.
