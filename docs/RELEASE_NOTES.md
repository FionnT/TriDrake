**Long texts are read faster, if you let TriDrake raise a limit in Windows.** Windows allows NPU and GPU only a part of the memory, and a bug in Windows or Qualcomm's driver counts some of it twice. The new script `graphics-memory.ps1` raises that limit to 80% of the memory. TriDrake is still experimental, and how it does on other laptops is what we want to find out. Once the models are there (step 2 below), please start `.\tridrake.exe --check` and post its report as an issue: [Report from another laptop](https://github.com/kylezhu88/TriDrake/issues/new?template=laptop-report.yml). It contains no personal data.

**Download** `tridrake-<version>-windows-arm64.zip` below, not "Source code", which contains no program. If you have v0.3.1, TriDrake offers you the update when you start it, or start `.\tridrake.exe --update`.

TriDrake runs Qwen4-35B-A3B on Windows laptops with a Snapdragon X2: NPU and GPU read the prompt together, and the GPU writes the answer. There is a chat page in the browser, where you can turn on web search, and a local server for coding tools (OpenAI and Anthropic APIs).

**What you need:** a laptop with a Snapdragon X2 Elite Extreme and 48 GB of memory, or an X2 Elite with 32 GB or 64 GB (64 not tried yet), Windows 11 on Arm, and 46 GB of free disk space for the models.

**How to start**

1. Unpack all of the ZIP file into a folder of its own. Nothing is installed, and all libraries are in it.
2. Open PowerShell in its folder and start `powershell -ExecutionPolicy Bypass -File get-models.ps1`. It downloads the recommended models from Hugging Face (three files, 43 GB; no programs or libraries), checks them and writes `tridrake.json`. At the end it offers to raise the memory limit. Or name your own GGUF file of this model in `tridrake.json`, see `docs/MODELS.md`.
3. `.\tridrake.exe` starts a conversation, `.\tridrake.exe --serve` the chat page and the server. `.\tridrake.exe --help` lists all options.

Windows may warn about the program, because it has no paid signature. The checksum of the ZIP file is next to it.

**Tested on** two laptops with a Snapdragon X2 Elite Extreme X2E-94-100 and 48 GB (the second one ran v0.1.0-beta.1), and v0.3.1 on one with an X2 Elite X2E-88-100 and 32 GB.

**New since v0.3.1**

- **More graphics memory.** If you already have the models, start this in TriDrake's folder:

  ```powershell
  powershell -ExecutionPolicy Bypass -File graphics-memory.ps1
  ```

  It explains what it will do and asks first. Windows then wants administrator rights and a restart. It changes two values in the registry that Microsoft describes, for all programs, but Microsoft also warns that changing them can make Windows unstable. It only moves the limit and reserves no memory. `-Undo` takes it back.
  - **With 48 GB** the default mode reads 32,900 tokens in 26 instead of 36 seconds and 502,900 tokens in 11 instead of 15 minutes.
  - **With 32 GB** the NPU can hold the whole model and reads alone, if about 26 GB of memory are free when TriDrake starts. With such a laptop imitated, it read 1,030 instead of 790 tokens/s. On a real one the limit works, but the speed has not been measured yet.
- **The best mode for very long contexts.** Above 262,144 tokens the CPU always wrote until now. If the limit is raised and 33 GB of memory are free, the GPU writes there too: that reads faster and takes about half the power. `--mode` still lets you choose.
- **All speeds in the README are measured again,** with the raised limit and with Windows as it comes.

**New since v0.2.1**

- **Updates.** When you start it in a window, TriDrake looks for a newer version on GitHub and asks whether you want it. An update downloads about 8 MB and replaces only TriDrake's own files; your models and `tridrake.json` stay as they are. Nothing about you or your computer is sent, but GitHub sees your internet address. `"no-update-check": true` in `tridrake.json` turns the question off.
- **Laptops with 32 GB:** NPU and CPU read together, and the CPU writes. TriDrake chooses this by itself when the model is too large for the NPU and GPU. On the 32 GB laptop it read 862 tokens/s and wrote 70. Close other programs first: Task Manager should show about 23 GB of available memory, or 24 GB for a context of 131,072 tokens. With less, the CPU reads alone, slowly, or TriDrake does not start; a smaller context helps a little, for example `--ctx 32768`. `docs/NPU.md` says how it works.
- **Q4_0 files of other makers were read wrongly by the NPU** in v0.2.1 and older, and the answers suffered. The recommended model was not affected.
- **When memory runs short, the NPU comes back** as soon as there is enough again. Until then the CPU goes on from what has been read.

Thank you, [FionnT](https://github.com/FionnT), for the work and the tests on 32 GB, and for finding several of these problems. The idea of letting the CPU compute the experts comes from [ToRc](https://github.com/Rendeverance/ToRc).

**Updating from v0.3.0 or older** has to be done by hand this one time, because these versions cannot do it yet. The models are the same, so you do not have to download them again: copy `tridrake.json` from the old folder into the new one, and leave the models where they are.

**Testers wanted: Snapdragon X2 Elite with 32 or 64 GB of memory.** The program adapts to the cores and the memory that Windows reports, but only one person has run it with 32 GB, and nobody with 64. After step 2, please start

```powershell
.\tridrake.exe --check
```

It takes two to four minutes, tests whether NPU and GPU compute correctly, measures the speed and prints a report without personal data. Post the report as an [issue](https://github.com/kylezhu88/TriDrake/issues/new?template=laptop-report.yml), whether it says "Everything works" or not.

What works and what does not is in the README.
