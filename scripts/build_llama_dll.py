"""Builds the llama.dll that the NPU part of TriDrake needs: llama.cpp plus third_party/patches/llama-tridrake.patch.

Quick way for a machine that already has a unity build of the same llama.cpp commit: it compiles the one patched file and links it with the
objects of that build. The llama.cpp source folder is not changed. (The plain way: apply the patch to a checkout and build the target "llama".)

usage: python scripts/build_llama_dll.py <llama.cpp git repository> <llama.cpp source folder> <its unity build folder> <output folder>
The first is only read, for the original of the patched file; it may be the same folder as the second."""
import re
import subprocess as sp
import sys
from pathlib import Path

COMMIT = "56354d960f6da37d0de1d52f3cc5254b24298423"
REL = Path("src/models/qwen4exp.cpp")
tridrake = Path(__file__).resolve().parents[1]
repo, source, build, out = (Path(a).resolve() for a in sys.argv[1:5])
work = out / "obj"
patched = work / REL
patched.parent.mkdir(parents=True, exist_ok=True)

original = sp.run(["git", "-C", repo, "show", f"{COMMIT}:{REL.as_posix()}"], check=True, capture_output=True).stdout.replace(b"\r\n", b"\n")
patched.write_bytes(original)
sp.run(["git", "apply", tridrake / "third_party/patches/llama-tridrake.patch"], cwd=work, check=True)
if patched.read_bytes() == original:  # git skips files outside its folder without an error
    sys.exit("the patch was not applied")

ninja = (build / "CMakeFiles/impl-Release.ninja").read_text()


def rule(target):
    lines = re.search("^build " + re.escape(target) + r": .*(?:\n  .*)*", ninja, re.M)[0].splitlines()
    inputs = lines[0].split(" |")[0].split(": ", 1)[1].split()[1:]
    return inputs, dict(l.strip().split(" = ", 1) for l in lines[1:] if " = " in l)


objects, link = rule("bin/Release/llama.dll src/Release/llama.lib")
# the unity file that includes the patched source
for unity in sorted((build / "src/CMakeFiles/llama.dir/Unity").glob("unity_*_cxx.cxx")):
    text = unity.read_text()
    if (source / REL).as_posix() in text:
        break
else:
    sys.exit("no unity file includes " + REL.as_posix())
mine = [o for o in objects if o.endswith(unity.name + ".obj")]
assert len(mine) == 1 and len(objects) > 20
_, cc = rule(mine[0])
(work / "unity.cxx").write_text(text.replace((source / REL).as_posix(), patched.as_posix()))

clang = ["clang++", "--target=arm64-pc-windows-msvc"]
sp.run(clang + cc["DEFINES"].split()[:-1] + cc["INCLUDES"].split() + ["-I" + str((source / REL).parent)] + cc["FLAGS"].split()
       + ["-o", work / "patched.obj", "-c", work / "unity.cxx"], cwd=work, check=True)
libs = [str(build / p) if p.startswith("ggml/") else p for p in link["LINK_LIBRARIES"].split()]
sp.run(clang + ["-nostartfiles", "-nostdlib"] + link["LANGUAGE_COMPILE_FLAGS"].split() + link["LINK_FLAGS"].split()
       + ["-o", out / "llama.dll", "-Xlinker", "/MANIFEST:EMBED", "-Xlinker", "/version:1.3", work / "patched.obj"]
       + [build / p for p in objects if p != mine[0]] + libs, cwd=work, check=True)
print(out / "llama.dll")
