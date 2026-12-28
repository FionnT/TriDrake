"""Compares two logs of tridrake-lab, leaving out times and speeds.
usage: compare.py <old log> <old run> <new log> <new run>     a run is chosen by a piece of its "=== ..." line; the last match counts"""
import re
import sys


def run(path, piece):
    text = open(path, encoding="utf-8-sig", errors="replace").read().replace("\r\n", "\n").replace("\ufeff", "")
    runs = [r for r in re.split(r"(?m)^=== ", text)[1:] if piece in r.split("\n")[0]]
    if not runs:
        sys.exit(f"{path}: no run with '{piece}'")
    out = []
    for line in runs[-1].split("\n")[1:]:
        if re.match(r"(exit |weights in RAM|\s*$)", line):
            continue
        line = re.sub(r"[-+]?\d+(\.\d+)? ?(t/s|ms|s|GB|MB|W|J)\b", "#", line)  # speeds, times, sizes
        line = re.sub(r"\([-+]?\d+%\)", "(#)", line)
        out.append(re.sub(r"\s+", " ", line).strip())
    return out


a, b = run(sys.argv[1], sys.argv[2]), run(sys.argv[3], sys.argv[4])
bad = [(x, y) for x, y in zip(a, b) if x != y]
for x, y in bad[:10]:
    print(f"- {x}\n+ {y}")
if len(a) != len(b):
    print(f"{len(a)} lines against {len(b)}")
print("the same" if not bad and len(a) == len(b) else f"DIFFERENT in {len(bad)} of {len(a)} lines")
sys.exit(bool(bad) or len(a) != len(b))
