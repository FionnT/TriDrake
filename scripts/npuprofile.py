# Sums up a profile of the NPU library: where the time of the last graph went, by operator.
# usage: python npuprofile.py <log> [most lines] [first n-ops of the graph to take]
import collections, re, sys
ops, last = [], None
for line in open(sys.argv[1], encoding='utf8', errors='replace'):
    if 'profile-op' not in line: continue
    f = line.split('profile-op ')[1].split('|')
    us = int(re.search(r'usec (\d+)', line).group(1))
    if f[0] == 'OPBATCH':
        n = int(re.search(r'n-ops (\d+)', line).group(1))
        if len(sys.argv) < 4 or n == int(sys.argv[3]): last = (us, ops)
        ops = []
    else:
        ops.append((us, f[0], f[2], f[3], f[5]))
us, ops = last
print(f'{len(ops)} operators, {sum(o[0] for o in ops) / 1e3:.1f} ms in them, {us / 1e3:.1f} ms in all')
kinds = collections.defaultdict(lambda: [0, 0, ''])
for o in ops:
    k = kinds[(o[1], o[2], o[3])]
    k[0] += o[0]; k[1] += 1; k[2] = o[4]
for (op, shape, types), (t, n, how) in sorted(kinds.items(), key=lambda x: -x[1][0])[:int(sys.argv[2]) if len(sys.argv) > 2 else 40]:
    print(f'{t / 1e3:7.2f} ms {n:3d} x {op:18s} {shape[:110]:110s} {types[:40]:40s} {how[:60]}')
