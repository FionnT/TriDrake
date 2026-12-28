"""Two draft models at once: would picking between their guesses, or checking both, make writing faster?
Replays rules on recorded guesses: `tridrake-lab versus <gguf> <texts> <file>` writes both models' guesses at every position of a text.
Nothing here is a measurement of speed: times per pass come from the tables below, the guesses are real.
usage: replay.py <file> [milliseconds per further row checked, instead of the table's]"""
import collections
import math
import random
import sys

K = 7  # guesses recorded per model and position
MOST = 5  # guesses drafted at most by the rules that learn; they pay for a draft of that length
CHECK = [0, 27.7, 33.6, 40.0, 46.0, 53.0, 60.0, 67.0, 74.5]  # ms to check 1..8 rows, 21 December 2026
DRAFT = [0.3, 2.7, 3.1, 3.6, 4.2, 4.7, 5.1, 5.6]  # ms for a draft of 0..7 guesses on the CPU
GPU_BEST, GPU_SEEN = 5.9, 13.3  # ms for a draft on the GPU: estimated at best, measured through llama.cpp
if len(sys.argv) > 2:
    CHECK = [0] + [27.7 + float(sys.argv[2]) * k for k in range(8)]


def load(path):
    texts = collections.OrderedDict()
    for line in open(path):
        a = line.split()
        name, cut, token, rest = a[0], int(a[1]), int(a[2]), a[3:]
        two = [[(int(rest[(m * K + k) * 2]), float(rest[(m * K + k) * 2 + 1])) for k in range(K)] for m in (0, 1)]
        texts.setdefault((name, cut), []).append((token, two))
    out = collections.OrderedDict()
    for key, rows in texts.items():
        real = [t for t, _ in rows]
        out[key] = [Position(two, real[i + 1 : i + 1 + K]) for i, (_, two) in enumerate(rows[:-K])]
    return out


class Position:
    def __init__(self, two, real):
        self.ids = [[g for g, _ in m] for m in two]
        self.p = [[p for _, p in m] for m in two]
        self.right = [next((k for k in range(K) if m[k] != real[k]), K) for m in self.ids]
        self.shared = next((k for k in range(K) if self.ids[0][k] != self.ids[1][k]), K)  # equal guesses at the start


# ---- how often a guess is right, learned on the other texts: by the model's own probability, and by whether the other model agrees
def bucket(p):
    return min(int(p * 10), 9)


def kind(x, k, agreement):
    if not agreement:
        return ""
    return "agree" if k < x.shared else "first difference" if k == x.shared else "after it"


def learn(texts, but, agreement):
    seen = collections.defaultdict(lambda: [0, 0])  # [right, all], among guesses whose predecessors were all right
    for (name, _), rows in texts.items():
        if name == but:
            continue
        for x in rows:
            for m in (0, 1):
                for k in range(min(x.right[m] + 1, K)):
                    c = seen[m, bucket(x.p[m][k]), kind(x, k, agreement)]
                    c[0] += k < x.right[m]
                    c[1] += 1
    return seen


def chances(x, m, seen, agreement):
    """probability that at least k guesses of model m are right, for k = 0..7"""
    out = [1.0]
    for k in range(K):
        p = x.p[m][k]
        right, n = seen.get((m, bucket(p), kind(x, k, agreement)), (0, 0))
        out.append(out[-1] * (right + 4 * p) / (n + 4))
    return out


# ---- rules: position -> (tokens gained, rows checked, guesses drafted at most)
def cut(x, m, most=4, sure=0.4):
    p, k = 1.0, 0
    while k < most:
        p *= x.p[m][k]
        if p < sure:
            break
        k += 1
    return k


def one(m, most=4, sure=0.4):
    def rule(x, _):
        k = cut(x, m, most, sure)
        return 1 + min(k, x.right[m]), 1 + k, most

    return rule


def pick(better, most=4, sure=0.4):
    def rule(x, _):
        m = better(x)
        k = cut(x, m, most, sure)
        return 1 + min(k, x.right[m]), 1 + k, most

    return rule


def first(x):
    return int(x.p[1][0] > x.p[0][0])


def expected(x):
    e = [0, 0]
    for m in (0, 1):
        p = 1.0
        for k in range(4):
            p *= x.p[m][k]
            e[m] += p
    return int(e[1] > e[0])


def oracle(x):  # knows which of the two drafts is better, but not how long to make it
    r = [min(cut(x, m), x.right[m]) for m in (0, 1)]
    if r[0] != r[1]:
        return int(r[1] > r[0])
    return int(cut(x, 1) < cut(x, 0))


def best_length(models, agreement):
    """the length, and the model, with the most expected tokens for the time, from learned chances"""

    def rule(x, s):
        top = None
        for m in models:
            c = chances(x, m, s.seen[agreement], agreement)
            e = 0.0
            for k in range(MOST + 1):
                e += c[k]
                v = e - s.rate * CHECK[k + 1]
                if top is None or v > top[0]:
                    top = (v, m, k)
        _, m, k = top
        return 1 + min(k, x.right[m]), 1 + k, MOST

    return rule


def both_checked(x, s):
    """both drafts in one pass as a tree: rows they share count once. Costs of keeping two states apart are left out"""
    c = [chances(x, m, s.seen[True], True) for m in (0, 1)]
    top = None
    for a in range(MOST + 1):
        for b in range(MOST + 1):
            same = min(a, b, x.shared)
            rows = 1 + a + b - same
            if rows > 8:
                continue
            e = sum(c[0][: a + 1]) + sum(c[1][same + 1 : b + 1])
            v = e - s.rate * CHECK[rows]
            if top is None or v > top[0]:
                top = (v, a, b, rows)
    _, a, b, rows = top
    return 1 + max(min(a, x.right[0]), min(b, x.right[1])), rows, MOST


def perfect(x, _):
    k = min(MOST, max(x.right))
    return 1 + k, 1 + k, MOST


def perfect_one(x, _):
    k = min(MOST, x.right[0])
    return 1 + k, 1 + k, MOST


class Learned:
    def __init__(self, texts, but):
        self.seen = {a: learn(texts, but, a) for a in (False, True)}
        self.rate = 0.05  # tokens per ms that a row must earn


def play(rows, rule, learned, draft):
    """tokens per pass and ms per token, over four starting points"""
    tokens = passes = checked = 0
    ms = 0.0
    for start in range(4):
        i = start
        while i < len(rows):
            gain, n, most = rule(rows[i], learned)
            tokens += gain
            checked += n - 1
            passes += 1
            ms += CHECK[n] + draft(most)
            i += gain
    return tokens, passes, ms, checked


CPU = lambda most: DRAFT[most]
CPU_BOTH = lambda most: 2 * DRAFT[most]
SIDE = {"no wait": CPU, "GPU 5.9 ms": lambda most: GPU_BEST, "GPU 13.3 ms": lambda most: GPU_SEEN, "both on CPU": CPU_BOTH}


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    texts = load(sys.argv[1])
    learned = {name: Learned(texts, name) for name in {n for n, _ in texts}}
    print(f"{len(texts)} states of {len(learned)} texts, {sum(map(len, texts.values()))} positions\n")

    def run(rule, draft):
        return {key: play(rows, rule, learned[key[0]], draft) for key, rows in texts.items()}

    def speed(r, keys=None):  # every state counts the same: mean time per token
        keys = keys or list(r)
        return 1e3 * len(keys) / sum(r[k][2] / r[k][0] for k in keys)

    base = run(one(0), CPU)
    rng = random.Random(1)
    keys = list(texts)
    draws = [[rng.choice(keys) for _ in keys] for _ in range(1000)]

    def show(name, r):
        gain = speed(r) / speed(base) - 1
        g = [speed(r, d) / speed(base, d) - 1 for d in draws]
        mean = sum(g) / len(g)
        error = math.sqrt(sum((v - mean) ** 2 for v in g) / len(g))
        per = sum(r[k][0] / r[k][1] for k in r) / len(r)
        rows = sum(v[3] for v in r.values()) / sum(v[1] for v in r.values())
        print(f"  {name:54s} {speed(r):5.1f} t/s {100 * gain:+5.1f}% ± {100 * error:.1f} | {per:.2f} tokens per pass, {rows:.2f} guesses checked")

    print("one model, on the CPU")
    show("ours, up to 4, sure 0.4 (today)", base)
    other = run(one(1), CPU)
    show("other, the same rule", other)
    for sure in (0.5, 0.6):
        show(f"other, sure {sure}", run(one(1, 4, sure), CPU))
    show("ours, length from learned chances", run(best_length((0,), False), CPU))
    show("other, length from learned chances", run(best_length((1,), False), CPU))
    show("ours, length known in advance", run(perfect_one, CPU))
    print("one model per text (known in advance)")
    show("the better one of the two", {k: min(base[k], other[k], key=lambda v: v[2] / v[0]) for k in base})

    rules = [
        ("pick by first guess's probability", pick(first)),
        ("pick by expected tokens", pick(expected)),
        ("pick and length from learned chances", best_length((0, 1), False)),
        ("the same, knowing where both agree", best_length((0, 1), True)),
        ("always ours, length knows where both agree", best_length((0,), True)),
        ("better draft known in advance", pick(oracle)),
        ("check both drafts, lengths from learned chances", both_checked),
        ("better draft and its length known in advance", perfect),
    ]
    for side, draft in SIDE.items():
        print(f"both models, second draft: {side}")
        for name, rule in rules:
            show(name, run(rule, draft))

    n = both = neither = 0
    only = [0, 0]
    same = same_right = differ = 0
    for rows in texts.values():
        for x in rows:
            n += 1
            a, b = x.right[0] > 0, x.right[1] > 0
            both += a and b
            neither += not a and not b
            only[0] += a and not b
            only[1] += b and not a
            same += x.shared > 0
            same_right += x.shared > 0 and a
            differ += x.shared == 0
    print(f"\nfirst guess: both right {100 * both / n:.1f}%, only ours {100 * only[0] / n:.1f}%, only the other {100 * only[1] / n:.1f}%, neither {100 * neither / n:.1f}%")
    print(f"the same first guess in {100 * same / n:.1f}% of positions, then right in {100 * same_right / max(1, same):.0f}%; different in {100 * differ / n:.1f}%")
    print("\nper state, t/s: ours, other, pick by expected tokens (no wait)")
    p = run(pick(expected), CPU)
    for k in keys:
        a, b, c = (1e3 * r[k][0] / r[k][2] for r in (base, other, p))
        print(f"  {k[0]:14s} {k[1]:6d}  {a:5.1f}  {b:5.1f} ({100 * (b / a - 1):+.0f}%)  {c:5.1f} ({100 * (c / a - 1):+.0f}%)")


main()
