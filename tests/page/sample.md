## Reading a file line by line

Use a `with` block, so that the file is **always** closed, even after an error:

```python
from pathlib import Path

def longest(path):
    with open(path, encoding="utf-8") as f:
        return max(f, key=len, default="")

print(longest(Path("notes.txt")))  # <b>not bold</b>
```

Three things to know:

1. `max` reads one line at a time, so large files are fine.
2. An empty file gives `""`:
   - because of `default`
   - without it, Python raises a *ValueError*
3. The line keeps its `\n` at the end.

| File size | Memory | Time |
|:--|--:|:-:|
| 1 MB | 8 KB | 0.02 s |
| 4 GB | 8 KB | 41 s |

> A note: `readlines()` would load everything at once.

The sum of the first $n$ numbers is $\frac{n(n+1)}{2}$. More in the [documentation](https://docs.python.org/3/library/functions.html#open).
