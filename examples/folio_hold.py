import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("DEV", "PYTHON")

from tinygrad import Tensor, GlobalCounters, nn

def seq(n, seed):
    x = seed
    out = []
    for _ in range(n):
        x = (1103515245 * x + 12345) % 2147483648
        out.append((x % 1000) / 100.0)
    return out

def fmt(v):
    fv = float(v)
    if fv != fv:
        return "nan"
    return f"{fv:.6f}"

def show(tag, vals, rows, cols):
    x = Tensor(vals).reshape(rows, cols)
    GlobalCounters.reset()
    y = nn.folio_lines(x)
    y.realize()
    k = GlobalCounters.kernel_count
    m = GlobalCounters.global_mem
    head = " ".join(fmt(v) for v in y.tolist()[:4])
    print(tag, "y", head, "t", fmt(y.sum().item()), "k", k, "m", m, "dtype", y.dtype, "n", rows)

if __name__ == "__main__":
    show("wide", seq(64 * 16, 1), 64, 16)
    show("pair", [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], 2, 4)
    show("one", [9.0, 9.0, 9.0], 1, 3)
