"""Statistics and plotting helpers. Every figure/table printed here carries the members' stamp."""
from __future__ import annotations
import math, os, json
import numpy as np
from scipy import stats as sps
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from members import stamp, COURSE

# Okabe-Ito colour-blind-safe palette, large fonts (easy to read)
PALETTE = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9", "#F0E442", "#000000"]
plt.rcParams.update({"font.size": 13, "axes.titlesize": 15, "axes.labelsize": 14, "legend.fontsize": 12,
                     "xtick.labelsize": 12, "ytick.labelsize": 12, "axes.prop_cycle": matplotlib.cycler(color=PALETTE),
                     "figure.dpi": 130, "axes.grid": True, "grid.alpha": 0.3})


def mean_ci(x, conf=0.95):
    """Mean and half-width of the t-based confidence interval."""
    x = np.asarray([v for v in x if v is not None and np.isfinite(v)], dtype=float)
    n = len(x)
    if n == 0: return float("nan"), float("nan"), 0
    m = x.mean()
    if n < 2: return m, float("nan"), n
    h = sps.t.ppf((1 + conf) / 2, n - 1) * x.std(ddof=1) / math.sqrt(n)
    return float(m), float(h), n


def wilson(k, n, conf=0.95):
    """Wilson score interval for a proportion k/n."""
    if n == 0: return (float("nan"),) * 3
    z = sps.norm.ppf((1 + conf) / 2); p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, max(0.0, c - h), min(1.0, c + h)


def savefig(fig, path, title=None):
    """Save a figure with the instructor stamp in the footer."""
    if title: fig.suptitle(title, fontsize=15, y=0.995)
    fig.text(0.5, 0.004, stamp(), ha="center", va="bottom", fontsize=7.5)
    fig.tight_layout(rect=(0, 0.035, 1, 0.97 if title else 1))
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fig.savefig(path, bbox_inches="tight"); plt.close(fig)


def write_table(path, header, rows, title=""):
    """CSV with the stamp on the first line (and a markdown twin for reading)."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        f.write(f"# {stamp()}\n# {COURSE} | {title}\n")
        f.write(",".join(str(h) for h in header) + "\n")
        for r in rows: f.write(",".join(str(c) for c in r) + "\n")
    with open(path.replace(".csv", ".md"), "w") as f:
        f.write(f"**{stamp()}**\n\n*{title}*\n\n| " + " | ".join(str(h) for h in header) + " |\n|" + "---|" * len(header) + "\n")
        for r in rows: f.write("| " + " | ".join(str(c) for c in r) + " |\n")


def banner(msg=""):
    line = stamp()
    print("=" * len(line)); print(line); print("=" * len(line))
    if msg: print(msg)
