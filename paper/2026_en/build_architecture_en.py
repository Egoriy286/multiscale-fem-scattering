import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

mpl.rcParams.update(
    {
        "font.size": 10,
        "pdf.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def start(h):
    global f, a
    f, a = plt.subplots(figsize=(9, h))
    a.set(xlim=(0, 10), ylim=(0, h * 1.12))
    a.axis("off")
    f.subplots_adjust(0, 0, 1, 1)


def box(x, y, w, s, c=0):
    color = ["#145582", "#a34023", "#007567", "#484b56"][c]
    a.add_patch(
        FancyBboxPatch(
            (x - w / 2, y - 0.29),
            w,
            0.58,
            boxstyle="round,pad=0.02,rounding_size=.07",
            ec=color,
            fc=color + "0c",
        )
    )
    a.text(x, y, s, ha="center", va="center", color=color, fontsize=10)


def line(x, y, u, v):
    a.annotate(
        "",
        (u, v),
        (x, y),
        arrowprops={
            "arrowstyle": "->",
            "color": "#414758",
            "lw": 1.1,
            "shrinkA": 1,
            "shrinkB": 1,
        },
    )


start(3.55)
a.text(
    0.1, 3.71, "Multiscale operator", color="#007567", weight="bold", va="center"
)
box(0.82, 2.34, 1.45, "Parameter\nwave $k$", 3)
for j, y in enumerate([3.02, 2.32, 1.62]):
    box(2.54, y, 1.25, ["$s_1 x$", "$s_j x$", "$s_8 x$"][j])
    box(4.55, y, 2.1, "4 sine blocks", 2)
    line(1.55, 2.34, 1.9, y)
    line(3.18, y, 3.48, y)
    line(5.62, y, 6.23, 2.34)
box(7.02, 2.34, 1.52, "Sum\nover branches", 2)
box(9, 2.34, 1.75, "Mode\nexpansion", 3)
line(7.8, 2.34, 8.11, 2.34)
a.text(0.1, 1.02, "Fourier operator", color="#a34023", weight="bold", va="center")
for i, s in enumerate(
    [
        "Wave\nand medium",
        "Grid\n$40 × 40$",
        "4 Fourier\nblocks",
        "2 channels\nRe and Im",
        "Interpolation\nto P1 nodes",
    ]
):
    box(1 + 2 * i, 0.4, 1.68, s, 1 if i in [1, 2, 3] else 3)
    if i:
        line(2 * i - 0.16, 0.4, 2 * i + 0.16, 0.4)
f.savefig("paper/2026_en/architecture.pdf")
