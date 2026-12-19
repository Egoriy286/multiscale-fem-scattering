"""Regenerate the comparison, figures, tables and replay checks."""

import csv
import json

import matplotlib as mpl
import numpy as np
import torch

mpl.use("Agg")
import matplotlib.pyplot as plt

from eem.utils.metrics import relative_l2

from .data import OUT, ROOT, dataset, geometry, plan
from .fno import FNO2d, features, transfer
from .sno import load_basis, setup

P = ROOT / "paper/eem_fixed"
C = ["#006968", "#be5026", "#22457b"]
mpl.rcParams.update(
    {
        "font.size": 10,
        "pdf.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def finish(f, name):
    f.savefig(P / f"{name}.pdf", dpi=280, bbox_inches="tight", pad_inches=0.03)
    plt.close(f)


def domain():
    from gmsfem.geometry import inclusion_circles

    xy, tri = geometry()
    f, axs = plt.subplots(1, 3, figsize=(8.6, 2.75), layout="constrained")
    for j, a in enumerate(axs):
        if j == 2:
            t = tri[np.linalg.norm(xy[tri[:, 0]] - [-0.2, 0.4], axis=1) < 0.29]
            a.triplot(*xy.T, t, lw=0.35, color="#214a66", rasterized=True)
        for x, y, r, _ in inclusion_circles():
            a.add_patch(plt.Circle((x, y), r, fc=C[1], alpha=0.32 if j == 2 else 1))
        if j == 0:
            for y in [-1.4, -0.7, 0, 0.7, 1.4]:
                a.annotate(
                    "",
                    (-1.06, y),
                    (-1.92, y),
                    arrowprops={"arrowstyle": "->", "color": C[2]},
                )
        lim = [(-2, 2, -2, 2), (-1, 1, -1, 1), (-0.36, -0.04, 0.24, 0.56)][j]
        a.set(
            xlim=lim[:2],
            ylim=lim[2:],
            aspect="equal",
            title=["Направление волны", "Включения", "Фрагмент сетки P1"][j],
        )
        a.spines[["right", "top"]].set_visible(True)
        a.tick_params(labelsize=8)
    finish(f, "domain")


def load(K, name):
    k, idx, _fields, _M = dataset(K)
    state = torch.load(OUT / f"{name}{K}.pt", map_location="cpu", weights_only=True)
    if name == "fno":
        model = FNO2d(7, 8, 8, 4, 0)
        T = transfer()
        x = features(k, idx[0])
        scale = np.load(OUT / f"fno{K}_scale.npy")

        def decode(z):
            a = z.reshape(len(z), -1, 2)
            return (T @ ((a[:, :, 0] + 1j * a[:, :, 1]) * scale).T).T
    else:
        model, x, _, _, scale, length = setup(K, name)
        basis = load_basis(OUT / f"{name}{K}_basis.npz")

        def decode(z):
            c = np.zeros((len(z), length), complex)
            c[:, : model.rank] = scale * (z[:, :, 0] + 1j * z[:, :, 1])
            return basis.decode(c)

    model.load_state_dict(state["weights"])
    model.eval()

    @torch.no_grad()
    def predict(ids):
        return decode(model(x[ids]).numpy())

    return predict


def metrics(K, name, split):
    with (OUT / f"{name}{K}_errors.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == split]
    i = np.array([int(r["id"]) for r in rows])
    k, s = plan()
    assert np.array_equal(
        i, np.flatnonzero((k <= K) & (s == (1 if split == "validation" else 2)))
    )
    return i, np.array([float(r["pct"]) for r in rows])


def stats():
    info = {}
    for name in ["pod", "svd", "fno"]:
        for K in (6, 20):
            ids, v = metrics(K, name, "validation")
            epoch = torch.load(
                OUT / f"{name}{K}.pt", map_location="cpu", weights_only=True
            )["epoch"]
            info[name + str(K)] = {"validation": float(v.mean()), "epoch": epoch}
    win = min(
        ["pod", "svd"],
        key=lambda m: sum(info[m + str(K)]["validation"] for K in (6, 20)),
    )
    print("choice", win, flush=True)
    with (P / "errors.csv").open("w") as f:
        w = csv.writer(f)
        w.writerow(["K", "method", "split", "id", "k", "error_pct"])
        for K in (6, 20):
            k, _idx, _u, _M = dataset(K)
            for name in ["pod", "svd", "fno"]:
                for split in ["validation", "test"]:
                    ids, e = metrics(K, name, split)
                    w.writerows((K, name, split, i, k[i], v) for i, v in zip(ids, e))
                rec = info[name + str(K)]
                rec.update(
                    mean=float(e.mean()),
                    median=float(np.median(e)),
                    p95=float(np.percentile(e, 95)),
                    maximum=float(e.max()),
                )
                print(K, name, rec, flush=True)
    (P / "summary.json").write_text(
        json.dumps({"chosen": win, "results": info}, indent=2)
    )
    return win, info


def profiles(win):
    labels = ["MS-" + win.upper() + "-SNO", "FNO"]
    f, a = plt.subplots(2, 2, figsize=(8.6, 5.3), layout="constrained")
    k = plan()[0]
    for col, K in enumerate([6, 20]):
        for j, m in enumerate([win, "fno"]):
            ids, e = metrics(K, m, "test")
            a[0, col].scatter(
                k[ids],
                e,
                s=7,
                color=C[j],
                alpha=0.75,
                label=labels[j],
                marker=["o", "^"][j],
            )
            history = np.loadtxt(OUT / f"{m}{K}_curve.csv", delimiter=",", skiprows=1)
            a[1, col].plot(
                history[:, 0],
                100 * history[:, 2],
                ["o-", "^--"][j],
                color=C[j],
                ms=3,
                lw=1.25,
                label=labels[j],
            )
        a[0, col].set(
            xlabel="Волновое число k", title=f"K = {K}", yscale="log", xlim=(0, K)
        )
        a[1, col].set(xlabel="Эпоха", yscale="log")
        for ax in a[:, col]:
            ax.grid(alpha=0.18, which="both")
    a[0, 0].set_ylabel("Ошибка на тесте, %")
    a[1, 0].set_ylabel("Проверочная ошибка, %")
    f.legend(
        *a[0, 0].get_legend_handles_labels(),
        loc="outside lower center",
        ncol=2,
        frameon=False,
    )
    finish(f, "profiles")


def ranks(win):
    f, axs = plt.subplots(1, 2, figsize=(8.4, 2.75), layout="constrained")
    for a, K, r in zip(axs, [6, 20], [48, 160]):
        t = np.load(OUT / f"{win}{K}_targets.npz")
        _k, idx, _, _ = dataset(K)
        v = idx[1]
        z = abs(t["c"][v]) ** 2
        tail = np.cumsum(z[:, ::-1], axis=1)[:, ::-1]
        tail = np.column_stack([tail[:, 1:], np.zeros(len(v))])
        err = 100 * np.sqrt((tail + t["residual"][v, None]) / t["norm"][v, None]).mean(
            0
        )
        print("rank", K, err[19], err[r - 1])
        a.semilogy(np.arange(1, r + 1), err[:r], color=C[0], lw=1.6)
        a.plot([20, r], err[[19, r - 1]], "o", color=C[1], ms=5)
        a.set(xlabel="Ранг", title=f"K = {K}")
        a.grid(alpha=0.22, which="both")
    axs[0].set_ylabel("Ошибка проекции, %")
    finish(f, "ranks")


def maps(win):
    f, axes = plt.subplots(2, 3, figsize=(8.5, 5.25), layout="constrained")
    xy, tri = geometry()
    for row, K in enumerate([6, 20]):
        k, idx, u, M = dataset(K)
        ids = idx[2]
        i = ids[np.argmax(k[ids])]
        vals = [u[i]]
        for name in [win, "fno"]:
            predictor = load(K, name)
            _, err = metrics(K, name, "test")
            # Repeat the test evaluation from the saved weights.
            check = []
            for part in np.array_split(ids, 6):
                pred = predictor(part)
                check.extend(100 * relative_l2(M, u[part], pred))
                if i in part:
                    vals.append(pred[np.where(part == i)[0][0]])
            np.testing.assert_allclose(err, check, atol=1e-4, rtol=1e-5)
            print("example", K, k[i], name, err[ids == i], flush=True)
            del predictor
        lim = max(abs(z.real).max() for z in vals)
        for j, (ax, v) in enumerate(zip(axes[row], vals)):
            im = ax.tripcolor(
                *xy.T,
                tri,
                v.real,
                cmap="RdBu_r",
                norm=mpl.colors.AsinhNorm(linear_width=lim / 12, vmin=-lim, vmax=lim),
                shading="gouraud",
                rasterized=True,
            )
            ax.set(aspect="equal", xticks=[-2, 0, 2], yticks=[-2, 0, 2])
            if j == 0:
                ax.set_ylabel(f"k = {k[i]:.3f}")
            if row == 0:
                ax.set_title(["Эталон P1", "MS-" + win.upper() + "-SNO", "FNO"][j])
        bar = f.colorbar(im, ax=axes[row], shrink=0.82)
        ticks = lim * np.array([-1, -0.25, 0, 0.25, 1])
        bar.set_ticks(ticks, labels=[f"{t:.2f}" for t in ticks])
    finish(f, "fields")


if __name__ == "__main__":
    torch.set_num_threads(1)
    win, _ = stats()
    domain()
    profiles(win)
    ranks(win)
    maps(win)
