"""Рисунки для методички: ``python3 -m eem.manual.figures``.

Пишет PDF-файлы в ``eem/manual/figures/``. Нужны датасет
``data/scattering_100x8`` и обученный запуск ``data/runs/sno``.
Fine-support рисунки строятся по сохранённым
``eem/multiscale-sno/results/fine_protocol.json`` и
``eem/multiscale-sno/results/fine_diagnostics.json``, а data-efficiency —
по ``experiments/highk_svd_gmsfem/results/sample_efficiency.csv``.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt                      # noqa: E402

from .. import viz                                   # noqa: E402
from ..datasets import load_dataset                  # noqa: E402
from ..fem import load_mesh, material_from_case      # noqa: E402
from ..models import PODOperator                     # noqa: E402
from ..pod import PODBasis                           # noqa: E402
from ..utils.metrics import relative_l2              # noqa: E402

REPO = Path(__file__).resolve().parents[2]
OUTPUT = Path(__file__).resolve().parent / "figures"
DATASET = REPO / "data/scattering_100x8"
RUN = REPO / "data/runs/sno"
FINE_PROTOCOL = REPO / "eem/multiscale-sno/results/fine_protocol.json"
FINE_DIAGNOSTICS = REPO / "eem/multiscale-sno/results/fine_diagnostics.json"
HIGHK_RESULTS = REPO / "experiments/highk_svd_gmsfem/results"

plt.rcParams.update({"figure.dpi": 110, "savefig.bbox": "tight", "font.size": 9})

# Качественная цветовая схема Okabe--Ito, пригодная для нарушений цветного зрения.
COLORS = {"eem": "#0072B2", "highk": "#D55E00", "floor": "#009E73",
          "validation": "#CC79A7", "grey": "0.45"}


def save(figure, name: str) -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    figure.savefig(OUTPUT / f"{name}.pdf")
    plt.close(figure)
    print("записан", OUTPUT / f"{name}.pdf")


def _style_axis(ax, grid_axis: str = "y") -> None:
    """Убрать верхнюю/правую рамки и оставить лёгкую сетку."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(alpha=0.25, axis=grid_axis)


def _read_json(path: Path):
    return None if not path.exists() else json.loads(path.read_text(encoding="utf-8"))


def save_fine_protocol(report=None):
    """Рисунок и краткая сводка по fine-support протоколу ранга 192."""
    if report is None:
        report = _read_json(FINE_PROTOCOL)
    if report is None:
        print("пропущен fine-support: нет", FINE_PROTOCOL)
        return None
    bands = ("low", "mid", "high")
    test = report["evaluation"]["test"]["by_band"]
    floor = report["projection_floor"]["test"]["by_band"]
    reference = report["reference_highk"]["by_band"]
    series = (
        ("eem MultiscaleSNO, с нуля", [test[b]["mean_pct"] for b in bands], COLORS["eem"]),
        ("highk, prior + transfer", [reference[b]["mean_pct"] for b in bands], COLORS["highk"]),
        ("POD-пол r=192", [floor[b]["mean_pct"] for b in bands], COLORS["floor"]),
    )
    figure, ax = plt.subplots(figsize=(7.0, 3.2))
    x = np.arange(len(bands))
    width = 0.26
    for offset, (label, values, color) in enumerate(series):
        positions = x + (offset - 1) * width
        ax.bar(positions, values, width, label=label, color=color)
        for position, value in zip(positions, values):
            ax.text(position, value + 0.04, f"{value:.2f}", ha="center",
                    va="bottom", fontsize=6)
    ax.set_xticks(x)
    ax.set_xticklabels([r"$k\in[0,2]$", r"$k\in[0,6]$", r"$k\in[0,20]$"])
    ax.set_xlabel("диапазон")
    ax.set_ylabel("средняя тестовая ошибка, %")
    ax.set_title("Fine-support, ранг 192")
    ax.set_ylim(0, 1.18 * max(max(values) for _, values, _ in series))
    _style_axis(ax)
    ax.legend(fontsize=7, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.2),
              frameon=False)
    save(figure, "fine_protocol")
    return {
        "source": "eem/multiscale-sno/results/fine_protocol.json",
        "test_mean_pct": {b: test[b]["mean_pct"] for b in bands},
        "test_median_pct": {b: test[b]["median_pct"] for b in bands},
        "test_p95_pct": {b: test[b]["p95_pct"] for b in bands},
        "projection_floor_test_mean_pct": {b: floor[b]["mean_pct"] for b in bands},
        "reference_highk_mean_pct": {b: reference[b]["mean_pct"] for b in bands},
    }



def save_fine_training_efficiency(report) -> None:
    """Кривые обучения и эффективность по числу запросов для fine-support."""
    if report is None:
        return
    history = [row for row in report["model"]["history"]
               if isinstance(row["epoch"], int)]
    figure, axes = plt.subplots(1, 2, figsize=(9.2, 3.2), layout="constrained")

    ax = axes[0]
    epochs = np.asarray([row["epoch"] for row in history], dtype=float)
    ax.semilogy(epochs, 100.0 * np.asarray([row["train"] for row in history]),
                color=COLORS["eem"], lw=1.2, label="train")
    ax.semilogy(epochs, 100.0 * np.asarray([row["validation"] for row in history]),
                color=COLORS["validation"], lw=1.2, label="validation")
    best = int(report["model"]["best_epoch"])
    ax.axvline(best, color=COLORS["grey"], ls="--", lw=0.8,
               label=f"лучшая эпоха {best}")
    ax.set_xlim(0, max(epochs))
    ax.set_xlabel("эпоха")
    ax.set_ylabel("относительная ошибка, %")
    ax.set_title("(а) Обучение eem-модели")
    ax.legend(fontsize=7, frameon=False)
    _style_axis(ax, "both")
    ax.grid(which="minor", alpha=0.12, axis="y")

    ax = axes[1]
    efficiency = HIGHK_RESULTS / "sample_efficiency.csv"
    if efficiency.exists():
        with efficiency.open(encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        total = np.asarray([float(row["total_unique_training_queries"]) for row in rows])
        mean = np.asarray([float(row["mean"]) for row in rows])
        low = np.asarray([float(row["minimum"]) for row in rows])
        high = np.asarray([float(row["maximum"]) for row in rows])
        ax.fill_between(total, low, high, color=COLORS["highk"], alpha=0.16,
                        label="highk, min–max по seed")
        ax.plot(total, mean, "o-", color=COLORS["highk"], ms=3.5, lw=1.1,
                label="highk, prior + transfer")
    else:
        ax.text(0.5, 0.5, "нет sample_efficiency.csv", ha="center", va="center",
                transform=ax.transAxes, color=COLORS["grey"])
    eem_mean = float(report["evaluation"]["test"]["overall"]["mean_pct"])
    ax.scatter([2000], [eem_mean], marker="*", s=110, color=COLORS["eem"], zorder=5,
               label="eem, с нуля (без prior)")
    ax.set_xlabel("всего обучающих запросов")
    ax.set_ylabel("тестовая ошибка, %")
    ax.set_title("(б) Эффективность по данным")
    ax.set_ylim(1.4, 7.8)
    ax.legend(fontsize=7, frameon=False, loc="upper right")
    _style_axis(ax, "y")
    save(figure, "fine_training_efficiency")


def save_fine_error_profile(diagnostics) -> None:
    """Профиль ошибки по k и распределение ошибок на fine-support тесте."""
    if diagnostics is None:
        return
    test = diagnostics["test"]
    k_values = np.asarray(test["k"], dtype=float)
    eem = np.asarray(test["eem_error_pct"], dtype=float)
    floor = np.asarray(test["pod_floor_pct"], dtype=float)
    seeds = diagnostics["protocol"]["reference_seeds"]
    highk = np.asarray([test["highk_n2000_error_pct"][str(seed)]
                        for seed in seeds], dtype=float)
    order = np.argsort(k_values)
    k_sorted = k_values[order]
    figure, axes = plt.subplots(1, 2, figsize=(9.2, 3.3), sharey=True,
                                layout="constrained")

    ax = axes[0]
    ax.fill_between(k_sorted, highk.min(axis=0)[order], highk.max(axis=0)[order],
                    color=COLORS["highk"], alpha=0.16, label="highk, min–max по seed")
    ax.semilogy(k_sorted, highk.mean(axis=0)[order], color=COLORS["highk"],
                lw=1.0, label="highk, среднее по seed")
    ax.semilogy(k_sorted, eem[order], ".", color=COLORS["eem"], ms=3.2,
                label="eem, с нуля")
    ax.semilogy(k_sorted, floor[order], "--", color=COLORS["floor"], lw=1.0,
                label="POD-пол r=192")
    for threshold in (2.0, 6.0):
        ax.axvline(threshold, color="0.72", ls=":", lw=0.8)
    ax.set_xlim(0, 20.2)
    ax.set_ylim(0.1, 400.0)
    ax.set_xlabel("$k$")
    ax.set_ylabel("относительная ошибка, %")
    ax.set_title("(а) Ошибка по частоте")
    ax.legend(fontsize=6.5, frameon=True, framealpha=0.9, loc="upper left", ncol=2)
    _style_axis(ax, "both")
    ax.grid(which="minor", alpha=0.12, axis="y")

    ax = axes[1]
    groups = [("eem\nс нуля", eem, COLORS["eem"])]
    for seed, values in zip(seeds, highk):
        groups.append((f"highk\nseed {seed}", values, COLORS["highk"]))
    groups.append(("POD-пол", floor, COLORS["floor"]))
    box = ax.boxplot([values for _, values, _ in groups], widths=0.55,
                     patch_artist=True, showmeans=True,
                     medianprops={"color": "black", "lw": 1.0},
                     meanprops={"marker": "D", "markerfacecolor": "white",
                                "markeredgecolor": "black", "markersize": 3.2},
                     whiskerprops={"color": "0.3", "lw": 0.7},
                     capprops={"color": "0.3", "lw": 0.7},
                     flierprops={"marker": ".", "markersize": 2.2, "alpha": 0.35})
    for patch, (_, _, color) in zip(box["boxes"], groups):
        patch.set_facecolor(color)
        patch.set_alpha(0.5)
    ax.set_xticks(np.arange(1, len(groups) + 1))
    ax.set_xticklabels([label for label, _, _ in groups], fontsize=7)
    ax.set_yscale("log")
    ax.set_title("(б) Распределение ошибок")
    _style_axis(ax, "both")
    ax.grid(which="minor", alpha=0.12, axis="y")
    save(figure, "fine_error_profile")


def save_baseline_diagnostics(dataset, operator, truth, prediction, coarse) -> None:
    """Parity и распределение ошибок SNO/GMsFEM на стандартном тесте."""
    sno = relative_l2(dataset.mass_matrix, truth, prediction)
    gmsfem = relative_l2(dataset.mass_matrix, truth, coarse)
    pod = np.atleast_1d(operator.basis.projection_error(truth))
    figure, axes = plt.subplots(1, 2, figsize=(9.2, 3.3), layout="constrained")

    ax = axes[0]
    truth_amp = np.max(np.abs(truth), axis=1)
    pred_amp = np.max(np.abs(prediction), axis=1)
    coarse_amp = np.max(np.abs(coarse), axis=1)
    ax.scatter(truth_amp, pred_amp, s=16, alpha=0.8, color=COLORS["eem"],
               label=f"eem SNO (среднее {100 * sno.mean():.3f}%)", linewidths=0)
    ax.scatter(truth_amp, coarse_amp, s=16, alpha=0.65, color=COLORS["highk"],
               label=f"GMsFEM (среднее {100 * gmsfem.mean():.2f}%)", linewidths=0)
    limits = np.asarray([[truth_amp.min(), pred_amp.min(), coarse_amp.min()],
                         [truth_amp.max(), pred_amp.max(), coarse_amp.max()]])
    lim = limits.min(), limits.max()
    ax.plot(lim, lim, "k--", lw=1.0)
    ax.set_xlim(*lim)
    ax.set_ylim(*lim)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel(r"эталон, $\max|u_s|$")
    ax.set_ylabel(r"прогноз, $\max|u_s|$")
    ax.set_title("(а) Parity по максимальной амплитуде")
    ax.legend(fontsize=6.5, frameon=False, loc="upper left")
    _style_axis(ax, "both")

    ax = axes[1]
    box = ax.boxplot([100 * sno, 100 * gmsfem, 100 * pod], widths=0.55,
                     patch_artist=True, showmeans=True,
                     medianprops={"color": "black", "lw": 1.0},
                     meanprops={"marker": "D", "markerfacecolor": "white",
                                "markeredgecolor": "black", "markersize": 3.2},
                     whiskerprops={"color": "0.3", "lw": 0.7},
                     capprops={"color": "0.3", "lw": 0.7},
                     flierprops={"marker": ".", "markersize": 2.2, "alpha": 0.35})
    for patch, color in zip(box["boxes"], (COLORS["eem"], COLORS["highk"],
                                            COLORS["floor"])):
        patch.set_facecolor(color)
        patch.set_alpha(0.5)
    ax.set_xticks([1, 2, 3])
    ax.set_xticklabels(["eem SNO", "GMsFEM", "POD-пол"])
    ax.set_yscale("log")
    ax.set_ylabel("относительная ошибка, %")
    ax.set_title("(б) Распределение по тесту")
    _style_axis(ax, "both")
    save(figure, "baseline_diagnostics")


def main() -> int:
    dataset = load_dataset(DATASET)
    mesh = load_mesh(DATASET / "etal.msh")
    with np.load(DATASET / "geometry.npz") as data:
        mesh.circles = data["etal_circles"]
    material = material_from_case(mesh, "notebook")
    train, validation, test = dataset.split_indices()
    fields = np.asarray(dataset.u_scat)

    save(viz.plot_materials(mesh, material), "material")
    save(viz.plot_coarse_grid(mesh, 10), "coarse_grid")

    basis = PODBasis.fit(fields[train], rank=32, mass=dataset.mass_matrix)
    figure, axes = plt.subplots(1, 2, figsize=(8.4, 3.0))
    axes[0].semilogy(np.arange(1, len(basis.singular_values) + 1), basis.singular_values,
                     "o-", ms=3, lw=1, color="C0")
    axes[0].set_xlabel("номер моды $j$")
    axes[0].set_ylabel(r"$\sigma_j$")
    axes[0].set_title("Спектр POD (train, rank 32)")
    axes[0].grid(alpha=0.3, which="both")
    ranks = (2, 4, 6, 8, 12, 16, 24, 32)
    errors = []
    for rank in ranks:
        small = PODBasis.fit(fields[train], rank=rank, mass=dataset.mass_matrix)
        errors.append(float(np.mean(small.projection_error(fields[test]))))
    axes[1].semilogy(ranks, errors, "s-", ms=3, lw=1, color="C1", label="test, среднее")
    axes[1].semilogy(ranks, [0.0] * len(ranks), "none")
    axes[1].semilogy(ranks, [PODBasis.fit(fields[train], rank=r,
                                          mass=dataset.mass_matrix).truncation_error()
                             for r in ranks], "--", lw=1, color="0.4", label="невязка усечения")
    axes[1].set_xlabel("ранг $r$")
    axes[1].set_ylabel("относительная ошибка")
    axes[1].set_title("Ошибка проекции на POD")
    axes[1].grid(alpha=0.3, which="both")
    axes[1].legend(fontsize=7)
    save(figure, "pod")

    # формы первых мод POD: качественное объяснение спектра
    figure, axes = plt.subplots(1, 4, figsize=(9.6, 2.6))
    for index, ax in enumerate(axes):
        viz.plot_field(mesh, basis.modes[:, index], part="real", ax=ax,
                       title=rf"$\phi^{{({index + 1})}}_h$, $\sigma={basis.singular_values[index]:.2f}$",
                       circles=True)
    figure.tight_layout()
    save(figure, "modes")

    operator = PODOperator.load(RUN)
    prediction = operator.predict_dataset(dataset, test[:4])
    figure = viz.plot_fields(mesh, {"МКЭ, Re $u_s$": fields[test[0]],
                                    "SNO, Re $u_s$": prediction[0]},
                             part="real", ncols=2, panel_size=(4.4, 3.8), circles=True)
    save(figure, "field")
    save(viz.plot_error(mesh, fields[test[0]], prediction[0]), "error_map")

    results = {split: operator.evaluate(dataset, split)
               for split in ("train", "validation", "test")}
    figure, ax = plt.subplots(figsize=(5.6, 3.0))
    for split, color in zip(("train", "validation", "test"), ("C0", "C1", "C2")):
        ax.hist(100 * results[split]["errors"], bins=30, alpha=0.65, label=split, color=color)
    ax.set_xlabel("относительная ошибка, %")
    ax.set_ylabel("число полей")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    ax.set_title("Распределение ошибки SNO по split")
    save(figure, "errors_split")

    history = [row for row in operator.history if isinstance(row["epoch"], int)]
    figure, ax = plt.subplots(figsize=(5.6, 3.0))
    ax.semilogy([row["epoch"] for row in history], [row["train"] for row in history], label="train")
    ax.semilogy([row["epoch"] for row in history], [row["validation"] for row in history],
                label="validation")
    ax.axhline(operator.basis.truncation_error(), color="0.4", ls="--", lw=1,
               label="предел POD")
    ax.set_xlabel("эпоха")
    ax.set_ylabel("относительная ошибка")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, which="both")
    ax.set_title("Обучение SNO")
    save(figure, "training")

    ks = np.linspace(1.0, 2.0, 21)
    thetas = np.linspace(0.0, 2 * np.pi, 16, endpoint=False)
    grid = operator.predict_grid(ks, thetas)
    figure, ax = plt.subplots(figsize=(5.6, 3.0))
    image = ax.imshow(np.abs(grid).max(axis=-1).T, aspect="auto", origin="lower",
                      extent=[ks[0], ks[-1], 0, 2 * np.pi], cmap="viridis")
    figure.colorbar(image, ax=ax, label=r"$\max|u_s|$")
    ax.set_xlabel("$k$")
    ax.set_ylabel(r"$\theta$")
    ax.set_title("Амплитуда рассеяния: частота и направление")
    save(figure, "amplitude")

    coarse = DATASET / "multiscale/n10_t2_m16/u_scat.npy"
    summary = {"splits": {name: {key: results[name][key]
                                 for key in ("samples", "mean", "median", "p95", "max")}
                          for name in results},
               "pod_rank": int(operator.basis.rank),
               "pod_truncation": float(operator.basis.truncation_error()),
               "parameters": int(operator.describe()["parameters"]),
               "indices": int(dataset.ndofs)}
    if coarse.exists():
        large = np.load(coarse, mmap_mode="r")
        coarse_test = np.asarray(large)[test]
        summary["gmsfem"] = float(np.mean(relative_l2(
            dataset.mass_matrix, fields[test], coarse_test)))
        save_baseline_diagnostics(dataset, operator, fields[test],
                                  operator.predict_dataset(dataset, test), coarse_test)

    fine_report = _read_json(FINE_PROTOCOL)
    fine = save_fine_protocol(fine_report)
    if fine is not None:
        summary["fine_protocol"] = fine
    if fine_report is not None:
        save_fine_training_efficiency(fine_report)
        diagnostics = _read_json(FINE_DIAGNOSTICS)
        if diagnostics is not None:
            save_fine_error_profile(diagnostics)
    (OUTPUT / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
