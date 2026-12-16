"""Рисунки для методички: ``python3 -m eem.manual.figures``.

Пишет PDF-файлы в ``eem/manual/figures/``. Нужны датасет
``data/scattering_100x8`` и обученный запуск ``data/runs/sno``.
Fine-support рисунок строится по сохранённому
``eem/multiscale-sno/results/fine_protocol.json``.
"""

from __future__ import annotations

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

plt.rcParams.update({"figure.dpi": 110, "savefig.bbox": "tight", "font.size": 9})


def save(figure, name: str) -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    figure.savefig(OUTPUT / f"{name}.pdf")
    plt.close(figure)
    print("записан", OUTPUT / f"{name}.pdf")


def save_fine_protocol():
    """Рисунок и краткая сводка по fine-support протоколу ранга 192."""
    path = REPO / "eem/multiscale-sno/results/fine_protocol.json"
    if not path.exists():
        print("пропущен fine-support: нет", path)
        return None
    results = json.loads(path.read_text(encoding="utf-8"))
    bands = ("low", "mid", "high")
    test = results["evaluation"]["test"]["by_band"]
    floor = results["projection_floor"]["test"]["by_band"]
    reference = results["reference_highk"]["by_band"]
    series = (
        ("eem MultiscaleSNO, с нуля", [test[b]["mean_pct"] for b in bands], "C0"),
        ("highk, prior + transfer", [reference[b]["mean_pct"] for b in bands], "C1"),
        ("POD-пол r=192", [floor[b]["mean_pct"] for b in bands], "C2"),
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
    ax.grid(alpha=0.3, axis="y")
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
        summary["gmsfem"] = float(np.mean(relative_l2(dataset.mass_matrix, fields[test],
                                                     np.asarray(large)[test])))
    fine = save_fine_protocol()
    if fine is not None:
        summary["fine_protocol"] = fine
    (OUTPUT / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
