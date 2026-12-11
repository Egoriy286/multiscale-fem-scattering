"""Загрузка и инспекция датасетов :mod:`eem.datasets` (только чтение).

Каталог датасета::

    config.json        рецепт (DatasetConfig)
    etal.msh           мелкая сетка, на которой посчитаны поля
    geometry.npz       dof_coords, triangles, cell_tags, etal_circles
    samples.npz        k0, theta, split, medium_id, frequency_id
    materials.npz      alpha_nodes, n_nodes, alpha_cells, n_cells (по группам)
    u_scat.npy         (samples, nodes) complex128, рассеянное поле
    completed.npy      битовая карта завершённых групп
    dataset_info.json  размеры, split, sha256

Загрузчик лениво мапит ``u_scat.npy`` и не копирует большие поля. Проверяются
размеры, dtype, завершённость и соответствие сетки и рецепта.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy import sparse

from .config import DatasetConfig, load_config
from ..utils.core import read_json, sha256

__all__ = ["ScatteringData", "load_dataset", "inspect_dataset"]


@dataclass
class ScatteringData:
    """Датасет рассеяния с согласованной мелкомасштабной метрикой L2."""

    alpha_nodes: np.ndarray
    n_nodes: np.ndarray
    alpha_cells: np.ndarray
    n_cells: np.ndarray
    u_scat: np.ndarray
    k0: np.ndarray
    theta: np.ndarray
    medium_id: np.ndarray
    frequency_id: np.ndarray
    split: np.ndarray
    coordinates: np.ndarray
    triangles: np.ndarray
    cell_tags: np.ndarray
    circles: np.ndarray
    split_strategy: str
    directory: Path
    config: DatasetConfig | None = None
    _mass: sparse.csr_matrix | None = field(default=None, repr=False)

    def __len__(self) -> int:
        return len(self.k0)

    @property
    def ndofs(self) -> int:
        return len(self.coordinates)

    @property
    def mass_matrix(self) -> sparse.csr_matrix:
        """Согласованная P1-матрица масс (кэш на объекте)."""
        if self._mass is None:
            from ..fem.model import mass_matrix
            self._mass = mass_matrix(self.coordinates, self.triangles)
        return self._mass

    def split_indices(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return tuple(np.flatnonzero(self.split == value) for value in range(3))

    def direction(self, index: int) -> tuple[float, float]:
        """Единичный вектор падающей волны для образца."""
        return float(np.cos(self.theta[index])), float(np.sin(self.theta[index]))

    def total_field(self, index: int) -> np.ndarray:
        """Полное поле ``u_s + exp(i k d·x)`` для образца."""
        from ..fem.model import incident_field
        return np.asarray(self.u_scat[index]) + incident_field(
            self.coordinates, float(self.k0[index]), self.direction(index))

    def relative_l2(self, true: np.ndarray, pred: np.ndarray) -> np.ndarray:
        """Согласованная комплексная L2-ошибка относительно ``true``."""
        from ..utils.metrics import relative_l2
        return relative_l2(self.mass_matrix, true, pred)

    def to_neural_dataset(self):
        """Совместимый контейнер ``neural_operator.data.Dataset`` (если установлен)."""
        from neural_operator.data import Dataset
        return Dataset(
            A=np.ascontiguousarray(self.alpha_nodes), n=np.ascontiguousarray(self.n_nodes),
            u_scat=np.asarray(self.u_scat), theta=self.theta, k0=self.k0,
            medium_id=self.medium_id, split=self.split, coordinates=self.coordinates,
            triangles=self.triangles, A_cells=np.ascontiguousarray(self.alpha_cells),
            n_cells=np.ascontiguousarray(self.n_cells), cell_tags=self.cell_tags,
            circles=self.circles, directory=Path(self.directory),
            frequency_id=self.frequency_id, split_strategy=self.split_strategy,
        )

    def summary(self) -> dict:
        """Компактная сводка для печати/JSON."""
        splits = []
        for name, indices in zip(("train", "validation", "test"), self.split_indices()):
            splits.append({"name": name, "samples": int(len(indices)),
                           "groups": int(len(np.unique(self.frequency_id[indices]))),
                           "media": int(len(np.unique(self.medium_id[indices])))})
        return {"directory": str(self.directory), "samples": len(self),
                "nodes": self.ndofs, "triangles": len(self.triangles),
                "split_strategy": self.split_strategy,
                "k_range": [float(self.k0.min()), float(self.k0.max())],
                "splits": splits}


_REQUIRED = ("config.json", "etal.msh", "geometry.npz", "samples.npz",
             "materials.npz", "u_scat.npy", "completed.npy", "dataset_info.json")


def _paths(directory: str | Path) -> Path:
    directory = Path(directory).expanduser().resolve()
    if directory.is_file():
        directory = directory.parent
    if not directory.is_dir():
        raise FileNotFoundError(f"Каталог датасета не найден: {directory}")
    return directory


def load_dataset(directory: str | Path) -> ScatteringData:
    """Открыть завершённый датасет; ``u_scat`` мапится, а не читается в память."""
    directory = _paths(directory)
    missing = [name for name in _REQUIRED if not (directory / name).exists()]
    if missing:
        raise ValueError(f"Датасет неполон, нет файлов: {missing}")
    config = load_config(directory / "config.json")
    info = read_json(directory / "dataset_info.json")
    if info.get("complete") is not True:
        raise ValueError("Генерация датасета не была завершена (complete != true)")
    completed = np.load(directory / "completed.npy", allow_pickle=False)
    groups = int(info["groups"])
    if completed.shape != (groups,) or completed.dtype != bool or not completed.all():
        raise ValueError("Битовая карта завершённых групп неполна")
    with np.load(directory / "geometry.npz", allow_pickle=False) as archive:
        coordinates = archive["dof_coords"][:, :2]
        triangles = archive["triangles"]
        cell_tags = archive["cell_tags"] if "cell_tags" in archive else np.zeros(len(triangles), np.int32)
        circles = archive["etal_circles"] if "etal_circles" in archive else np.zeros((0, 4))
    with np.load(directory / "samples.npz", allow_pickle=False) as archive:
        samples = {key: archive[key] for key in
                   ("k0", "theta", "split", "medium_id", "frequency_id")}
    with np.load(directory / "materials.npz", allow_pickle=False) as archive:
        materials = {key: archive[key] for key in
                     ("alpha_nodes", "n_nodes", "alpha_cells", "n_cells")}
    labels = np.load(directory / "u_scat.npy", mmap_mode="r", allow_pickle=False)
    count, nodes = info["samples"], info["nodes"]
    if labels.shape != (count, nodes) or labels.dtype != np.complex128:
        raise ValueError(f"u_scat.npy: ожидались ({count}, {nodes}) complex128, "
                         f"получено {labels.shape} {labels.dtype}")
    if not np.array_equal(samples["k0"], np.repeat(info["frequencies"], config.n_directions)):
        raise ValueError("samples.npz не соответствует списку частот рецепта")
    # Материалы хранятся по группам; вакуумный статический случай — одной строкой.
    if config.medium_mode == "static":
        rows = np.zeros(count, dtype=int)
    else:
        rows = samples["frequency_id"].astype(int)
    arrays = {name: np.broadcast_to(values[rows], (count, values.shape[1]))
              for name, values in materials.items()}
    return ScatteringData(
        alpha_nodes=arrays["alpha_nodes"], n_nodes=arrays["n_nodes"],
        alpha_cells=arrays["alpha_cells"], n_cells=arrays["n_cells"],
        u_scat=labels, k0=samples["k0"], theta=samples["theta"],
        medium_id=samples["medium_id"], frequency_id=samples["frequency_id"],
        split=samples["split"], coordinates=coordinates, triangles=triangles,
        cell_tags=cell_tags, circles=circles, split_strategy=info["split_strategy"],
        directory=directory, config=config,
    )


def inspect_dataset(directory: str | Path) -> dict:
    """Сводка без загрузки полей: размеры, split, sha256 и статус групп."""
    directory = _paths(directory)
    result = {"directory": str(directory)}
    info_path = directory / "dataset_info.json"
    if info_path.exists():
        info = read_json(info_path)
        result.update({key: info[key] for key in
                       ("samples", "nodes", "triangles", "groups", "splits", "complete")
                       if key in info})
        result["sha256"] = info.get("sha256", {})
    path = directory / "completed.npy"
    if path.exists():
        completed = np.load(path, allow_pickle=False)
        result["completed_groups"] = int(completed.sum())
        result["groups"] = int(len(completed))
    if (directory / "config.json").exists():
        result["config"] = load_config(directory / "config.json").to_dict()
    result["files"] = {name: {"bytes": (directory / name).stat().st_size,
                              "sha256": sha256(directory / name)}
                       for name in _REQUIRED if (directory / name).exists()}
    multiscale = directory / "multiscale"
    if multiscale.is_dir():
        result["multiscale"] = sorted(path.name for path in multiscale.iterdir() if path.is_dir())
    return result
