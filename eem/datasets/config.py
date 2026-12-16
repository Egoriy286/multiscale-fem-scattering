"""Рецепт датасета и дешёвое планирование без импорта FEM-окружения.

Рецепт полностью определяет содержимое каталога: смена любого поля делает
существующий каталог несовместимым (генератор откажется в него писать).

Два режима:

``static``
    один фиксированный материал (``case`` или ``fixed_medium_id``), набор
    частот ``k_range`` и направлений; split — по частотам, чтобы исключить
    утечку между train/validation/test.
``variable``
    своя случайная среда на каждую группу (частоту), split — по средам.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from numbers import Real
from pathlib import Path

import numpy as np

MEDIUM_MODES = ("static", "variable")
DEFAULT_OUTPUT = "data/scattering_k0_20"


@dataclass(frozen=True)
class DatasetConfig:
    """Полный рецепт генерации датасета рассеяния."""

    medium_mode: str = "static"
    case: str | None = "notebook"
    n_frequencies: int = 100
    n_directions: int = 8
    k_range: tuple = (0.0, 20.0)
    h: float = 0.04
    n_coarse: int = 10
    seed: int = 2026
    fixed_medium_id: int = 0
    active_range: tuple = (3, 10)
    alpha_range: tuple = (0.6, 0.9)
    n_range: tuple = (1.5, 3.0)
    split_fractions: tuple = (0.67, 0.17, 0.16)
    reference_mesh: bool = False
    quadrature_order: int = 8
    mesh_backend: str = "auto"

    # -- нормализация ------------------------------------------------------
    def to_dict(self) -> dict:
        """JSON-представление рецепта (стабильное сравнение с config.json)."""
        values = asdict(self)
        for name in ("k_range", "active_range", "alpha_range", "n_range", "split_fractions"):
            values[name] = [float(value) for value in values[name]]
        return json.loads(json.dumps(values, default=lambda value: value.item()))


def _integer(name: str, value, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < minimum:
        raise ValueError(f"{name} должно быть целым числом >= {minimum}")
    return int(value)


def _interval(name: str, values, *, strict: bool = False) -> tuple[float, float]:
    array = np.asarray(values, dtype=float)
    if array.shape != (2,) or not np.all(np.isfinite(array)):
        raise ValueError(f"{name} требует два конечных числа")
    low, high = float(array[0]), float(array[1])
    if not 0 < low <= high or (strict and low == high):
        raise ValueError(f"{name} требует положительных значений lo {'<' if strict else '<='} hi")
    return low, high


def validate_config(config: DatasetConfig) -> DatasetConfig:
    """Проверить рецепт до любого импорта Gmsh/DOLFINx и записи на диск."""
    if not isinstance(config, DatasetConfig):
        raise TypeError("Ожидается DatasetConfig")
    if config.medium_mode not in MEDIUM_MODES:
        raise ValueError(f"medium_mode должен быть одним из {MEDIUM_MODES}")
    from ..fem.model import MATERIALS
    if config.medium_mode == "static" and config.case is not None and config.case not in MATERIALS:
        raise ValueError(f"case должен быть None или одним из {tuple(MATERIALS)}")
    _integer("n_frequencies", config.n_frequencies, 3)
    _integer("n_directions", config.n_directions, 1)
    _integer("n_coarse", config.n_coarse, 1)
    _integer("seed", config.seed, 0)
    _integer("fixed_medium_id", config.fixed_medium_id, 0)
    _integer("quadrature_order", config.quadrature_order, 1)
    if config.mesh_backend not in ("auto", "gmsh", "dolfinx"):
        raise ValueError("mesh_backend должен быть 'auto', 'gmsh' или 'dolfinx'")
    if not (isinstance(config.h, Real) and not isinstance(config.h, bool)
            and np.isfinite(config.h) and config.h > 0):
        raise ValueError("h должно быть положительным конечным числом")
    k = np.asarray(config.k_range, dtype=float)
    if k.shape != (2,) or not np.all(np.isfinite(k)) or not 0 <= k[0] < k[1] <= 20:
        raise ValueError("k_range требует 0 <= lo < hi <= 20")
    _interval("alpha_range", config.alpha_range)
    _interval("n_range", config.n_range)
    active = np.asarray(config.active_range, dtype=float)
    if active.shape != (2,) or not np.all(np.isfinite(active)):
        raise ValueError("active_range требует два целых числа")
    low, high = _integer("active_range[0]", int(active[0]), 0), _integer("active_range[1]", int(active[1]), 0)
    if not low <= high <= 24:
        raise ValueError("active_range требует упорядоченные числа в [0, 24]")
    fractions = np.asarray(config.split_fractions, dtype=float)
    if (fractions.shape != (3,) or not np.all(np.isfinite(fractions))
            or np.any(fractions < 0) or not np.isclose(fractions.sum(), 1.0)):
        raise ValueError("Три неотрицательные доли split должны давать в сумме 1")
    if len(np.unique(np.linspace(*config.k_range, int(config.n_frequencies)))) != config.n_frequencies:
        raise ValueError("k_range не даёт уникальных частот при данном n_frequencies")
    train, validation = np.floor(fractions[:2] * config.n_frequencies).astype(int)
    if train < 1 or validation < 1 or config.n_frequencies - train - validation < 1:
        raise ValueError("Доли split должны оставить непустые train/validation/test")
    return config


def recipe_matches(saved: dict, config: DatasetConfig) -> bool:
    """Совпадает ли сохранённый ``config.json`` с рецептом (недостающие — по умолчанию)."""
    merged = dict(DatasetConfig().to_dict())
    merged.update(saved)
    return json.loads(json.dumps(merged)) == config.to_dict()


def plan_dataset(config: DatasetConfig = DatasetConfig()) -> dict:
    """Размеры, группы split и параметры сетки без записи на диск."""
    validate_config(config)
    groups = int(config.n_frequencies)
    fractions = np.asarray(config.split_fractions, dtype=float)
    train, validation = np.floor(fractions[:2] * groups).astype(int)
    sizes = (int(train), int(validation), int(groups - train - validation))
    directions = int(config.n_directions)
    static = config.medium_mode == "static"
    return {
        "medium_mode": config.medium_mode,
        "split_strategy": "frequency" if static else "medium",
        "groups": groups,
        "samples": groups * directions,
        "directions": directions,
        "media": 1 if static else groups,
        "splits": [{"name": name, "groups": count, "samples": count * directions}
                   for name, count in zip(("train", "validation", "test"), sizes)],
        "k_range": [float(value) for value in config.k_range],
        "frequencies": [float(value) for value in np.linspace(*config.k_range, groups)],
        "mesh": {"h": float(config.h), "n_coarse": int(config.n_coarse),
                 "reference": bool(config.reference_mesh)},
        "config": config.to_dict(),
    }


def load_config(path: str | Path) -> DatasetConfig:
    """Прочитать ``config.json`` (файл или каталог датасета) и проверить его."""
    path = Path(path).expanduser()
    if path.is_dir():
        path = path / "config.json"
    values = json.loads(path.read_text())
    if not isinstance(values, dict):
        raise ValueError("config.json должен содержать JSON-объект")
    for name in ("k_range", "active_range", "alpha_range", "n_range", "split_fractions"):
        if name in values and isinstance(values[name], list):
            values[name] = tuple(values[name])
    try:
        config = DatasetConfig(**values)
    except TypeError as error:
        raise ValueError(f"Неизвестные или недостающие поля рецепта: {error}") from error
    return validate_config(config)
