"""Генерация решений МКЭ и запись датасета в ``data/``.

Генерация возобновляемая и атомарная:

1. каталог помечается ``config.json`` (иной рецепт в том же каталоге — ошибка);
2. сетка, геометрия, список запросов и материалы пишутся один раз и при
   повторном запуске сверяются поэлементно;
3. поля ``u_scat`` пишутся в ``.npy``-memmap по группам частот; после
   flush группы ставится бит в ``completed.npy``;
4. ``dataset_info.json`` пишется только после полного завершения и содержит
   sha256 всех файлов и диагностику солвера.

Отдельная стадия :func:`generate_multiscale_fields` пересчитывает те же
запросы крупным решателем и складывает результаты в ``multiscale/<spec>/``.
"""

from __future__ import annotations

from pathlib import Path
from time import perf_counter
from typing import Callable

import numpy as np

from .config import DatasetConfig, plan_dataset, recipe_matches, validate_config
from .loading import ScatteringData, load_dataset
from ..utils.core import open_memmap, read_json, save_npy, save_npz, sha256, write_json
from ..utils.core import group_split

__all__ = ["generate_dataset", "generate_multiscale_fields", "DEFAULT_LABEL_FILE"]

DEFAULT_LABEL_FILE = "u_scat.npy"
Progress = Callable[[str], None] | None


def _report(progress: Progress, message: str) -> None:
    if progress is None:
        return
    if progress is print:
        print(message, flush=True)
    else:
        progress(message)


def _files(directory: Path) -> dict[str, Path]:
    return {
        "config": directory / "config.json",
        "mesh": directory / "etal.msh",
        "geometry": directory / "geometry.npz",
        "samples": directory / "samples.npz",
        "materials": directory / "materials.npz",
        "labels": directory / DEFAULT_LABEL_FILE,
        "completed": directory / "completed.npy",
        "info": directory / "dataset_info.json",
    }


# --------------------------------------------------------------------------
# Запросы, геометрия, материалы
# --------------------------------------------------------------------------
def make_queries(config: DatasetConfig) -> dict[str, np.ndarray]:
    """Частоты, направления, номера групп и split — детерминированно из рецепта."""
    validate_config(config)
    groups = int(config.n_frequencies)
    directions = int(config.n_directions)
    frequencies = np.linspace(*config.k_range, groups)
    frequency_id = np.repeat(np.arange(groups, dtype=np.int32), directions)
    omega = 2 * np.pi / directions
    theta = np.empty(groups * directions)
    for group in range(groups):
        offset = np.random.default_rng([int(config.seed), group, 2]).uniform(0.0, omega)
        theta[group * directions:(group + 1) * directions] = offset + omega * np.arange(directions)
    static = config.medium_mode == "static"
    medium_id = (np.zeros(len(theta), dtype=np.int32) if static
                 else frequency_id.copy())
    split_group = frequency_id if static else medium_id
    return {
        "frequencies": frequencies,
        "frequency_id": frequency_id,
        "k0": frequencies[frequency_id],
        "theta": theta,
        "medium_id": medium_id,
        "split": group_split(split_group, config.split_fractions, config.seed),
    }


def _default_circles() -> np.ndarray:
    """Круги CAD с physical tag ``2..25`` (для хранения и визуализации)."""
    from gmsfem.geometry import inclusion_circles
    circles = inclusion_circles().copy()
    circles[:, 3] = np.arange(2, 2 + len(circles))
    return circles


def _materials_per_group(mesh, config: DatasetConfig, groups: int):
    """Материал каждой группы: одна среда (static) или своя на группу (variable)."""
    from ..fem.model import draw_material, material_from_case
    if config.medium_mode == "static":
        if config.case is not None:
            material = material_from_case(mesh, config.case)
        else:
            material = draw_material(mesh, seed=config.seed, medium_id=config.fixed_medium_id,
                                     active_range=config.active_range,
                                     alpha_range=config.alpha_range, n_range=config.n_range)
        return [material]
    return [draw_material(mesh, seed=config.seed, medium_id=group,
                          active_range=config.active_range,
                          alpha_range=config.alpha_range, n_range=config.n_range)
            for group in range(groups)]


def _write_static_inputs(files: dict[str, Path], mesh, config: DatasetConfig,
                         queries: dict[str, np.ndarray], groups: int) -> None:
    """Записать и при повторе сверить геометрию, запросы и материалы."""
    arrays = dict(dof_coords=mesh.coordinates, triangles=mesh.triangles,
                  cell_tags=mesh.cell_tags, etal_circles=_default_circles())
    samples = {key: queries[key] for key in ("k0", "theta", "split", "medium_id", "frequency_id")}
    materials_per_group = _materials_per_group(mesh, config, groups)
    materials = {
        "alpha_nodes": np.array([material.alpha_nodes(mesh) for material in materials_per_group]),
        "n_nodes": np.array([material.n_nodes(mesh) for material in materials_per_group]),
        "alpha_cells": np.array([material.alpha_cells for material in materials_per_group]),
        "n_cells": np.array([material.n_cells for material in materials_per_group]),
    }
    for name, table, path in (("geometry", arrays, files["geometry"]),
                              ("samples", samples, files["samples"]),
                              ("materials", materials, files["materials"])):
        if path.exists():
            with np.load(path, allow_pickle=False) as saved:
                keys = set(saved.files)
                if keys != set(table) or any(not np.array_equal(saved[key], value)
                                             for key, value in table.items()):
                    raise ValueError(f"Сохранённые {name} отличаются от рецепта: используйте новый каталог")
        else:
            save_npz(path, **table)


# --------------------------------------------------------------------------
# Основная генерация
# --------------------------------------------------------------------------
def generate_dataset(directory: str | Path, config: DatasetConfig = DatasetConfig(),
                     *, progress: Progress = print) -> ScatteringData:
    """Создать/продолжить датасет и вернуть его в режиме чтения."""
    validate_config(config)
    plan = plan_dataset(config)
    root = Path(directory).expanduser().resolve()
    files = _files(root)
    recipe = config.to_dict()
    if files["config"].exists():
        if not recipe_matches(read_json(files["config"]), config):
            raise ValueError("Каталог содержит другой рецепт: выберите новый --output")
    else:
        if root.exists() and any(root.iterdir()):
            raise ValueError("Непустой каталог без config.json: откажитесь от перезаписи или смените каталог")
        root.mkdir(parents=True, exist_ok=True)
        write_json(files["config"], recipe)
    if files["info"].exists():
        _report(progress, f"Датасет уже завершён: {root}")
        return load_dataset(root)

    from ..fem.readers import ensure_mesh
    from ..fem.model import load_mesh
    from ..fem.solver import HelmholtzSolver

    started = perf_counter()
    if config.reference_mesh and 20 % int(config.n_coarse):
        raise ValueError("Эталонная сетка построена для n_coarse, делящего 20")
    ensure_mesh(files["mesh"], h=config.h, n_coarse=config.n_coarse,
                reference=config.reference_mesh)
    mesh = load_mesh(files["mesh"], backend=config.mesh_backend,
                     quadrature_order=config.quadrature_order)
    mesh.coarse_of_cell(config.n_coarse)  # сетка должна быть согласована с крупной
    groups = int(config.n_frequencies)
    queries = make_queries(config)
    _write_static_inputs(files, mesh, config, queries, groups)
    _report(progress, f"Сетка: {mesh.ndofs} DOF, {mesh.ncells} треугольников; "
                      f"{plan['samples']} запросов, {groups} групп частот")

    solver = HelmholtzSolver(mesh)
    materials = _materials_per_group(mesh, config, groups)
    labels = open_memmap(files["labels"], (len(queries["k0"]), mesh.ndofs), np.complex128)
    completed = (np.load(files["completed"], allow_pickle=False) if files["completed"].exists()
                 else np.zeros(groups, dtype=bool))
    if completed.shape != (groups,) or completed.dtype != bool:
        raise ValueError("Некорректная битовая карта завершённых групп")
    miss = completed.sum()
    _report(progress, f"Возобновление: {miss}/{groups} групп уже посчитаны")
    directions = int(config.n_directions)
    tick = max(1, groups // 10)
    for group, k in enumerate(queries["frequencies"]):
        rows = slice(group * directions, (group + 1) * directions)
        if completed[group]:
            if not np.all(np.isfinite(labels[rows])):
                raise ValueError(f"В завершённой группе {group} есть нефинитные поля")
            continue
        material = materials[0] if config.medium_mode == "static" else materials[group]
        labels[rows] = solver.solve_directions(material, float(k), queries["theta"][rows])
        if not np.all(np.isfinite(labels[rows])):
            raise FloatingPointError(f"Нефинитное поле МКЭ в группе {group} (k={k:g})")
        labels.flush()
        completed[group] = True
        save_npy(files["completed"], completed)
        if completed.sum() % tick == 0 or completed.all():
            _report(progress, f"МКЭ: {completed.sum()}/{groups} частот, "
                              f"{completed.sum() * directions}/{len(labels)} полей за "
                              f"{perf_counter() - started:.1f} с")
    labels.flush()
    del labels

    info = dict(
        schema_version=1, complete=True,
        medium_mode=config.medium_mode, split_strategy=plan["split_strategy"],
        samples=plan["samples"], nodes=mesh.ndofs, triangles=mesh.ncells,
        groups=groups, directions=directions, media=plan["media"],
        frequencies=[float(value) for value in queries["frequencies"]],
        k_range=[float(config.k_range[0]), float(config.k_range[1])],
        splits=plan["splits"],
        raw_label_bytes=int(plan["samples"] * mesh.ndofs * 16),
        generation_seconds=perf_counter() - started,
        resumed_groups=int(miss),
        solver=dict(factorizations=int(solver.diagnostics["factorizations"]),
                    solves=int(solver.diagnostics["solves"]),
                    max_relative_residual=float(solver.diagnostics["max_residual"])),
        quadrature_order=int(config.quadrature_order),
        # Контрольные суммы по именам файлов: их удобно сверять с каталогом.
        sha256={files[key].name: sha256(files[key]) for key in
                ("mesh", "geometry", "samples", "materials", "labels")},
        generator_sha256=sha256(Path(__file__)),
    )
    write_json(files["info"], info)
    _report(progress, f"Готово: {root} ({info['samples']} полей, "
                      f"{info['generation_seconds']:.1f} с)")
    return load_dataset(root)


# --------------------------------------------------------------------------
# Многомасштабные поля
# --------------------------------------------------------------------------
def multiscale_spec(n_coarse: int, max_modes: int, basis_type: int, modes: int | None = None,
                    basis: str = "spectral") -> str:
    """Имя каталога для набора параметров крупного решателя."""
    if basis not in ("spectral", "p1"):
        raise ValueError("basis должен быть 'spectral' или 'p1'")
    label = "p1" if basis == "p1" else f"t{int(basis_type)}"
    return f"n{int(n_coarse)}_{label}_m{int(max_modes if modes is None else modes)}"


def generate_multiscale_fields(directory: str | Path, *, n_coarse: int = 10,
                               max_modes: int = 16, basis_type: int = 2,
                               modes: int | None = None, basis: str = "spectral",
                               progress: Progress = print) -> Path:
    """Пересчитать запросы датасета крупным решателем (GMsFEM / крупный P1).

    Результат лежит в ``<dataset>/multiscale/<spec>/`` с той же раскладкой
    массивов, что и мелкие поля, и возобновляется по битовой карте групп.
    """
    root = Path(directory).expanduser().resolve()
    dataset = load_dataset(root)
    spec = multiscale_spec(n_coarse, max_modes, basis_type, modes, basis)
    target = root / "multiscale" / spec
    target.mkdir(parents=True, exist_ok=True)
    started = perf_counter()
    from ..fem.model import MaterialField, load_mesh
    from ..gmsfem.multiscale import MultiscaleSolver
    from ..fem.solver import HelmholtzSolver

    mesh = load_mesh(root / "etal.msh", quadrature_order=int(dataset.config.quadrature_order)
                     if dataset.config else 8)
    if dataset.ndofs != mesh.ndofs:
        raise ValueError("Сетка датасета не совпадает с etal.msh")
    fine = HelmholtzSolver(mesh)
    coarse = MultiscaleSolver(fine, n_coarse=n_coarse, max_modes=max_modes,
                              basis_type=basis_type, progress=progress)
    groups = int(np.unique(dataset.frequency_id).max()) + 1
    directions = int(dataset.config.n_directions) if dataset.config else len(dataset) // groups
    labels = open_memmap(target / DEFAULT_LABEL_FILE, (len(dataset), dataset.ndofs), np.complex128)
    bitmap = target / "completed.npy"
    completed = (np.load(bitmap, allow_pickle=False) if bitmap.exists()
                 else np.zeros(groups, dtype=bool))
    if completed.shape != (groups,) or completed.dtype != bool:
        raise ValueError("Некорректная битовая карта крупных групп")
    stack = dict(spec=spec, n_coarse=int(n_coarse), max_modes=int(max_modes),
                 basis_type=int(basis_type), modes=int(max_modes if modes is None else modes),
                 basis=basis, groups=groups, samples=len(dataset), directions=directions,
                 dataset_label_sha256=sha256(root / DEFAULT_LABEL_FILE))
    header = target / "config.json"
    if header.exists() and read_json(header) != stack:
        raise ValueError(f"Каталог {target} содержит другую спецификацию")
    write_json(header, stack)
    for group in range(groups):
        rows = slice(group * directions, (group + 1) * directions)
        if completed[group]:
            continue
        material = MaterialField(np.asarray(dataset.alpha_cells[rows.start]),
                                 np.asarray(dataset.n_cells[rows.start]))
        k = float(dataset.k0[rows.start])
        for index in range(rows.start, rows.stop):
            theta = float(dataset.theta[index])
            solution, _ = coarse.solve(material, k, (np.cos(theta), np.sin(theta)),
                                       modes=modes, basis=basis)
            labels[index] = solution
            if not np.all(np.isfinite(solution)):
                raise FloatingPointError(f"Нефинитное крупное поле в группе {group}")
        labels.flush()
        completed[group] = True
        save_npy(bitmap, completed)
        _report(progress, f"Крупное поле ({spec}): {completed.sum()}/{groups} частот")
    labels.flush()
    del labels
    errors = np.asarray(dataset.relative_l2(np.asarray(dataset.u_scat),
                                            np.load(target / DEFAULT_LABEL_FILE,
                                                    mmap_mode="r", allow_pickle=False)))
    info = dict(stack, complete=True,
                relative_l2_mean=float(np.mean(errors)),
                relative_l2_max=float(np.max(errors)),
                relative_l2_by_split={name: float(np.mean(errors[indices]))
                                      for name, indices in
                                      zip(("train", "validation", "test"), dataset.split_indices())
                                      if len(indices)},
                multiscale_seconds=perf_counter() - started,
                sha256={DEFAULT_LABEL_FILE: sha256(target / DEFAULT_LABEL_FILE)})
    write_json(target / "info.json", info)
    _report(progress, f"Готово: {target} (L2 mean {info['relative_l2_mean']:.4%})")
    return target
