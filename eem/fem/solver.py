"""Солвер МКЭ для задачи рассеяния: мелкая задача, локальные задачи, нормы.

Один ``splu``-фактор соответствует паре ``(материал, k)`` и переиспользуется
для всех направлений падающей волны. Факторы хранятся в LRU-кэше: при
сканировании сотен частот полный кэш не помещается в память.

Локальные (patch/cell) задачи решаются через :func:`solve_dirichlet`; матрицы
локальной области собираются только по её треугольникам, поэтому вырезание
подматрицы из глобальной матрицы не используется.

``MultiscaleSolver`` (см. :mod:`eem.fem.multiscale`) строится поверх
:class:`HelmholtzSolver` и переиспользует его факторы.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy import sparse
from scipy.sparse import linalg as sparse_linalg
from scipy.sparse.linalg import splu

from .model import (FineMatrices, FineMesh, FineScaleProblem, MaterialField,
                    assemble_elements, assemble_matrices, build_problem,
                    load_mesh, mass_matrix)

__all__ = [
    "HelmholtzSolver", "LocalMatrices", "local_matrices", "solve_dirichlet",
    "relative_l2", "residual_norm", "open_mesh",
]


def open_mesh(mesh_path: str | Path, **kwargs) -> FineMesh:
    """Короткая обёртка над :func:`eem.fem.model.load_mesh`."""
    return load_mesh(mesh_path, **kwargs)


@dataclass
class LocalMatrices:
    """Матрицы локальной области (patch или крупной ячейки) на её DOF."""

    dofs: np.ndarray
    boundary: np.ndarray
    K: sparse.csr_matrix
    Mn: sparse.csr_matrix
    Salpha: sparse.csr_matrix

    def operator(self, k: float, basis_type: int = 2) -> sparse.csr_matrix:
        """``K`` для Type 1 (гармонические продолжения) или ``K-k²M_n`` для Type 2."""
        if basis_type == 1:
            return self.K
        if basis_type == 2:
            return (self.K - k * k * self.Mn).tocsr()
        raise ValueError("basis_type должен быть 1 или 2")


def local_matrices(mesh: FineMesh, material: MaterialField, cells: np.ndarray) -> LocalMatrices:
    """Собрать матрицы только по выбранным треугольникам.

    Граница локальной области определяется кратностью рёбер: ребро, попавшее
    ровно в один локальный треугольник, является границей области.
    """
    cells = np.asarray(cells, dtype=np.int64).ravel()
    if not len(cells):
        raise ValueError("Пустая локальная область")
    if cells.min() < 0 or cells.max() >= mesh.ncells:
        raise ValueError("Номера треугольников вне сетки")
    global_triangles = mesh.triangles[cells]
    dofs = np.unique(global_triangles)
    triangles = np.searchsorted(dofs, global_triangles)
    edges = np.sort(np.concatenate((triangles[:, [0, 1]], triangles[:, [1, 2]],
                                    triangles[:, [2, 0]])), axis=1)
    unique_edges, counts = np.unique(edges, axis=0, return_counts=True)
    if np.any(counts > 2):
        raise ValueError("Немногообразная локальная сетка")
    boundary = np.unique(unique_edges[counts == 1])
    geometry = mesh.geometry
    size = len(dofs)
    return LocalMatrices(
        dofs, boundary,
        assemble_elements(triangles, material.alpha_cells[cells, None, None] * geometry.element_K0[cells], size),
        assemble_elements(triangles, material.n_cells[cells, None, None] * geometry.element_M0[cells], size),
        assemble_elements(triangles, material.alpha_cells[cells, None, None] * geometry.element_M0[cells], size),
    )


def solve_dirichlet(matrix: sparse.spmatrix, boundary: np.ndarray,
                    values: np.ndarray) -> tuple[np.ndarray, float]:
    """Решить локальную задачу с заданными значениями на ``boundary``.

    Одна LU-факторизация внутреннего блока используется для всех правых частей:
    ``values`` имеет форму ``(len(boundary), n_rhs)``. Возвращает решение и
    относительный backward error.
    """
    boundary = np.asarray(boundary, dtype=int).ravel()
    values = np.asarray(values)
    if values.ndim == 1:
        values = values[:, None]
    if len(boundary) != values.shape[0]:
        raise ValueError("Несогласованные Dirichlet DOF и values")
    matrix = matrix.tocsr()
    interior = np.setdiff1d(np.arange(matrix.shape[0]), boundary, assume_unique=True)
    result = np.zeros((matrix.shape[0], values.shape[1]),
                      dtype=np.result_type(matrix.dtype, values.dtype))
    result[boundary] = values
    if not len(interior):
        return result, 0.0
    Aii = matrix[interior][:, interior].tocsc()
    rhs = -(matrix[interior][:, boundary] @ values)
    try:
        factor = splu(Aii)
        result[interior] = factor.solve(np.asarray(rhs, order="F"))
    except RuntimeError as exc:  # pragma: no cover - зависит от геометрии
        raise RuntimeError("Локальная задача вырождена (возможен локальный резонанс)") from exc
    residual = Aii @ result[interior] - rhs
    scale = (sparse_linalg.norm(Aii) * np.linalg.norm(result[interior]) + np.linalg.norm(rhs))
    defect = float(np.linalg.norm(residual) / max(scale, 1e-300))
    if not np.all(np.isfinite(result)) or defect > 1e-9:
        raise RuntimeError(f"Некорректное локальное решение: backward error={defect:.3e}")
    return result, defect


def relative_l2(mass: sparse.spmatrix, true: np.ndarray, pred: np.ndarray) -> np.ndarray:
    """Согласованная комплексная P1 L2-ошибка; форма входов — (..., ndofs)."""
    true, pred = np.broadcast_arrays(np.asarray(true), np.asarray(pred))
    shape = true.shape[:-1]
    reference = true.reshape(-1, true.shape[-1])
    approximation = pred.reshape(-1, pred.shape[-1])

    def norm2(values):
        return np.maximum(np.real(np.sum(values.conj() * (mass @ values.T).T, axis=1)), 0.0)

    numerator = np.empty(len(reference))
    denominator = np.empty(len(reference))
    for start in range(0, len(reference), 256):
        block = slice(start, start + 256)
        numerator[block] = norm2(approximation[block] - reference[block])
        denominator[block] = norm2(reference[block])
    result = np.sqrt(np.divide(numerator, denominator,
                               out=np.full_like(numerator, np.inf), where=denominator > 0))
    return np.where((denominator == 0) & (numerator == 0), 0.0, result).reshape(shape)


def residual_norm(operator: sparse.spmatrix, rhs: np.ndarray, solution: np.ndarray) -> float:
    """Относительная невязка ``‖Ax-b‖/‖b‖`` (``0`` при нулевой правой части)."""
    scale = np.linalg.norm(rhs)
    residual = np.linalg.norm(operator @ np.asarray(solution).ravel() - rhs)
    return float(residual if scale == 0 else residual / scale)


class HelmholtzSolver:
    """Прямой решатель мелкомасштабной задачи на фиксированной сетке.

    * матрицы ``K``, ``M_n``, ``M_0``, ``S_alpha``, ``B`` собираются один раз
      на материал и кэшируются;
    * LU-фактор кэшируется по ``(материал, k)`` в ограниченном LRU-кэше;
    * все решения проверяются по невязке; молчаливое «успешное» решение с
      большой невязкой невозможно.
    """

    def __init__(self, mesh: FineMesh, *, max_factors: int = 2,
                 residual_tolerance: float = 1e-8, verify_assembly: bool = False):
        if max_factors < 1:
            raise ValueError("max_factors должен быть положительным")
        self.mesh = mesh
        self.max_factors = int(max_factors)
        self.residual_tolerance = float(residual_tolerance)
        self.verify_assembly = bool(verify_assembly)
        self._mass_matrix: sparse.csr_matrix | None = None
        self._boundary_mass: sparse.csr_matrix | None = None
        self._matrices: OrderedDict[tuple, FineMatrices] = OrderedDict()
        self._factors: OrderedDict[tuple, object] = OrderedDict()
        self.diagnostics: dict[str, float | int] = {"problems": 0, "solves": 0,
                                                    "factorizations": 0, "max_residual": 0.0}

    # -- конструкторы ------------------------------------------------------
    @classmethod
    def from_mesh_file(cls, mesh_path: str | Path, **kwargs) -> "HelmholtzSolver":
        mesh_kwargs = {key: kwargs.pop(key) for key in ("quadrature_order",)
                       if key in kwargs}
        return cls(load_mesh(mesh_path, **mesh_kwargs), **kwargs)

    # -- свойства ----------------------------------------------------------
    @property
    def coordinates(self) -> np.ndarray:
        return self.mesh.coordinates

    @property
    def ndofs(self) -> int:
        return self.mesh.ndofs

    @property
    def mass(self) -> sparse.csr_matrix:
        """Согласованная P1-матрица масс всей области."""
        if self._mass_matrix is None:
            self._mass_matrix = mass_matrix(self.mesh.coordinates, self.mesh.triangles)
        return self._mass_matrix

    def nodal_alpha(self, material: MaterialField) -> np.ndarray:
        return material.alpha_nodes(self.mesh)

    def nodal_n(self, material: MaterialField) -> np.ndarray:
        return material.n_nodes(self.mesh)

    def incident(self, k: float, direction=(1.0, 0.0)) -> np.ndarray:
        from .model import incident_field
        return incident_field(self.mesh.coordinates, k, direction)

    # -- матрицы и факторы -------------------------------------------------
    def matrices(self, material: MaterialField) -> FineMatrices:
        """Матрицы материала (кэш по таблицам коэффициентов)."""
        key = material.key
        cached = self._matrices.get(key)
        if cached is not None:
            self._matrices.move_to_end(key)
            return cached
        if self._boundary_mass is None:
            self._boundary_mass = self.mesh.boundary_mass_matrix()
        matrices = assemble_matrices(self.mesh, material, boundary_mass=self._boundary_mass)
        if self.verify_assembly:
            from .model import verify_against_dolfinx
            verify_against_dolfinx(self.mesh, material, matrices)
        self._matrices[key] = matrices
        while len(self._matrices) > max(2, self.max_factors):
            self._matrices.popitem(last=False)
        return matrices

    def problem(self, material: MaterialField, k: float,
                direction=(1.0, 0.0), *, verify: bool = False) -> FineScaleProblem:
        """Собрать задачу (матрицы переиспользуются, правая часть новая)."""
        problem = build_problem(self.mesh, material, k, direction,
                                matrices=self.matrices(material), verify=verify)
        self.diagnostics["problems"] = int(self.diagnostics["problems"]) + 1
        return problem

    def _factor(self, material: MaterialField, k: float):
        key = (material.key, float(k))
        cached = self._factors.get(key)
        if cached is not None:
            self._factors.move_to_end(key)
            return cached
        operator = self.matrices(material).operator(k).tocsc()
        try:
            factor = splu(operator)
        except RuntimeError as exc:  # pragma: no cover - зависит от геометрии
            raise RuntimeError(f"Факторизация при k={k:g} не удалась: возможен резонанс") from exc
        self._factors[key] = factor
        self.diagnostics["factorizations"] = int(self.diagnostics["factorizations"]) + 1
        while len(self._factors) > self.max_factors:
            self._factors.popitem(last=False)
        return factor

    # -- решения -----------------------------------------------------------
    def solve(self, material: MaterialField, k: float, direction=(1.0, 0.0)) -> np.ndarray:
        """Рассеянное поле ``u_s`` для одной пары ``(k, d)``."""
        from .model import contrast_rhs
        started = perf_counter()
        rhs = contrast_rhs(self.mesh, material, k, direction)
        factor = self._factor(material, k)
        solution = np.asarray(factor.solve(rhs)).ravel()
        defect = residual_norm(self.matrices(material).operator(k), rhs, solution)
        if not np.all(np.isfinite(solution)) or defect > self.residual_tolerance:
            raise RuntimeError(f"МКЭ не сошёлся: relative residual={defect:.3e}, k={k:g}")
        self.diagnostics["solves"] = int(self.diagnostics["solves"]) + 1
        self.diagnostics["max_residual"] = max(float(self.diagnostics["max_residual"]), defect)
        self.diagnostics["last_solve_seconds"] = perf_counter() - started
        return solution

    def solve_directions(self, material: MaterialField, k: float,
                         thetas: np.ndarray) -> np.ndarray:
        """Поля для набора направлений при одной факторизации: форма ``(len(thetas), ndofs)``."""
        thetas = np.atleast_1d(np.asarray(thetas, dtype=float))
        factor = self._factor(material, k)
        operator = self.matrices(material).operator(k)
        result = np.empty((len(thetas), self.mesh.ndofs), dtype=np.complex128)
        from .model import contrast_rhs, _check_wavenumber
        k = _check_wavenumber(k)
        for index, theta in enumerate(thetas):
            rhs = contrast_rhs(self.mesh, material, k, (np.cos(theta), np.sin(theta)))
            solution = np.asarray(factor.solve(rhs)).ravel()
            defect = residual_norm(operator, rhs, solution)
            if not np.all(np.isfinite(solution)) or defect > self.residual_tolerance:
                raise RuntimeError(f"МКЭ не сошёлся: relative residual={defect:.3e}, "
                                   f"k={k:g}, theta={theta:g}")
            result[index] = solution
            self.diagnostics["solves"] = int(self.diagnostics["solves"]) + 1
            self.diagnostics["max_residual"] = max(float(self.diagnostics["max_residual"]), defect)
        return result

    # -- сравнение ---------------------------------------------------------
    def relative_l2(self, true: np.ndarray, pred: np.ndarray) -> np.ndarray:
        """Согласованная L2-ошибка относительно ``true`` (полное поле или u_s)."""
        return relative_l2(self.mass, true, pred)

    def total_field(self, scattered: np.ndarray, k: float,
                    direction=(1.0, 0.0)) -> np.ndarray:
        """Полное поле ``u_tot = u_s + u_i``."""
        return np.asarray(scattered) + self.incident(k, direction)

    def clear_cache(self) -> None:
        self._factors.clear()
