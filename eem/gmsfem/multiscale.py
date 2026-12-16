"""Многомасштабная редукция: функции разбиения, спектральный базис, Галёркин.

Схема (GMsFEM, см. ``gmsfem/docs/method.md``):

1. Крупная сетка ``n_coarse × n_coarse`` квадратов на ``Ω = [-2,2]²``
   согласована с мелкой сеткой (рёбра крупных ячеек являются рёбрами мелких).
2. На каждой крупной ячейке строятся функции разбиения единицы ``χ_j`` —
   решения локальной задачи Дирихле с билинейными следами.
3. Для каждой окрестности (крупной вершины) строится локальный спектральный
   базис: снимки — все дельта-следы на границе окрестности, затем задача
   ``(Ψᵀ K Ψ, Ψᵀ S_α Ψ)``. Type 1 использует ``K``, Type 2 — ``K - k² M_n``.
4. Базисные функции ``χ_j · Ψ`` нормируются в ``M_0`` и складываются в
   пролонгацию ``P`` (столбцы — функции, ``u_ms = P U_H``); крупная система
   решается методом Галёркина на том же операторе, что и мелкая.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from time import perf_counter
from typing import Callable

import numpy as np
from scipy import linalg, sparse
from scipy.sparse.linalg import splu

from ..fem.model import FineMesh, FineScaleProblem, MaterialField, mass_matrix
from ..utils.metrics import relative_l2
from ..fem.solver import HelmholtzSolver, local_matrices, residual_norm, solve_dirichlet

__all__ = [
    "CoarseSpace", "MultiscaleSolver", "build_coarse_space", "coarse_p1_prolongation",
    "partition_of_unity", "solve_reduced",
]


def _square_cells(mesh: FineMesh, n_coarse: int) -> np.ndarray:
    return mesh.coarse_of_cell(n_coarse)


def coarse_p1_prolongation(mesh: FineMesh, n_coarse: int) -> sparse.csc_matrix:
    """Билинейная интерполяция с крупной вершины на мелкие DOF.

    Пространство ``P1`` на крупной сетке: базисная функция вершины ``(ix, iy)``
    равна произведению одномерных hat-функций в нормированных координатах
    крупной ячейки. Такая пролонгация не содержит мелкомасштабной информации и
    служит нижней границей качества (baseline).
    """
    _square_cells(mesh, n_coarse)
    height = 4.0 / n_coarse
    scaled = (mesh.coordinates + 2) / height
    ix = np.clip(np.floor(scaled[:, 0]).astype(int), 0, n_coarse - 1)
    iy = np.clip(np.floor(scaled[:, 1]).astype(int), 0, n_coarse - 1)
    xi = scaled[:, 0] - ix
    eta = scaled[:, 1] - iy
    weights = np.column_stack(((1 - xi) * (1 - eta), xi * (1 - eta), (1 - xi) * eta, xi * eta))
    stride = n_coarse + 1
    vertices = np.column_stack((iy * stride + ix, iy * stride + ix + 1,
                               (iy + 1) * stride + ix, (iy + 1) * stride + ix + 1))
    rows = np.repeat(np.arange(mesh.ndofs), 4)
    return sparse.coo_matrix((weights.ravel(), (rows, vertices.ravel())),
                             shape=(mesh.ndofs, stride * stride)).tocsc()


def partition_of_unity(mesh: FineMesh, material: MaterialField, k: float, *,
                       n_coarse: int, basis_type: int = 2,
                       progress: Callable[[str], None] | None = None
                       ) -> tuple[sparse.csc_matrix, dict]:
    """Функции разбиения ``χ_j`` на крупных ячейках (одна факторизация на ячейку).

    ``χ`` имеет размер ``(ndofs, (n_coarse+1)²)``; для Type 1 сумма по вершинам
    равна 1 (проверяется), для Type 2 это не требуется уравнением метода.
    """
    if basis_type not in (1, 2):
        raise ValueError("basis_type должен быть 1 или 2")
    membership = _square_cells(mesh, n_coarse)
    height = 4.0 / n_coarse
    rows, columns, entries = [], [], []
    residuals = []
    tick = max(1, n_coarse * n_coarse // 5)
    for square in range(n_coarse * n_coarse):
        iy, ix = divmod(square, n_coarse)
        local = local_matrices(mesh, material, np.flatnonzero(membership == square))
        xy = (mesh.coordinates[local.dofs] - (-2 + height * np.array([ix, iy]))) / height
        xi, eta = xy[:, 0], xy[:, 1]
        traces = np.column_stack(((1 - xi) * (1 - eta), xi * (1 - eta), (1 - xi) * eta, xi * eta))
        values, residual = solve_dirichlet(local.operator(k, basis_type), local.boundary,
                                           traces[local.boundary])
        residuals.append(residual)
        vertices = np.array([iy * (n_coarse + 1) + ix, iy * (n_coarse + 1) + ix + 1,
                             (iy + 1) * (n_coarse + 1) + ix, (iy + 1) * (n_coarse + 1) + ix + 1])
        rows.append(np.repeat(local.dofs, 4))
        columns.append(np.tile(vertices, len(local.dofs)))
        entries.append(values.ravel())
        if progress and ((square + 1) % tick == 0 or square + 1 == n_coarse * n_coarse):
            progress(f"  χ: {square + 1}/{n_coarse * n_coarse} крупных ячеек")
    rows = np.concatenate(rows)
    columns = np.concatenate(columns)
    entries = np.concatenate(entries)
    shape = (mesh.ndofs, (n_coarse + 1) ** 2)
    total = sparse.coo_matrix((entries, (rows, columns)), shape=shape).tocsc()
    count = sparse.coo_matrix((np.ones_like(entries), (rows, columns)), shape=shape).tocsc()
    count.data = 1.0 / count.data
    chi = total.multiply(count).tocsc()
    chi.eliminate_zeros()
    evaluated = np.asarray(chi.tocsr()[rows, columns]).ravel()
    interface_defect = float(np.max(np.abs(evaluated - entries)))
    if interface_defect > 1e-8:
        raise RuntimeError(f"χ разрывны на крупном ребре: {interface_defect:.3e}")
    partition_defect = float(np.max(np.abs(np.asarray(chi.sum(axis=1)).ravel() - 1)))
    if basis_type == 1 and partition_defect > 1e-8:
        raise RuntimeError(f"Type 1 не образует разбиение единицы: {partition_defect:.3e}")
    diagnostics = {"chi_dirichlet_residual": float(max(residuals)),
                   "chi_interface_defect": interface_defect,
                   "partition_sum_defect": partition_defect}
    return chi, diagnostics


@dataclass
class CoarseSpace:
    """Offline-пространство: пролонгация ``P`` и локальные собственные значения."""

    P: sparse.csc_matrix
    chi: sparse.csc_matrix
    eigenvalues: np.ndarray
    n_coarse: int
    max_modes: int
    basis_type: int
    build_seconds: float
    diagnostics: dict = field(default_factory=dict)

    def prolongation(self, modes: int) -> sparse.csc_matrix:
        """Первые ``modes`` мод каждой окрестности (пространства вложены по числу мод)."""
        if isinstance(modes, bool) or int(modes) != modes or not 1 <= int(modes) <= self.max_modes:
            raise ValueError(f"modes должен быть целым от 1 до {self.max_modes}")
        vertices = (self.n_coarse + 1) ** 2
        columns = (np.arange(vertices)[:, None] * self.max_modes
                   + np.arange(int(modes))).ravel()
        return self.P[:, columns]


def build_coarse_space(mesh: FineMesh, material: MaterialField, k: float, *,
                       n_coarse: int = 10, max_modes: int = 16, basis_type: int = 2,
                       mass: sparse.csr_matrix | None = None,
                       progress: Callable[[str], None] | None = print) -> CoarseSpace:
    """Построить полный offline-базис; решение мелкой задачи не используется."""
    if basis_type not in (1, 2):
        raise ValueError("basis_type должен быть 1 или 2")
    if isinstance(max_modes, bool) or int(max_modes) != max_modes or max_modes < 1:
        raise ValueError("max_modes должен быть положительным целым")
    started = perf_counter()
    membership = _square_cells(mesh, n_coarse)
    vertices = (n_coarse + 1) ** 2
    if vertices * max_modes >= mesh.ndofs:
        raise ValueError("Крупное пространство не меньше мелкого: уменьшите M или n_coarse "
                         "либо измельчите сетку")
    mass = mass_matrix(mesh.coordinates, mesh.triangles) if mass is None else mass
    if progress:
        progress(f"Многомасштабный базис: Type {basis_type}, {n_coarse}×{n_coarse}, "
                 f"M={max_modes}, k={k:g}")
    chi, diagnostics = partition_of_unity(mesh, material, k, n_coarse=n_coarse,
                                          basis_type=basis_type, progress=progress)
    rows, columns, entries, eigenvalues = [], [], [], []
    snapshot_residuals, eigen_residuals, snapshot_counts = [], [], []
    tick = max(1, vertices // 5)
    for iy in range(n_coarse + 1):
        for ix in range(n_coarse + 1):
            vertex = iy * (n_coarse + 1) + ix
            squares = [j * n_coarse + i for j in (iy - 1, iy) for i in (ix - 1, ix)
                       if 0 <= i < n_coarse and 0 <= j < n_coarse]
            local = local_matrices(mesh, material, np.flatnonzero(np.isin(membership, squares)))
            size = len(local.boundary)
            if size < max_modes:
                raise ValueError(f"Окрестность {vertex}: {size} снимков < M={max_modes}. "
                                 "Уменьшите M или измельчите сетку")
            snapshots, residual = solve_dirichlet(local.operator(k, basis_type),
                                                  local.boundary, np.eye(size))
            A = snapshots.conj().T @ (local.K @ snapshots)
            S = snapshots.conj().T @ (local.Salpha @ snapshots)
            A, S = (A + A.conj().T) / 2, (S + S.conj().T) / 2
            try:
                values, vectors = linalg.eigh(A, S, subset_by_index=(0, max_modes - 1),
                                              driver="gvx")
            except linalg.LinAlgError as exc:
                raise RuntimeError(f"Спектральная задача окрестности {vertex} вырождена") from exc
            defect = A @ vectors - (S @ vectors) * values
            scale = (np.linalg.norm(A) * np.linalg.norm(vectors)
                     + np.linalg.norm((S @ vectors) * values))
            eigen_residuals.append(float(np.linalg.norm(defect) / max(scale, 1e-300)))
            modes = snapshots @ vectors
            for column in range(max_modes):
                if modes[np.argmax(np.abs(modes[:, column])), column] < 0:
                    modes[:, column] *= -1
            chi_values = chi[local.dofs, vertex].toarray().ravel()
            basis = chi_values[:, None] * modes
            local_mass = mass[local.dofs][:, local.dofs]
            norms = np.sqrt(np.real(np.sum(basis.conj() * (local_mass @ basis), axis=0)))
            if np.any(norms < 1e-12) or not np.all(np.isfinite(norms)):
                raise RuntimeError(f"Окрестность {vertex}: нулевой столбец базиса")
            basis = basis / norms
            rows.append(np.repeat(local.dofs, max_modes))
            columns.append(vertex * max_modes + np.tile(np.arange(max_modes), len(local.dofs)))
            entries.append(basis.ravel())
            eigenvalues.append(values)
            snapshot_residuals.append(residual)
            snapshot_counts.append(size)
            if progress and ((vertex + 1) % tick == 0 or vertex + 1 == vertices):
                progress(f"  снимки и спектры: {vertex + 1}/{vertices} окрестностей")
    P = sparse.coo_matrix((np.concatenate(entries), (np.concatenate(rows), np.concatenate(columns))),
                          shape=(mesh.ndofs, vertices * max_modes)).tocsc()
    P.eliminate_zeros()
    diagnostics.update({"max_snapshot_residual": float(max(snapshot_residuals)),
                        "max_eigen_residual": float(max(eigen_residuals)),
                        "min_snapshots": int(min(snapshot_counts)),
                        "max_snapshots": int(max(snapshot_counts)),
                        "P_nnz": int(P.nnz)})
    if diagnostics["max_eigen_residual"] > 1e-8:
        raise RuntimeError(f"Некорректная спектральная редукция: {diagnostics}")
    return CoarseSpace(P, chi, np.array(eigenvalues), int(n_coarse), int(max_modes),
                       int(basis_type), perf_counter() - started, diagnostics)


def solve_reduced(problem: FineScaleProblem, P: sparse.spmatrix) -> tuple[np.ndarray, dict]:
    """Галёркинская проекция на ``span(P)`` и реконструкция мелкого поля."""
    if float(problem.k) == 0.0:  # k=0: рассеянное поле тождественно нулевое
        return np.zeros(problem.ndofs, dtype=np.complex128), {
            "dofs_coarse": int(P.shape[1]), "dofs_fine": int(P.shape[0]),
            "compression": float(P.shape[0] / P.shape[1]),
            "projection_seconds": 0.0, "galerkin_residual": 0.0,
        }
    started = perf_counter()
    PH = P.conj().T
    reduced_matrix = (PH @ (problem.operator @ P)).tocsc()
    reduced_rhs = np.asarray(PH @ problem.rhs).ravel()
    projection_seconds = perf_counter() - started
    try:
        coefficients = splu(reduced_matrix).solve(reduced_rhs)
    except RuntimeError as exc:
        raise RuntimeError("Крупная система вырождена: проверьте число мод и локальные резонансы") from exc
    solution = np.asarray(P @ coefficients).ravel()
    galerkin_residual = residual_norm(reduced_matrix, reduced_rhs, coefficients)
    if not np.all(np.isfinite(solution)) or galerkin_residual > 1e-7:
        raise RuntimeError(f"Крупная система не решена: residual={galerkin_residual:.3e}")
    info = {"dofs_coarse": int(P.shape[1]), "dofs_fine": int(P.shape[0]),
            "compression": float(P.shape[0] / P.shape[1]),
            "projection_seconds": projection_seconds,
            "galerkin_residual": float(galerkin_residual)}
    return solution, info


class MultiscaleSolver:
    """Многомасштабный решатель поверх :class:`~eem.fem.solver.HelmholtzSolver`.

    Крупные пространства кэшируются по ``(материал, k, n_coarse, max_modes, type)``:
    построение базиса — самая дорогая часть offline-этапа и не зависит от
    направления падающей волны.
    """

    def __init__(self, fine: HelmholtzSolver, *, n_coarse: int = 10,
                 max_modes: int = 16, basis_type: int = 2,
                 progress: Callable[[str], None] | None = None):
        if basis_type not in (1, 2):
            raise ValueError("basis_type должен быть 1 или 2")
        self.fine = fine
        self.mesh: FineMesh = fine.mesh
        self.n_coarse = int(n_coarse)
        self.max_modes = int(max_modes)
        self.basis_type = int(basis_type)
        self.progress = progress
        self._spaces: dict[tuple, CoarseSpace] = {}
        self._p1: sparse.csc_matrix | None = None

    # -- пространства ------------------------------------------------------
    @property
    def p1_prolongation(self) -> sparse.csc_matrix:
        """Крупная P1-интерполяция (baseline без мелкомасштабного базиса)."""
        if self._p1 is None:
            self._p1 = coarse_p1_prolongation(self.mesh, self.n_coarse)
        return self._p1

    def space(self, material: MaterialField, k: float) -> CoarseSpace:
        key = (material.key, float(k), self.n_coarse, self.max_modes, self.basis_type)
        space = self._spaces.get(key)
        if space is None:
            space = build_coarse_space(self.mesh, material, k, n_coarse=self.n_coarse,
                                       max_modes=self.max_modes, basis_type=self.basis_type,
                                       mass=self.fine.mass, progress=self.progress)
            self._spaces[key] = space
        return space

    # -- решение -----------------------------------------------------------
    def solve(self, material: MaterialField, k: float, direction=(1.0, 0.0), *,
              modes: int | None = None, basis: str = "spectral"
              ) -> tuple[np.ndarray, dict]:
        """Крупное решение для ``(k, d)``; возвращает поле и диагностику."""
        if float(k) == 0.0:  # k=0: рассеянное поле тождественно нулевое, solve обходится
            solution = np.zeros(self.mesh.ndofs, dtype=np.complex128)
            P = self.p1_prolongation if basis == "p1" else None
            info = {"dofs_coarse": int(P.shape[1]) if P is not None else 0,
                    "dofs_fine": int(self.mesh.ndofs),
                    "compression": float(self.mesh.ndofs / P.shape[1]) if P is not None else 0.0,
                    "projection_seconds": 0.0, "galerkin_residual": 0.0,
                    "basis": basis,
                    "modes": None if basis == "p1" else int(modes or self.max_modes),
                    "n_coarse": self.n_coarse}
            return solution, info
        problem = self.fine.problem(material, k, direction)
        if basis == "p1":
            P = self.p1_prolongation
        elif basis == "spectral":
            space = self.space(material, k)
            P = space.prolongation(self.max_modes if modes is None else modes)
        else:
            raise ValueError("basis должен быть 'spectral' или 'p1'")
        solution, info = solve_reduced(problem, P)
        info.update(basis=basis, modes=None if basis == "p1" else int(modes or self.max_modes),
                    n_coarse=self.n_coarse)
        return solution, info

    def error(self, reference: np.ndarray, approximation: np.ndarray) -> float:
        """Относительная согласованная L2-ошибка к мелкому решению."""
        return float(relative_l2(self.fine.mass, reference, approximation))
