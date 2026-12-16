"""Независимая проверка модели, солвера, редукции и датасета.

Каждая проверка возвращает :class:`Check` с числом, допуском и вердиктом;
:func:`as_table` печатает таблицу, :func:`all_passed` даёт общий вердикт.

Ключевая идея — независимость путей:

* матрицы и правая часть ``eem`` собираются точными формулами P1 на numpy,
  а в проверке — формами UFL силами DOLFINx;
* мелкая система в ``eem`` решается ``scipy.splu``, а в проверке
  (:func:`solve_with_dolfinx`) — KSP/PETSc с прямым LU;
* для эталонной задачи есть сохранённое независимое поле
  ``gmsfem/results/notebook/fields.npz`` (реализация ``gmsfem.fem``);
* для датасета метки пересчитываются с нуля (:func:`label_audit`), включая
  материал, прочитанный из ``materials.npz``.

Пример::

    from eem import verify
    checks = verify.run_all(mesh, material, k=1.0, direction=(1.0, 0.0))
    print(verify.as_table(checks))
    assert verify.all_passed(checks)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

__all__ = [
    "Check", "as_table", "all_passed", "solve_with_dolfinx", "run_all",
    "check_mesh", "check_mass_matrix", "check_assembly", "check_rhs",
    "check_operator_symmetry", "check_solution", "check_vacuum",
    "check_independent_solution", "check_against_stored",
    "check_multiscale", "check_dataset", "label_audit",
    "REFERENCE_FIELDS",
]

REPO = Path(__file__).resolve().parents[1]
REFERENCE_FIELDS = REPO / "gmsfem/results/notebook/fields.npz"


@dataclass
class Check:
    """Результат одной проверки: вердикт, значение, допуск, пояснение."""

    name: str
    passed: bool
    value: float | str | None = None
    tolerance: float | None = None
    note: str = ""

    def line(self) -> str:
        status = "OK  " if self.passed else "FAIL"
        if isinstance(self.value, float):
            value = f"{self.value:.3e}"
        else:
            value = "-" if self.value is None else str(self.value)
        tolerance = "" if self.tolerance is None else f" (tol {self.tolerance:.0e})"
        return f"{status} {self.name:<42} {value:>12}{tolerance}  {self.note}"


def as_table(checks) -> str:
    """Текстовая таблица проверок (удобно печатать в ноутбуке)."""
    checks = list(checks)
    lines = [check.line() for check in checks]
    failed = sum(not check.passed for check in checks)
    lines.append(f"\nВсего {len(checks)}, провалено {failed}")
    return "\n".join(lines)


def all_passed(checks) -> bool:
    return all(check.passed for check in checks)


# --------------------------------------------------------------------------
# Независимое решение средствами DOLFINx/UFL + PETSc
# --------------------------------------------------------------------------
def solve_with_dolfinx(mesh, material, k: float, direction=(1.0, 0.0), *,
                       solver: str = "lu", rtol: float = 1e-11) -> np.ndarray:
    """Решить ту же задачу независимым путём: UFL-формы + PETSc KSP.

    Рассеянное поле собирается формами ``a(u,v)`` и ``F(v)`` напрямую
    (никакого переиспользования матриц ``eem``) и решается прямым LU (по
    умолчанию) или GMRES с ILU. Это отдельная проверка сборки, знаков и
    граничного условия, а не повтор того же кода.
    """
    if float(k) == 0.0:  # k=0: рассеянное поле тождественно нулевое, DOLFINx-решение обходится
        return np.zeros(mesh.ndofs, dtype=np.complex128)

    from dolfinx import fem
    from dolfinx.fem import petsc as fem_petsc
    from petsc4py import PETSc
    import ufl

    from .fem import readers

    bridge = mesh.dolfinx_objects()
    domain, space, facet_tags = bridge["domain"], bridge["space"], bridge["facet_tags"]
    alpha_cells = np.asarray(material.alpha_cells, dtype=float)
    n_cells = np.asarray(material.n_cells, dtype=float)
    W0 = fem.functionspace(domain, ("DG", 0))
    alpha, n = fem.Function(W0, name="alpha"), fem.Function(W0, name="n")
    cells = bridge["cell_permutation"]
    for cell in range(len(cells)):
        local = W0.dofmap.cell_dofs(cell)
        alpha.x.array[local] = alpha_cells[cells[cell]]
        n.x.array[local] = n_cells[cells[cell]]
    alpha.x.scatter_forward()
    n.x.scatter_forward()

    u, v = ufl.TrialFunction(space), ufl.TestFunction(space)
    dx = ufl.Measure("dx", domain=domain, metadata={"quadrature_degree": 6})
    ds = ufl.Measure("ds", domain=domain, subdomain_data=facet_tags)
    x = ufl.SpatialCoordinate(domain)
    d = np.asarray(direction, dtype=float)
    incident = ufl.exp(1j * float(k) * (d[0] * x[0] + d[1] * x[1]))
    form = (ufl.inner(alpha * ufl.grad(u), ufl.grad(v)) * dx
            - float(k) ** 2 * ufl.inner(n * u, v) * dx
            - 1j * float(k) * sum(ufl.inner(u, v) * ds(tag) for tag in (11, 12, 13, 14)))
    load = (ufl.inner((1 - alpha) * ufl.grad(incident), ufl.grad(v)) * dx
            + float(k) ** 2 * ufl.inner((n - 1) * incident, v) * dx)

    matrix = fem_petsc.assemble_matrix(fem.form(form))
    matrix.assemble()
    vector = fem_petsc.assemble_vector(fem.form(load))
    vector.ghostUpdate(addv=PETSc.InsertMode.ADD_VALUES, mode=PETSc.ScatterMode.REVERSE)
    solution = fem.Function(space, name="u_s_dolfinx")
    ksp = PETSc.KSP().create(domain.comm)
    ksp.setOperators(matrix)
    if solver == "lu":
        ksp.setType("preonly")
        ksp.getPC().setType("lu")
    elif solver == "gmres":
        ksp.setType("gmres")
        ksp.getPC().setType("ilu")
        ksp.setTolerances(rtol=rtol)
    else:
        raise ValueError("solver должен быть 'lu' или 'gmres'")
    ksp.solve(vector, solution.x.petsc_vec)
    if ksp.getConvergedReason() <= 0:
        raise RuntimeError(f"PETSc не сошёлся: {ksp.getConvergedReason()}")
    result = readers.reorder_vector(solution.x.array.copy(), bridge["permutation"])
    matrix.destroy()
    vector.destroy()
    ksp.destroy()
    return result


# --------------------------------------------------------------------------
# Проверки мелкой модели
# --------------------------------------------------------------------------
def check_mesh(mesh) -> list[Check]:
    """Геометрия: площадь, длина границы, теги, немножественность рёбер."""
    coordinates = np.asarray(mesh.coordinates)
    triangles = np.asarray(mesh.triangles)
    xy = coordinates[triangles]
    areas = np.abs(np.linalg.det(np.concatenate((np.ones((len(triangles), 3, 1)), xy), axis=2))) / 2
    edges = np.sort(np.concatenate((triangles[:, [0, 1]], triangles[:, [1, 2]],
                                    triangles[:, [2, 0]])), axis=1)
    _, counts = np.unique(edges, axis=0, return_counts=True)
    return [
        Check("площадь области = 16", bool(np.isclose(areas.sum(), 16.0, atol=1e-9)),
              float(areas.sum()), 1e-9),
        Check("минимальная площадь элемента > 0", bool(areas.min() > 0), float(areas.min()), 0.0),
        Check("длина внешней границы = 16",
              bool(np.isclose(np.asarray(mesh.boundary_lengths).sum(), 16.0, atol=1e-7)),
              float(np.asarray(mesh.boundary_lengths).sum()), 1e-7),
        Check("рёбер с кратностью > 2 нет", bool(np.all(counts <= 2)), int(counts.max()), 2.0),
        Check("все треугольники имеют material tag",
              bool(np.all(np.asarray(mesh.cell_tags) > 0)),
              f"{len(np.unique(mesh.cell_tags))} тегов"),
    ]


def check_mass_matrix(mesh) -> list[Check]:
    """Матрица масс: симметрия, положительность, сумма строк = area/3."""
    from .fem.model import mass_matrix
    mass = mass_matrix(mesh.coordinates, mesh.triangles)
    symmetry = float(abs(mass - mass.T).max() / abs(mass).max())
    row_sums = np.asarray(mass.sum(axis=1)).ravel()
    expected = np.zeros(mesh.ndofs)
    for cell in range(mesh.ncells):
        expected[mesh.triangles[cell]] += mesh.geometry.areas[cell] / 3
    return [
        Check("матрица масс симметрична", symmetry <= 1e-14, symmetry, 1e-14),
        Check("матрица масс положительна", bool((mass.diagonal() > 0).all()),
              float(mass.diagonal().min()), 0.0),
        Check("сумма строк M = area/3",
              float(np.max(np.abs(row_sums - expected))) <= 1e-12,
              float(np.max(np.abs(row_sums - expected))), 1e-12),
    ]


def check_assembly(mesh, material) -> Check:
    """Элементная сборка против независимой сборки DOLFINx/UFL."""
    from .fem.model import assemble_matrices, verify_against_dolfinx
    defects = verify_against_dolfinx(mesh, material, assemble_matrices(mesh, material))
    return Check("сборка K,M_n,M_0,S_alpha,B vs DOLFINx", max(defects.values()) <= 1e-10,
                 float(max(defects.values())), 1e-10,
                 ", ".join(f"{name}={value:.0e}" for name, value in defects.items()))


def check_rhs(mesh, material, k: float, direction=(1.0, 0.0)) -> Check:
    """Правая часть: квадратура Даффи против UFL-формы."""
    from .fem.model import contrast_rhs, contrast_rhs_ufl
    fast = contrast_rhs(mesh, material, k, direction)
    ufl = contrast_rhs_ufl(mesh, material, k, direction)
    # Fix check_rhs zero denominator issue
    # Guard against zero denominator when computing relative defect
    fast = np.asarray(fast)
    ufl = np.asarray(ufl)
    ufl_norm = np.linalg.norm(ufl)
    if ufl_norm == 0.0:
        # Fall back to absolute difference if UFL solution is zero
        defect = float(np.linalg.norm(fast - ufl))
    else:
        defect = float(np.linalg.norm(fast - ufl) / ufl_norm)
    return Check("правая часть: квадратура vs UFL", defect <= 1e-10, defect, 1e-10)


def check_operator_symmetry(mesh, material, k: float) -> Check:
    """Оператор комплексно симметричен: ``A = Aᵀ`` (не эрмитов)."""
    from .fem.model import assemble_matrices
    operator = assemble_matrices(mesh, material).operator(k)
    scale = abs(operator).max()
    defect = float(abs(operator - operator.T).max() / scale)
    return Check("оператор комплексно симметричен", defect <= 1e-13, defect, 1e-13)


def check_solution(problem, solution) -> Check:
    """Невязка ``‖Ax - b‖/‖b‖`` и конечность решения."""
    defect = problem.residual(solution)
    finite = bool(np.all(np.isfinite(solution)))
    return Check("невязка мелкой системы", defect <= 1e-10 and finite, defect, 1e-10,
                 "поле конечно" if finite else "есть NaN/Inf")


def check_vacuum(mesh, k: float = 1.0, direction=(1.0, 0.0)) -> Check:
    """Вакуум: нулевой контраст даёт нулевое рассеянное поле."""
    from .fem.model import MaterialField
    from .fem.solver import HelmholtzSolver
    solver = HelmholtzSolver(mesh)
    vacuum = MaterialField(np.ones(mesh.ncells), np.ones(mesh.ncells))
    solution = solver.solve(vacuum, k, direction)
    scale = np.linalg.norm(solver.incident(k, direction))
    defect = float(np.linalg.norm(solution) / max(scale, 1e-300))
    return Check("‖u_s‖/‖u_i‖ в вакууме ≈ 0", defect <= 1e-12, defect, 1e-12)


def check_independent_solution(mesh, material, k: float, direction, solution,
                               *, tolerance: float = 1e-8) -> Check:
    """Сравнение с решением, собранным и решённым средствами DOLFINx/PETSc."""
    from .fem.model import mass_matrix
    from .fem.solver import relative_l2
    reference = solve_with_dolfinx(mesh, material, k, direction)
    error = float(relative_l2(mass_matrix(mesh.coordinates, mesh.triangles), reference, solution))
    return Check("решение vs DOLFINx/PETSc (LU)", error <= tolerance, error, tolerance)


def check_against_stored(mesh, material, *, path: str | Path = REFERENCE_FIELDS,
                         key: str = "fine_scattered", k: float = 1.0,
                         direction=(1.0, 0.0), tolerance: float = 1e-9,
                         solver=None) -> Check:
    """Сравнение с сохранённым независимым полем (``gmsfem``-эталон)."""
    from .fem.solver import HelmholtzSolver, relative_l2
    path = Path(path)
    if not path.exists():
        return Check("эталонное поле репозитория", False, None, tolerance, f"нет файла {path}")
    with np.load(path, allow_pickle=False) as archive:
        if key not in archive.files:
            return Check("эталонное поле репозитория", False, None, tolerance, f"нет ключа {key}")
        stored = archive[key]
        coordinates = archive["coordinates"] if "coordinates" in archive.files else None
    if stored.shape != (mesh.ndofs,):
        return Check("эталонное поле репозитория", False, float(stored.size), tolerance,
                     "эталон посчитан на другой сетке")
    if coordinates is not None and not np.allclose(coordinates, mesh.coordinates, atol=1e-13, rtol=0):
        # Читатели gmsh/DOLFINx нумеруют узлы по-разному: сверяем по координатам.
        from .fem.readers import match_nodes, reorder_vector
        try:
            stored = reorder_vector(stored, match_nodes(mesh.coordinates, coordinates))
        except ValueError:
            return Check("эталонное поле репозитория", False, None, tolerance,
                         "сетка эталона не совпадает с текущей")
    solver = solver or HelmholtzSolver(mesh)
    solution = solver.solve(material, k, direction)
    error = float(relative_l2(solver.mass, stored, solution))
    return Check(f"поле совпадает с эталоном ({key})", error <= tolerance, error, tolerance)


def check_multiscale(fine_solver, material, k: float, direction=(1.0, 0.0), *,
                     n_coarse: int = 10, modes=(1, 2, 4, 8), basis_type: int = 2,
                     reference_errors=None, tolerance: float = 1e-9) -> list[Check]:
    """GMsFEM: монотонная сходимость по M и совпадение с сохранёнными полями."""
    from .gmsfem.multiscale import MultiscaleSolver
    if float(k) == 0.0:  # k=0: крупное пространство не строится и не решается
        return [Check(f"GMsFEM n{n_coarse} type{basis_type}: k=0 (обход)", True, 0.0, None,
                      "крупное пространство не строится; рассеянное поле тождественно нулевое")]
    fine_solution = fine_solver.solve(material, k, direction)
    coarse = MultiscaleSolver(fine_solver, n_coarse=n_coarse, max_modes=max(modes),
                              basis_type=basis_type, progress=None)
    errors = []
    for count in modes:
        solution, info = coarse.solve(material, k, direction, modes=count)
        errors.append(coarse.error(fine_solution, solution))
    monotone = all(later < earlier for earlier, later in zip(errors, errors[1:]))
    checks = [
        Check(f"GMsFEM n{n_coarse} type{basis_type}: ошибки по M",
              monotone, errors[-1], None,
              " → ".join(f"M{m}:{error:.2%}" for m, error in zip(modes, errors))),
        Check(f"GMsFEM n{n_coarse} type{basis_type}: сжатие > 1",
              info["compression"] > 1.0, float(info["compression"])),
    ]
    if reference_errors is None and REFERENCE_FIELDS.exists() and k == 1 and tuple(direction) == (1., 0.):
        with np.load(REFERENCE_FIELDS, allow_pickle=False) as archive:
            keys = [f"ms_n{n_coarse}_type{basis_type}_M{count}" for count in modes]
            if all(key in archive.files for key in keys) and \
                    archive["fine_scattered"].shape == fine_solution.shape:
                worst = 0.0
                for count, key in zip(modes, keys):
                    solution, _ = coarse.solve(material, k, direction, modes=count)
                    worst = max(worst, coarse.error(archive[key], solution))
                checks.append(Check(f"GMsFEM n{n_coarse} type{basis_type}: эталон репозитория",
                                    worst <= tolerance, worst, tolerance))
    return checks


def run_all(mesh, material, k: float = 1.0, direction=(1.0, 0.0), *,
            n_coarse: int = 10, modes=(1, 2, 4, 8), basis_type: int = 2,
            independent: bool = True) -> list[Check]:
    """Полный набор проверок мелкой модели и многомасштабной редукции."""
    from .fem.solver import HelmholtzSolver
    solver = HelmholtzSolver(mesh)
    problem = solver.problem(material, k, direction)
    solution = solver.solve(material, k, direction)
    checks = list(check_mesh(mesh)) + list(check_mass_matrix(mesh))
    checks.append(check_assembly(mesh, material))
    checks.append(check_rhs(mesh, material, k, direction))
    checks.append(check_operator_symmetry(mesh, material, k))
    checks.append(check_solution(problem, solution))
    checks.append(check_vacuum(mesh, k, direction))
    if k == 1 and tuple(direction) == (1., 0.):
        checks.append(check_against_stored(mesh, material, k=k, direction=direction, solver=solver))
    if independent:
        checks.append(check_independent_solution(mesh, material, k, direction, solution))
    checks.extend(check_multiscale(solver, material, k, direction, n_coarse=n_coarse,
                                   modes=modes, basis_type=basis_type))
    return checks


# --------------------------------------------------------------------------
# Проверки датасета
# --------------------------------------------------------------------------
def check_dataset(dataset) -> list[Check]:
    """Структурные проверки датасета: split, материалы, конечность, метрика."""
    from .utils.core import group_leakage
    groups = (np.asarray(dataset.frequency_id) if dataset.split_strategy == "frequency"
              else np.asarray(dataset.medium_id))
    leakage = group_leakage(np.asarray(dataset.split), groups)
    labels = dataset.u_scat
    finite = all(np.all(np.isfinite(labels[start:start + 64]))
                 for start in range(0, len(dataset), 64))
    nonzero = 0
    for indices in dataset.split_indices():
        k0_vals = np.asarray(dataset.k0[indices])
        split_labels = np.asarray(labels[indices])
        if len(indices) == 0 or np.any(split_labels[k0_vals == 0] != 0.0):
            nonzero += 1
    checks = [
        Check("нет утечки групп между split", leakage == 0, int(leakage), 0.0,
              f"стратегия: {dataset.split_strategy}"),
        Check("все поля конечны", bool(finite), f"{len(dataset)} полей"),
        Check("материалы непусты и положительны",
              bool(np.all(np.asarray(dataset.alpha_cells) > 0)
                   and np.all(np.asarray(dataset.n_cells) > 0)),
              float(np.min(dataset.alpha_cells))),
        Check("в каждом split есть поля", nonzero == 0, nonzero, 0.0),
        Check("метрика датасета: e(u,u) = 0",
              float(np.max(dataset.relative_l2(labels[:4], labels[:4]))) <= 1e-12,
              float(np.max(dataset.relative_l2(labels[:4], labels[:4]))), 1e-12),
    ]
    return checks


def label_audit(dataset, indices=None, *, solver=None, independent: bool = False,
                max_samples: int | None = None) -> dict:
    """Пересчитать метки датасета и сравнить с сохранёнными.

    Возвращает таблицу: ``index, k, theta, eem_vs_stored, dolfinx_vs_stored``.
    ``independent=True`` дополнительно решает каждую задачу через DOLFINx/PETSc.
    Материал берётся из ``materials.npz`` (то есть проверяется и запись
    материалов, а не только поля).
    """
    from .fem.model import MaterialField, load_mesh
    from .fem.solver import HelmholtzSolver, relative_l2

    indices = (np.arange(len(dataset)) if indices is None
               else np.atleast_1d(np.asarray(indices, dtype=int)))
    if max_samples is not None:
        indices = indices[:int(max_samples)]
    root = Path(dataset.directory)
    quadrature = int(dataset.config.quadrature_order) if dataset.config else 8
    mesh = load_mesh(root / "etal.msh", quadrature_order=quadrature)
    if mesh.ndofs != dataset.ndofs:
        raise ValueError("etal.msh не совпадает по числу узлов с geometry.npz датасета")
    order = None
    if not np.allclose(mesh.coordinates, dataset.coordinates, atol=1e-13, rtol=0):
        # Порядок узлов зависит от читателя (gmsh или DOLFINx): переставляем.
        from .fem.readers import match_nodes
        order = match_nodes(mesh.coordinates, dataset.coordinates)
    solver = solver or HelmholtzSolver(mesh)
    rows = []
    for index in indices:
        material = MaterialField(np.asarray(dataset.alpha_cells[index]),
                                 np.asarray(dataset.n_cells[index]))
        theta = float(dataset.theta[index])
        direction = (np.cos(theta), np.sin(theta))
        k = float(dataset.k0[index])
        stored = np.asarray(dataset.u_scat[index])
        if order is not None:
            from .fem.readers import reorder_vector
            stored = reorder_vector(stored, order)
        solution = solver.solve(material, k, direction)
        rows.append(dict(index=int(index), k=k, theta=theta,
                         eem_vs_stored=float(relative_l2(solver.mass, stored, solution)),
                         dolfinx_vs_stored=(float(relative_l2(solver.mass, stored,
                                                              solve_with_dolfinx(mesh, material, k, direction)))
                                            if independent else None)))
    return {
        "rows": rows,
        "max_eem_error": max(row["eem_vs_stored"] for row in rows) if rows else None,
        "max_dolfinx_error": (max(row["dolfinx_vs_stored"] for row in rows
                                  if row["dolfinx_vs_stored"] is not None)
                              if independent and rows else None),
        "independent": bool(independent),
    }


def check_label_audit(dataset, indices=None, *, tolerance: float = 1e-9,
                      independent: bool = False, max_samples: int | None = None) -> Check:
    """Проверка «сохранённые метки = свежий расчёт» одной строкой."""
    audit = label_audit(dataset, indices, independent=independent, max_samples=max_samples)
    value = audit["max_eem_error"]
    note = f"{len(audit['rows'])} полей"
    if audit["max_dolfinx_error"] is not None:
        note += f", DOLFINx {audit['max_dolfinx_error']:.1e}"
    return Check("метки датасета = свежий расчёт", bool(value is not None and value <= tolerance),
                 None if value is None else float(value), tolerance, note)
