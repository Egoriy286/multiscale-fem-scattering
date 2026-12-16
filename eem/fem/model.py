"""Модель задачи рассеяния: P1-сетка, материалы, матрицы и правая часть.

Постановка (см. ``gmsfem/docs/method.md``). Падающая волна
``u_i = exp(i k d·x)``, полное поле ``u_tot = u_i + u_s``, коэффициенты
``A = alpha I``, ``n``. Для рассеянного поля

    a(u_s, v) = F(v),   a(u, v) = ∫ alpha ∇u·∇v̄ - k² ∫ n u v̄ - i k ∮ u v̄ ds,

    F(v) = ∫ (1 - alpha) ∇u_i·∇v̄ + k² ∫ (n - 1) u_i v̄.

Граничный член контраста отсутствует, так как около внешней границы
``alpha = 1`` (включения не доходят до границы). Тестовая функция ``v``
сопрягается, поэтому ``a`` — комплексно-линейная по ``v`` форма.

Все мелкомасштабные матрицы собираются точной формулой треугольного P1 по
таблице DOF (numpy), а не через UFL: это позволяет переиспользовать геометрию
между частотами и материалами. Для контроля вызывается независимая сборка
DOLFINx/UFL (:func:`verify_against_dolfinx`), которая должна совпасть с
точностью сборки.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy import sparse
from scipy.sparse import linalg as sparse_linalg

#: Материалы включений: physical tag -> (alpha, n). Совпадает с GMsFEM-набором
#: проекта, чтобы числа были сравнимы с уже сохранёнными экспериментами.
MATERIALS: dict[str, dict[int, tuple[float, float]]] = {
    "notebook": {1: (1.0, 1.0), 2: (0.2, 10.0), 3: (0.2, 10.0), 4: (0.2, 10.0)},
    "paper_example1": {1: (1.0, 1.0), 2: (10.0, 0.2), 3: (5.0, 0.4), 4: (3.0, 0.8)},
    "paper_example2": {1: (1.0, 1.0), 2: (10.0, 0.2), 3: (10.0, 0.2), 4: (10.0, 0.2)},
    "homogeneous": {tag: (1.0, 1.0) for tag in (1, 2, 3, 4)},
}

BACKGROUND_TAG = 1
BOUNDARY_TAGS = (11, 12, 13, 14)


# --------------------------------------------------------------------------
# Квадратура и элементные матрицы
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class DuffyQuadrature:
    """Квадратура по треугольнику через отображение Даффи на единичный квадрат.

    Барицентрические координаты ``phi=(1-r-(1-r)s, r, (1-r)s)`` и веса,
    нормализованные так, что ``sum(weights) == 1``: интеграл по элементу равен
    ``weights @ f(qpoints) * area``.
    """

    phi: np.ndarray
    weights: np.ndarray

    @classmethod
    def gauss(cls, order: int = 8) -> "DuffyQuadrature":
        if isinstance(order, bool) or int(order) != order or order < 1:
            raise ValueError("Порядок квадратуры должен быть целым положительным числом")
        nodes, weights = np.polynomial.legendre.leggauss(int(order))
        nodes, weights = (nodes + 1) / 2, weights / 2
        r, s = np.meshgrid(nodes, nodes, indexing="ij")
        wr, ws = np.meshgrid(weights, weights, indexing="ij")
        phi = np.stack((1 - r - (1 - r) * s, r, (1 - r) * s), axis=-1).reshape(-1, 3)
        # Якобиан Даффи (1-r), множитель 2 возвращает нормализацию sum(weights)=1.
        return cls(phi=phi, weights=((wr * ws) * (1 - r)).ravel() * 2)


@dataclass(frozen=True)
class ElementGeometry:
    """Предвычисленная геометрия P1-треугольников.

    ``gradients[c, i]`` — градиент базисной функции ``i`` элемента ``c``,
    ``areas`` — площади, ``qpoints``/``qweights`` — квадратура для правой части.
    """

    areas: np.ndarray
    gradients: np.ndarray
    element_K0: np.ndarray
    element_M0: np.ndarray
    qpoints: np.ndarray
    qweights: np.ndarray
    phi: np.ndarray

    @classmethod
    def build(cls, coordinates: np.ndarray, triangles: np.ndarray,
              quadrature: DuffyQuadrature) -> "ElementGeometry":
        xy = coordinates[triangles]
        mapping = np.concatenate((np.ones((len(triangles), 3, 1)), xy), axis=2)
        signed_det = np.linalg.det(mapping)
        areas = np.abs(signed_det) / 2
        if np.any(areas <= 0) or not np.all(np.isfinite(areas)):
            raise ValueError("В сетке есть вырожденный треугольник")
        gradients = np.linalg.inv(mapping)[:, 1:, :].transpose(0, 2, 1)
        element_K0 = areas[:, None, None] * np.einsum("cik,cjk->cij", gradients, gradients)
        element_M0 = areas[:, None, None] / 12 * (np.ones((3, 3)) + np.eye(3))[None, :, :]
        qpoints = np.einsum("qi,cid->cqd", quadrature.phi, xy)
        return cls(areas, gradients, element_K0, element_M0, qpoints,
                   quadrature.weights, quadrature.phi)


def assemble_elements(triangles: np.ndarray, values: np.ndarray, ndofs: int) -> sparse.csr_matrix:
    """Сложить элементные матрицы 3×3 по таблице DOF (дубликаты суммируются)."""
    triangles = np.asarray(triangles)
    values = np.asarray(values)
    if triangles.shape[-1] != 3 or values.shape[-2:] != (3, 3):
        raise ValueError("Ожидаются треугольники (n,3) и матрицы (n,3,3)")
    rows = np.repeat(triangles, 3, axis=1).ravel()
    columns = np.tile(triangles, (1, 3)).ravel()
    return sparse.coo_matrix((values.ravel(), (rows, columns)), shape=(ndofs, ndofs)).tocsr()


def mass_matrix(coordinates: np.ndarray, triangles: np.ndarray) -> sparse.csr_matrix:
    """Согласованная P1-матрица масс (для L2-норм и спектральных задач)."""
    coordinates = np.asarray(coordinates)
    triangles = np.asarray(triangles)
    xy = coordinates[triangles]
    areas = np.abs(np.linalg.det(np.concatenate((np.ones((len(triangles), 3, 1)), xy), axis=2))) / 2
    if np.any(areas <= 0):
        raise ValueError("Вырожденный треугольник в матрице масс")
    values = areas[:, None, None] / 12 * (np.ones((3, 3)) + np.eye(3))[None, :, :]
    return assemble_elements(triangles, values, len(coordinates))


# --------------------------------------------------------------------------
# Сетка
# --------------------------------------------------------------------------
@dataclass
class FineMesh:
    """P1-сетка и вся независимая от материала геометрия.

    ``triangles`` содержит номера DOF (для P1 совпадают с вершинами), а не
    номера узлов Gmsh. ``boundary_edges`` — рёбра, встречающиеся один раз, то
    есть только внешняя граница (внутренние интерфейсы кругов согласованы).
    """

    path: Path
    coordinates: np.ndarray
    triangles: np.ndarray
    cell_tags: np.ndarray
    facet_tags: object
    geometry: ElementGeometry
    boundary_edges: np.ndarray
    boundary_lengths: np.ndarray
    domain: object = field(default=None, repr=False)
    space: object = field(default=None, repr=False)
    dolfinx_mesh: object = field(default=None, repr=False)
    backend: str = "gmsh"
    readout: object = field(default=None, repr=False)
    _bridge: dict | None = field(default=None, repr=False)

    @property
    def ndofs(self) -> int:
        return len(self.coordinates)

    @property
    def ncells(self) -> int:
        return len(self.triangles)

    def nodal_average(self, values: np.ndarray) -> np.ndarray:
        """Усреднить DG0-поле по инцидентным треугольникам (для хранения)."""
        values = np.asarray(values)
        if values.shape != (self.ncells,):
            raise ValueError("Ожидается массив значений на треугольниках")
        return (np.bincount(self.triangles.ravel(), weights=np.repeat(values, 3),
                            minlength=self.ndofs)
                / np.bincount(self.triangles.ravel(), minlength=self.ndofs))

    def coarse_of_cell(self, n_coarse: int) -> np.ndarray:
        """Номер крупного квадрата для каждого треугольника (проверка согласованности)."""
        if isinstance(n_coarse, bool) or int(n_coarse) != n_coarse or n_coarse < 1:
            raise ValueError("n_coarse должен быть положительным целым")
        n_coarse = int(n_coarse)
        height = 4.0 / n_coarse
        centers = self.coordinates[self.triangles].mean(axis=1)
        index = np.clip(np.floor((centers + 2) / height).astype(int), 0, n_coarse - 1)
        lower = -2 + height * index
        tolerance = 1e-8
        if (np.any(self.coordinates[self.triangles] < lower[:, None, :] - tolerance)
                or np.any(self.coordinates[self.triangles] > lower[:, None, :] + height + tolerance)):
            raise ValueError("Мелкая сетка пересекает границы крупных ячеек: "
                             "постройте её через eem.fem.build_mesh")
        membership = index[:, 1] * n_coarse + index[:, 0]
        if len(np.unique(membership)) != n_coarse ** 2:
            raise ValueError("В крупной сетке есть пустые ячейки")
        return membership

    def dolfinx_objects(self) -> dict:
        """DOLFINx-представление той же сетки и перестановка к нашему порядку.

        Нужно только для независимой сборки UFL/PETSc. Читатель DOLFINx даёт
        другой порядок узлов, поэтому возвращается ``permutation`` ``p``:
        ``self.coordinates[p[j]] == coordinates_dolfinx[j]``.
        """
        if self._bridge is not None:
            return self._bridge
        from . import readers

        if self.domain is not None and self.space is not None:
            domain, space = self.domain, self.space
            facet_tags = self.facet_tags
            permutation = np.arange(self.ndofs)
            coordinates_dolfinx = self.coordinates
        else:
            readout = readers.read_dolfinx(self.path)
            domain, space, facet_tags = readout.domain, readout.space, readout.facet_tags
            coordinates_dolfinx = readout.coordinates
            permutation = readers.match_nodes(self.coordinates, coordinates_dolfinx)
        # Ячейки двух читателей тоже нумеруются по-разному: сопоставляем их по
        # тройкам вершин, переведённым в наш порядок.
        cells = {tuple(sorted(int(dof) for dof in cell)): index
                 for index, cell in enumerate(self.triangles)}
        facet_to_vertex = domain.topology.connectivity(2, 0)
        ncells_dolfinx = domain.topology.index_map(2).size_local
        cell_permutation = np.empty(ncells_dolfinx, dtype=np.int64)
        for cell in range(ncells_dolfinx):
            vertices = permutation[np.asarray(facet_to_vertex.links(cell), dtype=np.int64)]
            key = tuple(sorted(int(vertex) for vertex in vertices))
            if key not in cells:
                raise RuntimeError("Ячейка DOLFINx не найдена в сетке gmsh")
            cell_permutation[cell] = cells[key]
        self._bridge = {"domain": domain, "space": space, "facet_tags": facet_tags,
                        "permutation": permutation, "cell_permutation": cell_permutation}
        return self._bridge

    def boundary_mass_matrix(self) -> sparse.csr_matrix:
        """Точная P1-матрица масс на внешней границе (для -i k ∮ u v̄ ds)."""
        edges = self.boundary_edges
        lengths = self.boundary_lengths
        values = lengths[:, None, None] / 6 * np.array([[2.0, 1.0], [1.0, 2.0]])[None, :, :]
        rows = np.repeat(edges, 2, axis=1).ravel()
        columns = np.tile(edges, (1, 2)).ravel()
        return sparse.coo_matrix((values.ravel(), (rows, columns)),
                                 shape=(self.ndofs, self.ndofs)).tocsr()


def _petsc_to_csr(matrix) -> sparse.csr_matrix:
    indptr, indices, values = matrix.getValuesCSR()
    return sparse.csr_matrix((np.asarray(values), np.asarray(indices), np.asarray(indptr)),
                             shape=matrix.getSize())


def load_mesh(path: str | Path, *, backend: str = "auto", quadrature_order: int = 8,
              require_complex: bool = True) -> FineMesh:
    """Прочитать ``.msh`` и построить :class:`FineMesh`.

    ``backend="gmsh"`` — чистый ``gmsh``: material tag берётся из physical
    surfaces, внешняя граница — из physical curves (11..14); DOLFINx и MPI не
    нужны. ``backend="dolfinx"`` — читатель DOLFINx: нумерация DOF совпадает с
    сохранёнными артефактами проекта. ``backend="auto"`` выбирает DOLFINx,
    если он доступен, иначе gmsh.

    Правила одинаковы для обоих путей: каждый треугольник обязан иметь
    physical surface, внешняя граница должна иметь длину 16 (Ω=[−2,2]²).
    """
    from . import readers

    if backend not in ("auto", "gmsh", "dolfinx"):
        raise ValueError("backend должен быть 'auto', 'gmsh' или 'dolfinx'")
    if backend == "auto":
        backend = "dolfinx" if _dolfinx_available(require_complex) else "gmsh"
    if backend == "dolfinx":
        readout = readers.read_dolfinx(path, require_complex=require_complex)
    else:
        readout = readers.read_gmsh(path)
    coordinates = np.asarray(readout.coordinates, dtype=np.float64)
    triangles = np.asarray(readout.triangles, dtype=np.int64)
    cell_tags = np.asarray(readout.cell_tags, dtype=np.int32)
    if len(np.unique(cell_tags)) < 1 or np.any(cell_tags == 0):
        raise ValueError("Каждый треугольник должен иметь physical surface tag")
    geometry = ElementGeometry.build(coordinates, triangles, DuffyQuadrature.gauss(quadrature_order))
    boundary_edges = np.sort(np.asarray(readout.boundary_edges, dtype=np.int64), axis=1)
    boundary_lengths = np.linalg.norm(coordinates[boundary_edges[:, 0]]
                                      - coordinates[boundary_edges[:, 1]], axis=1)
    if not np.isclose(boundary_lengths.sum(), 16.0, atol=1e-7):
        raise ValueError("Внешняя граница области должна иметь длину 16 (Ω=[-2,2]²)")
    return FineMesh(Path(path).expanduser().resolve(), coordinates, triangles, cell_tags,
                    readout.facet_tags, geometry, boundary_edges, boundary_lengths,
                    readout.domain, readout.space, backend=readout.backend, readout=readout)


def _dolfinx_available(require_complex: bool = True) -> bool:
    """Есть ли DOLFINx с нужным типом скаляра (для ``backend='auto'``)."""
    try:
        import dolfinx  # noqa: F401
        from petsc4py import PETSc
    except Exception:  # pragma: no cover - окружение без DOLFINx
        return False
    return not require_complex or np.dtype(PETSc.ScalarType).kind == "c"


# --------------------------------------------------------------------------
# Материалы
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class MaterialField:
    """Кусочно-постоянные коэффициенты на треугольниках: ``A = alpha I``, ``n``."""

    alpha_cells: np.ndarray
    n_cells: np.ndarray
    tags: np.ndarray | None = None
    case: str | None = None

    def __post_init__(self):
        alpha = np.asarray(self.alpha_cells, dtype=np.float64)
        n = np.asarray(self.n_cells, dtype=np.float64)
        if alpha.shape != n.shape or alpha.ndim != 1:
            raise ValueError("alpha_cells и n_cells должны быть одномерными и одной длины")
        if not (np.all(np.isfinite(alpha)) and np.all(np.isfinite(n))):
            raise ValueError("Коэффициенты материала должны быть конечными")
        if np.any(alpha <= 0) or np.any(n <= 0):
            raise ValueError("Коэффициенты материала должны быть положительными")
        object.__setattr__(self, "alpha_cells", alpha)
        object.__setattr__(self, "n_cells", n)

    @property
    def key(self) -> tuple[bytes, bytes]:
        """Ключ кэша: две таблицы коэффициентов."""
        return self.alpha_cells.tobytes(), self.n_cells.tobytes()

    @property
    def contrast_cells(self) -> np.ndarray:
        """Ячейки, где материал отличается от вакуума (ненулевая правая часть)."""
        return np.flatnonzero((self.alpha_cells != 1.0) | (self.n_cells != 1.0))

    def alpha_nodes(self, mesh: FineMesh) -> np.ndarray:
        return mesh.nodal_average(self.alpha_cells)

    def n_nodes(self, mesh: FineMesh) -> np.ndarray:
        return mesh.nodal_average(self.n_cells)


def material_from_case(mesh: FineMesh, case: str = "notebook") -> MaterialField:
    """Материал по physical tags сетки и таблице :data:`MATERIALS`."""
    if case not in MATERIALS:
        raise ValueError(f"Неизвестный case={case!r}; доступны {tuple(MATERIALS)}")
    table = MATERIALS[case]
    unknown = set(np.unique(mesh.cell_tags)) - set(table)
    if unknown:
        raise ValueError(f"Физические теги {sorted(unknown)} отсутствуют в case={case!r}")
    alpha = np.array([table[int(tag)][0] for tag in mesh.cell_tags])
    n = np.array([table[int(tag)][1] for tag in mesh.cell_tags])
    return MaterialField(alpha, n, mesh.cell_tags.copy(), case)


def draw_material(mesh: FineMesh, *, seed: int, medium_id: int,
                  active_range: tuple[int, int] = (3, 10),
                  alpha_range: tuple[float, float] = (0.6, 0.9),
                  n_range: tuple[float, float] = (1.5, 3.0)) -> MaterialField:
    """Случайный материал: ``medium_id`` включений с лог-равномерными alpha, n.

    Включения нумеруются physical tag ``2..25`` (= ``1..24`` в индексации
    ``inclusion_circles``). Остальные треугольники остаются вакуумом.
    """
    total = int(mesh.cell_tags.max()) - 1
    low, high = int(active_range[0]), int(active_range[1])
    if not 0 <= low <= high <= total:
        raise ValueError(f"active_range должен лежать в [0, {total}]")
    rng = np.random.default_rng([int(seed), int(medium_id)])
    count = int(rng.integers(low, high + 1))
    chosen = rng.choice(total, size=count, replace=False) + (BACKGROUND_TAG + 1)
    alpha = np.ones(mesh.ncells)
    n = np.ones(mesh.ncells)
    for tag in chosen:
        cells = mesh.cell_tags == tag
        alpha[cells] = np.exp(rng.uniform(*np.log(alpha_range)))
        n[cells] = np.exp(rng.uniform(*np.log(n_range)))
    return MaterialField(alpha, n, mesh.cell_tags.copy(), None)


# --------------------------------------------------------------------------
# Матрицы и правая часть
# --------------------------------------------------------------------------
@dataclass
class FineMatrices:
    """Мелкомасштабные матрицы P1, не зависящие от частоты (кроме ``k``)."""

    K: sparse.csr_matrix
    Mn: sparse.csr_matrix
    M0: sparse.csr_matrix
    Salpha: sparse.csr_matrix
    B: sparse.csr_matrix

    def operator(self, k: float) -> sparse.csr_matrix:
        """Комплексный оператор ``K - k² M_n - i k B``."""
        return (self.K - k * k * self.Mn - 1j * k * self.B).tocsr()


def assemble_matrices(mesh: FineMesh, material: MaterialField,
                      *, boundary_mass: sparse.csr_matrix | None = None) -> FineMatrices:
    """Собрать ``K``, ``M_n``, ``M_0``, ``S_alpha`` и граничную матрицу ``B``.

    Все матрицы получаются точной элементной сборкой P1. ``M_0`` — вакуумная
    матрица масс, ``B`` — P1-масса на внешней границе.
    """
    if material.alpha_cells.shape != (mesh.ncells,):
        raise ValueError("Материал не согласован с сеткой")
    ndofs = mesh.ndofs
    geometry = mesh.geometry
    triangles = mesh.triangles
    K = assemble_elements(triangles, material.alpha_cells[:, None, None] * geometry.element_K0, ndofs)
    Mn = assemble_elements(triangles, material.n_cells[:, None, None] * geometry.element_M0, ndofs)
    Salpha = assemble_elements(triangles, material.alpha_cells[:, None, None] * geometry.element_M0, ndofs)
    M0 = assemble_elements(triangles, geometry.element_M0, ndofs)
    B = mesh.boundary_mass_matrix() if boundary_mass is None else boundary_mass
    return FineMatrices(K, Mn, M0, Salpha, B)


def verify_against_dolfinx(mesh: FineMesh, material: MaterialField, matrices: FineMatrices,
                           *, tolerance: float = 1e-10) -> dict[str, float]:
    """Независимая сборка UFL-форм: расхождение элементной сборки и DOLFINx.

    Возвращает относительные нормы Фробениуса по каждой матрице. Расхождение
    выше ``tolerance`` означает ошибку в геометрии, тегах или квадратуре.
    """
    from dolfinx import fem
    from dolfinx.fem import petsc as fem_petsc
    import ufl

    from . import readers

    bridge = mesh.dolfinx_objects()
    domain, space, facet_tags = bridge["domain"], bridge["space"], bridge["facet_tags"]
    permutation = bridge["permutation"]
    W0 = fem.functionspace(domain, ("DG", 0))
    alpha_function, n_function = fem.Function(W0), fem.Function(W0)
    ndofs_dolfinx = space.tabulate_dof_coordinates().shape[0]
    if ndofs_dolfinx != mesh.ndofs:
        raise RuntimeError("Сетка DOLFINx не совпадает по числу узлов")
    cells = bridge["cell_permutation"]
    for cell in range(len(cells)):
        local = W0.dofmap.cell_dofs(cell)
        alpha_function.x.array[local] = material.alpha_cells[cells[cell]]
        n_function.x.array[local] = material.n_cells[cells[cell]]
    alpha_function.x.scatter_forward()
    n_function.x.scatter_forward()
    u, v = ufl.TrialFunction(space), ufl.TestFunction(space)
    dx = ufl.Measure("dx", domain=domain, metadata={"quadrature_degree": 6})
    ds = ufl.Measure("ds", domain=domain, subdomain_data=facet_tags)
    forms = {
        "K": ufl.inner(alpha_function * ufl.grad(u), ufl.grad(v)) * dx,
        "Mn": ufl.inner(n_function * u, v) * dx,
        "M0": ufl.inner(u, v) * dx,
        "Salpha": ufl.inner(alpha_function * u, v) * dx,
        "B": sum(ufl.inner(u, v) * ds(tag) for tag in BOUNDARY_TAGS),
    }
    defects = {}
    for name, form in forms.items():
        matrix = fem_petsc.assemble_matrix(fem.form(form))
        matrix.assemble()
        reference = readers.reorder_matrix(_petsc_to_csr(matrix), permutation)
        matrix.destroy()
        ours = getattr(matrices, name)
        scale = max(sparse_linalg.norm(reference), 1e-300)
        defects[name] = float(sparse_linalg.norm(ours - reference) / scale)
    worst = max(defects.values())
    if worst > tolerance:
        raise RuntimeError(f"Элементная сборка не совпадает с DOLFINx: {defects}")
    return defects


def incident_field(coordinates: np.ndarray, k: float, direction: tuple[float, float]) -> np.ndarray:
    """Падающая волна ``exp(i k d·x)`` в узлах P1."""
    d = _direction(direction)
    return np.exp(1j * k * (np.asarray(coordinates) @ d))


def _direction(direction) -> np.ndarray:
    d = np.asarray(direction, dtype=float)
    if d.shape != (2,) or not np.all(np.isfinite(d)) or not np.isclose(np.linalg.norm(d), 1.0):
        raise ValueError("direction должен быть единичным двумерным вектором")
    return d


def _check_wavenumber(k: float) -> float:
    k = float(k)
    if not np.isfinite(k) or not (0.0 <= k <= 20.0):
        raise ValueError("Волновое число k должно быть конечным и лежать в диапазоне 0 <= k <= 20")
    return k


def contrast_rhs(mesh: FineMesh, material: MaterialField, k: float,
                 direction=(1.0, 0.0)) -> np.ndarray:
    """Правая часть ``F(v)`` на квадратуре Даффи (вектор по DOF).

    Интегрируются только треугольники с ``alpha != 1`` или ``n != 1``: в
    вакууме подынтегральное выражение тождественно нулю.
    """
    k = _check_wavenumber(k)
    d = _direction(direction)
    cells = material.contrast_cells
    result = np.zeros(mesh.ndofs, dtype=np.complex128)
    if not len(cells):
        return result
    geometry = mesh.geometry
    incident = np.exp(1j * k * (geometry.qpoints[cells] @ d))
    integral = np.einsum("cq,q->c", incident, geometry.qweights) * geometry.areas[cells]
    mass_integral = (np.einsum("cq,qi,q->ci", incident, geometry.phi, geometry.qweights)
                     * geometry.areas[cells, None])
    local = ((1 - material.alpha_cells[cells])[:, None]
             * (1j * k * (geometry.gradients[cells] @ d)) * integral[:, None]
             + k * k * (material.n_cells[cells] - 1)[:, None] * mass_integral)
    np.add.at(result, mesh.triangles[cells].ravel(), local.ravel())
    return result


def contrast_rhs_ufl(mesh: FineMesh, material: MaterialField, k: float,
                     direction=(1.0, 0.0)) -> np.ndarray:
    """Та же правая часть, собранная DOLFINx/UFL (для проверки)."""
    from dolfinx import fem
    from dolfinx.fem import petsc as fem_petsc
    import ufl

    from . import readers

    k = _check_wavenumber(k)
    d = _direction(direction)
    bridge = mesh.dolfinx_objects()
    domain, space = bridge["domain"], bridge["space"]
    W0 = fem.functionspace(domain, ("DG", 0))
    alpha_function, n_function = fem.Function(W0), fem.Function(W0)
    cells = bridge["cell_permutation"]
    for cell in range(len(cells)):
        local = W0.dofmap.cell_dofs(cell)
        alpha_function.x.array[local] = material.alpha_cells[cells[cell]]
        n_function.x.array[local] = material.n_cells[cells[cell]]
    alpha_function.x.scatter_forward()
    n_function.x.scatter_forward()
    v = ufl.TestFunction(space)
    x = ufl.SpatialCoordinate(domain)
    incident = ufl.exp(1j * k * (d[0] * x[0] + d[1] * x[1]))
    dx = ufl.Measure("dx", domain=domain, metadata={"quadrature_degree": 6})
    load = (ufl.inner((1 - alpha_function) * ufl.grad(incident), ufl.grad(v))
            + k * k * ufl.inner((n_function - 1) * incident, v)) * dx
    from petsc4py import PETSc
    vector = fem_petsc.assemble_vector(fem.form(load))
    vector.ghostUpdate(addv=PETSc.InsertMode.ADD_VALUES, mode=PETSc.ScatterMode.REVERSE)
    return readers.reorder_vector(vector.array.copy(), bridge["permutation"])


@dataclass
class FineScaleProblem:
    """Мелкомасштабная (эталонная) задача для одной пары ``(k, d)``."""

    mesh: FineMesh
    material: MaterialField
    k: float
    direction: tuple[float, float]
    matrices: FineMatrices
    operator: sparse.csr_matrix
    rhs: np.ndarray
    incident: np.ndarray
    assembly_seconds: float = 0.0
    assembly_defects: dict[str, float] | None = None

    @property
    def ndofs(self) -> int:
        return self.mesh.ndofs

    def residual(self, solution: np.ndarray) -> float:
        """Относительная невязка ``‖Ax - b‖ / ‖b‖``."""
        solution = np.asarray(solution).ravel()
        return float(np.linalg.norm(self.operator @ solution - self.rhs)
                     / max(np.linalg.norm(self.rhs), 1e-300))


def build_problem(mesh: FineMesh, material: MaterialField, k: float,
                  direction=(1.0, 0.0), *, matrices: FineMatrices | None = None,
                  verify: bool = False) -> FineScaleProblem:
    """Собрать оператор и правую часть для одной пары ``(k, d)``."""
    started = perf_counter()
    k = _check_wavenumber(k)
    d = _direction(direction)
    matrices = assemble_matrices(mesh, material) if matrices is None else matrices
    defects = None
    if verify:
        defects = verify_against_dolfinx(mesh, material, matrices)
    rhs = contrast_rhs(mesh, material, k, tuple(d))
    return FineScaleProblem(mesh, material, k, (float(d[0]), float(d[1])), matrices,
                            matrices.operator(k), rhs, incident_field(mesh.coordinates, k, tuple(d)),
                            perf_counter() - started, defects)
