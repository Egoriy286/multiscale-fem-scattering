"""Чтение ``.msh``: gmsh с physical surfaces (основной путь) и DOLFINx.

Два независимых читателя дают одинаковый набор данных:

* :func:`read_gmsh` — чистый ``gmsh``: physical surfaces (dim 2) задают
  материал треугольника, physical curves (dim 1) — внешнюю границу. Не нужны
  ни DOLFINx, ни MPI; нумерация узлов — по возрастанию node tag gmsh.
* :func:`read_dolfinx` — ``dolfinx.io.gmsh`` (нужен complex PETSc). Нумерация
  DOF совпадает с ``Function.x.array`` и с сохранёнными артефактами проекта.

Порядок узлов двух читателей различается, поэтому :func:`match_nodes` строит
перестановку по координатам: она нужна, чтобы сверять поля и матрицы,
посчитанные разными путями.
"""

from __future__ import annotations

import shutil
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

__all__ = ["GmshReadout", "read_gmsh", "read_dolfinx", "match_nodes", "reorder_vector",
           "reorder_matrix", "BOUNDARY_TAGS", "build_mesh", "ensure_mesh", "reference_mesh",
           "MESHES_DIR"]

MESHES_DIR = Path(__file__).resolve().parents[2] / "gmsfem" / "meshes"


BOUNDARY_TAGS = (11, 12, 13, 14)


@dataclass
class GmshReadout:
    """Геометрия из ``.msh`` в виде массивов NumPy."""

    path: Path
    coordinates: np.ndarray
    triangles: np.ndarray
    cell_tags: np.ndarray
    boundary_edges: np.ndarray
    boundary_tags: np.ndarray
    physical_surfaces: dict = field(default_factory=dict)
    physical_curves: dict = field(default_factory=dict)
    backend: str = "gmsh"
    domain: object = field(default=None, repr=False)
    space: object = field(default=None, repr=False)
    facet_tags: object = field(default=None, repr=False)

    @property
    def nodes(self) -> int:
        return len(self.coordinates)

    @property
    def cells(self) -> int:
        return len(self.triangles)


def _check_square(coordinates: np.ndarray, boundary_edges: np.ndarray) -> None:
    """Ω = [-2,2]²: длина внешней границы должна быть 16."""
    lengths = np.linalg.norm(coordinates[boundary_edges[:, 0]]
                             - coordinates[boundary_edges[:, 1]], axis=1)
    if not np.isclose(lengths.sum(), 16.0, atol=1e-7):
        raise ValueError(f"Внешняя граница должна иметь длину 16, получено {lengths.sum():.6f}")


def read_gmsh(path: str | Path, *, boundary_tags=BOUNDARY_TAGS,
              verbose: bool = False) -> GmshReadout:
    """Прочитать сетку силами ``gmsh``: physical surfaces и physical curves.

    ``cell_tags`` — physical surface tag каждого треугольника (обязателен для
    всех элементов), ``boundary_edges``/``boundary_tags`` — рёбра на physical
    curves внешней границы (по умолчанию 11..14).
    """
    import gmsh

    path = Path(path).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(path)
    own = not gmsh.isInitialized()
    if own:
        gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Verbosity", 3 if verbose else 0)
        gmsh.open(str(path))
        node_tags, node_coordinates, _ = gmsh.model.mesh.getNodes()
        node_tags = np.asarray(node_tags, dtype=np.int64)
        node_coordinates = np.asarray(node_coordinates, dtype=np.float64).reshape(-1, 3)[:, :2]
        if node_tags.size == 0:
            raise ValueError("В файле нет узлов")
        order = np.argsort(node_tags)
        node_tags, node_coordinates = node_tags[order], node_coordinates[order]
        index = np.full(int(node_tags.max()) + 1, -1, dtype=np.int64)
        index[node_tags] = np.arange(len(node_tags))

        surfaces = {}
        for tag in gmsh.model.getPhysicalGroups(2):
            if tag[0] != 2:
                continue
            name = gmsh.model.getPhysicalName(2, tag[1])
            surfaces[int(tag[1])] = name
        if not surfaces:
            raise ValueError("В .msh нет physical surfaces (dim 2) для материалов")
        cell_tags: dict[int, int] = {}
        for tag in surfaces:
            for entity in gmsh.model.getEntitiesForPhysicalGroup(2, tag):
                types, element_tags, connectivity = gmsh.model.mesh.getElements(2, entity)
                for kind, tags, nodes in zip(types, element_tags, connectivity):
                    if kind != 2:  # только треугольники
                        raise ValueError(f"Ожидались треугольники (тип 2), получен тип {kind}")
                    nodes = np.asarray(nodes, dtype=np.int64).reshape(-1, 3)
                    for element, triangle in zip(np.asarray(tags, dtype=np.int64), nodes):
                        cell_tags[int(element)] = int(tag)
        tri_tags = np.array(sorted(cell_tags), dtype=np.int64)
        connectivity = np.array([cell_tags[int(tag)] for tag in tri_tags])
        # Порядок треугольников — по element tag (внутри одного файла стабилен).
        types, all_tags, all_nodes = gmsh.model.mesh.getElements(2)
        triangles_by_tag = {}
        for kind, tags, nodes in zip(types, all_tags, all_nodes):
            if kind != 2:
                continue
            nodes = np.asarray(nodes, dtype=np.int64).reshape(-1, 3)
            for element, triangle in zip(np.asarray(tags, dtype=np.int64), nodes):
                triangles_by_tag[int(element)] = triangle
        unknown = set(triangles_by_tag) - set(cell_tags)
        if unknown:
            raise ValueError(f"{len(unknown)} треугольник(ов) без physical surface")
        triangles = np.array([index[triangles_by_tag[int(tag)]] for tag in sorted(triangles_by_tag)],
                             dtype=np.int64)
        cell_tags = np.array([cell_tags[int(tag)] for tag in sorted(triangles_by_tag)],
                             dtype=np.int32)
        if np.any(triangles < 0):
            raise ValueError("Треугольник ссылается на неизвестный узел")

        curves = {int(tag[1]): gmsh.model.getPhysicalName(1, tag[1])
                  for tag in gmsh.model.getPhysicalGroups(1) if tag[0] == 1}
        edges, edge_tags = [], []
        for tag in sorted(curves):
            if boundary_tags and int(tag) not in boundary_tags:
                continue
            for entity in gmsh.model.getEntitiesForPhysicalGroup(1, tag):
                types, element_tags, connectivity = gmsh.model.mesh.getElements(1, entity)
                for kind, nodes in zip(types, connectivity):
                    if kind != 1:  # только линии
                        raise ValueError(f"Ожидались линии (тип 1), получен тип {kind}")
                    pairs = np.asarray(nodes, dtype=np.int64).reshape(-1, 2)
                    edges.append(index[pairs])
                    edge_tags.append(np.full(len(pairs), int(tag), dtype=np.int32))
        if edges:
            boundary_edges = np.concatenate(edges)
            boundary_edge_tags = np.concatenate(edge_tags)
        else:  # physical curves не заданы — найти границу по кратности рёбер
            all_edges = np.sort(np.concatenate((triangles[:, [0, 1]], triangles[:, [1, 2]],
                                                triangles[:, [2, 0]])), axis=1)
            unique, counts = np.unique(all_edges, axis=0, return_counts=True)
            boundary_edges = unique[counts == 1]
            boundary_edge_tags = np.zeros(len(boundary_edges), dtype=np.int32)
        _check_square(node_coordinates, boundary_edges)
        return GmshReadout(path=path, coordinates=node_coordinates, triangles=triangles,
                           cell_tags=cell_tags, boundary_edges=boundary_edges,
                           boundary_tags=boundary_edge_tags, physical_surfaces=surfaces,
                           physical_curves=curves, backend="gmsh")
    finally:
        if own:
            gmsh.finalize()


def read_dolfinx(path: str | Path, *, require_complex: bool = True) -> GmshReadout:
    """Прочитать сетку через ``dolfinx.io.gmsh`` (нумерация DOF как в проекте)."""
    from mpi4py import MPI
    from dolfinx import fem
    from dolfinx.io import gmsh as gmshio

    if MPI.COMM_WORLD.size != 1:
        raise RuntimeError("Читатель DOLFINx рассчитан на один процесс (COMM_SELF)")
    if require_complex:
        from petsc4py import PETSc
        if np.dtype(PETSc.ScalarType).kind != "c":
            raise RuntimeError("Нужно ядро с DOLFINx Complex (PETSc.ScalarType=complex128)")
    path = Path(path).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(path)
    data = gmshio.read_from_msh(str(path), MPI.COMM_SELF, gdim=2)
    domain, cell_tags, facet_tags = data.mesh, data.cell_tags, data.facet_tags
    if cell_tags is None:
        raise ValueError("В .msh нет physical surfaces: материал треугольников неизвестен")
    space = fem.functionspace(domain, ("Lagrange", 1))
    ncells = domain.topology.index_map(2).size_local
    tags = np.zeros(ncells, dtype=np.int32)
    tags[cell_tags.indices] = cell_tags.values
    if np.any(tags == 0):
        raise ValueError("Каждый треугольник должен иметь physical surface tag")
    coordinates = space.tabulate_dof_coordinates()[:, :2].copy()
    triangles = np.array([space.dofmap.cell_dofs(cell) for cell in range(ncells)], dtype=np.int64)
    edges = np.sort(np.concatenate((triangles[:, [0, 1]], triangles[:, [1, 2]],
                                    triangles[:, [2, 0]])), axis=1)
    unique, counts = np.unique(edges, axis=0, return_counts=True)
    boundary_edges = unique[counts == 1]
    boundary_edge_tags = np.zeros(len(boundary_edges), dtype=np.int32)
    if facet_tags is not None:
        # Для P1 номер вершины совпадает с номером DOF геометрии, поэтому
        # ребро грани берётся из связности facet→vertex.
        facet_to_vertex = domain.topology.connectivity(1, 0)
        lookup = {tuple(edge): index for index, edge in enumerate(boundary_edges)}
        for tag in np.unique(facet_tags.values):
            for facet in facet_tags.indices[facet_tags.values == tag]:
                edge = tuple(np.sort(np.asarray(facet_to_vertex.links(int(facet)), dtype=np.int64)))
                position = lookup.get(edge)
                if position is not None:
                    boundary_edge_tags[position] = tag
    _check_square(coordinates, boundary_edges)
    return GmshReadout(path=path, coordinates=coordinates, triangles=triangles, cell_tags=tags,
                       boundary_edges=boundary_edges, boundary_tags=boundary_edge_tags,
                       physical_surfaces={int(tag): None for tag in np.unique(tags)},
                       physical_curves=(dict() if facet_tags is None else
                                        {int(tag): None for tag in np.unique(facet_tags.values)}),
                       backend="dolfinx", domain=domain, space=space, facet_tags=facet_tags)


# --------------------------------------------------------------------------
# Согласование порядка узлов
# --------------------------------------------------------------------------
def match_nodes(coordinates: np.ndarray, reference: np.ndarray, *,
                tolerance: float = 1e-9) -> np.ndarray:
    """Перестановка ``p``: ``coordinates[p[j]] ≈ reference[j]``.

    Нужна, чтобы сравнивать поля и матрицы, посчитанные читателями с разным
    порядком узлов (gmsh против DOLFINx).
    """
    coordinates = np.asarray(coordinates, dtype=np.float64)
    reference = np.asarray(reference, dtype=np.float64)
    if coordinates.shape != reference.shape:
        raise ValueError("Наборы координат разной формы")
    try:
        from scipy.spatial import cKDTree
        distance, index = cKDTree(coordinates).query(reference)
    except ImportError:  # pragma: no cover - scipy есть в окружении проекта
        index = np.empty(len(reference), dtype=np.int64)
        for position, point in enumerate(reference):
            index[position] = np.argmin(np.sum((coordinates - point) ** 2, axis=1))
        distance = np.zeros(len(reference))
    if np.max(distance) > tolerance:
        raise ValueError(f"Сетки не совпадают: максимальное отклонение {np.max(distance):.3e}")
    if len(np.unique(index)) != len(index):
        raise ValueError("Перестановка узлов не взаимно однозначна")
    return index


def reorder_vector(values: np.ndarray, permutation: np.ndarray) -> np.ndarray:
    """Вектор из ``reference``-порядка в порядок ``coordinates``."""
    return np.asarray(values)[np.argsort(permutation)]


def reorder_matrix(matrix, permutation: np.ndarray):
    """Матрица из ``reference``-порядка в порядок ``coordinates`` (``P A Pᵀ``)."""
    order = np.argsort(permutation)
    if hasattr(matrix, "tocsc"):
        return matrix.tocsr()[order][:, order]
    return np.asarray(matrix)[order][:, order]


# --------------------------------------------------------------------------
# Генерация сеток: единственный CAD — gmsfem/geo/scattering.geo
# --------------------------------------------------------------------------
def build_mesh(output_path: str | Path, *, h: float = 0.04, n_coarse: int = 10,
               reference: bool = False) -> Path:
    """Создать (или прочитать из кэша ``.mesh_info.json``) согласованную сетку."""
    from gmsfem.geometry import generate_mesh

    return generate_mesh(Path(output_path), n_coarse=int(n_coarse), h=float(h),
                         reference=bool(reference))


def reference_mesh(output_path: str | Path | None = None, *, n_coarse: int = 20) -> Path:
    """Путь к эталонной сетке проекта (или её копия в ``output_path``)."""
    source = MESHES_DIR / "reference_n20_h0p04.msh"
    if not source.exists():
        raise FileNotFoundError(f"Эталонная сетка не найдена: {source}")
    if output_path is None:
        return source
    target = Path(output_path).expanduser().resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        shutil.copyfile(source, target)
    return target


def ensure_mesh(output_path: str | Path, *, h: float = 0.04, n_coarse: int = 10,
                reference: bool = False) -> Path:
    """Копия эталона (``reference=True``) либо генерация CAD-сетки с кэшем."""
    if reference:
        return reference_mesh(output_path, n_coarse=n_coarse)
    return build_mesh(output_path, h=h, n_coarse=n_coarse)
