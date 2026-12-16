"""МКЭ-модель и солверы для двумерного рассеяния (комплексный P1).

Быстрый старт (внутри контейнера ``dolfinx-complex``)::

    from eem.fem import HelmholtzSolver, MultiscaleSolver, material_from_case

    fine = HelmholtzSolver.from_mesh_file("gmsfem/meshes/reference_n20_h0p04.msh")
    material = material_from_case(fine.mesh, "notebook")
    u_s = fine.solve(material, k=1.0, direction=(1.0, 0.0))

    coarse = MultiscaleSolver(fine, n_coarse=20, max_modes=16, basis_type=2)
    u_ms, info = coarse.solve(material, k=1.0, direction=(1.0, 0.0))
    print(coarse.error(u_s, u_ms))

Импорт модуля не требует DOLFINx: тяжёлые зависимости подключаются при вызове
:func:`load_mesh` и сборке матриц.
"""

from __future__ import annotations

from .readers import build_mesh, ensure_mesh, read_dolfinx, read_gmsh, reference_mesh
from .solver import HelmholtzSolver, LocalMatrices, local_matrices, open_mesh, \
    residual_norm, solve_dirichlet
from .model import (
    BACKGROUND_TAG, BOUNDARY_TAGS, MATERIALS, DuffyQuadrature, ElementGeometry,
    FineMatrices, FineMesh, FineScaleProblem, MaterialField, assemble_elements,
    assemble_matrices, build_problem, contrast_rhs, contrast_rhs_ufl, draw_material,
    incident_field, load_mesh, mass_matrix, material_from_case, verify_against_dolfinx,
)
from ..utils.metrics import relative_l2

# Lazy reexports to avoid the circular import between `eem.fem` and
# `eem.gmsfem` (which itself imports from `eem.fem`). The attributes are
# resolved on first access via module-level `__getattr__` (PEP 562).
_LAZY_REEXPORTS = {
    "CoarseSpace": "gmsfem.multiscale",
    "MultiscaleSolver": "gmsfem.multiscale",
    "build_coarse_space": "gmsfem.multiscale",
    "coarse_p1_prolongation": "gmsfem.multiscale",
    "partition_of_unity": "gmsfem.multiscale",
    "solve_reduced": "gmsfem.multiscale",
}


def __getattr__(name):
    target = _LAZY_REEXPORTS.get(name)
    if target is not None:
        import importlib

        module = importlib.import_module(f"..{target}", __name__)
        value = getattr(module, name)
        globals()[name] = value  # cache so subsequent lookups skip __getattr__
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__all__ = [
    "HelmholtzSolver", "MultiscaleSolver", "FineMesh", "FineMatrices", "FineScaleProblem",
    "MaterialField", "CoarseSpace", "LocalMatrices", "MATERIALS", "BACKGROUND_TAG",
    "BOUNDARY_TAGS", "DuffyQuadrature", "ElementGeometry", "assemble_elements",
    "assemble_matrices", "build_problem", "build_coarse_space", "build_mesh",
    "coarse_p1_prolongation", "contrast_rhs", "contrast_rhs_ufl", "draw_material",
    "ensure_mesh", "incident_field", "load_mesh", "local_matrices", "mass_matrix",
    "material_from_case", "open_mesh", "partition_of_unity", "read_dolfinx", "read_gmsh",
    "reference_mesh", "relative_l2", "residual_norm", "solve_dirichlet", "solve_reduced",
    "verify_against_dolfinx",
]
