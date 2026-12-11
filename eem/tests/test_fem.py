"""Проверки МКЭ-модели, солвера и многомасштабной редукции.

Тесты требуют complex DOLFINx и запускаются в контейнере::

    docker compose exec -T dolfinx-complex python3 -m unittest discover -s eem/tests -v

Эталоны: ``gmsfem/results/notebook/fields.npz`` содержит поле, посчитанное
независимой реализацией (``gmsfem.fem``), и GMsFEM-решения той же задачи для
крупных сеток 10×10/20×20 и типов 1/2.
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
REFERENCE_FIELDS = REPO / "gmsfem/results/notebook/fields.npz"
FINE_MESH = REPO / "gmsfem/meshes/fine_n20_h0p04.msh"


def _dolfinx_available() -> bool:
    try:
        from petsc4py import PETSc  # noqa: F401
        import dolfinx  # noqa: F401
        import gmsh  # noqa: F401
    except Exception:  # pragma: no cover - зависит от окружения
        return False
    from petsc4py import PETSc
    return np.dtype(PETSc.ScalarType).kind == "c"


HAVE_FEM = _dolfinx_available()
_SMALL_MESH: Path | None = None


def small_mesh():
    """Кэшированная мелкая сетка h=0.1, n_coarse=4 для быстрых тестов."""
    global _SMALL_MESH
    if _SMALL_MESH is None:
        from eem.fem.readers import build_mesh
        directory = Path(tempfile.mkdtemp(prefix="eem-test-mesh-"))
        _SMALL_MESH = build_mesh(directory / "small.msh", h=0.1, n_coarse=4)
    return _SMALL_MESH


@unittest.skipUnless(HAVE_FEM, "нужен complex DOLFINx (контейнер dolfinx-complex)")
class FineSolverTests(unittest.TestCase):
    """Мелкая задача: сборка, невязка, вакуумный случай, эталон репозитория."""

    @classmethod
    def setUpClass(cls):
        from eem.fem import load_mesh
        cls.mesh = load_mesh(small_mesh(), quadrature_order=6)

    def test_geometry_is_consistent_with_coarse_grid(self):
        membership = self.mesh.coarse_of_cell(4)
        self.assertEqual(len(np.unique(membership)), 16)
        self.assertTrue(np.allclose(self.mesh.geometry.areas.sum(), 16.0, atol=1e-9))

    def test_element_assembly_matches_dolfinx(self):
        from eem.fem import assemble_matrices, material_from_case, verify_against_dolfinx
        material = material_from_case(self.mesh, "notebook")
        defects = verify_against_dolfinx(self.mesh, material, assemble_matrices(self.mesh, material))
        self.assertLess(max(defects.values()), 1e-10)

    def test_quadrature_rhs_matches_ufl(self):
        from eem.fem.model import contrast_rhs, contrast_rhs_ufl, material_from_case
        material = material_from_case(self.mesh, "notebook")
        for theta in (0.0, 0.73):
            direction = (np.cos(theta), np.sin(theta))
            fast = contrast_rhs(self.mesh, material, 1.7, direction)
            ufl = contrast_rhs_ufl(self.mesh, material, 1.7, direction)
            self.assertLess(np.linalg.norm(fast - ufl) / np.linalg.norm(ufl), 1e-10)

    def test_vacuum_scattered_field_vanishes(self):
        from eem.fem import HelmholtzSolver, MaterialField
        solver = HelmholtzSolver(self.mesh)
        vacuum = MaterialField(np.ones(self.mesh.ncells), np.ones(self.mesh.ncells))
        solution = solver.solve(vacuum, 1.3, (1.0, 0.0))
        self.assertLess(np.linalg.norm(solution) / max(np.linalg.norm(solver.incident(1.3)), 1e-30), 1e-12)
        self.assertEqual(float(solver.relative_l2(np.asarray(solver.incident(1.3)), solution)), 1.0)

    def test_solution_solves_the_discrete_system(self):
        from eem.fem import HelmholtzSolver, material_from_case
        solver = HelmholtzSolver(self.mesh)
        material = material_from_case(self.mesh, "notebook")
        problem = solver.problem(material, 1.0, (1.0, 0.0))
        solution = solver.solve(material, 1.0, (1.0, 0.0))
        self.assertLess(problem.residual(solution), 1e-10)

    def test_reproduces_stored_reference_field(self):
        """Поле на эталонной сетке совпадает с сохранённым gmsfem-полем."""
        from eem.fem import HelmholtzSolver, load_mesh, material_from_case
        reference = np.load(REFERENCE_FIELDS, allow_pickle=False)
        mesh = load_mesh(FINE_MESH, quadrature_order=8)
        self.assertEqual(mesh.ndofs, reference["fine_scattered"].shape[0])
        self.assertTrue(np.allclose(mesh.coordinates, reference["coordinates"], atol=1e-13, rtol=0))
        solver = HelmholtzSolver(mesh)
        material = material_from_case(mesh, "notebook")
        solution = solver.solve(material, 1.0, (1.0, 0.0))
        error = float(solver.relative_l2(reference["fine_scattered"], solution))
        self.assertLess(error, 1e-10)


@unittest.skipUnless(HAVE_FEM, "нужен complex DOLFINx (контейнер dolfinx-complex)")
@unittest.skipUnless(REFERENCE_FIELDS.exists(), "нет gmsfem/results/notebook/fields.npz")
class MultiscaleTests(unittest.TestCase):
    """GMsFEM: пространства вложены по M, ошибка монотонна, эталоны совпадают."""

    @classmethod
    def setUpClass(cls):
        from eem.fem import HelmholtzSolver, load_mesh, material_from_case
        cls.reference = np.load(REFERENCE_FIELDS, allow_pickle=False)
        cls.mesh = load_mesh(FINE_MESH, quadrature_order=8)
        cls.material = material_from_case(cls.mesh, "notebook")
        cls.fine = HelmholtzSolver(cls.mesh)
        cls.fine_solution = cls.fine.solve(cls.material, 1.0, (1.0, 0.0))

    def test_errors_decrease_with_modes(self):
        from eem.fem import MultiscaleSolver
        coarse = MultiscaleSolver(self.fine, n_coarse=10, max_modes=8, basis_type=2, progress=None)
        errors = []
        for modes in (1, 2, 4, 8):
            solution, info = coarse.solve(self.material, 1.0, (1.0, 0.0), modes=modes)
            self.assertGreater(info["compression"], 1.0)
            errors.append(coarse.error(self.fine_solution, solution))
        self.assertTrue(all(later < earlier for earlier, later in zip(errors, errors[1:])), errors)
        self.assertLess(errors[-1], 0.05)

    def test_matches_stored_gmsfem_fields(self):
        from eem.fem import MultiscaleSolver
        for n_coarse, basis_type, modes in ((10, 1, 4), (10, 2, 8), (20, 2, 16)):
            coarse = MultiscaleSolver(self.fine, n_coarse=n_coarse, max_modes=modes,
                                      basis_type=basis_type, progress=None)
            solution, _ = coarse.solve(self.material, 1.0, (1.0, 0.0), modes=modes)
            stored = self.reference[f"ms_n{n_coarse}_type{basis_type}_M{modes}"]
            self.assertLess(coarse.error(stored, solution), 1e-9,
                            f"n{n_coarse} type{basis_type} M{modes}")

    def test_p1_prolongation_is_a_baseline(self):
        from eem.fem import MultiscaleSolver, coarse_p1_prolongation
        P = coarse_p1_prolongation(self.mesh, 10)
        self.assertEqual(P.shape, (self.mesh.ndofs, 121))
        # Каждый мелкий узел — выпуклая комбинация четырёх крупных вершин.
        self.assertTrue(np.allclose(np.asarray(P.sum(axis=1)).ravel(), 1.0, atol=1e-12))
        coarse = MultiscaleSolver(self.fine, n_coarse=10, max_modes=8, basis_type=2, progress=None)
        solution, _ = coarse.solve(self.material, 1.0, (1.0, 0.0), basis="p1")
        self.assertGreater(coarse.error(self.fine_solution, solution), 1e-3)




# --------------------------------------------------------------------------
# Чтение сетки: gmsh с physical surfaces против читателя DOLFINx
# --------------------------------------------------------------------------


@unittest.skipUnless(HAVE_FEM, "нужен complex DOLFINx (контейнер dolfinx-complex)")
class ReaderTests(unittest.TestCase):
    """Оба читателя дают одну сетку; gmsh берёт материал из physical surfaces."""

    @classmethod
    def setUpClass(cls):
        from eem.fem.readers import read_gmsh
        cls.path = small_mesh()
        cls.gmsh = read_gmsh(cls.path)

    def test_physical_groups_are_used(self):
        self.assertTrue(self.gmsh.physical_surfaces)
        self.assertEqual(set(np.unique(self.gmsh.cell_tags)),
                         set(int(tag) for tag in self.gmsh.physical_surfaces))
        self.assertTrue(set(np.unique(self.gmsh.boundary_tags)) <= {11, 12, 13, 14})
        lengths = np.linalg.norm(self.gmsh.coordinates[self.gmsh.boundary_edges[:, 0]]
                                 - self.gmsh.coordinates[self.gmsh.boundary_edges[:, 1]], axis=1)
        self.assertAlmostEqual(float(lengths.sum()), 16.0, places=9)

    def test_match_mesh_with_dolfinx(self):
        from eem.fem.readers import match_nodes, read_dolfinx
        reader = read_dolfinx(self.path)
        permutation = match_nodes(self.gmsh.coordinates, reader.coordinates)
        self.assertTrue(np.allclose(self.gmsh.coordinates[permutation], reader.coordinates,
                                    atol=1e-12))
        self.assertEqual(len(np.unique(permutation)), len(permutation))
        self.assertEqual(len(np.unique(self.gmsh.cell_tags, return_counts=True)[1]),
                         len(np.unique(reader.cell_tags, return_counts=True)[1]))

    def test_backends_give_same_operator(self):
        from eem.fem import assemble_matrices, load_mesh, material_from_case
        from eem.fem.model import contrast_rhs, verify_against_dolfinx
        results = {}
        for backend in ("gmsh", "dolfinx"):
            mesh = load_mesh(self.path, backend=backend, quadrature_order=6)
            material = material_from_case(mesh, "notebook")
            matrices = assemble_matrices(mesh, material)
            defects = verify_against_dolfinx(mesh, material, matrices)
            self.assertLess(max(defects.values()), 1e-10, f"{backend}: {defects}")
            results[backend] = (mesh, material, matrices, contrast_rhs(mesh, material, 1.3, (1.0, 0.0)))
        gmsh_mesh, _, gmsh_matrices, gmsh_rhs = results["gmsh"]
        dolfinx_mesh, _, dolfinx_matrices, dolfinx_rhs = results["dolfinx"]
        from eem.fem.readers import match_nodes, reorder_matrix, reorder_vector
        permutation = match_nodes(gmsh_mesh.coordinates, dolfinx_mesh.coordinates)
        for name in ("K", "Mn", "M0", "Salpha", "B"):
            ours = getattr(gmsh_matrices, name)
            theirs = reorder_matrix(getattr(dolfinx_matrices, name), permutation)
            self.assertLess(abs(ours - theirs).max() / max(abs(theirs).max(), 1e-300), 1e-10, name)
        self.assertLess(np.linalg.norm(gmsh_rhs - reorder_vector(dolfinx_rhs, permutation))
                        / np.linalg.norm(dolfinx_rhs), 1e-10)

    def test_gmsh_backend_reproduces_stored_reference(self):
        """На эталонной сетке gmsh-читатель совпадает с сохранённым полем gmsfem."""
        from eem import verify
        from eem.fem import HelmholtzSolver, load_mesh, material_from_case
        from eem.tests.test_fem import FINE_MESH, REFERENCE_FIELDS
        if not REFERENCE_FIELDS.exists():
            self.skipTest("нет gmsfem/results/notebook/fields.npz")
        mesh = load_mesh(FINE_MESH, backend="gmsh")
        material = material_from_case(mesh, "notebook")
        check = verify.check_against_stored(mesh, material, solver=HelmholtzSolver(mesh))
        self.assertTrue(check.passed, check.line())

    def test_invalid_backend(self):
        from eem.fem import load_mesh
        with self.assertRaises(ValueError):
            load_mesh(self.path, backend="triangle")


if __name__ == "__main__":
    unittest.main()

