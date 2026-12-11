"""Чтение сетки: gmsh с physical surfaces против читателя DOLFINx."""

from __future__ import annotations

import unittest

import numpy as np

from eem.tests.test_fem import HAVE_FEM, small_mesh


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
