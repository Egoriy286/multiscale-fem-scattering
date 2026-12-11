"""Проверки визуализации и независимой верификации (в том числе негативные)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from eem.tests.test_fem import HAVE_FEM, small_mesh


@unittest.skipUnless(HAVE_FEM, "нужен complex DOLFINx (контейнер dolfinx-complex)")
class VizAndVerifyTests(unittest.TestCase):
    """Новые утилиты должны работать headless и ловить несогласованные данные."""

    @classmethod
    def setUpClass(cls):
        import matplotlib
        matplotlib.use("Agg")
        from eem.fem import HelmholtzSolver, load_mesh, material_from_case
        cls.mesh = load_mesh(small_mesh(), quadrature_order=6)
        cls.material = material_from_case(cls.mesh, "notebook")
        cls.solver = HelmholtzSolver(cls.mesh)
        cls.u_s = cls.solver.solve(cls.material, 1.2, (1.0, 0.0))
        cls.temporary = tempfile.TemporaryDirectory(prefix="eem-viz-")
        cls.directory = Path(cls.temporary.name)

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def test_figures_are_saved(self):
        from eem import viz
        from eem.fem import MultiscaleSolver
        coarse = MultiscaleSolver(self.solver, n_coarse=4, max_modes=4, basis_type=2, progress=None)
        space = coarse.space(self.material, 1.2)
        rough, _ = coarse.solve(self.material, 1.2, (1.0, 0.0), modes=4)
        total = self.solver.total_field(self.u_s, 1.2, (1.0, 0.0))
        figures = {
            "materials": viz.plot_materials(self.mesh, self.material, field="n", coarse=4),
            "coarse": viz.plot_coarse_grid(self.mesh, 4),
            "fields": viz.plot_fields(self.mesh, {"s": self.u_s, "tot": total}, part="abs"),
            "field": viz.plot_field(self.mesh, self.u_s, part="imag"),
            "error": viz.plot_error(self.mesh, self.u_s, rough),
            "basis": viz.plot_coarse_basis(self.mesh, space, 5, modes=2),
            "spectrum": viz.plot_spectrum(space, vertices=[0, 5]),
            "convergence": viz.plot_convergence([1, 2, 4], [0.3, 0.2, 0.1]),
        }
        for name, figure in figures.items():
            path = viz.save_figure(figure, self.directory / f"{name}.png", dpi=70)
            self.assertTrue(path.exists(), name)
            self.assertGreater(path.stat().st_size, 1000, name)

    def test_partial_field_is_rejected(self):
        from eem import viz
        with self.assertRaises(ValueError):
            viz.plot_field(self.mesh, np.ones(3))
        with self.assertRaises(ValueError):
            viz.plot_field(self.mesh, self.u_s, part="unknown")

    def test_reference_mismatch_is_detected(self):
        """Эталон посчитан на другой сетке: проверка обязана это заметить."""
        from eem import verify
        check = verify.check_against_stored(self.mesh, self.material)
        self.assertFalse(check.passed)
        self.assertIn("другой сетке", check.note)

    def test_independent_solution_matches(self):
        from eem import verify
        independent = verify.solve_with_dolfinx(self.mesh, self.material, 1.2, (1.0, 0.0))
        self.assertEqual(independent.shape, self.u_s.shape)
        self.assertEqual(self.solver.diagnostics["solves"], 1)
        check = verify.check_independent_solution(self.mesh, self.material, 1.2, (1.0, 0.0), self.u_s)
        self.assertTrue(check.passed, check.line())

    def test_independent_solution_detects_broken_field(self):
        from eem import verify
        broken = np.asarray(self.u_s) * 1.01
        check = verify.check_independent_solution(self.mesh, self.material, 1.2, (1.0, 0.0), broken)
        self.assertFalse(check.passed)

    def test_checks_table_and_verdict(self):
        from eem import verify
        problem = self.solver.problem(self.material, 1.2, (1.0, 0.0))
        checks = (verify.check_mesh(self.mesh) + verify.check_mass_matrix(self.mesh)
                  + [verify.check_assembly(self.mesh, self.material),
                     verify.check_rhs(self.mesh, self.material, 1.2, (1.0, 0.0)),
                     verify.check_operator_symmetry(self.mesh, self.material, 1.2),
                     verify.check_solution(problem, self.u_s),
                     verify.check_vacuum(self.mesh, 1.2, (1.0, 0.0))])
        self.assertTrue(verify.all_passed(checks), verify.as_table(checks))
        self.assertIn(f"Всего {len(checks)}, провалено 0", verify.as_table(checks))


if __name__ == "__main__":
    unittest.main()
