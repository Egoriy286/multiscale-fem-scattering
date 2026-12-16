"""Проверки датасета: рецепт, планирование, генерация, возобновление, загрузка."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from eem.datasets import (DatasetConfig, generate_dataset, inspect_dataset,
                          load_config, load_dataset, make_queries, plan_dataset)
from eem.utils.core import group_split
from eem.tests.test_fem import HAVE_FEM

SMALL = DatasetConfig(n_frequencies=5, n_directions=2, split_fractions=(0.6, 0.2, 0.2),
                      h=0.1, n_coarse=4, quadrature_order=6)


class ConfigTests(unittest.TestCase):
    """Рецепт и план не требуют FEM-окружения."""

    def test_plan_counts_and_splits(self):
        plan = plan_dataset(SMALL)
        self.assertEqual(plan["samples"], 10)
        self.assertEqual([split["samples"] for split in plan["splits"]], [6, 2, 2])
        self.assertEqual(len(plan["frequencies"]), 5)
        self.assertEqual(plan["frequencies"][0], 0.0)
        self.assertEqual(plan["frequencies"][-1], 20.0)

    def test_queries_are_deterministic_and_disjoint(self):
        first, second = make_queries(SMALL), make_queries(SMALL)
        for name in first:
            self.assertTrue(np.array_equal(first[name], second[name]))
        pairs = np.rec.fromarrays([first["k0"], first["theta"] % (2 * np.pi)])
        self.assertEqual(len(np.unique(pairs)), len(pairs))
        for group in np.unique(first["frequency_id"]):
            self.assertEqual(len(np.unique(first["split"][first["frequency_id"] == group])), 1)

    def test_invalid_recipes_are_rejected(self):
        for bad in ((0.0, 0.0), (-1.0, 5.0), (0.0, 25.0), (5.0, 1.0)):
            with self.assertRaises(ValueError):
                plan_dataset(DatasetConfig(k_range=bad))
        plan_dataset(DatasetConfig(k_range=(0.0, 20.0)))  # корректная граница
        with self.assertRaises(ValueError):
            plan_dataset(DatasetConfig(n_frequencies=3, split_fractions=(0.67, 0.17, 0.16)))
        with self.assertRaises(ValueError):
            plan_dataset(DatasetConfig(case="missing"))
        with self.assertRaises(ValueError):
            plan_dataset(DatasetConfig(active_range=(5, 30)))

    def test_group_split_keeps_groups_whole(self):
        groups = np.repeat(np.arange(10), 3)
        split = group_split(groups, (0.6, 0.2, 0.2), seed=7)
        for group in np.unique(groups):
            self.assertEqual(len(np.unique(split[groups == group])), 1)
        self.assertEqual(sorted(np.unique(split)), [0, 1, 2])


@unittest.skipUnless(HAVE_FEM, "нужен complex DOLFINx (контейнер dolfinx-complex)")
class GenerationTests(unittest.TestCase):
    """Полный цикл генерации на маленьком рецепте."""

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="eem-dataset-")
        self.directory = Path(self.temporary.name) / "dataset"

    def tearDown(self):
        self.temporary.cleanup()

    def test_generation_roundtrip(self):
        dataset = generate_dataset(self.directory, SMALL, progress=None)
        self.assertEqual(len(dataset), 10)
        self.assertTrue(np.all(np.isfinite(np.asarray(dataset.u_scat))))
        self.assertEqual(dataset.split_strategy, "frequency")
        # Статический режим: одна среда и одна строка материалов.
        self.assertEqual(len(np.unique(dataset.medium_id)), 1)
        self.assertTrue(np.allclose(dataset.alpha_nodes[0], dataset.alpha_nodes[-1]))
        self.assertEqual(load_config(self.directory).to_dict(), SMALL.to_dict())
        # Повторный запуск читает готовый датасет и не пересчитывает поля.
        again = load_dataset(self.directory)
        self.assertEqual(again.summary()["samples"], 10)
        again = generate_dataset(self.directory, SMALL, progress=None)
        self.assertTrue(np.array_equal(np.asarray(dataset.u_scat), np.asarray(again.u_scat)))
        info = inspect_dataset(self.directory)
        self.assertTrue(info["complete"])
        self.assertEqual(info["samples"], 10)

    def test_labels_match_the_direct_solver(self):
        from eem.fem import (HelmholtzSolver, MaterialField, load_mesh,
                             material_from_case)
        dataset = generate_dataset(self.directory, SMALL, progress=None)
        mesh = load_mesh(self.directory / "etal.msh", quadrature_order=SMALL.quadrature_order)
        material = material_from_case(mesh, SMALL.case)
        solver = HelmholtzSolver(mesh)
        for index in (0, 7, 9):
            theta = float(dataset.theta[index])
            direct = solver.solve(material, float(dataset.k0[index]),
                                  (np.cos(theta), np.sin(theta)))
            self.assertLess(float(solver.relative_l2(direct, np.asarray(dataset.u_scat[index]))), 1e-10)
        # Материал из файла совпадает с материалом из case.
        stored = MaterialField(np.asarray(dataset.alpha_cells[0]), np.asarray(dataset.n_cells[0]))
        self.assertTrue(np.array_equal(stored.alpha_cells, material.alpha_cells))

    def test_resume_recomputes_only_missing_groups(self):
        dataset = generate_dataset(self.directory, SMALL, progress=None)
        original = np.array(np.asarray(dataset.u_scat), copy=True)
        completed = np.load(self.directory / "completed.npy", allow_pickle=False)
        self.assertTrue(completed.all())
        # Симулируем прерывание перед последней группой.
        (self.directory / "dataset_info.json").unlink()
        completed[-1] = False
        np.save(self.directory / "completed.npy", completed)
        labels = np.load(self.directory / "u_scat.npy", mmap_mode="r+", allow_pickle=False)
        labels[-1] = np.nan
        labels.flush()
        del labels, dataset
        resumed = generate_dataset(self.directory, SMALL, progress=None)
        self.assertTrue(np.all(np.isfinite(np.asarray(resumed.u_scat))))
        self.assertLess(float(np.max(np.abs(np.asarray(resumed.u_scat) - original))), 1e-12)
        # Испорченная, но уже помеченная завершённой группа — ошибка, а не тишина.
        (self.directory / "dataset_info.json").unlink()
        labels = np.load(self.directory / "u_scat.npy", mmap_mode="r+", allow_pickle=False)
        labels[-1] = np.nan
        labels.flush()
        del labels
        with self.assertRaises(ValueError):
            generate_dataset(self.directory, SMALL, progress=None)

    def test_conflicting_recipe_is_rejected(self):
        generate_dataset(self.directory, SMALL, progress=None)
        other = DatasetConfig(**{**SMALL.to_dict(), "seed": 7})
        with self.assertRaises(ValueError):
            generate_dataset(self.directory, other, progress=None)

    def test_solve_directions_matches_single_solves(self):
        from eem.fem import HelmholtzSolver, load_mesh, material_from_case
        dataset = generate_dataset(self.directory, SMALL, progress=None)
        mesh = load_mesh(self.directory / "etal.msh", quadrature_order=SMALL.quadrature_order)
        material = material_from_case(mesh, SMALL.case)
        solver = HelmholtzSolver(mesh)
        thetas = np.array([0.0, 1.0])
        batch = solver.solve_directions(material, 1.0, thetas)
        self.assertEqual(batch.shape, (2, mesh.ndofs))
        for row, theta in enumerate(thetas):
            single = solver.solve(material, 1.0, (np.cos(theta), np.sin(theta)))
            self.assertLess(float(solver.relative_l2(single, batch[row])), 1e-12)


if __name__ == "__main__":
    unittest.main()
